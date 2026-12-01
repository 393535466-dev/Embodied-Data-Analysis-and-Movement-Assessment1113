"""Local-only, single-worker experiment service using Python's standard library."""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import html
import io
import json
import os
from pathlib import Path
import platform
import re
import threading
import time
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs
import uuid
import webbrowser
import zipfile

import mujoco
import numpy as np
from engine import (ENGINE_VERSION, LABELS, POLICIES, RULES, canonical_hash, model_xml,
                    run_trial, scenes_for, summarize, validate_config)
from quality import assess_trial, assessment, issue
from inspection import InspectionStore, MAX_MEDIA_BYTES, with_decision
from vision import public_config, VisionUnavailable
from episode import EpisodeStore

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "runs"


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def atomic_json(path: Path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    os.replace(temp, path)


class Store:
    def __init__(self, root: Path = DATA):
        self.root = root
        root.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self.jobs = {}
        self.active = None
        self.cancel_flag = threading.Event()
        self.inspection = InspectionStore(root.parent / "review")
        self.episodes = EpisodeStore(self.inspection)
        self.inspection.episodes = self.episodes
        for path in sorted(root.glob("*/job.json")):
            try:
                job = json.loads(path.read_text())
                if job["status"] in ("running", "cancelling"):
                    job["status"] = "interrupted"
                    job["message"] = "上次服务停止，已完成试次保留，可继续剩余试次。"
                    for attempt in job["attempts"]:
                        if attempt["status"] == "running":
                            attempt["status"] = "interrupted"
                    atomic_json(path, job)
                self.jobs[job["id"]] = job
            except (ValueError, KeyError, OSError):
                # Do not overwrite unreadable files; surface the count in meta.
                continue

    def save(self, job):
        atomic_json(self.root / job["id"] / "job.json", job)

    def examples(self):
        catalog = json.loads((ROOT/"docs"/"public-cases.json").read_text())
        saved = self.inspection.root/"examples.json"
        local = json.loads(saved.read_text()) if saved.exists() else {}
        output = []
        for case in catalog:
            mapping = local.get(case["slug"], {})
            entry = {**case, "available": False}
            video, photo = mapping.get("capture_id"), mapping.get("preflight_capture_id")
            if all(isinstance(rid, str) and re.fullmatch(r"[a-f0-9]{12}", rid)
                   and self.inspection.record_path(rid).exists() for rid in (video, photo)):
                entry.update(available=True, capture_id=video, preflight_capture_id=photo)
                completed = next((j for j in self.episodes.list(video) if j["status"] == "complete"), None)
                if completed:
                    job = self.episodes.read(completed["id"])
                    entry.update(episode_id=job["id"], outcome=job["final"]["result"]["outcome"],
                                 badcase_count=len(job["badcases"]))
                    if mapping.get("reviewed_episode_id") == job["id"]:
                        entry["manual_result"] = mapping.get("manual_result", "")
            output.append(entry)
        return output

    def view(self, job):
        output = json.loads(json.dumps(job))
        output["summary"] = summarize(output["trials"], len(output["scenes"]))
        return output

    def list(self):
        with self.lock:
            return [{"id": j["id"], "created": j["created"], "status": j["status"],
                     "config": j["config"], "count": len(j["trials"]),
                     "total": len(j["scenes"])*2} for j in sorted(self.jobs.values(), key=lambda j:j["created"], reverse=True)]

    def create(self, config, request_id):
        config = validate_config(config)
        if not isinstance(request_id, str) or not 1 <= len(request_id) <= 80:
            raise ValueError("请求编号无效")
        with self.lock:
            for job in self.jobs.values():
                if job["request_id"] == request_id:
                    if job["config"] != config:
                        raise ValueError("相同请求编号对应的配置发生变化")
                    return self.view(job)
            if self.active:
                raise ValueError("已有实验运行中，请等待完成或先取消")
            scenes = scenes_for(config)
            models = {s["id"]: model_xml(s) for s in scenes}
            model_hashes = {sid: hashlib.sha256(xml.encode()).hexdigest() for sid, xml in models.items()}
            freeze = {"config": config, "scenes": scenes, "rules": RULES,
                      "engine": ENGINE_VERSION, "mujoco": mujoco.__version__, "model_hashes": model_hashes}
            job = {"id": uuid.uuid4().hex[:12], "request_id": request_id,
                   "created": now(), "updated": now(), "config": config, "scenes": scenes,
                   "config_sha256": canonical_hash(freeze), "rules": dict(RULES),
                   "engine": ENGINE_VERSION, "mujoco": mujoco.__version__,
                   "numpy": np.__version__, "python": platform.python_version(),
                   "platform": platform.platform(), "status": "queued", "trials": [],
                   "attempts": [], "reviews": {}, "message": "准备开始", "current": None,
                   "model_hashes": model_hashes}
            model_dir = self.root / job["id"] / "models"
            model_dir.mkdir(parents=True)
            for sid, xml in models.items():
                (model_dir / f"{sid}.xml").write_text(xml, encoding="utf-8")
            self.jobs[job["id"]] = job
            self.save(job)
            self.start(job["id"])
            return self.view(job)

    def start(self, run_id):
        with self.lock:
            job = self.jobs[run_id]
            if self.active == run_id:
                return self.view(job)
            if self.active:
                raise ValueError("另一个实验正在运行")
            if job["status"] == "complete":
                return self.view(job)
            if job["engine"] != ENGINE_VERSION or job["mujoco"] != mujoco.__version__ or job["rules"] != RULES:
                raise ValueError("运行环境或规则已变化，请新建实验")
            self.active = run_id
            self.cancel_flag.clear()
            job["status"], job["message"] = "running", "正在计算接触与动作"
            self.save(job)
            threading.Thread(target=self.worker, args=(run_id,), daemon=True).start()
            return self.view(job)

    def cancel(self, run_id):
        with self.lock:
            job = self.jobs[run_id]
            if self.active == run_id:
                self.cancel_flag.set()
                job["status"] = "cancelling"
                job["message"] = "正在保存当前记录并停止"
                self.save(job)
            return self.view(job)

    def worker(self, run_id):
        job = self.jobs[run_id]
        start = time.monotonic()
        try:
            existing = {t["id"] for t in job["trials"]}
            for scene in job["scenes"]:
                for policy in POLICIES:
                    slot = scene["id"] + "-" + policy
                    if slot in existing:
                        continue
                    if self.cancel_flag.is_set():
                        return
                    with self.lock:
                        number = 1 + sum(a["slot"] == slot for a in job["attempts"])
                        attempt = {"id": f"{slot}-a{number}", "slot": slot, "started": now(), "status": "running"}
                        job["attempts"].append(attempt)
                        job["current"] = {"scene": scene["id"], "policy": policy}
                        self.save(job)
                    trial = run_trial(scene, policy, self.cancel_flag.is_set)
                    expected_hash = job.get("model_hashes", {}).get(scene["id"])
                    if expected_hash and trial["model_sha256"] != expected_hash:
                        raise ValueError("执行模型与冻结模型不一致")
                    filename = f'attempts/{attempt["id"]}.json.gz'
                    target = self.root / run_id / filename
                    target.parent.mkdir(exist_ok=True)
                    temp = target.with_suffix(".tmp")
                    with gzip.open(temp, "wt", encoding="utf-8") as f:
                        json.dump(trial, f, ensure_ascii=False, allow_nan=False)
                    os.replace(temp, target)
                    # Validate the persisted artifact before it becomes a canonical result.
                    with gzip.open(target, "rt", encoding="utf-8") as f:
                        check = json.load(f)
                    if check["id"] != slot or not check["frames"]:
                        raise ValueError("轨迹文件校验失败")
                    with self.lock:
                        attempt.update({"status": trial["result"], "file": filename, "ended": now()})
                        if trial["result"] != "cancelled":
                            short = {k:v for k,v in trial.items() if k not in ("frames", "trace", "trace_columns")}
                            short.update({"file": filename, "attempt": attempt["id"]})
                            job["trials"].append(short)
                        job["updated"] = now()
                        self.save(job)
                    if trial["result"] == "cancelled":
                        return
            with self.lock:
                job["status"] = "complete"
                job["message"] = "全部试次已完成，结果可回放和导出"
        except Exception as exc:
            with self.lock:
                job["status"] = "error"
                job["message"] = f"执行中断，已完成记录保留。{type(exc).__name__}: {exc}"
                for attempt in job["attempts"]:
                    if attempt["status"] == "running":
                        attempt["status"], attempt["ended"] = "infrastructure_error", now()
        finally:
            with self.lock:
                if job["status"] in ("running", "cancelling"):
                    job["status"], job["message"] = "cancelled", "已停止，可继续剩余试次"
                job["wall_seconds"] = round(job.get("wall_seconds", 0) + time.monotonic() - start, 2)
                job["current"] = None
                job["updated"] = now()
                self.save(job)
                self.active = None

    def trial(self, run_id, slot):
        with self.lock:
            row = next(t for t in self.jobs[run_id]["trials"] if t["id"] == slot)
            filename = row["file"]
        with gzip.open(self.root / run_id / filename, "rb") as f:
            raw = f.read()
        trial = json.loads(raw)
        trial["record_sha256"] = hashlib.sha256(raw).hexdigest()
        return trial

    def review(self, run_id, slot, note):
        if not isinstance(note, str) or len(note) > 1000:
            raise ValueError("复核备注最多 1000 字")
        with self.lock:
            job = self.jobs[run_id]
            if slot not in {t["id"] for t in job["trials"]}:
                raise ValueError("找不到该试次")
            job["reviews"].setdefault(slot, []).append({"note": note, "at": now()})
            self.save(job)
            return job["reviews"][slot]

    def quality(self, run_id, purpose="analysis"):
        if purpose not in ("analysis", "demonstration"):
            raise ValueError("未知数据用途")
        with self.lock:
            job = self.view(self.jobs[run_id])
        rows = []
        known = {t["id"]:t for t in job["trials"]}
        for scene in job["scenes"]:
            for policy in POLICIES:
                slot = scene["id"] + "-" + policy
                annotations = self.inspection.simulation(run_id, slot)
                if slot not in known:
                    auto = assessment([issue("missing_trial", "该试次还未完成", "继续实验，补齐这一组条件")], "等待完整记录", {"purpose": purpose})
                else:
                    try:
                        trial = self.trial(run_id, slot)
                        auto = assess_trial(trial, job.get("model_hashes", {}).get(scene["id"]), purpose)
                    except (OSError, ValueError, TypeError, KeyError, EOFError):
                        auto = assessment([issue("unreadable", "原始轨迹无法读取", "保留损坏文件排查，并重新运行该试次")], "暂不可用", {"purpose": purpose})
                rows.append({"slot": slot, "scene_id": scene["id"], "policy": policy,
                             "result": known.get(slot, {}).get("label", "待运行"),
                             "quality": with_decision(auto, annotations), "annotations": annotations})
        counts = {k:sum(r["quality"]["effective_status"] == k for r in rows) for k in ("usable", "review", "recapture")}
        return {"run_id": run_id, "purpose": purpose, "counts": counts, "rows": rows,
                "note": "失败且记录完整的试次可用于失败分析；是否适合作为成功示范由所选用途决定。"}

    def annotate(self, run_id, payload):
        slot, purpose = payload.get("slot"), payload.get("purpose", "analysis")
        if not isinstance(slot, str) or not re.fullmatch(r"S\d{3}-(?:fixed|feedback)", slot):
            raise ValueError("试次编号无效")
        trial = self.trial(run_id, slot)
        auto = assess_trial(trial, self.jobs[run_id].get("model_hashes", {}).get(trial["scene_id"]), purpose)
        self.inspection.annotate_simulation(run_id, trial, auto, payload)
        return self.quality(run_id, purpose)

    def export(self, run_id, purpose="analysis"):
        with self.lock:
            job = self.view(self.jobs[run_id])
        payloads = {}
        quality = self.quality(run_id, purpose)
        payloads["quality.json"] = json.dumps(quality, ensure_ascii=False, indent=2).encode()
        tasks = io.StringIO()
        task_writer = csv.writer(tasks)
        task_writer.writerow(["trial", "status", "source", "time_s", "reason", "action"])
        for row in quality["rows"]:
            q = row["quality"]
            if q["effective_status"] == "usable":
                continue
            items = ([{"t": None, "message": q["decision"]["reason"], "action": "按人工复核意见处理"}]
                     if q["decision"] and q["decision"]["status"] != "auto" else q["issues"])
            for item in items:
                values = [row["slot"], q["effective_label"], q["decision_source"], item["t"], item["message"], item["action"]]
                task_writer.writerow([("'"+v if v.startswith(("=", "+", "-", "@")) else v) if isinstance(v,str) else v for v in values])
        payloads["recollection.csv"] = ("\ufeff"+tasks.getvalue()).encode()
        payloads["experiment.json"] = json.dumps(job, ensure_ascii=False, indent=2).encode()
        s = io.StringIO()
        writer = csv.writer(s)
        writer.writerow(["scene", "policy", "result", "duration_s", "mass_kg", "friction", "left_peak_n", "right_peak_n", "attempt"])
        for row in job["trials"]:
            writer.writerow([row["scene_id"], row["policy"], row["result"], row["duration"],
                             row["scene"]["mass"], row["scene"]["friction"], *row["peak_force"], row["attempt"]])
        payloads["results.csv"] = ("\ufeff" + s.getvalue()).encode()
        for scene in job["scenes"]:
            name = f'models/{scene["id"]}.xml'
            saved = self.root / run_id / name
            data = saved.read_bytes() if saved.exists() else model_xml(scene).encode()
            expected = job.get("model_hashes", {}).get(scene["id"])
            if expected is None:
                expected = next((t["model_sha256"] for t in job["trials"] if t["scene_id"] == scene["id"]), None)
            if expected and hashlib.sha256(data).hexdigest() != expected:
                raise ValueError("模型文件与试次校验值不匹配")
            payloads[name] = data
        for attempt in job["attempts"]:
            if attempt.get("file"):
                path = self.root / run_id / attempt["file"]
                payloads[attempt["file"]] = path.read_bytes()
        rows = "".join(f"<tr><td>{html.escape(r['scene_id'])}</td><td>{POLICIES[r['policy']]}</td><td>{r['label']}</td><td>{r['duration']:.2f} 秒</td></tr>" for r in job["trials"])
        totals = "".join(f'<p>{POLICIES[p]}　{g["successes"]} 次成功 / {g["planned"]} 次计划　成功率 '+(f'{g["rate"]:.1%}' if g['rate'] is not None else '等待批次完成')+'</p>' for p,g in job['summary']['groups'].items())
        complete = "完整评测结果" if job["summary"]["complete"] else "未完成批次，仅供过程查看"
        payloads["report.html"] = f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>动作实验报告</title>
<style>body{{font:16px/1.7 system-ui;max-width:900px;margin:48px auto;padding:0 24px;color:#20241f}}table{{border-collapse:collapse;width:100%}}td,th{{padding:10px;border-bottom:1px solid #ddd;text-align:left}}h1{{font-size:30px}}small{{color:#666}}</style>
<h1>拿杯子动作评测</h1><p>{complete} · {job['id']}</p><p>MuJoCo {job['mujoco']} · {len(job['scenes'])} 个场景 · {len(job['trials'])} 个有效试次</p>
<p>这是三轴夹爪与简化杯形刚体的仿真结果。LingBot-Touch 未接入，结论仅适用于本批冻结条件。</p>
{totals}<p>两组各使用相同的 {len(job['scenes'])} 个场景作为分母，任务失败计入结果。</p>
<p>配置校验值 <small>{job['config_sha256']}</small></p><table><tr><th>场景</th><th>控制方式</th><th>结果</th><th>耗时</th></tr>{rows}</table></html>'''.encode()
        manifest = {"schema_version": 1, "run_id": run_id, "generated": now(),
                    "files": {name: {"sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)} for name,data in payloads.items()}}
        payloads["manifest.json"] = json.dumps(manifest, ensure_ascii=False, indent=2).encode()
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
            for name, data in payloads.items():
                z.writestr(name, data)
        return buf.getvalue()


class Handler(BaseHTTPRequestHandler):
    server_version = "TouchBench/1.3"

    def log_message(self, *_):
        pass

    @property
    def store(self):
        return self.server.store

    def send(self, value, status=200, mime="application/json; charset=utf-8", filename=None):
        body = json.dumps(value, ensure_ascii=False, allow_nan=False).encode() if not isinstance(value, bytes) else value
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data: blob:; media-src 'self' blob:; frame-ancestors 'none'")
        if filename:
            self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def valid_origin(self):
        port = self.server.server_port
        hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
        origin = self.headers.get("Origin")
        return self.headers.get("Host") in hosts and (origin is None or origin in {f"http://{h}" for h in hosts})

    def send_media(self, path, mime):
        size = path.stat().st_size
        start, end, status = 0, size-1, 200
        if self.headers.get("Range"):
            m = re.fullmatch(r"bytes=(\d*)-(\d*)", self.headers["Range"])
            if not m or not any(m.groups()):
                return self.send({"error": "无效的媒体范围"}, 416)
            a, b = m.groups()
            start = int(a) if a else max(0, size-int(b))
            end = min(int(b), size-1) if a and b else size-1
            if start > end or start >= size:
                return self.send({"error": "媒体范围超出文件"}, 416)
            status = 206
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(end-start+1))
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("X-Content-Type-Options", "nosniff")
        if status == 206:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.end_headers()
        try:
            with path.open("rb") as f:
                f.seek(start)
                remaining = end-start+1
                while remaining:
                    chunk = f.read(min(65536, remaining))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    remaining -= len(chunk)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def do_GET(self):
        if not self.valid_origin():
            return self.send({"error": "仅允许本机访问"}, 403)
        path = urlparse(self.path).path
        query = parse_qs(urlparse(self.path).query)
        try:
            if path == "/api/meta":
                return self.send({"engine": ENGINE_VERSION, "mujoco": mujoco.__version__, "rules": RULES,
                                  "default_config": validate_config({}), "lingbot": "planned",
                                  "schema_version": 1, "app_version": "1.3.0", "vision": public_config()})
            if path == "/api/vision/config":
                return self.send(public_config())
            if path == "/model-guide":
                return self.send((ROOT/"docs"/"模型选型与Episode迭代.html").read_bytes(), mime="text/html; charset=utf-8")
            if path == "/case-report":
                return self.send((ROOT/"docs"/"三个通用物体实测报告.html").read_bytes(), mime="text/html; charset=utf-8")
            if path == "/validation-public-cases.json":
                return self.send((ROOT/"docs"/"validation-public-cases.json").read_bytes(), mime="application/json; charset=utf-8")
            if path == "/model-guide.css":
                return self.send((ROOT/"docs"/"model-guide.css").read_bytes(), mime="text/css; charset=utf-8")
            if path == "/api/captures":
                return self.send(self.store.inspection.list())
            if path == "/api/examples":
                return self.send(self.store.examples())
            if path == "/api/episodes":
                return self.send(self.store.episodes.list(query.get("capture_id", [None])[0]))
            episode = re.fullmatch(r"/api/episodes/([a-f0-9]{12})(?:/frames/(w\d+f\d+))?", path)
            if episode:
                if episode[2]:
                    frame = self.store.episodes.frame(episode[1], episode[2])
                    return self.send_media(frame, "image/jpeg" if frame.suffix == ".jpg" else "image/png")
                return self.send(self.store.episodes.view(self.store.episodes.read(episode[1])))
            if path in ("/api/badcases", "/api/badcases/export"):
                cases = self.store.episodes.cases()
                return self.send({"schema_version": 1, "cases": cases} if path.endswith("export") else cases,
                                 filename="touchbench-badcases.json" if path.endswith("export") else None)
            capture = re.fullmatch(r"/api/captures/([a-f0-9]{12})(?:/(media|export)|/frames/([a-f0-9]{12}))?", path)
            if capture:
                rid, action, frame_id = capture.groups()
                records = self.store.inspection
                if action == "export":
                    return self.send(records.export(rid), mime="application/zip", filename=f"capture-{rid}.zip")
                record = records.get(rid)
                if action == "media":
                    return self.send_media(records.record_path(rid).parent/record["file"], record["mime"])
                if frame_id:
                    result = next(r for r in record["analyses"]+record.get("preflights", []) if r["id"] == frame_id)
                    image_path = records.record_path(rid).parent/result["image_file"]
                    return self.send_media(image_path, "image/jpeg" if image_path.suffix == ".jpg" else "image/png")
                return self.send(record)
            if path == "/api/runs":
                return self.send(self.store.list())
            quality = re.fullmatch(r"/api/runs/([a-f0-9]{12})/quality", path)
            if quality:
                return self.send(self.store.quality(quality[1], query.get("purpose", ["analysis"])[0]))
            m = re.fullmatch(r"/api/runs/([a-f0-9]{12})(?:/(export|trials)/(S\d{3}-(?:fixed|feedback))|/(export))?", path)
            if m:
                run_id, action, slot, export = m.groups()
                if export:
                    return self.send(self.store.export(run_id, query.get("purpose", ["analysis"])[0]), mime="application/zip", filename=f"touchbench-{run_id}.zip")
                if action == "trials":
                    trial = self.store.trial(run_id, slot)
                    trial.pop("trace", None)
                    trial.pop("trace_columns", None)
                    return self.send(trial)
                with self.store.lock:
                    return self.send(self.store.view(self.store.jobs[run_id]))
            files = {"/": ("index.html", "text/html; charset=utf-8"), "/app.js": ("app.js", "text/javascript; charset=utf-8"),
                     "/review.js": ("review.js", "text/javascript; charset=utf-8"),
                     "/episode.js": ("episode.js", "text/javascript; charset=utf-8"),
                     "/style.css": ("style.css", "text/css; charset=utf-8")}
            if path in files:
                file, mime = files[path]
                return self.send((ROOT/"static"/file).read_bytes(), mime=mime)
            return self.send({"error": "页面不存在"}, 404)
        except (KeyError, StopIteration, FileNotFoundError):
            return self.send({"error": "记录不存在"}, 404)
        except ValueError as exc:
            return self.send({"error": str(exc)}, 400)
        except Exception:
            return self.send({"error": "读取失败，请检查本地数据后重试"}, 500)

    def do_POST(self):
        if not self.valid_origin():
            return self.send({"error": "请求来源不匹配"}, 403)
        parsed = urlparse(self.path)
        path = parsed.path
        if path == "/api/captures/import":
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= MAX_MEDIA_BYTES:
                    raise ValueError("素材需在 100 MB 以内")
                query = parse_qs(parsed.query)
                name, meta = query.get("name", [""])[0], json.loads(query.get("meta", ["{}"]) [0])
                raw = self.rfile.read(length)
                if len(raw) != length:
                    raise ValueError("素材上传不完整，请重试")
                return self.send(self.store.inspection.create(name, raw, meta), 201)
            except (ValueError, TypeError) as exc:
                return self.send({"error": str(exc)}, 400)
        if self.headers.get("Content-Type", "").split(";")[0] != "application/json":
            return self.send({"error": "请求须使用 JSON"}, 415)
        try:
            length = int(self.headers.get("Content-Length", "0"))
            limit = 16*1024*1024 if re.fullmatch(r"/api/(?:captures/[a-f0-9]{12}/(?:telemetry|analyze|scene)|episodes/[a-f0-9]{12}/window)", path) else 8192
            if not 0 < length <= limit:
                return self.send({"error": "请求大小无效"}, 400)
            def reject_constant(value):
                raise ValueError("JSON 不支持 NaN 或 Infinity")
            payload = json.loads(self.rfile.read(length), parse_constant=reject_constant)
            if not isinstance(payload, dict):
                raise ValueError("请求内容无效")
            phase = re.fullmatch(r"/api/captures/([a-f0-9]{12})/(task|scene|episodes)", path)
            if phase:
                rid, action = phase.groups()
                return self.send({"task": self.store.episodes.task, "scene": self.store.episodes.scene,
                                  "episodes": self.store.episodes.create}[action](rid, payload))
            episode = re.fullmatch(r"/api/episodes/([a-f0-9]{12})/(window|finish)", path)
            if episode:
                return self.send(self.store.episodes.window(episode[1], payload) if episode[2] == "window" else self.store.episodes.finish(episode[1]))
            badcase = re.fullmatch(r"/api/badcases/([a-f0-9]{16})/review", path)
            if badcase:
                return self.send(self.store.episodes.review_case(badcase[1], payload))
            capture = re.fullmatch(r"/api/captures/([a-f0-9]{12})/(settings|bookmark|decision|telemetry|analyze)", path)
            if capture:
                rid, action = capture.groups()
                if action == "analyze":
                    return self.send(self.store.inspection.vision(rid, payload))
                return self.send(self.store.inspection.update(rid, action, payload))
            review = re.fullmatch(r"/api/runs/([a-f0-9]{12})/inspection", path)
            if review:
                return self.send(self.store.annotate(review[1], payload))
            if path == "/api/runs":
                return self.send(self.store.create(payload.get("config", {}), payload.get("request_id")), 201)
            m = re.fullmatch(r"/api/runs/([a-f0-9]{12})/(cancel|resume|review)", path)
            if m:
                run_id, action = m.groups()
                if action == "cancel":
                    return self.send(self.store.cancel(run_id))
                if action == "resume":
                    return self.send(self.store.start(run_id))
                return self.send(self.store.review(run_id, payload.get("slot"), payload.get("note")))
            return self.send({"error": "操作不存在"}, 404)
        except (KeyError, StopIteration, FileNotFoundError):
            return self.send({"error": "实验不存在"}, 404)
        except VisionUnavailable as exc:
            return self.send({"error": str(exc)}, 503)
        except (ValueError, TypeError) as exc:
            return self.send({"error": str(exc)}, 400)
        except Exception:
            return self.send({"error": "保存失败，已有记录保留，请重试"}, 500)


def main():
    parser = argparse.ArgumentParser(description="拿杯子动作实验室")
    parser.add_argument("--port", type=int, default=8873)
    parser.add_argument("--open", action="store_true")
    args = parser.parse_args()
    for port in range(args.port, min(65536, args.port+20)):
        try:
            server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
            break
        except OSError:
            if port == min(65536, args.port+20)-1:
                raise
    server.store = Store()
    print(f"动作实验室已启动 http://127.0.0.1:{server.server_port}", flush=True)
    if args.open:
        threading.Timer(.5, lambda:webbrowser.open(f"http://127.0.0.1:{server.server_port}")).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.store.cancel_flag.set()
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
