"""Durable capture media, point bookmarks, review decisions and vision evidence."""
from __future__ import annotations

import hashlib
import io
import json
import os
from pathlib import Path
import threading
import uuid
import zipfile
from datetime import datetime, timezone

from quality import LABELS, assess_capture, number, validate_telemetry
from vision import analyze, decode_image

MAX_MEDIA_BYTES = 100 * 1024 * 1024


def timestamp():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    os.replace(temp, path)


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def with_decision(automatic, annotations):
    result = dict(automatic)
    latest = annotations.get("decisions", [])[-1:]
    decision = latest[0] if latest and latest[0].get("assessment_key") == digest(automatic) else None
    chosen = decision["status"] if decision and decision["status"] != "auto" else automatic["status"]
    result.update({"effective_status": chosen, "effective_label": LABELS[chosen],
                   "decision": decision, "decision_stale": bool(latest and not decision),
                   "decision_source": "人工复核" if decision and decision["status"] != "auto" else "规则建议"})
    return result


def validate_time(value, duration):
    if not number(value) or not 0 <= value <= duration+.001:
        raise ValueError("时间点必须位于当前记录的范围内")
    return round(min(value, duration), 4)


def add_bookmark(record, value, duration, note):
    value = validate_time(value, duration)
    if not isinstance(note, str) or not 1 <= len(note.strip()) <= 200:
        raise ValueError("请填写 1 至 200 字的定点备注")
    if len(record.get("bookmarks", [])) >= 500:
        raise ValueError("本条记录的定点已达 500 条，请导出后另建记录")
    record.setdefault("bookmarks", []).append({"id": uuid.uuid4().hex[:12], "t": value,
                                               "note": note.strip(), "at": timestamp()})


def add_decision(record, automatic, status, reason):
    if status not in (*LABELS, "auto"):
        raise ValueError("无效的复核结论")
    if not isinstance(reason, str) or not 1 <= len(reason.strip()) <= 1000:
        raise ValueError("请填写复核依据，最多 1000 字")
    record.setdefault("decisions", []).append({"status": status, "reason": reason.strip(),
                                              "at": timestamp(), "assessment_key": digest(automatic)})


class InspectionStore:
    def __init__(self, root):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self.vision_lock = threading.Lock()

    def simulation_path(self, run_id, slot):
        return self.root / "simulation" / run_id / (slot + ".json")

    def simulation(self, run_id, slot):
        with self.lock:
            path = self.simulation_path(run_id, slot)
            return json.loads(path.read_text()) if path.exists() else {"bookmarks": [], "decisions": []}

    def annotate_simulation(self, run_id, trial, automatic, payload):
        with self.lock:
            record = self.simulation(run_id, trial["id"])
            if payload.get("kind") == "bookmark":
                add_bookmark(record, payload.get("t"), trial["duration"], payload.get("note"))
            elif payload.get("kind") == "decision":
                add_decision(record, automatic, payload.get("status"), payload.get("reason"))
            else:
                raise ValueError("未知复核操作")
            dump(self.simulation_path(run_id, trial["id"]), record)
            return record

    def record_path(self, rid):
        if not isinstance(rid, str) or len(rid) != 12 or any(c not in "0123456789abcdef" for c in rid):
            raise ValueError("素材编号无效")
        return self.root / "captures" / rid / "record.json"

    def read(self, rid):
        return json.loads(self.record_path(rid).read_text(encoding="utf-8"))

    def telemetry(self, record):
        path = self.record_path(record["id"]).parent / record.get("telemetry_file", "telemetry.json")
        return json.loads(path.read_text()) if path.exists() else None

    def view(self, record):
        value = json.loads(json.dumps(record))
        value["quality"] = with_decision(assess_capture(value, self.telemetry(value)), value)
        value["media_url"] = f'/api/captures/{value["id"]}/media'
        return value

    def get(self, rid):
        with self.lock:
            return self.view(self.read(rid))

    def list(self):
        with self.lock:
            output = []
            for path in (self.root / "captures").glob("*/record.json"):
                try:
                    r = self.view(json.loads(path.read_text()))
                    output.append({k:r[k] for k in ("id", "name", "kind", "created", "purpose", "quality")}
                                  | {"task":r.get("task"),"preflights":r.get("preflights",[])})
                except (OSError, ValueError, KeyError):
                    continue
            return sorted(output, key=lambda r:r["created"], reverse=True)

    def create(self, name, raw, meta):
        if not raw or len(raw) > MAX_MEDIA_BYTES:
            raise ValueError("素材需在 100 MB 以内；较长视频请先分段")
        if not isinstance(name, str) or not 1 <= len(name) <= 240:
            raise ValueError("文件名无效")
        if raw.startswith(b"\xff\xd8\xff"):
            kind, mime, suffix = "image", "image/jpeg", ".jpg"
        elif raw.startswith(b"\x89PNG\r\n\x1a\n"):
            kind, mime, suffix = "image", "image/png", ".png"
        elif len(raw) > 12 and raw[4:8] == b"ftyp":
            kind, mime, suffix = "video", "video/mp4", ".mp4"
        elif raw.startswith(b"\x1a\x45\xdf\xa3"):
            kind, mime, suffix = "video", "video/webm", ".webm"
        else:
            raise ValueError("支持 JPEG、PNG、MP4/MOV 与 WebM；当前文件格式无法识别")
        if not isinstance(meta, dict) or not all(number(meta.get(k)) for k in ("width", "height", "duration")):
            raise ValueError("素材信息缺失，请重新选择文件")
        if not (1 <= meta["width"] <= 16384 and 1 <= meta["height"] <= 16384 and 0 <= meta["duration"] <= 7200):
            raise ValueError("画面尺寸或时长不在支持范围内（最长 2 小时）")
        if kind == "video" and meta["duration"] <= 0:
            raise ValueError("视频时长无效")
        record = {"id": uuid.uuid4().hex[:12], "name": Path(name).name, "kind": kind,
                  "mime": mime, "file": "media"+suffix, "sha256": hashlib.sha256(raw).hexdigest(),
                  "bytes": len(raw), "created": timestamp(), "purpose": "visual", "target": "",
                  "media": {k:meta[k] for k in ("width", "height", "duration")},
                  "visual_checks": {}, "bookmarks": [], "decisions": [], "analyses": []}
        record["media"].update({"decoded": meta.get("decoded") is True, "metadata_source": "浏览器解码读取"})
        with self.lock:
            folder = self.record_path(record["id"]).parent
            folder.mkdir(parents=True)
            (folder / record["file"]).write_bytes(raw)
            dump(folder / "record.json", record)
        return self.view(record)

    def update(self, rid, action, payload):
        with self.lock:
            record = self.read(rid)
            if action == "settings":
                if payload.get("purpose") not in ("visual", "motion"):
                    raise ValueError("请选择视觉复核或动作训练用途")
                target = payload.get("target", "")
                if not isinstance(target, str) or len(target) > 200:
                    raise ValueError("目标物体提示最多 200 字")
                checks = payload.get("visual_checks", {})
                if not isinstance(checks, dict) or any(k not in ("visibility", "sharpness", "lighting") or v not in ("unknown", "pass", "fail") for k,v in checks.items()):
                    raise ValueError("画面检查选项无效")
                record.update({"purpose": payload["purpose"], "target": target.strip(), "visual_checks": checks})
            elif action == "bookmark":
                add_bookmark(record, payload.get("t"), record["media"]["duration"], payload.get("note"))
            elif action == "decision":
                add_decision(record, assess_capture(record, self.telemetry(record)), payload.get("status"), payload.get("reason"))
            elif action == "telemetry":
                if record["kind"] != "video":
                    raise ValueError("请为连续视频关联动作记录")
                data = validate_telemetry(payload, record["media"]["duration"])
                name = f"telemetry/{uuid.uuid4().hex[:12]}.json"
                dump(self.record_path(rid).parent / name, data)
                # Immutable versions keep the evidence behind earlier decisions available.
                if record.get("telemetry_summary") and not record.get("telemetry_history"):
                    record["telemetry_history"] = [{**record["telemetry_summary"], "file": "telemetry.json"}]
                record["telemetry_file"] = name
                record["telemetry_summary"] = {"samples": len(data["samples"]),
                                               "sha256": digest(data), "imported": timestamp()}
                record.setdefault("telemetry_history", []).append({**record["telemetry_summary"], "file": name})
            else:
                raise ValueError("未知素材操作")
            record["updated"] = timestamp()
            dump(self.record_path(rid), record)
            return self.view(record)

    def vision(self, rid, payload):
        with self.lock:
            record = self.read(rid)
            t = validate_time(payload.get("t"), record["media"]["duration"])
            data_url = payload.get("image")
            raw, mime = decode_image(data_url)
        # Serialize calls to prevent accidental multiple paid analyses.
        if not self.vision_lock.acquire(blocking=False):
            raise ValueError("已有画面正在分析，请稍后再试")
        try:
            result = analyze(data_url, record["target"])
            aid = uuid.uuid4().hex[:12]
            name = f"frames/{aid}" + (".jpg" if mime == "image/jpeg" else ".png")
            result.update({"id": aid, "t": t, "at": timestamp(), "image_sha256": hashlib.sha256(raw).hexdigest(),
                           "image_file": name, "source_sha256": record["sha256"],
                           "frame_source": "浏览器解码的选定画面", "target_hint": record["target"]})
            with self.lock:
                record = self.read(rid)
                image = self.record_path(rid).parent / name
                image.parent.mkdir(exist_ok=True)
                image.write_bytes(raw)
                record["analyses"].append(result)
                dump(self.record_path(rid), record)
            return self.view(record)
        finally:
            self.vision_lock.release()

    def export(self, rid):
        with self.lock:
            record = self.get(rid)
            folder = self.record_path(rid).parent
            payloads = {"review.json": json.dumps(record, ensure_ascii=False, indent=2).encode(),
                        record["file"]: (folder / record["file"]).read_bytes()}
            current_telemetry = folder / record.get("telemetry_file", "telemetry.json")
            if current_telemetry.exists():
                payloads["telemetry.json"] = current_telemetry.read_bytes()
            for version in record.get("telemetry_history", []):
                name = version["file"]
                # Legacy current-file names must not overwrite the new current alias.
                export_name = "telemetry/legacy.json" if name == "telemetry.json" else name
                payloads[export_name] = (folder/name).read_bytes()
            for result in record["analyses"]+record.get("preflights",[]):
                payloads[result["image_file"]] = (folder/result["image_file"]).read_bytes()
            if hasattr(self, "episodes"):
                payloads.update(self.episodes.export_files(rid))
        payloads["manifest.json"] = json.dumps({"schema_version": 1, "capture_id": rid,
            "files": {k:{"bytes": len(v), "sha256": hashlib.sha256(v).hexdigest()} for k,v in payloads.items()}}, indent=2).encode()
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
            for name, data in payloads.items():
                z.writestr(name, data)
        return buf.getvalue()
