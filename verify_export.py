"""Verify an exported evidence pack without extracting untrusted paths."""
import argparse
import gzip
import hashlib
import json
import zipfile
from engine import summarize


def verify(path):
    with zipfile.ZipFile(path) as z:
        manifest = json.loads(z.read("manifest.json"))
        if set(z.namelist()) != set(manifest["files"]) | {"manifest.json"}:
            raise ValueError("包内文件清单不一致")
        for name, spec in manifest["files"].items():
            data = z.read(name)
            if len(data) != spec["bytes"] or hashlib.sha256(data).hexdigest() != spec["sha256"]:
                raise ValueError(f"文件校验失败 {name}")
        job = json.loads(z.read("experiment.json"))
        trials = []
        for record in job["trials"]:
            trial = json.loads(gzip.decompress(z.read(record["file"])))
            if trial["id"] != record["id"] or trial["result"] != record["result"]:
                raise ValueError("有效试次映射不一致")
            model = z.read(f'models/{trial["scene_id"]}.xml')
            if hashlib.sha256(model).hexdigest() != trial["model_sha256"]:
                raise ValueError("模型版本不一致")
            if not trial["frames"] or not trial["trace"]:
                raise ValueError("轨迹缺失")
            trials.append(trial)
        summary = summarize(trials, len(job["scenes"]))
        if summary != job["summary"]:
            raise ValueError("重算结果与报告不一致")
        return {"run_id": job["id"], "verified_files": len(manifest["files"]), "summary": summary}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("archive")
    args = parser.parse_args()
    print(json.dumps(verify(args.archive), ensure_ascii=False, indent=2))
