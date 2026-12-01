"""Explainable data checks. Execution failure is not recording failure."""
from __future__ import annotations

import math
import statistics

QUALITY_VERSION = "review-1.0"
LABELS = {"usable": "可用", "review": "待复核", "recapture": "需补采"}


def number(value):
    return isinstance(value, (float, int)) and not isinstance(value, bool) and math.isfinite(value)


def vector(value, size=None):
    return isinstance(value, list) and bool(value) and (size is None or len(value) == size) and all(number(x) for x in value)


def issue(code, message, action, level="recapture", t=None):
    return {"code": code, "message": message, "action": action, "level": level,
            "t": round(t, 4) if number(t) else None}


def assessment(issues, usage, facts=None):
    status = "recapture" if any(x["level"] == "recapture" for x in issues) else "review" if issues else "usable"
    return {"version": QUALITY_VERSION, "status": status, "label": LABELS[status],
            "issues": issues, "usage": usage, "facts": facts or {},
            "scope": "规则初筛，不等于训练效果或实机安全认证"}


def assess_trial(trial, expected_hash=None, purpose="analysis"):
    if purpose not in ("analysis", "demonstration"):
        raise ValueError("未知数据用途")
    issues = []
    frames, trace = trial.get("frames", []), trial.get("trace", [])
    duration = trial.get("duration")
    if not number(duration) or duration <= 0:
        issues.append(issue("duration", "记录时长无效", "重新运行并检查记录是否完整"))
    if expected_hash and expected_hash != trial.get("model_sha256"):
        issues.append(issue("model", "轨迹与冻结模型不一致", "检查模型来源，并用冻结模型重新运行"))
    valid_frames = isinstance(frames, list) and bool(frames) and all(
        isinstance(f, dict) and number(f.get("t")) and f["t"] >= 0 and
        all(vector(f.get(key), size) for key, size in
            (("cup", 3), ("quat", 4), ("gripper", 5), ("force", 2), ("touch", 2), ("ctrl", 5))) for f in frames)
    if not valid_frames:
        issues.append(issue("frames", "回放帧缺失或包含无效数值", "补齐位姿、控制量与接触力记录"))
    else:
        times = [f["t"] for f in frames]
        gaps = [b-a for a, b in zip(times, times[1:])]
        if any(g < -1e-8 for g in gaps):
            issues.append(issue("frame_order", "回放时间戳倒退", "修复时间基准并重新记录"))
        if gaps and max(gaps) > .0601:
            i = gaps.index(max(gaps))
            issues.append(issue("frame_gap", f"回放记录存在 {max(gaps):.3f} 秒间断", "补采缺失时间段，保留前后动作", t=times[i]))
        if times[0] > .0601 or (number(duration) and abs(times[-1]-duration) > .025):
            issues.append(issue("frame_boundary", "回放未覆盖开始或结束时刻", "补齐首尾记录", t=times[-1]))
    columns = trial.get("trace_columns", [])
    valid_trace = (isinstance(columns, list) and len(columns) > 5 and columns[0] == "time_s"
                   and all(f"ctrl_{i}" in columns for i in range(5)) and isinstance(trace, list) and bool(trace)
                   and all(vector(row, len(columns)) for row in trace))
    if not valid_trace:
        issues.append(issue("trace", "原始状态与动作记录缺失或损坏", "重新导出或重新采集原始记录"))
    else:
        times = [row[0] for row in trace]
        gaps = [b-a for a, b in zip(times, times[1:])]
        if any(g <= 0 for g in gaps):
            issues.append(issue("trace_order", "原始记录的时间戳重复或倒退", "核对采集时钟并重采"))
        if gaps and max(gaps) > .0041:
            i = gaps.index(max(gaps))
            issues.append(issue("trace_gap", f"原始记录存在 {max(gaps):.3f} 秒间断", "按原定 2 ms 仿真步重新记录", t=times[i]))
        if times[0] < 0 or times[0] > .0041 or (number(duration) and abs(times[-1]-duration) > .0041):
            issues.append(issue("trace_boundary", "原始记录未覆盖开始或终止时刻", "补齐首尾状态", t=times[-1]))
    events = trial.get("events", [])
    if not isinstance(events, list) or not events or any(
            not isinstance(e, dict) or not number(e.get("t")) or e["t"] < 0 or
            (number(duration) and e["t"] > duration+.005) for e in events):
        issues.append(issue("events", "事件时间或事件记录无效", "核对事件与动作时间基准"))
    elif not any(e.get("type") == "terminal" for e in events):
        issues.append(issue("terminal", "缺少结束事件", "补齐完整动作结束记录"))
    if trial.get("result") in ("unstable", "cancelled"):
        issues.append(issue("interrupted", "仿真异常或记录已取消", "修复异常后重新运行", t=duration))
    success = trial.get("success") is True
    if purpose == "demonstration" and not success:
        issues.append(issue("need_success", "当前用途要求成功示范，此条为失败动作", "同条件补采成功示范；保留本条用于失败分析", t=duration))
    usage = "成功示范候选及动作分析" if success else "失败分析与错误定位；不作为成功示范"
    return assessment(issues, usage, {"frames": len(frames) if isinstance(frames, list) else 0,
                                      "samples": len(trace) if isinstance(trace, list) else 0,
                                      "duration": duration if number(duration) else None, "purpose": purpose,
                                      "record_sha256": trial.get("record_sha256"),
                                      "source": "MuJoCo 仿真记录"})


def validate_telemetry(data, duration):
    if not isinstance(data, dict):
        raise ValueError("动作记录须为 JSON 对象")
    rows = data.get("samples")
    if not isinstance(rows, list) or not 2 <= len(rows) <= 100000:
        raise ValueError("动作记录需要 2 至 100000 条 samples")
    sizes = None
    previous = -1.0
    for row in rows:
        if not isinstance(row, dict) or not number(row.get("t")) or not 0 <= row["t"] <= duration+.1:
            raise ValueError("动作时间须为相对视频起点的秒数，且位于视频范围内")
        if row["t"] <= previous:
            raise ValueError("动作时间戳必须严格递增")
        previous = row["t"]
        if not vector(row.get("action")) or not vector(row.get("state")):
            raise ValueError("每条记录须包含有效的 action 和 state 数值数组")
        current = (len(row["action"]), len(row["state"]))
        if max(current) > 512 or (sizes and current != sizes):
            raise ValueError("动作与状态维度必须保持一致，且各不超过 512")
        sizes = current
    for field in ("action_description", "state_description", "clock_alignment"):
        if not isinstance(data.get(field, ""), str) or len(data.get(field, "")) > 1000:
            raise ValueError("动作记录的语义说明格式无效")
    return {"samples": rows, **{k: data.get(k, "").strip() for k in
                                ("action_description", "state_description", "clock_alignment")}}


def assess_capture(record, telemetry=None):
    issues = []
    purpose, kind = record.get("purpose", "visual"), record["kind"]
    meta = record.get("media", {})
    if not meta.get("decoded"):
        issues.append(issue("decode", "尚未成功解码画面", "打开素材检查播放情况；损坏或不支持的文件请转为 MP4/H.264 或 PNG/JPEG", "review"))
    if meta.get("width", 0) < 480 or meta.get("height", 0) < 360:
        issues.append(issue("resolution", "画面尺寸偏小，纹理细节可能不足", "补拍目标物体近景，建议至少 480×360", "review"))
    # Deliberately do not claim that metadata alone establishes sharpness or visibility.
    visual_checks = record.get("visual_checks", {})
    for key, message, action in (
        ("visibility", "目标物体清晰可见尚未确认", "在动作关键点检查遮挡，并确认目标物体可见"),
        ("sharpness", "纹理清晰度尚未确认", "放大检查纹理；模糊时补拍稳定近景"),
        ("lighting", "曝光与反光情况尚未确认", "确认细节没有被过暗、过曝或反光遮住")):
        if visual_checks.get(key) != "pass":
            failed = visual_checks.get(key) == "fail"
            issues.append(issue(key, message.replace("尚未确认", "未通过检查") if failed else message,
                                action, "recapture" if failed else "review"))
    if purpose == "motion":
        if kind != "video":
            issues.append(issue("motion_video", "单张图片不包含连续动作", "补采从动作开始到结束的连续视频与同步动作记录"))
        if not telemetry:
            issues.append(issue("telemetry", "缺少同步动作与状态记录", "先补充已有的同步记录；未录制时重新采集视频、动作和状态"))
        else:
            rows = telemetry["samples"]
            times = [r["t"] for r in rows]
            gaps = [b-a for a,b in zip(times,times[1:])]
            median = statistics.median(gaps)
            if median > .2:
                issues.append(issue("sparse_samples", "动作采样稀疏，可能遗漏关键变化", "核对任务所需采样频率；当前规则不能确认该频率足够", "review"))
            if max(gaps) > max(.2, median*3):
                i = gaps.index(max(gaps))
                issues.append(issue("sample_gap", f"动作记录存在 {max(gaps):.3f} 秒间断", "复核间断原因，必要时补采该段及前后动作", t=times[i]))
            tolerance = max(.1, median*2)
            if times[0] > tolerance or meta.get("duration",0)-times[-1] > tolerance:
                issues.append(issue("coverage", "动作记录未覆盖完整视频时段", "核对起止时间，补齐对应动作记录", t=times[-1]))
            if not all(telemetry.get(k) for k in ("action_description", "state_description", "clock_alignment")):
                issues.append(issue("semantics", "动作含义、单位或同步依据不完整", "补全动作/状态说明和时间对齐方法", "review"))
    return assessment(issues, "视觉物体与纹理分析候选" if purpose == "visual" else "动作数据候选，训练效果需另行验证",
                      {"source": "用户导入素材", "purpose": purpose, "kind": kind,
                       "media_sha256": record.get("sha256"), "target": record.get("target", ""),
                       "telemetry_sha256": record.get("telemetry_summary", {}).get("sha256"),
                       "samples": len(telemetry["samples"]) if telemetry else 0,
                       "duration": meta.get("duration", 0)})
