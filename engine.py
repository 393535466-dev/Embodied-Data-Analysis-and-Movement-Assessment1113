"""Deterministic CPU MuJoCo pick/place experiments. No learned policy or fake scores."""
from __future__ import annotations

import hashlib
import json
import math
from typing import Callable

import mujoco
import numpy as np

ENGINE_VERSION = "lite-1.0.1"
DT = 0.002
CONTROL_STEPS = 10
RADIUS, HALF_HEIGHT = 0.035, 0.045
TARGET = [0.25, 0.0]
TARGET_HALF = 0.065
RULES = {
    "contact_on_n": 0.3, "contact_off_n": 0.15, "contact_hold_s": 0.04,
    "lift_height_m": 0.012, "stable_s": 1.0, "tilt_deg": 10,
    "linear_speed_m_s": 0.015, "angular_speed_rad_s": 0.15,
    "max_time_s": 12.0, "fixed_close_m": 0.029,
    "feedback_adjust_m": 0.041, "feedback_min_force_n": 4.0,
}
LABELS = {"success": "成功", "drop": "搬运掉落", "empty_grasp": "未接触到杯子", "lift_failed": "抬升失败",
          "timeout": "动作超时", "tilt": "杯体倾倒", "off_target": "放置偏移",
          "unstable": "仿真异常", "cancelled": "已取消"}
POLICIES = {"fixed": "固定闭合", "feedback": "接触反馈"}


def canonical_hash(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def validate_config(raw: dict) -> dict:
    if not isinstance(raw, dict):
        raise ValueError("实验配置应为对象")
    mode = raw.get("mode", "quick")
    if mode not in ("quick", "full"):
        raise ValueError("请选择快速评测或完整评测")
    seed = raw.get("seed", 42)
    if type(seed) is not int or not 0 <= seed <= 2**31 - 1:
        raise ValueError("种子应为 0 到 2147483647 的整数")
    values = {}
    for key, default, bounds in [("friction_low", .18, (.05, 1.5)),
                                  ("friction_high", .65, (.05, 1.5)),
                                  ("mass_low", .08, (.03, .4)),
                                  ("mass_high", .16, (.03, .4))]:
        v = raw.get(key, default)
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
            raise ValueError("质量和摩擦系数须为有限数字")
        if not bounds[0] <= v <= bounds[1]:
            raise ValueError(f"{key} 超出允许范围 {bounds[0]} 到 {bounds[1]}")
        values[key] = float(v)
    if values["mass_low"] >= values["mass_high"] or values["friction_low"] >= values["friction_high"]:
        raise ValueError("低档数值须小于高档数值")
    return {"mode": mode, "seed": seed, **values}


def scenes_for(config: dict) -> list[dict]:
    rng = np.random.default_rng(config["seed"])
    scenes = []
    offsets = [("居中", -.001, .001), ("轻微偏移", .003, .006), ("明显偏移", .009, .012)]
    for mu in [config["friction_low"], config["friction_high"]]:
        for mass in [config["mass_low"], config["mass_high"]]:
            for label, lo, hi in offsets:
                for repetition in range(10 if config["mode"] == "full" else 1):
                    x, y = float(rng.uniform(-.002, .002)), float(rng.uniform(lo, hi))
                    if repetition % 2:
                        y *= -1
                    scenes.append({"id": f"S{len(scenes)+1:03d}", "friction": mu,
                                   "mass": mass, "offset_label": label,
                                   "initial_pos": [x, y, HALF_HEIGHT + .001],
                                   "initial_quat": [1, 0, 0, 0], "repeat": repetition})
    return scenes


def model_xml(scene: dict) -> str:
    x, y, z = scene["initial_pos"]
    mu, mass = scene["friction"], scene["mass"]
    # A cylinder deliberately approximates cup contact geometry. No grasp welds.
    return f'''<mujoco model="touchbench_cartesian_gripper">
  <compiler angle="radian"/>
  <option timestep="{DT}" integrator="implicitfast" cone="elliptic" iterations="50"/>
  <default><geom solref="0.006 1" solimp="0.95 0.99 0.001" friction="{mu} 0.005 0.0001" condim="4"/>
    <joint damping="2" armature="0.01"/></default>
  <worldbody>
    <geom name="table" type="plane" size="0.65 0.4 0.02" rgba="0.82 0.83 0.82 1"/>
    <body name="carriage" pos="0 0 0" gravcomp="1">
      <joint name="x" type="slide" axis="1 0 0" range="-0.1 0.4" damping="15"/>
      <joint name="y" type="slide" axis="0 1 0" range="-0.1 0.1" damping="15"/>
      <joint name="z" type="slide" axis="0 0 1" range="0.04 0.4" damping="15"/>
      <geom name="bridge" type="box" size="0.025 0.09 0.015" pos="0 0 0.06" mass="0.5" contype="0" conaffinity="0"/>
      <body name="left_finger" pos="0 -0.065 0" gravcomp="1">
        <joint name="left" type="slide" axis="0 1 0" range="0 0.048"/>
        <geom name="left_pad" type="box" size="0.024 0.007 0.025" mass="0.08"/>
        <site name="left_site" type="box" size="0.025 0.008 0.026"/>
      </body>
      <body name="right_finger" pos="0 0.065 0" gravcomp="1">
        <joint name="right" type="slide" axis="0 -1 0" range="0 0.048"/>
        <geom name="right_pad" type="box" size="0.024 0.007 0.025" mass="0.08"/>
        <site name="right_site" type="box" size="0.025 0.008 0.026"/>
      </body>
    </body>
    <body name="cup" pos="{x} {y} {z}">
      <freejoint name="cup_free"/>
      <geom name="cup_geom" type="cylinder" size="{RADIUS} {HALF_HEIGHT}" mass="{mass}" rgba="0.95 0.45 0.18 1"/>
    </body>
  </worldbody>
  <actuator>
    <position name="ax" joint="x" kp="1800" kv="70" forcerange="-100 100"/>
    <position name="ay" joint="y" kp="1800" kv="70" forcerange="-100 100"/>
    <position name="az" joint="z" kp="1800" kv="70" forcerange="-100 100"/>
    <position name="al" joint="left" kp="500" kv="5" forcerange="-12 12"/>
    <position name="ar" joint="right" kp="500" kv="5" forcerange="-12 12"/>
  </actuator>
  <sensor><touch name="left_touch" site="left_site"/><touch name="right_touch" site="right_site"/></sensor>
</mujoco>'''


def ease(t: float) -> float:
    t = min(1.0, max(0.0, t))
    return t * t * (3 - 2 * t)


def success_pose(pos, rotation, velocity, released: bool) -> bool:
    # Conservative footprint bounds include tilt of the entire simplified cup.
    xy_extent = RADIUS + HALF_HEIGHT * np.abs(rotation[:2, 2])
    in_target = np.all(np.abs(pos[:2] - TARGET) + xy_extent <= TARGET_HALF)
    tilt = math.acos(float(np.clip(rotation[2, 2], -1, 1)))
    return bool(released and in_target and tilt < math.radians(RULES["tilt_deg"])
                and abs(pos[2] - HALF_HEIGHT) < .006
                and np.linalg.norm(velocity[3:]) < RULES["linear_speed_m_s"]
                and np.linalg.norm(velocity[:3]) < RULES["angular_speed_rad_s"])


def run_trial(scene: dict, policy: str, cancel: Callable[[], bool] = lambda: False) -> dict:
    if policy not in POLICIES:
        raise ValueError("未知控制方式")
    xml = model_xml(scene)
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    data.qpos[:5] = [0, 0, .22, 0, 0]
    data.ctrl[:] = data.qpos[:5]
    mujoco.mj_forward(model, data)
    cup = model.body("cup").id
    cup_geom = model.geom("cup_geom").id
    pad_ids = [model.geom("left_pad").id, model.geom("right_pad").id]
    floor = model.geom("table").id
    wrench, velocity = np.zeros(6), np.zeros(6)
    forces, active, on_for = np.zeros(2), [False, False], [0.0, 0.0]
    frames, trace, events = [], [], []
    stage, close, lift_start, release_start = "接近", 0.0, None, None
    adjusted, lifted, first_contact = False, False, False
    stable_for, absent_for, peak_height = 0.0, 0.0, HALF_HEIGHT
    peak_force, peak_touch = np.zeros(2), np.zeros(2)
    result = "timeout"
    first_warning = np.array(data.warning.number, copy=True)

    def event(kind, label):
        if not any(e["type"] == kind for e in events):
            events.append({"type": kind, "label": label, "t": round(float(data.time), 4)})
            if np.isfinite(data.qpos).all():
                frames.append(snapshot())

    def snapshot():
        return {"t": round(float(data.time), 4), "stage": stage,
                "cup": data.xpos[cup].round(6).tolist(),
                "quat": data.xquat[cup].round(6).tolist(),
                "gripper": data.qpos[:5].round(6).tolist(),
                "force": forces.round(4).tolist(), "touch": data.sensordata[:2].round(4).tolist(),
                "ctrl": data.ctrl.round(6).tolist()}

    for step in range(round(RULES["max_time_s"] / DT)):
        t = float(data.time)
        if step % CONTROL_STEPS == 0:
            if cancel():
                result = "cancelled"
                break
            if t < 1.2:
                data.ctrl[:] = [0, 0, .22 + (.055 - .22) * ease(t / 1.2), 0, 0]
            elif lift_start is None:
                if close == 0:
                    close = RULES["fixed_close_m"]
                    event("close", "开始闭合夹爪")
                data.ctrl[:] = [0, 0, .055, close, close]
                elapsed = t - 1.2
                if policy == "fixed" and elapsed >= .6:
                    lift_start = t
                    event("lift_command", "发出抬升指令")
                elif policy == "feedback":
                    if elapsed >= .45 and not adjusted and min(forces) < RULES["feedback_min_force_n"]:
                        close = RULES["feedback_adjust_m"]
                        adjusted = True
                        event("adjust", "接触不足，执行一次夹持调整")
                    if elapsed >= .6 and all(active) and min(forces) >= RULES["feedback_min_force_n"]:
                        lift_start = t
                        event("lift_command", "双侧接触满足，发出抬升指令")
                    elif elapsed > 2.0:
                        result = "empty_grasp" if not first_contact else "timeout"
                        break
            else:
                elapsed = t - lift_start
                x, z = 0.0, .055
                if elapsed < 1.0:
                    z = .055 + .14 * ease(elapsed)
                elif elapsed < 2.5:
                    x, z = .25 * ease((elapsed-1.0)/1.5), .195
                elif elapsed < 3.5:
                    x, z = .25, .195 - .14 * ease(elapsed-2.5)
                else:
                    x, z = .25, .055
                    if release_start is None:
                        release_start = t
                        event("open", "打开夹爪")
                    close = 0
                    if t - release_start > .4:
                        z += .12 * ease((t - release_start - .4) / .8)
                data.ctrl[:] = [x, 0, z, close, close]
        mujoco.mj_step(model, data)
        if not np.isfinite(data.qpos).all() or np.any(np.array(data.warning.number) > first_warning):
            result = "unstable"
            break
        # Synchronize derived poses, contact forces and velocities with integrated qpos.
        mujoco.mj_forward(model, data)
        forces[:] = 0
        grounded = False
        for c in range(data.ncon):
            contact = data.contact[c]
            pair = {int(contact.geom1), int(contact.geom2)}
            if cup_geom not in pair:
                continue
            if floor in pair:
                grounded = True
            for k, pad in enumerate(pad_ids):
                if pad in pair:
                    mujoco.mj_contactForce(model, data, c, wrench)
                    forces[k] += max(0.0, float(wrench[0]))
        peak_force = np.maximum(peak_force, forces)
        peak_touch = np.maximum(peak_touch, data.sensordata[:2])
        for k in range(2):
            if forces[k] >= RULES["contact_on_n"]:
                on_for[k] += DT
                if on_for[k] + 1e-9 >= RULES["contact_hold_s"]:
                    active[k] = True
            elif forces[k] < RULES["contact_off_n"]:
                on_for[k], active[k] = 0.0, False
            elif not active[k]:
                on_for[k] = 0.0
        if any(active) and not first_contact:
            first_contact, stage = True, "抓取"
            event("contact", "首次有效接触杯体")
        pos = data.xpos[cup]
        rotation = data.xmat[cup].reshape(3, 3)
        mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_BODY, cup, velocity, 0)
        peak_height = max(peak_height, float(pos[2]))
        if not grounded and pos[2] > HALF_HEIGHT + RULES["lift_height_m"] and not lifted:
            lifted, stage = True, "移动"
            event("liftoff", "杯体离开桌面")
        if lifted and grounded and release_start is None and lift_start is not None and data.time-lift_start > 2.5:
            stage = "放置"
            event("land", "杯底接触放置平面")
        released = release_start is not None and max(data.qpos[3:5]) < .005 and not any(active)
        if released:
            stage = "结束"
            event("release", "夹爪释放已确认")
        trace.append([round(float(data.time), 4), *forces.round(5).tolist(),
                      *data.sensordata[:2].round(5).tolist(), *data.ctrl.round(6).tolist(),
                      *data.qpos.round(6).tolist(), *data.qvel.round(6).tolist()])
        if lifted and release_start is None:
            absent_for = absent_for + DT if not any(active) else 0.0
            if absent_for > .08 and peak_height - pos[2] > .025:
                result = "drop"
                break
        if lift_start is not None and not lifted and data.time - lift_start > 1.3:
            result = "lift_failed" if first_contact else "empty_grasp"
            break
        if released:
            if rotation[2, 2] < math.cos(math.radians(30)):
                result = "tilt"
                break
            if np.any(np.abs(pos[:2] - TARGET) + RADIUS > TARGET_HALF):
                result = "off_target"
                break
        stable_for = stable_for + DT if success_pose(pos, rotation, velocity, released) else 0.0
        if step % 10 == 0:
            frames.append(snapshot())
        if stable_for + 1e-8 >= RULES["stable_s"]:
            result = "success"
            break
    # Keep the terminal state even when termination happens between display samples.
    if np.isfinite(data.qpos).all():
        frames.append(snapshot())
    event("terminal", LABELS[result])
    return {"id": f'{scene["id"]}-{policy}', "scene_id": scene["id"], "policy": policy,
            "result": result, "label": LABELS[result], "success": result == "success",
            "duration": round(float(data.time), 4), "events": events, "frames": frames,
            "peak_force": peak_force.round(4).tolist(), "peak_touch": peak_touch.round(4).tolist(),
            "adjusted": adjusted, "scene": scene, "model_sha256": hashlib.sha256(xml.encode()).hexdigest(),
            "trace": trace, "trace_columns": ["time_s", "left_cup_force_n", "right_cup_force_n",
                "left_touch_n", "right_touch_n", *[f"ctrl_{i}" for i in range(model.nu)],
                *[f"qpos_{i}" for i in range(model.nq)], *[f"qvel_{i}" for i in range(model.nv)]]}


def summarize(trials: list[dict], scene_count: int) -> dict:
    valid = [t for t in trials if t["result"] != "cancelled"]
    # One result per slot; duplicated slot IDs are a storage error, not extra trials.
    if len({t["id"] for t in valid}) != len(valid):
        raise ValueError("试次编号重复，无法统计")
    groups = {}
    for policy in POLICIES:
        rows = [t for t in valid if t["policy"] == policy]
        successes = [t for t in rows if t["success"]]
        failures = {}
        for row in rows:
            if not row["success"]:
                failures[row["label"]] = failures.get(row["label"], 0) + 1
        groups[policy] = {"completed": len(rows), "planned": scene_count,
                          "successes": len(successes),
                          "rate": len(successes)/scene_count if len(rows) == scene_count else None,
                          "median_s": float(np.median([t["duration"] for t in rows])) if rows else None,
                          "p95_s": float(np.percentile([t["duration"] for t in rows], 95)) if rows else None,
                          "success_median_s": float(np.median([t["duration"] for t in successes])) if successes else None,
                          "failures": failures}
    paired = {"both_success": 0, "both_fail": 0, "fixed_only": 0, "feedback_only": 0}
    by_slot = {(t["scene_id"], t["policy"]): t for t in valid}
    for sid in {t["scene_id"] for t in valid}:
        a, b = by_slot.get((sid, "fixed")), by_slot.get((sid, "feedback"))
        if a is not None and b is not None:
            key = ("both_success" if b["success"] else "fixed_only") if a["success"] else ("feedback_only" if b["success"] else "both_fail")
            paired[key] += 1
    return {"groups": groups, "paired": paired, "complete": len(valid) == 2*scene_count,
            "valid": len(valid), "planned": 2*scene_count}
