import json, math, pathlib

ROOT = pathlib.Path(r"C:\Users\35317\Desktop\YSM\models\gemini\animations")
AMP = "(0.55+0.45*math.clamp(v.roaming.gemini_chest_delta??0,0,2))"
D = "math.clamp(v.roaming.gemini_chest_delta??0,0,2)"

def to_num(v):
    if isinstance(v, (int, float)): return float(v)
    if isinstance(v, str):
        try: return float(v)
        except Exception: return 0.0
    return 0.0

def extract_vec(val):
    if isinstance(val, (int, float)): return [float(val)] * 3
    if isinstance(val, list) and len(val) == 3: return [to_num(x) for x in val]
    if isinstance(val, dict):
        for k in ("post", "vector"):
            if k in val: return extract_vec(val[k])
    return None

def sample_track(track, times):
    if track is None: return [[0.0, 0.0, 0.0] for _ in times]
    if isinstance(track, list):
        v = extract_vec(track) or [0.0, 0.0, 0.0]
        return [v[:] for _ in times]
    if not isinstance(track, dict): return [[0.0, 0.0, 0.0] for _ in times]
    pts = []
    for k, val in track.items():
        try: t = float(k)
        except Exception: continue
        v = extract_vec(val)
        if v is not None: pts.append((t, v))
    if not pts: return [[0.0, 0.0, 0.0] for _ in times]
    pts.sort(key=lambda x: x[0])
    out = []
    for t in times:
        if t <= pts[0][0]: out.append(pts[0][1][:])
        elif t >= pts[-1][0]: out.append(pts[-1][1][:])
        else:
            for i in range(len(pts) - 1):
                t0, v0 = pts[i]; t1, v1 = pts[i + 1]
                if t0 <= t <= t1:
                    u = (t - t0) / max(t1 - t0, 1e-6)
                    out.append([v0[j] + (v1[j] - v0[j]) * u for j in range(3)])
                    break
    return out

def bake_chest(aname, adata):
    length = adata.get("animation_length")
    bones = adata.get("bones", {})
    if not length or length <= 0.05 or not bones: return False
    loop = adata.get("loop")
    is_hold = (loop == "hold_on_last_frame")
    is_loop = (loop is True)
    present = [b for b in ("All", "AllBody", "Waist", "Body", "RightArm", "LeftArm") if b in bones]
    if not present: return False
    n = max(4, min(60, int(round(length / 0.05)) + 1))
    times = [round(i * length / (n - 1), 4) for i in range(n)]
    dt = length / (n - 1)
    p_drv, r_drv, y_drv = [0.0]*n, [0.0]*n, [0.0]*n
    for b in present:
        bd = bones[b]
        rot = sample_track(bd.get("rotation"), times)
        pos = sample_track(bd.get("position"), times)
        side = -1.0 if b == "RightArm" else (1.0 if b == "LeftArm" else 0.0)
        for i in range(n):
            if b in ("All", "AllBody", "Waist", "Body"):
                p_drv[i] += rot[i][0]
                r_drv[i] += rot[i][2] + rot[i][1] * 0.35
                y_drv[i] += pos[i][1] * 14.0
            else:
                p_drv[i] += rot[i][0] * 0.16
                r_drv[i] += rot[i][0] * 0.16 * side + rot[i][2] * 0.25
    if (max(p_drv)-min(p_drv) < 2.5 and max(r_drv)-min(r_drv) < 2.5 and max(y_drv)-min(y_drv) < 1.5):
        return False
    def acc(s):
        return [(s[(i+1)%n if is_loop else min(n-1,i+1)] - 2*s[i] + s[(i-1)%n if is_loop else max(0,i-1)]) / max(dt*dt, 1e-4) for i in range(n)]
    ap, ay, ar = acc(p_drv), acc(y_drv), acc(r_drv)
    w, z = 15.0, 0.38
    xp = vp = xr = vr = 0.0
    out_p, out_r = [0.0]*n, [0.0]*n
    for _ in range(2 if is_loop else 1):
        for i in range(n):
            fp = max(-1800.0, min(1800.0, -(ap[i]*0.35 + ay[i]*0.55)))
            fr = max(-1200.0, min(1200.0, -ar[i]*0.30))
            for _s in range(4):
                h = dt / 4.0
                vp += (fp - 2*z*w*vp - w*w*xp) * h; xp += vp * h
                vr += (fr - 2*z*w*vr - w*w*xr) * h; xr += vr * h
            out_p[i], out_r[i] = xp, xr
    pp, pr = max(abs(x) for x in out_p), max(abs(x) for x in out_r)
    if pp < 0.35 and pr < 0.25: return False
    sp = min(1.0, 7.2 / max(pp, 1e-4))
    sr = min(1.0, 3.6 / max(pr, 1e-4))
    if any(t in aname for t in ("swing", "attacked", "riptide")):
        if pp > 0.35: sp = min(7.2/pp, max(sp, 4.6/pp))
        if pr > 0.25: sr = min(3.6/pr, max(sr, 2.2/pr))
    rkf, pkf = {}, {}
    for i, t in enumerate(times):
        fade = 1.0
        if is_hold:
            u = i / max(n - 1, 1)
            if u > 0.65: fade = max(0.0, 1.0 - (u - 0.65) / 0.35)
        elif not is_loop and i == n - 1:
            fade = 0.0
        pd = round(out_p[i]*sp*fade, 2); rd = round(out_r[i]*sr*fade, 2)
        py = round(-pd * 0.010, 3); tk = str(t)
        if abs(pd) < 0.05 and abs(rd) < 0.05:
            rkf[tk] = [0, 0, 0]; pkf[tk] = [0, 0, 0]
        else:
            rkf[tk] = [f"{pd}*{AMP}" if abs(pd)>=0.05 else 0, 0, f"{rd}*{AMP}" if abs(rd)>=0.05 else 0]
            pkf[tk] = [0, f"{py}*{AMP}" if abs(py)>=0.002 else 0, 0]
    bones["ChestVolume"] = {"rotation": rkf, "position": pkf}
    return True

arm_p = ROOT / "arm.animation.json"
arm = json.loads(arm_p.read_text(encoding="utf-8"))
arm["animations"]["use_mainhand:spyglass"] = {"loop": True, "bones": {
    "Head": {"rotation": ["0.2*ysm.head_pitch", "0.5*ysm.head_yaw", 0]},
    "Body": {"rotation": ["-0.2*ysm.head_pitch", "-0.5*ysm.head_yaw", 0]},
    "RightArm": {"rotation": ["-38.19-0.8*ysm.head_pitch", "-41.57-0.5*ysm.head_yaw", 6.92]},
    "RightForeArm": {"rotation": [-110.29, -1.46, -26.24]},
    "RightHand": {"rotation": [-23.62, -15.10, -21.49]},
    "RightHandLocator": {"rotation": [0, 0, -180], "position": [0, -1.2, 0.9], "scale": 0.7},
    "LeftHandLocator": {"scale": 0.7}
}}
arm["animations"]["use_offhand:spyglass"] = {"loop": True, "bones": {
    "Head": {"rotation": ["0.2*ysm.head_pitch", "0.5*ysm.head_yaw", 0]},
    "Body": {"rotation": ["-0.2*ysm.head_pitch", "-0.5*ysm.head_yaw", 0]},
    "LeftArm": {"rotation": ["-38.19-0.8*ysm.head_pitch", "41.57-0.5*ysm.head_yaw", -6.92]},
    "LeftForeArm": {"rotation": [-110.29, 1.46, 26.24]},
    "LeftHand": {"rotation": [-23.62, 15.10, 21.49]},
    "LeftHandLocator": {"rotation": [0, 0, 0], "position": [0, -0.5, 0.5], "scale": 0.7},
    "RightHandLocator": {"scale": 0.7}
}}
arm_b = []
for k, v in arm["animations"].items():
    if k in ("use_mainhand:spyglass", "use_offhand:spyglass") or k.startswith("hold_"):
        v.get("bones", {}).pop("ChestVolume", None); continue
    if bake_chest(k, v): arm_b.append(k)
arm_p.write_text(json.dumps(arm, ensure_ascii=False, indent=2), encoding="utf-8")

main_p = ROOT / "main.animation.json"
ma = json.loads(main_p.read_text(encoding="utf-8"))
dp = f"(q.vertical_speed*7.5+math.sin(q.life_time*720)*math.clamp(q.ground_speed*2.5,0,10)+q.is_swimming*math.clamp(q.ground_speed*2.0,0,1)*math.sin(q.life_time*360)*3.5)*{AMP}"
dr = f"(ysm.input_horizontal*5.5+math.cos(q.life_time*360)*math.clamp(q.ground_speed*1.2,0,4.5))*{AMP}"
par1 = ma["animations"]["parallel1"]["bones"]
par1["ChestVolume"] = {
    "scale": [
        f"1+{D}*0.05",
        f"1+{D}*0.04+math.clamp(ysm.second_order('gemini_chest_sq',({dp})*0.006,2.2,0.38,0.0),-0.045*{AMP},0.045*{AMP})",
        f"1+{D}*0.72-math.clamp(ysm.second_order('gemini_chest_sq',({dp})*0.006,2.2,0.38,0.0),-0.045*{AMP},0.045*{AMP})"
    ],
    "rotation": [
        f"math.clamp(ysm.second_order('gemini_chest_pitch',{dp},2.2,0.38,0.0),-10*{AMP},10*{AMP})",
        0,
        f"math.clamp(ysm.second_order('gemini_chest_roll',{dr},2.3,0.40,0.0),-4.5*{AMP},4.5*{AMP})"
    ],
    "position": [
        0,
        f"{D}*0.30+math.clamp(ysm.second_order('gemini_chest_py',-({dp})*0.009,2.2,0.38,0.0),-0.10*{AMP},0.10*{AMP})",
        f"-{D}*0.04"
    ]
}
for side, sgn in (("Right", 1), ("Left", -1)):
    par1[f"Drawstring{side}Physics"] = {
        "rotation": [
            f"-{D}*22+math.clamp(ysm.second_order('gemini_cord_{side.lower()}_pitch',-ysm.ground_speed2*0.65,2.7,0.7,0),-3,0)",
            0,
            f"math.clamp(ysm.second_order('gemini_cord_{side.lower()}_roll',ysm.input_horizontal*{0.45*sgn},2.9,0.75,0),-0.45,0.45)"
        ],
        "position": [0, 0, f"-{D}*0.10"],
        "scale": [1, f"1+{D}*0.08", 1]
    }
    par1[f"Drawstring{side}Lower"] = {"rotation": [f"{D}*22", 0, 0]}

skip_m = {"idle","gui","empty","sit","sleep","boat","ride","ride_pig","ladder_stillness","swim_stand","death","passenger$touhou_little_maid:maid"}
main_b = [k for k, v in ma["animations"].items() if not (k in skip_m or k.startswith(("parallel","pre_parallel","—"))) and bake_chest(k, v)]
main_p.write_text(json.dumps(ma, ensure_ascii=False, indent=2), encoding="utf-8")

ext_p = ROOT / "extra.animation.json"
ext = json.loads(ext_p.read_text(encoding="utf-8"))
ext_b = [k for k, v in ext["animations"].items() if bake_chest(k, v)]
ext_p.write_text(json.dumps(ext, ensure_ascii=False, indent=2), encoding="utf-8")
print(f"arm={len(arm_b)} {arm_b}\nmain={len(main_b)} {main_b}\nextra={len(ext_b)} {ext_b}")
