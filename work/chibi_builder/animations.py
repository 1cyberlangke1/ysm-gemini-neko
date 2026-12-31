"""Clean standalone Q-version animations, conflict-free parallel layers & unified height variables."""

from __future__ import annotations

import json
from typing import Any, Dict

from . import ANIM_P, CHIBI_COND, CHIBI_RUN_DATA_P, EXTRA_ANIM_P


def _wrap_val(cond: str, chibi_expr: Any, orig_val: Any) -> Any:
    """Safely wrap a Molang scalar, 3-vector, or keyframe dict without stringifying dicts."""
    if isinstance(orig_val, dict):
        out = {}
        for ts, kf in orig_val.items():
            if isinstance(kf, dict) and "post" in kf:
                nkf = dict(kf)
                nkf["post"] = _wrap_val(cond, chibi_expr, kf["post"])
                if "pre" in kf:
                    nkf["pre"] = _wrap_val(cond, chibi_expr, kf["pre"])
                out[ts] = nkf
            else:
                out[ts] = _wrap_val(cond, chibi_expr, kf)
        return out
    if isinstance(orig_val, list):
        c_list = chibi_expr if isinstance(chibi_expr, list) else [chibi_expr] * len(orig_val)
        return [_wrap_val(cond, c, o) for c, o in zip(c_list, orig_val)]
    c_scalar = chibi_expr[0] if isinstance(chibi_expr, list) else chibi_expr
    if isinstance(orig_val, str) and ";" in orig_val:
        prefix, tail = orig_val.rsplit(";", 1)
        return f"{prefix};({cond})?({c_scalar}):({tail})"
    return f"({cond})?({c_scalar}):({orig_val})"


def _build_chibi_run_from_data() -> dict:
    """Build chibi_run directly from self-contained 17_mini 16-frame keyframe data."""
    m_run = json.loads(CHIBI_RUN_DATA_P.read_text(encoding="utf-8"))
    mb = m_run["bones"]

    all_pos = {
        ts: [round(v[0], 3), round(v[1] * 0.72, 3), round(v[2] * 0.72, 3)]
        for ts, v in mb["Root"]["position"].items()
    }
    left_arm_rot = {
        ts: [round(v[0], 3), round(v[1], 3), round(v[2] - 15.0, 3)]
        for ts, v in mb["LeftArm"]["rotation"].items()
    }
    right_arm_rot = {
        ts: [
            f"ysm.has_mainhand?12.4:{round(v[0], 3)}",
            f"ysm.has_mainhand?-1.6:{round(v[1], 3)}",
            f"ysm.has_mainhand?12:{round(v[2] + 15.0, 3)}",
        ]
        for ts, v in mb["RightArm"]["rotation"].items()
    }
    left_leg_rot = {ts: [v[0], v[1], -5.0] for ts, v in mb["LeftLeg"]["rotation"].items()}
    right_leg_rot = {ts: [v[0], v[1], 5.0] for ts, v in mb["RightLeg"]["rotation"].items()}

    return {
        "loop": True,
        "animation_length": m_run.get("animation_length", 0.6667),
        "bones": {
            "All": {
                "rotation": [0, 0, "0.4*ysm.head_yaw"],
                "position": all_pos,
            },
            "Body": {"rotation": [-12.5, 0, 0]},
            "Head": {"rotation": mb["Head"]["rotation"]},
            "LeftArm": {"rotation": left_arm_rot},
            "RightArm": {"rotation": right_arm_rot},
            "LeftForeArm": {"rotation": [-8, 0, 0]},
            "RightForeArm": {"rotation": ["ysm.has_mainhand?-30:-8", 0, 0]},
            "LeftLeg": {"rotation": left_leg_rot},
            "RightLeg": {"rotation": right_leg_rot},
            "LeftLowerLeg": {"rotation": mb["LeftLowerLeg"]["rotation"]},
            "RightLowerLeg": {"rotation": mb["RightLowerLeg"]["rotation"]},
        },
    }


def _build_duang_molang() -> str:
    """Build flat, readable Molang computing v.g_chibi_dq across all 10 states."""
    st = "(v.g_chibi_state??0)"
    spring_terms = [
        f"({st}==3)*math.clamp(q.vertical_speed*0.018,-0.11,0.11)",
        f"({st}==4)*math.clamp(q.vertical_speed*0.012,-0.08,0.08)",
        f"({st}==5)*(math.clamp(q.vertical_speed*0.010,-0.08,0.08)+((v.g_chibi_fw_eye??0)?0.11:0))",
        f"({st}==6)*(v.g_chibi_extra_pulse??0)",
        f"({st}==7)*math.clamp(q.vertical_speed*0.012,-0.07,0.07)",
        f"({st}==8)*(-0.085)",
    ]
    osc_terms = [
        f"({st}==2)*(0.075*math.max(0,math.sin(q.modified_distance_moved*257.14))*v.gemini_run_env)",
        f"({st}==1)*(0.065*math.sin(q.modified_distance_moved*257.14)*v.gemini_walk_env)",
        f"({st}==4)*(0.038*math.sin(q.life_time*180))",
        f"({st}==5)*(0.032*math.sin(q.life_time*220))",
        f"({st}==7)*(0.055*math.sin(q.life_time*240))",
        f"({st}==8)*(0.050*math.sin(q.modified_distance_moved*257.14)*v.gemini_sneak_env)",
        f"({st}==9)*(0.055*math.sin(q.life_time*300))",
        f"(({st}==0)&&(q.ground_speed<0.1)&&(math.abs(q.vertical_speed)<0.1))*(0.022*math.sin(q.life_time*140))",
    ]
    return (
        f"v.g_cdq_in={'+'.join(spring_terms)};"
        f"v.g_cdq_osc={'+'.join(osc_terms)};"
        f"v.g_chibi_dq=({CHIBI_COND})?math.clamp("
        f"ysm.second_order('gemini_chibi_duang',v.g_cdq_in,3.0,0.28,0)+v.g_cdq_osc,-0.11,0.11):0;"
    )


def _build_standalone_chibi_animations() -> Dict[str, dict]:
    v_sig = "(q.vertical_speed/(math.abs(q.vertical_speed)+0.0001)*(1-math.exp(-0.1*math.abs(q.vertical_speed)))*30)"
    pre_state_core = (
        "v.g_fw_base=ysm.second_order('gemini_fw_base',ysm.ground_speed2,0.7,1.0,0);"
        f"v.g_h_leg=({CHIBI_COND})?0.72:math.max(0.4,(1+(v.roaming.gemini_height_delta??0))*(1+(v.roaming.gemini_leg_delta??0)));"
        f"v.g_h_wid=({CHIBI_COND})?0.72:math.max(0.4,(1+(v.roaming.gemini_height_delta??0))*(1+(v.roaming.gemini_width_delta??0)));"
        f"v.g_flat_t=({CHIBI_COND})?1:math.clamp(-(v.roaming.gemini_chest_delta??0),0,1);"
        "v.g_flat_s=1-v.g_flat_t;"
        "v.g_flat=(v.g_flat_t>=0.99)?1:0;"
        "v.g_cj=(v.g_cj??0)*v.g_flat_s;"
        "v.g_cp=(v.g_cp??0)*v.g_flat_s;"
        "v.g_csq=(v.g_csq??0)*v.g_flat_s;"
        "v.g_cpy=(v.g_cpy??0)*v.g_flat_s;"
        "v.g_croll=(v.g_croll??0)*v.g_flat_s;"
        "v.g_cang=(v.g_flat_t>0)?(-10.5*v.g_flat_t):(v.g_cang??0);"
        "v.g_cs=(v.g_flat_t>0)?(1-0.34*v.g_flat_t):(v.g_cs??1);"
        "v.g_ceff=v.g_cang+math.max(0,-v.g_cp)*0.45+math.max(0,v.g_cp)*0.55;"
        f"{_build_duang_molang()}"
    )
    pre_state_expr = f"v.g_chibi_extra_pulse=0;{pre_state_core}return 0;"
    pre_state_extra_expr = f"v.g_chibi_extra_pulse=(q.anim_time<0.14)?0.11:0;{pre_state_core}return 0;"
    return {
        "chibi_empty": {"loop": True},
        "chibi_fw_timer": {"loop": False, "animation_length": 0.75},
        "chibi_pre_state": {
            "loop": True,
            "bones": {"All": {"rotation": [0, 0, pre_state_expr]}},
        },
        "chibi_pre_state_extra": {
            "loop": True,
            "bones": {"All": {"rotation": [0, 0, pre_state_extra_expr]}},
        },
        "chibi_auto_happy_eye": {
            "loop": True,
            "bones": {"All": {"rotation": [0, 0, "v.g_def_eye=(v.g_def_eye??0)?(v.g_def_eye??0):1;return 0;"]}},
        },
        "chibi_idle": {
            "loop": True,
            "bones": {
                "Body": {"rotation": ["math.sin(q.life_time*120)*1.0", 0, 0]},
                "Head": {"rotation": [5.0, 0, 0]},
                "LeftArm": {"rotation": ["12.4+math.sin(q.life_time*120)*0.8", 1.62, "-4.0-math.sin(q.life_time*120)*0.6"]},
                "RightArm": {"rotation": ["12.4+math.sin(q.life_time*120)*0.8", -1.62, "4.0+math.sin(q.life_time*120)*0.6"]},
                "LeftForeArm": {"rotation": [-20.0, 0, 0]},
                "RightForeArm": {"rotation": [-20.0, 0, 0]},
                "LeftLeg": {"rotation": [1.0, 0, -7.5]},
                "RightLeg": {"rotation": [1.0, 0, 7.5]},
                "LeftLowerLeg": {"rotation": [3.0, 0, 0]},
                "RightLowerLeg": {"rotation": [3.0, 0, 0]},
            },
        },
        "chibi_walk": {
            "loop": True,
            "bones": {
                "Body": {"rotation": ["-2.5+math.cos(q.anim_time*720)*1.6", "math.sin(q.anim_time*360)*4.5", "math.sin(q.anim_time*360)*2.0"]},
                "Head": {"rotation": ["5+1.8*math.cos(q.anim_time*720)", "-math.sin(q.anim_time*360)*2.0", "-math.sin(q.anim_time*360)*2.2"]},
                "LeftArm": {"rotation": ["12.4+math.sin(q.anim_time*360)*22", "1.62-10*math.cos(q.anim_time*360)", "-4.0-math.sin(q.anim_time*360)*2.0"]},
                "RightArm": {"rotation": ["12.4-math.sin(q.anim_time*360)*22", "-1.62+10*math.cos(q.anim_time*360)", "4.0-math.sin(q.anim_time*360)*2.0"]},
                "LeftForeArm": {"rotation": ["-20-22.5+math.sin(q.anim_time*360)*7.5", -2.0, -4.0]},
                "RightForeArm": {"rotation": ["-20-22.5-math.sin(q.anim_time*360)*7.5", 2.0, 4.0]},
                "LeftLeg": {"rotation": ["1-math.sin(q.anim_time*360)*25", 0, -5.0]},
                "RightLeg": {"rotation": ["1+math.sin(q.anim_time*360)*25", 0, 5.0]},
                "LeftLowerLeg": {"rotation": ["13+math.max(0,math.sin(q.anim_time*360))*26", 0, 0]},
                "RightLowerLeg": {"rotation": ["13+math.max(0,-math.sin(q.anim_time*360))*26", 0, 0]},
            },
        },
        "chibi_run": _build_chibi_run_from_data(),
        "chibi_jump": {
            "loop": True,
            "bones": {
                "Head": {"rotation": [5.0, 0, 0]},
                "LeftArm": {"rotation": ["12.4+(ysm.has_offhand?30:0)", 1.62, f"-24+{v_sig}"]},
                "RightArm": {"rotation": ["12.4+(ysm.has_mainhand?30:0)", -1.62, f"24-{v_sig}"]},
                "LeftForeArm": {"rotation": [f"-20-{v_sig}+(ysm.has_offhand?-50:-80)", 0, 0]},
                "RightForeArm": {"rotation": [f"-20-{v_sig}+(ysm.has_mainhand?-50:-80)", 0, 0]},
                "LeftLeg": {"rotation": ["-37.8-1.2*math.cos(q.anim_time*480)", 0, -5.0]},
                "RightLeg": {"rotation": ["-37.8-1.2*math.cos(q.anim_time*480)", 0, 5.0]},
                "LeftLowerLeg": {"rotation": ["90.5+2.0*math.cos(q.anim_time*480)", 0, 0]},
                "RightLowerLeg": {"rotation": ["90.5+2.0*math.cos(q.anim_time*480)", 0, 0]},
            },
        },
    }


def update_animations() -> None:
    anim_data = json.loads(ANIM_P.read_text(encoding="utf-8"))
    anims = anim_data["animations"]

    # 1. Pure-scale uniform Q-version proportions in parallel2 (ONLY 3 bones touched; ZERO string hacks!)
    p2 = anims["parallel2"]["bones"]
    p2["All"]["scale"] = _wrap_val(CHIBI_COND, [0.72, 0.72, 0.72], p2["All"]["scale"])
    p2["Body"]["scale"] = _wrap_val(CHIBI_COND, [1, 1, 1], p2["Body"]["scale"])
    p2["AllHead"]["scale"] = _wrap_val(CHIBI_COND, [1.38, 1.38, 1.38], p2["AllHead"]["scale"])

    # 2. Continuous flat-chest morphing via rigid +Z recession (ZERO non-uniform scale distortion!)
    p1 = anims["parallel1"]["bones"]
    flat_full = "(v.g_flat??0)"
    flat_t = "(v.g_flat_t??0)"
    p1["ChestVolumeScale"]["scale"] = _wrap_val(flat_full, [1, 1, 1], p1["ChestVolumeScale"]["scale"])
    p1["ChestVolume"]["rotation"] = _wrap_val(flat_full, [0, 0, 0], p1["ChestVolume"]["rotation"])
    p1["ChestVolume"]["position"] = _wrap_val(flat_full, [0, 0, 0], p1["ChestVolume"]["position"])
    p1["ChestPhysics"]["rotation"] = _wrap_val(flat_full, [0, 0, 0], p1["ChestPhysics"]["rotation"])
    cp_pos = p1["ChestPhysics"]["position"]
    p1["ChestPhysics"]["position"] = [
        _wrap_val(flat_full, 0, cp_pos[0]),
        _wrap_val(flat_full, 0, cp_pos[1]),
        f"({flat_t}>0)?(0.62*{flat_t}):({cp_pos[2]})",
    ]
    cp_sc = p1["ChestPhysics"]["scale"]
    p1["ChestPhysics"]["scale"] = [
        f"({flat_full})?0:({cp_sc[0]})",
        f"({flat_full})?0:({cp_sc[1]})",
        f"({flat_full})?0:({cp_sc[2]})",
    ]
    p1["ChestDrape"] = {
        "position": [0, 0, f"0.62*({flat_t})"],
        "scale": f"(!({flat_full}))",
    }
    p1["ChestDrapeStatic"] = {"scale": f"({flat_t}<0.01)"}
    p1["ChestFlatFront"] = {"scale": f"({flat_t}>0.01)"}
    for ds_phys in ("DrawstringRightPhysics", "DrawstringLeftPhysics"):
        if ds_phys in p1:
            p1[ds_phys]["position"] = [0, 0, 0]
    if "ysmGlow_BodyGemini" in p1 and "scale" in p1["ysmGlow_BodyGemini"]:
        p1["ysmGlow_BodyGemini"]["scale"] = f"({flat_t}<0.01)&&({p1['ysmGlow_BodyGemini']['scale']})"
    if "ysmGlow_BodyGemma" in p1 and "scale" in p1["ysmGlow_BodyGemma"]:
        p1["ysmGlow_BodyGemma"]["scale"] = f"({flat_t}<0.01)&&({p1['ysmGlow_BodyGemma']['scale']})"
    p1["ysmGlow_BodyGeminiFlat"] = {
        "rotation": [f"25.0*(1-({flat_t}))", 0, 0],
        "scale": f"({flat_t}>=0.01)&&((v.roaming.gemini_hide_logo??0)==0)",
    }
    p1["ysmGlow_BodyGemmaFlat"] = {
        "rotation": [f"25.0*(1-({flat_t}))", 0, 0],
        "scale": f"({flat_t}>=0.01)&&((v.roaming.gemini_hide_logo??0)==1)",
    }

    # Prevent lower hoodie drawstrings from swinging backward (+X) into the chest during jumping/landing
    for ds_bn in ("DrawstringRightLower", "DrawstringLeftLower"):
        if ds_bn in p1 and "rotation" in p1[ds_bn]:
            r0 = str(p1[ds_bn]["rotation"][0])
            r0 = r0.replace("math.clamp(q.vertical_speed*14,-12,14)", "math.clamp(q.vertical_speed*14,-14,0)")
            r0 = r0.replace(",-48,50)", ", -48, (v.g_ceff??0))")
            p1[ds_bn]["rotation"][0] = r0

    # 3. Single-owner parallel3 updates (zero parallel channel conflicts!) + universal 10-state Head.scale duangduang
    chibi_r = f"({CHIBI_COND})&&(v.g_show_r)"
    chibi_l = f"({CHIBI_COND})&&(v.g_show_l)"
    chibi_deadpan = f"({CHIBI_COND})&&(v.g_eye==11)"
    chibi_any_eye = f"({CHIBI_COND})&&(v.g_show_r||v.g_show_l||(v.g_eye==11))"
    chibi_def_mouth = f"({CHIBI_COND})&&(v.g_mouth==0)"

    p3 = anims["parallel3"]["bones"]
    for bn in ("EyeRightWhite", "EyeRightIris", "EyeRightLash", "EyeRightLidCover"):
        if bn in p3 and "scale" in p3[bn]:
            p3[bn]["scale"] = _wrap_val(f"({chibi_r})||({chibi_deadpan})", 0, p3[bn]["scale"])
    for bn in ("EyeLeftWhite", "EyeLeftIris", "EyeLeftLash", "EyeLeftLidCover"):
        if bn in p3 and "scale" in p3[bn]:
            p3[bn]["scale"] = _wrap_val(f"({chibi_l})||({chibi_deadpan})", 0, p3[bn]["scale"])
    if "EyeLidCrease" in p3 and "scale" in p3["EyeLidCrease"]:
        p3["EyeLidCrease"]["scale"] = _wrap_val(chibi_any_eye, 0, p3["EyeLidCrease"]["scale"])
    if "EyeStyleDeadpan" in p3 and "scale" in p3["EyeStyleDeadpan"]:
        p3["EyeStyleDeadpan"]["scale"] = _wrap_val(chibi_deadpan, 0, p3["EyeStyleDeadpan"]["scale"])
    for bn in ("BrowRight", "BrowLeft", "BrowRightAngry", "BrowLeftAngry", "BrowRightSad", "BrowLeftSad", "CheekRight", "CheekLeft"):
        if bn in p3 and "scale" in p3[bn]:
            p3[bn]["scale"] = _wrap_val(CHIBI_COND, 0, p3[bn]["scale"])
    if "MouthSmile" in p3 and "scale" in p3["MouthSmile"]:
        p3["MouthSmile"]["scale"] = _wrap_val(chibi_def_mouth, 0, p3["MouthSmile"]["scale"])

    # Symmetric round volume-preserving Q-version duangduang (v.g_chibi_dq computed in chibi_pre_state*)
    if "Head" in p3 and "scale" in p3["Head"]:
        p3["Head"]["scale"] = [
            "1+v.g_cry_sq-0.5*(v.g_chibi_dq??0)",
            "1-v.g_cry_sq+(v.g_chibi_dq??0)",
            "1+0.55*v.g_cry_sq-0.5*(v.g_chibi_dq??0)",
        ]

    chibi_face_adjust = {
        "ExprBlush": (0.90, 0.72, -0.32),
        "ExprBlushCenter": (0.88, 0.72, -0.40),
        "ExprDarkCircles": (0.94, 0.65, -0.25),
        "MouthSmile": (0.86, 0.86, -0.18),
        "MouthHappy": (0.82, 0.78, -0.18),
        "MouthSurprise": (0.82, 0.78, -0.18),
        "MouthPout": (0.86, 0.86, -0.18),
        "MouthFlat": (0.86, 0.86, -0.18),
        "MouthSmugOpt": (0.76, 0.70, -0.22),
        "MouthDrool": (0.84, 0.84, -0.18),
        "MouthCry": (0.82, 0.80, -0.18),
        "MouthHiss": (0.78, 0.75, -0.14),
        "MouthCaret": (0.84, 0.80, -0.18),
        "MouthThree": (0.80, 0.74, -0.20),
        "MouthNerd": (0.78, 0.76, -0.18),
        "MouthLick": (0.80, 0.78, -0.18),
        "MouthWoah": (0.74, 0.68, -0.18),
    }
    for bn, (sx, sy, dy) in chibi_face_adjust.items():
        bd = p3.setdefault(bn, {})
        mx = f"(({chibi_any_eye})?{sx}:1)"
        my = f"(({chibi_any_eye})?{sy}:1)"
        if "scale" in bd:
            sc = bd["scale"]
            if isinstance(sc, list) and len(sc) == 3:
                bd["scale"] = [f"({sc[0]})*{mx}", f"({sc[1]})*{my}", sc[2]]
            else:
                bd["scale"] = [f"({sc})*{mx}", f"({sc})*{my}", sc]
        else:
            bd["scale"] = [mx, my, 1]
        if "position" in bd and isinstance(bd["position"], list) and len(bd["position"]) == 3:
            bd["position"] = [bd["position"][0], f"({bd['position'][1]})+(({chibi_any_eye})?({dy}):0)", bd["position"][2]]
        else:
            bd["position"] = [0, f"({chibi_any_eye})?({dy}):0", 0]

    pp1 = anims["pre_parallel1"]["bones"]
    if "EyeRight" in pp1 and "scale" in pp1["EyeRight"]:
        pp1["EyeRight"]["scale"] = _wrap_val(f"({chibi_r})||({chibi_deadpan})", 0, pp1["EyeRight"]["scale"])
    if "EyeLeft" in pp1 and "scale" in pp1["EyeLeft"]:
        pp1["EyeLeft"]["scale"] = _wrap_val(f"({chibi_l})||({chibi_deadpan})", 0, pp1["EyeLeft"]["scale"])

    # 4. Dedicated parallel4 solely for the 32 new NIjikori chibi eye bones (zero channel conflicts!)
    blink_expr = "(((v.roaming.gemini_no_blink??0)==0)&&(!(v.g_no_blink_swirl??0))&&(math.mod(q.life_time,4.2)>4.05))"
    big_x, big_y = "((v.g_eye==5)?1.08:1)", "((v.g_eye==5)?1.14:1)"
    no_special_r = "(v.g_eye!=2)&&(v.g_eye!=3)&&(v.g_eye!=6)&&(v.g_eye!=12)&&(!((v.g_eye==8)&&(v.g_def_rsparkle??0)))"
    no_special_l = "(v.g_eye!=2)&&(v.g_eye!=3)&&(v.g_eye!=6)&&(v.g_eye!=12)"

    p4_bones: Dict[str, dict] = {
        "AllHead": {"position": [0, "4.5*(v.g_chibi_dq??0)", 0]},
        "ChibiEyeRight": {"scale": [f"(({chibi_r})&&(!{blink_expr}))*{big_x}", f"(({chibi_r})&&(!{blink_expr}))*{big_y}", f"({chibi_r})&&(!{blink_expr})"]},
        "ChibiEyeLeft": {"scale": [f"(({chibi_l})&&(!{blink_expr}))*{big_x}", f"(({chibi_l})&&(!{blink_expr}))*{big_y}", f"({chibi_l})&&(!{blink_expr})"]},
        "ChibiEyeRightClosed": {"scale": f"({chibi_r})&&({blink_expr})"},
        "ChibiEyeLeftClosed": {"scale": f"({chibi_l})&&({blink_expr})"},
        "ChibiEyeRightDeadpan": {"scale": chibi_deadpan},
        "ChibiEyeLeftDeadpan": {"scale": chibi_deadpan},
        "ysmGlow_ChibiRightPupil": {"scale": no_special_r},
        "ysmGlow_ChibiLeftPupil": {"scale": no_special_l},
        "ysmGlow_ChibiRightStar": {"scale": "v.g_eye==2"},
        "ysmGlow_ChibiLeftStar": {"scale": "v.g_eye==2"},
        "ysmGlow_ChibiRightHeart": {"scale": "v.g_eye==3"},
        "ysmGlow_ChibiLeftHeart": {"scale": "v.g_eye==3"},
        "ysmGlow_ChibiRightSparkle": {"scale": "(v.g_eye==6)||((v.g_eye==8)&&(v.g_def_rsparkle??0))"},
        "ysmGlow_ChibiLeftSparkle": {"scale": "v.g_eye==6"},
        "ysmGlow_ChibiRightSwirl": {"scale": "v.g_eye==12", "rotation": [0, 0, "(v.g_eye==12)?(math.floor(q.life_time*4)*90):0"]},
        "ysmGlow_ChibiLeftSwirl": {"scale": "v.g_eye==12", "rotation": [0, 0, "(v.g_eye==12)?(-math.floor(q.life_time*4)*90):0"]},
    }
    iris_rules = {
        "Right": {
            "Default": "(v.g_iris==0)||(v.g_iris==2)", "Pink": "v.g_iris==1",
            "Red": "(v.g_iris==3)||(v.g_iris==9)", "Gold": "(v.g_iris==4)||(v.g_iris==10)",
            "Green": "v.g_iris==5", "Cyan": "v.g_iris==6", "Purple": "v.g_iris==7", "Silver": "v.g_iris==8",
        },
        "Left": {
            "Default": "v.g_iris==0", "Pink": "(v.g_iris==1)||(v.g_iris==2)",
            "Red": "v.g_iris==3", "Gold": "v.g_iris==4",
            "Green": "(v.g_iris==5)||(v.g_iris==10)", "Cyan": "(v.g_iris==6)||(v.g_iris==9)",
            "Purple": "v.g_iris==7", "Silver": "v.g_iris==8",
        },
    }
    for side, cmap in iris_rules.items():
        for cname, expr in cmap.items():
            p4_bones[f"ysmGlow_Chibi{side}Iris{cname}"] = {"scale": expr}
    anims["parallel4"] = {"loop": True, "animation_length": 1, "bones": p4_bones}

    # 5. Decouple idle/walk/run/jump cleanly into normal_* and chibi_* (routed by player.post_main!)
    for name in ("idle", "walk", "run", "jump"):
        anims[f"normal_{name}"] = anims[name]
        anims[name] = {"loop": True}
    anims.update(_build_standalone_chibi_animations())

    # 6. Replace repeated hardcoded height formulas with unified v.g_h_leg / v.g_h_wid computed once in chibi_pre_state
    H_LEG = "math.max(0.4,(1+(v.roaming.gemini_height_delta??0))*(1+(v.roaming.gemini_leg_delta??0)))"
    H_WID = "math.max(0.4,(1+(v.roaming.gemini_height_delta??0))*(1+(v.roaming.gemini_width_delta??0)))"

    def _use_unified_height_vars(obj: Any) -> Any:
        if isinstance(obj, str):
            return obj.replace(H_LEG, "(v.g_h_leg??1)").replace(H_WID, "(v.g_h_wid??1)")
        if isinstance(obj, list):
            return [_use_unified_height_vars(x) for x in obj]
        if isinstance(obj, dict):
            return {k: _use_unified_height_vars(v) for k, v in obj.items()}
        return obj

    for aname, ad in anims.items():
        if aname not in ("parallel2", "chibi_pre_state") and "bones" in ad:
            ad["bones"] = _use_unified_height_vars(ad["bones"])

    # Ground-contact Y offsets in Q-version (0.72 scale):
    # - sneak / sneaking: +1.0 so crouched knees/feet sit cleanly on top of the ground (no floating/sinking)
    # - boat: +3.5 so skirt, legs & feet sit cleanly above the boat floorboards (no floor clipping)
    for sn in ("sneak", "sneaking"):
        if sn in anims and "All" in anims[sn].get("bones", {}) and "position" in anims[sn]["bones"]["All"]:
            pos = anims[sn]["bones"]["All"]["position"]
            if isinstance(pos, list) and len(pos) == 3:
                pos[1] = f"({pos[1]})+(({CHIBI_COND})?1.0:0)"
    if "boat" in anims and "All" in anims["boat"].get("bones", {}):
        b_pos = anims["boat"]["bones"]["All"].get("position", [0, 0, 0])
        if isinstance(b_pos, list) and len(b_pos) == 3:
            b_pos[1] = f"({b_pos[1]})+(({CHIBI_COND})?3.5:0)"
            anims["boat"]["bones"]["All"]["position"] = b_pos

    ANIM_P.write_text(json.dumps(anim_data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # 7. Update extra.animation.json (unified v.g_h_leg/wid, global extra23 ^ mouth, Q-version overhead arm clearance)
    extra_data = json.loads(EXTRA_ANIM_P.read_text(encoding="utf-8"))

    def _offset_rot_kf(rot_val: Any, fn) -> Any:
        if isinstance(rot_val, dict):
            if "post" in rot_val:
                out = dict(rot_val)
                out["post"] = _offset_rot_kf(rot_val["post"], fn)
                if "pre" in rot_val:
                    out["pre"] = _offset_rot_kf(rot_val["pre"], fn)
                return out
            return {ts: _offset_rot_kf(kf, fn) for ts, kf in rot_val.items()}
        if isinstance(rot_val, list) and len(rot_val) == 3 and all(isinstance(v, (int, float)) for v in rot_val):
            dx, dy, dz = fn(float(rot_val[0]), float(rot_val[1]), float(rot_val[2]))
            if dx == 0 and dy == 0 and dz == 0:
                return rot_val
            res = list(rot_val)
            for idx, d in enumerate((dx, dy, dz)):
                if d != 0:
                    res[idx] = f"({CHIBI_COND})?({round(rot_val[idx] + d, 3)}):({rot_val[idx]})"
            return res
        return rot_val

    for ename, ad in extra_data.get("animations", {}).items():
        if "bones" not in ad:
            continue
        ad["bones"] = _use_unified_height_vars(ad["bones"])
        bones = ad["bones"]
        if ename == "extra23" and "EyeLidCrease" in bones and "position" in bones["EyeLidCrease"]:
            pos = bones["EyeLidCrease"]["position"]
            if isinstance(pos, list) and len(pos) == 3 and isinstance(pos[0], str):
                pos[0] = pos[0].replace("v.g_def_mouth=4", "v.g_def_mouth=9")
        if ename == "extra31":
            for bn, delta in (("RightArm", (-14, 0, -10)), ("LeftArm", (-14, 0, 10)), ("RightForeArm", (0, 0, -34)), ("LeftForeArm", (0, 0, 34))):
                if bn in bones and "rotation" in bones[bn]:
                    bones[bn]["rotation"] = _offset_rot_kf(bones[bn]["rotation"], lambda x, y, z, d=delta: d)
        else:
            for side, sign in (("RightArm", 1), ("LeftArm", -1)):
                if side in bones and "rotation" in bones[side]:
                    def _clear(x: float, y: float, z: float, s: int = sign):
                        if x < -130:
                            return (0, 0, -28 * s)
                        if x < -100:
                            return (0, 0, -16 * s)
                        if z * s > 95:
                            return (-10, 0, -14 * s)
                        return (0, 0, 0)
                    bones[side]["rotation"] = _offset_rot_kf(bones[side]["rotation"], _clear)

    EXTRA_ANIM_P.write_text(json.dumps(extra_data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("Updated main.animation.json (0 edits to pre_parallel0, 0 parallel conflicts, unified v.g_h_leg/wid, 10-state duangduang) & extra.animation.json")
