"""Build pure-scale Q-version (Chibi) mode + full NIjikori-style eye expression system & animations.

Design principles:
1. ZERO extra body/arm/leg/skirt/hood geometry: reuse 100% of Gemini's original sculpted model!
2. Safe keyframe-dict wrapping (`_wrap_val`): never stringifies dicts into Molang.
3. Solid flat chest locked in Q-version (`ChestVolumeScale=[1,1,1]`, `ChestPhysics.scale=[1,1,0.55]`).
4. Full NIjikori-style Q-version eye expression system on reused `Head` (packed into existing free
   256x32 strip at (128, 480)..(384, 512) inside 512x512 pixel.png — zero texture resize!):
   - Split per-eye (`ChibiEyeRight` / `ChibiEyeLeft`) so Wink (`v.g_eye==8`) works natively!
   - All 11 iris colors (`v.g_iris=0..10`, including all 3 heterochromia modes!) supported!
   - All special open-eye expressions adapted in NIjikori style:
     * Default (0), Star (2), Heart (3), Big Eye (5), Sparkle/Watery (6), Wink (8),
       Deadpan half-lid (11), Swirl (12), plus natural blinking!
   - Full-symbol expressions (`> <` 1, Cry 4, Awesome 7, Blank 9, `X X` 10) pass through cleanly.
5. Independent Q-version animations (`idle`, `walk`, `run`, `sit`, `ride`, `boat`) aligned to
   NIjikori's exact bind-pose + animation deltas.
6. `Q版形态（平胸）` appended at `config_forms[29]` with `lang/zh_cn.json` & `lang/en_us.json` synced.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
PACK = ROOT / "pack"
TEX_P = PACK / "textures" / "pixel.png"
TEX_S = PACK / "textures" / "pixel_s.png"
MAIN_GEO_P = PACK / "models" / "main.json"
ANIM_P = PACK / "animations" / "main.animation.json"
YSM_P = PACK / "ysm.json"
LANG_ZH_P = PACK / "lang" / "zh_cn.json"
LANG_EN_P = PACK / "lang" / "en_us.json"

# Existing verified empty 256x32 strip inside 512x512 pixel.png: (128, 480)..(384, 512)
U0, V0 = 128, 480

# 8 base NIjikori iris colors matching Gemini's 11 iris_color options (0..10)
IRIS_PALETTES = {
    "Default": (106, 174, 255, 255),  # 0: Gemini starlight blue
    "Pink":    (238, 134, 224, 255),  # 1, 2: Pink-purple
    "Red":     (242, 86, 108, 255),   # 3, 9: Crimson red
    "Gold":    (246, 194, 78, 255),   # 4, 10: Amber gold (closest to NIjikori!)
    "Green":   (92, 224, 152, 255),   # 5, 10: Emerald green
    "Cyan":    (94, 226, 248, 255),   # 6, 9: Ice cyan
    "Purple":  (180, 120, 255, 255),  # 7: Amethyst purple
    "Silver":  (214, 226, 242, 255),  # 8: Silver white
}


def _sample_head_skin(img: Image.Image, main_data: dict) -> Tuple[int, int, int, int]:
    for b in main_data["minecraft:geometry"][0]["bones"]:
        if b["name"] == "Head" and b.get("cubes"):
            uv = b["cubes"][0].get("uv", {})
            if isinstance(uv, dict) and "north" in uv:
                u, v = uv["north"]["uv"]
                w, h = uv["north"]["uv_size"]
                sx = int(round(u + w * 0.5))
                sy = int(round(v + h * 0.78))
                px = img.getpixel((sx, sy))
                if px[3] > 200:
                    return px
    return (226, 198, 186, 255)


def paint_nijikori_eye_sprites(main_data: dict) -> Dict[str, Tuple[int, int, int, int]]:
    """Paint NIjikori-style eye sprites, 8 iris colors, and Star/Heart/Sparkle/Swirl overlays."""
    img_p = Image.open(TEX_P).convert("RGBA")
    img_s = Image.open(TEX_S).convert("RGBA")
    assert img_p.size == (512, 512), f"Expected 512x512 pixel.png, got {img_p.size}"

    skin = _sample_head_skin(img_p, main_data)

    LASH = (22, 6, 63, 255)           # #16063f deep midnight indigo (exact NIjikori)
    SCLERA_SH = (177, 214, 250, 255)  # #b1d6fa soft ice-blue upper/side sclera shadow
    WHITE = (255, 255, 255, 255)
    STAR_C = (255, 246, 160, 255)     # Bright starlight yellow-white
    HEART_C = (255, 92, 162, 255)     # Bright love pink
    HEART_HI = (255, 196, 224, 255)
    SWIRL_C = (232, 244, 255, 255)
    TRANS = (0, 0, 0, 0)

    # LabPBR pixel_s.png: alpha 1..254 = emissive intensity (255 = non-emissive)
    GLOW_IRIS = (120, 0, 0, 120)
    GLOW_BRIGHT = (200, 0, 0, 210)

    dp = ImageDraw.Draw(img_p)
    ds = ImageDraw.Draw(img_s)
    uvs: Dict[str, Tuple[int, int, int, int]] = {}

    def reg(name: str, ox: int, oy: int, w: int, h: int) -> Tuple[int, int]:
        x, y = U0 + ox, V0 + oy
        uvs[name] = (x, y, w, h)
        return x, y

    # 1. Sampled face skin backing (8x8)
    x, y = reg("skin", 0, 0, 8, 8)
    dp.rectangle([x, y, x + 7, y + 7], fill=skin)

    # 2. NIjikori 4x3 sclera
    x, y = reg("sclera", 10, 0, 4, 3)
    sclera_rows = [
        [SCLERA_SH, SCLERA_SH, SCLERA_SH, SCLERA_SH],
        [SCLERA_SH, WHITE, WHITE, SCLERA_SH],
        [WHITE, WHITE, WHITE, WHITE],
    ]
    for ry, row in enumerate(sclera_rows):
        for rx, col in enumerate(row):
            dp.point((x + rx, y + ry), fill=col)

    # 3. 8 NIjikori 3x3 iris color swatches (row 0..1 = #16063f, row 2 = luminous color)
    ox = 16
    for cname, low_col in IRIS_PALETTES.items():
        x, y = reg(f"iris_{cname}", ox, 0, 3, 3)
        for ry in range(3):
            col = LASH if ry < 2 else low_col
            for rx in range(3):
                dp.point((x + rx, y + ry), fill=col)
                if ry == 2:
                    ds.point((x + rx, y + ry), fill=GLOW_IRIS)
        ox += 5

    # 4. NIjikori 1x2 crisp vertical white catchlight
    x, y = reg("pupil", 60, 0, 1, 2)
    dp.point((x, y), fill=WHITE)
    dp.point((x, y + 1), fill=WHITE)
    ds.point((x, y), fill=GLOW_BRIGHT)
    ds.point((x, y + 1), fill=GLOW_BRIGHT)

    # 5. NIjikori 4x1 thick deep indigo upper lash
    x, y = reg("lash", 64, 0, 4, 1)
    dp.rectangle([x, y, x + 3, y], fill=LASH)

    # 6. Special pupil overlays (5x5 pixel art with transparent bg + LabPBR glow!)
    # 6a. Star (v.g_eye == 2)
    x, y = reg("star", 0, 12, 5, 5)
    star_pat = [
        "..*..",
        ".*W*.",
        "*WWW*",
        ".*W*.",
        "..*..",
    ]
    for ry, line in enumerate(star_pat):
        for rx, ch in enumerate(line):
            if ch != ".":
                dp.point((x + rx, y + ry), fill=WHITE if ch == "W" else STAR_C)
                ds.point((x + rx, y + ry), fill=GLOW_BRIGHT)

    # 6b. Heart (v.g_eye == 3)
    x, y = reg("heart", 8, 12, 5, 5)
    heart_pat = [
        ".H.H.",
        "HWHHH",
        "HHHHH",
        ".HHH.",
        "..H..",
    ]
    for ry, line in enumerate(heart_pat):
        for rx, ch in enumerate(line):
            if ch != ".":
                dp.point((x + rx, y + ry), fill=HEART_HI if ch == "W" else HEART_C)
                ds.point((x + rx, y + ry), fill=GLOW_BRIGHT)

    # 6c. Sparkle / Watery (v.g_eye == 6)
    x, y = reg("sparkle", 16, 12, 5, 5)
    sparkle_pat = [
        "WW...",
        "WW...",
        ".....",
        "...W.",
        ".W.W.",
    ]
    for ry, line in enumerate(sparkle_pat):
        for rx, ch in enumerate(line):
            if ch != ".":
                dp.point((x + rx, y + ry), fill=WHITE)
                ds.point((x + rx, y + ry), fill=GLOW_BRIGHT)

    # 6d. Swirl (v.g_eye == 12)
    x, y = reg("swirl", 24, 12, 5, 5)
    swirl_pat = [
        ".SSS.",
        "S...S",
        "S.SS.",
        "S....",
        ".SSS.",
    ]
    for ry, line in enumerate(swirl_pat):
        for rx, ch in enumerate(line):
            if ch != ".":
                dp.point((x + rx, y + ry), fill=SWIRL_C)
                ds.point((x + rx, y + ry), fill=GLOW_BRIGHT)

    # 7. Empty 1x1 transparent corner
    reg("empty", 120, 30, 1, 1)

    img_p.save(TEX_P)
    img_s.save(TEX_S)
    print(f"Painted NIjikori eyes + 8 iris colors + Star/Heart/Sparkle/Swirl at ({U0},{V0})..({U0+128},{V0+32})")
    return uvs


def _fuv(r: Tuple[int, int, int, int]) -> dict:
    return {"uv": [r[0], r[1]], "uv_size": [r[2], r[3]]}


def _plane(
    x0: float,
    y0: float,
    z: float,
    w: float,
    h: float,
    uv_rect: Tuple[int, int, int, int],
    empty_rect: Tuple[int, int, int, int],
    thick: float = 0.02,
    mirror_x: bool = False,
) -> dict:
    nuv = _fuv(uv_rect)
    if mirror_x:
        nuv = {"uv": [uv_rect[0] + uv_rect[2], uv_rect[1]], "uv_size": [-uv_rect[2], uv_rect[3]]}
    e = _fuv(empty_rect)
    return {
        "origin": [round(x0, 4), round(y0, 4), round(z, 4)],
        "size": [round(w, 4), round(h, 4), round(thick, 4)],
        "uv": {"north": nuv, "south": e, "east": e, "west": e, "up": e, "down": e},
    }


def add_chibi_eye_bones(main_data: dict, uvs: Dict[str, Tuple[int, int, int, int]]) -> None:
    bones: List[dict] = main_data["minecraft:geometry"][0]["bones"]
    if any(b["name"] == "ChibiEyeRight" for b in bones):
        raise RuntimeError("main.json already has ChibiEyeRight! Reset pack/models/main.json first.")

    e = uvs["empty"]
    new_bones: List[dict] = []

    for side, is_left in (("Right", False), ("Left", True)):
        # Symmetric coordinates (Right = -X, Left = +X)
        piv_x = 1.12 if is_left else -1.12
        skin_x = 0.0 if is_left else -1.98
        sclera_x = 0.44 if is_left else -1.82
        iris_x = 0.62 if is_left else -1.56
        pupil_x = 1.08 if is_left else -1.38
        lash_x = 0.42 if is_left else -1.86
        wing_x = 1.84 if is_left else -2.12
        ov_x = 0.64 if is_left else -1.54  # 0.90 wide centered on iris

        # 1. Per-eye open base (skin backing + NIjikori sclera + thick dark lash + outer wing)
        new_bones.append(
            {
                "name": f"ChibiEye{side}",
                "parent": "Head",
                "pivot": [piv_x, 20.75, -2.78],
                "cubes": [
                    _plane(skin_x, 20.16, -2.742, 1.98, 1.56, uvs["skin"], e),
                    _plane(sclera_x, 20.22, -2.762, 1.38, 1.06, uvs["sclera"], e, mirror_x=is_left),
                    _plane(lash_x, 21.08, -2.822, 1.44, 0.34, uvs["lash"], e, thick=0.03),
                    _plane(wing_x, 20.88, -2.822, 0.28, 0.22, uvs["lash"], e, thick=0.03),
                ],
            }
        )

        # 2. All 8 NIjikori iris color variants (children of ChibiEye{side})
        for cname in IRIS_PALETTES:
            new_bones.append(
                {
                    "name": f"ysmGlow_Chibi{side}Iris{cname}",
                    "parent": f"ChibiEye{side}",
                    "pivot": [piv_x, 20.75, -2.78],
                    "cubes": [
                        _plane(iris_x, 20.22, -2.782, 0.94, 1.02, uvs[f"iris_{cname}"], e, mirror_x=is_left),
                    ],
                }
            )

        # 3. Default NIjikori 1x2 white catchlight (hidden when Star/Heart/Sparkle/Swirl active)
        new_bones.append(
            {
                "name": f"ysmGlow_Chibi{side}Pupil",
                "parent": f"ChibiEye{side}",
                "pivot": [piv_x, 20.75, -2.80],
                "cubes": [
                    _plane(pupil_x, 20.52, -2.802, 0.30, 0.50, uvs["pupil"], e, mirror_x=is_left),
                ],
            }
        )

        # 4. Special pupil overlays (Star, Heart, Sparkle, Swirl) right inside the NIjikori iris!
        for ov_name, uv_key in (("Star", "star"), ("Heart", "heart"), ("Sparkle", "sparkle"), ("Swirl", "swirl")):
            new_bones.append(
                {
                    "name": f"ysmGlow_Chibi{side}{ov_name}",
                    "parent": f"ChibiEye{side}",
                    "pivot": [round(ov_x + 0.45, 4), 20.72, -2.808],
                    "cubes": [
                        _plane(ov_x, 20.27, -2.806, 0.90, 0.90, uvs[uv_key], e),
                    ],
                }
            )

        # 5. Per-eye closed blink line
        closed_lash_x = 0.46 if is_left else -1.84
        closed_wing_x = 1.84 if is_left else -2.08
        new_bones.append(
            {
                "name": f"ChibiEye{side}Closed",
                "parent": "Head",
                "pivot": [piv_x, 20.75, -2.78],
                "cubes": [
                    _plane(skin_x, 20.16, -2.742, 1.98, 1.56, uvs["skin"], e),
                    _plane(closed_lash_x, 20.62, -2.822, 1.38, 0.26, uvs["lash"], e, thick=0.03),
                    _plane(closed_wing_x, 20.68, -2.822, 0.24, 0.20, uvs["lash"], e, thick=0.03),
                ],
            }
        )

        # 6. NIjikori half-lidded deadpan / sleepy eye (v.g_eye == 11)
        new_bones.append(
            {
                "name": f"ChibiEye{side}Deadpan",
                "parent": "Head",
                "pivot": [piv_x, 20.75, -2.78],
                "cubes": [
                    _plane(skin_x, 20.16, -2.742, 1.98, 1.56, uvs["skin"], e),
                    _plane(sclera_x, 20.22, -2.762, 1.38, 0.62, uvs["sclera"], e, mirror_x=is_left),
                    _plane(iris_x, 20.22, -2.782, 0.94, 0.56, uvs["iris_Default"], e, mirror_x=is_left),
                    _plane(lash_x, 20.78, -2.822, 1.44, 0.30, uvs["lash"], e, thick=0.03),
                    _plane(wing_x, 20.70, -2.822, 0.26, 0.20, uvs["lash"], e, thick=0.03),
                ],
            }
        )

    bones.extend(new_bones)
    MAIN_GEO_P.write_text(json.dumps(main_data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Updated main.json: +{len(new_bones)} NIjikori chibi eye expression bones (total bones={len(bones)}, zero body geometry added)")


def _wrap_val(cond: str, chibi_expr: Any, orig_val: Any) -> Any:
    """Safely wrap a Molang scalar, 3-vector, or keyframe dict WITHOUT ever stringifying a dict!"""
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
        return [f"({cond})?({c}):({o})" for c, o in zip(c_list, orig_val)]
    c_scalar = chibi_expr[0] if isinstance(chibi_expr, list) else chibi_expr
    return f"({cond})?({c_scalar}):({orig_val})"


def _merge_chibi_pose(anim_obj: dict, cond: str, chibi_bones: Dict[str, Dict[str, Any]]) -> None:
    bones = anim_obj.setdefault("bones", {})
    for bn, chans in chibi_bones.items():
        b = bones.setdefault(bn, {})
        for ch, c_expr in chans.items():
            if ch in b:
                b[ch] = _wrap_val(cond, c_expr, b[ch])
            else:
                default = [1, 1, 1] if ch == "scale" else [0, 0, 0]
                b[ch] = _wrap_val(cond, c_expr, default)


def update_animations() -> None:
    anim_data = json.loads(ANIM_P.read_text(encoding="utf-8"))
    anims = anim_data["animations"]
    chibi_cond = "v.roaming.gemini_chibi??0"

    # 0. Reset per-frame chibi animation state flags in pre_parallel0 so parallel2/parallel3
    #    know deterministically whether walk/run/jump is active (zero false triggers in fly/elytra_fly!)
    pp0_all = anims["pre_parallel0"]["bones"]["All"]["rotation"]
    pp0_all[2] = pp0_all[2].replace(
        "return 0;",
        "v.g_chibi_run=0;v.g_chibi_walk=0;v.g_chibi_jump=0;return 0;",
    )

    # 1. Pure-scale Q-version proportions in parallel2 (100% UNIFORM scales on All/Body/AllHead -> ZERO shear!)
    p2 = anims["parallel2"]["bones"]
    p2["All"]["scale"] = _wrap_val(chibi_cond, [0.72, 0.72, 0.72], p2["All"]["scale"])

    body_sc = p2["Body"]["scale"]
    prefix, tail = body_sc[0].rsplit(";", 1)
    # Auto > < eyes (eye=1) during Q-version sprint (matching 17_mini run!) unless manual/extra eye is active
    prefix = prefix.replace(
        ":(v.g_def_eye??0))",
        f":(((({chibi_cond})&&(v.g_chibi_run??0)&&(!(v.g_def_eye??0)))?1:(v.g_def_eye??0))))",
    )
    p2["Body"]["scale"] = [
        f"{prefix};({chibi_cond})?1:({tail})",
        f"({chibi_cond})?1:({body_sc[1]})",
        f"({chibi_cond})?1:({body_sc[2]})",
    ]
    p2["AllHead"]["scale"] = _wrap_val(chibi_cond, [1.38, 1.38, 1.38], p2["AllHead"]["scale"])

    # 2. Solid flat chest locked in parallel1
    p1 = anims["parallel1"]["bones"]
    p1["ChestVolumeScale"]["scale"] = _wrap_val(chibi_cond, [1, 1, 1], p1["ChestVolumeScale"]["scale"])
    p1["ChestVolume"]["rotation"] = _wrap_val(chibi_cond, [0, 0, 0], p1["ChestVolume"]["rotation"])
    p1["ChestVolume"]["position"] = _wrap_val(chibi_cond, [0, 0, 0], p1["ChestVolume"]["position"])
    p1["ChestPhysics"]["rotation"] = _wrap_val(chibi_cond, [0, 0, 0], p1["ChestPhysics"]["rotation"])
    p1["ChestPhysics"]["position"] = _wrap_val(chibi_cond, [0, 0, 0], p1["ChestPhysics"]["position"])
    p1["ChestPhysics"]["scale"] = _wrap_val(chibi_cond, [1, 1, 0.55], p1["ChestPhysics"]["scale"])

    # 3. Hide normal eyes/lashes/crease/deadpan in parallel3 & EyeRight/EyeLeft in pre_parallel1
    #    for ALL open-eye expressions (v.g_show_r / v.g_show_l) AND Deadpan (v.g_eye==11)!
    chibi_r = f"({chibi_cond})&&(v.g_show_r)"
    chibi_l = f"({chibi_cond})&&(v.g_show_l)"
    chibi_deadpan = f"({chibi_cond})&&(v.g_eye==11)"
    chibi_any_eye = f"({chibi_cond})&&(v.g_show_r||v.g_show_l||(v.g_eye==11))"
    chibi_def_brow = f"({chibi_cond})&&(v.g_brow==0)"
    chibi_def_mouth = f"({chibi_cond})&&(v.g_mouth==0)"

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
    # Hide ALL 6 eyebrow bones + default cheek blush bars unconditionally in Q-version (clean NIjikori face)
    for bn in ("BrowRight", "BrowLeft", "BrowRightAngry", "BrowLeftAngry", "BrowRightSad", "BrowLeftSad", "CheekRight", "CheekLeft"):
        if bn in p3 and "scale" in p3[bn]:
            p3[bn]["scale"] = _wrap_val(chibi_cond, 0, p3[bn]["scale"])
    if "MouthSmile" in p3 and "scale" in p3["MouthSmile"]:
        p3["MouthSmile"]["scale"] = _wrap_val(chibi_def_mouth, 0, p3["MouthSmile"]["scale"])

    # 3b. 17_mini-style "duangduang" second-order squash-and-stretch spring on Head.scale in Q-version
    #     Strictly gated on walk/run/jump flags so fly & elytra_fly have ZERO duangduang!
    #     Uses unique v.g_chibi_dq (never colliding with pre_parallel0's v.g_cd chest delta).
    if "Head" in p3 and "scale" in p3["Head"]:
        duang_init = (
            f"v.g_chibi_dq=({chibi_cond})?math.clamp("
            "ysm.second_order('gemini_chibi_duang',(v.g_chibi_jump??0)?math.clamp(q.vertical_speed*0.015,-0.10,0.10):0,3.2,0.34,0)"
            "+((v.g_chibi_run??0)?(0.095*math.max(0,math.sin(q.modified_distance_moved*257.14))*v.gemini_run_env):0)"
            "+((v.g_chibi_walk??0)?(0.045*math.sin(q.modified_distance_moved*257.14)*v.gemini_walk_env):0)"
            "+((!(v.g_chibi_run??0))&&(!(v.g_chibi_walk??0))&&(!(v.g_chibi_jump??0))&&(q.ground_speed<0.1)&&(math.abs(q.vertical_speed)<0.1)?(0.012*math.sin(q.life_time*120)):0)"
            ",-0.11,0.11):0;"
        )
        p3["Head"]["scale"] = [
            f"{duang_init}1+v.g_cry_sq-v.g_chibi_dq",
            "1-v.g_cry_sq+v.g_chibi_dq",
            "1+0.55*v.g_cry_sq-0.5*v.g_chibi_dq",
        ]

    # Reposition & scale red-face, dark-circles, and mouth expressions ONLY when chibi eyes are active
    # (keep MouthAwesome & symbol-eye faces like > < / 乐子脸 at their exact native spacing!)
    def _scale_and_pos_chibi(bone_name: str, sx: float, sy: float, dy: float) -> None:
        if bone_name not in p3:
            p3[bone_name] = {}
        bd = p3[bone_name]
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
        _scale_and_pos_chibi(bn, sx, sy, dy)

    # Safely wrap pre_parallel1 EyeRight/EyeLeft keyframe dicts
    pp1 = anims["pre_parallel1"]["bones"]
    if "EyeRight" in pp1 and "scale" in pp1["EyeRight"]:
        pp1["EyeRight"]["scale"] = _wrap_val(f"({chibi_r})||({chibi_deadpan})", 0, pp1["EyeRight"]["scale"])
    if "EyeLeft" in pp1 and "scale" in pp1["EyeLeft"]:
        pp1["EyeLeft"]["scale"] = _wrap_val(f"({chibi_l})||({chibi_deadpan})", 0, pp1["EyeLeft"]["scale"])

    # 4. Control all NIjikori chibi eye bones, 11 iris colors, special pupils, blink & deadpan in parallel4!
    blink_expr = "(((v.roaming.gemini_no_blink??0)==0)&&(!(v.g_no_blink_swirl??0))&&(math.mod(q.life_time,4.2)>4.05))"
    big_x = "((v.g_eye==5)?1.08:1)"
    big_y = "((v.g_eye==5)?1.14:1)"
    no_special_r = "(v.g_eye!=2)&&(v.g_eye!=3)&&(v.g_eye!=6)&&(v.g_eye!=12)&&(!((v.g_eye==8)&&(v.g_def_rsparkle??0)))"
    no_special_l = "(v.g_eye!=2)&&(v.g_eye!=3)&&(v.g_eye!=6)&&(v.g_eye!=12)"

    p4_bones: Dict[str, dict] = {
        "ChibiEyeRight": {
            "scale": [
                f"(({chibi_r})&&(!{blink_expr}))*{big_x}",
                f"(({chibi_r})&&(!{blink_expr}))*{big_y}",
                f"({chibi_r})&&(!{blink_expr})",
            ]
        },
        "ChibiEyeLeft": {
            "scale": [
                f"(({chibi_l})&&(!{blink_expr}))*{big_x}",
                f"(({chibi_l})&&(!{blink_expr}))*{big_y}",
                f"({chibi_l})&&(!{blink_expr})",
            ]
        },
        "ChibiEyeRightClosed": {"scale": f"({chibi_r})&&({blink_expr})"},
        "ChibiEyeLeftClosed": {"scale": f"({chibi_l})&&({blink_expr})"},
        "ChibiEyeRightDeadpan": {"scale": chibi_deadpan},
        "ChibiEyeLeftDeadpan": {"scale": chibi_deadpan},
        # Default catchlight (hidden when Star/Heart/Sparkle/Swirl active)
        "ysmGlow_ChibiRightPupil": {"scale": no_special_r},
        "ysmGlow_ChibiLeftPupil": {"scale": no_special_l},
        # Special pupil overlays (Star 2, Heart 3, Sparkle 6, Swirl 12)
        "ysmGlow_ChibiRightStar": {"scale": "v.g_eye==2"},
        "ysmGlow_ChibiLeftStar": {"scale": "v.g_eye==2"},
        "ysmGlow_ChibiRightHeart": {"scale": "v.g_eye==3"},
        "ysmGlow_ChibiLeftHeart": {"scale": "v.g_eye==3"},
        "ysmGlow_ChibiRightSparkle": {"scale": "(v.g_eye==6)||((v.g_eye==8)&&(v.g_def_rsparkle??0))"},
        "ysmGlow_ChibiLeftSparkle": {"scale": "v.g_eye==6"},
        "ysmGlow_ChibiRightSwirl": {
            "scale": "v.g_eye==12",
            "rotation": [0, 0, "(v.g_eye==12)?(math.floor(q.life_time*4)*90):0"],
        },
        "ysmGlow_ChibiLeftSwirl": {
            "scale": "v.g_eye==12",
            "rotation": [0, 0, "(v.g_eye==12)?(-math.floor(q.life_time*4)*90):0"],
        },
    }

    # Exact 11 iris color rules matching Gemini's normal eye system (including heterochromia 2, 9, 10!)
    iris_rules = {
        "Right": {
            "Default": "(v.g_iris==0)||(v.g_iris==2)",
            "Pink": "v.g_iris==1",
            "Red": "(v.g_iris==3)||(v.g_iris==9)",
            "Gold": "(v.g_iris==4)||(v.g_iris==10)",
            "Green": "v.g_iris==5",
            "Cyan": "v.g_iris==6",
            "Purple": "v.g_iris==7",
            "Silver": "v.g_iris==8",
        },
        "Left": {
            "Default": "v.g_iris==0",
            "Pink": "(v.g_iris==1)||(v.g_iris==2)",
            "Red": "v.g_iris==3",
            "Gold": "v.g_iris==4",
            "Green": "(v.g_iris==5)||(v.g_iris==10)",
            "Cyan": "(v.g_iris==6)||(v.g_iris==9)",
            "Purple": "v.g_iris==7",
            "Silver": "v.g_iris==8",
        },
    }
    for side, cmap in iris_rules.items():
        for cname, expr in cmap.items():
            p4_bones[f"ysmGlow_Chibi{side}Iris{cname}"] = {"scale": expr}

    anims["parallel4"] = {"loop": True, "animation_length": 1, "bones": p4_bones}

    # 5. Independent NIjikori Q-version animations (exact bind_pose + animation deltas!)
    _merge_chibi_pose(
        anims["idle"],
        chibi_cond,
        {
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
    )
    _merge_chibi_pose(
        anims["walk"],
        chibi_cond,
        {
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
    )
    # 17_mini-style Q-version sprint: exact 3-harmonic Fourier fit of 17_mini's 16-frame run cycle
    # (proper knee-thigh phase, 117.5° recovery tuck, -12.5° back lean + Z-shift, -17° chin up + ±17° wag,
    #  ±95° wide flung-back arms with ysm.has_mainhand guard, synced to q.modified_distance_moved!)
    w1 = "q.modified_distance_moved*128.57"
    w2 = "q.modified_distance_moved*257.14"
    w3 = "q.modified_distance_moved*385.71"
    _merge_chibi_pose(
        anims["run"],
        chibi_cond,
        {
            "All": {
                "rotation": [0, 0, "0.4*ysm.head_yaw"],
                "position": [
                    0,
                    f"(-0.65-0.16*math.cos({w2})-0.46*math.sin({w2}))*v.gemini_run_env",
                    f"(0.22+0.09*math.cos({w2})+0.22*math.sin({w2}))*v.gemini_run_env",
                ],
            },
            "Body": {
                "rotation": ["-12.5*v.gemini_run_env", 0, 0],
            },
            "Head": {
                "rotation": [
                    f"(-16.87+0.93*math.cos({w2})-1.69*math.sin({w2}))*v.gemini_run_env",
                    f"(17.0*math.cos({w1})-0.39*math.sin({w1}))*v.gemini_run_env",
                    f"(-0.8*math.cos({w1}))*v.gemini_run_env",
                ]
            },
            "LeftArm": {
                "rotation": [
                    "22.5*v.gemini_run_env",
                    f"(-2.4+2.4*math.cos({w1}))*v.gemini_run_env",
                    f"(-95-6*math.cos({w1}))*v.gemini_run_env",
                ]
            },
            "RightArm": {
                "rotation": [
                    "(ysm.has_mainhand?12.4:22.5)*v.gemini_run_env",
                    f"(ysm.has_mainhand?-1.6:(2.4-2.4*math.cos({w1})))*v.gemini_run_env",
                    f"(ysm.has_mainhand?12:(95+6*math.cos({w1})))*v.gemini_run_env",
                ]
            },
            "LeftForeArm": {"rotation": [-8, 0, 0]},
            "RightForeArm": {"rotation": ["ysm.has_mainhand?-30:-8", 0, 0]},
            "LeftLeg": {
                "rotation": [
                    f"(-5.53-29.0*math.cos({w1})+26.95*math.sin({w1})+2.43*math.cos({w2})-2.40*math.sin({w2})-4.05*math.cos({w3})+0.52*math.sin({w3}))*v.gemini_run_env",
                    0,
                    -5.0,
                ]
            },
            "RightLeg": {
                "rotation": [
                    f"(-5.53+29.0*math.cos({w1})-26.95*math.sin({w1})+2.43*math.cos({w2})-2.40*math.sin({w2})+4.05*math.cos({w3})-0.52*math.sin({w3}))*v.gemini_run_env",
                    0,
                    5.0,
                ]
            },
            "LeftLowerLeg": {
                "rotation": [
                    f"(48.09-33.43*math.cos({w1})-30.41*math.sin({w1})-0.17*math.cos({w2})+22.44*math.sin({w2})-1.34*math.cos({w3})-2.97*math.sin({w3}))*v.gemini_run_env",
                    0,
                    0,
                ]
            },
            "RightLowerLeg": {
                "rotation": [
                    f"(48.09+33.43*math.cos({w1})+30.41*math.sin({w1})-0.17*math.cos({w2})+22.44*math.sin({w2})+1.34*math.cos({w3})+2.97*math.sin({w3}))*v.gemini_run_env",
                    0,
                    0,
                ]
            },
        },
    )
    # Stamp deterministic animation-state flags on walk/run/jump All.rotation[2]
    def _stamp_flag(anim_name: str, flag_stmt: str) -> None:
        all_b = anims[anim_name].setdefault("bones", {}).setdefault("All", {})
        rot = all_b.get("rotation")
        if rot is None:
            all_b["rotation"] = [0, 0, f"{flag_stmt}0"]
        elif isinstance(rot, list) and len(rot) == 3:
            rot[2] = f"{flag_stmt}({rot[2]})"
        elif isinstance(rot, dict):
            for ts, kf in rot.items():
                vec = kf["post"] if isinstance(kf, dict) and "post" in kf else kf
                if isinstance(vec, list) and len(vec) == 3:
                    vec[2] = f"{flag_stmt}({vec[2]})"
                if isinstance(kf, dict) and "pre" in kf and isinstance(kf["pre"], list) and len(kf["pre"]) == 3:
                    kf["pre"][2] = f"{flag_stmt}({kf['pre'][2]})"

    _stamp_flag("walk", "v.g_chibi_walk=1;")
    _stamp_flag("run", "v.g_chibi_run=1;")
    _stamp_flag("jump", "v.g_chibi_jump=1;")
    # NIjikori-style Q-version jump (vertical_speed-reactive arms + tucked legs)
    v_sig = "(q.vertical_speed/(math.abs(q.vertical_speed)+0.0001)*(1-math.exp(-0.1*math.abs(q.vertical_speed)))*30)"
    _merge_chibi_pose(
        anims["jump"],
        chibi_cond,
        {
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
    )
    # 6. Universal height-scale adaptation for ALL normal animations (sneak, sneaking, sit, ride, ride_pig, boat,
    #    swim, climb, ladder, jump, walk, run, and all extra* animations) -> zero sinking/clipping while keeping
    #    normal-mode sit/ride/boat animations!
    H_LEG = "math.max(0.4,(1+(v.roaming.gemini_height_delta??0))*(1+(v.roaming.gemini_leg_delta??0)))"
    H_WID = "math.max(0.4,(1+(v.roaming.gemini_height_delta??0))*(1+(v.roaming.gemini_width_delta??0)))"
    R_LEG = f"(({chibi_cond})?0.72:{H_LEG})"
    R_WID = f"(({chibi_cond})?0.72:{H_WID})"

    def _adapt_height_exprs(obj: Any) -> Any:
        if isinstance(obj, str):
            return obj.replace(H_LEG, R_LEG).replace(H_WID, R_WID)
        if isinstance(obj, list):
            return [_adapt_height_exprs(x) for x in obj]
        if isinstance(obj, dict):
            return {k: _adapt_height_exprs(v) for k, v in obj.items()}
        return obj

    for aname, ad in anims.items():
        if aname == "parallel2":
            continue
        if "bones" in ad:
            ad["bones"] = _adapt_height_exprs(ad["bones"])

    # Lift sneak/sneaking slightly in Q-version so crouched feet/knees sit cleanly on top of the ground
    for sn in ("sneak", "sneaking"):
        if sn in anims and "All" in anims[sn].get("bones", {}) and "position" in anims[sn]["bones"]["All"]:
            pos = anims[sn]["bones"]["All"]["position"]
            if isinstance(pos, list) and len(pos) == 3:
                pos[1] = f"({pos[1]})+(({chibi_cond})?1.0:0)"

    ANIM_P.write_text(json.dumps(anim_data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    extra_p = ANIM_P.parent / "extra.animation.json"
    extra_data = json.loads(extra_p.read_text(encoding="utf-8"))

    def _offset_rot_kf(rot_val: Any, fn) -> Any:
        """Apply fn(rx, ry, rz) -> (dx, dy, dz) conditionally under chibi_cond to numeric rotation keyframes."""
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
                    res[idx] = f"({chibi_cond})?({round(rot_val[idx] + d, 3)}):({rot_val[idx]})"
            return res
        return rot_val

    for ename, ad in extra_data.get("animations", {}).items():
        if "bones" not in ad:
            continue
        ad["bones"] = _adapt_height_exprs(ad["bones"])
        bones = ad["bones"]
        if ename == "extra23":
            # Anti-gravity (global, both normal & Q-version): switch mouth to ^ (MouthCaret = 9)
            if "EyeLidCrease" in bones and "position" in bones["EyeLidCrease"]:
                pos = bones["EyeLidCrease"]["position"]
                if isinstance(pos, list) and len(pos) == 3 and isinstance(pos[0], str):
                    pos[0] = pos[0].replace("v.g_def_mouth=4", "v.g_def_mouth=9")
        if ename == "extra31":
            # Caramelldansen: flare arms slightly forward/out and open forearms so bunny-ear hands clear the 1.38x chibi hood
            if "RightArm" in bones and "rotation" in bones["RightArm"]:
                bones["RightArm"]["rotation"] = _offset_rot_kf(bones["RightArm"]["rotation"], lambda x, y, z: (-14, 0, -10))
            if "LeftArm" in bones and "rotation" in bones["LeftArm"]:
                bones["LeftArm"]["rotation"] = _offset_rot_kf(bones["LeftArm"]["rotation"], lambda x, y, z: (-14, 0, 10))
            if "RightForeArm" in bones and "rotation" in bones["RightForeArm"]:
                bones["RightForeArm"]["rotation"] = _offset_rot_kf(bones["RightForeArm"]["rotation"], lambda x, y, z: (0, 0, -34))
            if "LeftForeArm" in bones and "rotation" in bones["LeftForeArm"]:
                bones["LeftForeArm"]["rotation"] = _offset_rot_kf(bones["LeftForeArm"]["rotation"], lambda x, y, z: (0, 0, 34))
        else:
            # General overhead arm clearance for all other extra* animations
            for side, sign in (("RightArm", 1), ("LeftArm", -1)):
                if side in bones and "rotation" in bones[side]:
                    def _clear_fn(x: float, y: float, z: float, s: int = sign):
                        if x < -130:
                            return (0, 0, -28 * s)
                        if x < -100:
                            return (0, 0, -16 * s)
                        if z * s > 95:
                            return (-10, 0, -14 * s)
                        return (0, 0, 0)
                    bones[side]["rotation"] = _offset_rot_kf(bones[side]["rotation"], _clear_fn)

    extra_p.write_text(json.dumps(extra_data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("Updated main.animation.json & extra.animation.json: uniform zero-shear scale + universal 0.72 height adaptation + extra overhead arm clearance")


def update_ysm_and_lang() -> None:
    import re
    ysm = json.loads(YSM_P.read_text(encoding="utf-8"))
    btn = ysm["properties"]["extra_animation_buttons"][0]
    bid = btn["id"]
    forms: List[dict] = btn["config_forms"]
    if any(f.get("value") == "v.roaming.gemini_chibi" for f in forms):
        raise RuntimeError("ysm.json already has gemini_chibi! Reset pack/ysm.json first.")

    # Insert INT2 at index 0 (very top of settings)
    forms.insert(
        0,
        {
            "type": "checkbox",
            "title": "INT2",
            "description": "切换到 Q 版",
            "value": "v.roaming.gemini_chibi",
            "default": False,
        },
    )

    for f in forms:
        if f.get("type") == "button" and "一键还原默认" in str(f.get("title", "")):
            if "v.roaming.gemini_chibi=0;" not in f["value"]:
                f["value"] = f["value"].rstrip(";") + ";v.roaming.gemini_chibi=0;"

    YSM_P.write_text(json.dumps(ysm, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Shift all existing config_forms.{i}.* translation keys by +1 so index 0 is INT2 with 0 misalignment
    pat = re.compile(rf"^(properties\.extra_animation_buttons\.{re.escape(bid)}\.config_forms\.)(\d+)(\..+)$")

    def _shift_lang(path: Path, title: str, desc: str) -> None:
        data = json.loads(path.read_text(encoding="utf-8"))
        out: Dict[str, str] = {}
        inserted = False
        prefix0 = f"properties.extra_animation_buttons.{bid}.config_forms.0"
        for k, v in data.items():
            m = pat.match(k)
            if m:
                if not inserted:
                    out[f"{prefix0}.title"] = title
                    out[f"{prefix0}.description"] = desc
                    inserted = True
                new_k = f"{m.group(1)}{int(m.group(2)) + 1}{m.group(3)}"
                out[new_k] = v
            else:
                out[k] = v
        if not inserted:
            out[f"{prefix0}.title"] = title
            out[f"{prefix0}.description"] = desc
        path.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    _shift_lang(
        LANG_ZH_P,
        "INT2",
        "切换到 Q 版",
    )
    _shift_lang(
        LANG_EN_P,
        "INT2",
        "Switch to Chibi mode",
    )

    print(f"Inserted INT2 at properties.extra_animation_buttons.{bid}.config_forms.0 and shifted all lang/zh_cn.json & en_us.json keys by +1")


def main() -> None:
    main_data = json.loads(MAIN_GEO_P.read_text(encoding="utf-8"))
    uvs = paint_nijikori_eye_sprites(main_data)
    add_chibi_eye_bones(main_data, uvs)
    update_animations()
    update_ysm_and_lang()


if __name__ == "__main__":
    main()
