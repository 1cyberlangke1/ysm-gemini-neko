#!/usr/bin/env python3
"""Automated regression & architectural guardrails for the gemini YSM pack."""
import json, subprocess, sys
from pathlib import Path
from PIL import Image
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
PACK = ROOT / "pack"
errors = []

# 1. Run ysm-validate
val_exe = ROOT.parent.parent / ".venv" / "Scripts" / "ysm-validate.exe"
if val_exe.exists():
    p = subprocess.run([str(val_exe), str(PACK)], capture_output=True, text=True, encoding="utf-8", errors="replace")
    if p.returncode != 0 or "0 errors" not in p.stdout:
        errors.append(f"ysm-validate failed:\n{p.stdout}\n{p.stderr}")

m = json.load(open(PACK / "models/main.json", encoding="utf-8"))["minecraft:geometry"][0]["bones"]
ma = json.load(open(PACK / "animations/main.animation.json", encoding="utf-8"))["animations"]
ea = json.load(open(PACK / "animations/extra.animation.json", encoding="utf-8"))["animations"]
ysm = json.load(open(PACK / "ysm.json", encoding="utf-8"))

# 2. parallel1 must NEVER touch All.position (prevents sneaking/sit/ladder floating regression)
if "All" in ma.get("parallel1", {}).get("bones", {}) and "position" in ma["parallel1"]["bones"]["All"]:
    errors.append("parallel1 sets All.position -> will overwrite sneak/sneaking height! Use AllSpring instead.")

# 3. pre_parallel0 must reset all per-frame flags
pp0_txt = json.dumps(ma.get("pre_parallel0", {}))
for flag in ("v.g_def_eye=0;", "v.g_def_mouth=0;", "v.g_def_brow=0;", "v.g_def_acc=0;",
             "v.g_def_rsparkle=0;", "v.g_blush_pulse=0;", "v.gemini_hide_hand=0;",
             "v.gemini_cute_mode=0;", "v.gemini_hiss_tail=0;"):
    if flag not in pp0_txt:
        errors.append(f"pre_parallel0 missing per-frame reset: {flag}")

# 4. Single-source-of-truth: extra* must NOT duplicate face-bone scale switches (except EyeLeft/EyeRight squint)
for name, anim in ea.items():
    for bk, bv in anim.get("bones", {}).items():
        if bk.startswith(("Eye", "ysmGlow_Eye", "Mouth", "Expr", "Brow")) and bk not in ("EyeLeft", "EyeRight"):
            if isinstance(bv, dict) and "scale" in bv:
                errors.append(f"extra '{name}' overrides {bk}.scale directly; use v.g_def_* + parallel3 instead.")

# 5. All ysmGlow_* bones must have LabPBR emissive (alpha < 255) in textures/pixel_s.png
p_img = np.array(Image.open(PACK / "textures/pixel.png").convert("RGBA"))
s_img = np.array(Image.open(PACK / "textures/pixel_s.png").convert("RGBA"))
for b in m:
    if not b["name"].startswith("ysmGlow_"):
        continue
    for c in b.get("cubes", []):
        uv = c.get("uv")
        if isinstance(uv, dict):
            for f in uv.values():
                u, v = int(f["uv"][0]), int(f["uv"][1])
                us, vs = int(f["uv_size"][0]), int(f["uv_size"][1])
                x0, x1 = sorted((u, u + us))
                y0, y1 = sorted((v, v + vs))
                vis = p_img[y0:y1, x0:x1, 3] > 0
                if vis.any() and not (s_img[y0:y1, x0:x1, 3][vis] < 255).any():
                    errors.append(f"ysmGlow bone '{b['name']}' UV ({x0},{y0},{x1-x0},{y1-y0}) has NO LabPBR emissive in pixel_s.png!")
                    break

# 6. Check all extra_animation and extra_animation_classify keys exist
all_anim_keys = set(ea.keys()) | set(ma.keys())
classify_list = ysm.get("properties", {}).get("extra_animation_classify", [])
classify_ids = {c.get("id") for c in classify_list if isinstance(c, dict) and c.get("id")}
for k, v in ysm.get("properties", {}).get("extra_animation", {}).items():
    if not v or k == "extra2" or k == "#return": continue
    if k.startswith("#"):
        if k[1:] not in classify_ids:
            errors.append(f"ysm.json extra_animation folder '{k}' missing in extra_animation_classify!")
    elif k not in all_anim_keys:
        errors.append(f"ysm.json extra_animation '{k}' not found in animations!")
for c in classify_list:
    cid = c.get("id", "?")
    for k, v in c.get("extra_animation", {}).items():
        if not v or k == "extra2" or k == "#return": continue
        if k.startswith("#"):
            if k[1:] not in classify_ids:
                errors.append(f"ysm.json classify '{cid}' nested folder '{k}' missing!")
        elif k not in all_anim_keys:
            errors.append(f"ysm.json classify '{cid}' animation '{k}' not found in animations!")

# 7. Check lang/zh_cn.json & lang/en_us.json config_forms[i] indices strictly match ysm.json
for btn in ysm.get("properties", {}).get("extra_animation_buttons", []):
    bid = btn.get("id", "")
    forms = btn.get("config_forms", [])
    for lang_name in ("zh_cn.json", "en_us.json"):
        lp = PACK / "lang" / lang_name
        if not lp.exists():
            continue
        ld = json.loads(lp.read_text(encoding="utf-8"))
        for idx, form in enumerate(forms):
            key = f"properties.extra_animation_buttons.{bid}.config_forms.{idx}.title"
            if key not in ld:
                errors.append(f"lang/{lang_name} missing key '{key}' for ysm.json title '{form.get('title')}'")
            elif lang_name == "zh_cn.json" and ld[key] != form.get("title"):
                errors.append(
                    f"lang/zh_cn.json index mismatch at {key}: lang='{ld[key]}' vs ysm='{form.get('title')}'"
                )

# 8. Check no Molang string accidentally contains a stringified Python dict
def _scan_molang_dicts(obj, path=""):
    if isinstance(obj, dict):
        for k, v in obj.items():
            _scan_molang_dicts(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _scan_molang_dicts(v, f"{path}[{i}]")
    elif isinstance(obj, str):
        if "{'" in obj or "{'0.0'" in obj or "'post':" in obj:
            errors.append(f"animations/main.animation.json stringified dict inside Molang at {path}")

_scan_molang_dicts(ma, "animations")

if errors:
    print(f"CHECK FAILED ({len(errors)} issues):")
    for e in errors:
        print("  [FAIL]", e)
    sys.exit(1)
print("ALL REGRESSION & ARCHITECTURE CHECKS PASSED (0 issues)!")
