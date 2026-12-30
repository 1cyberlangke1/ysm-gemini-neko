"""Shared paths and constants for the INT2 Q-version (Chibi) builder."""

from __future__ import annotations

from pathlib import Path

PKG_DIR = Path(__file__).resolve().parent
ROOT = PKG_DIR.parents[1]
PACK = ROOT / "pack"
TEX_P = PACK / "textures" / "pixel.png"
TEX_S = PACK / "textures" / "pixel_s.png"
MAIN_GEO_P = PACK / "models" / "main.json"
ANIM_P = PACK / "animations" / "main.animation.json"
EXTRA_ANIM_P = PACK / "animations" / "extra.animation.json"
CTRL_DIR = PACK / "controller"
CTRL_P = CTRL_DIR / "chibi.animation_controllers.json"
YSM_P = PACK / "ysm.json"
LANG_ZH_P = PACK / "lang" / "zh_cn.json"
LANG_EN_P = PACK / "lang" / "en_us.json"

CHIBI_COND = "v.roaming.gemini_chibi??0"

# Self-contained local keyframe data extracted from 17_mini run
CHIBI_RUN_DATA_P = PKG_DIR / "data" / "chibi_run_17mini.json"

# Verified free 256x32 strip inside 512x512 pixel.png: (128, 480)..(384, 512)
U0, V0 = 128, 480

# 8 base NIjikori iris colors matching Gemini's 11 iris_color options (0..10)
IRIS_PALETTES = {
    "Default": (106, 174, 255, 255),  # 0: Gemini starlight blue
    "Pink":    (238, 134, 224, 255),  # 1, 2: Pink-purple
    "Red":     (242, 86, 108, 255),   # 3, 9: Crimson red
    "Gold":    (246, 194, 78, 255),   # 4, 10: Amber gold
    "Green":   (92, 224, 152, 255),   # 5, 10: Emerald green
    "Cyan":    (94, 226, 248, 255),   # 6, 9: Ice cyan
    "Purple":  (180, 120, 255, 255),  # 7: Amethyst purple
    "Silver":  (214, 226, 242, 255),  # 8: Silver white
}
