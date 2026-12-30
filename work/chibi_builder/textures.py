"""Paint NIjikori-style chibi eye sprites & LabPBR glow into existing 512x512 textures."""

from __future__ import annotations

from typing import Dict, Tuple

from PIL import Image, ImageDraw

from . import IRIS_PALETTES, TEX_P, TEX_S, U0, V0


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


def paint_chibi_eye_sprites(main_data: dict) -> Dict[str, Tuple[int, int, int, int]]:
    """Paint NIjikori eye sprites, 8 iris colors, and Star/Heart/Sparkle/Swirl overlays."""
    img_p = Image.open(TEX_P).convert("RGBA")
    img_s = Image.open(TEX_S).convert("RGBA")
    assert img_p.size == (512, 512), f"Expected 512x512 pixel.png, got {img_p.size}"

    skin = _sample_head_skin(img_p, main_data)
    LASH = (22, 6, 63, 255)
    SCLERA_SH = (177, 214, 250, 255)
    WHITE = (255, 255, 255, 255)
    STAR_C = (255, 246, 160, 255)
    HEART_C = (255, 92, 162, 255)
    HEART_HI = (255, 196, 224, 255)
    SWIRL_C = (232, 244, 255, 255)
    GLOW_IRIS = (120, 0, 0, 120)
    GLOW_BRIGHT = (200, 0, 0, 210)

    dp = ImageDraw.Draw(img_p)
    ds = ImageDraw.Draw(img_s)
    uvs: Dict[str, Tuple[int, int, int, int]] = {}

    def reg(name: str, ox: int, oy: int, w: int, h: int) -> Tuple[int, int]:
        x, y = U0 + ox, V0 + oy
        uvs[name] = (x, y, w, h)
        return x, y

    x, y = reg("skin", 0, 0, 8, 8)
    dp.rectangle([x, y, x + 7, y + 7], fill=skin)

    x, y = reg("sclera", 10, 0, 4, 3)
    sclera_rows = [
        [SCLERA_SH, SCLERA_SH, SCLERA_SH, SCLERA_SH],
        [SCLERA_SH, WHITE, WHITE, SCLERA_SH],
        [WHITE, WHITE, WHITE, WHITE],
    ]
    for ry, row in enumerate(sclera_rows):
        for rx, col in enumerate(row):
            dp.point((x + rx, y + ry), fill=col)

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

    x, y = reg("pupil", 60, 0, 1, 2)
    dp.point((x, y), fill=WHITE)
    dp.point((x, y + 1), fill=WHITE)
    ds.point((x, y), fill=GLOW_BRIGHT)
    ds.point((x, y + 1), fill=GLOW_BRIGHT)

    x, y = reg("lash", 64, 0, 4, 1)
    dp.rectangle([x, y, x + 3, y], fill=LASH)

    patterns = [
        ("star", 0, ["..*..", ".*W*.", "*WWW*", ".*W*.", "..*.."], lambda ch: WHITE if ch == "W" else STAR_C),
        ("heart", 8, [".H.H.", "HWHHH", "HHHHH", ".HHH.", "..H.."], lambda ch: HEART_HI if ch == "W" else HEART_C),
        ("sparkle", 16, ["WW...", "WW...", ".....", "...W.", ".W.W."], lambda ch: WHITE),
        ("swirl", 24, [".SSS.", "S...S", "S.SS.", "S....", ".SSS."], lambda ch: SWIRL_C),
    ]
    for name, px0, rows, color_fn in patterns:
        x, y = reg(name, px0, 12, 5, 5)
        for ry, line in enumerate(rows):
            for rx, ch in enumerate(line):
                if ch != ".":
                    dp.point((x + rx, y + ry), fill=color_fn(ch))
                    ds.point((x + rx, y + ry), fill=GLOW_BRIGHT)

    reg("empty", 120, 30, 1, 1)
    img_p.save(TEX_P)
    img_s.save(TEX_S)
    print(f"Painted NIjikori eyes + 8 iris colors + Star/Heart/Sparkle/Swirl at ({U0},{V0})..({U0+128},{V0+32})")
    return uvs
