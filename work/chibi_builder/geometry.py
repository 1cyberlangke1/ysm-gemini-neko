"""Add NIjikori-style chibi eye expression bones to main.json (zero extra body geometry)."""

from __future__ import annotations

import json
from typing import Dict, List, Tuple

from . import IRIS_PALETTES, MAIN_GEO_P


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
        piv_x = 1.12 if is_left else -1.12
        skin_x = 0.0 if is_left else -1.98
        sclera_x = 0.44 if is_left else -1.82
        iris_x = 0.62 if is_left else -1.56
        pupil_x = 1.08 if is_left else -1.38
        lash_x = 0.42 if is_left else -1.86
        wing_x = 1.84 if is_left else -2.12
        ov_x = 0.64 if is_left else -1.54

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
    print(f"Updated main.json: +{len(new_bones)} NIjikori chibi eye bones (total={len(bones)})")
