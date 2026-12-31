"""Add NIjikori-style chibi eye expression bones to main.json (zero extra body geometry)."""

from __future__ import annotations

import copy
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
    return {
        "origin": [round(x0, 4), round(y0, 4), round(z, 4)],
        "size": [round(w, 4), round(h, 4), round(thick, 4)],
        "uv": {"north": nuv},
    }


def _split_flat_chest_drape(bones: List[dict], empty_rect: Tuple[int, int, int, int]) -> List[dict]:
    """Split Body's lower-bust protruding drape (cubes at z=-2.5523/-2.376 + -154.98 deg panels)
    into ChestDrape so flat-chest / Q-version reveals a seamless flat hoodie front at z=-2.18,
    and add matching flat glowing Gemini/Gemma logo bones at z=-2.225."""
    body = next(b for b in bones if b["name"] == "Body")
    z_flat = -2.18
    drape_cubes: List[dict] = []
    drape_static_cubes: List[dict] = []
    kept_cubes: List[dict] = []

    for c in body.get("cubes", []):
        ox, oy, oz = c["origin"]
        sx, sy, sz = c["size"]
        rot = c.get("rotation")
        # 1. Angled lower-bust drape panels (-154.98 deg) -> rigid front drape
        if rot and abs(rot[0] + 154.9834) < 0.05 and oy < -35.0:
            drape_cubes.append(copy.deepcopy(c))
            continue
        # 2. Paper-thin horizontal bust divider fins (rot_x=±90, sz<=0.002) -> static only (delta >= 0)
        if rot and abs(abs(rot[0]) - 90.0) < 0.1 and sz <= 0.002:
            drape_static_cubes.append(copy.deepcopy(c))
            continue
        # 3. Left/right bust side-wing panels extending back to z=+1.13 -> static only (delta >= 0)
        if (
            rot
            and abs(abs(rot[1]) - 90.0) < 0.1
            and abs(rot[2]) < 0.1
            and (
                (abs(rot[0] - 8.3256) < 0.05 and sx > 3.1)
                or (abs(rot[0] + 4.2363) < 0.05)
                or (abs(rot[0] + 2.1211) < 0.05)
                or (abs(rot[0] + 175.7637) < 0.05)
                or (abs(rot[0] + 177.8789) < 0.05)
            )
        ):
            drape_static_cubes.append(copy.deepcopy(c))
            continue
        # 3b. Left/right front-sloped bust drape trim extending to z=-2.52..-2.79 -> rigid front drape
        if rot and 24.5 < abs(rot[1]) < 25.2:
            drape_cubes.append(copy.deepcopy(c))
            continue
        # 4. Horizontal lower-bust overhang slabs (y=14.3974..14.7838, z < -2.30)
        if rot is None and 14.35 <= oy <= 14.85 and oz < -2.30:
            protrude = round(z_flat - oz, 4)
            # Flat base stays on Body at z=-2.18 (seal 0.0043 Y-gap between y=14.7795 and 14.7838)
            base_c = copy.deepcopy(c)
            base_c["origin"] = [ox, oy, z_flat]
            base_sy = round(sy + 0.015, 4) if oy < 14.6 else sy
            base_c["size"] = [sx, base_sy, round(sz - protrude, 4)]
            kept_cubes.append(base_c)
            # Front protruding cap moves to ChestDrape
            cap_c = copy.deepcopy(c)
            cap_c["size"] = [sx, sy, protrude]
            drape_cubes.append(cap_c)
            continue
        kept_cubes.append(c)

    body["cubes"] = kept_cubes
    # Remove all 8 paper-thin bevel-needle slivers (sy=0.0588/0.0189, CP[1,2,4,5,22,23,24,25])
    # and trim the rear tips of the 4 upper side-bevel strips (rot_y=±36.24) so they never poke
    # past the upper slope corner when ChestPhysics is scaled large (up to +3.0)
    cp = next((b for b in bones if b.get("name") == "ChestPhysics"), None)
    if cp is not None:
        cleaned_cp: List[dict] = []
        for c in cp.get("cubes", []):
            if c["size"][1] < 0.07:
                continue
            rot = c.get("rotation")
            if rot and abs(abs(rot[1]) - 36.2388) < 0.1:
                c = copy.deepcopy(c)
                if abs(rot[0] + 90.0) < 0.1:
                    # CP[0,1] (rot_y=±36.24): move to ChestDrapeStatic so it seals delta=0 flush with Body[88],
                    # hides cleanly when flat (delta<0), and NEVER shears into a protruding shark-fin at +3.0!
                    if rot[1] < 0:
                        c["origin"][0] = round(c["origin"][0] - 0.08, 4)
                        c["size"][0] = round(c["size"][0] - 0.07, 4)
                    else:
                        c["origin"][0] = round(c["origin"][0] + 0.15, 4)
                        c["size"][0] = round(c["size"][0] - 0.07, 4)
                    c["size"][1] = 0.21
                    c["origin"][2] = round(c["origin"][2] + 0.010, 4)
                    static_drape_cubes.append(c)
                    continue
                elif abs(rot[0] - 175.0557) < 0.1:
                    # Drop CP[3,4] completely: eliminates sheared beak at +3.0 and jagged seam at delta=0
                    continue
            elif rot is None:
                # Tuck inner fill slabs CP[5..11] cleanly inside outer chest shell (0.025 X, 0.015 Z)
                c["origin"][0] = round(c["origin"][0] + 0.025, 4)
                c["size"][0] = round(c["size"][0] - 0.05, 4)
                c["origin"][2] = round(c["origin"][2] + 0.015, 4)
                c["size"][2] = round(c["size"][2] - 0.015, 4)
            elif abs(abs(rot[0]) - 180.0) < 0.05 and abs(rot[2]) > 50.0 and abs(rot[2]) < 130.0:
                # Offset front-side corner strips CP[13,14,16,17] 0.006 behind CP[12,15] (local +Z = world -Z)
                c["origin"][2] = round(c["origin"][2] - 0.006, 4)
            cleaned_cp.append(c)
        cp["cubes"] = cleaned_cp
    # Seal collar side triangular gap by stretching the slanted collar side-bevel cubes
    # (Body[37,73], rot=[-90, ±24.18, ±96.12]) strictly backward along local +Y (0.189 -> 0.56),
    # recessed 0.02 behind front collar & 0.012 inside side wall to eliminate all seam Z-fighting,
    # and remove the 4 paper-thin 0.0588/0.0189 Z-fighting slivers (Body[38,39,74,75]).
    cleaned_body = []
    for c in body.get("cubes", []):
        rot = c.get("rotation")
        if rot and abs(rot[0] + 90.0) < 0.05 and abs(abs(rot[1]) - 24.1821) < 0.1:
            if c["size"][1] < 0.08:
                continue
            if abs(c["size"][1] - 0.189) < 0.01:
                c["origin"][1] = round(c["origin"][1] + 0.02, 4)
                c["origin"][2] = round(c["origin"][2] - 0.012, 4)
                c["size"][1] = 0.56
                # Trim top tip by 0.06 so it stays cleanly below the collar ridge
                if rot[1] > 0:
                    c["origin"][0] = round(c["origin"][0] + 0.06, 4)
                    c["size"][0] = round(c["size"][0] - 0.06, 4)
                else:
                    c["size"][0] = round(c["size"][0] - 0.06, 4)
        elif rot and abs(rot[0] + 90.0) < 0.05 and abs(abs(rot[2]) - 4.316) < 0.05 and abs(c["size"][0] - 2.0601) < 0.05:
            # Tuck outer edge of underside collar shelf (Body[29,54]) 0.10 inward so it never shows in V-seam
            if rot[2] < 0:
                c["origin"][0] = round(c["origin"][0] + 0.10, 4)
                c["size"][0] = round(c["size"][0] - 0.10, 4)
            else:
                c["size"][0] = round(c["size"][0] - 0.10, 4)
        elif rot and abs(rot[0] + 85.684) < 0.05 and abs(abs(rot[1]) - 90.0) < 0.05:
            # Tuck outer collar underside rim (Body[35,60]) 0.10 inward along local +Y
            c["origin"][1] = round(c["origin"][1] + 0.10, 4)
            c["size"][1] = round(c["size"][1] - 0.10, 4)
        cleaned_body.append(c)
    body["cubes"] = cleaned_body
    # Drop invisible 0.0008-thick internal horizontal slices from ChestDrapeStatic (eliminates exposed V-valley gray shelf)
    static_drape_cubes = [c for c in static_drape_cubes if c["size"][2] >= 0.01]
    hh = next((b for b in bones if b.get("name") == "HoodieHem"), None)
    if hh is not None:
        for c in hh.get("cubes", []):
            rot = c.get("rotation")
            if rot and abs(rot[0] - 179.47) < 0.05 and abs(c["size"][1] - 0.189) < 0.01:
                c["size"][1] = 0.56
    smooth_uv = {"uv": [1, 425], "uv_size": [114, 6]}
    flat_front_cubes: List[dict] = []
    for c in kept_cubes:
        if c.get("rotation") is None:
            ox, oy, oz = c["origin"]
            sx, sy, _ = c["size"]
            if 14.35 <= oy <= 17.0 and oz < -2.15:
                flat_front_cubes.append(
                    {
                        "origin": [ox, oy, -2.182],
                        "size": [sx, round(sy + 0.015, 4), 0.025],
                        "uv": {"north": smooth_uv},
                    }
                )
    # Solid sloped collar-to-chest bridge sealing the 0.232 Z-step between Body[1] (-1.948) and Body[2] (-2.180)
    flat_front_cubes.append(
        {
            "origin": [-2.255, 17.26, -2.182],
            "size": [4.51, 0.46, 0.25],
            "pivot": [0.0, 17.26, -2.182],
            "rotation": [-25.6, 0.0, 0.0],
            "uv": {
                "north": smooth_uv,
                "east": smooth_uv,
                "west": smooth_uv,
                "up": smooth_uv,
            },
        }
    )

    def _flat_logo_bone(name: str, uv_xy: List[int]) -> dict:
        return {
            "name": name,
            "parent": "Body",
            "pivot": [0.0, 14.08, -2.225],
            "cubes": [
                {
                    "origin": [-2.2717, 14.08, -2.230],
                    "size": [4.5434, 0.8341, 0.02],
                    "pivot": [0.0, 14.497, -2.220],
                    "rotation": [-180.0, 0.0, 0.0],
                    "uv": {
                        "south": {"uv": uv_xy, "uv_size": [108, 20]},
                    },
                }
            ],
        }

    return [
        {
            "name": "ChestDrape",
            "parent": "Body",
            "pivot": [0.0, 14.7838, z_flat],
            "cubes": drape_cubes,
        },
        {
            "name": "ChestDrapeStatic",
            "parent": "Body",
            "pivot": [0.0, 14.7838, z_flat],
            "cubes": drape_static_cubes,
        },
        {
            "name": "ChestFlatFront",
            "parent": "Body",
            "pivot": [0.0, 15.6, -2.202],
            "cubes": flat_front_cubes,
        },
        _flat_logo_bone("ysmGlow_BodyGeminiFlat", [387, 175]),
        _flat_logo_bone("ysmGlow_BodyGemmaFlat", [1, 206]),
    ]


def add_chibi_eye_bones(main_data: dict, uvs: Dict[str, Tuple[int, int, int, int]]) -> None:
    bones: List[dict] = main_data["minecraft:geometry"][0]["bones"]
    if any(b["name"] == "ChibiEyeRight" for b in bones):
        raise RuntimeError("main.json already has ChibiEyeRight! Reset pack/models/main.json first.")

    e = uvs["empty"]
    new_bones: List[dict] = _split_flat_chest_drape(bones, e)

    for side, is_left in (("Right", False), ("Left", True)):
        piv_x = 1.12 if is_left else -1.12
        skin_x = 0.0 if is_left else -1.98
        sclera_x = 0.44 if is_left else -1.82
        iris_x = 0.62 if is_left else -1.56
        # Keep specular highlight on the same light-source side (screen-left) for both eyes,
        # never mirrored across the X axis.
        pupil_x = 0.78 if is_left else -1.40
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
                    _plane(pupil_x, 20.62, -2.802, 0.28, 0.40, uvs["pupil"], e),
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
