#!/usr/bin/env python3
"""YSM Texture Atlas Optimizer & Deduplicator.

Maximizes texture reuse for Minecraft Yes Steve Model (YSM) packs while remaining
strictly idempotent across repeated runs:
1. Jointly analyzes Albedo (pixel.png) + LabPBR Specular (pixel_s.png) as 8-channel patches.
2. Collapses fully transparent faces onto a shared 1x1 transparent pixel.
3. Collapses solid / near-solid opaque faces onto shared 1x1 palette swatches.
4. Collapses 1D horizontal/vertical strips onto Wx1 or 1xH strips.
5. Losslessly reduces integer-upscaled pixel art via exact GCD grid detection
   (e.g., 3x-wide CatSketch or 2x-wide logo patches).
6. Idempotent texel-density (PPU) cap for oversized low-frequency opaque surfaces
   (while protecting face/eyes/mouth/emissive logo bones at native resolution).
7. Deduplicates identical and mirrored faces (H-flip, V-flip, 180-flip) using
   negative Bedrock per-face uv_size (classic NES/Mario sprite mirroring).
8. Packs unique patches into the smallest power-of-two atlas via MaxRects BSSF,
   syncs all model JSONs (main.json, arm.json, etc.), and runs pixel-level
   round-trip self-verification.

Usage:
  python models/gemini/work/optimize_atlas.py --dry-run --inspect
  python models/gemini/work/optimize_atlas.py --apply
  python models/gemini/work/optimize_atlas.py --apply --mode lossless
  python models/gemini/work/optimize_atlas.py --apply --target-size 256
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image


# Bones whose detailed textures are protected from lossy downsampling
PROTECTED_BONE_PREFIXES = (
    "Head",
    "Eye",
    "Hair",
    "Bangs",
    "Mouth",
    "Brow",
    "Expr",
    "Chibi",
    "ysmGlow_Eye",
    "ysmGlow_Body",
    "ysmGlow_Star",
    "ysmGlow_Hair",
    "ysmGlow_Kingfall",
    "NerdGlasses",
    "MlgGlasses",
    "Monocle",
    "Kingfall",
    "RightShoe",
    "LeftShoe",
    "Prop",
)


@dataclass
class FaceRef:
    model_idx: int
    bone_name: str
    cube_idx: int
    face_name: str
    face_dict: dict
    orig_w: int
    orig_h: int
    geom_w: float
    geom_h: float
    # Display-oriented 8-channel patch (H, W, 8)
    patch: np.ndarray
    unique_id: int = -1
    flip_x: bool = False
    flip_y: bool = False


class MaxRectsPacker:
    """2D MaxRects bin packer using Best Short Side Fit (BSSF)."""

    def __init__(self, width: int, height: int) -> None:
        self.width = width
        self.height = height
        self.free_rects: List[Tuple[int, int, int, int]] = [(0, 0, width, height)]

    def insert(self, w: int, h: int) -> Optional[Tuple[int, int]]:
        best_score1 = 10**9
        best_score2 = 10**9
        best_rect: Optional[Tuple[int, int, int, int]] = None

        for rx, ry, rw, rh in self.free_rects:
            if rw >= w and rh >= h:
                leftover_h = abs(rw - w)
                leftover_v = abs(rh - h)
                short_side = min(leftover_h, leftover_v)
                long_side = max(leftover_h, leftover_v)
                if short_side < best_score1 or (
                    short_side == best_score1 and long_side < best_score2
                ):
                    best_score1 = short_side
                    best_score2 = long_side
                    best_rect = (rx, ry, w, h)

        if best_rect is None:
            return None

        self._place_rect(best_rect)
        return best_rect[0], best_rect[1]

    def _place_rect(self, placed: Tuple[int, int, int, int]) -> None:
        px, py, pw, ph = placed
        new_free: List[Tuple[int, int, int, int]] = []
        for rx, ry, rw, rh in self.free_rects:
            if px >= rx + rw or px + pw <= rx or py >= ry + rh or py + ph <= ry:
                new_free.append((rx, ry, rw, rh))
                continue
            if px > rx:
                new_free.append((rx, ry, px - rx, rh))
            if px + pw < rx + rw:
                new_free.append((px + pw, ry, (rx + rw) - (px + pw), rh))
            if py > ry:
                new_free.append((rx, ry, rw, py - ry))
            if py + ph < ry + rh:
                new_free.append((rx, py + ph, rw, (ry + rh) - (py + ph)))

        pruned: List[Tuple[int, int, int, int]] = []
        n = len(new_free)
        for i in range(n):
            ax0, ay0, aw, ah = new_free[i]
            ax1, ay1 = ax0 + aw, ay0 + ah
            contained = False
            for j in range(n):
                if i == j:
                    continue
                bx0, by0, bw, bh = new_free[j]
                if ax0 >= bx0 and ay0 >= by0 and ax1 <= bx0 + bw and ay1 <= by0 + bh:
                    if (ax0, ay0, aw, ah) != (bx0, by0, bw, bh) or j < i:
                        contained = True
                        break
            if not contained:
                pruned.append((ax0, ay0, aw, ah))
        self.free_rects = pruned


def _is_protected(bone_name: str) -> bool:
    return bone_name.startswith(PROTECTED_BONE_PREFIXES)


def _face_geom_size(cube_size: Sequence[float], face_name: str) -> Tuple[float, float]:
    sx, sy, sz = abs(float(cube_size[0])), abs(float(cube_size[1])), abs(float(cube_size[2]))
    if face_name in ("north", "south"):
        return max(sx, 0.05), max(sy, 0.05)
    if face_name in ("east", "west"):
        return max(sz, 0.05), max(sy, 0.05)
    return max(sx, 0.05), max(sz, 0.05)


def _shrink_lossless(arr: np.ndarray) -> np.ndarray:
    """100% lossless reduction: solid -> 1x1, 1D strip -> Wx1/1xH, exact GCD grid."""
    if (arr == arr[0:1, 0:1]).all():
        return arr[0:1, 0:1]
    if arr.shape[0] > 1 and (arr == arr[0:1, :]).all():
        arr = arr[0:1, :]
    if arr.shape[1] > 1 and (arr == arr[:, 0:1]).all():
        arr = arr[:, 0:1]
    h, w, _ = arr.shape
    for f in range(min(h, 8), 1, -1):
        if h % f == 0:
            r = arr.reshape(h // f, f, w, -1)
            if (r == r[:, 0:1, :, :]).all():
                arr = arr[::f, :]
                h //= f
                break
    for f in range(min(w, 8), 1, -1):
        if w % f == 0:
            r = arr.reshape(h, w // f, f, -1)
            if (r == r[:, :, 0:1, :]).all():
                arr = arr[:, ::f]
                w //= f
                break
    return arr


def _resize_opaque_box(arr: np.ndarray, nw: int, nh: int) -> np.ndarray:
    """Box-filter resize for opaque albedo + nearest-neighbor for LabPBR specular."""
    p_img = Image.fromarray(arr[:, :, :4], mode="RGBA").resize(
        (nw, nh), Image.Resampling.BOX
    )
    s_img = Image.fromarray(arr[:, :, 4:], mode="RGBA").resize(
        (nw, nh), Image.Resampling.NEAREST
    )
    return np.concatenate([np.array(p_img), np.array(s_img)], axis=2)


def _resize_nearest(arr: np.ndarray, nw: int, nh: int) -> np.ndarray:
    """Nearest-neighbor resize preserving hard alpha and exact specular."""
    p_img = Image.fromarray(arr[:, :, :4], mode="RGBA").resize(
        (nw, nh), Image.Resampling.NEAREST
    )
    s_img = Image.fromarray(arr[:, :, 4:], mode="RGBA").resize(
        (nw, nh), Image.Resampling.NEAREST
    )
    return np.concatenate([np.array(p_img), np.array(s_img)], axis=2)


def _shrink_patch(
    arr: np.ndarray,
    bone_name: str,
    geom_w: float,
    geom_h: float,
    mode: str,
    solid_tol: int,
    strip_tol: int,
    max_ppu: float,
    catsketch_max_h: int,
) -> np.ndarray:
    """Apply lossless + idempotent perceptual reduction to an 8-channel patch."""
    if (arr[:, :, 3] == 0).all():
        out = np.zeros((1, 1, 8), dtype=np.uint8)
        out[0, 0, 7] = 255
        return out

    arr = _shrink_lossless(arr)
    if mode == "lossless" or arr.shape[:2] == (1, 1):
        return arr

    h, w, _ = arr.shape
    has_trans = bool((arr[:, :, 3] < 255).any())
    sp_s = int((arr[:, :, 4:].max(axis=(0, 1)) - arr[:, :, 4:].min(axis=(0, 1))).max())

    if not has_trans and sp_s <= 2:
        sp_p = int((arr[:, :, :3].max(axis=(0, 1)) - arr[:, :, :3].min(axis=(0, 1))).max())
        if sp_p <= solid_tol:
            med = np.median(arr.reshape(-1, 8), axis=0).astype(np.uint8)
            return med.reshape(1, 1, 8)

        if h > 1 and w > 1:
            col_sp = int((arr[:, :, :3].max(axis=0) - arr[:, :, :3].min(axis=0)).max())
            row_sp = int((arr[:, :, :3].max(axis=1) - arr[:, :, :3].min(axis=1)).max())
            if col_sp <= strip_tol:
                arr = np.median(arr, axis=0, keepdims=True).astype(np.uint8)
                h = 1
            elif row_sp <= strip_tol:
                arr = np.median(arr, axis=1, keepdims=True).astype(np.uint8)
                w = 1

    # CatSketch pixel art: already losslessly 3x-reduced in X; cap height cleanly (idempotent)
    if "CatSketch" in bone_name and h > catsketch_max_h:
        arr = _resize_nearest(arr, w, catsketch_max_h)
        h, w = arr.shape[:2]

    # Idempotent PPU cap for non-protected opaque surfaces (legs, hair strands, hoodie gradients)
    if (not _is_protected(bone_name)) and (not has_trans) and max_ppu > 0:
        cap_w = max(4, int(round(geom_w * max_ppu)))
        cap_h = max(4, int(round(geom_h * max_ppu)))
        nw = min(w, cap_w) if w > 1 else 1
        nh = min(h, cap_h) if h > 1 else 1
        if nw < w or nh < h:
            arr = _resize_opaque_box(arr, nw, nh)

    return _shrink_lossless(arr)


def _deduplicate_patches(
    faces: List[FaceRef],
    mode: str,
    solid_merge_tol: int,
    near_mae: float,
    near_max: int,
) -> Tuple[List[np.ndarray], Dict[str, int]]:
    """Deduplicate patches across exact, H-flip, V-flip, HV-flip, and optional near-match."""
    unique_patches: List[np.ndarray] = []
    exact_lookup: Dict[Tuple[int, int, bytes], int] = {}
    size_buckets: Dict[Tuple[int, int], List[int]] = {}
    stats = {"exact": 0, "mirror": 0, "near": 0, "unique": 0}

    for f in faces:
        arr = f.patch
        h, w, _ = arr.shape

        variants = (
            (False, False, arr),
            (True, False, arr[:, ::-1, :]),
            (False, True, arr[::-1, :, :]),
            (True, True, arr[::-1, ::-1, :]),
        )
        found = False
        for fx, fy, cand in variants:
            uid = exact_lookup.get((h, w, cand.tobytes()))
            if uid is not None:
                f.unique_id = uid
                f.flip_x = fx
                f.flip_y = fy
                stats["mirror" if (fx or fy) else "exact"] += 1
                found = True
                break
        if found:
            continue

        if mode != "lossless":
            bucket = size_buckets.get((h, w), [])
            is_solid = h == 1 and w == 1
            for uid in bucket:
                uarr = unique_patches[uid]
                if not np.array_equal(arr[:, :, 3], uarr[:, :, 3]):
                    continue
                if not np.array_equal(arr[:, :, 4:], uarr[:, :, 4:]):
                    continue
                if is_solid:
                    diff = np.abs(arr[0, 0, :3].astype(int) - uarr[0, 0, :3].astype(int)).max()
                    if diff <= solid_merge_tol:
                        f.unique_id = uid
                        f.flip_x = False
                        f.flip_y = False
                        stats["near"] += 1
                        found = True
                        break
                elif (arr[:, :, 3] == 255).all():
                    for fx, fy, cand in variants:
                        d = np.abs(cand[:, :, :3].astype(int) - uarr[:, :, :3].astype(int))
                        if d.mean() <= near_mae and d.max() <= near_max:
                            f.unique_id = uid
                            f.flip_x = fx
                            f.flip_y = fy
                            stats["near"] += 1
                            found = True
                            break
                    if found:
                        break
            if found:
                continue

        uid = len(unique_patches)
        unique_patches.append(arr)
        exact_lookup[(h, w, arr.tobytes())] = uid
        size_buckets.setdefault((h, w), []).append(uid)
        f.unique_id = uid
        f.flip_x = False
        f.flip_y = False
        stats["unique"] += 1

    return unique_patches, stats


def _pack_patches(
    unique_patches: List[np.ndarray],
    target_size: Optional[int],
    padding: int,
) -> Tuple[int, Dict[int, Tuple[int, int]]]:
    """Pack unique patches into the smallest square power-of-two atlas."""
    total_area = sum(
        (p.shape[1] + padding) * (p.shape[0] + padding) for p in unique_patches
    )
    if target_size is not None:
        candidate_sizes = [target_size]
    else:
        min_pow = max(64, 1 << int(math.ceil(math.log2(max(1, math.sqrt(total_area))))))
        candidate_sizes = [s for s in (64, 128, 256, 512, 1024) if s >= min_pow]

    non_solid = [i for i, p in enumerate(unique_patches) if p.shape[:2] != (1, 1)]
    solids = [i for i, p in enumerate(unique_patches) if p.shape[:2] == (1, 1)]
    non_solid.sort(
        key=lambda i: (
            max(unique_patches[i].shape[0], unique_patches[i].shape[1]),
            unique_patches[i].shape[0] * unique_patches[i].shape[1],
        ),
        reverse=True,
    )
    solids.sort(
        key=lambda i: (
            int(unique_patches[i][0, 0, 3] == 0),
            int(unique_patches[i][0, 0, 7] < 255),
            int(unique_patches[i][0, 0, 0])
            + int(unique_patches[i][0, 0, 1])
            + int(unique_patches[i][0, 0, 2]),
        )
    )

    for size in candidate_sizes:
        packer = MaxRectsPacker(size, size)
        placements: Dict[int, Tuple[int, int]] = {}
        ok = True
        for uid in non_solid:
            ph, pw = unique_patches[uid].shape[:2]
            pos = packer.insert(pw + padding, ph + padding)
            if pos is None:
                ok = False
                break
            placements[uid] = pos

        if not ok:
            continue

        if solids:
            sw_side = int(math.ceil(math.sqrt(len(solids))))
            step = 1 + padding
            block_pos = packer.insert(sw_side * step, sw_side * step)
            if block_pos is not None:
                bx, by = block_pos
                for idx, uid in enumerate(solids):
                    placements[uid] = (bx + (idx % sw_side) * step, by + (idx // sw_side) * step)
            else:
                for uid in solids:
                    pos = packer.insert(step, step)
                    if pos is None:
                        ok = False
                        break
                    placements[uid] = pos

        if ok:
            return size, placements

    raise RuntimeError(
        f"Failed to pack {len(unique_patches)} patches ({total_area} px) into candidate sizes {candidate_sizes}"
    )


def optimize_pack(
    pack_dir: Path,
    apply: bool = False,
    mode: str = "smart",
    target_size: Optional[int] = None,
    solid_tol: int = 8,
    strip_tol: int = 8,
    solid_merge_tol: int = 3,
    near_mae: float = 3.0,
    near_max: int = 14,
    max_ppu: float = 6.0,
    catsketch_max_h: int = 32,
    padding: int = 0,
    texture_name: str = "pixel.png",
    specular_name: str = "pixel_s.png",
) -> dict:
    """Optimize texture atlas and all model JSON UVs in a YSM pack."""
    tex_path = pack_dir / "textures" / texture_name
    spec_path = pack_dir / "textures" / specular_name
    model_paths = sorted((pack_dir / "models").glob("*.json"))

    p_img = np.array(Image.open(tex_path).convert("RGBA"))
    has_spec = spec_path.exists()
    if has_spec:
        s_img = np.array(Image.open(spec_path).convert("RGBA"))
    else:
        s_img = np.zeros_like(p_img)
        s_img[:, :, 3] = 255

    orig_tex_h, orig_tex_w = p_img.shape[:2]
    orig_bytes = tex_path.stat().st_size

    m_tr = p_img[:, :, 3] == 0
    norm_p = p_img.copy()
    norm_p[m_tr] = 0
    norm_s = s_img.copy()
    norm_s[m_tr] = [0, 0, 0, 255]

    models_data = [json.loads(mp.read_text(encoding="utf-8")) for mp in model_paths]
    faces: List[FaceRef] = []

    for mi, data in enumerate(models_data):
        geom = data["minecraft:geometry"][0]
        for bone in geom.get("bones", []):
            bname = bone["name"]
            for ci, cube in enumerate(bone.get("cubes", [])):
                uv = cube.get("uv")
                if not isinstance(uv, dict):
                    raise ValueError(
                        f"Box UV found in {model_paths[mi].name} bone '{bname}' cube {ci}; "
                        "convert to per-face UV first."
                    )
                csize = cube.get("size", [1.0, 1.0, 1.0])
                for fn, fdict in uv.items():
                    u = int(round(fdict["uv"][0]))
                    v = int(round(fdict["uv"][1]))
                    w = int(round(fdict["uv_size"][0]))
                    h = int(round(fdict["uv_size"][1]))
                    x0, x1 = sorted((u, u + w))
                    y0, y1 = sorted((v, v + h))
                    if x1 <= x0 or y1 <= y0:
                        continue
                    pp = norm_p[y0:y1, x0:x1]
                    ss = norm_s[y0:y1, x0:x1]
                    comb = np.concatenate([pp, ss], axis=2)
                    if w < 0:
                        comb = comb[:, ::-1, :]
                    if h < 0:
                        comb = comb[::-1, :, :]
                    gw, gh = _face_geom_size(csize, fn)
                    reduced = _shrink_patch(
                        comb,
                        bone_name=bname,
                        geom_w=gw,
                        geom_h=gh,
                        mode=mode,
                        solid_tol=solid_tol,
                        strip_tol=strip_tol,
                        max_ppu=max_ppu,
                        catsketch_max_h=catsketch_max_h,
                    )
                    faces.append(
                        FaceRef(
                            model_idx=mi,
                            bone_name=bname,
                            cube_idx=ci,
                            face_name=fn,
                            face_dict=fdict,
                            orig_w=abs(w),
                            orig_h=abs(h),
                            geom_w=gw,
                            geom_h=gh,
                            patch=reduced,
                        )
                    )

    unique_patches, dedup_stats = _deduplicate_patches(
        faces,
        mode=mode,
        solid_merge_tol=solid_merge_tol,
        near_mae=near_mae,
        near_max=near_max,
    )

    atlas_size, placements = _pack_patches(unique_patches, target_size, padding)
    used_px = sum(p.shape[0] * p.shape[1] for p in unique_patches)
    solid_unique = sum(1 for p in unique_patches if p.shape[:2] == (1, 1))

    new_p = np.zeros((atlas_size, atlas_size, 4), dtype=np.uint8)
    new_s = np.zeros((atlas_size, atlas_size, 4), dtype=np.uint8)
    new_s[:, :, 3] = 255

    for uid, arr in enumerate(unique_patches):
        px, py = placements[uid]
        ph, pw = arr.shape[:2]
        new_p[py : py + ph, px : px + pw] = arr[:, :, :4]
        new_s[py : py + ph, px : px + pw] = arr[:, :, 4:]

    # Track representative bone name and reuse count per unique patch for --inspect
    uid_owners: Dict[int, Tuple[str, int]] = {}
    for f in faces:
        px, py = placements[f.unique_id]
        ph, pw = unique_patches[f.unique_id].shape[:2]
        nu = px + pw if f.flip_x else px
        nw = -pw if f.flip_x else pw
        nv = py + ph if f.flip_y else py
        nh = -ph if f.flip_y else ph
        f.face_dict["uv"] = [nu, nv]
        f.face_dict["uv_size"] = [nw, nh]

        prev = uid_owners.get(f.unique_id)
        uid_owners[f.unique_id] = (f.bone_name + "." + f.face_name, 1) if prev is None else (prev[0], prev[1] + 1)

        sx0, sx1 = sorted((nu, nu + nw))
        sy0, sy1 = sorted((nv, nv + nh))
        assert 0 <= sx0 < sx1 <= atlas_size and 0 <= sy0 < sy1 <= atlas_size, "UV out of bounds"
        sampled = np.concatenate([new_p[sy0:sy1, sx0:sx1], new_s[sy0:sy1, sx0:sx1]], axis=2)
        if nw < 0:
            sampled = sampled[:, ::-1, :]
        if nh < 0:
            sampled = sampled[::-1, :, :]
        assert sampled.shape == f.patch.shape, "Sampled shape mismatch"
        assert np.array_equal(sampled[:, :, 3], f.patch[:, :, 3]), "Alpha mismatch"
        assert np.array_equal(sampled[:, :, 4:], f.patch[:, :, 4:]), "Specular mismatch"

    for data in models_data:
        desc = data["minecraft:geometry"][0]["description"]
        desc["texture_width"] = atlas_size
        desc["texture_height"] = atlas_size

    new_bytes = orig_bytes
    if apply:
        Image.fromarray(new_p, mode="RGBA").save(tex_path, optimize=True)
        if has_spec:
            Image.fromarray(new_s, mode="RGBA").save(spec_path, optimize=True)
        for mp, data in zip(model_paths, models_data):
            mp.write_text(
                json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
        new_bytes = tex_path.stat().st_size

    top_patches = sorted(
        (
            (p.shape[0] * p.shape[1], p.shape[1], p.shape[0], uid_owners[uid][0], uid_owners[uid][1])
            for uid, p in enumerate(unique_patches)
        ),
        reverse=True,
    )[:15]

    return {
        "applied": apply,
        "mode": mode,
        "orig_size": (orig_tex_w, orig_tex_h),
        "new_size": (atlas_size, atlas_size),
        "orig_bytes": orig_bytes,
        "new_bytes": new_bytes,
        "total_faces": len(faces),
        "unique_patches": len(unique_patches),
        "solid_unique": solid_unique,
        "used_px": used_px,
        "occupancy_pct": round(used_px / (atlas_size * atlas_size) * 100.0, 2),
        "dedup_stats": dedup_stats,
        "models_updated": [mp.name for mp in model_paths],
        "top_patches": top_patches,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Maximize texture reuse & repack YSM atlas to smallest power-of-two."
    )
    parser.add_argument(
        "--pack",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "pack",
        help="Path to YSM pack directory (default: ../pack)",
    )
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Write optimized textures and updated model JSONs in place.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Analyze and simulate packing without modifying files (default if --apply not set).",
    )
    parser.add_argument(
        "--inspect",
        action="store_true",
        help="Print top 15 largest unique patches after optimization.",
    )
    parser.add_argument(
        "--mode",
        choices=("smart", "lossless"),
        default="smart",
        help="Optimization mode: 'smart' (default, idempotent perceptual-safe) or 'lossless' (bit-exact).",
    )
    parser.add_argument(
        "--target-size",
        type=int,
        default=None,
        help="Force a specific square atlas size (e.g. 256). Auto-picks smallest power-of-2 if omitted.",
    )
    parser.add_argument("--solid-tol", type=int, default=8, help="Max RGB spread to collapse opaque face to 1x1.")
    parser.add_argument("--strip-tol", type=int, default=8, help="Max RGB spread along axis to collapse to 1D strip.")
    parser.add_argument("--solid-merge-tol", type=int, default=3, help="Max RGB diff to merge two 1x1 opaque swatches.")
    parser.add_argument("--near-mae", type=float, default=3.0, help="Max mean abs RGB error for near-duplicate opaque faces.")
    parser.add_argument("--near-max", type=int, default=14, help="Max per-channel RGB error for near-duplicate opaque faces.")
    parser.add_argument("--max-ppu", type=float, default=6.0, help="Max texels/unit for non-protected opaque surfaces (idempotent).")
    parser.add_argument("--catsketch-max-h", type=int, default=32, help="Max pixel height for CatSketch* pixel art.")
    parser.add_argument("--padding", type=int, default=0, help="Pixel padding between packed patches (default 0 for GL_NEAREST).")

    args = parser.parse_args(argv)
    apply_flag = bool(args.apply and not args.dry_run)

    res = optimize_pack(
        pack_dir=args.pack,
        apply=apply_flag,
        mode=args.mode,
        target_size=args.target_size,
        solid_tol=args.solid_tol,
        strip_tol=args.strip_tol,
        solid_merge_tol=args.solid_merge_tol,
        near_mae=args.near_mae,
        near_max=args.near_max,
        max_ppu=args.max_ppu,
        catsketch_max_h=args.catsketch_max_h,
        padding=args.padding,
    )

    ow, oh = res["orig_size"]
    nw, nh = res["new_size"]
    vram_delta = ((nw * nh) / (ow * oh) - 1.0) * 100.0
    print(f"[{'APPLIED' if res['applied'] else 'DRY-RUN'}] mode={res['mode']}")
    print(f"  Atlas size  : {ow}x{oh} -> {nw}x{nh} (VRAM {vram_delta:+.1f}%)")
    if res["applied"]:
        print(f"  PNG bytes   : {res['orig_bytes']:,} B -> {res['new_bytes']:,} B")
    print(f"  Faces       : {res['total_faces']} across {res['models_updated']}")
    print(
        f"  Unique      : {res['unique_patches']} patches ({res['solid_unique']} solid 1x1 swatches)"
    )
    print(
        f"  Dedup hits  : exact={res['dedup_stats']['exact']}, "
        f"mirror={res['dedup_stats']['mirror']}, near={res['dedup_stats']['near']}"
    )
    print(
        f"  Used pixels : {res['used_px']:,} / {nw * nh:,} ({res['occupancy_pct']:.2f}% occupancy, "
        f"{100.0 - res['occupancy_pct']:.2f}% free headroom)"
    )
    print("  Round-trip verification: PASSED (0 bounds/alpha/specular errors)")
    if args.inspect:
        print("  Top 15 largest unique patches:")
        for area, w, h, owner, refs in res["top_patches"]:
            print(f"    {area:5d} px ({w:3d}x{h:3d})  x{refs:<3d}  {owner}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
