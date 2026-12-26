"""输入重建后的 gemini 模型与官方动作，输出叠加游戏自动头部跟随角度的颈部近景验收图喵。"""
import json
import sys
from pathlib import Path
import numpy as np
from PIL import Image

WORK = Path(__file__).resolve().parent
ROOT = WORK.parents[1]
sys.path.insert(0, str(WORK))
from motion_geometry import PoseGeometry, box_overlap
from ysm_engine.renderer import BedrockScene, evaluate_animation, render_view

PACK = ROOT / "models/gemini"


def _with_head(pose, extra):
    """输入当帧姿态与额外头部旋转，输出叠加游戏视角跟随后的新姿态喵。"""
    out = {bone: {key: (value.copy() if isinstance(value, np.ndarray) else value) for key, value in tracks.items()} for bone, tracks in pose.items()}
    base = out.get("Head", {}).get("rotation", np.zeros(3))
    tracks = out.setdefault("Head", {})
    tracks["rotation"] = np.asarray(base, dtype=float) + np.asarray(extra, dtype=float)
    return out


def main():
    """渲染潜行站立/行走/待机及视角跟随叠加姿态，输出近景对照图与连接量喵。"""
    scene = BedrockScene(PACK / "models/main.json", PACK / "textures/pixel.png")
    geo = PoseGeometry(scene)
    anim = json.loads((PACK / "animations/main.animation.json").read_text(encoding="utf-8"))
    cases = [
        ("sneaking official", evaluate_animation(anim, "sneaking", 0.0)),
        ("sneak official", evaluate_animation(anim, "sneak", 0.25)),
        ("idle", evaluate_animation(anim, "idle", 0.0)),
        ("sneaking + look down", _with_head(evaluate_animation(anim, "sneaking", 0.0), [45, 0, 0])),
        ("sneaking + look up", _with_head(evaluate_animation(anim, "sneaking", 0.0), [-45, 0, 0])),
        ("sneaking + look up/yaw", _with_head(evaluate_animation(anim, "sneaking", 0.0), [-45, 25, 0])),
    ]
    views = [("front", 0, 0), ("side", 90, 0), ("back", 180, 0), ("above_front", 0, 50)]
    cell = 360
    sheet = Image.new("RGB", (cell * len(views), cell * len(cases)), (233, 236, 241))
    for row, (label, pose) in enumerate(cases):
        neck = geo.boxes("AllHead", pose)
        head = geo.boxes("Head", pose)
        body = geo.boxes("Body", pose)
        overlap = lambda a, b: max(box_overlap(x, y) for x in a for y in b)
        center = np.array(neck[0][0])
        print(f"{label}: neck-head={overlap(neck, head):.3f} neck-body={overlap(neck, body):.3f}")
        for col, (_, yaw, pitch) in enumerate(views):
            image = render_view(scene, cell, cell, yaw_deg=yaw, pitch_deg=pitch, distance=1000, target=tuple(center), ortho_scale=6.0, anim_pose=pose, bg_color=(233, 236, 241), ssao=False, ground_shadow=False)
            sheet.paste(image, (cell * col, cell * row))
    out = WORK / "renders/neck_check.png"
    sheet.save(out)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
