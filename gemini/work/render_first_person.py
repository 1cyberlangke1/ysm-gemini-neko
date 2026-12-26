"""输入 gemini 第一人称手臂模型与 fp.arm 动画，输出可复核的左右手离线姿势预览喵。"""
from __future__ import annotations

import copy
import json
from pathlib import Path

from PIL import Image, ImageDraw
from ysm_engine.renderer import BedrockScene, evaluate_animation, render_view

WORK = Path(__file__).resolve().parent
ROOT = WORK.parents[1]
PACK = ROOT / "models/gemini"

STATES = (
    ("idle", 0.40, 0, 0, 0),
    ("walk A", 0.15, 8, 0, 0),
    ("walk B", 0.35, 8, 0, 0),
    ("turn", 0.50, 0, 45, 0),
    ("fall", 0.60, 0, 0, -6),
)


def _is_descendant(scene: BedrockScene, bone_name: str, root_name: str) -> bool:
    """输入场景、骨名和根骨，输出该骨是否位于目标根骨子树内喵。"""
    current = scene.bones_map.get(bone_name)
    while current is not None:
        if current["name"] == root_name:
            return True
        parent = current.get("parent")
        current = scene.bones_map.get(parent) if parent else None
    return False


def _subtree_scene(base: BedrockScene, root_name: str) -> BedrockScene:
    """输入完整 arm.json 场景和根骨名，输出只含该手臂子树的轻量场景副本喵。"""
    scene = copy.copy(base)
    scene.bones_list = [bone for bone in base.bones_list if _is_descendant(base, bone["name"], root_name)]
    scene.bones_map = {bone["name"]: bone for bone in scene.bones_list}
    return scene


def _with_queries(animation: dict, ground: float, yaw: float, vertical: float) -> dict:
    """输入 fp.arm 动画与演示查询值，输出离线渲染可求值的数值替换副本喵。"""
    text = json.dumps(animation, ensure_ascii=False)
    text = (
        text.replace("q.ground_speed", str(ground))
        .replace("q.yaw_speed", str(yaw))
        .replace("q.vertical_speed", str(vertical))
    )
    return json.loads(text)


def _combined_pose(animation: dict, time: float) -> dict:
    """输入 fp.arm 动画与时间，按并行动画编号优先级合并骨骼姿态喵。"""
    pose = {}
    for index in range(8):
        clip = evaluate_animation(animation, f"parallel{index}", time)
        for bone, channels in clip.items():
            pose.setdefault(bone, {}).update(channels)
    return pose


def render() -> Path:
    """输入成品 arm.json、fp.arm 动画与贴图，输出左右手多状态真实网格预览喵。"""
    out = WORK / "renders"
    out.mkdir(parents=True, exist_ok=True)
    base = BedrockScene(PACK / "models/arm.json", PACK / "textures/pixel.png")
    animation = json.loads((PACK / "animations/fp.arm.animation.json").read_text(encoding="utf-8"))
    width, height = 400, 600
    sheet = Image.new("RGB", (width * len(STATES), height * 2 + 64), (245, 246, 249))
    draw = ImageDraw.Draw(sheet)
    for row, (side, root_bone, target, yaw_deg) in enumerate(
        (
            ("RIGHT", "RightArm", (3.4, 24.4, 0), -18),
            ("LEFT", "LeftArm", (-3.4, 24.4, 0), 18),
        )
    ):
        scene = _subtree_scene(base, root_bone)
        for column, (label, time, ground, yaw_speed, vertical) in enumerate(STATES):
            pose = _combined_pose(_with_queries(animation, ground, yaw_speed, vertical), time)
            image = render_view(
                scene,
                width * 2,
                height * 2,
                yaw_deg=yaw_deg,
                pitch_deg=5,
                distance=1000,
                target=target,
                ortho_scale=15,
                anim_pose=pose,
                bg_color=(233, 236, 241),
                ssao=False,
            ).resize((width, height), Image.Resampling.LANCZOS)
            x = column * width
            y = row * (height + 32) + 32
            sheet.paste(image, (x, y))
            draw.text(
                (x + 10, row * (height + 32) + 10),
                f"{side} / {label}  ground={ground} yaw_speed={yaw_speed} vertical={vertical}",
                fill=(35, 40, 53),
            )
    destination = out / "first_person_arms.png"
    sheet.save(destination)
    print("First-person arm preview:", destination)
    return destination


if __name__ == "__main__":
    render()
