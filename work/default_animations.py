"""将工作区内保存的 YSM 官方默认动画重定向到 gemini 骨架并保留模板语义喵。"""
from __future__ import annotations

import copy
import json
import math
import re
from pathlib import Path

WORK = Path(__file__).resolve().parent
TEMPLATE_DIR = WORK / "templates/ysm-default"

# 官方默认模型基准身高约 40u，gemini 为 25.6u；0.6 保留根位移幅度并避免水平姿态飞出角色中心喵。
TRANSLATION_SCALE = 0.6
EYE_LASH_DROP = -0.48
BROW_POSITION_SCALE = 0.28
# 官方默认 height_scale=0.7 会连带缩放挂点手持物；gemini 为 1.0，故在挂点骨上补偿同样的 0.7 倍喵。
HELD_ITEM_SCALE = 0.7
# 轮盘设置用 v.roaming.gemini_star_style 在蓝紫星(0，默认)与彩色星(1)之间切换喵。
STAR_BASE_VISIBILITY = "((v.roaming.gemini_star_headdress??0)==0)*((v.roaming.gemini_star_style??0)==0)"
STAR_VISIBILITY = "((v.roaming.gemini_star_headdress??0)==0)*((v.roaming.gemini_star_style??0)==1)"

# 输入官方默认骨骼名，输出 gemini 对应骨骼列表；空列表表示该模板骨骼在当前骨架没有等价物喵。
BONE_MAP = {
    "Root": ("All",),
    "MAllBody": ("Waist",),
    "AllBody": ("Waist",),
    "UpBody": ("Body",),
    "UpperBody": ("Body",),
    "Arm": ("Arm",),
    "DownBody": ("LeftLeg", "RightLeg", "HoodieHem"),
    "Leg": ("LeftLeg", "RightLeg"),
    "Skirt": ("HoodieHem",),
    # gemini 没有官方默认的后发骨，HairRight/HairLeft 是脸侧鬓发；不能套用官方后发的大幅摆动以免穿脸喵。
    "LongHair": (),
    "FLongHair": (),
    "MLongHair": (),
    "Ribbon": ("Star",),
    "RightEyesBase": ("EyeRight",),
    "LeftEyesBase": ("EyeLeft",),
    "RightPupil": ("EyeRightIris",),
    "LeftPupil": ("EyeLeftIris",),
    "RightEyebrow": ("BrowRight",),
    "LeftEyebrow": ("BrowLeft",),
    "Eyebrow": ("BrowRight", "BrowLeft"),
    "LongHead": ("AllHead",),
    "MHead": (),
    "Breast": (),
    "molang": (),
    "clothe": (),
    "BladeLocator": (),
    "SheathLocator": (),
}

# 需要贴合地面而非直接沿用默认 Root 高度的剪辑；空中与坐卧状态保持模板的语义位移喵。
GROUNDED_MAIN_CLIPS = {
    "idle",
    "walk",
    "run",
    "sneak",
    "sneaking",
    "jump",
    "swim_stand",
    "ladder_up",
    "ladder_stillness",
    "ladder_down",
    "attacked",
    "death",
    "use_mainhand",
    "use_offhand",
    "swing_hand",
    "swing_offhand",
}


def _clean_number(value: float) -> float | int:
    """输入浮点结果，输出去除微小舍入噪声的 JSON 数值喵。"""
    rounded = round(float(value), 6)
    if abs(rounded) < 1e-9:
        return 0
    if float(rounded).is_integer():
        return int(rounded)
    return rounded


def _numeric(value) -> float | None:
    """输入数字或数值字符串，输出有限浮点数；表达式返回 None 喵。"""
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value) if math.isfinite(float(value)) else None
    if isinstance(value, str):
        try:
            parsed = float(value.strip())
        except ValueError:
            return None
        return parsed if math.isfinite(parsed) else None
    return None


def _as_vec3(value) -> list:
    """输入标量或三分量值，输出统一的三分量列表，供通道逐分量相加喵。"""
    if isinstance(value, list):
        if len(value) != 3:
            raise ValueError(f"动画向量必须包含 3 个分量，实际为 {len(value)} 喵")
        return value
    if isinstance(value, (int, float, str)):
        return [value, value, value]
    raise ValueError(f"无法识别的动画通道值类型：{type(value).__name__} 喵")


def _is_keyed(channel) -> bool:
    """输入通道值，判断它是否是以秒为键的关键帧字典喵。"""
    return isinstance(channel, dict) and any(_numeric(key) is not None for key in channel)


def _entry_parts(entry) -> tuple[object, object, str | None]:
    """输入单个关键帧，输出前值、后值与插值模式，保留官方 pre/post 跳变语义喵。"""
    if isinstance(entry, dict):
        if "pre" in entry or "post" in entry:
            post = entry.get("post", entry.get("pre"))
            pre = entry.get("pre", post)
            return pre, post, entry.get("lerp_mode")
        if "vector" in entry:
            return entry["vector"], entry["vector"], entry.get("lerp_mode")
    return entry, entry, None


def _add_component(first, second):
    """输入两个数值或 Molang 表达式分量，输出保持运算优先级的和喵。"""
    first_num = _numeric(first)
    second_num = _numeric(second)
    if first_num is not None and second_num is not None:
        return _clean_number(first_num + second_num)
    if first_num is not None and abs(first_num) < 1e-12:
        return second
    if second_num is not None and abs(second_num) < 1e-12:
        return first
    return f"({first})+({second})"


def _add_values(first, second, channel_name: str):
    """输入两个同通道值，输出逐分量相加结果；标量 scale 保持标量喵。"""
    if channel_name == "scale" and not isinstance(first, list) and not isinstance(second, list):
        return _add_component(first, second)
    left = _as_vec3(first)
    right = _as_vec3(second)
    return [_add_component(a, b) for a, b in zip(left, right)]


def _interpolate_component(first, second, factor: float):
    """输入起止分量和线性因子，输出数值插值或等价 Molang 表达式喵。"""
    first_num = _numeric(first)
    second_num = _numeric(second)
    if first_num is not None and second_num is not None:
        return _clean_number(first_num + (second_num - first_num) * factor)
    if factor <= 1e-12:
        return first
    if factor >= 1 - 1e-12:
        return second
    return f"({first})+(({second})-({first}))*({_clean_number(factor)})"


def _interpolate_values(first, second, factor: float, channel_name: str):
    """输入同通道起止值，输出与官方 lerp_mode 对应的向量插值喵。"""
    if channel_name == "scale" and not isinstance(first, list) and not isinstance(second, list):
        return _interpolate_component(first, second, factor)
    return [
        _interpolate_component(a, b, factor)
        for a, b in zip(_as_vec3(first), _as_vec3(second))
    ]


def _value_at(channel, time: float, side: str, channel_name: str):
    """输入通道、时间和取前/后值标记，输出该时刻的通道值喵。"""
    if not _is_keyed(channel):
        return channel
    keyed = sorted((_numeric(key), key, value) for key, value in channel.items() if _numeric(key) is not None)
    if not keyed:
        return 0
    if time <= keyed[0][0] + 1e-9:
        pre, post, _ = _entry_parts(keyed[0][2])
        return pre if side == "pre" else post
    if time >= keyed[-1][0] - 1e-9:
        pre, post, _ = _entry_parts(keyed[-1][2])
        return pre if side == "pre" else post
    for index, (key_time, _, entry) in enumerate(keyed):
        if abs(time - key_time) <= 1e-9:
            pre, post, _ = _entry_parts(entry)
            return pre if side == "pre" else post
        if key_time > time:
            previous_time, _, previous_entry = keyed[index - 1]
            _, previous_post, previous_mode = _entry_parts(previous_entry)
            next_pre, _, _ = _entry_parts(entry)
            factor = (time - previous_time) / max(1e-9, key_time - previous_time)
            if previous_mode == "catmullrom":
                factor = factor * factor * (3.0 - 2.0 * factor)
            return _interpolate_values(previous_post, next_pre, factor, channel_name)
    raise ValueError(f"无法在时间 {time} 求值通道喵")


def _mode_at(channel, time: float) -> str | None:
    """输入通道和关键帧时间，输出该关键帧的显式插值模式喵。"""
    if not _is_keyed(channel):
        return None
    for key, value in channel.items():
        key_time = _numeric(key)
        if key_time is not None and abs(key_time - time) <= 1e-9:
            return value.get("lerp_mode") if isinstance(value, dict) else None
    return None


def _is_identity_value(value, channel_name: str) -> bool:
    """输入通道值，判断它是否为旋转/位移零值或 scale 单位值喵。"""
    identity = 1.0 if channel_name == "scale" else 0.0
    return all(
        (number := _numeric(component)) is not None and abs(number - identity) < 1e-9
        for component in _as_vec3(value)
    )


def _is_identity_channel(channel, channel_name: str) -> bool:
    """输入整个通道，判断其所有前后值是否均为单位变换喵。"""
    if not _is_keyed(channel):
        if isinstance(channel, dict) and ("pre" in channel or "post" in channel):
            pre, post, _ = _entry_parts(channel)
            return _is_identity_value(pre, channel_name) and _is_identity_value(post, channel_name)
        return _is_identity_value(channel, channel_name)
    for entry in channel.values():
        pre, post, _ = _entry_parts(entry)
        if not (_is_identity_value(pre, channel_name) and _is_identity_value(post, channel_name)):
            return False
    return True


def _combine_channels(first, second, channel_name: str):
    """输入同骨同通道的两段官方动画，输出叠加后的单通道，避免映射碰撞丢失动作喵。"""
    if _is_identity_channel(first, channel_name):
        return copy.deepcopy(second)
    if _is_identity_channel(second, channel_name):
        return copy.deepcopy(first)
    first_keyed = _is_keyed(first)
    second_keyed = _is_keyed(second)
    if not first_keyed and not second_keyed:
        return _add_values(first, second, channel_name)
    times = set()
    for channel in (first, second):
        if _is_keyed(channel):
            times.update(_numeric(key) for key in channel if _numeric(key) is not None)
    if not times:
        times.add(0.0)
    combined = {}
    for time in sorted(times):
        first_pre = _value_at(first, time, "pre", channel_name)
        first_post = _value_at(first, time, "post", channel_name)
        second_pre = _value_at(second, time, "pre", channel_name)
        second_post = _value_at(second, time, "post", channel_name)
        pre = _add_values(first_pre, second_pre, channel_name)
        post = _add_values(first_post, second_post, channel_name)
        mode = _mode_at(first, time) or _mode_at(second, time)
        time_key = str(float(time))
        if pre != post:
            entry = {"pre": pre, "post": post}
            if mode:
                entry["lerp_mode"] = mode
            combined[time_key] = entry
        elif mode:
            combined[time_key] = {"post": post, "lerp_mode": mode}
        else:
            combined[time_key] = post
    return combined


def _scale_component(value, factor: float):
    """输入数值或 Molang 分量，输出按比例缩放后的表达式喵。"""
    number = _numeric(value)
    if number is not None:
        return _clean_number(number * factor)
    if abs(factor - 1.0) < 1e-12:
        return value
    return f"({value})*{_clean_number(factor)}"


def _map_channel(channel, transform):
    """输入任意 Bedrock 通道，逐关键帧套用值变换并保留 pre/post 与插值模式喵。"""
    if _is_keyed(channel):
        result = {}
        for key, entry in channel.items():
            if isinstance(entry, dict) and ("pre" in entry or "post" in entry):
                mapped = {}
                if "pre" in entry:
                    mapped["pre"] = transform(entry["pre"])
                if "post" in entry:
                    mapped["post"] = transform(entry["post"])
                if "lerp_mode" in entry:
                    mapped["lerp_mode"] = entry["lerp_mode"]
                result[key] = mapped
            elif isinstance(entry, dict) and "vector" in entry:
                result[key] = {**entry, "vector": transform(entry["vector"])}
            else:
                result[key] = transform(entry)
        return result
    if isinstance(channel, dict) and ("pre" in channel or "post" in channel):
        mapped = {}
        if "pre" in channel:
            mapped["pre"] = transform(channel["pre"])
        if "post" in channel:
            mapped["post"] = transform(channel["post"])
        if "lerp_mode" in channel:
            mapped["lerp_mode"] = channel["lerp_mode"]
        return mapped
    if isinstance(channel, dict) and "vector" in channel:
        return {**channel, "vector": transform(channel["vector"])}
    return transform(channel)


def _scale_position(channel):
    """输入位移通道，输出按模型比例缩放后的位移通道喵。"""
    return _map_channel(
        channel,
        lambda value: [_scale_component(component, TRANSLATION_SCALE) for component in _as_vec3(value)],
    )


def _rewrite_roaming_channel(channel):
    """输入模板 roaming 通道，输出改用 gemini 星形发饰变量名的通道喵。"""
    return _map_channel(
        channel,
        lambda value: value.replace("red_bow_headdress", "gemini_star_headdress")
        if isinstance(value, str)
        else value,
    )


def _strip_terminal_semicolons(value):
    """输入骨骼通道值，移除官方导出器附加的末尾分号，使单表达式符合静态 Molang 校验喵。"""
    if isinstance(value, str):
        stripped = value.rstrip()
        return stripped[:-1].rstrip() if stripped.endswith(";") else value
    if isinstance(value, list):
        return [_strip_terminal_semicolons(item) for item in value]
    if isinstance(value, dict):
        return {key: _strip_terminal_semicolons(item) for key, item in value.items()}
    return value


def _eyelid_to_lash_drop(scale_channel):
    """输入默认眼睑 scale 通道，输出上睫毛沿 Y 轴平滑下压通道（Z 轴零位移，杜绝闭眼凸出砖块）喵。"""

    def convert(value):
        vertical = _as_vec3(value)[1]
        number = _numeric(vertical)
        if number is not None:
            return [0, _clean_number(abs(EYE_LASH_DROP) * number + EYE_LASH_DROP), 0]
        if isinstance(vertical, str) and vertical.strip() == "0":
            return [0, EYE_LASH_DROP, 0]
        return [0, f"{abs(EYE_LASH_DROP)}*({vertical}){EYE_LASH_DROP}", 0]

    return _map_channel(scale_channel, convert)


def _add_target_channel(bones: dict, bone: str, channel: str, value) -> None:
    """输入目标骨骼表，将新通道与已有同通道合并，保证多源映射不互相覆盖喵。"""
    tracks = bones.setdefault(bone, {})
    if channel in tracks:
        tracks[channel] = _combine_channels(tracks[channel], value, channel)
    else:
        tracks[channel] = copy.deepcopy(value)


def retarget_animation_set(source: dict, target_bones: set[str]) -> dict:
    """输入官方默认动画文件与 gemini 骨骼集合，输出只引用有效骨骼的重定向动画文件喵。"""
    output = {"format_version": source.get("format_version", "1.8.0"), "animations": {}}
    for animation_name, animation in source.get("animations", {}).items():
        retargeted = {
            key: copy.deepcopy(value)
            for key, value in animation.items()
            if key != "bones"
        }
        target_tracks: dict[str, dict] = {}
        source_bones = animation.get("bones", {})
        for source_bone in sorted(source_bones):
            source_tracks = source_bones[source_bone]
            if source_bone in ("RightEyelid", "LeftEyelid"):
                side = "Right" if source_bone == "RightEyelid" else "Left"
                if "scale" in source_tracks:
                    eye = f"Eye{side}"
                    lash = f"Eye{side}Lash"
                    _add_target_channel(target_tracks, eye, "scale", source_tracks["scale"])
                    if lash in target_bones:
                        _add_target_channel(
                            target_tracks,
                            lash,
                            "position",
                            _eyelid_to_lash_drop(source_tracks["scale"]),
                        )
                continue
            if source_bone in BONE_MAP:
                mapped_bones = BONE_MAP[source_bone]
            elif source_bone in target_bones:
                mapped_bones = (source_bone,)
            else:
                continue
            for target_bone in mapped_bones:
                if target_bone not in target_bones:
                    raise ValueError(f"重定向目标骨骼不存在：{target_bone} 喵")
                for channel_name, channel_value in source_tracks.items():
                    value = copy.deepcopy(channel_value)
                    if source_bone == "Ribbon":
                        value = _rewrite_roaming_channel(value)
                    if channel_name == "position":
                        if target_bone in ("BrowRight", "BrowLeft"):
                            value = _map_channel(
                                value,
                                lambda v: [_scale_component(c, BROW_POSITION_SCALE) for c in _as_vec3(v)],
                            )
                        else:
                            value = _scale_position(value)
                    value = _strip_terminal_semicolons(value)
                    _add_target_channel(target_tracks, target_bone, channel_name, value)
        retargeted["bones"] = target_tracks
        output["animations"][animation_name] = retargeted
    return output


def load_default_templates() -> tuple[dict, dict, dict]:
    """输入空，输出工作区内保存的官方默认 main、arm 与 fp.arm 动画对象喵。"""
    loaded = []
    for filename in ("main.animation.json", "arm.animation.json", "fp.arm.animation.json"):
        path = TEMPLATE_DIR / filename
        if not path.is_file():
            raise FileNotFoundError(f"缺少官方默认动画模板：{path} 喵")
        loaded.append(json.loads(path.read_text(encoding="utf-8")))
    return loaded[0], loaded[1], loaded[2]


def load_extra_template() -> dict:
    """输入空，输出工作区内保存的官方默认轮盘动画对象喵。"""
    path = TEMPLATE_DIR / "extra.animation.json"
    if not path.is_file():
        raise FileNotFoundError(f"缺少官方默认轮盘动画模板：{path} 喵")
    return json.loads(path.read_text(encoding="utf-8"))


def runtime_channels() -> dict:
    """输入空，输出高优先级 parallel1 常驻通道：双星形切换、非手持挂点 0.7 缩放、鬓发轻摆与双抽绳二阶物理喵。"""
    channels = {
        "Star": {"scale": STAR_VISIBILITY},
        "StarBase": {"scale": STAR_BASE_VISIBILITY},
    }
    # 官方默认 height_scale=0.7 会连带缩放挂点上的手持物、鞘翅、背包与肩部挂件；gemini 为 1.0，故统一补偿 0.7 倍喵。
    # 左右手挂点不能放进常驻 parallel1，否则会覆盖官方拉弓等自带的挂点缩放动画（弓会变大）喵。
    for locator in (
        "ElytraLocator",
        "BackpackLocator",
        "RifleLocator",
        "LeftShoulderLocator",
        "RightShoulderLocator",
    ):
        channels[locator] = {"scale": HELD_ITEM_SCALE}
    # YSM 会自带 Head 跟随视角旋转；这里不再叠加 head_pitch/head_yaw，避免头部朝向翻倍异常喵。
    for side, sign in (("Right", 1), ("Left", -1)):
        key = side.lower()
        channels[f"Hair{side}Wind"] = {
            "rotation": [
                f"math.clamp(ysm.second_order('gemini_hair_{key}_pitch',-q.ground_speed*0.35+q.vertical_speed*0.25,2.6,0.65,0),-2.5,2.5)",
                0,
                f"math.clamp(ysm.second_order('gemini_hair_{key}_roll',ysm.input_horizontal*{sign*0.15},2.8,0.7,0),-1.5,1.5)",
            ]
        }
        channels[f"Drawstring{side}Physics"] = {
            "rotation": [
                f"math.clamp(ysm.second_order('gemini_cord_{key}_pitch',-ysm.ground_speed2*0.65,2.7,0.7,0),-3,0)",
                0,
                f"math.clamp(ysm.second_order('gemini_cord_{key}_roll',ysm.input_horizontal*{sign*0.45},2.9,0.75,0),-0.45,0.45)",
            ]
        }
    channels["CatTailBase"] = {"scale":"(v.roaming.gemini_cat_tail??0)==1","rotation":["math.sin(q.anim_time*140)*5+math.clamp(q.ground_speed*4,0,14)+q.is_sneaking*16","math.sin(q.anim_time*90)*12+math.clamp(ysm.second_order('gemini_tail_yaw',-ysm.input_horizontal*18,2.2,0.55,0),-24,24)","math.sin(q.anim_time*90-30)*4"]}
    channels["CatTailSeg1"] = {"rotation":["math.sin(q.anim_time*140-40)*5","math.sin(q.anim_time*90-45)*14","math.sin(q.anim_time*90-60)*4"]}
    channels["CatTailSeg2"] = {"rotation":["math.sin(q.anim_time*140-80)*6","math.sin(q.anim_time*90-90)*16","math.sin(q.anim_time*90-100)*4"]}
    channels["CatTailSeg3"] = {"rotation":["math.sin(q.anim_time*140-120)*7","math.sin(q.anim_time*90-135)*16","math.sin(q.anim_time*90-140)*4"]}
    channels["CatTailTip"]  = {"rotation":["math.sin(q.anim_time*140-160)*8","math.sin(q.anim_time*90-180)*14","math.sin(q.anim_time*90-180)*5"]}
    return channels


def expression_default_channels() -> dict:
    """输入空，输出低优先级 pre_parallel2 表情与道具默认显隐通道，确保轮盘 extra 动画能无损覆盖表情与道具喵。"""
    return {
        # 表情配件（0=无, 1=脸红, 2=愤怒, 3=尴尬, 4=流汗, 5=脸黑）喵。
        "ExprBlush": {"scale": "(v.roaming.gemini_expr_acc??0)==1"},
        "ExprAngry": {"scale": "(v.roaming.gemini_expr_acc??0)==2"},
        "ExprAwkward": {"scale": "(v.roaming.gemini_expr_acc??0)==3"},
        "ExprSweat": {"scale": "(v.roaming.gemini_expr_acc??0)==4"},
        "ExprDark": {"scale": "(v.roaming.gemini_expr_acc??0)==5"},
        # 眉毛样式（0=默认, 1=傲娇斜眉, 2=委屈八字眉）喵。
        "BrowRight": {"scale": "(v.roaming.gemini_brow??0)==0"},
        "BrowLeft": {"scale": "(v.roaming.gemini_brow??0)==0"},
        "BrowRightAngry": {"scale": "(v.roaming.gemini_brow??0)==1"},
        "BrowLeftAngry": {"scale": "(v.roaming.gemini_brow??0)==1"},
        "BrowRightSad": {"scale": "(v.roaming.gemini_brow??0)==2"},
        "BrowLeftSad": {"scale": "(v.roaming.gemini_brow??0)==2"},
        # 眼睛样式（0=默认大眼, 1=弯弯笑眼, 2=星星眼, 3=爱心眼, 4=哭哭眼）喵。
        "EyeRightWhite": {"scale": "((v.roaming.gemini_eye??0)!=1)&&((v.roaming.gemini_eye??0)!=4)"},
        "EyeLeftWhite": {"scale": "((v.roaming.gemini_eye??0)!=1)&&((v.roaming.gemini_eye??0)!=4)"},
        "EyeRightIris": {"scale": "((v.roaming.gemini_eye??0)!=1)&&((v.roaming.gemini_eye??0)!=4)"},
        "EyeLeftIris": {"scale": "((v.roaming.gemini_eye??0)!=1)&&((v.roaming.gemini_eye??0)!=4)"},
        "EyeRightLash": {"scale": "((v.roaming.gemini_eye??0)!=1)&&((v.roaming.gemini_eye??0)!=4)"},
        "EyeLeftLash": {"scale": "((v.roaming.gemini_eye??0)!=1)&&((v.roaming.gemini_eye??0)!=4)"},
        "EyeStyleHappy": {"scale": "(v.roaming.gemini_eye??0)==1"},
        "EyeStyleCry": {"scale": "(v.roaming.gemini_eye??0)==4"},
        "ysmGlow_EyeRightStar": {"scale": "(v.roaming.gemini_eye??0)==2"},
        "ysmGlow_EyeLeftStar": {"scale": "(v.roaming.gemini_eye??0)==2"},
        "ysmGlow_EyeRightHeart": {"scale": "(v.roaming.gemini_eye??0)==3"},
        "ysmGlow_EyeLeftHeart": {"scale": "(v.roaming.gemini_eye??0)==3"},
        # 嘴型（0=猫猫嘴, 1=开心张嘴, 2=惊讶, 3=委屈撇嘴, 4=呆萌一字, 5=坏笑, 6=流口水）喵。
        "MouthSmile": {"scale": "(v.roaming.gemini_mouth??0)==0"},
        "MouthHappy": {"scale": "(v.roaming.gemini_mouth??0)==1"},
        "MouthSurprise": {"scale": "(v.roaming.gemini_mouth??0)==2"},
        "MouthPout": {"scale": "(v.roaming.gemini_mouth??0)==3"},
        "MouthFlat": {"scale": "(v.roaming.gemini_mouth??0)==4"},
        "MouthSmugOpt": {"scale": "(v.roaming.gemini_mouth??0)==5"},
        "MouthDrool": {"scale": "(v.roaming.gemini_mouth??0)==6"},
        "MouthTaunt": {"scale": 0},
        "MouthCry": {"scale": 0},
        # 轮盘专属道具默认隐藏（置于 pre_parallel2，播放 extra12/extra13 时自动放行显示）喵。
        "PropHeart": {"scale": 0},
        "PropMiniHearts": {"scale": 0},
        "PropPebble": {"scale": 0},
    }


def apply_runtime_overrides(animations: dict) -> None:
    """输入已重定向的 main 动画表，写入高优先级 parallel1（物理/发饰/挂点）与低优先级 pre_parallel2（表情/道具默认显隐）喵。"""
    parallel = animations.setdefault("parallel1", {"loop": True, "animation_length": 1, "bones": {}})
    parallel.setdefault("loop", True)
    parallel.setdefault("animation_length", 1)
    bones = parallel.setdefault("bones", {})
    expr_channels = expression_default_channels()
    for expr_bone in expr_channels:
        bones.pop(expr_bone, None)
    for bone, tracks in runtime_channels().items():
        bone_tracks = bones.setdefault(bone, {})
        for channel_name, value in tracks.items():
            bone_tracks[channel_name] = copy.deepcopy(value)

    pre_expr = animations.setdefault("pre_parallel2", {"loop": True, "animation_length": 1, "bones": {}})
    pre_expr["loop"] = True
    pre_expr["animation_length"] = 1
    pre_bones = pre_expr.setdefault("bones", {})
    for bone, tracks in expr_channels.items():
        bone_tracks = pre_bones.setdefault(bone, {})
        for channel_name, value in tracks.items():
            bone_tracks[channel_name] = copy.deepcopy(value)


    p2 = animations.setdefault("parallel2", {"loop": True, "animation_length": 1, "bones": {}})
    p2["loop"] = True
    p2["animation_length"] = 1
    p2.setdefault("bones", {}).update({'All': {'scale': ['math.max(0.4,(1+(v.roaming.gemini_height_delta??0))*(1+(v.roaming.gemini_width_delta??0)))', 'math.max(0.4,(1+(v.roaming.gemini_height_delta??0))*(1+(v.roaming.gemini_leg_delta??0)))', 'math.max(0.4,(1+(v.roaming.gemini_height_delta??0))*(1+(v.roaming.gemini_width_delta??0)))']}, 'Body': {'scale': [1, '1/math.max(0.5,1+(v.roaming.gemini_leg_delta??0))', 1]}, 'AllHead': {'scale': ['(1+(v.roaming.gemini_head_delta??0))/math.max(0.5,1+(v.roaming.gemini_width_delta??0))', '1+(v.roaming.gemini_head_delta??0)', '(1+(v.roaming.gemini_head_delta??0))/math.max(0.5,1+(v.roaming.gemini_width_delta??0))']}})


    # 修复眨眼到底仍残留眼白与发光瞳孔的渲染问题：linear + 闭眼谷底 [0,0,0] 喵。
    bc = animations.get("pre_parallel1")
    if isinstance(bc, dict):
        bb = bc.setdefault("bones", {})
        es = {"0.0":{"post":[1,1,1],"lerp_mode":"linear"},"0.075":{"post":[1,0.08,1],"lerp_mode":"linear"},"0.0833":{"post":[0,0,0],"lerp_mode":"linear"},"0.2083":{"post":[0,0,0],"lerp_mode":"linear"},"0.2167":{"post":[1,0.08,1],"lerp_mode":"linear"},"0.2917":{"post":[1,1,1],"lerp_mode":"linear"},"4.0":{"post":[1,1,1],"lerp_mode":"linear"}}
        lp = {"0.0":{"post":[0,0,0],"lerp_mode":"linear"},"0.0833":{"post":[0,-0.48,0],"lerp_mode":"linear"},"0.2083":{"post":[0,-0.48,0],"lerp_mode":"linear"},"0.2917":{"post":[0,0,0],"lerp_mode":"linear"},"4.0":{"post":[0,0,0],"lerp_mode":"linear"}}
        br = {"0.0":{"post":[0,0,0],"lerp_mode":"linear"},"0.0833":{"post":[0,-0.42,0],"lerp_mode":"linear"},"0.2083":{"post":[0,-0.42,0],"lerp_mode":"linear"},"0.2917":{"post":[0,0,0],"lerp_mode":"linear"},"4.0":{"post":[0,0,0],"lerp_mode":"linear"}}
        for s in ("Left","Right"):
            bb[f"Eye{s}"] = {"scale": copy.deepcopy(es)}
            bb[f"Eye{s}Lash"] = {"position": copy.deepcopy(lp)}
            bb[f"Brow{s}"] = {"position": copy.deepcopy(br)}


def close_loop_seams(animations: dict) -> None:
    """输入动画表，将循环剪辑首尾都存在的关键帧末值对齐首值，消除官方模板的微小接缝喵。"""
    for clip in animations.values():
        if clip.get("loop") is not True:
            continue
        length = _numeric(clip.get("animation_length"))
        if length is None or length <= 1e-6:
            continue
        for tracks in clip.get("bones", {}).values():
            for channel in tracks.values():
                if not _is_keyed(channel):
                    continue
                keyed = sorted(
                    (_numeric(key), key, entry)
                    for key, entry in channel.items()
                    if _numeric(key) is not None
                )
                if len(keyed) < 2:
                    continue
                if abs(keyed[0][0]) > 1e-6 or abs(keyed[-1][0] - length) > 1e-4:
                    continue
                first_pre, first_post, first_mode = _entry_parts(keyed[0][2])
                last_entry = keyed[-1][2]
                last_mode = last_entry.get("lerp_mode") if isinstance(last_entry, dict) else None
                if first_pre != first_post or (isinstance(last_entry, dict) and ("pre" in last_entry or "post" in last_entry)):
                    replacement = {"pre": copy.deepcopy(first_pre), "post": copy.deepcopy(first_post)}
                    if last_mode or first_mode:
                        replacement["lerp_mode"] = last_mode or first_mode
                else:
                    replacement = copy.deepcopy(first_post)
                    if last_mode:
                        replacement = {"post": replacement, "lerp_mode": last_mode}
                channel[keyed[-1][1]] = replacement


def shift_root_y(clip: dict, offset: float) -> None:
    """输入单个剪辑和竖直修正量，输出脚底不穿透地面的 Root 位移通道喵。"""
    bones = clip.setdefault("bones", {})
    root = bones.setdefault("All", {})
    shift = [0, _clean_number(offset), 0]
    if "position" in root:
        root["position"] = _combine_channels(root["position"], shift, "position")
    else:
        root["position"] = shift


def set_centered_gui(clip: dict, position: list, scale: float = 2.0) -> None:
    """输入官方 gui 剪辑和计算好的中心位移，输出适配 gemini 腰骨枢轴的大幅居中预览喵。"""
    clip["bones"] = {
        "Waist": {
            "position": [_clean_number(value) for value in position],
            "scale": scale,
        }
    }
