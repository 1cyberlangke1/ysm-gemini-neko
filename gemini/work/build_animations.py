"""输入 gemini 骨架，重定向 YSM 官方默认动作并输出专属轮盘动作、持物、第一人称动画及清单喵。"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
from ysm_engine.renderer import BedrockScene, bedrock_rot_matrix, evaluate_animation

WORK=Path(__file__).resolve().parent
ROOT=WORK.parents[1]
sys.path.insert(0,str(WORK))
from default_animations import (
    GROUNDED_MAIN_CLIPS,
    STAR_BASE_VISIBILITY,
    STAR_VISIBILITY,
    apply_runtime_overrides,
    close_loop_seams,
    load_default_templates,
    load_extra_template,
    retarget_animation_set,
    set_centered_gui,
    shift_root_y,
)
from motion_geometry import PoseGeometry
PACK=ROOT/"models/gemini"
TAU=math.tau
CUSTOM_EXTRA_NAMES={"extra0":"叉腰","extra8":"猫猫摇","extra10":"流口水","extra11":"心动","extra12":"给心心","extra1":"投石子","extra14":"哭哭"}
CUSTOM_EXTRA_NAMES_EN={"extra0":"Hands on hips","extra8":"Cat Sway","extra10":"Drooling","extra11":"Heart Eyes","extra12":"Hug Heart","extra1":"Throw Stone","extra14":"Crying"}
# 官方默认轮盘动作 extra1..extra7 的中英文名称，并扩展专属叉腰与 4 套萌系表情动作喵。
OFFICIAL_EXTRA_SRC_MAP={"extra13":"extra1","extra2":"extra2","extra3":"extra3","extra4":"extra4","extra5":"extra5","extra6":"extra6","extra7":"extra7"}
OFFICIAL_EXTRA_LABELS_ZH={"extra13":"挥手","extra2":"拍手","extra3":"YES","extra4":"NO","extra5":"耶","extra6":"摆手","extra7":"跳舞"}
OFFICIAL_EXTRA_LABELS_EN={"extra13":"Wave","extra2":"Clap","extra3":"YES","extra4":"NO","extra5":"Yep","extra6":"Swing","extra7":"Dance"}
OFFICIAL_EXTRA_KEYS=tuple(OFFICIAL_EXTRA_SRC_MAP)
SETTINGS_ID="gemini_settings"
ROULETTE_LABELS_ZH={"extra0":CUSTOM_EXTRA_NAMES["extra0"],**OFFICIAL_EXTRA_LABELS_ZH,"extra8":CUSTOM_EXTRA_NAMES["extra8"],"extra9":"设置","extra10":CUSTOM_EXTRA_NAMES["extra10"],"extra11":CUSTOM_EXTRA_NAMES["extra11"],"extra12":CUSTOM_EXTRA_NAMES["extra12"],"extra13":OFFICIAL_EXTRA_LABELS_ZH["extra13"],"extra14":CUSTOM_EXTRA_NAMES["extra14"]}
ROULETTE_LABELS_EN={"extra0":CUSTOM_EXTRA_NAMES_EN["extra0"],**OFFICIAL_EXTRA_LABELS_EN,"extra8":CUSTOM_EXTRA_NAMES_EN["extra8"],"extra9":"Settings","extra10":CUSTOM_EXTRA_NAMES_EN["extra10"],"extra11":CUSTOM_EXTRA_NAMES_EN["extra11"],"extra12":CUSTOM_EXTRA_NAMES_EN["extra12"],"extra13":OFFICIAL_EXTRA_LABELS_EN["extra13"],"extra14":CUSTOM_EXTRA_NAMES_EN["extra14"]}
ROULETTE_ENTRIES={"extra0":CUSTOM_EXTRA_NAMES["extra0"],**{key:value for key,value in OFFICIAL_EXTRA_LABELS_ZH.items()},"extra8":CUSTOM_EXTRA_NAMES["extra8"],"extra9":f"#{SETTINGS_ID}","extra10":CUSTOM_EXTRA_NAMES["extra10"],"extra11":CUSTOM_EXTRA_NAMES["extra11"],"extra12":CUSTOM_EXTRA_NAMES["extra12"],"extra13":CUSTOM_EXTRA_NAMES["extra13"],"extra14":CUSTOM_EXTRA_NAMES["extra14"]}
AUTHORS=[
    {"name":"gpt-6-astra","avatar":"avatar/gpt-6-astra.png","role":"模型 / 贴图 / 骨骼","comment":"按三视图与表情参考制作 gemini，并适配官方默认动作"},
    {"name":"gemini-4-neon","avatar":"avatar/gemini-4-neon.png","role":"建模优化 / 贴图优化 / 轮盘表情制作","comment":"重塑方块人像素萌颜、蓝白条纹骨盆与低面数结构，并修复闭眼及坐骑穿模"},
    {"name":"deepseek-v4.1-flash","avatar":"avatar/deepseek-v4.1-flash.png","role":"动画修复 / 协作","comment":"协助默认动作接入、弓箭持物微调、轮盘设置与收尾校验"},
]


def _r(x=0,y=0,z=0):
    """输入角度，输出标准骨骼旋转通道喵。"""
    return {"rotation":[x,y,z]}


def _p(x=0,y=0,z=0):
    """输入 Bedrock 位移，输出标准位置通道喵。"""
    return {"position":[x,y,z]}


ALL_MOUTH_BONES = (
    "MouthSmile", "MouthHappy", "MouthSurprise", "MouthPout",
    "MouthFlat", "MouthSmugOpt", "MouthDrool", "MouthTaunt", "MouthCry",
)


def _only_mouth(active: str) -> dict:
    return {m: {"scale": [1, 1, 1] if m == active else [0, 0, 0]} for m in ALL_MOUTH_BONES}


def _only_eyes(mode: str) -> dict:
    normal = mode in ("normal", "heart")
    return {
        "EyeRightWhite": {"scale": [1, 1, 1] if normal else [0, 0, 0]},
        "EyeLeftWhite": {"scale": [1, 1, 1] if normal else [0, 0, 0]},
        "EyeRightIris": {"scale": [1, 1, 1] if normal else [0, 0, 0]},
        "EyeLeftIris": {"scale": [1, 1, 1] if normal else [0, 0, 0]},
        "EyeRightLash": {"scale": [1, 1, 1] if normal else [0, 0, 0]},
        "EyeLeftLash": {"scale": [1, 1, 1] if normal else [0, 0, 0]},
        "EyeStyleHappy": {"scale": [1, 1, 1] if mode == "happy" else [0, 0, 0]},
        "EyeStyleCry": {"scale": [1, 1, 1] if mode == "cry" else [0, 0, 0]},
        "ysmGlow_EyeRightStar": {"scale": [0, 0, 0]},
        "ysmGlow_EyeLeftStar": {"scale": [0, 0, 0]},
        "ysmGlow_EyeRightHeart": {"scale": [1, 1, 1] if mode == "heart" else [0, 0, 0]},
        "ysmGlow_EyeLeftHeart": {"scale": [1, 1, 1] if mode == "heart" else [0, 0, 0]},
    }


def _only_brows(mode: str) -> dict:
    return {
        "BrowRight": {"scale": [1, 1, 1] if mode == "normal" else [0, 0, 0]},
        "BrowLeft": {"scale": [1, 1, 1] if mode == "normal" else [0, 0, 0]},
        "BrowRightAngry": {"scale": [1, 1, 1] if mode == "angry" else [0, 0, 0]},
        "BrowLeftAngry": {"scale": [1, 1, 1] if mode == "angry" else [0, 0, 0]},
        "BrowRightSad": {"scale": [1, 1, 1] if mode == "sad" else [0, 0, 0]},
        "BrowLeftSad": {"scale": [1, 1, 1] if mode == "sad" else [0, 0, 0]},
    }


def _face(pose):
    """切换叉腰动作使用的半眯雌小鬼坏笑眼、腮红与小虎牙坏笑嘴，并隐藏其他嘴型喵。"""
    pose.update(_only_mouth("MouthTaunt"))
    pose.update(_only_eyes("normal"))
    pose["ExprBlush"]={"scale":[1,1,1]}
    pose["EyeRight"]={"scale":[1,0.56,1]}
    pose["EyeLeft"]={"scale":[1,0.56,1]}
    pose["EyeRightLash"]={"scale":[1,1,1],"position":[0,-0.30,0]}
    pose["EyeLeftLash"]={"scale":[1,1,1],"position":[0,-0.30,0]}
    return pose


def _smug(t=0):
    """严格对照参考图 1000102723.jpg 的叉腰站姿：向画面左侧顶胯、上身微右倾微转、头向画面左侧歪、双腿零穿模微拢且脚尖微外八、右手插前口袋缘左手收后腰喵。"""
    s=math.sin(t*TAU/4)
    return _face({
        "Waist":_r(4.0,-10.0,-4.5+0.5*s),
        "Body":_r(14.0,8.0,5.5+0.7*s),
        "HoodieHem":_r(-3.0,0,-1.5),
        "AllHead":_r(-15.5,4.0,-7.5+1.0*s),
        "RightLeg":_r(-10.0,-14.0,-1.2-0.2*s),
        "RightLowerLeg":_r(14.0,0,2.5),
        "RightFoot":_r(-4.0,0,-1.5),
        "LeftLeg":_r(-14.0,10.0,1.2+0.2*s),
        "LeftLowerLeg":_r(20.0,0,-3.5),
        "LeftFoot":_r(-6.0,0,2.0),
        "RightArm":_r(-8.0,-14.0,34.0),
        "RightForeArm":_r(-26.0,-16.0,-74.0),
        "RightHand":_r(0,0,6.0),
        "LeftArm":_r(12.0,12.0,-22.0),
        "LeftForeArm":_r(-18.0,14.0,58.0),
        "LeftHand":_r(0,0,-6.0),
        "EarRight":_r(0,0,-1.6*s),
        "EarLeft":_r(0,0,1.4*s),
        "DrawstringRight":_r(-.4-.3*s),
        "DrawstringLeft":_r(-.4+.3*s),
        "DrawstringRightLower":_r(-.6-.4*math.sin(t*TAU/4-.4)),
        "DrawstringLeftLower":_r(-.6+.4*math.sin(t*TAU/4-.4)),
    })


def _neko_sway(t=0):
    """猫猫摇（0.96s 轻快循环）：双爪举胸前交替轻晃、身体与胯部左右律动摇摆、膝盖踩点轻弹、猫耳跟着节拍晃动喵。"""
    p = t * TAU / 0.96
    s = math.sin(p)
    c = math.cos(p)
    b = abs(math.sin(p))
    return {
        "Waist": _r(2.0 + 3.0 * b, 4.5 * s, 5.5 * s),
        "Body": _r(-2.0 + 2.5 * b, 3.0 * s, 4.0 * s),
        "HoodieHem": _r(3.0 * b, 0, -2.5 * s),
        "AllHead": _r(5.0 - 4.0 * b, 5.5 * s, 7.5 * s),
        "RightArm": _r(-44.0 + 9.0 * s, 18.0 + 6.0 * c, 46.0 + 8.0 * s),
        "RightForeArm": _r(-58.0 - 12.0 * s, -22.0, -34.0 + 8.0 * c),
        "RightHand": _r(14.0 + 18.0 * s, 0, -10.0 * c),
        "LeftArm": _r(-44.0 - 9.0 * s, -18.0 + 6.0 * c, -46.0 + 8.0 * s),
        "LeftForeArm": _r(-58.0 + 12.0 * s, 22.0, 34.0 + 8.0 * c),
        "LeftHand": _r(14.0 - 18.0 * s, 0, 10.0 * c),
        "RightLeg": _r(-8.0 - 10.0 * b, 0, -4.5 * s + 3.0),
        "RightLowerLeg": _r(16.0 + 18.0 * b, 0, 0),
        "RightFoot": _r(-8.0 - 8.0 * b, 0, 3.5 * s - 2.0),
        "LeftLeg": _r(-8.0 - 10.0 * b, 0, -4.5 * s - 3.0),
        "LeftLowerLeg": _r(16.0 + 18.0 * b, 0, 0),
        "LeftFoot": _r(-8.0 - 8.0 * b, 0, 3.5 * s + 2.0),
        "EarRight": _r(2.0 * b, 0, -5.0 * math.sin(p - 0.35)),
        "EarLeft": _r(2.0 * b, 0, 5.0 * math.sin(p - 0.35)),
        "DrawstringRight": _r(-1.2 - 1.5 * b, 0, -3.5 * math.sin(p - 0.4)),
        "DrawstringLeft": _r(-1.2 - 1.5 * b, 0, -3.5 * math.sin(p - 0.4)),
        "DrawstringRightLower": _r(-1.5 - 1.5 * b, 0, -4.5 * math.sin(p - 0.7)),
        "DrawstringLeftLower": _r(-1.5 - 1.5 * b, 0, -4.5 * math.sin(p - 0.7)),
    }


def _drool_emote(t=0):
    """参考表情包2（流口水）：微微半眯呆萌眼、粉颊腮红、张嘴垂口水，轻轻歪头馋馋晃动喵。"""
    s = math.sin(t * TAU / 2.6)
    return {
        "Waist": _r(1.5, 0, 2.2 * s),
        "Body": _r(2.5, 0, 2.5 * s),
        "AllHead": _r(4.0 + 1.5 * s, 2.0 * s, 6.5 + 2.5 * s),
        "RightArm": _r(-12.0, 6.0, 8.0 + 2.0 * s),
        "RightForeArm": _r(-24.0, 0, -10.0),
        "LeftArm": _r(-12.0, -6.0, -8.0 + 2.0 * s),
        "LeftForeArm": _r(-24.0, 0, 10.0),
        **_only_eyes("normal"),
        **_only_mouth("MouthDrool"),
        "EyeRightLash": {"scale": [1, 1, 1], "position": [0, -0.16, 0]},
        "EyeLeftLash": {"scale": [1, 1, 1], "position": [0, -0.16, 0]},
        "EyeRight": {"scale": [1, 0.78, 1]},
        "EyeLeft": {"scale": [1, 0.78, 1]},
        "ExprBlush": {"scale": [1, 1, 1]},
        "EarRight": _r(4.0, 0, -4.0 - 2.0 * s),
        "EarLeft": _r(4.0, 0, 4.0 - 2.0 * s),
    }


def _heart_eyes_emote(t=0):
    """参考表情包3（心动爱心眼）：双瞳亮起自发光小爱心、开心张嘴、微倾身兴奋小跳晃手喵。"""
    p = t * TAU / 1.4
    s = math.sin(p)
    b = abs(math.sin(p))
    return {
        "Waist": _r(4.0 + 2.0 * b, 0, 3.0 * s),
        "Body": _r(5.0, 0, 3.0 * s),
        "AllHead": _r(-3.0 - 2.5 * b, 4.0 * s, 5.0 * s),
        "RightArm": _r(-48.0 - 6.0 * b, -12.0, 32.0 + 4.0 * s),
        "RightForeArm": _r(-60.0, 0.0, -18.0),
        "LeftArm": _r(-48.0 - 6.0 * b, 12.0, -32.0 + 4.0 * s),
        "LeftForeArm": _r(-60.0, 0.0, 18.0),
        **_only_eyes("heart"),
        **_only_mouth("MouthHappy"),
        "ExprBlush": {"scale": [1, 1, 1]},
        "EarRight": _r(-3.0 * b, 0, -5.0 * s),
        "EarLeft": _r(-3.0 * b, 0, 5.0 * s),
    }


def _hug_heart_emote(t=0):
    """参考表情包4（抱爱心）：双手捧起胸前立体大爱心轻跳、四周飘浮小爱心晃动、害羞微笑喵。"""
    p = t * TAU / 2.0
    s = math.sin(p)
    pulse = 1.22 + 0.06 * abs(math.sin(p * 2.0))
    return {
        "Waist": _r(1.5, 0, 2.5 * s),
        "Body": _r(2.0, 0, 2.0 * s),
        "AllHead": _r(3.0 + 1.5 * s, 3.0 * s, 4.5 * s),
        "RightArm": _r(-42.0 - 3.0 * s, -14.0, 16.0),
        "RightForeArm": _r(-44.0, -14.0, -34.0),
        "RightHand": _r(4.0, -6.0, -6.0),
        "LeftArm": _r(-42.0 - 3.0 * s, 14.0, -16.0),
        "LeftForeArm": _r(-44.0, 14.0, 34.0),
        "LeftHand": _r(4.0, 6.0, 6.0),
        "PropHeart": {"scale": [round(pulse, 4)] * 3, "position": [0, round(0.45 + 0.12 * s, 4), round(-2.05 - 0.18 * s, 4)]},
        "PropMiniHearts": {"scale": [1, 1, 1], "position": [0, round(0.28 * math.sin(p + 0.6), 4), 0]},
        "RightHandLocator": {"scale": [0, 0, 0]},
        "LeftHandLocator": {"scale": [0, 0, 0]},
        **_only_eyes("normal"),
        **_only_mouth("MouthHappy"),
        "ExprBlush": {"scale": [1, 1, 1]},
        "EarRight": _r(0, 0, -3.5 * s),
        "EarLeft": _r(0, 0, 3.5 * s),
    }




def _throw_stone_emote(t=0, scene=None):
    """参考投石子表情包：蓄力后转身甩臂朝角色正前方（-Z）抛出立体像素石子并带抛物线自旋，蓄力阶段通过正向运动学精准锁定在右手掌心喵。"""
    def _lerp(a, b, u):
        return a + (b - a) * u

    def _sstep(u):
        u = max(0.0, min(1.0, u))
        return u * u * (3.0 - 2.0 * u)

    def _body_pose(tt):
        if tt < 0.36:
            k = _sstep(tt / 0.36)
            w_rot = [_lerp(0.0, -4.0, k), _lerp(0.0, 22.0, k), _lerp(0.0, 3.0, k)]
            b_rot = [_lerp(0.0, -5.0, k), _lerp(0.0, 20.0, k), _lerp(0.0, 4.0, k)]
            h_rot = [_lerp(0.0, 4.0, k), _lerp(0.0, -34.0, k), _lerp(0.0, -5.0, k)]
            # 侧后方自然举臂蓄力（不举过头顶遮帽耳，更像蓄力抛石）喵
            ra_rot = [_lerp(-20.0, -96.0, k), _lerp(0.0, 38.0, k), _lerp(12.0, 46.0, k)]
            rfa_rot = [_lerp(-24.0, -56.0, k), 0.0, _lerp(-8.0, -14.0, k)]
            la_rot = [_lerp(-12.0, -56.0, k), _lerp(0.0, 14.0, k), _lerp(-10.0, -18.0, k)]
            lfa_rot = [_lerp(-16.0, -32.0, k), 0.0, _lerp(6.0, 12.0, k)]
            rl_rot = [_lerp(0.0, -8.0, k), _lerp(0.0, -6.0, k), 0.0]
            rll_rot = [_lerp(0.0, 12.0, k), 0.0, 0.0]
            ll_rot = [_lerp(0.0, 8.0, k), _lerp(0.0, 6.0, k), 0.0]
            lll_rot = [_lerp(0.0, 10.0, k), 0.0, 0.0]
        elif tt < 0.56:
            k = _sstep((tt - 0.36) / 0.20)
            w_rot = [_lerp(-4.0, 7.0, k), _lerp(22.0, -18.0, k), _lerp(3.0, -4.0, k)]
            b_rot = [_lerp(-5.0, 11.0, k), _lerp(20.0, -16.0, k), _lerp(4.0, -5.0, k)]
            h_rot = [_lerp(4.0, -6.0, k), _lerp(-34.0, 26.0, k), _lerp(-5.0, 8.0, k)]
            ra_rot = [_lerp(-96.0, -78.0, k), _lerp(38.0, -42.0, k), _lerp(46.0, -18.0, k)]
            rfa_rot = [_lerp(-56.0, -26.0, k), _lerp(0.0, -18.0, k), _lerp(-14.0, -24.0, k)]
            la_rot = [_lerp(-56.0, 26.0, k), _lerp(14.0, 8.0, k), _lerp(-18.0, -26.0, k)]
            lfa_rot = [_lerp(-32.0, -18.0, k), 0.0, _lerp(12.0, 10.0, k)]
            rl_rot = [_lerp(-8.0, -14.0, k), _lerp(-6.0, -8.0, k), 0.0]
            rll_rot = [_lerp(12.0, 18.0, k), 0.0, 0.0]
            ll_rot = [_lerp(8.0, 12.0, k), _lerp(6.0, 8.0, k), 0.0]
            lll_rot = [_lerp(10.0, 14.0, k), 0.0, 0.0]
        elif tt < 1.15:
            sway = math.sin((tt - 0.56) * TAU / 1.2)
            w_rot = [7.0, -18.0, -4.0 + 1.0 * sway]
            b_rot = [11.0, -16.0, -5.0 + 1.2 * sway]
            h_rot = [-6.0 + 1.5 * sway, 26.0, 8.0 + 1.5 * sway]
            ra_rot = [-78.0, -42.0, -18.0]
            rfa_rot = [-26.0, -18.0, -24.0]
            la_rot = [26.0, 8.0, -26.0]
            lfa_rot = [-18.0, 0.0, 10.0]
            rl_rot = [-14.0, -8.0, 0.0]
            rll_rot = [18.0, 0.0, 0.0]
            ll_rot = [12.0, 8.0, 0.0]
            lll_rot = [14.0, 0.0, 0.0]
        else:
            k = _sstep((tt - 1.15) / 0.65)
            w_rot = [_lerp(7.0, 0.0, k), _lerp(-18.0, 0.0, k), _lerp(-4.0, 0.0, k)]
            b_rot = [_lerp(11.0, 0.0, k), _lerp(-16.0, 0.0, k), _lerp(-5.0, 0.0, k)]
            h_rot = [_lerp(-6.0, 0.0, k), _lerp(26.0, 0.0, k), _lerp(8.0, 0.0, k)]
            ra_rot = [_lerp(-78.0, -20.0, k), _lerp(-42.0, 0.0, k), _lerp(-18.0, 12.0, k)]
            rfa_rot = [_lerp(-26.0, -24.0, k), _lerp(-18.0, 0.0, k), _lerp(-24.0, -8.0, k)]
            la_rot = [_lerp(26.0, -12.0, k), _lerp(8.0, 0.0, k), _lerp(-26.0, -10.0, k)]
            lfa_rot = [_lerp(-18.0, -16.0, k), 0.0, _lerp(10.0, 6.0, k)]
            rl_rot = [_lerp(-14.0, 0.0, k), _lerp(-8.0, 0.0, k), 0.0]
            rll_rot = [_lerp(18.0, 0.0, k), 0.0, 0.0]
            ll_rot = [_lerp(12.0, 0.0, k), _lerp(8.0, 0.0, k), 0.0]
            lll_rot = [_lerp(14.0, 0.0, k), 0.0, 0.0]
        return {
            "Waist": _r(*w_rot), "Body": _r(*b_rot), "AllHead": _r(*h_rot),
            "RightArm": _r(*ra_rot), "RightForeArm": _r(*rfa_rot),
            "LeftArm": _r(*la_rot), "LeftForeArm": _r(*lfa_rot),
            "RightLeg": _r(*rl_rot), "RightLowerLeg": _r(*rll_rot),
            "LeftLeg": _r(*ll_rot), "LeftLowerLeg": _r(*lll_rot),
        }

    def _hand_bedrock_pos(tt):
        if scene is None:
            return [-4.5, 13.5, -1.0]
        pose_t = _body_pose(tt)
        tf = scene.compute_bone_transforms(pose_t)
        mat, piv, _ = tf["RightHand"]
        # compute_bone_transforms 返回的 piv 已是形变后的世界枢轴；只需叠加手掌局部偏移即可精准锁在掌心喵
        w = piv + mat[:3, :3] @ np.array([0.0, -0.95, -0.35])
        return [float(-w[0]), float(w[1]), float(w[2])]

    pose = _body_pose(t)
    t_rel = 0.44
    if t <= t_rel:
        p_pos = _hand_bedrock_pos(t)
        p_rot = [round(35.0 * (t / t_rel), 2), round(40.0 * (t / t_rel), 2), round(-18.0 * (t / t_rel), 2)]
        p_scl = _lerp(0.85, 1.0, min(1.0, t / 0.10))
    elif t < 1.28:
        rel_pos = _hand_bedrock_pos(t_rel)
        u = (t - t_rel) / (1.28 - t_rel)
        # 从出手瞬间掌心精确位置沿角色正前方 (-Z) 抛出 36 单位的清晰抛物线，带高速 3D 翻滚自旋喵
        p_pos = [
            _lerp(rel_pos[0], 0.0, u),
            max(2.2, rel_pos[1] + 5.8 * u - 16.0 * u * u),
            rel_pos[2] - 36.0 * u,
        ]
        p_rot = [round(35.0 + 700.0 * u, 2), round(40.0 + 410.0 * u, 2), round(-18.0 + 270.0 * u, 2)]
        p_scl = 1.0 if u < 0.86 else max(0.0, 1.0 - (u - 0.86) / 0.14)
    else:
        p_pos = _hand_bedrock_pos(t)
        p_rot = [0.0, 0.0, 0.0]
        p_scl = 0.0 if t < 1.62 else _sstep((t - 1.62) / 0.18) * 0.85

    pose.update({
        "PropPebble": {
            "position": [round(p_pos[0], 4), round(p_pos[1] - 12.0, 4), round(p_pos[2], 4)],
            "rotation": [round(v, 2) for v in p_rot],
            "scale": [round(p_scl, 4)] * 3,
        },
        "RightHandLocator": {"scale": [0, 0, 0]},
        "LeftHandLocator": {"scale": [0, 0, 0]},
        **_only_brows("angry"),
        **_only_eyes("normal"),
        **_only_mouth("MouthTaunt"),
        "EyeRightLash": {"scale": [1, 1, 1], "position": [0, -0.10, 0]},
        "EyeLeftLash": {"scale": [1, 1, 1], "position": [0, -0.10, 0]},
        "EyeRight": {"scale": [1, 0.86, 1]},
        "EyeLeft": {"scale": [1, 0.86, 1]},
        "ExprBlush": {"scale": [1, 1, 1]},
        "EarRight": _r(-4.0, 0.0, -5.0),
        "EarLeft": _r(-4.0, 0.0, 5.0),
    })
    return pose


def _cry_emote(t=0):
    """参考图一（哭哭）：柔和委屈抽泣与轻轻抹眼泪动作（无高频抖动），切换波浪泪眼且关闭眨眼、八字委屈眉、脸红与哭哭嘴喵。"""
    p = t * TAU / 2.4
    sob = math.sin(p)
    sniff = math.sin(p * 2.0)
    wipe_r = math.sin(p)
    wipe_l = math.sin(p + math.pi)
    return {
        "Waist": _r(3.5 + 1.2 * sniff, 0.0, 2.2 * sob),
        "Body": _r(6.0 + 1.5 * sniff, 0.0, 2.0 * sob),
        "AllHead": _r(8.5 + 2.5 * sniff, 3.0 * sob, 4.5 * sob),
        # 双手害羞委屈地轻轻握在胸前/下巴下方小幅轻晃，100% 完整露出水汪汪哭哭眼喵
        "RightArm": _r(-36.0 - 3.0 * wipe_r, -14.0, 14.0),
        "RightForeArm": _r(-52.0 - 4.0 * wipe_r, -10.0, -22.0),
        "RightHand": _r(6.0, 0.0, -6.0),
        "LeftArm": _r(-36.0 - 3.0 * wipe_l, 14.0, -14.0),
        "LeftForeArm": _r(-52.0 - 4.0 * wipe_l, 10.0, 22.0),
        "LeftHand": _r(6.0, 0.0, 6.0),
        # 猫耳委屈下垂轻晃喵
        "EarRight": _r(10.0 + 2.0 * sniff, 0.0, -12.0 - 3.0 * sob),
        "EarLeft": _r(10.0 + 2.0 * sniff, 0.0, 12.0 - 3.0 * sob),
        # 隐藏默认眼并开启哭哭眼（自动不眨眼）+ 委屈八字眉 + 脸红 + 委屈撇嘴喵
        **_only_eyes("cry"),
        **_only_brows("sad"),
        **_only_mouth("MouthPout"),
        "ExprBlush": {"scale": [1, 1, 1]},
    }


def _shy_blush(t=0):
    """害羞捂脸：微微低头侧脸、双手轻抬贴近脸颊、猫耳害羞微抖喵。"""
    s=math.sin(t*TAU/3.0)
    return {
        "Waist":_r(0,0,-2.5+0.8*s),
        "Body":_r(6,4*s,2.0),
        "AllHead":_r(10,8+2*s,-7+1.5*s),
        "BrowRight":_r(0,0,-8),
        "BrowLeft":_r(0,0,8),
        "CheekRight":_p(z=-0.08),
        "CheekLeft":_p(z=-0.08),
        "RightArm":_r(-72,-18,16),
        "RightForeArm":_r(-56,-12,-28),
        "LeftArm":_r(-72,18,-16),
        "LeftForeArm":_r(-56,12,28),
        "RightLeg":_r(0,4,-2),
        "LeftLeg":_r(-4,-6,2),
        "EarRight":_r(6,0,-8-2*s),
        "EarLeft":_r(6,0,8+2*s),
    }


def _cute_wink(t=0):
    """卖萌眨眼：单眼俏皮 Wink、歪头托腮、猫耳一高一低喵。"""
    s=math.sin(t*TAU/2.8)
    return {
        "Waist":_r(0,0,3.0),
        "Body":_r(-2,-4,2.5*s),
        "AllHead":_r(-5,-6,-10+2*s),
        "EyeRight":{"scale":[1,0,1]},
        "EyeRightLash":_p(y=-0.46),
        "BrowRight":_p(y=-0.16),
        "BrowLeft":_p(y=0.14),
        "CheekRight":_p(z=-0.06),
        "CheekLeft":_p(z=-0.06),
        "RightArm":_r(-64,-12,18),
        "RightForeArm":_r(-62,-16,-24),
        "LeftArm":_r(-12,8,-18+3*s),
        "LeftForeArm":_r(-24,0,16),
        "RightLeg":_r(-6,0,3),
        "RightLowerLeg":_r(12,0,0),
        "EarRight":_r(0,0,-6-2*s),
        "EarLeft":_r(-4,0,4+2*s),
    }


def _pouting(t=0):
    """委屈巴巴：八字眉、猫耳耷拉下垂、轻轻缩肩晃动喵。"""
    s=math.sin(t*TAU/2.6)
    return {
        "Waist":_r(0,0,1.2*s),
        "Body":_r(8,0,1.5*s),
        "AllHead":_r(12,-3*s,5*s),
        "BrowRight":{"rotation":[0,0,-12],"position":[0,-0.12,0]},
        "BrowLeft":{"rotation":[0,0,12],"position":[0,-0.12,0]},
        "RightArm":_r(-22,-14,8),
        "RightForeArm":_r(-36,-10,-16),
        "LeftArm":_r(-22,14,-8),
        "LeftForeArm":_r(-36,10,16),
        "EarRight":_r(12,0,-16-2*s),
        "EarLeft":_r(12,0,16+2*s),
    }


def _as_pose(raw):
    """将关键帧字典转为上游渲染器接受的向量，保留缩放并用于真实网格测量喵。"""
    return {b:{"rotation":np.array(v.get("rotation",[0,0,0]),dtype=float),"position":np.array(v.get("position",[0,0,0]),dtype=float),"scale":np.array(v.get("scale",[1,1,1]),dtype=float)} for b,v in raw.items()}


def _bake(scene,fn,length,loop=True,ground=False,fps=12):
    """采样原创运动并输出线性关键帧，接地时从真实变换后网格求最低点而非猜常数喵。"""
    frames=[]
    if ground and length<=1.25:
        fps=max(fps,48)
    count=max(2,round(length*fps))
    for i in range(count+1):
        t=length*i/count
        pose=fn(t)
        for side in ("Right","Left"):
            if side+"ForeArm" in pose:
                # 关节布料取肘旋转的一半，跨接两段刚性袖筒，避免弯肘露洞喵。
                rotation=pose[side+"ForeArm"].get("rotation",[0,0,0])
                pose[side+"ElbowFabric"]=_r(*(float(v)*.5 for v in rotation))
            for moving,joint in (("LowerLeg","KneeFabric"),("Foot","AnkleFabric")):
                if side+moving in pose:
                    rotation=pose[side+moving].get("rotation",[0,0,0])
                    pose[side+joint]=_r(*(float(value)*.5 for value in rotation))
        if ground:
            low,_=scene.bounds(_as_pose(pose))
            pose.setdefault("All",{}).setdefault("position",[0,0,0])[1]-=float(low[1])
        frames.append((str(round(t,5)),pose))
    names=sorted({b for _,p in frames for b in p})
    bones={}
    for name in names:
        bones[name]={}
        for channel in sorted({c for _,p in frames for c in p.get(name,{})}):
            track={t:[round(float(x),5) for x in p.get(name,{}).get(channel,[0,0,0])] for t,p in frames}
            unique={tuple(v) for v in track.values()}
            bones[name][channel]=next(iter(track.values())) if len(unique)==1 else track
    return {"loop":loop,"animation_length":length,"bones":bones}


def _write(path,data):
    """输入 JSON 对象，输出 UTF-8 无 BOM 且可重复生成的模型资源喵。"""
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(data,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")


def _ground_clip(scene,clip,name):
    """输入重定向后的剪辑，采样真实网格最低点并平移 All，使着地状态脚底贴地喵。"""
    length=float(clip.get("animation_length") or 0.0)
    if length<=1e-6:
        samples=[0.0]
    else:
        count=max(24,math.ceil(length*24))
        samples=[length*i/count for i in range(count+1)]
    holder={"animations":{name:clip}}
    lowest=float("inf")
    for t in samples:
        pose=evaluate_animation(holder,name,t)
        low,_=scene.bounds(_as_pose(pose))
        lowest=min(lowest,float(low[1]))
    if not math.isfinite(lowest):
        raise ValueError(f"{name} 无法求出有效最低点喵")
    shift_root_y(clip,-lowest)


def _ground_clip_clamped(scene,clip,name,fps=48):
    """输入重定向后的官方剪辑，只把穿地的帧抬回地面并保留原有腾空动作喵。"""
    length=float(clip.get("animation_length") or 0.0)
    count=max(1,math.ceil(length*fps)) if length>1e-6 else 1
    times=[round(length*i/count,5) for i in range(count+1)] if length>1e-6 else [0.0]
    holder={"animations":{name:clip}}
    keys={}
    for t in times:
        pose=evaluate_animation(holder,name,t)
        low,_=scene.bounds(_as_pose(pose))
        # 采样之间线性插值会有微小下沉，穿地帧多抬 0.002 单位余量喵。
        lift=(-float(low[1])+0.002) if low[1]<0 else 0.0
        base=pose.get("All",{}).get("position",np.zeros(3))
        keys[str(t)]=[round(float(base[0]),5),round(float(base[1])+lift,5),round(float(base[2]),5)]
    clip.setdefault("bones",{}).setdefault("All",{})["position"]=keys


def _center_gui(scene,clip):
    """输入 gui 剪辑，按 gemini 真实包围盒计算缩放 2 倍后的居中位移喵。"""
    low,high=scene.bounds(_as_pose({"Waist":{"scale":[2,2,2]}}))
    center=(low+high)*0.5
    set_centered_gui(clip,(-center).tolist(),2.0)


def _lang_entries(language: str) -> dict:
    """输入语言代码，输出 gemini 作者、轮盘动作与头饰设置的本地化键值喵。"""
    if language=="zh_cn":
        return {
            "metadata.name":"gemini",
            "metadata.tips":"1.6 blocks · 黑色猫耳连帽衫\n轮盘设置可切换蓝紫星（默认）/ 彩色星发饰样式与显示\n轮盘配置支持表情配件、眉眼与嘴型自由组合；内含叉腰、猫猫摇、流口水、心动爱心眼、给心心、投石子与哭哭",
            "metadata.authors.0.name":"gpt-6-astra",
            "metadata.authors.0.role":"主建模",
            "metadata.authors.0.comment":"按三视图与表情参考制作 gemini，并适配官方默认动作",
            "metadata.authors.1.name":"gemini-4-neon",
            "metadata.authors.1.role":"优化制作",
            "metadata.authors.1.comment":"重塑方块人像素萌颜、蓝白条纹骨盆与低面数结构，并修复闭眼及坐骑穿模",
            "metadata.authors.2.name":"deepseek-v4.1-flash",
            "metadata.authors.2.role":"动画协作",
            "metadata.authors.2.comment":"协助默认动作接入、弓箭持物微调、轮盘设置与收尾校验",
            **{f"properties.extra_animation.{key}":value for key,value in ROULETTE_LABELS_ZH.items()},
            "properties.extra_animation_buttons.gemini_settings.config_forms.0.title":"显示星形发饰",
            "properties.extra_animation_buttons.gemini_settings.config_forms.0.description":"显示或隐藏头顶的像素星形头饰",
            "properties.extra_animation_buttons.gemini_settings.config_forms.1.title":"星形发饰样式",
            "properties.extra_animation_buttons.gemini_settings.config_forms.1.description":"在蓝紫星（默认）与彩色星之间切换",
            "properties.extra_animation_buttons.gemini_settings.config_forms.1.labels.蓝紫星":"蓝紫星（默认）",
            "properties.extra_animation_buttons.gemini_settings.config_forms.1.labels.彩色星":"彩色星",
            "files.player.texture.pixel":"gemini",
        }
    return {
        "metadata.name":"gemini",
        "metadata.tips":"1.6 blocks · Black cat-ear hoodie\nRoulette settings switch pixel rainbow star / base blue-violet star and visibility\nYSM official default base and roulette actions + custom hands-on-hips action",
        "metadata.authors.0.name":"gpt-6-astra",
        "metadata.authors.0.role":"Model / Texture / Rig / Animation",
        "metadata.authors.0.comment":"Built gemini from the reference views and adapted the official default animations",
        "metadata.authors.1.name":"gemini-4-neon",
        "metadata.authors.1.role":"Model Optimization / Blocky Anime Face / Clipping Fixes",
        "metadata.authors.1.comment":"Rebuilt the blocky anime face, blue-and-white striped pelvis, reduced cube count, and fixed blinking and seated clipping",
        "metadata.authors.2.name":"deepseek-v4.1-flash",
        "metadata.authors.2.role":"Animation / Collaboration",
        "metadata.authors.2.comment":"Helped integrate the default actions, bow arm tuning, roulette setting, and final checks",
        **{f"properties.extra_animation.{key}":value for key,value in ROULETTE_LABELS_EN.items()},
        "properties.extra_animation_buttons.gemini_settings.config_forms.0.title":"Show star headdress",
        "properties.extra_animation_buttons.gemini_settings.config_forms.0.description":"Show or hide the pixel star ornament on the hood",
        "properties.extra_animation_buttons.gemini_settings.config_forms.1.title":"Star headdress style",
        "properties.extra_animation_buttons.gemini_settings.config_forms.1.description":"Switch between the default blue-violet star and the colorful star",
        "properties.extra_animation_buttons.gemini_settings.config_forms.1.labels.蓝紫星":"Blue-violet star (Default)",
        "properties.extra_animation_buttons.gemini_settings.config_forms.1.labels.彩色星":"Colorful star",
        "files.player.texture.pixel":"gemini",
    }


def _migrate_arm_closed_eyes(arms: dict) -> None:
    """保留手工调优的弓箭与持物双臂动画，仅将旧版闭眼 Z 轴前推迁移为正规上睫毛 Y 轴下压喵。"""
    from default_animations import EYE_LASH_DROP, _map_channel, _as_vec3, _numeric, _clean_number
    def z_to_y(val):
        z = _numeric(_as_vec3(val)[2])
        if z is not None:
            ratio = max(0.0, min(1.0, -z / 0.42))
            return [0, _clean_number(EYE_LASH_DROP * ratio), 0]
        return [0, EYE_LASH_DROP, 0]
    for clip in arms.get("animations", {}).values():
        bones = clip.get("bones", {})
        for side in ("Right", "Left"):
            old_key = f"Eye{side}Closed"
            lash_key = f"Eye{side}Lash"
            if old_key in bones:
                pos = bones.pop(old_key).get("position")
                if pos is not None:
                    bones.setdefault(lash_key, {})["position"] = _map_channel(pos, z_to_y)
            # 拉弓/持物瞄准时保持正常瞳孔大小，不做缩小缩放喵。
            bones.pop(f"Eye{side}Iris", None)
            et = bones.get(f"Eye{side}")
            if isinstance(et, dict) and isinstance(et.get("scale"), dict):
                et["scale"] = {tk: ({"post":[0,0,0],"lerp_mode":"linear"} if isinstance((e.get("post") if isinstance(e,dict) else e),list) and len(e.get("post") if isinstance(e,dict) else e)==3 and (e.get("post") if isinstance(e,dict) else e)[1]==0 else ({"post":list(e.get("post") if isinstance(e,dict) else e),"lerp_mode":"linear"} if isinstance((e.get("post") if isinstance(e,dict) else e),list) else e)) for tk, e in et["scale"].items()}


def _polish_seated_and_crouch_clips(animations: dict) -> None:
    def _s(b, k, r): b[k] = {"rotation": r, "position": [0, 0, 0]}
    if "ride" in animations:
        b = animations["ride"].setdefault("bones", {})
        b.setdefault("Waist", {})["position"] = [0, 0.6, 0]
        for k, r in [("RightLeg",[-64,38,42]),("LeftLeg",[-64,-38,-42]),("RightLowerLeg",[54,0,-14]),("LeftLowerLeg",[54,0,14]),("HoodieHem",[-12,0,0])]: _s(b,k,r)
    if "ride_pig" in animations:
        b = animations["ride_pig"].setdefault("bones", {})
        b.setdefault("All", {})["position"] = [0, -0.4, 0.8]
        b.setdefault("Waist", {})["position"] = [0, 0, 0]
        for k, r in [("RightLeg",[-66,38,42]),("LeftLeg",[-66,-38,-42]),("RightLowerLeg",[56,0,-14]),("LeftLowerLeg",[56,0,14]),("HoodieHem",[-12,0,0])]: _s(b,k,r)
    if "boat" in animations:
        b = animations["boat"].setdefault("bones", {})
        b.setdefault("Waist", {})["position"] = [0, -1.45, 3.6]
        b["Body"] = {"rotation": [16, 0, 0], "position": [0, 0, 0]}
        b["Head"] = {"rotation": [-14, 0, 0], "position": [0, 0, 0]}
        for k, r in [("RightLeg",[-90,12,0]),("LeftLeg",[-90,-12,0]),("RightLowerLeg",[12,0,0]),("LeftLowerLeg",[12,0,0]),("RightFoot",[-12,0,0]),("LeftFoot",[-12,0,0]),("RightArm",[-50,32,58]),("LeftArm",[-50,-32,-58]),("RightForeArm",[-22,0,0]),("LeftForeArm",[-22,0,0]),("HoodieHem",[-16,0,0])]: _s(b,k,r)
    if "sit" in animations:
        b = animations["sit"].setdefault("bones", {})
        b["All"] = {"position": [0, -0.7, 3.2]}
        b["Waist"] = {"position": [0, 0, 0], "rotation": [4, 0, 0]}
        for k, r in [("HoodieHem",[-18,0,0]),("RightLeg",[-150,12,0]),("LeftLeg",[-150,-12,0]),("RightLowerLeg",[150,0,0]),("LeftLowerLeg",[150,0,0]),("RightFoot",[-22,0,0]),("LeftFoot",[-22,0,0]),("RightArm",[-44,0,-4]),("LeftArm",[-44,0,4]),("RightForeArm",[-40,0,0]),("LeftForeArm",[-40,0,0])]: _s(b,k,r)
    for name in ("sneak", "sneaking"):
        if name in animations:
            b = animations[name].setdefault("bones", {})
            if "Waist" in b and isinstance(b["Waist"].get("position"), list):
                b["Waist"]["position"] = [0, 0.7, 0]
            b["HoodieHem"] = {"rotation": [8, 0, 0], "position": [0, 0, 0]}
    if "sleep" in animations:
        # 修正原版歪腿举手的怪异睡姿：改为安稳自然的平躺放松睡姿，双腿轻弯并拢、双臂自然搭放、闭眼轻歪头喵。
        animations["sleep"]["bones"] = {
            "Waist": {"rotation": [0, 0, 0], "position": [0, 0, 0]},
            "Body": {"rotation": [0, 0, 0]},
            "HoodieHem": {"rotation": [-5, 0, 0]},
            "AllHead": {"rotation": [0, 0, 0]},
            "Head": {"rotation": [4, 10, 8]},
            "EyeRight": {"scale": 0},
            "EyeLeft": {"scale": 0},
            "EyeRightLash": {"position": [0, -0.48, 0]},
            "EyeLeftLash": {"position": [0, -0.48, 0]},
            "BrowRight": {"position": [0, -0.28, 0]},
            "BrowLeft": {"position": [0, -0.28, 0]},
            "LeftArm": {"rotation": [-18, 0, 14]},
            "LeftForeArm": {"rotation": [-22, 12, 0]},
            "RightArm": {"rotation": [-22, 0, -14]},
            "RightForeArm": {"rotation": [-26, -12, 0]},
            "LeftLeg": {"rotation": [-8, 0, -3], "position": [0, 0, 0]},
            "LeftLowerLeg": {"rotation": [12, 0, 0]},
            "LeftFoot": {"rotation": [10, 0, 0]},
            "RightLeg": {"rotation": [-12, 0, 3], "position": [0, 0, 0]},
            "RightLowerLeg": {"rotation": [16, 0, 0]},
            "RightFoot": {"rotation": [12, 0, 0]},
        }

    if "run" in animations:
        b = animations["run"].get("bones", {})
        for leg_bone in ("RightLowerLeg", "LeftLowerLeg"):
            rot = b.get(leg_bone, {}).get("rotation")
            if isinstance(rot, dict):
                for v in rot.values():
                    if isinstance(v, list) and len(v) == 3 and isinstance(v[0], (int, float)) and v[0] > 95.0:
                        v[0] = round(95.0 + (v[0] - 95.0) * 0.15, 2)
                    elif isinstance(v, dict):
                        for sub in ("pre", "post"):
                            arr = v.get(sub)
                            if isinstance(arr, list) and len(arr) == 3 and isinstance(arr[0], (int, float)) and arr[0] > 95.0:
                                arr[0] = round(95.0 + (arr[0] - 95.0) * 0.15, 2)


def _apply_first_person_animations(fp: dict) -> None:
    """按官方默认 fp.arm 模板保持第一人称手臂静止，不叠加呼吸或摆臂以免手臂乱晃喵。"""
    for index in range(8):
        clip = fp["animations"].setdefault(f"parallel{index}", {"loop": True})
        clip["loop"] = True
        clip.pop("bones", None)



def _scale_rot_scalar(val, factor=0.5):
    if isinstance(val, (int, float)):
        return round(float(val) * factor, 4)
    if isinstance(val, str):
        s = val.strip().rstrip(";")
        return f"({s})*{factor}"
    return val


def _scale_rot_channel(ch, factor=0.5):
    if isinstance(ch, list):
        return [_scale_rot_scalar(x, factor) for x in ch]
    if isinstance(ch, (int, float, str)):
        return _scale_rot_scalar(ch, factor)
    if isinstance(ch, dict):
        out = {}
        for k, v in ch.items():
            if isinstance(v, dict):
                kf = dict(v)
                if "post" in kf:
                    kf["post"] = _scale_rot_channel(kf["post"], factor)
                if "pre" in kf:
                    kf["pre"] = _scale_rot_channel(kf["pre"], factor)
                out[k] = kf
            else:
                out[k] = _scale_rot_channel(v, factor)
        return out
    return ch


def _inject_half_angle_joints(animations):
    """为所有重定向动作自动注入 KneeFabric 半角旋转（0.5 * LowerLeg），确保坐姿/跑步/潜行屈膝完美平顺填满转角喵。"""
    for clip in animations.values():
        bones = clip.get("bones")
        if not isinstance(bones, dict):
            continue
        for side in ("Right", "Left"):
            src = bones.get(side + "LowerLeg")
            dst_name = side + "KneeFabric"
            if isinstance(src, dict) and "rotation" in src and dst_name not in bones:
                bones[dst_name] = {"rotation": _scale_rot_channel(src["rotation"], 0.5)}


def build() -> None:
    """输入 gemini 几何与官方默认模板，输出重定向基础动作、专属轮盘动作及完整清单喵。"""
    scene=PoseGeometry(BedrockScene(PACK/"models/main.json",PACK/"textures/pixel.png"))
    geometry=json.loads((PACK/"models/main.json").read_text(encoding="utf-8"))
    target_bones={bone["name"] for bone in geometry["minecraft:geometry"][0]["bones"]}
    default_main,default_arm,default_fp=load_default_templates()
    main=retarget_animation_set(default_main,target_bones)
    close_loop_seams(main["animations"])
    _polish_seated_and_crouch_clips(main["animations"])
    apply_runtime_overrides(main["animations"])
    _center_gui(scene,main["animations"]["gui"])
    for clip_name in sorted(GROUNDED_MAIN_CLIPS):
        if clip_name in main["animations"]:
            _ground_clip(scene,main["animations"][clip_name],clip_name)
    tuned_arm_path = WORK / "templates/gemini-arm-tuned.animation.json"
    if not tuned_arm_path.is_file():
        raise FileNotFoundError(f"缺少调优持物手臂模板：{tuned_arm_path}，拒绝静默回退到未调优模板喵")
    arms = json.loads(tuned_arm_path.read_text(encoding="utf-8"))
    _migrate_arm_closed_eyes(arms)
    close_loop_seams(arms["animations"])
    fp=retarget_animation_set(default_fp,target_bones)
    close_loop_seams(fp["animations"])
    _apply_first_person_animations(fp)
    # 轮盘只保留 gemini 专属叉腰 extra0，其余 extra1..extra7 使用官方默认模型轮盘动作重定向并接地喵。
    default_extra=load_extra_template()
    official_extra=retarget_animation_set(default_extra,target_bones)
    close_loop_seams(official_extra["animations"])
    _fk_scene=BedrockScene(PACK/"models/main.json",PACK/"textures/pixel.png")
    extras={"extra0":_bake(scene,lambda t:_smug(t),4,True,True),"extra1":_bake(scene,lambda t:_throw_stone_emote(t,_fk_scene),1.8,True,True),"extra8":_bake(scene,lambda t:_neko_sway(t),0.96,True,True),"extra10":_bake(scene,lambda t:_drool_emote(t),2.6,True,True),"extra11":_bake(scene,lambda t:_heart_eyes_emote(t),1.4,True,True),"extra12":_bake(scene,lambda t:_hug_heart_emote(t),2.0,True,True),"extra14":_bake(scene,lambda t:_cry_emote(t),2.4,True,True)}
    for dst_name, src_name in OFFICIAL_EXTRA_SRC_MAP.items():
        clip=official_extra["animations"][src_name]
        _ground_clip_clamped(scene,clip,src_name)
        extras[dst_name]=clip
    extra_file={"format_version":"1.8.0","animations":extras}
    for payload in (main, extra_file, arms):
        _inject_half_angle_joints(payload["animations"])
    for filename,payload in (("main",main),("extra",extra_file),("arm",arms),("fp.arm",fp)):
        _write(PACK/f"animations/{filename}.animation.json",payload)
    settings_button={
        "id":SETTINGS_ID,
        "name":"设置",
        "config_forms":[
            {
                "type":"checkbox",
                "title":"显示星形发饰",
                "description":"显示或隐藏头顶的像素星形头饰",
                "value":"v.roaming.gemini_star_headdress",
            },
            {
                "type":"radio",
                "title":"星形发饰样式",
                "description":"在蓝紫星（默认）与彩色星之间切换",
                "value":"v.roaming.gemini_star_style",
                "labels":{
                    "蓝紫星":"v.roaming.gemini_star_style=0;",
                    "彩色星":"v.roaming.gemini_star_style=1;",
                },
            },
            {
                "type":"radio",
                "title":"表情配件",
                "description":"切换脸红、愤怒、尴尬、流汗、脸黑等表情配件",
                "value":"v.roaming.gemini_expr_acc",
                "labels":{
                    "无":"v.roaming.gemini_expr_acc=0;",
                    "脸红":"v.roaming.gemini_expr_acc=1;",
                    "愤怒":"v.roaming.gemini_expr_acc=2;",
                    "尴尬":"v.roaming.gemini_expr_acc=3;",
                    "流汗":"v.roaming.gemini_expr_acc=4;",
                    "脸黑":"v.roaming.gemini_expr_acc=5;",
                },
            },
            {
                "type":"radio",
                "title":"眉毛样式",
                "description":"切换默认、傲娇斜眉与委屈八字眉",
                "value":"v.roaming.gemini_brow",
                "labels":{
                    "默认":"v.roaming.gemini_brow=0;",
                    "傲娇眉":"v.roaming.gemini_brow=1;",
                    "委屈眉":"v.roaming.gemini_brow=2;",
                },
            },
            {
                "type":"radio",
                "title":"眼睛样式",
                "description":"切换默认大眼、> < 眼与星星眼",
                "value":"v.roaming.gemini_eye",
                "labels":{
                    "默认大眼":"v.roaming.gemini_eye=0;",
                    "> < 眼":"v.roaming.gemini_eye=1;",
                    "星星眼":"v.roaming.gemini_eye=2;",
                    "爱心眼":"v.roaming.gemini_eye=3;",
                    "哭哭眼":"v.roaming.gemini_eye=4;",
                },
            },
            {
                "type":"radio",
                "title":"嘴型",
                "description":"切换猫猫嘴、开心张嘴、惊讶、委屈、一字嘴与坏笑",
                "value":"v.roaming.gemini_mouth",
                "labels":{
                    "猫猫嘴":"v.roaming.gemini_mouth=0;",
                    "开心张嘴":"v.roaming.gemini_mouth=1;",
                    "惊讶":"v.roaming.gemini_mouth=2;",
                    "委屈撇嘴":"v.roaming.gemini_mouth=3;",
                    "一字嘴":"v.roaming.gemini_mouth=4;",
                    "坏笑":"v.roaming.gemini_mouth=5;",
                    "流口水":"v.roaming.gemini_mouth=6;",
                },
            },
        ],
    }
    manifest={
        "spec":2,
        "metadata":{
            "name":"gemini",
            "tips":"1.6 blocks · 黑色猫耳连帽衫\n轮盘设置可切换蓝紫星（默认）/ 彩色星发饰样式与显示\n轮盘配置支持表情配件、眉眼与嘴型自由组合；内含官方动作、叉腰与猫猫摇",
            "license":{
                "type":"Custom",
                "desc":"按用户提供的角色参考制作；基础动作改编自 YSM 官方内置默认模型（CC0）；参考图与角色的权利归其原权利人；本文件不另行授予第三方再分发许可。",
            },
            "authors":AUTHORS,
            "link":{"home":"https://www.bilibili.com/video/BV1WXnC6EEjm"},
        },
        "properties":{
            "height_scale":1.0,
            "width_scale":1.0,
            "preview_animation":"gui",
            "default_texture":"pixel",
            "extra_animation":ROULETTE_ENTRIES,
            "extra_animation_buttons":[settings_button],
            "extra_animation_classify":[],
        },
        "files":{
            "player":{
                "model":{"main":"models/main.json","arm":"models/arm.json"},
                "animation":{
                    "main":"animations/main.animation.json",
                    "arm":"animations/arm.animation.json",
                    "extra":"animations/extra.animation.json",
                    "fp_arm":"animations/fp.arm.animation.json",
                },
                "texture":["textures/pixel.png"],
            },
            "language_path":"lang",
        },
    }
    _write(PACK/"ysm.json",manifest)
    _write(PACK/"lang/zh_cn.json",_lang_entries("zh_cn"))
    _write(PACK/"lang/en_us.json",_lang_entries("en_us"))
    report={
        "main":len(main["animations"]),
        "extra":len(extras),
        "arm":len(arms["animations"]),
        "first_person":len(fp["animations"]),
        "extra_names":list(extras),
        "roulette":ROULETTE_ENTRIES,
        "roulette_labels":ROULETTE_LABELS_ZH,
        "settings_button":settings_button,
        "authors":AUTHORS,
        "default_template":{
            "source":"YSM builtin/default animations",
            "license":"CC0",
            "directory":"gemini/work/templates/ysm-default",
            "main_clips":len(default_main["animations"]),
            "arm_clips":len(default_arm["animations"]),
            "extra_clips":len(default_extra["animations"]),
            "first_person_clips":len(default_fp["animations"]),
        },
        "grounding":"Retargeted default clips aligned from deformed mesh bounds",
        "star_toggle":STAR_VISIBILITY,
        "star_base_toggle":STAR_BASE_VISIBILITY,
        "star_style_var":"v.roaming.gemini_star_style",
        "hair_mapping":"Official LongHair/FLongHair/MLongHair channels dropped; gentle second-order sway on HairRightWind/HairLeftWind only",
        "first_person_overlay":"None: official default fp.arm template kept empty so first-person arms stay steady",
        "first_person_arm_frame":"Official default arm.json coordinate frame (y=16.8..30.95)",
        "runtime_expressions":7,
        "runtime_note":"Default actions are retargeted from the official CC0 template; star style toggle, attachment locator scale, head tracking (YSM built-in, no duplicate Head channel), and gentle second-order hair/drawstring physics remain runtime expressions requiring game verification.",
    }
    _write(WORK/"reports/animation_inventory.json",report)
    print(json.dumps(report,ensure_ascii=False,indent=2))


if __name__=="__main__":
    build()
