"""输入 gemini 骨架，重定向 YSM 官方默认动作并输出专属轮盘动作、持物、第一人称动画及清单喵。"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
from ysm_engine.renderer import BedrockScene, evaluate_animation

WORK=Path(__file__).resolve().parent
ROOT=WORK.parents[1]
sys.path.insert(0,str(WORK))
from default_animations import (
    GROUNDED_MAIN_CLIPS,
    HELD_ITEM_SCALE,
    STAR_BASE_VISIBILITY,
    STAR_VISIBILITY,
    apply_runtime_overrides,
    close_loop_seams,
    load_default_templates,
    load_extra_template,
    retarget_animation_set,
    scale_held_item_channels,
    set_centered_gui,
    shift_root_y,
)
from motion_geometry import PoseGeometry
PACK=ROOT/"models/gemini"
TAU=math.tau
CUSTOM_EXTRA_NAMES={"extra0":"叉腰 · 杂鱼～"}
# 官方默认轮盘动作 extra1..extra7 的中英文名称，extra0 由 gemini 专属叉腰动作替换喵。
OFFICIAL_EXTRA_LABELS_ZH={"extra1":"挥手","extra2":"拍手","extra3":"YES","extra4":"NO","extra5":"耶","extra6":"摆手","extra7":"跳舞"}
OFFICIAL_EXTRA_LABELS_EN={"extra1":"Wave","extra2":"Clap","extra3":"YES","extra4":"NO","extra5":"Yep","extra6":"Swing","extra7":"Dance"}
OFFICIAL_EXTRA_KEYS=tuple(OFFICIAL_EXTRA_LABELS_ZH)
SETTINGS_ID="gemini_settings"
ROULETTE_LABELS_ZH={**CUSTOM_EXTRA_NAMES,**OFFICIAL_EXTRA_LABELS_ZH,"extra9":"设置 · 头饰开关"}
ROULETTE_LABELS_EN={"extra0":"Hands on hips · Zako~",**OFFICIAL_EXTRA_LABELS_EN,"extra9":"Settings · Star headdress toggle"}
ROULETTE_ENTRIES={**CUSTOM_EXTRA_NAMES,**{key:value for key,value in OFFICIAL_EXTRA_LABELS_ZH.items()},"extra9":f"#{SETTINGS_ID}"}
AUTHORS=[
    {"name":"GPT-6-Astra","role":"模型 / 贴图 / 骨骼 / 动画","comment":"按三视图与表情参考制作 gemini，并适配官方默认动作"},
    {"name":"deepseek-v4.1-flash","role":"动画 / 协作","comment":"协助默认动作接入、轮盘设置与收尾校验"},
]


def _r(x=0,y=0,z=0):
    """输入角度，输出标准骨骼旋转通道喵。"""
    return {"rotation":[x,y,z]}


def _p(x=0,y=0,z=0):
    """输入 Bedrock 位移，输出标准位置通道喵。"""
    return {"position":[x,y,z]}


def _face(pose):
    """切换叉腰动作使用的 MouthTaunt 嘴腔并隐藏默认微笑，五官保持为独立几何喵。"""
    pose["MouthSmile"]=_p(z=.4)
    pose["MouthTaunt"]=_p(z=-.35)
    return pose


def _smug(t=0):
    """输出参考表情图对应的叉腰、歪头、坏笑姿势，肘向外而手回到腰侧喵。"""
    s=math.sin(t*TAU/4)
    return _face({"Waist":_r(0,0,-3+.4*s),"Body":_r(-1,0,3+1.2*s),"AllHead":_r(-3,-4,-8+1.4*s),"RightLeg":_r(0,0,3-.4*s),"LeftLeg":_r(-4,0,1),"LeftLowerLeg":_r(5),"LeftFoot":_r(-1),"RightArm":_r(-5,-5,22),"RightForeArm":_r(-12,-5,-61),"RightHand":_r(0,0,5),"LeftArm":_r(-9,6,-17),"LeftForeArm":_r(-7,7,58),"LeftHand":_r(0,0,-4),"EarRight":_r(0,0,-1.5*s),"EarLeft":_r(0,0,1.2*s),"DrawstringRight":_r(-.4-.3*s),"DrawstringLeft":_r(-.4+.3*s),"DrawstringRightLower":_r(-.6-.4*math.sin(t*TAU/4-.4)),"DrawstringLeftLower":_r(-.6+.4*math.sin(t*TAU/4-.4))})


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
            "metadata.tips":"1.6 blocks · 黑色猫耳连帽衫\n轮盘设置可切换像素彩虹星 / base 蓝紫星两种发饰样式与显示\nYSM 官方默认基础动作与轮盘动作 + 专属叉腰动作",
            "metadata.authors.0.name":"GPT-6-Astra",
            "metadata.authors.0.role":"模型 / 贴图 / 骨骼 / 动画",
            "metadata.authors.0.comment":"按三视图与表情参考制作 gemini，并适配官方默认动作",
            "metadata.authors.1.name":"deepseek-v4.1-flash",
            "metadata.authors.1.role":"动画 / 协作",
            "metadata.authors.1.comment":"协助默认动作接入、轮盘设置与收尾校验",
            **{f"properties.extra_animation.{key}":value for key,value in ROULETTE_LABELS_ZH.items()},
            "properties.extra_animation_buttons.gemini_settings.config_forms.0.title":"显示星形发饰",
            "properties.extra_animation_buttons.gemini_settings.config_forms.0.description":"显示或隐藏头顶的像素星形头饰",
            "properties.extra_animation_buttons.gemini_settings.config_forms.1.title":"星形发饰样式",
            "properties.extra_animation_buttons.gemini_settings.config_forms.1.description":"在像素彩虹星与 base 蓝紫星之间切换",
            "properties.extra_animation_buttons.gemini_settings.config_forms.1.labels.像素彩虹星":"像素彩虹星",
            "properties.extra_animation_buttons.gemini_settings.config_forms.1.labels.base蓝紫星":"base 蓝紫星",
            "files.player.texture.pixel":"像素参考 · 双星图集",
            "files.player.texture.base":"base 原版 · 双星图集",
        }
    return {
        "metadata.name":"gemini",
        "metadata.tips":"1.6 blocks · Black cat-ear hoodie\nRoulette settings switch pixel rainbow star / base blue-violet star and visibility\nYSM official default base and roulette actions + custom hands-on-hips action",
        "metadata.authors.0.name":"GPT-6-Astra",
        "metadata.authors.0.role":"Model / Texture / Rig / Animation",
        "metadata.authors.0.comment":"Built gemini from the reference views and adapted the official default animations",
        "metadata.authors.1.name":"deepseek-v4.1-flash",
        "metadata.authors.1.role":"Animation / Collaboration",
        "metadata.authors.1.comment":"Helped integrate the default actions, roulette setting, and final checks",
        **{f"properties.extra_animation.{key}":value for key,value in ROULETTE_LABELS_EN.items()},
        "properties.extra_animation_buttons.gemini_settings.config_forms.0.title":"Show star headdress",
        "properties.extra_animation_buttons.gemini_settings.config_forms.0.description":"Show or hide the pixel star ornament on the hood",
        "properties.extra_animation_buttons.gemini_settings.config_forms.1.title":"Star headdress style",
        "properties.extra_animation_buttons.gemini_settings.config_forms.1.description":"Switch between the pixel rainbow star and the base blue-violet star",
        "properties.extra_animation_buttons.gemini_settings.config_forms.1.labels.像素彩虹星":"Pixel rainbow star",
        "properties.extra_animation_buttons.gemini_settings.config_forms.1.labels.base蓝紫星":"Base blue-violet star",
        "files.player.texture.pixel":"Pixel reference · dual-star atlas",
        "files.player.texture.base":"Original base · dual-star atlas",
    }


def _apply_first_person_animations(fp: dict) -> None:
    """按官方默认 fp.arm 模板保持第一人称手臂静止，不叠加呼吸或摆臂以免手臂乱晃喵。"""
    for index in range(8):
        clip = fp["animations"].setdefault(f"parallel{index}", {"loop": True})
        clip["loop"] = True
        clip.pop("bones", None)


def build() -> None:
    """输入 gemini 几何与官方默认模板，输出重定向基础动作、专属轮盘动作及完整清单喵。"""
    scene=PoseGeometry(BedrockScene(PACK/"models/main.json",PACK/"textures/pixel.png"))
    geometry=json.loads((PACK/"models/main.json").read_text(encoding="utf-8"))
    target_bones={bone["name"] for bone in geometry["minecraft:geometry"][0]["bones"]}
    default_main,default_arm,default_fp=load_default_templates()
    main=retarget_animation_set(default_main,target_bones)
    close_loop_seams(main["animations"])
    apply_runtime_overrides(main["animations"])
    _center_gui(scene,main["animations"]["gui"])
    for clip_name in sorted(GROUNDED_MAIN_CLIPS):
        if clip_name in main["animations"]:
            _ground_clip(scene,main["animations"][clip_name],clip_name)
    arms=retarget_animation_set(default_arm,target_bones)
    close_loop_seams(arms["animations"])
    scale_held_item_channels(arms["animations"])
    fp=retarget_animation_set(default_fp,target_bones)
    close_loop_seams(fp["animations"])
    _apply_first_person_animations(fp)
    # 轮盘只保留 gemini 专属叉腰 extra0，其余 extra1..extra7 使用官方默认模型轮盘动作重定向并接地喵。
    default_extra=load_extra_template()
    official_extra=retarget_animation_set(default_extra,target_bones)
    close_loop_seams(official_extra["animations"])
    extras={"extra0":_bake(scene,lambda t:_smug(t),4,True,True)}
    for name in OFFICIAL_EXTRA_KEYS:
        clip=official_extra["animations"][name]
        _ground_clip_clamped(scene,clip,name)
        extras[name]=clip
    extra_file={"format_version":"1.8.0","animations":extras}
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
                "description":"在像素彩虹星与 base 蓝紫星之间切换",
                "value":"v.roaming.gemini_star_style",
                "labels":{
                    "像素彩虹星":"v.roaming.gemini_star_style=0;",
                    "base蓝紫星":"v.roaming.gemini_star_style=1;",
                },
            },
        ],
    }
    manifest={
        "spec":2,
        "metadata":{
            "name":"gemini",
            "tips":"1.6 blocks · 黑色猫耳连帽衫\n轮盘设置可切换像素彩虹星 / base 蓝紫星两种发饰样式与显示\nYSM 官方默认基础动作与轮盘动作 + 专属叉腰动作",
            "license":{
                "type":"Custom",
                "desc":"按用户提供的角色参考制作；基础动作改编自 YSM 官方内置默认模型（CC0）；参考图与角色的权利归其原权利人；本文件不另行授予第三方再分发许可。",
            },
            "authors":AUTHORS,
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
                "texture":["textures/pixel.png","textures/base.png"],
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
        "held_item_scale":HELD_ITEM_SCALE,
        "attachment_locators_scaled_0_7":["RightHandLocator","LeftHandLocator","ElytraLocator","BackpackLocator","RifleLocator","LeftShoulderLocator","RightShoulderLocator"],
        "hair_mapping":"Official LongHair/FLongHair/MLongHair channels dropped; gentle second-order sway on HairRightWind/HairLeftWind only",
        "first_person_overlay":"None: official default fp.arm template kept empty so first-person arms stay steady",
        "first_person_arm_frame":"Official default arm.json coordinate frame (y=16.8..30.95)",
        "runtime_expressions":7,
        "runtime_note":"Default actions are retargeted from the official CC0 template; star style toggle, held-item locator scale, head tracking (YSM built-in, no duplicate Head channel), and gentle second-order hair/drawstring physics remain runtime expressions requiring game verification.",
    }
    _write(WORK/"reports/animation_inventory.json",report)
    print(json.dumps(report,ensure_ascii=False,indent=2))


if __name__=="__main__":
    build()
