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
    STAR_VISIBILITY,
    apply_runtime_overrides,
    close_loop_seams,
    load_default_templates,
    retarget_animation_set,
    set_centered_gui,
    shift_root_y,
)
from motion_geometry import PoseGeometry
PACK=ROOT/"models/gemini"
TAU=math.tau
EXTRA_NAMES={"extra0":"叉腰 · 杂鱼～","extra1":"歪头 · 你就这？","extra2":"眨眼 · 略略","extra3":"捂嘴 · 偷笑","extra4":"得意 · 摇摆","extra5":"挥手 · 招呼","extra6":"抱臂 · 不服","extra7":"转身 · 展示","extra8":"蹲下 · 观察"}
SETTINGS_ID="gemini_settings"
ROULETTE_LABELS={**EXTRA_NAMES,"extra9":"设置 · 头饰开关"}
ROULETTE_ENTRIES={**EXTRA_NAMES,"extra9":f"#{SETTINGS_ID}"}
AUTHORS=[
    {"name":"GPT-6-Astra","role":"模型 / 贴图 / 骨骼 / 动画","comment":"按三视图与表情参考制作 gemini，并适配官方默认动作"},
    {"name":"deepseek v4.1 flash","role":"动画 / 协作","comment":"协助默认动作接入、轮盘设置与收尾校验"},
]


def _r(x=0,y=0,z=0):
    """输入角度，输出标准骨骼旋转通道喵。"""
    return {"rotation":[x,y,z]}


def _p(x=0,y=0,z=0):
    """输入 Bedrock 位移，输出标准位置通道喵。"""
    return {"position":[x,y,z]}


def _face(pose,mouth=None,wink=None):
    """切换有体积的嘴腔与眼睑，隐藏默认微笑，五官保持为独立几何喵。"""
    if mouth:
        pose["MouthSmile"]=_p(z=.4)
        pose["Mouth"+mouth]=_p(z={"Taunt":-.35,"Open":-.4,"Pout":-.44}[mouth])
    if wink in ("Right","Both"):
        pose["EyeRightClosed"]=_p(z=-.42)
    if wink in ("Left","Both"):
        pose["EyeLeftClosed"]=_p(z=-.42)
    return pose


def _smug(t=0):
    """输出参考表情图对应的叉腰、歪头、坏笑姿势，肘向外而手回到腰侧喵。"""
    s=math.sin(t*TAU/4)
    return _face({"Waist":_r(0,0,-3+.4*s),"Body":_r(-1,0,3+1.2*s),"AllHead":_r(-3,-4,-8+1.4*s),"RightLeg":_r(0,0,3-.4*s),"LeftLeg":_r(-4,0,1),"LeftLowerLeg":_r(5),"LeftFoot":_r(-1),"RightArm":_r(-5,-5,22),"RightForeArm":_r(-12,-5,-61),"RightHand":_r(0,0,5),"LeftArm":_r(-9,6,-17),"LeftForeArm":_r(-7,7,58),"LeftHand":_r(0,0,-4),"EarRight":_r(0,0,-1.5*s),"EarLeft":_r(0,0,1.2*s),"DrawstringRight":_r(-.4-.3*s),"DrawstringLeft":_r(-.4+.3*s),"DrawstringRightLower":_r(-.6-.4*math.sin(t*TAU/4-.4)),"DrawstringLeftLower":_r(-.6+.4*math.sin(t*TAU/4-.4))},mouth="Taunt")


def _crouch(t=0):
    """输出双膝屈曲的下蹲姿势，身体前倾与头部反向补偿保持视线喵。"""
    pose={"Waist":_r(-10),"Body":_r(24),"AllHead":_r(-17,0,-2),"HoodieHem":_r(-8),"RightLeg":_r(-32,0,1),"LeftLeg":_r(-32,0,-1),"RightLowerLeg":_r(60),"LeftLowerLeg":_r(60),"RightFoot":_r(-18),"LeftFoot":_r(-18),"RightArm":_r(-24,0,4),"LeftArm":_r(-24,0,-4),"RightForeArm":_r(-25),"LeftForeArm":_r(-25)}
    for side in ("Right","Left"):
        pose["Drawstring"+side]=_r(-2.5)
        pose["Drawstring"+side+"Lower"]=_r(-1.6)
    return pose


def _extra(t,index):
    """按轮盘编号返回角色动作；保留参考的坏笑、侧倾、叉腰等明确性格特征喵。"""
    pose=_smug(t*4/6 if index==7 else t)
    s=math.sin(TAU*t/4)
    if index==1:
        pose["AllHead"]=_r(-7,-9*s,-11+5*s)
        pose["Body"]=_r(2,3*s,2)
    elif index==2:
        _face(pose,wink="Left")
        pose["AllHead"]=_r(-2,-4,-12)
        pose["EarLeft"]=_r(0,-6,4+2*s)
    elif index==3:
        pose["RightArm"]=_r(-43.337,-24.885,-6.891)
        pose["RightForeArm"]=_r(-120.01,-28.898,44.685)
        pose["RightHand"]=_r(6,0,-16)
        pose["AllHead"]=_r(7,-5,-4)
        pose["Body"]=_r(1+1.5*math.sin(TAU*t/0.8))
        _face(pose,mouth="Open",wink="Both")
        pose.pop("MouthTaunt",None)
    elif index==4:
        pose["Body"]=_r(-2,4*s,4.2*s)
        pose["AllHead"]=_r(-4,-3*s,-6-3*s)
        pose["RightArm"]["rotation"][2]=22+2*s
        pose["LeftArm"]["rotation"][2]=-20+2*s
    elif index==5:
        pose["LeftArm"]=_r(-8,0,-46)
        pose["LeftForeArm"]=_r(-15,0,-94+11*s)
        pose["LeftHand"]=_r(0,12*s,5*s)
        pose["AllHead"]=_r(-4,7,-7)
    elif index==6:
        pose["RightArm"]=_r(-26,0,-10)
        pose["RightForeArm"]=_r(-4,0,-80)
        pose["RightHand"]=_r(0,5,5)
        pose["LeftArm"]=_r(-35,0,10)
        pose["LeftForeArm"]=_r(4,0,80)
        pose["LeftHand"]=_r(0,-5,-5)
        pose["AllHead"]=_r(-8,-6,-5)
        pose.pop("MouthTaunt",None); _face(pose,mouth="Pout")
    elif index==7:
        pose["All"]=_r(0,360*t/6,0)
    elif index==8:
        pose=_crouch(t)
        pose["AllHead"]=_r(-16,10*s,-8)
        _face(pose,mouth="Taunt")
    return pose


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
            "metadata.tips":"1.6 blocks · 黑色猫耳连帽衫\n彩虹像素星 / base 蓝紫星两种材质可选\nYSM 默认基础动作 + 九组专属轮盘动作\n轮盘设置可切换星形头饰显示",
            "metadata.authors.0.name":"GPT-6-Astra",
            "metadata.authors.0.role":"模型 / 贴图 / 骨骼 / 动画",
            "metadata.authors.0.comment":"按三视图与表情参考制作 gemini，并适配官方默认动作",
            "metadata.authors.1.name":"deepseek v4.1 flash",
            "metadata.authors.1.role":"动画 / 协作",
            "metadata.authors.1.comment":"协助默认动作接入、轮盘设置与收尾校验",
            **{f"properties.extra_animation.{key}":value for key,value in ROULETTE_LABELS.items()},
            "properties.extra_animation_buttons.gemini_settings.config_forms.0.title":"显示星形发饰",
            "properties.extra_animation_buttons.gemini_settings.config_forms.0.description":"显示或隐藏头顶的像素星形头饰",
            "files.player.texture.pixel":"像素参考 · 彩虹星",
            "files.player.texture.base":"base 原版 · 蓝紫星",
        }
    return {
        "metadata.name":"gemini",
        "metadata.tips":"1.6 blocks · Black cat-ear hoodie\nRainbow pixel star / Original blue-violet star\nYSM default base actions + nine custom roulette actions\nRoulette settings can toggle the star headdress",
        "metadata.authors.0.name":"GPT-6-Astra",
        "metadata.authors.0.role":"Model / Texture / Rig / Animation",
        "metadata.authors.0.comment":"Built gemini from the reference views and adapted the official default animations",
        "metadata.authors.1.name":"deepseek v4.1 flash",
        "metadata.authors.1.role":"Animation / Collaboration",
        "metadata.authors.1.comment":"Helped integrate the default actions, roulette setting, and final checks",
        **{
            f"properties.extra_animation.{key}":(
                "Settings · Star headdress toggle" if key=="extra9" else
                {
                    "extra0":"Hands on hips · Zako~",
                    "extra1":"Head tilt · Is that all?",
                    "extra2":"Wink · Bleh",
                    "extra3":"Cover mouth · Giggle",
                    "extra4":"Smug sway",
                    "extra5":"Wave · Greeting",
                    "extra6":"Arms crossed · Pout",
                    "extra7":"Turnaround · Showcase",
                    "extra8":"Crouch · Observe",
                }[key]
            )
            for key in ROULETTE_ENTRIES
        },
        "properties.extra_animation_buttons.gemini_settings.config_forms.0.title":"Show star headdress",
        "properties.extra_animation_buttons.gemini_settings.config_forms.0.description":"Show or hide the pixel star ornament on the hood",
        "files.player.texture.pixel":"Pixel reference · Rainbow star",
        "files.player.texture.base":"Original base · Blue-violet star",
    }


def _apply_first_person_animations(fp: dict) -> None:
    """输入官方空 fp.arm 模板，写入仅驱动左右手臂子树的待机、步态与惯性叠加动画喵。"""
    breath = "math.sin(q.life_time*90)"
    step = "math.sin(q.life_time*720)"
    move = "math.clamp(q.ground_speed/8,0,1)"
    fall = "math.clamp(q.vertical_speed/8,-1,1)"
    yaw = "math.clamp(q.yaw_speed/90,-1,1)"
    fp["animations"]["parallel0"]={
        "loop":True,
        "bones":{
            "RightArm":{"rotation":[f"0.45*{breath}+4.2*{move}*{step}-0.8*{fall}",0,f"0.25*math.sin(q.life_time*90+35)-0.8*{yaw}"]},
            "LeftArm":{"rotation":[f"0.45*{breath}-4.2*{move}*{step}-0.8*{fall}",0,f"-0.25*math.sin(q.life_time*90+35)-0.8*{yaw}"]},
        },
    }
    fp["animations"]["parallel1"]={
        "loop":True,
        "bones":{
            "RightForeArm":{"rotation":[f"-1.1-0.6*{breath}-2.0*{move}*math.max(0,{step})",0,0]},
            "LeftForeArm":{"rotation":[f"-1.1+0.6*{breath}-2.0*{move}*math.max(0,-{step})",0,0]},
            "RightElbowFabric":{"rotation":[f"-0.55-0.3*{breath}-1.0*{move}*math.max(0,{step})",0,0]},
            "LeftElbowFabric":{"rotation":[f"-0.55+0.3*{breath}-1.0*{move}*math.max(0,-{step})",0,0]},
            "RightHand":{"rotation":[f"0.3*{breath}+0.8*{move}*{step}",0,0]},
            "LeftHand":{"rotation":[f"-0.3*{breath}-0.8*{move}*{step}",0,0]},
        },
    }
    for index in range(2,8):
        fp["animations"][f"parallel{index}"]={"loop":True,"bones":{}}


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
    fp=retarget_animation_set(default_fp,target_bones)
    close_loop_seams(fp["animations"])
    _apply_first_person_animations(fp)
    extras={}
    for i,name in enumerate(EXTRA_NAMES):
        duration=6 if i==7 else 4
        extras[name]=_bake(scene,lambda t,i=i:_extra(t,i),duration,True,True)
    extra_file={"format_version":"1.8.0","animations":extras}
    for filename,payload in (("main",main),("extra",extra_file),("arm",arms),("fp.arm",fp)):
        _write(PACK/f"animations/{filename}.animation.json",payload)
    settings_button={
        "id":SETTINGS_ID,
        "name":"设置",
        "config_forms":[{
            "type":"checkbox",
            "title":"显示星形发饰",
            "description":"显示或隐藏头顶的像素星形头饰",
            "value":"v.roaming.gemini_star_headdress",
        }],
    }
    manifest={
        "spec":2,
        "metadata":{
            "name":"gemini",
            "tips":"1.6 blocks · 黑色猫耳连帽衫\n彩虹像素星 / base 蓝紫星两种材质可选\nYSM 默认基础动作 + 九组专属轮盘动作\n轮盘设置可切换星形头饰显示",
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
        "extra_names":EXTRA_NAMES,
        "roulette":ROULETTE_ENTRIES,
        "roulette_labels":ROULETTE_LABELS,
        "settings_button":settings_button,
        "authors":AUTHORS,
        "default_template":{
            "source":"YSM builtin/default animations",
            "license":"CC0",
            "directory":"gemini/work/templates/ysm-default",
            "main_clips":len(default_main["animations"]),
            "arm_clips":len(default_arm["animations"]),
            "first_person_clips":len(default_fp["animations"]),
        },
        "grounding":"Retargeted default clips aligned from deformed mesh bounds",
        "star_toggle":STAR_VISIBILITY,
        "first_person_overlay":"Idle breathing, ground-speed arm swing, vertical-speed lag and yaw inertia on LeftArm/RightArm subtrees",
        "runtime_expressions":7,
        "runtime_note":"Default actions are retargeted from the official CC0 template; head tracking, star toggle, and independent second-order drawstring parent bones remain runtime expressions requiring game verification.",
    }
    _write(WORK/"reports/animation_inventory.json",report)
    print(json.dumps(report,ensure_ascii=False,indent=2))


if __name__=="__main__":
    build()
