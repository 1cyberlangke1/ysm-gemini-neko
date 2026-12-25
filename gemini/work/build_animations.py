"""输入 gemini 骨架，输出原创基础动作、表情轮盘、持物与第一人称动画及清单喵。"""
from __future__ import annotations

import copy
import json
import math
import sys
from pathlib import Path

import numpy as np
from ysm_engine.renderer import BedrockScene

WORK=Path(__file__).resolve().parent
ROOT=WORK.parents[1]
sys.path.insert(0,str(WORK))
from motion_geometry import PoseGeometry
PACK=ROOT/"models/gemini"
TAU=math.tau
EXTRA_NAMES={"extra0":"叉腰 · 杂鱼～","extra1":"歪头 · 你就这？","extra2":"眨眼 · 略略","extra3":"捂嘴 · 偷笑","extra4":"得意 · 摇摆","extra5":"挥手 · 招呼","extra6":"抱臂 · 不服","extra7":"转身 · 展示","extra8":"蹲下 · 观察"}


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


def _idle(t):
    """输入时间，输出脚底不漂移的轻微呼吸和半睁眼待机动作喵。"""
    s=math.sin(TAU*t/4)
    return {"Body":_r(.5*s,0,.45*s),"AllHead":_r(-.4*s,0,-1.2+.35*s),"RightArm":_r(1.1*s,0,.5*s),"LeftArm":_r(.9*s,0,-.5*s),"RightForeArm":_r(-2-.7*s),"LeftForeArm":_r(-2-.7*s),"DrawstringRight":_r(-.4-.25*s),"DrawstringLeft":_r(-.4+.25*s),"DrawstringRightLower":_r(-.5-.4*math.sin(TAU*t/4-.6)),"DrawstringLeftLower":_r(-.5+.4*math.sin(TAU*t/4-.6))}


def _gait(t,period=.95,run=False,crouch=False):
    """输入步态相位，输出对摆髋肩、屈膝及足部补偿；触地高度在烘焙阶段精确求解喵。"""
    phase=TAU*t/period
    a=42 if run else (17 if crouch else 25)
    pose={"Body":_r(15 if crouch else (8 if run else 2.0),-1.5*math.sin(phase),.6*math.sin(phase)),"AllHead":_r(-12 if crouch else (-6 if run else -1),0,-.4*math.sin(phase)),"Waist":_r(-12 if crouch else 0,1.2*math.sin(phase),0)}
    for side,offset,sign in (("Right",0,1),("Left",math.pi,-1)):
        s=math.sin(phase+offset)
        hip=a*s+(-23 if crouch else 0)
        knee=(46 if run else 25)*max(0,s)+(45 if crouch else 1)
        pose[side+"Leg"]=_r(hip,0,sign*.8)
        pose[side+"LowerLeg"]=_r(knee)
        pose[side+"Foot"]=_r(-hip-knee)
        pose[side+"Arm"]=_r(-a*.7*s-(8 if crouch else 0),0,sign*(3 if run else 1))
        pose[side+"ForeArm"]=_r(-(28 if run else 5)-7*max(0,-s))
        lag=phase+offset-.65
        pose["Drawstring"+side]=_r(-(1.8 if run else .9)-(1.6 if run else .8)*math.sin(lag),0,sign*.35*math.cos(lag))
        pose["Drawstring"+side+"Lower"]=_r(-(2.2 if run else 1.1)-(1.8 if run else .9)*math.sin(lag-.7),0,sign*.4*math.cos(lag-.55))
        pose["Hair"+side]=_r(.85*math.sin(lag-.2),0,sign*.35*math.cos(lag-.15))
        pose["Ear"+side]=_r(0,0,sign*.55*math.sin(phase-.25))
    pose["HoodieHem"]=_r(-4 if crouch else 2.3*abs(math.sin(phase)))
    return pose


def _crouch(t=0):
    """输出双膝屈曲的下蹲姿势，身体前倾与头部反向补偿保持视线喵。"""
    pose={"Waist":_r(-10),"Body":_r(24),"AllHead":_r(-17,0,-2),"HoodieHem":_r(-8),"RightLeg":_r(-32,0,1),"LeftLeg":_r(-32,0,-1),"RightLowerLeg":_r(60),"LeftLowerLeg":_r(60),"RightFoot":_r(-18),"LeftFoot":_r(-18),"RightArm":_r(-24,0,4),"LeftArm":_r(-24,0,-4),"RightForeArm":_r(-25),"LeftForeArm":_r(-25)}
    for side in ("Right","Left"):
        pose["Drawstring"+side]=_r(-2.5)
        pose["Drawstring"+side+"Lower"]=_r(-1.6)
    return pose


def _sit(t=0,spread=0):
    """输出有膝踝关节的坐姿，用于坐下、船和骑乘，保持腿部真实长度喵。"""
    return {"Body":_r(-2+math.sin(TAU*t/3)*.4),"RightLeg":_r(-85,spread,4+spread*.25),"LeftLeg":_r(-85,-spread,-4-spread*.25),"RightLowerLeg":_r(87),"LeftLowerLeg":_r(87),"RightFoot":_r(-2),"LeftFoot":_r(-2),"RightArm":_r(-21,0,1),"LeftArm":_r(-21,0,-1),"RightForeArm":_r(-36),"LeftForeArm":_r(-36),"HoodieHem":_r(-7)}


def _swim(t,standing=False,crawl=False):
    """输出左右错相划水或贴地爬行动作，避免同时收拢双腿喵。"""
    s=math.sin(TAU*t/1.2); c=math.cos(TAU*t/1.2)
    pose={"All":_r(0 if standing else 90),"AllHead":_r(-12 if standing else -38),"RightArm":_r(-38 if standing else -135+24*s,0,14+7*c),"LeftArm":_r(-38 if standing else -135-24*s,0,-14-7*c),"RightForeArm":_r(-12-13*max(0,s)),"LeftForeArm":_r(-12-13*max(0,-s)),"RightLeg":_r(15*s),"LeftLeg":_r(-15*s),"RightLowerLeg":_r(10*max(0,s)),"LeftLowerLeg":_r(10*max(0,-s)),"HoodieHem":_r(2*s)}
    if not standing:
        # 参考默认模型的 Root 旋转+平移语义，使水平姿态围绕玩家中心而非脚底伸向远处喵。
        pose["All"]["position"]=[0,4.5,12.8]
    if crawl:
        pose["RightArm"]=_r(-100+22*s,0,20)
        pose["LeftArm"]=_r(-100-22*s,0,-20)
        pose["RightLeg"]=_r(23*s,0,4); pose["LeftLeg"]=_r(-23*s,0,-4)
    return pose


def _fly(t,elytra=False):
    """输出悬空或鞘翅姿态，整体身体方向服从游戏状态，不额外翻转整个人物喵。"""
    s=math.sin(TAU*t/2)
    pose={"Body":_r(10 if not elytra else 4),"AllHead":_r(-8 if not elytra else -30),"RightArm":_r(15 if not elytra else 10,0,10+2*s),"LeftArm":_r(15 if not elytra else 10,0,-10-2*s),"RightLeg":_r(9 if not elytra else 0,0,2),"LeftLeg":_r(17 if not elytra else 0,0,-2),"RightLowerLeg":_r(12 if not elytra else 3),"LeftLowerLeg":_r(16 if not elytra else 3)}
    if elytra:
        pose["All"]={"rotation":[90,0,0],"position":[0,6,12.8]}
    return pose


def _ladder(t,moving=True):
    """输出对侧手脚交替攀爬，肘膝与手掌靠近梯面喵。"""
    s=math.sin(TAU*t/1.2) if moving else 0
    return {"Body":_r(5),"AllHead":_r(-12),"RightArm":_r(-128+25*s,0,8),"LeftArm":_r(-128-25*s,0,-8),"RightForeArm":_r(-20),"LeftForeArm":_r(-20),"RightLeg":_r(-22-18*s),"LeftLeg":_r(-22+18*s),"RightLowerLeg":_r(35+18*s),"LeftLowerLeg":_r(35-18*s)}


def _attack(t,side="Right",use=False):
    """输出带起手、挥落与回收的单次手部动作，不修改无关手的动画喵。"""
    phase=min(1,max(0,t/.42))
    swing=math.sin(math.pi*phase)
    sign=1 if side=="Right" else -1
    return {side+"Arm":_r(-68*swing if use else -100*swing,sign*12*swing,sign*8*swing),side+"ForeArm":_r(-28*swing),side+"Hand":_r(-8*swing)}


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
    """将关键帧字典转为上游渲染器接受的向量，仅用于烘焙数值姿态喵。"""
    return {b:{"rotation":np.array(v.get("rotation",[0,0,0]),dtype=float),"position":np.array(v.get("position",[0,0,0]),dtype=float),"scale":np.ones(3)} for b,v in raw.items()}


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


def build() -> None:
    """创建全部动画及清单；资源名称、作者、双色材质和缩放都来自用户目标喵。"""
    scene=PoseGeometry(BedrockScene(PACK/"models/main.json",PACK/"textures/pixel.png"))
    main={"empty":{"loop":True,"animation_length":1,"bones":{}}}
    specs={"idle":(_idle,4,True,True),"gui":(_smug,4,True,True),"walk":(lambda t:_gait(t),.95,True,True),"run":(lambda t:_gait(t,.62,True),.62,True,True),"sneaking":(_crouch,3,True,True),"sneak":(lambda t:_gait(t,1.2,False,True),1.2,True,True),"sit":(_sit,3,True,False),"boat":(lambda t:_sit(t,4),3,True,False),"ride":(lambda t:_sit(t,20),3,True,False),"ride_pig":(lambda t:_sit(t,25),3,True,False),"swim":(_swim,1.2,True,False),"swim_stand":(lambda t:_swim(t,True),1.2,True,True),"climb":(lambda t:_swim(t,crawl=True),1.2,True,True),"climbing":(lambda t:_swim(0,crawl=True),1.2,True,True),"fly":(_fly,2,True,False),"elytra_fly":(lambda t:_fly(t,True),2,True,False),"ladder_up":(_ladder,1.2,True,False),"ladder_down":(lambda t:_ladder(1.2-t),1.2,True,False),"ladder_stillness":(lambda t:_ladder(t,False),1.2,True,False),"swing_hand":(lambda t:_attack(t),.42,False,False),"swing_offhand":(lambda t:_attack(t,"Left"),.42,False,False),"use_mainhand":(lambda t:_attack(t,use=True),.42,False,False),"use_offhand":(lambda t:_attack(t,"Left",True),.42,False,False)}
    for name,(fn,duration,loop,ground) in specs.items():
        main[name]=_bake(scene,fn,duration,loop,ground)
    main["jump"]=_bake(scene,lambda t:{"Body":_r(-2+3*math.sin(t*TAU)),"RightLeg":_r(-17,0,2),"LeftLeg":_r(13,0,-2),"RightLowerLeg":_r(22),"LeftLowerLeg":_r(28),"RightArm":_r(-15,0,10),"LeftArm":_r(-15,0,-10)},1,True)
    # Minecraft 已处理床上整体方向，睡眠只收肢体与闭眼，不叠加 90 度旋转喵。
    main["sleep"]=_bake(scene,lambda t:_face({"RightArm":_r(0,0,-5),"LeftArm":_r(0,0,5),"AllHead":_r(0,-7,0),"RightForeArm":_r(-4),"LeftForeArm":_r(-4)},wink="Both"),4,True)
    main["attacked"]=_bake(scene,lambda t:_face({"Body":_r(-10*math.sin(math.pi*t/.4),0,3*math.sin(math.pi*t/.4)),"AllHead":_r(-6*math.sin(math.pi*t/.4)),"RightArm":_r(-12*math.sin(math.pi*t/.4),0,4),"LeftArm":_r(-12*math.sin(math.pi*t/.4),0,-4)},mouth="Open"),.4,False)
    main["death"]=_bake(scene,lambda t:_face({"Body":_r(min(1,t)*20),"AllHead":_r(min(1,t)*18),"RightLowerLeg":_r(20*t),"LeftLowerLeg":_r(16*t),"RightArm":_r(4,0,8*t),"LeftArm":_r(4,0,-8*t)},wink="Both"),1,"hold_on_last_frame")
    main["riptide"]=_bake(scene,lambda t:{"RightArm":_r(-160,0,7),"LeftArm":_r(-160,0,-7),"RightLeg":_r(0,0,-2),"LeftLeg":_r(0,0,2),"AllHead":_r(-8)},1,True)
    main["pre_parallel0"]={"loop":True,"animation_length":4.8,"bones":{eye:{"position":{"0":[0,0,0],"3.8":[0,0,0],"3.85":[0,0,-.42],"3.97":[0,0,-.42],"4.02":[0,0,0],"4.8":[0,0,0]}} for eye in ("EyeRightClosed","EyeLeftClosed")}}
    main["parallel0"]=_bake(scene,lambda t:{"HairRightWind":_r(.45*math.sin(TAU*t/3-.4),0,.3*math.sin(TAU*t/3)),"HairLeftWind":_r(.45*math.sin(TAU*t/3-.7),0,-.3*math.sin(TAU*t/3)),"EarRightWind":_r(0,.5*math.sin(TAU*t/3),0),"EarLeftWind":_r(0,-.5*math.sin(TAU*t/3),0)},3,True)
    runtime={"Head":{"rotation":["(query.is_sleeping || ctrl.playing_extra_animation) ? 0 : math.clamp(ysm.head_pitch,-30,30)","(query.is_sleeping || ctrl.playing_extra_animation) ? 0 : math.clamp(ysm.head_yaw,-50,50)",0]}}
    for side,sign in (("Right",1),("Left",-1)):
        key=side.lower()
        runtime["Drawstring"+side+"Physics"]={"rotation":[f"math.clamp(ysm.second_order('gemini_cord_{key}_pitch',-ysm.ground_speed2*0.65,2.7,0.7,0),-3,0)",0,f"math.clamp(ysm.second_order('gemini_cord_{key}_roll',ysm.input_horizontal*{sign*0.45},2.9,0.75,0),-0.45,0.45)"]}
    # 实时弹簧放在独立父骨上，与烘焙步态相加；负俯仰限制使自由绳段只向胸前外侧摆动喵。
    main["parallel1"]={"loop":True,"animation_length":1,"bones":runtime}
    extras={}
    for i,name in enumerate(EXTRA_NAMES):
        duration=6 if i==7 else 4
        extras[name]=_bake(scene,lambda t,i=i:_extra(t,i),duration,True,True)
    arms={}
    for side,hand,sgn in (("Right","mainhand",1),("Left","offhand",-1)):
        for kind in ("eat","drink","sword","axe","pickaxe","shovel","hoe","shield","bow","crossbow","spear","spyglass"):
            arms[f"hold_{hand}:{kind}"]=_bake(scene,lambda t,s=side,g=sgn:{s+"Arm":_r(-12,0,-g*3),s+"ForeArm":_r(-7),s+"Hand":_r(0,0,g*2)},1,True)
        for kind in ("eat","drink"):
            arms[f"use_{hand}:{kind}"]=_bake(scene,lambda t,s=side,g=sgn:{s+"Arm":_r(-36,14*g,-g*12),s+"ForeArm":_r(-88+4*math.sin(TAU*t/.4),g*12,0),s+"Hand":_r(-8)},.4,True)
        arms[f"use_{hand}:shield"]=_bake(scene,lambda t,s=side,g=sgn:{s+"Arm":_r(-28,g*28,-g*14),s+"ForeArm":_r(-60),s+"Hand":_r(0,g*15,0)},1,True)
        arms[f"use_{hand}:bow"]=_bake(scene,lambda t,g=sgn:{"RightArm":_r(-80,12*g,-8),"RightForeArm":_r(-18,16*g,0),"LeftArm":_r(-85,-25*g,8),"LeftForeArm":_r(-52,-15*g,0)},1,True)
        arms[f"use_{hand}:crossbow"]=copy.deepcopy(arms[f"use_{hand}:bow"])
        arms[f"use_{hand}:spear"]=_bake(scene,lambda t,s=side,g=sgn:{s+"Arm":_r(-155,g*10,g*4),s+"ForeArm":_r(-20)},1,True)
    fp={"parallel0":_bake(scene,lambda t:{"RightForeArm":_r(.6*math.sin(TAU*t/4)),"LeftForeArm":_r(-.6*math.sin(TAU*t/4))},4,True)}
    for filename,animations in (("main",main),("extra",extras),("arm",arms),("fp.arm",fp)):
        _write(PACK/f"animations/{filename}.animation.json",{"format_version":"1.8.0","animations":animations})
    manifest={"spec":2,"metadata":{"name":"gemini","tips":"1.6 blocks · 黑色猫耳连帽衫\n彩虹像素星 / base 蓝紫星两种材质可选\n叉腰坏笑、歪头、眨眼、偷笑、摇摆等九组专属动作","license":{"type":"Custom","desc":"按用户提供的角色参考制作；参考图与角色的权利归其原权利人；本文件不另行授予第三方再分发许可。"},"authors":[{"name":"GPT-6-Astra","role":"模型 / 贴图 / 骨骼 / 动画","comment":"按三视图与表情参考制作 gemini"}]},"properties":{"height_scale":1.0,"width_scale":1.0,"preview_animation":"gui","default_texture":"pixel","extra_animation":EXTRA_NAMES},"files":{"player":{"model":{"main":"models/main.json","arm":"models/arm.json"},"animation":{"main":"animations/main.animation.json","arm":"animations/arm.animation.json","extra":"animations/extra.animation.json","fp_arm":"animations/fp.arm.animation.json"},"texture":["textures/pixel.png","textures/base.png"]},"language_path":"lang"}}
    _write(PACK/"ysm.json",manifest)
    _write(PACK/"lang/zh_cn.json",{"metadata.name":"gemini","texture.pixel":"像素参考 · 彩虹星","texture.base":"base 原版 · 蓝紫星"})
    _write(PACK/"lang/en_us.json",{"metadata.name":"gemini","texture.pixel":"Pixel rainbow star","texture.base":"Original blue-violet star"})
    report={"main":len(main),"extra":len(extras),"arm":len(arms),"first_person":len(fp),"extra_names":EXTRA_NAMES,"grounding":"Baked from deformed mesh bounds","runtime_expressions":6,"runtime_note":"Head tracking and independent second-order drawstring parent bones. Runtime expressions require game verification; offline poses only show the numeric gait layer."}
    _write(WORK/"reports/animation_inventory.json",report)
    print(json.dumps(report,ensure_ascii=False,indent=2))


if __name__=="__main__":
    build()
