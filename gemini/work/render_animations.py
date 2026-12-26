"""输入真实关键帧与模型，输出姿势检查表、逐帧 GIF 和双色星形对照喵。"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw
from ysm_engine.renderer import BedrockScene, evaluate_animation, render_view

WORK=Path(__file__).resolve().parent
ROOT=WORK.parents[1]
PACK=ROOT/"models/gemini"
sys.path.insert(0,str(WORK))
LABELS=["Smug / hands on hips","Head tilt / teasing","Wink / cheeky","Giggle / hand to mouth","Confident sway","Greeting wave","Arms crossed / pout","Turnaround","Crouch / curious"]


def _frame(scene,animations,name,t,width=340,height=540,yaw=-18,face=False):
    """输入剪辑时间，返回真实变形网格的渲染；hold_on_last_frame 保持末帧喵。"""
    clip=animations["animations"][name]
    if isinstance(clip.get("loop"),str):
        animations={"animations":{name:{**clip,"loop":False}}}
    pose=evaluate_animation(animations,name,t)
    target=(0,21 if face else 12.5,-1 if face else 0)
    scale=11 if face else 28
    if name in ("swim","climb","climbing","elytra_fly"):
        low,high=scene.compute_bounds(pose)
        target=tuple((low+high)*.5)
        scale=max(float(high[1]-low[1])*1.2,float(high[2]-low[2])*height/width*1.15)
        yaw=-58
    # 超采样只抗锯齿几何边界；输入始终是实际网格和关键帧，没有混入参考图喵。
    return render_view(scene,width*2,height*2,yaw_deg=yaw,pitch_deg=3,distance=1000,target=target,ortho_scale=scale,anim_pose=pose,bg_color=(233,236,241),ssao=False).resize((width,height),Image.Resampling.LANCZOS)


def render(animated=False):
    """输出全部表情/姿势和基础动作证据；可选生成动画 GIF 供用户直接播放喵。"""
    out=WORK/"renders"
    out.mkdir(parents=True,exist_ok=True)
    scene=BedrockScene(PACK/"models/main.json",PACK/"textures/pixel.png")
    main=json.loads((PACK/"animations/main.animation.json").read_text(encoding="utf-8"))
    extra=json.loads((PACK/"animations/extra.animation.json").read_text(encoding="utf-8"))
    sheet=Image.new("RGB",(1020,1710),(246,247,249))
    for i,name in enumerate(extra["animations"]):
        im=_frame(scene,extra,name,.6)
        im.save(out/f"{name}.png")
        x=(i%3)*340; y=(i//3)*570
        sheet.paste(im,(x,y+26))
        ImageDraw.Draw(sheet).text((x+9,y+8),f"{name} / {LABELS[i]}",fill=(35,40,53))
    sheet.save(out/"expressions_and_poses.png")
    motion_names=["idle","walk","run","sneaking","sit","swim","climb","jump","ladder_up"]
    motions=Image.new("RGB",(960,1530),(246,247,249))
    for i,name in enumerate(motion_names):
        im=_frame(scene,main,name,.2,320,480,yaw=-35)
        x=(i%3)*320; y=(i//3)*510
        motions.paste(im,(x,y+25))
        ImageDraw.Draw(motions).text((x+8,y+8),name,fill=(35,40,53))
    motions.save(out/"base_animation_poses.png")
    expression=Image.new("RGB",(1280,430),(246,247,249))
    for i,name in enumerate(("extra0","extra2","extra3","extra6")):
        im=_frame(scene,extra,name,.6,320,400,yaw=0,face=True)
        expression.paste(im,(320*i,26))
        ImageDraw.Draw(expression).text((320*i+8,8),name,fill=(35,40,53))
    expression.save(out/"face_expressions.png")
    alt=BedrockScene(PACK/"models/main.json",PACK/"textures/base.png")
    variants=Image.new("RGB",(1000,520),(246,247,249))
    for i,(sc,name) in enumerate(((scene,"Pixel reference / rainbow"),(alt,"Base reference / blue-violet"))):
        im=_frame(sc,extra,"extra0",0,500,490,yaw=0,face=True)
        variants.paste(im,(i*500,26))
        ImageDraw.Draw(variants).text((i*500+8,8),name,fill=(35,40,53))
    variants.save(out/"star_variants.png")
    from render_first_person import render as render_first_person
    render_first_person()
    if animated:
        for name,data in (("extra0",extra),("extra2",extra),("extra3",extra),("extra4",extra),("extra5",extra),("extra7",extra),("walk",main),("run",main),("idle",main)):
            duration=float(data["animations"][name]["animation_length"])
            count=max(12,round(duration*12))
            frames=[_frame(scene,data,name,i*duration/count,320,480,yaw=-22) for i in range(count)]
            frames[0].save(out/f"{name}.gif",save_all=True,append_images=frames[1:],duration=round(duration*1000/count),loop=0,disposal=2)
            print("Animated:",name,flush=True)
    print("Pose and expression renders:",out)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--animated",action="store_true")
    render(parser.parse_args().animated)
