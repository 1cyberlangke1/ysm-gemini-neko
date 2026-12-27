"""输入参考图与当前真实模型，输出轮廓/颜色差异及动画端点和接地证据喵。"""
from __future__ import annotations

import json
import itertools
import sys
from pathlib import Path

import numpy as np
from PIL import Image,ImageDraw
from ysm_engine.renderer import BedrockScene,evaluate_animation,render_view

WORK=Path(__file__).resolve().parent
ROOT=WORK.parents[1]
# 只导入工作区同级测量模块，隔离于用户全局 Python 模块喵。
sys.path.insert(0,str(WORK))
from reference_analysis import FLOOR,PPU,FRONT_PARTS,SIDE_LEG
from motion_geometry import FrontSurface,PoseGeometry,box_overlap


# 基岩动画插值模式也是字符串，不能误判成需要游戏执行的 Molang 表达式喵。
_INTERPOLATION_MODES={"catmullrom","linear","step","smooth"}


def _contains_expression(value):
    """识别变换通道中的 Molang 字符串，避免上游将不支持的表达式回退为零后产生假通过喵。"""
    if isinstance(value,str):
        return value.strip().lower() not in _INTERPOLATION_MODES
    if isinstance(value,list):
        return any(_contains_expression(item) for item in value)
    if isinstance(value,dict):
        return any(_contains_expression(item) for key,item in value.items() if key!="lerp_mode")
    return False


def _runtime_channels(clip):
    """返回需要目标游戏执行的骨骼变换通道名称喵。"""
    return [f"{bone}.{channel}" for bone,tracks in clip.get("bones",{}).items() for channel in ("rotation","position","scale") if _contains_expression(tracks.get(channel))]


def visual_metrics():
    """输出同标尺轮廓 IoU 与前景色差；白袜使用显式轮廓辅助分割并在报告中说明喵。"""
    pack=ROOT/"models/gemini"
    scene=BedrockScene(pack/"models/main.json",pack/"textures/pixel.png")
    report={}
    cy=(FLOOR-386.5)/PPU
    for name,yaw,width,left,target_x in (("front",0,305,175,-1/PPU),("side",90,167,607,0),("back",180,305,887,0)):
        ref=np.array(Image.open(WORK/f"reference/ref_{name}.png").convert("RGB"))
        model=np.array(render_view(scene,width,643,yaw_deg=yaw,pitch_deg=0,target=(target_x,cy,0),distance=1000,ortho_scale=643/PPU,bg_color=(255,0,255),ground_shadow=False,ssao=False))
        rgb=ref.astype(int)
        ref_mask=(rgb.min(axis=2)<205)|((rgb.max(axis=2)-rgb.min(axis=2))>10)
        white=Image.new("L",(width,643))
        if name=="front":
            pts=[(x-left,y-65) for x,y in FRONT_PARTS["stocking_l"]]
        elif name=="side":
            pts=[(x-left,y-65) for x,y in SIDE_LEG if y>=446]
        else:
            pts=[(1039.5-(x-326.5)-left,y-65) for x,y in FRONT_PARTS["stocking_l"]]
        ImageDraw.Draw(white).polygon(pts,fill=255)
        ref_mask|=np.array(white)>0
        ref_mask[633:]=False
        model_mask=np.any(model!=[255,0,255],axis=2)
        intersection=ref_mask&model_mask
        union=ref_mask|model_mask
        error=np.abs(ref.astype(float)-model.astype(float)).mean(axis=2)
        outline=np.zeros_like(ref); outline[:]=[242,243,246]
        outline[intersection]=[76,129,123]
        outline[ref_mask&~model_mask]=[226,76,86]
        outline[model_mask&~ref_mask]=[67,118,226]
        Image.fromarray(outline).save(WORK/f"renders/{name}_silhouette_diff.png")
        report[name]={"silhouette_iou":float(intersection.sum()/max(1,union.sum())),"overlap_rgb_mean_absolute_error":float(error[intersection].mean()),"overlap_pixels_within_12_rgb_mean":float((error[intersection]<=12).mean()),"reference_pixels":int(ref_mask.sum()),"model_pixels":int(model_mask.sum()),"segmentation_note":"Background/color threshold plus manually traced white stocking; not a claim of exact pixel equality."}
    (WORK/"reports/visual_metrics.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    return report


def animation_metrics():
    """采样循环端点的世界矩阵与支撑脚离地量，记录所有剪辑的非有限变换和接缝喵。"""
    pack=ROOT/"models/gemini"
    scene=BedrockScene(pack/"models/main.json",pack/"textures/pixel.png")
    geometry=PoseGeometry(scene)
    report={"clips":[],"errors":[],"unverified_molang_channels":[],"notes":["Numeric keyframe evaluation; live Minecraft transitions and equipment rendering still require runtime verification."]}
    for filename in ("main","extra","arm","fp.arm"):
        data=json.loads((pack/f"animations/{filename}.animation.json").read_text(encoding="utf-8"))
        for name,clip in data["animations"].items():
            duration=float(clip.get("animation_length",1))
            channels=_runtime_channels(clip)
            if channels:
                report["unverified_molang_channels"].extend(f"{filename}/{name}/{channel}" for channel in channels)
                report["clips"].append({"file":filename,"name":name,"runtime_status":"not_executed_offline","unverified_molang_channels":channels})
                continue
            unloop={"animations":{name:{**clip,"loop":False}}}
            start=scene.compute_bone_transforms(evaluate_animation(unloop,name,0))
            end=scene.compute_bone_transforms(evaluate_animation(unloop,name,duration))
            seam=max(float(np.abs(start[b][0]-end[b][0]).max()) for b in start)
            item={"file":filename,"name":name,"duration":duration,"loop":clip.get("loop"),"loop_matrix_max_delta":seam}
            if clip.get("loop") is True and seam>.002:
                report["errors"].append(f"{filename}/{name}: loop seam {seam:.5f}")
            if filename=="extra" or name in ("idle","walk","run","sneaking","sneak","climb","climbing"):
                floors=[]
                for t in np.linspace(0,duration,25,endpoint=False):
                    pose=evaluate_animation(data,name,float(t))
                    low,high=geometry.bounds(pose)
                    floors.append(float(low[1]))
                    if not np.isfinite(low).all() or not np.isfinite(high).all():
                        report["errors"].append(f"{filename}/{name}: nonfinite geometry")
                item["floor_min_units"]=min(floors)
                item["floor_max_units"]=max(floors)
                # 行走、攀爬和官方轮盘动作会抬脚或跳跃，只检查不穿地；待机与潜行站立要求双脚贴地喵。
                if min(floors)<-.06:
                    report["errors"].append(f"{filename}/{name}: floor min {min(floors):.4f}")
                if filename=="main" and name in ("idle","sneaking") and max(floors)>.10:
                    report["errors"].append(f"{filename}/{name}: floor max {max(floors):.4f}")
            report["clips"].append(item)
    (WORK/"reports/animation_metrics.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    return {"clips":len(report["clips"]),"errors":report["errors"],"unverified_molang_channels":report["unverified_molang_channels"]}


def _cord_samples(geometry):
    """在真实抽绳方块的四条纵边及中心线取样，输出每根绳骨的绑定局部坐标喵。"""
    samples={}
    bind=geometry.scene.compute_bone_transforms()
    for bone in ("DrawstringRight","DrawstringLeft","DrawstringRightLower","DrawstringLeftLower"):
        points=[]
        for center,axes,half in geometry.boxes(bone):
            longest=int(np.argmax(half))
            others=[index for index in range(3) if index!=longest]
            for offset in ((0,0),*itertools.product((-1,1),repeat=2)):
                for along in np.linspace(-1,1,17):
                    local=np.zeros(3)
                    local[longest]=along*half[longest]
                    local[others[0]]=offset[0]*half[others[0]]
                    local[others[1]]=offset[1]*half[others[1]]
                    points.append(center+axes@local)
        inverse=np.linalg.inv(bind[bone][0])
        samples[bone]=np.array(points)@inverse[:3,:3].T+inverse[:3,3]
    return samples


def _neck_overlap(geometry,pose):
    """比较真实 Head 与 AllHead 上单个颈部方块的旋转方块，返回最深的一处连接量喵。"""
    return max(box_overlap(neck,head) for neck in geometry.boxes("AllHead",pose) for head in geometry.boxes("Head",pose))


def _cord_clearance(scene,surface,samples,pose):
    """将当帧绳段还原到身体局部空间，测量自由段到真实衣面的最小间隙与有效取样数喵。"""
    transforms=scene.compute_bone_transforms(pose)
    inverse=np.linalg.inv(transforms["Body"][0])
    collected=[]
    for bone,points in samples.items():
        matrix=transforms[bone][0]
        world=points@matrix[:3,:3].T+matrix[:3,3]
        local=world@inverse[:3,:3].T+inverse[:3,3]
        collected.append(local[local[:,1]<(FLOOR-268)/PPU])
    clearances=surface.clearance(np.concatenate(collected))
    finite=clearances[np.isfinite(clearances)]
    return (float(finite.min()) if len(finite) else float("inf")),len(finite)


def _attachment_metrics():
    """逐帧检查头颈连接、自由绳段与胸部间隙，并额外采样抬头低头及左右转头边界喵。"""
    pack=ROOT/"models/gemini"
    scene=BedrockScene(pack/"models/main.json",pack/"textures/pixel.png")
    geometry=PoseGeometry(scene)
    surface=FrontSurface(scene,"Body")
    samples=_cord_samples(geometry)
    body_connection=max(box_overlap(neck,body) for neck in geometry.boxes("AllHead") for body in geometry.boxes("Body"))
    report={"sample_fps":24,"neck_body_overlap_units":body_connection,"frames":0,"gaze_samples":0,"spring_envelope_samples":0,"unverified_runtime_clips":[],"minimum_neck_overlap_units":float("inf"),"minimum_cord_clearance_units":float("inf"),"surface_hits":0,"clips":[],"errors":[],"scope":"Exported geometry and numeric clips; sampled gaze +/-30 pitch, +/-50 yaw and cord spring pitch [-3,0], roll +/-0.45. Upper 4 reference pixels at drawstring eyelets are attachment contact. No claim of live game transitions or runtime Molang execution."}
    if body_connection<=0:
        report["errors"].append("Neck does not intersect the body geometry")
    for filename in ("main","extra"):
        data=json.loads((pack/f"animations/{filename}.animation.json").read_text(encoding="utf-8"))
        for name,clip in data["animations"].items():
            if _runtime_channels(clip):
                report["unverified_runtime_clips"].append(filename+"/"+name)
                continue
            duration=float(clip.get("animation_length",1))
            count=max(2,round(duration*24))
            worst_neck=float("inf"); worst_cord=float("inf"); worst_time=0.0
            for index in range(count+1):
                time=duration*index/count
                pose=evaluate_animation(data,name,time)
                margin=_neck_overlap(geometry,pose)
                worst_neck=min(worst_neck,margin)
                clearance,hits=_cord_clearance(scene,surface,samples,pose)
                report["surface_hits"]+=hits
                if clearance<worst_cord:
                    worst_cord=clearance; worst_time=time
                if index in {0,count//4,count//2,3*count//4,count}:
                    for pitch,yaw in itertools.product((-45,-25,0,25,45),(-50,0,50)):
                        # 游戏会自动给 Head 组叠加视角跟随旋转；在动画自身 Head 旋转上相加，模拟实机俯视/仰视喵。
                        base=pose.get("Head",{}).get("rotation",np.zeros(3))
                        looking=dict(pose)
                        looking["Head"]={"rotation":np.asarray(base,dtype=float)+np.array([pitch,yaw,0],dtype=float)}
                        worst_neck=min(worst_neck,_neck_overlap(geometry,looking))
                        report["gaze_samples"]+=1
                    for pitch,roll in itertools.product((-3,0),(-.45,0,.45)):
                        sprung=dict(pose)
                        for side,sign in (("Right",1),("Left",-1)):
                            sprung["Drawstring"+side+"Physics"]={"rotation":np.array([pitch,0,sign*roll])}
                        clearance,hits=_cord_clearance(scene,surface,samples,sprung)
                        report["surface_hits"]+=hits
                        if clearance<worst_cord:
                            worst_cord=clearance; worst_time=time
                        report["spring_envelope_samples"]+=1
                report["frames"]+=1
            item={"file":filename,"name":name,"frames":count+1,"minimum_neck_overlap_units":worst_neck,"minimum_cord_clearance_units":worst_cord,"worst_cord_time":worst_time}
            report["clips"].append(item)
            report["minimum_neck_overlap_units"]=min(report["minimum_neck_overlap_units"],worst_neck)
            report["minimum_cord_clearance_units"]=min(report["minimum_cord_clearance_units"],worst_cord)
            if worst_neck<=0:
                report["errors"].append(f"{filename}/{name}: head-neck gap {worst_neck:.5f} units")
            if not np.isfinite(worst_cord) or worst_cord<-.001:
                report["errors"].append(f"{filename}/{name}: cord/body clearance {worst_cord:.5f} units at {worst_time:.3f}s")
    (WORK/"reports/attachment_metrics.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    return {key:value for key,value in report.items() if key not in ("clips","scope")}


if __name__=="__main__":
    print(json.dumps({"visual":visual_metrics(),"animation":animation_metrics(),"attachments":_attachment_metrics()},indent=2))
