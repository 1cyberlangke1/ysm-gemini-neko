"""在工作区生成 YSM 压缩包及可编辑工程，修正固定版本上游导出的动画轴向并记录校验和喵。"""
from __future__ import annotations

import hashlib
import json
import math
import shutil
from datetime import datetime
from pathlib import Path

from ysm_engine.export_bbmodel import export_bbmodel
from ysm_engine.package import package_all

WORK=Path(__file__).resolve().parent
ROOT=WORK.parents[1]
PACK=ROOT/"models/gemini"
AUTHORS=["GPT-6-Astra","gemini-4-neon","deepseek-v4.1-flash"]
AUTHOR=", ".join(AUTHORS)


def _negative(value):
    """输入数字或单表达式 Molang，输出保持运算优先级的相反数，拒绝非有限数字喵。"""
    try:
        number=float(value)
    except (TypeError,ValueError):
        if not isinstance(value,str) or not value.strip():
            raise ValueError("动画轴向必须是数字或非空 Molang 表达式喵") from None
        return f"-({value})"
    if not math.isfinite(number):
        raise ValueError("动画不能包含无穷或 NaN 喵")
    return str(-number) if number else "0"


def _correct_project(project,geometry):
    """输入上游 .bbmodel 对象及原始几何，修正动画符号并保留精确脚底/耳尖端点，返回修正数量喵。"""
    names=[animation["name"] for animation in project.get("animations",[])]
    if len(names)!=len(set(names)):
        raise ValueError("工程含重名动画，第一人称剪辑必须放入独立工程喵")
    corrected=0
    for animation in project.get("animations",[]):
        for animator in animation.get("animators",{}).values():
            for keyframe in animator.get("keyframes",[]):
                channel=keyframe["channel"]
                axes=("x","y") if channel=="rotation" else (("x",) if channel=="position" else ())
                # 官方 Bedrock 动画导入器对旋转 X/Y、位移 X 取反；包内原始动画保留 Bedrock 坐标喵。
                for point in keyframe.get("data_points",[]):
                    for axis in axes:
                        point[axis]=_negative(point[axis])
                        corrected+=1
    cubes=[cube for bone in geometry["minecraft:geometry"][0]["bones"] for cube in bone.get("cubes",[])]
    if len(cubes)!=len(project["elements"]):
        raise ValueError("导出工程的 cubic 数量与源模型不一致喵")
    for element,cube in zip(project["elements"],cubes):
        horizontal,vertical,depth=cube["origin"]
        width,height,length=cube["size"]
        element["from"]=[-horizontal-width,vertical,depth]
        element["to"]=[-horizontal,vertical+height,depth+length]
    project["credit"]=AUTHOR
    return corrected


def _export_project(geometry_path,texture_path,animation_paths,destination):
    """复用本地上游导出器，再按官方坐标契约修正当前产物；第三方工具源码保持不动喵。"""
    export_bbmodel(geometry_path,texture_path,destination,animation_paths,model_name="gemini")
    project=json.loads(destination.read_text(encoding="utf-8"))
    geometry=json.loads(geometry_path.read_text(encoding="utf-8"))
    corrected=_correct_project(project,geometry)
    destination.write_text(json.dumps(project,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    return {"file":destination.name,"elements":len(project["elements"]),"animations":len(project["animations"]),"corrected_animation_components":corrected}


def package():
    """输出带时间戳的新交付目录、三个独立工程及可加载 zip，避免改写可能已在 GUI 打开的工程喵。"""
    destination=ROOT/"gemini/dist"/datetime.now().strftime("review-%Y%m%d-%H%M%S")
    destination.mkdir(parents=True,exist_ok=False)
    archive,_=package_all(PACK,destination,export_bb=False)
    stable=ROOT/"gemini/dist/gemini.zip"
    shutil.copyfile(archive,stable)
    clips=[PACK/f"animations/{name}.animation.json" for name in ("main","extra","arm")]
    projects=[]
    for texture,filename in (("pixel","gemini.bbmodel"),("base","gemini-base.bbmodel")):
        projects.append(_export_project(PACK/"models/main.json",PACK/f"textures/{texture}.png",clips,destination/filename))
    projects.append(_export_project(PACK/"models/arm.json",PACK/"textures/pixel.png",[PACK/"animations/fp.arm.animation.json"],destination/"gemini-arms.bbmodel"))
    files=[archive,*[destination/project["file"] for project in projects]]
    report={"model":"gemini","author":AUTHOR,"authors":AUTHORS,"directory":str(destination),"status":"review_build_runtime_unverified","stable_archive":{"path":str(stable.relative_to(ROOT)).replace("\\","/"),"sha256":hashlib.sha256(stable.read_bytes()).hexdigest()},"projects":projects,"files":[{"name":path.name,"bytes":path.stat().st_size,"sha256":hashlib.sha256(path.read_bytes()).hexdigest()} for path in files],"input_sha256":{path.relative_to(PACK).as_posix():hashlib.sha256(path.read_bytes()).hexdigest() for path in sorted(PACK.rglob("*")) if path.is_file()},"coordinate_reference":"https://github.com/JannisX11/blockbench/blob/master/js/formats/bedrock/bedrock_animation.js"}
    text=json.dumps(report,ensure_ascii=False,indent=2)+"\n"
    (destination/"delivery.json").write_text(text,encoding="utf-8")
    (WORK/"reports/latest_delivery.json").write_text(text,encoding="utf-8")
    print(text)
    return report


if __name__=="__main__":
    package()
