"""输入真实模型与纹理，输出相同标尺的正侧背对照及独立透视渲染，禁止用参考图冒充模型喵。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw
from ysm_engine.renderer import BedrockScene, render_view

WORK=Path(__file__).resolve().parent
ROOT=WORK.parents[1]
sys.path.insert(0,str(WORK))
from reference_analysis import FLOOR, PPU


def _render(scene,width,height,**options):
    """以双倍分辨率渲染真实 cubic，再缩回预览尺寸，只消除几何边缘的显示锯齿喵。"""
    return render_view(scene,width*2,height*2,**options).resize((width,height),Image.Resampling.LANCZOS)


def render() -> None:
    """输入模型包；输出原图/模型/叠图三列，多角度实际几何与包围盒喵。"""
    out=WORK/"renders"
    out.mkdir(parents=True,exist_ok=True)
    pack=ROOT/"models/gemini"
    scene=BedrockScene(pack/"models/main.json",pack/"textures/pixel.png")
    sheet=Image.new("RGB",(1800,768),(240,240,240))
    draw=ImageDraw.Draw(sheet)
    offset=0
    cy=(FLOOR-(65+708)/2)/PPU
    for name,yaw,width,target_x in (("front",0,305,-1/PPU),("side",90,167,0),("back",180,305,0)):
        reference=Image.open(WORK/f"reference/ref_{name}.png").convert("RGB")
        model=_render(scene,width,643,yaw_deg=yaw,pitch_deg=0,target=(target_x,cy,0),distance=1000,ortho_scale=643/PPU,bg_color=(235,235,235),ground_shadow=False,ssao=False)
        model.save(out/f"{name}.png")
        overlay=Image.blend(reference,model,.5)
        overlay.save(out/f"{name}_overlay.png")
        for label,im in (("reference",reference),("model",model)):
            sheet.paste(im,(offset,45))
            draw.text((offset+10,20),name+" / "+label,fill=(30,30,30))
            offset+=width+10
    sheet.crop((0,0,offset,723)).save(out/"orthographic_comparison.png")
    for name,yaw in (("three_quarter",-28),("opposite",28),("rear_quarter",142)):
        # 上游正交渲染仍以有限相机位置剔面；放远相机保持同标尺，避免错误裁掉头顶表面喵。
        _render(scene,600,900,yaw_deg=yaw,pitch_deg=5,target=(0,12.7,0),distance=1000,ortho_scale=28,bg_color=(231,234,239),ssao=True).save(out/f"{name}.png")
    _render(scene,700,700,yaw_deg=-16,pitch_deg=1,target=(0,21.1,-1.0),distance=1000,ortho_scale=10,bg_color=(231,234,239),ssao=False).save(out/"face_detail.png")
    _render(scene,380,700,yaw_deg=-28,pitch_deg=5,target=(0,12.7,0),distance=1000,ortho_scale=28,bg_color=(231,234,239),clay=True).save(out/"clay.png")
    reference=Image.open(WORK/"reference/zoom_head_front.png").convert("RGB")
    head=_render(scene,764,808,yaw_deg=0,pitch_deg=0,target=(1/PPU,(FLOOR-173)/PPU,0),distance=1000,ortho_scale=202/PPU,bg_color=(235,235,235),ground_shadow=False,ssao=False)
    comparison=Image.new("RGB",(2292,840),(242,243,246))
    for index,(label,picture) in enumerate((("REFERENCE",reference),("ACTUAL GEOMETRY",head),("50 / 50 OVERLAY",Image.blend(reference,head,.5)))):
        comparison.paste(picture,(764*index,32))
        ImageDraw.Draw(comparison).text((764*index+12,10),label,fill=(35,40,53))
    comparison.save(out/"head_comparison.png")
    print("Rendered actual geometry to",out)


if __name__=="__main__":
    render()
