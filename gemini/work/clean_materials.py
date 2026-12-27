"""按有限色板生成干净像素材质；参考只指导配色和字样，脸部五官由真实几何制作喵。"""
from __future__ import annotations

import numpy as np
from PIL import Image,ImageDraw

PALETTE={"hood":(37,37,40),"ear_inner":(50,47,65),"cloth":(33,34,35),"sleeve":(33,34,35),"hair":(41,35,51),"skin":(252,232,214),"thigh":(244,214,195),"black_sock":(68,58,57),"white_sock":(228,228,233),"blue":(54,76,151),"piping":(48,69,130),"stripe":(242,246,255)}


def _canvas():
    """输出胸前有限色块图；几何表面以全局 UV 坐标采样，切片间没有独立噪声喵。"""
    im=Image.new("RGB",(512,768),PALETTE["cloth"])
    d=ImageDraw.Draw(im)
    d.polygon([(273,255),(303,281),(350,281),(383,255),(387,310),(363,326),(290,326),(265,309)],fill=(38,39,40))
    d.polygon([(278,280),(302,291),(352,290),(378,280),(373,302),(351,305),(300,301)],fill=(31,32,34))
    d.polygon([(277,312),(308,307),(344,310),(376,309),(370,318),(343,321),(299,317)],fill=(28,29,31))
    d.polygon([(294,281),(306,286),(321,283),(334,286),(340,292),(314,295),(294,290)],fill=(42,43,44))
    d.polygon([(302,319),(315,323),(354,322),(367,326),(344,330),(311,328)],fill=(37,38,39))
    d.rectangle((292,355,310,361),fill=(31,32,34))
    d.rectangle((335,358,365,363),fill=(36,37,38))
    d.polygon([(272,362),(307,365),(350,363),(381,357),(380,374),(355,379),(294,378),(268,374)],fill=(28,29,30))
    d.polygon([(290,384),(363,384),(381,420),(368,427),(278,427),(270,420)],fill=(21,22,24))
    d.polygon([(293,389),(359,389),(374,416),(369,421),(281,421),(277,416)],fill=(31,32,33))
    d.line([(293,389),(281,410)],fill=(39,40,42),width=2)
    d.line([(359,389),(371,410)],fill=(39,40,42),width=2)
    # 5×7 像素字母，逐格生成 Gemini 印字，没有 JPEG 背景或发虚边缘喵。
    glyphs={"G":["01110","10001","10000","10111","10001","10001","01110"],"e":["00000","00000","01110","10001","11111","10000","01110"],"m":["00000","00000","11010","10101","10101","10101","10101"],"i":["00100","00000","01100","00100","00100","00100","01110"],"n":["00000","00000","11110","10001","10001","10001","10001"]}
    x0=284
    for char in "Gemini":
        for row,line in enumerate(glyphs[char]):
            for col,on in enumerate(line):
                if on=="1":
                    x=x0+col*2.45; y=337+row*2.45
                    d.rectangle((round(x),round(y),round(x+1.9),round(y+1.9)),fill=(56,79,151))
        x0+=14.5
    pixels=np.array(im)
    fabric=pixels.max(axis=2)<65
    pixels[fabric]=np.minimum(pixels[fabric].astype(int)+4,255).astype(np.uint8)
    return pixels


CLOTH_FRONT=_canvas()


def material_patch(material,px,py,face="north"):
    """输入材质和参考坐标网格，返回有限色块 RGBA；不含随机噪声、脸部图片或透明孔洞喵。"""
    shape=px.shape
    rgb=np.empty(shape+(3,),dtype=np.uint8)
    rgb[:]=PALETTE[material]
    front=face=="north"
    if material=="cloth":
        if front:
            ix=np.clip(px.astype(int),0,511); iy=np.clip(py.astype(int),0,767)
            rgb=CLOTH_FRONT[iy,ix].copy()
        else:
            rgb[py<299]=(33,34,35)
            rgb[(py>=361)&(py<381)]=(27,28,29)
            rgb[py>413]=(28,29,30)
    elif material=="sleeve":
        rgb[:]=(34,35,36)
        section=np.floor((py-250)/22).astype(int)
        rgb[(section%4)==1]=(31,32,34)
        rgb[(section%4)==3]=(36,37,38)
        fold=(py>364)&(py<377)&((px%55)<30)
        rgb[fold]=(27,28,31)
        rgb[(py>391)&(py<397)]=(30,31,33)
    elif material=="hood":
        rgb[py<117]=(42,42,45)
        rgb[py>231]=(27,27,30)
        if not front:
            rgb[(py>=151)&(py<191)]=(38,38,40)
    elif material=="hair":
        if front:
            band=np.floor((px-259)/18).astype(int)%3
            rgb[band==0]=(40,35,52)
            rgb[band==1]=(44,35,50)
            rgb[band==2]=(35,31,46)
            # 方形反光保持大色块，位置对齐刘海，而非逐像素噪点喵。
            for xa,xb,ya,yb in ((274,280,133,143),(279,285,128,136),(299,303,136,143),(328,337,130,139),(345,349,137,144),(358,365,130,141)):
                rgb[(px>=xa)&(px<xb)&(py>=ya)&(py<yb)]=(70,69,86)
        tip=np.clip(np.floor((py-201)/16),0,3).astype(int)
        for i,color in enumerate(((37,37,63),(38,49,84),(40,61,106),(45,70,122))):
            rgb[(py>=201)&(tip==i)]=color
    elif material in ("skin","thigh"):
        rgb[py<178]=(240,207,186)
        rgb[(py>=446)&(py<456)]=(239,197,178)
        rgb[(py>=456)&(py<463)]=(246,211,190)
        if face in ("east","west"):
            rgb[:]=(239,207,188)
        if material=="thigh":
            rgb[(py>=463)&(py<479)]=(249,221,201)
            rgb[(py>=479)&(py<483)]=(247,215,195)
            rgb[(py>=483)&(py<486)]=(235,196,178)
            rgb[py>=486]=(218,170,156)
    elif material=="blue":
        stripe=np.floor(px/8).astype(int)%2
        rgb[stripe==0]=(57,83,163)
        rgb[stripe==1]=(47,65,129)
    elif material=="stripe":
        # 侧面按 Y 轴画蓝白横条纹，底面/顶面按 Z 轴画前后蓝白条纹，仰视看底面也能清晰呈现规整蓝白条纹喵。
        if face in ("up","down"):
            band=np.broadcast_to((np.linspace(0,8,shape[0],endpoint=False).astype(int)%2)[:,None],shape)
            rgb[band==0]=(244,248,255)
            rgb[band==1]=(92,158,236)
        else:
            band=np.floor((py-420)/5.5).astype(int)%2
            rgb[band==0]=(244,248,255)
            rgb[band==1]=(92,158,236)
            if face in ("east","west"):
                rgb[band==0]=(232,238,248)
                rgb[band==1]=(78,140,218)
    elif material in ("black_sock","white_sock"):
        dark=material=="black_sock"
        colors=((57,49,51),(68,58,58),(79,67,64)) if dark else ((216,217,225),(232,232,237),(241,240,243))
        band=np.floor((px+(4 if face!="north" else 0))/12).astype(int)%5
        rgb[:]=colors[1]
        rgb[band==0]=colors[0]
        rgb[(band>=2)&(band<=3)]=colors[2]
        # 有意安排的大片像素明暗，分段错开而非连续硬条纹，也没有随机噪声喵。
        band_y=np.floor((py-487)/27).astype(int)
        rgb[(band_y%3==1)&(band==3)]=colors[1]
        rgb[(band_y%4==2)&(band==2)]=colors[1]
        rgb[(band_y%4==0)&(band==1)]=colors[2]
        if dark:
            rgb[(py>=487)&(py<497)]=(43,37,40)
            rgb[(py>=497)&(py<507)]=(55,48,50)
            rgb[py>679]=(53,47,49)
        else:
            rgb[(py>=487)&(py<493)]=(237,237,240)
            rgb[(py>=497)&(py<502)]=(197,198,211)
            rgb[(py>=557)&(py<565)]=(216,217,224)
            rgb[py>679]=(235,235,240)
    return np.concatenate((rgb,np.full(shape+(1,),255,dtype=np.uint8)),axis=-1)
