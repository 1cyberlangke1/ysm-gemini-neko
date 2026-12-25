"""输入三视图，构建有真实厚度和关节的 gemini 立方骨骼模型与两套星形配色喵。"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image

WORK = Path(__file__).resolve().parent
# -I 隔离执行关闭隐式脚本目录；只加入本工作区的固定同级模块目录喵。
sys.path.insert(0, str(WORK))
from reference_analysis import BACK_X, FLOOR, FRONT_PARTS, FRONT_X, HEIGHT, PPU, ROOT, SIDE_EAR, SIDE_HOOD, SIDE_LEG, SIDE_TORSO, SIDE_Z
from clean_materials import PALETTE,material_patch
from ysm_engine import YSMModel
from ysm_engine.renderer import BedrockScene, bedrock_rot_matrix, render_view

PACK = ROOT / "models/gemini"
MATERIAL = PALETTE


def _world(x: float, y: float, side_x: float = SIDE_Z) -> tuple[float,float,float]:
    """输入正视图像素与侧视图深度，输出 Bedrock 脚底为零的世界坐标喵。"""
    return ((x-FRONT_X)/PPU, (FLOOR-y)/PPU, (side_x-SIDE_Z)/PPU)


def _span(poly: list, y: float) -> tuple[float,float] | None:
    """输入闭合轮廓与扫描高度，返回横截面左右交点；空截面返回 None 喵。"""
    crossings=[]
    for (ax,ay),(bx,by) in zip(poly,poly[1:]+poly[:1]):
        if min(ay,by) <= y < max(ay,by):
            crossings.append(ax+(y-ay)*(bx-ax)/(by-ay))
    return (min(crossings),max(crossings)) if crossings else None


def _paint_face(face: str, w: int, h: int, origin: tuple, size: tuple, material: str, modes: dict | None = None, transform=None) -> np.ndarray:
    """输入可编辑立方体的面，输出按三视图投射的纹理块；不可见面使用同材质颜色喵。"""
    ox,oy,oz=origin
    dx,dy,dz=size
    u,v=np.meshgrid((np.arange(w)+.5)/w,(np.arange(h)+.5)/h)
    if face=="north": x,y,z=ox+u*dx,oy+(1-v)*dy,np.full_like(u,oz)
    elif face=="south": x,y,z=ox+(1-u)*dx,oy+(1-v)*dy,np.full_like(u,oz+dz)
    elif face=="west": x,y,z=np.full_like(u,ox+dx),oy+(1-v)*dy,oz+u*dz
    elif face=="east": x,y,z=np.full_like(u,ox),oy+(1-v)*dy,oz+(1-u)*dz
    else:
        patch=np.empty((h,w,4),dtype=np.uint8)
        patch[:]=(*MATERIAL[material],255)
        return patch
    if transform is not None:
        matrix,pivot=transform
        # 引擎使用 X 反向的右手坐标，先转换再绕 pivot 旋转，最后回到 Bedrock 投影坐标喵。
        points=np.stack((-x,y,z),axis=-1)
        points=(points-pivot)@matrix.T+pivot
        x,y,z=-points[:,:,0],points[:,:,1],points[:,:,2]
    py=FLOOR-y*PPU
    mode=(modes or {}).get(face,face)
    if mode=="solid":
        patch=np.empty((h,w,4),dtype=np.uint8); patch[:]=(*MATERIAL[material],255); return patch
    if mode=="north": px=FRONT_X+x*PPU
    elif mode=="south": px=BACK_X-x*PPU
    else: px=SIDE_Z+z*PPU
    # 不再投射参考照片；材质来自有限色板，避免 JPEG 噪点、烘焙五官与脏边喵。
    return material_patch(material,px,py,mode)


class _Gemini:
    """以成熟 YSMModel 负责骨架、UV 装箱与导出，本类只描述角色几何喵。"""

    def __init__(self):
        self.model=YSMModel(identifier="geometry.gemini",texture_width=2048,texture_height=2048,texels_per_unit=PPU,visible_bounds_width=2.4,visible_bounds_height=2.2,visible_bounds_offset=(0,.8,0))
        self.star_uv=[]
        self.parts=[]

    def bone(self,name,parent,x,y,z=SIDE_Z):
        """输入骨名、父级和参考枢轴，创建唯一可动画骨骼喵。"""
        self.model.add_bone(name,parent,pivot=_world(x,y,z))

    def solid(self,bone,left,top,right,bottom,zfront,zback,color,name=None,rotation=None):
        """用实心有厚度的小立方体制作五官或缝线，颜色为纯色材质而非图片面片喵。"""
        origin=_world(left,bottom,zfront)
        size=((right-left)/PPU,(bottom-top)/PPU,(zback-zfront)/PPU)
        return self.model.add_cube(bone,origin,size,solid_color=color,face_dims_override={f:(2,2) for f in ("north","south","east","west","up","down")},rotation=rotation,name=name)

    def limb_box(self,bone,start,end,width,zfront,zback,material,name):
        """输入肢体轴端点，输出沿轴旋转的一整段实体，消除横切碎片与袖口交叠喵。"""
        ax,ay=start; bx,by=end
        length=math.hypot(bx-ax,by-ay)
        cx,cy=(ax+bx)*.5,(ay+by)*.5
        pivot=np.array(_world(cx,cy,(zfront+zback)*.5))
        origin=(pivot[0]-width/PPU/2,pivot[1]-length/PPU/2,(zfront-SIDE_Z)/PPU)
        size=(width/PPU,length/PPU,(zback-zfront)/PPU)
        rotation=[0,0,math.degrees(math.atan2(ax-bx,by-ay))]
        transform=(bedrock_rot_matrix(rotation),np.array([-pivot[0],pivot[1],pivot[2]]))
        return self.model.add_cube(bone,origin,size,pivot=pivot,rotation=rotation,name=name,face_painter=lambda f,w,h:_paint_face(f,w,h,origin,size,material,None,transform),face_dims_override={"up":(3,3),"down":(3,3)})

    def tapered_limb(self,bone,start,end,width0,width1,zfront,zback,material,name):
        """用轴向连续小段构造微锥形袖筒，入口与出口宽度渐变，避免肘部突然鼓出喵。"""
        start=np.array(start,dtype=float); end=np.array(end,dtype=float)
        count=max(2,math.ceil(float(np.linalg.norm(end-start))/9))
        for i in range(count):
            ta,tb=i/count,(i+1)/count
            a=start+(end-start)*ta; b=start+(end-start)*tb
            width=width0+(width1-width0)*(ta+tb)*.5
            self.limb_box(bone,a,b,width,zfront,zback,material,name+str(i))

    def cube(self,bone,left,top,right,bottom,zfront,zback,material,*,modes=None,keep=None,name=None):
        """输入图像标尺边界与深度，创建有体积立方体，并保持原图每面 UV 朝向喵。"""
        origin=_world(left,bottom,zfront)
        size=((right-left)/PPU,(bottom-top)/PPU,(zback-zfront)/PPU)
        if min(size)<0 or size[0]<.0001 or size[1]<.0001:
            raise ValueError(f"Invalid cube bounds: {name or bone}")
        c=self.model.add_cube(bone,origin,size,name=name,face_painter=lambda f,w,h:_paint_face(f,w,h,origin,size,material,modes),face_dims_override={"up":(2,2),"down":(2,2)})
        if keep:
            c["uv"]={f:uv for f,uv in c["uv"].items() if f in keep}
        self.parts.append({"name":name or bone,"bone":bone,"bounds_px":[float(v) for v in (left,top,right,bottom,zfront,zback)]})
        return c

    def prism(self,bone,poly,depth,material,*,ymin=None,ymax=None,step=4,modes=None,solid_color=None):
        """输入正面轮廓与侧面深度函数，按像素层生成可编辑的实体截面喵。"""
        # 轮廓分辨率不大于参考图两像素，减少斜视台阶而不改变像素纹理本身喵。
        step=min(step,2)
        y0=max(min(p[1] for p in poly),ymin if ymin is not None else -1e9)
        y1=min(max(p[1] for p in poly),ymax if ymax is not None else 1e9)
        for top in np.arange(y0,y1,step):
            bottom=min(top+step,y1)
            span=_span(poly,(top+bottom)*.5)
            if not span: continue
            z=depth((top+bottom)*.5) if callable(depth) else depth
            if not z: continue
            # 相邻截面宽度与深度不同，上下盖的外露部分必须保留，否则斜视会透出背景喵。
            if solid_color:
                self.solid(bone,span[0],top,span[1],bottom,z[0],z[1],solid_color)
            else:
                self.cube(bone,span[0],top,span[1],bottom,z[0],z[1],material,modes=modes)

    def skeleton(self):
        """输出主骨、肘膝腕踝、衣摆、发束、兜帽与装备定位组，所有坐标与参考同标尺喵。"""
        self.bone("All",None,FRONT_X,FLOOR)
        self.bone("Waist","All",FRONT_X,441)
        self.bone("Body","Waist",FRONT_X,378)
        self.bone("AllHead","Body",FRONT_X,251)
        self.bone("Head","AllHead",FRONT_X,240)
        self.bone("ViewLocator","Head",FRONT_X,193,618)
        for side,sgn in (("Right",-1),("Left",1)):
            self.bone(side+"Arm","Body",FRONT_X+sgn*64.5,255,690)
            self.bone(side+"ForeArm",side+"Arm",FRONT_X+sgn*87,338,690)
            self.bone(side+"ElbowFabric",side+"Arm",FRONT_X+sgn*87,338,690)
            self.bone(side+"Hand",side+"ForeArm",FRONT_X+sgn*112,425,686)
            self.bone(side+"HandLocator",side+"Hand",FRONT_X+sgn*115,438,681)
            self.bone(side+"Leg","Waist",FRONT_X+sgn*35,450,690)
            self.bone(side+"LowerLeg",side+"Leg",FRONT_X+sgn*35,560,685)
            self.bone(side+"Foot",side+"LowerLeg",FRONT_X+sgn*35,669,684)
            self.bone(side+"ShoulderLocator","Body",FRONT_X+sgn*53,251,690)
        for name,y,z in (("ElytraLocator",266,728),("BackpackLocator",307,727),("RifleLocator",319,730)):
            self.bone(name,"Body",FRONT_X,y,z)
        for name,parent,x,y,z in (("Hood","Head",FRONT_X,220,690),("EarRight","Head",271,137,686),("EarLeft","Head",383,137,686),("Hair","Head",FRONT_X,134,623),("BangsCenter","Hair",327,121,618),("BangsRight","Hair",283,127,620),("BangsLeft","Hair",365,127,620),("HairRight","Hair",267,184,627),("HairLeft","Hair",384,184,627),("HoodieHem","Waist",FRONT_X,385,691),("DrawstringRight","Body",290,265,641),("DrawstringLeft","Body",364,265,641),("Star","Hair",376,149,615)):
            self.bone(name,parent,x,y,z)
        for name,x,y in (("EyeRightClosed",294,194),("EyeLeftClosed",356,194),("MouthSmile",326,220),("MouthTaunt",326,220),("MouthOpen",326,220),("MouthPout",326,220),("Nose",327,208),("CheekRight",292,211),("CheekLeft",361,211)):
            self.bone(name,"Head",x,y,621)
        for side,cx in (("Right",295),("Left",357)):
            self.bone("Eye"+side,"Head",cx,195,620)
            for suffix in ("White","Iris","Lash"):
                self.bone("Eye"+side+suffix,"Eye"+side,cx,195,620)
            self.bone("Brow"+side,"Head",cx,179,620)

    def body(self):
        """按三视图创建衣服、左右不对称袜子与分段四肢，保留动画关节喵。"""
        neck=[(307,231),(347,231),(347,247),(364,254),(327,276),(288,254),(307,247)]
        self.prism("Body",neck,(642,704),"skin",step=3,modes={"south":"solid","east":"solid","west":"solid"})
        self.prism("Body",FRONT_PARTS["torso"],lambda y:_span(SIDE_TORSO,min(437,max(249,y))),"cloth",ymax=383)
        self.prism("HoodieHem",FRONT_PARTS["torso"],lambda y:_span(SIDE_TORSO,y),"cloth",ymin=383)
        self.prism("HoodieHem",FRONT_PARTS["hem"],(643,730),"blue",step=5)
        for side,key in (("Right","r"),("Left","l")):
            mirror=lambda p:(p[0] if key=="r" else 2*FRONT_X-p[0],p[1])
            self.tapered_limb(side+"Arm",mirror((261,256)),mirror((238,338)),40.5,48.0,665,717,"sleeve",side+"UpperSleeve")
            self.tapered_limb(side+"ForeArm",mirror((238,338)),mirror((216,409)),48.0,49.0,664.5,718,"sleeve",side+"LowerSleeve")
            self.limb_box(side+"ForeArm",mirror((216,409)),mirror((212,423)),49.5,663.5,718.5,"blue",side+"RibbedCuff")
            self.limb_box(side+"Hand",mirror((212,423.5)),mirror((205,450)),40.5,665,713,"skin",side+"HandSolid")
            elbow=FRONT_X+(-87 if key=="r" else 87)
            # 关节内衬在自然垂手时藏于袖内，弯肘时填补两刚性截面的夹角喵。
            elbow_outline=[(elbow+19*math.cos(a),338+19*math.sin(a)) for a in np.linspace(0,math.tau,12,endpoint=False)]
            self.prism(side+"ElbowFabric",elbow_outline,(667,715),"cloth",step=2,modes={f:"solid" for f in ("north","south","east","west")})
            self._thigh(side,key)
            material="black_sock" if key=="r" else "white_sock"
            poly=FRONT_PARTS["stocking_"+key]
            for bone,y0,y1 in ((side+"Leg",487,560),(side+"LowerLeg",560,668),(side+"Foot",668,697)):
                self.prism(bone,poly,lambda y:_span(SIDE_LEG,y),material,ymin=y0,ymax=y1,step=4)
            knee=FRONT_X+(-35 if key=="r" else 35)
            self.cube(side+"LowerLeg",knee-15,551,knee+15,570,663,703,material,modes={"north":"solid","south":"solid"},name=side+"KneeLining")

    def _thigh(self,side,key):
        """袜口上方半单位内做轻微外鼓与压入，输出实几何轮廓和独立压痕着色喵。"""
        poly=FRONT_PARTS["thigh_"+key]
        for top in np.arange(446,488,2):
            y=top+1
            a,b=_span(poly,min(y,486.9))
            # 最高外鼓不足 1.3px，袜口收紧 1.2px，避免夸张改变参考的腿型喵。
            swell=1.3*math.exp(-((y-480)/4.5)**2)-1.2*math.exp(-((y-487)/1.8)**2)
            a-=swell; b+=swell
            zfront,zback=_span(SIDE_LEG,y)
            zfront-=swell*.6; zback+=swell*.7
            self.cube(side+"Leg",a,top,b,top+2,zfront,zback,"thigh",name=side+"StockingPressureContour")

    def head(self):
        """创建带空腔的猫耳兜帽、脸部立方体和独立发束，不使用整张立绘平面喵。"""
        hood=FRONT_PARTS["hood"]
        for top in np.arange(81,252,2):
            bottom=min(252,top+2); y=(top+bottom)*.5
            width=_span(hood,y)
            if not width: continue
            depth=_span(SIDE_HOOD,max(99,min(250,y))) or (628,742)
            left,right=width; front,back=depth
            if y<98:
                back=front+(back-front)*max(.015,(y-81)/17)
            if y<114:
                self.cube("Hood",left,top,right,bottom,front,back,"hood")
            else:
                rim=min(14,(right-left)/3)
                self.cube("Hood",left,top,left+rim,bottom,front,back,"hood")
                self.cube("Hood",right-rim,top,right,bottom,front,back,"hood")
                self.cube("Hood",left+rim,top,right-rim,bottom,back-10,back,"hood",modes={"north":"solid"})
        for name,key in (("EarRight","ear_r"),("EarLeft","ear_l")):
            poly=[(x,73 if y==74 else y) for x,y in FRONT_PARTS[key]]
            self.prism(name,poly,lambda y:_span(SIDE_EAR,min(y,142)),"hood",step=3)
            inner=([(247,91),(291,105),(259,135)] if key=="ear_r" else [(365,105),(407,90),(396,133)])
            self.prism(name,inner,lambda y:(_span(SIDE_EAR,min(y,142))[0]-.7,_span(SIDE_EAR,min(y,142))[0]+.2),"hair",step=2,solid_color=(53,50,69))
        self.cube("Hair",267,115,389,234,634,732,"hair",modes={"north":"solid","south":"solid","east":"solid","west":"solid"})
        self.cube("Head",273,115,381,234,621,681,"skin",modes={f:"solid" for f in ("north","south","east","west")})
        self.cube("Hair",268,110,389,154,619.8,636,"hair",modes={"south":"solid","east":"solid","west":"solid"})
        bangs=[
            ("BangsRight",[(263,122),(302,115),(301,141),(297,164),(289,166),(289,178),(277,178),(277,185),(263,185)],(617,628)),
            ("BangsRight",[(301,116),(314,116),(314,177),(303,177),(303,159),(299,158)],(616.5,628)),
            ("BangsCenter",[(315,112),(348,114),(348,168),(339,168),(339,201),(327,201),(327,191),(315,191)],(615.5,628)),
            ("BangsLeft",[(350,114),(374,119),(378,159),(366,169),(366,177),(353,177),(353,164)],(617,628)),
            ("BangsLeft",[(366,166),(381,161),(383,180),(375,181),(375,176),(366,176)],(617.4,628)),
        ]
        for bone,poly,depth in bangs:
            self.prism(bone,poly,depth,"hair",step=3,modes={"south":"solid","east":"solid","west":"solid"})
        right=[(261,155),(276,161),(277,206),(286,210),(286,221),(278,224),(278,235),(283,241),(283,255),(274,255),(274,266),(264,265),(264,236),(258,230),(258,163)]
        left=[(382,154),(394,162),(394,231),(387,234),(387,255),(377,255),(377,266),(369,265),(369,245),(375,236),(375,224),(366,221),(366,211),(375,207),(376,169)]
        self.prism("HairRight",right,(619,637),"hair",step=3,modes={"south":"solid"})
        self.prism("HairLeft",left,(619,637),"hair",step=3,modes={"south":"solid"})
        # 兜帽前沿采用真正旋转的细长实体覆边，消除切片外轮廓的楼梯状折线喵。
        edge=[(238,232),(238,161),(265,113),(326,81),(386,108),(414,160),(415,233)]
        for start,end in zip(edge,edge[1:]):
            self._hood_edge(start,end)
        opening=[(254,229),(252,163),(271,123),(299,111),(354,111),(382,125),(401,163),(401,229),(384,241)]
        for start,end in zip(opening,opening[1:]):
            self._hood_edge(start,end,thickness=1.25,color=(52,74,139),front_depth=618.8)

    def _hood_edge(self,start,end,thickness=3.0,color=None,front_depth=None):
        """输入参考兜帽轮廓段，输出带旋转与重新投影 UV 的实体窄边喵。"""
        ax,ay=start; bx,by=end
        dx,dy=bx-ax,by-ay
        length=math.hypot(dx,dy)
        # 此路径从左下沿外轮廓走到右下，右侧为兜帽内部，边厚只向内部扩展喵。
        nx,ny=-dy/length,dx/length
        cx=(ax+bx)/2+nx*thickness/2
        cy=(ay+by)/2+ny*thickness/2
        z=front_depth if front_depth is not None else (_span(SIDE_HOOD,max(99,min(250,cy))) or (628,742))[0]-.65
        pivot=np.array(_world(cx,cy,z))
        origin=(pivot[0]-length/PPU/2,pivot[1]-thickness/PPU/2,pivot[2])
        size=(length/PPU,thickness/PPU,3.0/PPU)
        rotation=[0,0,math.degrees(math.atan2(dy,dx))]
        transform=(bedrock_rot_matrix(rotation),np.array([-pivot[0],pivot[1],pivot[2]]))
        if color:
            self.model.add_cube("Hood",origin,size,pivot=pivot,rotation=rotation,name="HoodBluePiping",solid_color=color,face_dims_override={f:(2,2) for f in ("north","south","east","west","up","down")})
        else:
            self.model.add_cube("Hood",origin,size,pivot=pivot,rotation=rotation,name="HoodBeveledEdge",face_painter=lambda f,w,h:_paint_face(f,w,h,origin,size,"hood",{"south":"solid","east":"solid","west":"solid"},transform),face_dims_override={"up":(2,2),"down":(2,2)})

    def details(self):
        """给抽绳、眼白、瞳孔、眼睑、眉毛、嘴腔与实心星形全部建立独立三维几何喵。"""
        for bone,left in (("DrawstringRight",285),("DrawstringLeft",360)):
            self.prism(bone,[(left,264),(left+7,264),(left+7,333),(left,333)],lambda y:(_span(SIDE_TORSO,y)[0]-1.7,_span(SIDE_TORSO,y)[0]+1),"blue",step=2)
        self._sculpt_face()
        self._star()

    def _sculpt_face(self):
        """输出非贴图五官：浅眼窝、眼白、彩色虹膜、睫毛、独立眉毛、鼻尖、腮红与口型实体喵。"""
        skin=(*MATERIAL["skin"],255)
        lash=(37,29,46,255)
        for side,left,right in (("Right",277,313),("Left",340,377)):
            cx=(left+right)/2
            iris_cx=cx+(3.5 if side=="Right" else -3.5)
            self.solid("Eye"+side,left,187,right,203,619.9,621.3,(243,214,192),"EyeSocket")
            self.solid("Eye"+side+"White",left+1.5,190,right-1.5,202,619.15,620.35,(248,247,239),"Sclera")
            for ya,yb,color in ((190,193,(24,73,113)),(193,197,(36,119,160)),(197,201.8,(70,161,190))):
                self.solid("Eye"+side+"Iris",iris_cx-10,ya,iris_cx+10,yb,618.55,619.45,color,"IrisBand")
            self.solid("Eye"+side+"Iris",iris_cx-3,190,iris_cx+3,198.5,618.2,618.7,(28,93,138),"Pupil")
            self.solid("Eye"+side+"Iris",iris_cx-8,192,iris_cx-5.8,197,617.95,618.65,(177,220,233),"EyeHighlight")
            self.solid("Eye"+side+"Lash",left-1,186,right+1,190.5,617.85,620.3,lash,"UpperLash")
            self.solid("Eye"+side+"Lash",left-1,190,left+1.5,199,618.15,620.3,lash,"OuterLash")
            self.solid("Brow"+side,left+8,179.7,right-4,181.5,619,620.5,(192,130,116),"RaisedBrow")
            # 闭眼实体初始埋在皮肤后；向前移动时盖住眼窝，睫毛仍是立体细条喵。
            lid="Eye"+side+"Closed"
            self.solid(lid,left-1,186,right+1,204,627,629,skin,"EyelidVolume")
            self.solid(lid,left+1,192.8,cx,194.8,626.35,627.1,lash,"ClosedLashA",[0,0,4])
            self.solid(lid,cx,192.5,right,194.5,626.3,627.1,lash,"ClosedLashB",[0,0,-4])
        self.solid("Nose",325.4,207.1,327.6,209.1,619.7,621.2,(234,195,176),"NoseTip")
        self.solid("Head",278,232.3,375,234,620.8,622.5,(226,189,170),"ChinSoftBevel")
        for side,start in (("Right",288),("Left",354)):
            for j in range(3):
                self.solid("Cheek"+side,start+j*4.3,207.8,start+j*4.3+1.8,215.0,620.35,621.2,(226,154,146),"BlushStroke",[0,0,25])
        self.solid("MouthSmile",315.5,219,336.5,221,619.7,621.2,(169,100,91),"SmileLowerLip")
        self.solid("MouthSmile",313.6,217.4,316.2,220,619.65,621.2,(167,98,89),"SmileRightCorner")
        self.solid("MouthSmile",335.8,217.0,338.2,219.4,619.65,621.2,(167,98,89),"SmileLeftCorner")
        for bone,depth in (("MouthTaunt",626), ("MouthOpen",627), ("MouthPout",628)):
            if bone=="MouthPout":
                self.solid(bone,321,218,332,220,depth,depth+1.5,(167,98,89),"PoutUpper",[0,0,-10])
                self.solid(bone,322,221,332,223,depth,depth+1.5,(190,113,99),"PoutLower",[0,0,10])
                continue
            self.solid(bone,315,216.5,337.5,224,depth,depth+2.8,(145,72,74),"MouthCavity")
            self.solid(bone,318,221,334.5,223.8,depth-.2,depth+1.2,(214,128,124),"Tongue")
            self.solid(bone,314,215.5,338,217.1,depth-.35,depth+1.8,(181,109,98),"UpperLip",[0,0,-5])
            if bone=="MouthTaunt":
                self.solid(bone,332.4,216.7,337.1,219.2,depth-.55,depth+.7,(255,246,225),"FangUpper")
                self.solid(bone,333.7,219,336,220.7,depth-.55,depth+.7,(255,246,225),"FangTip")

    def _star(self):
        """逐像素实体填满四角星，任何一行连续实心；第二材质只改同一组实体的颜色喵。"""
        widths=[0,0,0,1,1,2,4,6,7,5,3,2,1,1,0,0,0]
        self.model.bones["Star"]["rotation"]=[0,0,-12]
        cell=2.65
        for row,half in enumerate(widths):
            for col in range(-half,half+1):
                left=375+(col-.5)*cell; top=126+row*cell
                if row<7:
                    t=row/7; rgb=np.array([249,60,48])*(1-t)+np.array([248,176,53])*t
                elif col<0:
                    t=min(1,-col/7); rgb=np.array([90,223,119])*(1-t)+np.array([251,220,56])*t
                elif col>0:
                    t=min(1,col/7); rgb=np.array([68,216,163])*(1-t)+np.array([37,162,248])*t
                else:
                    t=min(1,(row-7)/9); rgb=np.array([100,229,112])*(1-t)+np.array([35,176,79])*t
                if row>9:
                    t=(row-9)/7; rgb=np.array([64,220,113])*(1-t)+np.array([33,174,69])*t
                cube=self.solid("Star",left,top,left+cell,top+cell,612.5,614.6,tuple(int(v) for v in rgb),"SolidPixelStar")
                # 蓝紫原版色向右下过渡至青蓝，使用同样的实体像素轮廓喵。
                t=np.clip(.58*(col+7)/14+.42*row/16,0,1)
                base=np.rint(np.array([130,75,202])*(1-t)+np.array([36,187,240])*t).astype(int).tolist()
                self.star_uv.append({"row":row,"column":col,"faces":cube["uv"],"base_color":base})

    def export(self):
        """输出完整主模型、手臂、双配色贴图和模型度量，不改动原始参考与社区模型喵。"""
        hidden_faces=self._cull_internal_faces()
        (PACK/"models").mkdir(parents=True,exist_ok=True)
        (PACK/"textures").mkdir(exist_ok=True)
        self.model.export_main_json(PACK/"models/main.json")
        self.model.export_arm_json(PACK/"models/arm.json")
        self.model.export_texture(PACK/"textures/pixel.png")
        alt=self.model.atlas.copy()
        for pixel in self.star_uv:
            for uv in pixel["faces"].values():
                u,v=uv["uv"]; w,h=uv["uv_size"]
                alt[v:v+h,u:u+w,:3]=pixel["base_color"]
        self.model.packer.bleed(alt)
        Image.fromarray(alt,"RGBA").save(PACK/"textures/base.png")
        scene=BedrockScene(PACK/"models/main.json",PACK/"textures/pixel.png")
        low,high=scene.compute_bounds()
        report={"name":"gemini","author":"GPT-6-Astra","geometry_height_units":float(high[1]-low[1]),"height_scale":1.0,"effective_height_blocks":float((high[1]-low[1])/16),"bounds_min":low.tolist(),"bounds_max":high.tolist(),"bones":len(self.model.bones),"cubes":sum(len(b["cubes"]) for b in self.model.bones.values()),"internal_faces_removed":hidden_faces,"star_uv":self.star_uv,"atlas_size":[2048,2048],"parts":self.parts}
        (WORK/"reports").mkdir(exist_ok=True)
        (WORK/"reports/model_measurements.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
        print(json.dumps({k:v for k,v in report.items() if k not in ("parts","star_uv")},indent=2))

    def _cull_internal_faces(self):
        """只移除被同骨实体完全包住的面；跨关节和可切换表情的面必须保留喵。"""
        removed=0
        axes={"north":(2,-1),"south":(2,1),"east":(0,-1),"west":(0,1),"up":(1,1),"down":(1,-1)}
        for bone in self.model.bones.values():
            cubes=bone.get("cubes",[])
            if len(cubes)<2: continue
            lo=np.array([c["origin"] for c in cubes])
            hi=lo+np.array([c["size"] for c in cubes])
            ordinary=np.array([not c.get("rotation") for c in cubes])
            for i,cube in enumerate(cubes):
                if not ordinary[i]: continue
                for face,(axis,sign) in axes.items():
                    if face not in cube["uv"]: continue
                    pmin,pmax=lo[i].copy(),hi[i].copy()
                    plane=(lo[i,axis] if sign<0 else hi[i,axis])+sign*.00015
                    pmin[axis]=pmax[axis]=plane
                    covered=np.all(lo<=pmin+1e-5,axis=1)&np.all(hi>=pmax-1e-5,axis=1)&ordinary
                    covered[i]=False
                    if covered.any():
                        del cube["uv"][face]
                        removed+=1
            bone["cubes"]=[c for c in cubes if c["uv"]]
        return removed


def build() -> None:
    """输入工作区三张参考；输出主模型/手臂/双色贴图，任何阶段失败立即报告喵。"""
    character=_Gemini()
    character.skeleton(); character.body(); character.head(); character.details(); character.export()
    # 用户要求每次建模都同步生成预览；这一步直接渲染刚导出的真实几何喵。
    from render_model import render
    render()


if __name__=="__main__":
    build()
