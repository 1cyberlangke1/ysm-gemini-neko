"""输入三视图，构建有真实厚度和关节的 gemini 立方骨骼模型与两套星形配色喵。"""
from __future__ import annotations

import json
import itertools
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
from surface_cubes import bedrock_angles,profile_faces,surface_rectangles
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
        # 输入空，输出第一人称 arm.json 几何缓存；在 export 前按官方默认坐标框构建喵。
        self.fp_arm_geo=None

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

    def profile_band(self,bone,y0,y1,left0,right0,left1,right1,zfront,zback,material,name):
        """输入梯形上下轮廓，用中央体块与两块倾斜侧壁填充，外边界连续无横切锯齿喵。"""
        core_left=max(left0,left1); core_right=min(right0,right1)
        if core_right>core_left:
            self.cube(bone,core_left,y0,core_right,y1,zfront,zback,material,name=name+"Core")
        for ax,bx,inward in ((left0,left1,1),(right0,right1,-1)):
            dy=y1-y0; dx=bx-ax; length=math.hypot(dx,dy)
            thickness=abs(dx)*length/dy+1.4
            normal=np.array([dy,-dx])*inward/length
            a=np.array([ax,y0])+normal*thickness/2
            b=np.array([bx,y1])+normal*thickness/2
            self.limb_box(bone,a,b,thickness,zfront,zback,material,name+"Slope")

    def side_bar(self,bone,start,end,thickness,left,right,material,inward=1,name="SideSlope"):
        """输入侧视图的深度/高度轴线，生成绕 X 旋转的连续胸腹或小腿斜面喵。"""
        za,ya=start; zb,yb=end
        dz,dy=zb-za,yb-ya; length=math.hypot(dz,dy)
        nz,ny=dy/length*inward,-dz/length*inward
        cz,cy=(za+zb)/2+nz*thickness/2,(ya+yb)/2+ny*thickness/2
        pivot=np.array(_world((left+right)/2,cy,cz))
        origin=(pivot[0]-(right-left)/PPU/2,pivot[1]-length/PPU/2,pivot[2]-thickness/PPU/2)
        size=((right-left)/PPU,length/PPU,thickness/PPU)
        rotation=[math.degrees(math.atan2(dz,dy)),0,0]
        transform=(bedrock_rot_matrix(rotation),np.array([-pivot[0],pivot[1],pivot[2]]))
        return self.model.add_cube(bone,origin,size,pivot=pivot,rotation=rotation,name=name,face_painter=lambda f,w,h:_paint_face(f,w,h,origin,size,material,None,transform),face_dims_override={"up":(3,3),"down":(3,3)})

    def oriented_box(self,bone,center,size,matrix,material,name,mode="north"):
        """输入右手系中心、边长和正交基，输出可编辑 cubic 并保持手绘纹理的空间投影喵。"""
        if bone.endswith("Foot"):
            # 斜趾面的内侧厚度不能伸入地面；只回收该块不足一像素的内缘喵。
            minimum=float(center[1]-np.abs(matrix[1])@np.asarray(size)*.5)
            if minimum<0:
                center=center.copy(); center[1]-=minimum
        native=np.array([-center[0],center[1],center[2]])
        origin=native-np.asarray(size)*.5
        rotation=bedrock_angles(matrix)
        transform=(matrix,center)
        modes={face:mode for face in ("north","south","east","west")}
        dimensions={face:(2,2) for face in ("north","east","west","up","down")}
        return self.model.add_cube(bone,origin,size,pivot=native,rotation=rotation,name=name,face_painter=lambda face,width,height:_paint_face(face,width,height,origin,size,material,modes,transform),face_dims_override=dimensions)

    def surface(self,bone,points,normal,material,name,thickness=4):
        """输入平面凸面，生成完整斜壳；边界长条保持连续，内层块沿法线收进避免共面闪烁喵。"""
        if abs(float(normal[1]))>.999:
            # 水平封盖仅封口；厚封盖会越出渐收的侧壁，遮挡字样并在袜面形成横向凸阶喵。
            thickness=.02
        points=np.array([_world(*point) for point in points]); points[:,0]*=-1
        normal=np.asarray(normal)*np.array([-1,-1,1])
        normal/=np.linalg.norm(normal)
        center=points.mean(axis=0)
        edges=np.roll(points,-1,axis=0)-points
        axis=edges[int(np.argmax(np.linalg.norm(edges,axis=1)))]
        axis/=np.linalg.norm(axis)
        other=np.cross(normal,axis)
        polygon=np.column_stack(((points-center)@axis,(points-center)@other))*PPU
        if abs(normal[1])>.9:
            mode="solid"
        else:
            mode="south" if normal[2]>.5 else ("east" if abs(normal[0])>.5 else "north")
        for index,(position,dimensions,angle,inset) in enumerate(surface_rectangles(polygon)):
            along=axis*math.cos(angle)+other*math.sin(angle)
            across=-axis*math.sin(angle)+other*math.cos(angle)
            matrix=np.column_stack((along,across,normal))
            middle=center+(axis*position[0]+other*position[1]-normal*(thickness/2+inset))/PPU
            size=[dimensions[0]/PPU,dimensions[1]/PPU,thickness/PPU]
            self.oriented_box(bone,middle,size,matrix,material,name+str(index),mode)

    def contour_frame(self,bone,outline,side_profile,width,material,name,forward=.5,depth=3):
        """输入前视轮廓，按侧视深度折点分段制作沿曲面的整根覆边，留出真实颈部开口喵。"""
        breaks=sorted(set(point[1] for point in side_profile))
        for start,end in zip(outline,outline[1:]):
            start=np.array(start,dtype=float); end=np.array(end,dtype=float)
            heights=[0.0,1.0]
            if abs(end[1]-start[1])>1e-7:
                heights.extend((height-start[1])/(end[1]-start[1]) for height in breaks if min(start[1],end[1])<height<max(start[1],end[1]))
            for begin,finish in zip(sorted(heights),sorted(heights)[1:]):
                edge_start=start+(end-start)*begin; edge_end=start+(end-start)*finish
                depth_start=_span(side_profile,float(np.clip(edge_start[1],breaks[0]+.00001,breaks[-1]-.00001)))[0]
                depth_end=_span(side_profile,float(np.clip(edge_end[1],breaks[0]+.00001,breaks[-1]-.00001)))[0]
                first=np.array(_world(*edge_start,depth_start-forward)); first[0]*=-1
                last=np.array(_world(*edge_end,depth_end-forward)); last[0]*=-1
                along=first-last; along/=np.linalg.norm(along)
                slope=(depth_end-depth_start)/(edge_end[1]-edge_start[1]) if abs(edge_end[1]-edge_start[1])>1e-7 else 0.0
                normal=np.array([0,-slope,-1]); normal/=np.linalg.norm(normal)
                across=np.cross(normal,along); across/=np.linalg.norm(across)
                normal=np.cross(along,across)
                matrix=np.column_stack((along,across,normal))
                center=(first+last)/2+across*width/PPU/2-normal*depth/PPU/2
                self.oriented_box(bone,center,[np.linalg.norm(last-first),width/PPU,depth/PPU],matrix,material,name)

    def profile_volume(self,bone,front,side,material,name):
        """输入正侧凸轮廓，用封闭旋转壳体制作同一骨骼上的衣服或肢体体积喵。"""
        for index,(normal,points) in enumerate(profile_faces(front,side)):
            self.surface(bone,points,normal,material,f"{name}_{index}_",thickness=3)

    def leg_band(self,bone,top,bottom,left_top,right_top,left_bottom,right_bottom,depth_top,depth_bottom,material,name):
        """输入腿段两端截面，输出四面连续倾斜的体块，避免膝盖与袜面台阶喵。"""
        front=[(left_top,top),(right_top,top),(right_bottom,bottom),(left_bottom,bottom)]
        side=[(depth_top[0],top),(depth_top[1],top),(depth_bottom[1],bottom),(depth_bottom[0],bottom)]
        self.profile_volume(bone,front,side,material,name)
        core_left=max(left_top,left_bottom)+1; core_right=min(right_top,right_bottom)-1
        core_front=max(depth_top[0],depth_bottom[0])+1; core_back=min(depth_top[1],depth_bottom[1])-1
        if core_right>core_left and core_back>core_front and bottom-top>2:
            self.cube(bone,core_left,top+1,core_right,bottom-1,core_front,core_back,material,name=name+"InternalVolume")

    def joint_fill(self,bone,center,width,radius,material):
        """输入关节中心和内接尺寸，以四根旋转 cubic 填成八角关节，弯曲时遮住袖袜截面的夹角喵。"""
        pivot=np.array(_world(*center))
        size=np.array([width,2*radius*math.tan(math.pi/8),2*radius])/PPU
        origin=pivot-size*.5
        for angle in (0,45,90,135):
            rotation=[angle,0,0]
            transform=(bedrock_rot_matrix(rotation),np.array([-pivot[0],pivot[1],pivot[2]]))
            self.model.add_cube(bone,origin,size,pivot=pivot,rotation=rotation,name=bone+"Octagon",face_painter=lambda face,texture_width,texture_height,transform=transform:_paint_face(face,texture_width,texture_height,origin,size,material,{"east":"solid","west":"solid"},transform),face_dims_override={face:(2,2) for face in ("east","west","up","down")})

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
        # 按官方默认结构：AllHead 挂唯一颈部方块，Head 的 pivot 在头方块底面中心、脖子轴线上；不再用第二个皮肤方块遮盖喵。
        # 脖子轴线对齐躯干中段中心 z=-0.45，不再贴在最前面喵。
        self.bone("AllHead","Body",FRONT_X,252.8,679.5)
        self.bone("Head","AllHead",FRONT_X,234,679.5)
        self.bone("ViewLocator","Head",FRONT_X,193,618)
        for side,sgn in (("Right",-1),("Left",1)):
            self.bone(side+"Arm","Body",FRONT_X+sgn*64.5,255,690)
            self.bone(side+"ForeArm",side+"Arm",FRONT_X+sgn*87,338,690)
            self.bone(side+"ElbowFabric",side+"Arm",FRONT_X+sgn*87,338,690)
            self.bone(side+"Hand",side+"ForeArm",FRONT_X+sgn*112,425,686)
            self.bone(side+"HandLocator",side+"Hand",FRONT_X+sgn*115,438,681)
            self.bone(side+"Leg","Waist",FRONT_X+sgn*35,450,690)
            self.bone(side+"LowerLeg",side+"Leg",FRONT_X+sgn*35,560,685)
            self.bone(side+"KneeFabric",side+"Leg",FRONT_X+sgn*35,560,685)
            self.bone(side+"Foot",side+"LowerLeg",FRONT_X+sgn*35,669,684)
            self.bone(side+"AnkleFabric",side+"LowerLeg",FRONT_X+sgn*35,669,684)
            self.bone(side+"ShoulderLocator","Body",FRONT_X+sgn*53,251,690)
        # 官方默认挂点贴在上背表面；旧坐标 z=1.5+ 悬在背后 0.6 单位导致鞘翅/背包看起来没穿上喵。
        for name,y,z in (("ElytraLocator",264,709),("BackpackLocator",272,709),("RifleLocator",282,716)):
            self.bone(name,"Body",FRONT_X,y,z)
        for name,parent,x,y,z in (("Hood","Head",FRONT_X,220,690),("EarRight","Head",271,137,686),("EarLeft","Head",383,137,686),("Hair","Head",FRONT_X,134,623),("BangsCenter","Hair",327,121,618),("BangsRight","Hair",283,127,620),("BangsLeft","Hair",365,127,620),("HairRight","Hair",267,184,627),("HairLeft","Hair",384,184,627),("HoodieHem","Waist",FRONT_X,385,691),("DrawstringRight","Body",290,265,641),("DrawstringLeft","Body",364,265,641),("Star","Hair",376,149,615),("StarBase","Hair",376,149,615)):
            self.bone(name,parent,x,y,z)
        for name in ("HairRight","HairLeft","EarRight","EarLeft"):
            source=self.model.bones[name]
            self.model.add_bone(name+"Wind",source["parent"],pivot=source["pivot"])
            source["parent"]=name+"Wind"
        for side,center in (("Right",288.5),("Left",363.5)):
            self.bone("Drawstring"+side+"Physics","Body",center,264,646)
            self.model.bones["Drawstring"+side]["parent"]="Drawstring"+side+"Physics"
            self.model.bones["Drawstring"+side]["pivot"]=list(_world(center,264,646))
            self.bone("Drawstring"+side+"Lower","Drawstring"+side,center,303,620)
        for name,x,y in (("EyeRightClosed",294,194),("EyeLeftClosed",356,194),("MouthSmile",326,220),("MouthTaunt",326,220),("Nose",327,208),("CheekRight",292,211),("CheekLeft",361,211)):
            self.bone(name,"Head",x,y,621)
        for side,cx in (("Right",295),("Left",357)):
            self.bone("Eye"+side,"Head",cx,195,620)
            for suffix in ("White","Iris","Lash"):
                self.bone("Eye"+side+suffix,"Eye"+side,cx,195,620)
            self.bone("Brow"+side,"Head",cx,179,620)

    def body(self):
        """用旋转长方体构成纤细躯干与胸腰胯曲线，主要轮廓不使用逐行薄切片喵。"""
        # 对照官方默认：脖子是 AllHead 上的单个实心方块，插在躯干中轴线（z 居中 -0.45）里，向下入躯干、向上入头方块喵。
        self.cube("AllHead",312.5,214,340.5,265,660,699,"skin",modes={f:"solid" for f in ("north","south","east","west")},name="ConnectedNeck")
        self.profile_volume("Body",[(287,249),(366,249),(327,277)],[(655,249),(700,249),(700,277),(642,277)],"skin","VNeckSkin")
        self.cube("Body",280,256,374,294,662,710,"cloth",name="ShoulderCore")
        collar=[(277,253),(287,250),(327,277),(274,281)]
        for front in (collar,[(2*FRONT_X-horizontal,vertical) for horizontal,vertical in collar][::-1]):
            self.profile_volume("Body",front,[(654,250),(671,250),(671,281),(640,281)],"cloth","CollarShoulderPanel")
        torso_front=[(274,277),(379,277),(385,318),(383,345),(378,376),(274,376),(269,345),(268,318)]
        torso_side=[(644,277),(714,277),(718,328),(714,376),(638,376),(638,363),(624,333),(624,304)]
        levels=(277,304,318,333,345,363,376)
        for top,bottom in zip(levels,levels[1:]):
            left_top,right_top=_span(torso_front,top+.0001)
            left_bottom,right_bottom=_span(torso_front,bottom-.0001)
            self.leg_band("Body",top,bottom,left_top,right_top,left_bottom,right_bottom,_span(torso_side,top+.0001),_span(torso_side,bottom-.0001),"cloth","FittedTorso")
        self.cube("Body",275,366,377,386,654,707,"cloth",name="WaistJointLining")
        self.profile_volume("HoodieHem",[(274,374),(378,374),(402,422),(399,436),(252,436),(249,422)],[(638,374),(715,374),(733,422),(727,438),(642,438),(637,423)],"cloth","FlaredHoodieHem")
        self.cube("HoodieHem",252,436,399,446,642,727,"blue",name="HemRibbing")
        # 领口的两条真实斜边界定 V 领，衣服不会盖住脖子，也不会留下悬空皮肤片喵。
        self.contour_frame("Body",[(287,251),(327,277),(366,251)],SIDE_TORSO,5,"cloth","CollarRim")
        for side,key in (("Right","r"),("Left","l")):
            mirror=lambda p:(p[0] if key=="r" else 2*FRONT_X-p[0],p[1])
            self.limb_box(side+"Arm",mirror((261,256)),mirror((239,340)),37.5,667,713,"sleeve",side+"UpperSleeve")
            self.limb_box(side+"ForeArm",mirror((239,336)),mirror((218,410)),40.5,666,714,"sleeve",side+"LowerSleeve")
            self.limb_box(side+"ForeArm",mirror((218,410)),mirror((214,425)),43.0,665.3,714.7,"blue",side+"RibbedCuff")
            self.limb_box(side+"Hand",mirror((214,425)),mirror((208,451)),35.5,667,710,"skin",side+"HandSolid")
            elbow=FRONT_X+(-87 if key=="r" else 87)
            self.cube(side+"ElbowFabric",elbow-15.5,322.3,elbow+15.5,353.7,669,711,"sleeve",name=side+"ElbowLining")
            self._thigh(side,key)
            material="black_sock" if key=="r" else "white_sock"
            poly=FRONT_PARTS["stocking_"+key]
            for bone,y0,y1 in ((side+"Leg",488,560),(side+"LowerLeg",560,589),(side+"LowerLeg",589,669)):
                left0,right0=_span(poly,y0+.01); left1,right1=_span(poly,y1-.01)
                self.leg_band(bone,y0,y1,left0,right0,left1,right1,_span(SIDE_LEG,y0),_span(SIDE_LEG,y1),material,side+"SmoothSock")
            foot_front=[(272,669),(311,669),(313,680),(313,697),(273,697)] if key=="r" else [(340,669),(379,669),(381,680),(380,697),(340,697)]
            self.profile_volume(side+"Foot",foot_front,[(671,669),(710,669),(711,697),(640,697),(639,681)],material,side+"ShapedFoot")
            foot_left,foot_right=_span(poly,690)
            self.cube(side+"Foot",foot_left+.5,684,foot_right-.5,696.5,641,710,material,name=side+"FootInterior")
            knee_left,knee_right=_span(poly,560)
            ankle_left,ankle_right=_span(poly,668.99)
            self.joint_fill(side+"KneeFabric",((knee_left+knee_right)/2,560,682.5),knee_right-knee_left-3.2,23.4,material)
            self.joint_fill(side+"AnkleFabric",((ankle_left+ankle_right)/2,669,690.5),ankle_right-ankle_left-3.2,17.4,material)

    def _thigh(self,side,key):
        """三段连续倾斜体块还原轻微袜口压痕；没有逐像素环状锯齿或异常臀线喵。"""
        cx=289 if key=="r" else 363
        for y0,y1,w0,w1 in ((446,476,63,64.6),(476,484,64.6,61.6),(484,488,61.6,60.8)):
            self.leg_band(side+"Leg",y0,y1,cx-w0/2,cx+w0/2,cx-w1/2,cx+w1/2,_span(SIDE_LEG,y0),_span(SIDE_LEG,y1),"thigh",side+"PressureContour")

    def head(self):
        """输入前视外轮廓，以连续旋转壳体和藏在壳内的背板封口，保留真实空腔喵。"""
        outline=FRONT_PARTS["hood"]
        side_profile=[(622,81),(740,96),(751,108),(761,155),(762,222),(741,251),(672,258),(639,236),(621,193)]
        for index,(normal,points) in enumerate(profile_faces(outline,side_profile)):
            if normal[2]>=-.01:
                self.surface("Hood",points,normal,"hood",f"FittedHoodSurface{index}_",thickness=5)
        # 兜帽底边覆边在脖子处留出开口，避免前沿横在脖子前方挡住皮肤喵。
        hood_paths=(outline[:5]+[(350,252)],[(303,252)]+outline[5:]+outline[:1])
        for index,path in enumerate(hood_paths):
            self.contour_frame("Hood",path,side_profile,14,"hood",f"HoodContinuousFacing{index}",forward=5.3,depth=8)
        ear_side=[(674,73),(684,73),(711,109),(697,140),(675,143),(665,103)]
        for name,sign in (("EarRight",-1),("EarLeft",1)):
            ear_front=[(244,73),(251,73),(306,95),(258,140),(238,90)]
            inner=[(250,93),(291,106),(260,132)]
            if sign>0:
                ear_front=[(2*FRONT_X-horizontal,vertical) for horizontal,vertical in ear_front][::-1]
                inner=[(2*FRONT_X-horizontal,vertical) for horizontal,vertical in inner][::-1]
            self.profile_volume(name,ear_front,ear_side,"hood","SculptedCatEar")
            for top,bottom in ((93,103),(103,106),(106,132)):
                left_top,right_top=_span(inner,top+.0001)
                left_bottom,right_bottom=_span(inner,bottom-.0001)
                near_top=_span(ear_side,top)[0]-.55
                near_bottom=_span(ear_side,bottom)[0]-.55
                self.leg_band(name,top,bottom,left_top,right_top,left_bottom,right_bottom,(near_top,near_top+.8),(near_bottom,near_bottom+.8),"ear_inner","EarInset")
        self.cube("Hair",267,114.3,389,233.6,634,732,"hair",modes={"north":"solid","south":"solid","east":"solid","west":"solid"})
        # 输入真实露脸高度与兜帽开口，输出不发白边的头部肤色层；上方由发帽覆盖，避免额头两角露肤喵。
        self.cube("Head",273,153.6,381,234,621,681,"skin",modes={f:"solid" for f in ("north","south","east","west")})
        for left,top,right,bottom in ((268,110,383,125),(257,125,396,146),(254,146,398,154.2)):
            self.cube("Hair",left,top,right,bottom,619.8,636,"hair",modes={"south":"solid","east":"solid","west":"solid"},name="HairCrownInsideHood")
        # 星形发饰隐藏后原位置会露出脸部肤色缺口，用纯色头发块填满星形下方喵。
        self.cube("Hair",366,152,398,172,620,636,"hair",modes={"north":"solid","south":"solid","east":"solid","west":"solid"},name="HairUnderStar")
        self.limb_box("BangsRight",(282,120),(279.5,165),36,617,628,"hair","RightBangsBroadSheet")
        self.limb_box("BangsRight",(307,116),(308.5,177),12,616.5,628,"hair","RightBangsInnerSheet")
        self.limb_box("BangsLeft",(361,117),(364,166),24,617,628,"hair","LeftBangsBroadSheet")
        for bone,left,top,right,bottom,depth in (("BangsRight",263,164,289,178,617),("BangsRight",263,178,277,185,617),("BangsCenter",315,113,348,168,615.5),("BangsCenter",315,168,339,191,615.5),("BangsCenter",327,191,339,201,615.5),("BangsLeft",353,164,366,177,617),("BangsLeft",366,165,382,176,617.4),("BangsLeft",374,176,382,180,617.4)):
            self.cube(bone,left,top,right,bottom,depth,628,"hair",name="SculptedBangsTip")
        self.limb_box("HairRight",(267,157),(266,231),16,619,637,"hair","RightCheekLock")
        self.limb_box("HairLeft",(385,157),(384,232),17,619,637,"hair","LeftCheekLock")
        for bone,left,top,right,bottom in (("HairRight",276,210,286,221),("HairRight",273,221,278,235),("HairRight",264,229,278,255),("HairRight",276,241,283,255),("HairRight",264,253,274,266),("HairLeft",366,209,378,221),("HairLeft",375,221,381,235),("HairLeft",375,229,388,255),("HairLeft",369,246,378,266)):
            self.cube(bone,left,top,right,bottom,619,637,"hair",name="BlueTippedLock")
        for bone,start,end in (("HairRight",(286,221),(278,224)),("HairLeft",(375,224),(366,221))):
            start=np.array(start,dtype=float); end=np.array(end,dtype=float)
            delta=end-start
            normal=np.array([-delta[1],delta[0]])/np.linalg.norm(delta)
            self.limb_box(bone,start+normal*4.5,end+normal*4.5,9,619,637,"hair","CheekLockAngledEdge")
        # 兜帽前沿采用真正旋转的细长实体覆边，消除切片外轮廓的楼梯状折线喵。
        opening=[(254,229),(252,163),(271,123),(299,111),(354,111),(382,125),(401,163),(401,229),(384,241)]
        self.contour_frame("Hood",opening,side_profile,1.25,"piping","HoodBluePiping",forward=6.1)

    def _hood_edge(self,start,end,thickness=3.0,color=None,front_depth=None,back_depth=None):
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
        size=(length/PPU,thickness/PPU,((back_depth-z) if back_depth is not None else 3.0)/PPU)
        rotation=[0,0,math.degrees(math.atan2(dy,dx))]
        transform=(bedrock_rot_matrix(rotation),np.array([-pivot[0],pivot[1],pivot[2]]))
        if color:
            self.model.add_cube("Hood",origin,size,pivot=pivot,rotation=rotation,name="HoodBluePiping",solid_color=color,face_dims_override={f:(2,2) for f in ("north","south","east","west","up","down")})
        else:
            self.model.add_cube("Hood",origin,size,pivot=pivot,rotation=rotation,name="HoodBeveledEdge",face_painter=lambda f,w,h:_paint_face(f,w,h,origin,size,"hood",{"south":"solid","east":"solid","west":"solid"},transform),face_dims_override={"up":(2,2),"down":(2,2)})

    def details(self):
        """给抽绳、眼白、瞳孔、眼睑、眉毛、嘴腔与实心星形全部建立独立三维几何喵。"""
        for bone,left in (("DrawstringRight",285),("DrawstringLeft",360)):
            self.side_bar(bone,(646,264),(620,303),2.5,left,left+7,"blue",name="DrawstringUpper")
            self.cube(bone+"Lower",left,302.7,left+7,332,620,622.5,"blue",name="DrawstringHangingEnd")
            self.solid(bone+"Lower",left,327.5,left+7,329,619.85,622.6,(32,49,102),"DrawstringAgletSeam")
            self.solid(bone,left-1.4,262.2,left+8.4,265,645,647.9,(27,29,40),"DrawstringEyelet")
        self._sculpt_face()
        self._star()

    def _sculpt_face(self):
        """输出非贴图五官：浅眼窝、眼白、彩色虹膜、睫毛、独立眉毛、鼻尖、腮红与口型实体喵。"""
        skin=(*MATERIAL["skin"],255)
        lash=(30,21,42,255)
        for side,left,right in (("Right",277,313),("Left",340,377)):
            cx=(left+right)/2
            iris_cx=cx+(3.5 if side=="Right" else -3.5)
            self.solid("Eye"+side,left,187,right,203,619.9,621.3,(252,229,212),"EyeSocket")
            self.solid("Eye"+side+"White",left+1.5,189.3,right-1.5,202,619.15,620.35,(251,255,252),"Sclera")
            for ya,yb,color in ((190,192,(39,70,118)),(192,194,(37,96,152)),(194,196,(54,118,176)),(196,198,(103,186,228)),(198,200,(109,202,232)),(200,201.8,(176,209,218))):
                self.solid("Eye"+side+"Iris",iris_cx-10,ya,iris_cx+10,yb,618.55,619.45,color,"IrisBand")
            self.solid("Eye"+side+"Iris",iris_cx-10,190,iris_cx-8.4,200,618.2,618.7,(27,81,115),"IrisOuterEdge")
            self.solid("Eye"+side+"Iris",iris_cx-7.6,195,iris_cx-5.9,201,617.95,618.65,(177,226,235),"EyeHighlight")
            self.solid("Eye"+side+"Lash",left-1,184.6,right+1,190,617.85,620.3,lash,"UpperLash")
            outer_left,outer_right=(left-1,left+1.5) if side=="Right" else (right-1.5,right+1)
            self.solid("Eye"+side+"Lash",outer_left,187,outer_right,198,618.15,620.3,lash,"OuterLash")
            self.solid("Brow"+side,left+8,179.7,right-4,181.2,619,620.5,(226,166,151),"RaisedBrow")
            if side=="Right":
                self.solid("BrowRight",287,172.9,311,174.9,618.6,620.1,(43,34,49),"SlantedBrow",[0,0,8])
            else:
                self.solid("BrowLeft",340,171.5,364,173.2,618.6,620.1,(43,34,49),"SlantedBrow",[0,0,-10])
            # 闭眼实体初始埋在皮肤后；向前移动时盖住眼窝，睫毛仍是立体细条喵。
            lid="Eye"+side+"Closed"
            self.solid(lid,left-1,182.7,right+1,204.5,627,629,skin,"EyelidVolume")
            self.solid(lid,left+1,192.8,cx,194.8,626.35,627.1,lash,"ClosedLashA",[0,0,4])
            self.solid(lid,cx,192.5,right,194.5,626.3,627.1,lash,"ClosedLashB",[0,0,-4])
        self.solid("Nose",325.4,207.1,327.6,209.1,620.65,621.2,(241,207,186),"NoseTip")
        self.solid("Head",278,232.7,375,233.8,620.8,622.5,(226,189,170),"ChinSoftBevel")
        for side,start in (("Right",288),("Left",354)):
            for j in range(3):
                self.solid("Cheek"+side,start+j*4.3,207.8,start+j*4.3+1.8,215.0,620.35,621.2,(243,174,167),"BlushStroke",[0,0,25])
        self.solid("MouthSmile",315.5,219,336.5,221,619.7,621.2,(193,126,115),"SmileLowerLip")
        self.solid("MouthSmile",313.6,217.4,316.2,220,619.65,621.2,(191,123,112),"SmileRightCorner")
        self.solid("MouthSmile",335.8,217.0,338.2,219.4,619.65,621.2,(191,123,112),"SmileLeftCorner")
        # 轮盘只保留叉腰坏笑，仅保留它使用的 MouthTaunt 嘴腔，删除多余口型几何喵。
        for bone,depth in (("MouthTaunt",626),):
            self.solid(bone,315,216.5,337.5,224,depth,depth+2.8,(145,72,74),"MouthCavity")
            self.solid(bone,318,221,334.5,223.8,depth-.2,depth+1.2,(214,128,124),"Tongue")
            self.solid(bone,314,215.5,338,217.1,depth-.35,depth+1.8,(181,109,98),"UpperLip",[0,0,-5])
            self.solid(bone,318,222.8,334.5,224.6,depth-.3,depth+.7,(204,121,111),"SmileLowerContour")

    def _star(self):
        """逐像素实体填满四角星；Star 为像素彩虹版，StarBase 为 base 蓝紫版，供轮盘设置切换喵。"""
        widths=[0,0,0,1,1,2,3,4,7,5,3,2,1,1,0,0,0]
        cell=2.5
        for bone in ("Star","StarBase"):
            self.model.bones[bone]["rotation"]=[0,0,-6]
            self.solid(bone,371.5,144,378,150,614.4,619.3,MATERIAL["hair"],"StarMount")
        for row,half in enumerate(widths):
            for col in range(-half,half+1):
                left=375+(col-.5)*cell; top=127.5+row*cell
                horizontal=col/7; vertical=(row-8)/8
                weights=np.array([max(0,-vertical),max(0,horizontal),max(0,vertical),max(0,-horizontal),max(0,.4-abs(horizontal)-abs(vertical))])
                colors=np.array([(250,51,40),(35,179,249),(43,190,65),(255,224,47),(122,230,125)])
                rgb=(weights[:,None]*colors).sum(axis=0)/weights.sum()
                cube=self.solid("Star",left,top,left+cell,top+cell,612.5,614.6,tuple(int(v) for v in rgb),"SolidPixelStar")
                # 蓝紫原版色向右下过渡至青蓝，使用同样的实体像素轮廓并放在独立骨骼上喵。
                t=np.clip(.58*(col+7)/14+.42*row/16,0,1)
                base=np.rint(np.array([130,75,202])*(1-t)+np.array([36,187,240])*t).astype(int).tolist()
                self.solid("StarBase",left,top,left+cell,top+cell,612.5,614.6,tuple(base),"SolidPixelStarBase")
                self.star_uv.append({"row":row,"column":col,"faces":cube["uv"],"base_color":base})

    def first_person_arm(self):
        """按官方默认 arm.json 的坐标框生成独立第一人称手臂，使用自绘黑袖、蓝袖口与肤色喵。"""
        bones=[]
        for side,sign in (("Left",1),("Right",-1)):
            temp={"Arm":"Fp"+side+"Arm","ForeArm":"Fp"+side+"ForeArm","HandLocator":"Fp"+side+"HandLocator"}
            self.model.add_bone(temp["Arm"],None,pivot=(0,0,0))
            self.model.add_bone(temp["ForeArm"],temp["Arm"],pivot=(0,0,0))
            self.model.add_bone(temp["HandLocator"],temp["ForeArm"],pivot=(0,0,0))
            def add(key,origin,size,material,name):
                """输入左侧坐标与材质，输出按左右镜像后的实体 cubic 喵。"""
                ox,oy,oz=origin; sx,sy,sz=size
                if sign<0: ox=-(ox+sx)
                return self.model.add_cube(temp[key],(ox,oy,oz),size,solid_color=MATERIAL[material],face_dims_override={f:(2,2) for f in ("north","south","east","west","up","down")},name=name)
            # 上袖、前袖、蓝罗纹袖口与肤色手部都落在官方默认手臂的 y=16.8..30.95 坐标框内喵。
            upper=add("Arm",(0.2,23.65,-1.7),(3.25,7.3,3.4),"sleeve",side+"FpUpperSleeve")
            fore=add("ForeArm",(0.375,19.4,-1.475),(3.0,4.4,3.0),"sleeve",side+"FpLowerSleeve")
            cuff=add("ForeArm",(0.3,18.25,-1.55),(3.15,1.15,3.1),"blue",side+"FpRibbedCuff")
            hand=add("HandLocator",(0.75,17.5,-1.2),(2.25,1.6,2.45),"skin",side+"FpHand")
            arm_pivot=[round(sign*1.15,4),29.775,0]
            fore_pivot=[round(sign*1.875,4),23.825,0.025]
            loc_pivot=[round(sign*1.875,4),18.325,0.025]
            bones.extend([
                {"name":side+"Arm","pivot":arm_pivot,"cubes":[upper]},
                {"name":side+"ForeArm","parent":side+"Arm","pivot":fore_pivot,"cubes":[fore,cuff]},
                {"name":side+"HandLocator","parent":side+"ForeArm","pivot":loc_pivot,"cubes":[hand]},
            ])
        for name in [n for n in self.model.bone_order if n.startswith("Fp")]:
            del self.model.bones[name]
            self.model.bone_order.remove(name)
        self.fp_arm_geo={"format_version":"1.12.0","minecraft:geometry":[{"description":{"identifier":"geometry.gemini","texture_width":2048,"texture_height":2048,"visible_bounds_width":3.0,"visible_bounds_height":4.5,"visible_bounds_offset":[0.0,1.75,0.0]},"bones":bones}]}

    def export(self):
        """输出完整主模型、手臂、双配色贴图和模型度量，不改动原始参考与社区模型喵。"""
        self._align_endpoints()
        hidden_faces=self._cull_internal_faces()
        (PACK/"models").mkdir(parents=True,exist_ok=True)
        (PACK/"textures").mkdir(exist_ok=True)
        self.model.export_main_json(PACK/"models/main.json")
        (PACK/"models/arm.json").write_text(json.dumps(self.fp_arm_geo,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
        self.model.export_texture(PACK/"textures/pixel.png")
        # 两套星形实体都已进入同一图集，base.png 保留为同样含双星的可选贴图喵。
        alt=self.model.atlas.copy()
        self.model.packer.bleed(alt)
        Image.fromarray(alt,"RGBA").save(PACK/"textures/base.png")
        scene=BedrockScene(PACK/"models/main.json",PACK/"textures/pixel.png")
        low,high=scene.compute_bounds()
        report={"name":"gemini","author":"GPT-6-Astra, deepseek-v4.1-flash","authors":["GPT-6-Astra","deepseek-v4.1-flash"],"geometry_height_units":float(high[1]-low[1]),"height_scale":1.0,"effective_height_blocks":float((high[1]-low[1])/16),"bounds_min":low.tolist(),"bounds_max":high.tolist(),"bones":len(self.model.bones),"cubes":sum(len(b["cubes"]) for b in self.model.bones.values()),"internal_faces_removed":hidden_faces,"star_uv":self.star_uv,"atlas_size":[2048,2048],"parts":self.parts}
        (WORK/"reports").mkdir(exist_ok=True)
        (WORK/"reports/model_measurements.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
        print(json.dumps({k:v for k,v in report.items() if k not in ("parts","star_uv")},indent=2))

    def _align_endpoints(self):
        """只补偿导出四位小数造成的耳尖与脚底微小误差，使真实旋转后高度恰好为 25.6 喵。"""
        unit_corners=np.array(list(itertools.product((0.0,1.0),repeat=3)))
        for name in ("RightFoot","LeftFoot","EarRight","EarLeft"):
            cubes=self.model.bones[name]["cubes"]
            heights=[]
            for cube in cubes:
                origin=np.asarray(cube["origin"]); size=np.asarray(cube["size"])
                points=origin+unit_corners*size; points[:,0]*=-1
                pivot=np.array(cube.get("pivot",origin+size*.5)); pivot[0]*=-1
                points=(points-pivot)@bedrock_rot_matrix(cube.get("rotation",[0,0,0])).T+pivot
                heights.extend(points[:,1])
            correction=-min(heights) if name.endswith("Foot") else HEIGHT-max(heights)
            for cube in cubes:
                cube["origin"][1]+=correction
                if "pivot" in cube:
                    cube["pivot"][1]+=correction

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
    character.skeleton(); character.body(); character.head(); character.details(); character.first_person_arm(); character.export()
    # 用户要求每次建模都同步生成预览；这一步直接渲染刚导出的真实几何喵。
    from render_model import render
    render()


if __name__=="__main__":
    build()
