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
HEAD_SCALE = 0.92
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
    elif material=="stripe":
        return material_patch(material,np.zeros((h,w)),np.zeros((h,w)),face)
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
    if material=="stripe" and mode=="down":
        # 水平底面的蓝白条纹按前后方向（V 轴）交替，确保条纹横向（左右方向）排列喵。
        return np.transpose(material_patch(material,np.zeros((w,h)),np.zeros((w,h)),"down"),(1,0,2)).copy()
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

    def limb_box(self,bone,start,end,width,zfront,zback,material,name,modes=None):
        """输入肢体轴端点，输出沿轴旋转的一整段实体，消除横切碎片与袖口交叠喵。"""
        ax,ay=start; bx,by=end
        length=math.hypot(bx-ax,by-ay)
        cx,cy=(ax+bx)*.5,(ay+by)*.5
        pivot=np.array(_world(cx,cy,(zfront+zback)*.5))
        origin=(pivot[0]-width/PPU/2,pivot[1]-length/PPU/2,(zfront-SIDE_Z)/PPU)
        size=(width/PPU,length/PPU,(zback-zfront)/PPU)
        rotation=[0,0,math.degrees(math.atan2(ax-bx,by-ay))]
        transform=(bedrock_rot_matrix(rotation),np.array([-pivot[0],pivot[1],pivot[2]]))
        return self.model.add_cube(bone,origin,size,pivot=pivot,rotation=rotation,name=name,face_painter=lambda f,w,h:_paint_face(f,w,h,origin,size,material,modes,transform),face_dims_override={"up":(3,3),"down":(3,3)})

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

    def oriented_box(self,bone,center,size,matrix,material,name,mode="north",keep=None):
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
        c = self.model.add_cube(bone,origin,size,pivot=native,rotation=rotation,name=name,face_painter=lambda face,width,height:_paint_face(face,width,height,origin,size,material,modes,transform),face_dims_override=dimensions)
        if keep:
            c["uv"] = {f: uv for f, uv in c["uv"].items() if f in keep}
        return c

    def surface(self,bone,points,normal,material,name,thickness=4,keep=None):
        """输入平面凸面，生成完整斜壳；边界长条保持连续，内层块沿法线收进避免共面闪烁，并无损剔除不可见背面/内壁面喵。"""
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
        if material == "stripe":
            mode = "down"
        elif abs(normal[1])>.9:
            mode="solid"
        else:
            mode="south" if normal[2]>.5 else ("east" if abs(normal[0])>.5 else "north")
        # 封闭体壳仅保留朝外可见的 south 面；开放式兜帽内壁保留 south+north，彻底消除背面与内缝冗余面数且不改变外部轮廓喵。
        face_keep = keep if keep is not None else (("south", "north") if bone == "Hood" else ("south",))
        for index,(position,dimensions,angle,inset) in enumerate(surface_rectangles(polygon)):
            along=axis*math.cos(angle)+other*math.sin(angle)
            across=-axis*math.sin(angle)+other*math.cos(angle)
            matrix=np.column_stack((along,across,normal))
            middle=center+(axis*position[0]+other*position[1]-normal*(thickness/2+inset))/PPU
            size=[dimensions[0]/PPU,dimensions[1]/PPU,thickness/PPU]
            self.oriented_box(bone,middle,size,matrix,material,name+str(index),mode,keep=face_keep)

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

    def profile_volume(self,bone,front,side,material,name,*,bottom_material=None):
        """输入正侧凸轮廓，用封闭旋转壳体制作同一骨骼上的衣服或肢体体积喵。"""
        for index,(normal,points) in enumerate(profile_faces(front,side)):
            mat = bottom_material if (bottom_material is not None and normal[1] > 0.5) else material
            self.surface(bone,points,normal,mat,f"{name}_{index}_",thickness=3)

    def leg_band(self,bone,top,bottom,left_top,right_top,left_bottom,right_bottom,depth_top,depth_bottom,material,name):
        """输入腿段两端截面，输出四面连续倾斜的体块，避免膝盖与袜面台阶喵。"""
        front=[(left_top,top),(right_top,top),(right_bottom,bottom),(left_bottom,bottom)]
        side=[(depth_top[0],top),(depth_top[1],top),(depth_bottom[1],bottom),(depth_bottom[0],bottom)]
        self.profile_volume(bone,front,side,material,name)
        # 分段实心内芯贴合渐收轮廓，彻底杜绝仰视或近景斜看时出现空心透光缝喵。
        tiers = 3 if (bottom - top) >= 24 else (2 if (bottom - top) >= 10 else 1)
        for ti in range(tiers):
            f0, f1 = ti / tiers, (ti + 1) / tiers
            ty0 = top + (bottom - top) * f0
            ty1 = top + (bottom - top) * f1
            lt0 = left_top + (left_bottom - left_top) * f0
            lt1 = left_top + (left_bottom - left_top) * f1
            rt0 = right_top + (right_bottom - right_top) * f0
            rt1 = right_top + (right_bottom - right_top) * f1
            zf0 = depth_top[0] + (depth_bottom[0] - depth_top[0]) * f0
            zf1 = depth_top[0] + (depth_bottom[0] - depth_top[0]) * f1
            zb0 = depth_top[1] + (depth_bottom[1] - depth_top[1]) * f0
            zb1 = depth_top[1] + (depth_bottom[1] - depth_top[1]) * f1
            cl = max(lt0, lt1) + 0.12; cr = min(rt0, rt1) - 0.12
            cf = max(zf0, zf1) + 0.12; cb = min(zb0, zb1) - 0.12
            if cr > cl and cb > cf and ty1 - ty0 > 0.8:
                self.cube(bone, cl, ty0 - (0.15 if ti > 0 else -0.05), cr, ty1 + (0.15 if ti < tiers - 1 else -0.05), cf, cb, material, name=f"{name}SolidCore{ti}")

    def sloped_solid_band(self,bone,top,bottom,left_top,right_top,left_bottom,right_bottom,depth_top,depth_bottom,material,name,*,pad_top=0.0,pad_bot=0.0):
        """正统 YSM 实心主干 + 单轴旋转厚斜板结构：单面整片零中缝、单轴旋转零剪刀裂纹、厚板深埋主干零空洞零 V 形缺口喵。"""
        wt = right_top - left_top; wb = right_bottom - left_bottom
        dt = depth_top[1] - depth_top[0]; db = depth_bottom[1] - depth_bottom[0]
        xm = (left_top + right_top + left_bottom + right_bottom) * 0.25
        zm = (depth_top[0] + depth_top[1] + depth_bottom[0] + depth_bottom[1]) * 0.25
        # 1. 实心内芯（贯穿整段并略向两端延展，彻底杜绝任何仰视/斜视露洞）
        cl = max(left_top, left_bottom) + 0.08; cr = min(right_top, right_bottom) - 0.08
        cf = max(depth_top[0], depth_bottom[0]) + 0.08; cb = min(depth_top[1], depth_bottom[1]) - 0.08
        if cr > cl and cb > cf:
            self.cube(bone, cl, top - pad_top, cr, bottom + pad_bot, cf, cb, material, name=name+"SolidCore")

        # 辅助：从 (y_start, coord_start) 到 (y_end, coord_end) 构造单轴旋转厚斜板，支持两端轻微过盈延展消除段间 V 缝
        def add_x_slope(z0, z1, out_sign_z, tag, mode):
            # 仅绕 X 轴旋转，宽度取窄端全宽（绝不从两侧穿出）
            w_use = min(wt, wb) - 0.06
            thick = min(18.0, min(dt, db) * 0.55)
            p0 = np.array(_world(xm, top, z0)); p0[0] *= -1
            p1 = np.array(_world(xm, bottom, z1)); p1[0] *= -1
            dvec = p0 - p1
            seg_len = float(np.linalg.norm(dvec))
            e_y = dvec / seg_len
            # 沿斜坡方向两端微延展，使相邻斜板在折点处实心咬合零缝隙
            p0_ext = p0 + e_y * (pad_top / PPU)
            p1_ext = p1 - e_y * (pad_bot / PPU)
            full_len = float(np.linalg.norm(p0_ext - p1_ext))
            e_x = np.array([1.0, 0.0, 0.0])
            e_z = np.cross(e_x, e_y); e_z /= np.linalg.norm(e_z)
            if e_z[2] * out_sign_z < 0: e_z = -e_z
            e_x_orth = np.cross(e_y, e_z); e_x_orth /= np.linalg.norm(e_x_orth)
            mat = np.column_stack((e_x_orth, e_y, e_z))
            ctr = 0.5 * (p0_ext + p1_ext) - e_z * (thick * 0.5 / PPU)
            self.oriented_box(bone, ctr, [w_use / PPU, full_len, thick / PPU], mat, material, name+tag, mode=mode, keep=None)

        def add_z_slope(x0, x1, out_sign_x, tag, mode):
            # 仅绕 Z 轴旋转，深度取窄端全深（绝不从前后穿出）
            d_use = min(dt, db) - 0.06
            thick = min(18.0, min(wt, wb) * 0.55)
            p0 = np.array(_world(x0, top, zm)); p0[0] *= -1
            p1 = np.array(_world(x1, bottom, zm)); p1[0] *= -1
            dvec = p0 - p1
            seg_len = float(np.linalg.norm(dvec))
            e_y = dvec / seg_len
            p0_ext = p0 + e_y * (pad_top / PPU)
            p1_ext = p1 - e_y * (pad_bot / PPU)
            full_len = float(np.linalg.norm(p0_ext - p1_ext))
            e_z = np.array([0.0, 0.0, 1.0])
            e_x = np.cross(e_y, e_z); e_x /= np.linalg.norm(e_x)
            if e_x[0] * out_sign_x < 0: e_x = -e_x
            e_z_orth = np.cross(e_x, e_y); e_z_orth /= np.linalg.norm(e_z_orth)
            mat = np.column_stack((e_x, e_y, e_z_orth))
            ctr = 0.5 * (p0_ext + p1_ext) - e_x * (thick * 0.5 / PPU)
            self.oriented_box(bone, ctr, [thick / PPU, full_len, d_use / PPU], mat, material, name+tag, mode=mode, keep=None)

        add_x_slope(depth_top[0], depth_bottom[0], -1.0, "FrontSlope", "north")
        add_x_slope(depth_top[1], depth_bottom[1],  1.0, "BackSlope", "south")
        add_z_slope(left_top, left_bottom,  1.0, "RightSlope", "east")
        add_z_slope(right_top, right_bottom, -1.0, "LeftSlope", "west")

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
        dims=None if material=="stripe" else {"up":(2,2),"down":(2,2)}
        c=self.model.add_cube(bone,origin,size,name=name,face_painter=lambda f,w,h:_paint_face(f,w,h,origin,size,material,modes),face_dims_override=dims)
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
        # 对照官方默认骨架补上双臂父骨 Arm，官方拉弓/盾牌/长矛等对 Arm 的瞄准旋转可直接生效喵。
        self.bone("Arm","Body",FRONT_X,255,690)
        for side,sgn in (("Right",-1),("Left",1)):
            self.bone(side+"Arm","Arm",FRONT_X+sgn*64.5,255,690)
            self.bone(side+"ForeArm",side+"Arm",FRONT_X+sgn*87,338,690)
            self.bone(side+"ElbowFabric",side+"Arm",FRONT_X+sgn*87,338,690)
            self.bone(side+"Hand",side+"ForeArm",FRONT_X+sgn*112,425,686)
            self.bone(side+"HandLocator",side+"Hand",FRONT_X+sgn*115,438,681)
            # 髋关节枢轴收进衣摆内部（y=434，高于 y=446 下摆底缘），奔跑/潜行/坐姿摆腿时大腿顶面永不外翻露台喵。
            self.bone(side+"Leg","Waist",FRONT_X+sgn*35.5,434,684)
            self.bone(side+"LowerLeg",side+"Leg",FRONT_X+sgn*35.5,560,684)
            self.bone(side+"KneeFabric",side+"Leg",FRONT_X+sgn*35.5,560,684)
            self.bone(side+"Foot",side+"LowerLeg",FRONT_X+sgn*35.5,669,684)
            self.bone(side+"AnkleFabric",side+"LowerLeg",FRONT_X+sgn*35.5,669,684)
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
        for name,x,y in (("EyeRightClosed",294,194),("EyeLeftClosed",356,194),("MouthSmile",326,220),("MouthTaunt",326,220),("CheekRight",292,211),("CheekLeft",361,211)):
            self.bone(name,"Head",x,y,621)
        self.bone("Head_NOshadow","Head",FRONT_X,194,651)
        for side,cx in (("Right",295),("Left",357)):
            self.bone("Eye"+side,"Head",cx,195,620)
            for suffix in ("White","Iris"):
                self.bone("Eye"+side+suffix,"Eye"+side,cx,195,620)
            self.bone("ysmGlow_Eye"+side+"Iris","Eye"+side+"Iris",cx,195,620)
            # 星星眼高光挂在 Eye{side}Iris 下，随眨眼（Eye{side} 缩放归零）自动同步消失，彻底消除眨眼冲突喵。
            self.bone("ysmGlow_Eye"+side+"Star","Eye"+side+"Iris",cx,195,617.8)
            self.bone("ysmGlow_Eye"+side+"Heart","Eye"+side+"Iris",cx,195,617.8)
            # 睫毛独立挂在 Head 下，闭眼时直接将 Eye{side} scale 归零并沿 Y 下压睫毛，不再凸出厚眼皮砖块喵。
            self.bone("Eye"+side+"Lash","Head",cx,186,619)
            self.bone("Brow"+side,"Head",cx,178,619)
            self.bone("Brow"+side+"Angry","Head",cx,178,619)
            self.bone("Brow"+side+"Sad","Head",cx,178,619)
        # 表情配件、眼睛样式与多嘴型独立骨骼（默认按 Molang 显隐切换，不干扰原有眨眼与五官骨骼）喵。
        for bname,bx,by,bz in (
            ("ExprBlush",326.5,211,618),
            ("ExprAngry",276,168,615.5),
            ("ExprAwkward",373,170,615.5),
            ("ExprSweat",371,190,615.5),
            ("ExprDark",327,172,617.5),
            ("EyeStyleHappy",326.5,195,617.5),
            ("MouthHappy",326.5,220,620),
            ("MouthSurprise",326.5,220,620),
            ("MouthPout",326.5,220,620),
            ("MouthFlat",326.5,220,620),
            ("MouthSmugOpt",326.5,220,620),
            ("MouthDrool",326.5,221,619.8),
            ("EyeStyleCry",326.5,195,617.5),
            ("MouthCry",326.5,220,620),
        ):
            self.bone(bname,"Head",bx,by,bz)
        # 哭哭眼左右独立倾斜子骨（±7° 委屈斜角，整框旋转零锯齿零错位）喵。
        self.bone("EyeStyleCryRight","EyeStyleCry",296.5,196.0,619.2)
        self.model.bones["EyeStyleCryRight"]["rotation"]=[0,0,-6.5]
        self.bone("EyeStyleCryLeft","EyeStyleCry",356.5,196.0,619.2)
        self.model.bones["EyeStyleCryLeft"]["rotation"]=[0,0,6.5]
        # 抱爱心表情包专用 3D 像素大爱心与飘浮小爱心（挂在 Body 前方，仅在抱爱心动作时显现）喵。
        self.bone("PropHeart","Body",326.5,338,610)
        self.bone("PropMiniHearts","Body",326.5,335,612)
        # 投石子轮盘动作专用 3D 像素石子（挂在 Root 下，便于沿角色朝向 -Z 自由抛物线飞出，默认隐藏）喵。
        self.model.add_bone("PropPebble", "All", pivot=[0.0, 12.0, 0.0])

    def body(self):
        """用旋转长方体构成纤细躯干与胸腰胯曲线，主要轮廓不使用逐行薄切片喵。"""
        # 对照官方默认：脖子是 AllHead 上的单个实心方块，插在躯干中轴线（z 居中 -0.45）里，向下入躯干、向上入头方块喵。
        self.cube("AllHead",312.5,214,340.5,265,660,699,"skin",modes={f:"solid" for f in ("north","south","east","west")},name="ConnectedNeck")
        # 平整光滑的锁骨肤色底块，消除斜切三角面在领口处产生的灰暗碎片阴影喵。
        self.cube("Body",292,248,361,276,650,698,"skin",modes={f:"solid" for f in ("north","south","east","west")},name="VNeckSkin")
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
        # FlaredHoodieHem 自身底面保持深黑布料，避免白色条纹像素从 y=436 外侧接缝渗出喵。
        self.profile_volume("HoodieHem",[(274,374),(378,374),(402,422),(399,436),(252,436),(249,422)],[(638,374),(715,374),(733,422),(727,438),(642,438),(637,423)],"cloth","FlaredHoodieHem")
        # 蓝白条纹内顶严格内收在蓝罗纹内腔（x=261..392, z=649..719, y=435..437），仰视清晰可见且绝不漏出外侧缝喵。
        self.cube("HoodieHem",261,435,392,437,649,719,"stripe",keep={"down"},name="HemRecessedStripeCeiling")
        # 卫衣下摆内侧补一圈深色内衬薄边（y=414..436.5），彻底封住斜壳拐角透光缝喵。
        self.cube("HoodieHem",252.5,414,398.5,436.5,642.5,650,"cloth",name="HemInnerLiningFront")
        self.cube("HoodieHem",252.5,414,398.5,436.5,718,726.5,"cloth",name="HemInnerLiningBack")
        self.cube("HoodieHem",252.5,414,262,436.5,650,718,"cloth",name="HemInnerLiningRight")
        self.cube("HoodieHem",391,414,398.5,436.5,650,718,"cloth",name="HemInnerLiningLeft")
        # 补齐卫衣下摆中上段内衬（y=378..418），彻底封住斜壳左右边缘微小透光细缝喵。
        self.cube("HoodieHem",262,378,391,418,644,720,"cloth",name="HemUpperCore")
        # 卫衣下摆蓝罗纹向上微搭接 1.2px 至 y=434.8，与黑卫衣下沿严丝合缝零白线，同时保留内腔可仰视蓝白条纹喵。
        self.cube("HoodieHem",252,434.8,399,446,642,650,"blue",name="HemRibbingFront")
        self.cube("HoodieHem",252,434.8,399,446,718,727,"blue",name="HemRibbingBack")
        self.cube("HoodieHem",252,434.8,262,446,650,718,"blue",name="HemRibbingRight")
        self.cube("HoodieHem",391,434.8,399,446,650,718,"blue",name="HemRibbingLeft")
        # 领口的两条真实斜边界定 V 领，衣服不会盖住脖子，也不会留下悬空皮肤片喵。
        self.contour_frame("Body",[(287,251),(327,277),(366,251)],SIDE_TORSO,5,"cloth","CollarRim")
        for side,key in (("Right","r"),("Left","l")):
            mirror=lambda p:(p[0] if key=="r" else 2*FRONT_X-p[0],p[1])
            self.limb_box(side+"Arm",mirror((261,256)),mirror((239,340)),37.5,667,713,"sleeve",side+"UpperSleeve")
            self.limb_box(side+"ForeArm",mirror((239,336)),mirror((218,410)),40.5,666,714,"sleeve",side+"LowerSleeve")
            self.limb_box(side+"ForeArm",mirror((218,410)),mirror((214,425)),43.0,665.3,714.7,"blue",side+"RibbedCuff")
            self.limb_box(side+"Hand",mirror((214,425)),mirror((208,451)),35.5,667,710,"skin",side+"HandSolid",modes={f:"solid" for f in ("north","south","east","west","up","down")})
            elbow=FRONT_X+(-87 if key=="r" else 87)
            self.cube(side+"ElbowFabric",elbow-15.5,322.3,elbow+15.5,353.7,669,711,"sleeve",name=side+"ElbowLining")
            self._build_sculpted_leg(side,key)

    def _build_sculpted_leg(self,side,key):
        """略微收细腿围（完整保留渐收美腿曲线、微翘臀线、袜口压痕与斜坡鞋型），100% 实心无缝衔接并深埋入身体内不穿模喵。"""
        cx=FRONT_X+(-35.5 if key=="r" else 35.5)
        material="black_sock" if key=="r" else "white_sock"
        # 1. 贯穿整段大腿的实心主干 + 两段单轴厚斜板（在 y=468 折点互插 1.4px，彻底杜绝 V 形缺口与侧边剪刀裂纹，完整保留饱满曲线与微翘臀线）喵。
        self.cube(side+"Leg",cx-27.0,424.0,cx+27.0,491.5,659.2,706.8,"thigh",name=side+"ThighMasterCore")
        self.sloped_solid_band(side+"Leg",426.0,468.0,cx-27.6,cx+27.6,cx-29.1,cx+29.1,(658.2,710.2),(656.8,714.5),"thigh",side+"ThighUpperCurve",pad_top=0.0,pad_bot=0.0)
        self.sloped_solid_band(side+"Leg",468.0,489.5,cx-29.1,cx+29.1,cx-27.2,cx+27.2,(656.8,714.5),(659.0,707.0),"thigh",side+"ThighLowerTaper",pad_top=0.0,pad_bot=0.6)
        # 2. 整段顺滑连续斜坡过膝袜（单轴整片斜板，零中缝、零空心、零锯齿）喵。
        self.sloped_solid_band(side+"Leg",488.0,562.0,cx-27.2,cx+27.2,cx-22.8,cx+22.8,(659.0,707.0),(662.0,704.0),material,side+"UpperSmoothSock",pad_top=0.0,pad_bot=0.0)
        self.sloped_solid_band(side+"LowerLeg",558.0,671.0,cx-22.8,cx+22.8,cx-18.8,cx+18.8,(662.0,704.0),(667.0,704.0),material,side+"LowerSmoothSock",pad_top=0.0,pad_bot=0.0)
        # 4. 极简两块实心斜坡脚型：1 块实心脚底/脚跟方块 + 1 块整片旋转实心脚背斜坡，干净利落绝无切片台阶喵。
        fl,fr=cx-18.6,cx+18.6
        # 4a. 脚跟/脚掌实心主块（后跟对齐脚踝 z=704，前掌延伸至 z=637，鞋头高度 13px 秀气贴地）
        self.cube(side+"Foot",fl,683.5,fr,697.0,637.0,704.0,material,name=side+"FootSoleBase")
        # 4b. 脚踝衔接后跟块（y=669..684.5，严密承接小腿后跟）
        self.cube(side+"Foot",fl,669.0,fr,684.5,666.5,704.0,material,name=side+"FootHeelBase")
        # 4c. 脚背单一整片旋转斜坡实心块（从脚踝前缘 (z=667, y=669.5) 平滑斜切至脚尖上沿 (z=637.5, y=684.0)）
        p_top = np.array(_world(cx, 669.5, 667.0)); p_top[0] *= -1
        p_toe = np.array(_world(cx, 684.0, 637.5)); p_toe[0] *= -1
        along_instep = p_toe - p_top
        len_instep = float(np.linalg.norm(along_instep))
        along_instep /= len_instep
        r_axis = np.array([1.0, 0.0, 0.0])
        n_instep = np.cross(r_axis, along_instep); n_instep /= np.linalg.norm(n_instep)
        if n_instep[1] < 0: n_instep = -n_instep
        across_instep = np.cross(n_instep, r_axis); across_instep /= np.linalg.norm(across_instep)
        mat_instep = np.column_stack((r_axis, across_instep, n_instep))
        instep_thick = 11.5 / PPU
        ctr_instep = (p_top + p_toe) * 0.5 - n_instep * (instep_thick * 0.5)
        self.oriented_box(side+"Foot", ctr_instep, [(fr - fl - 0.12) / PPU, len_instep, instep_thick], mat_instep, material, side+"FootInstepSlope", mode="north", keep=None)
        # 5. 膝盖与脚踝实心内收衔接块：KneeFabric 自动旋转半角（坐姿 90° 时转 45°），29px 高度恰好完整填满大腿与小腿前缘斜角空位、站立完全藏于腿内喵。
        self.cube(side+"KneeFabric",cx-21.8,545.5,cx+21.8,574.5,663.2,702.8,material,name=side+"KneeJoin")
        self.cube(side+"AnkleFabric",cx-17.8,662,cx+17.8,675,668.0,703.0,material,name=side+"AnkleJoin")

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
        self.cube("Head",273,153.6,381,234,621.4,681,"skin",modes={f:"solid" for f in ("north","south","east","west")})
        # 独立无阴影脸盘，规避游戏内原版硬阴影把脸照脏，保持白净通透的方块人二次元质感喵。
        self.cube("Head_NOshadow",273,153.6,381,234,620.9,622.2,"skin",modes={f:"solid" for f in ("north","south","east","west")},name="FaceNoShadowPlate")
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
        # 去掉脸颊两侧多余的小方块头发，只保留垂下的侧发锁块与发梢喵。
        for bone,left,top,right,bottom in (("HairRight",264,229,278,255),("HairRight",276,241,283,255),("HairRight",264,253,274,266),("HairLeft",375,229,388,255),("HairLeft",369,246,378,266)):
            self.cube(bone,left,top,right,bottom,619,637,"hair",name="BlueTippedLock")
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
        """对标可爱方块人二次元脸：柔和中性白眼白、饱满深邃星蓝紫大眼、柔和灰白高光、紧贴上睫毛、自然淡晕腮红与精致小猫嘴喵。"""
        lash=(40,22,24)
        lash_tip=(54,28,30)
        for side,left,right in (("Right",278,315),("Left",338,375)):
            # 眼眶底色与干净中性白眼白（避免刺眼冷蓝白导致瞪眼感），外侧留 1 格柔和灰影，内侧由虹膜饱满贴齐喵。
            self.solid("Eye"+side+"White",left,185.0,right,205.6,620.05,621.1,(246,222,208),"EyeSocket")
            self.solid("Eye"+side+"White",left+0.4,185.8,right-0.4,205.0,619.25,620.3,(238,240,245),"Sclera")
            # 对标鲸鱼娘眼白与瞳孔比例：外侧留足约 8px 干净眼白（外缘 3.6px 浅灰影）、内侧留 5px 眼白，瞳孔缩至方正 23.6px 清爽不拥挤喵。
            if side=="Right":
                self.solid("Eye"+side+"White",left+0.4,185.8,left+4.0,205.0,619.15,619.85,(214,218,228),"ScleraOuterShade")
                iris_l,iris_r=left+8.2,right-5.2
            else:
                self.solid("Eye"+side+"White",right-4.0,185.8,right-0.4,205.0,619.15,619.85,(214,218,228),"ScleraOuterShade")
                iris_l,iris_r=left+5.2,right-8.2
            iris_cx=(iris_l+iris_r)/2
            glow="ysmGlow_Eye"+side+"Iris"
            # 自发光虹膜：深邃靛蓝上阴影 + 中段星蓝紫 + 柔和灰白小方块高光 + 下段天蓝亮带 + 柔粉反光 + 细深蓝底边喵。
            self.solid(glow,iris_l,186.0,iris_r,204.6,618.75,619.55,(34,42,88),"IrisBase")
            self.solid(glow,iris_l+1.2,186.4,iris_r-1.2,193.0,618.55,619.15,(46,56,112),"IrisUpperShadow")
            self.solid(glow,iris_l+1.2,193.0,iris_r-1.2,198.2,618.55,619.15,(60,76,142),"IrisMidBand")
            self.solid(glow,iris_l+1.2,198.2,iris_r-1.2,203.6,618.45,619.15,(68,148,214),"IrisLowerCyan")
            self.solid(glow,iris_l+3.0,199.4,iris_r-3.0,203.2,618.25,618.95,(116,196,238),"IrisLowerBright")
            # 柔粉像素反光块 + 柔和灰白高光（随 23.6px 瞳孔同步收窄，神态清澈灵动）喵。
            self.solid(glow,iris_cx-3.4,200.2,iris_cx+3.4,203.0,618.05,618.75,(232,178,204),"IrisPinkBounce")
            self.solid(glow,iris_cx-2.0,191.0,iris_cx+2.0,197.0,617.95,618.7,(196,204,222),"IrisBlockHighlight")
            self.solid(glow,iris_l,203.6,iris_r,204.8,618.3,619.0,(28,40,86),"IrisBottomRim")

            # 独立挂在 Head 下的浓密 L 形上睫毛与下垂外眼角方块，紧贴眼眶上缘无缝隙（闭眼仅沿 Y 下滑不吐砖）喵。
            lash_bone="Eye"+side+"Lash"
            self.solid(lash_bone,left-1.2,182.8,right+1.2,186.8,617.7,619.8,lash,"UpperLashBar")
            if side=="Right":
                self.solid(lash_bone,left-4.4,186.4,left+0.8,189.6,617.8,619.7,lash_tip,"OuterLashWingA")
                self.solid(lash_bone,left-2.6,189.0,left+0.6,192.4,617.9,619.7,lash_tip,"OuterLashWingB")
            else:
                self.solid(lash_bone,right-0.8,186.4,right+4.4,189.6,617.8,619.7,lash_tip,"OuterLashWingA")
                self.solid(lash_bone,right-0.6,189.0,right+2.6,192.4,617.9,619.7,lash_tip,"OuterLashWingB")

            # 淡蜜桃粉双眼皮折痕（略微上拱）+ 纤细深灰蓝眉毛喵。
            self.solid("Head_NOshadow",left+6.5,179.4,right-6.5,180.8,620.3,621.1,(228,176,164),"DoubleEyelidCrease")
            if side=="Right":
                self.solid("BrowRight",286,173.8,312,175.8,618.4,619.8,(50,52,64),"BlockyBrow",[0,0,4])
            else:
                self.solid("BrowLeft",341,173.8,367,175.8,618.4,619.8,(50,52,64),"BlockyBrow",[0,0,-4])

        # 极柔和鼻梁淡影 + 下巴轻影，融入脸部肤色不突兀喵。
        self.solid("Head_NOshadow",278,231.8,375,233.8,620.25,621.3,(224,185,166),"ChinSoftBevel")

        # 极浅暖桃腮红渐变（柔和融进双颊，不做生硬亮粉贴片）喵。
        for side,bx0,bx1 in (("Right",278,300),("Left",353,375)):
            self.solid("Cheek"+side,bx0,206.5,bx1,215.5,620.3,621.05,(239,204,195),"PixelBlushOuter")
            self.solid("Cheek"+side,bx0+4.0,208.0,bx1-4.0,213.8,620.2,620.95,(236,191,184),"PixelBlushCore")

        # 精致小巧淡粉小猫嘴 ω（纤细柔和，中央一点深褐锚点）喵。
        self.solid("MouthSmile",320.2,218.2,322.6,219.6,619.85,620.9,(216,154,148),"CatMouthRightUp")
        self.solid("MouthSmile",322.0,219.2,326.0,220.4,619.85,620.9,(216,154,148),"CatMouthRightDip")
        self.solid("MouthSmile",325.6,218.6,327.4,219.8,619.85,620.9,(212,148,142),"CatMouthCenter")
        self.solid("MouthSmile",327.0,219.2,331.0,220.4,619.85,620.9,(216,154,148),"CatMouthLeftDip")
        self.solid("MouthSmile",330.4,218.2,332.8,219.6,619.85,620.9,(216,154,148),"CatMouthLeftUp")

        # 雌小鬼坏笑嘴（MouthTaunt 置于正面贴脸层由 pre_parallel2 控显隐）：不对称高挑坏笑上唇 + 小虎牙 + 俏皮斜张粉嘴喵。
        def _build_mesugaki_mouth(bone: str, prefix: str) -> None:
            c_lip = (98, 44, 54)
            c_deep = (158, 62, 76)
            c_tongue = (232, 124, 136)
            c_hi = (246, 158, 166)
            c_fang = (255, 250, 250)
            # 不对称上挑唇线：左低右高俏皮上扬，右侧尖角高挑出雌小鬼嘲讽感喵。
            self.solid(bone, 316.8, 218.2, 319.6, 219.8, 619.28, 620.5, c_lip, f"{prefix}CornerL", [0, 0, 18])
            self.solid(bone, 318.6, 217.6, 326.8, 219.0, 619.28, 620.5, c_lip, f"{prefix}LipLeft", [0, 0, -6])
            self.solid(bone, 325.6, 216.6, 333.8, 218.0, 619.28, 620.5, c_lip, f"{prefix}LipRight", [0, 0, -14])
            self.solid(bone, 332.6, 214.6, 337.2, 216.6, 619.26, 620.5, c_lip, f"{prefix}SmirkFlick", [0, 0, -32])
            # 偏右微开的俏皮笑腔（左窄右宽，带深红上影与暖粉舌面）喵。
            self.solid(bone, 320.2, 218.4, 334.4, 220.4, 619.55, 620.75, c_deep, f"{prefix}CavityTop")
            self.solid(bone, 322.0, 220.0, 333.2, 221.8, 619.48, 620.65, c_tongue, f"{prefix}TongueMid")
            self.solid(bone, 324.4, 221.4, 331.4, 222.7, 619.45, 620.6, c_hi, f"{prefix}TongueBot")
            # 标志性单侧小虎牙（贴在右挑上唇下沿，一眼辨识雌小鬼坏笑）喵。
            self.solid(bone, 329.8, 217.0, 332.4, 219.4, 619.18, 620.3, c_fang, f"{prefix}Fang")

        _build_mesugaki_mouth("MouthTaunt", "Taunt")

        # --- 可切换眉毛样式（生气斜眉 / 委屈八字眉）喵 ---
        self.solid("BrowRightAngry",286,174.5,313,176.8,618.3,619.7,(50,52,64),"AngryBrowR",[0,0,16])
        self.solid("BrowLeftAngry",340,174.5,367,176.8,618.3,619.7,(50,52,64),"AngryBrowL",[0,0,-16])
        self.solid("BrowRightSad",285,174.2,312,176.4,618.3,619.7,(50,52,64),"SadBrowR",[0,0,-16])
        self.solid("BrowLeftSad",341,174.2,368,176.4,618.3,619.7,(50,52,64),"SadBrowL",[0,0,16])

        # --- 可切换眼睛样式：1=贴脸 > < 眼（直接隐藏原眼球与睫毛，无凸出遮挡块），2=闪亮星星眼（挂在虹膜骨下自动随眨眼消失）喵 ---
        # 右眼（画面左侧）为 ">" ，左眼（画面右侧）为 "<" ，斜条精致利落且贴脸无锯齿喵。
        self.solid("EyeStyleHappy",283.0,190.4,310.0,193.6,619.4,620.5,lash,"SquintRUpper",[0,0,21])
        self.solid("EyeStyleHappy",283.0,197.6,310.0,200.8,619.4,620.5,lash,"SquintRLower",[0,0,-21])
        self.solid("EyeStyleHappy",306.8,194.0,310.6,197.2,619.4,620.5,lash,"SquintRTip")
        self.solid("EyeStyleHappy",343.0,190.4,370.0,193.6,619.4,620.5,lash,"SquintLUpper",[0,0,-21])
        self.solid("EyeStyleHappy",343.0,197.6,370.0,200.8,619.4,620.5,lash,"SquintLLower",[0,0,21])
        self.solid("EyeStyleHappy",342.4,194.0,346.2,197.2,619.4,620.5,lash,"SquintLTip")
        # --- 哭哭眼（1:1 精细还原 1000102749.jpg：加粗外挑眼尾紫褐上睫毛 + 厚实内/下深褐眼眶 + 方正奶白大眼 + 右眼外下角细腻细描边垂泪滴，开启自动禁眨眼）喵 ---
        c_cry_dark = (46, 30, 32)      # 深褐眼眶主色
        c_cry_wing = (72, 44, 58)      # 外眼角紫褐粗睫毛点缀（呼应参考图外侧深紫棕眼尾）
        c_cry_white = (246, 248, 255)  # 奶白眼白
        c_cry_shade = (230, 236, 246)  # 眼白底部极淡阴影层次

        # 左画侧（角色右眼 EyeStyleCryRight，整体微斜 -6.5°）：
        # 高方正比例 (宽 27px × 高 23px)，加粗上睫毛 + 外挑眼尾 + 粗内侧/底边 + 细外侧边
        rl, rr, rt, rb = 283.0, 310.0, 184.0, 207.0
        # 奶白主体 + 底部极轻阴影带
        self.solid("EyeStyleCryRight", rl + 2.0, rt + 3.6, rr - 3.2, rb - 3.0, 619.25, 620.3, c_cry_white, "CryWhiteR")
        self.solid("EyeStyleCryRight", rl + 2.0, rb - 5.2, rr - 3.2, rb - 3.0, 619.15, 620.2, c_cry_shade, "CryWhiteShadeR")
        # 粗实上睫毛 + 外侧紫褐眼尾翼（参考图标志性外挑粗睫毛）
        self.solid("EyeStyleCryRight", rl - 0.6, rt, rr + 0.6, rt + 4.0, 618.85, 620.1, c_cry_dark, "CryTopR")
        self.solid("EyeStyleCryRight", rl - 5.8, rt + 0.8, rl + 0.6, rt + 5.2, 618.80, 620.0, c_cry_wing, "CryWingR")
        # 粗实内侧边 (3.6px) + 粗实下边 (3.4px) + 较细外侧边 (2.2px)
        self.solid("EyeStyleCryRight", rr - 3.6, rt + 2.0, rr, rb, 618.85, 620.1, c_cry_dark, "CryInnerR")
        self.solid("EyeStyleCryRight", rl, rb - 3.4, rr, rb, 618.85, 620.1, c_cry_dark, "CryBotR")
        self.solid("EyeStyleCryRight", rl, rt + 2.0, rl + 2.2, rb, 618.85, 620.1, c_cry_dark, "CryOuterR")

        # 右画侧（角色左眼 EyeStyleCryLeft，整体微斜 +6.5°）：
        # 同款加粗上睫毛 + 外挑紫褐眼尾 + 粗内侧/下边 + 外下角细腻细描边垂泪滴（不是粗笨阶梯！）
        ll, lr, lt, lb = 343.0, 370.0, 184.0, 207.0
        tx0 = 359.2   # 外下角垂泪滴起始 X（占外侧约 38% 宽度，小巧精致）
        ty_bot = 211.2  # 垂泪滴下探底沿
        # 奶白主体（主眼框 + 外下角垂泪滴连成一体）
        self.solid("EyeStyleCryLeft", ll + 3.2, lt + 3.6, lr - 1.6, lb - 3.0, 619.25, 620.3, c_cry_white, "CryWhiteL")
        self.solid("EyeStyleCryLeft", tx0 + 1.4, lb - 3.6, lr - 1.4, ty_bot - 1.5, 619.20, 620.25, c_cry_white, "CryTearDropFillL")
        self.solid("EyeStyleCryLeft", tx0 + 1.4, ty_bot - 3.2, lr - 1.4, ty_bot - 1.5, 619.12, 620.2, c_cry_shade, "CryTearDropShadeL")
        # 粗实上睫毛 + 外侧紫褐眼尾翼
        self.solid("EyeStyleCryLeft", ll - 0.6, lt, lr + 0.6, lt + 4.0, 618.85, 620.1, c_cry_dark, "CryTopL")
        self.solid("EyeStyleCryLeft", lr - 0.6, lt + 0.8, lr + 5.8, lt + 5.2, 618.80, 620.0, c_cry_wing, "CryWingL")
        # 粗实内侧边 (3.6px) + 粗实内下边 (3.4px)
        self.solid("EyeStyleCryLeft", ll, lt + 2.0, ll + 3.6, lb, 618.85, 620.1, c_cry_dark, "CryInnerL")
        self.solid("EyeStyleCryLeft", ll, lb - 3.4, tx0 + 1.6, lb, 618.85, 620.1, c_cry_dark, "CryBotInL")
        # 细腻细描边泪滴轮廓 (1.5px 细线，干净精致绝不笨重)
        self.solid("EyeStyleCryLeft", tx0, lb - 3.0, tx0 + 1.6, ty_bot, 618.90, 620.1, c_cry_dark, "CryTearEdgeInL")
        self.solid("EyeStyleCryLeft", tx0, ty_bot - 1.6, lr, ty_bot, 618.90, 620.1, c_cry_dark, "CryTearEdgeBotL")
        self.solid("EyeStyleCryLeft", lr - 1.6, lt + 3.0, lr, ty_bot, 618.90, 620.1, c_cry_dark, "CryOuterThinL")

        # --- 哭哭嘴（还原 1000102749.jpg：双眼里侧下方的柔和桃粉雾感小圆嘴，无黑边超软萌）喵 ---
        self.solid("MouthCry", 322.5, 215.2, 330.5, 221.2, 619.75, 620.7, (246, 200, 198), "CryMouthHalo")
        self.solid("MouthCry", 323.8, 216.2, 329.2, 220.2, 619.55, 620.5, (238, 162, 168), "CryMouthCore")
        # 星星眼自发光四角星高光（挂在 ysmGlow_Eye{side}Star 下，眨眼时与瞳孔同步闭眼绝不悬浮穿帮）喵。
        for side,left,right in (("Right",278,315),("Left",338,375)):
            iris_cx = ((left+8.2)+(right-5.2))/2 if side=="Right" else ((left+5.2)+(right-8.2))/2
            sb = "ysmGlow_Eye" + side + "Star"
            self.solid(sb,iris_cx-1.8,189.2,iris_cx+1.8,201.6,617.45,618.15,(255,246,186),"StarEyeV"+side)
            self.solid(sb,iris_cx-6.2,193.6,iris_cx+6.2,197.2,617.45,618.15,(255,246,186),"StarEyeH"+side)
            self.solid(sb,iris_cx-3.4,192.0,iris_cx+3.4,198.8,617.35,618.05,(255,255,240),"StarEyeCore"+side)
            # 爱心眼（大号纯正像素风 7x6 网格，占满虹膜核心区，挂在虹膜骨下自动同步眨眼）喵。
            hb = "ysmGlow_Eye" + side + "Heart"
            px = 2.4
            ox0 = iris_cx - 3.5 * px
            oy0 = 188.6
            hc_main = (255, 92, 142)
            hc_deep = (224, 52, 102)
            hc_hi = (255, 224, 238)
            # 7x6 像素爱心逐行条块：严格对齐 px=2.4 像素格，边缘利落无小数锯齿喵。
            heart_eye_spans = [
                (0, 1, 3, hc_main), (0, 4, 6, hc_main),
                (1, 0, 7, hc_main),
                (2, 0, 7, hc_main),
                (3, 1, 6, hc_main),
                (4, 2, 5, hc_deep),
                (5, 3, 4, hc_deep),
            ]
            for r_idx, (row, c0, c1, col) in enumerate(heart_eye_spans):
                self.solid(hb, ox0 + c0 * px, oy0 + row * px, ox0 + c1 * px, oy0 + (row + 1) * px, 617.42, 618.12, col, f"HeartEyeR{r_idx}" + side)
            # 像素高光点（左上角单格高光 + 次高光，增强 Minecraft 像素画质感）喵。
            self.solid(hb, ox0 + 1 * px, oy0 + 1 * px, ox0 + 2 * px, oy0 + 2 * px, 617.28, 617.92, hc_hi, "HeartEyeHi1" + side)
            self.solid(hb, ox0 + 5 * px, oy0 + 1 * px, ox0 + 6 * px, oy0 + 2 * px, 617.30, 617.92, (255, 174, 204), "HeartEyeHi2" + side)

        # --- 可切换嘴型（1=开心张嘴D, 2=惊讶o, 3=委屈撇嘴, 4=呆萌一字, 5=坏笑）喵 ---
        self.solid("MouthHappy",318.5,217.0,334.5,223.8,619.65,620.8,(162,78,84),"HappyMouthBg")
        self.solid("MouthHappy",320.5,220.4,332.5,223.4,619.5,620.5,(232,142,146),"HappyMouthTongue")
        self.solid("MouthHappy",318.0,216.6,335.0,217.8,619.45,620.6,(196,120,118),"HappyMouthTop")

        self.solid("MouthSurprise",323.0,217.2,330.0,223.4,619.65,620.8,(168,84,90),"SurpriseMouthBg")
        self.solid("MouthSurprise",324.4,219.6,328.6,222.4,619.5,620.5,(228,144,148),"SurpriseMouthInner")

        self.solid("MouthPout",320.2,219.6,324.2,221.0,619.75,620.85,(212,148,142),"PoutMouthL",[0,0,15])
        self.solid("MouthPout",323.6,218.6,329.4,219.9,619.75,620.85,(212,148,142),"PoutMouthMid")
        self.solid("MouthPout",328.8,219.6,332.8,221.0,619.75,620.85,(212,148,142),"PoutMouthR",[0,0,-15])

        self.solid("MouthFlat",320.5,219.0,332.5,220.4,619.75,620.85,(210,146,140),"FlatMouthBar")

        _build_mesugaki_mouth("MouthSmugOpt", "SmugOpt")

        # 流口水嘴型（参考表情包2：微微张开的软萌嘴 + 嘴角垂下的晶莹冰白像素口水滴）喵。
        self.solid("MouthDrool",319.5,217.2,333.5,223.0,619.65,620.8,(176,94,98),"DroolMouthBg")
        self.solid("MouthDrool",321.5,219.6,331.5,222.4,619.5,620.5,(236,156,160),"DroolMouthInner")
        self.solid("MouthDrool",328.8,221.0,331.6,227.5,618.8,619.9,(228,244,255),"DroolStream")
        self.solid("MouthDrool",328.0,226.8,332.4,231.2,618.7,619.9,(212,238,255),"DroolDrop")
        self.solid("MouthDrool",329.2,227.8,330.6,229.6,618.5,619.4,(255,255,255),"DroolSpec")

        # --- 5 款表情配件：1=脸红, 2=愤怒💢, 3=尴尬||||, 4=流汗💧, 5=脸黑 ---
        for side,bx0,bx1 in (("R",276,302),("L",351,377)):
            self.solid("ExprBlush",bx0,206.2,bx1,215.4,619.8,620.6,(246,184,186),"BlushPad"+side)
            for idx,ox in enumerate((5.0, 11.8, 18.6)):
                self.solid("ExprBlush",bx0+ox,208.2,bx0+ox+1.6,213.6,619.55,620.2,(236,136,148),f"BlushSlash{side}{idx}",[0,0,16])
        # 愤怒井字青筋（右上额）
        ang_c=(232,68,78)
        self.solid("ExprAngry",270,162,276,164.4,614.8,615.8,ang_c,"AngryTL_H")
        self.solid("ExprAngry",273.6,158,276,164.4,614.8,615.8,ang_c,"AngryTL_V")
        self.solid("ExprAngry",278.5,162,284.5,164.4,614.8,615.8,ang_c,"AngryTR_H")
        self.solid("ExprAngry",278.5,158,280.9,164.4,614.8,615.8,ang_c,"AngryTR_V")
        self.solid("ExprAngry",270,166.8,276,169.2,614.8,615.8,ang_c,"AngryBL_H")
        self.solid("ExprAngry",273.6,166.8,276,173.2,614.8,615.8,ang_c,"AngryBL_V")
        self.solid("ExprAngry",278.5,166.8,284.5,169.2,614.8,615.8,ang_c,"AngryBR_H")
        self.solid("ExprAngry",278.5,166.8,280.9,173.2,614.8,615.8,ang_c,"AngryBR_V")
        # 尴尬竖线（左上额）
        for idx,(sx,sy0,sy1) in enumerate(((364,158,180),(369,160,183),(374,158,181),(379,161,179))):
            self.solid("ExprAwkward",sx,sy0,sx+2.2,sy1,614.8,615.8,(98,128,176),f"AwkwardLine{idx}")
        # 流汗水滴（左脸颊外侧）
        self.solid("ExprSweat",369.5,180,373.5,185,614.9,616.0,(122,196,248),"SweatTip")
        self.solid("ExprSweat",367.5,184.5,375.5,191,614.9,616.0,(122,196,248),"SweatMid")
        self.solid("ExprSweat",366.5,190,376.5,196.5,614.9,616.0,(112,188,244),"SweatDrop")
        self.solid("ExprSweat",368.5,196,374.5,198.5,614.9,616.0,(112,188,244),"SweatBot")
        self.solid("ExprSweat",368.8,189.5,371.2,194.2,614.65,615.5,(232,248,255),"SweatSpec")
        # 脸黑阴影（贴脸 4 阶柔和紫灰渐变，藏在刘海后方不盖刘海，配合眼窝上半区阴影与细竖线营造经典二次元黑脸氛围）喵。
        self.solid("ExprDark",273.2,154.0,380.8,178.0,620.1,620.85,(102,94,124),"DarkGrad1")
        self.solid("ExprDark",273.2,178.0,380.8,187.0,620.1,620.85,(144,132,154),"DarkGrad2")
        self.solid("ExprDark",273.2,187.0,380.8,195.5,620.1,620.85,(188,168,174),"DarkGrad3")
        self.solid("ExprDark",273.2,195.5,380.8,203.0,620.1,620.85,(222,196,192),"DarkGrad4")
        # 眼部上半区微暗压抑阴影（仅轻盖眼白与虹膜上缘，不遮挡睫毛和刘海）喵。
        for side,el,er in (("R",278.4,314.6),("L",338.4,374.6)):
            self.solid("ExprDark",el,186.2,er,192.2,617.95,618.55,(84,78,108),"DarkEyeTop"+side)
        # 经典细长阴郁竖线（额侧与鼻梁两侧）喵。
        for idx,(dx,dy0,dy1) in enumerate(((277,178,201),(284,180,204),(321,182,202),(331,182,202),(369,180,204),(376,178,201))):
            self.solid("ExprDark",dx,dy0,dx+1.3,dy1,619.85,620.4,(88,82,114),f"DarkGloomLine{idx}")

        # --- 给心心 3D 蓬松爱心抱枕（多层阶梯鼓包立体造型，侧面饱满像真实抱枕 + 两侧飘浮小爱心）喵 ---
        hc_rim = (218, 68, 96)
        hc_main = (248, 102, 128)
        hc_puff = (255, 134, 158)
        hc_glow = (255, 186, 204)
        # 以 x=326.5, y=310..373, z中心=604 构建四层阶梯膨胀的 3D 像素抱枕（总厚度 ~52px 约 2.1u）喵。
        # Layer 0：外圈深珊瑚粉滚边轮廓（厚度 18px）
        pillow_l0 = [
            (310, 317, 299, 322), (310, 317, 331, 354),
            (317, 325, 292, 361),
            (325, 335, 290, 363),
            (335, 344, 294, 359),
            (344, 352, 301, 352),
            (352, 359, 309, 344),
            (359, 366, 317, 336),
            (366, 372, 322, 331),
        ]
        for idx, (y0, y1, x0, x1) in enumerate(pillow_l0):
            self.solid("PropHeart", x0, y0, x1, y1, 595.0, 613.0, hc_rim, f"HeartPillowRim{idx}")
        # Layer 1：主蓬松枕身（前后外鼓至 z=587..621，厚度 34px）
        pillow_l1 = [
            (314, 321, 303, 321), (314, 321, 332, 350),
            (321, 335, 296, 357),
            (335, 344, 300, 353),
            (344, 352, 306, 347),
            (352, 359, 313, 340),
            (359, 365, 320, 333),
        ]
        for idx, (y0, y1, x0, x1) in enumerate(pillow_l1):
            self.solid("PropHeart", x0, y0, x1, y1, 587.0, 621.0, hc_main, f"HeartPillowBody{idx}")
        # Layer 2：中央鼓包软垫面（前后鼓起至 z=581..627，厚度 46px，立体抱枕弧面感）
        pillow_l2 = [
            (318, 325, 305, 319), (318, 325, 334, 348),
            (325, 338, 302, 351),
            (338, 347, 308, 345),
            (347, 355, 315, 338),
        ]
        for idx, (y0, y1, x0, x1) in enumerate(pillow_l2):
            self.solid("PropHeart", x0, y0, x1, y1, 581.0, 627.0, hc_puff, f"HeartPillowDome{idx}")
        # Layer 3：饱满柔光顶面 + 像素高光点（z=578..630，厚度 52px，左右双瓣饱满 Q 弹）
        self.solid("PropHeart", 307, 322, 317, 331, 578.0, 630.0, hc_glow, "HeartPillowPuffL")
        self.solid("PropHeart", 336, 322, 346, 331, 578.0, 630.0, hc_puff, "HeartPillowPuffR")
        self.solid("PropHeart", 312, 330, 341, 343, 579.0, 629.0, hc_puff, "HeartPillowCenter")
        # 两侧飘浮小爱心（左1右2，营造表情包4同款爱心环绕感）喵。
        for m_idx,(mx,my) in enumerate(((252,324),(264,360),(394,332),(384,364))):
            self.solid("PropMiniHearts",mx-6,my-4,mx-1,my+1,608,613,hc_main,f"MiniHeartTL{m_idx}")
            self.solid("PropMiniHearts",mx+1,my-4,mx+6,my+1,608,613,hc_main,f"MiniHeartTR{m_idx}")
            self.solid("PropMiniHearts",mx-5,my,mx+5,my+5,608,613,hc_main,f"MiniHeartMid{m_idx}")
            self.solid("PropMiniHearts",mx-2.5,my+4,mx+2.5,my+8,608,613,hc_main,f"MiniHeartTip{m_idx}")

    def _star(self):
        """按行合并四角星实体条并用像素贴图精确还原彩虹/蓝紫渐变，方块数从 156 降至 24 且轮廓像素 100% 不变喵。"""
        widths=[0,0,0,1,1,2,3,4,7,5,3,2,1,1,0,0,0]
        cell=2.5
        for bone in ("Star","StarBase"):
            self.model.bones[bone]["rotation"]=[0,0,-6]
            self.solid(bone,371.5,144,378,150,614.4,619.3,MATERIAL["hair"],"StarMount")
        # 将宽度相同的连续行合并成整块横向条，既保留完全一致的星形剪影，又省去 85% 冗余小方块喵。
        spans=[]
        r=0
        while r<len(widths):
            r2=r+1
            while r2<len(widths) and widths[r2]==widths[r]:
                r2+=1
            spans.append((r,r2,widths[r]))
            r=r2
        def _star_rgb(row_idx,col_idx,is_base):
            if is_base:
                t=np.clip(.58*(col_idx+7)/14+.42*row_idx/16,0,1)
                return tuple(int(v) for v in np.rint(np.array([130,75,202])*(1-t)+np.array([36,187,240])*t))
            horizontal=col_idx/7; vertical=(row_idx-8)/8
            weights=np.array([max(0,-vertical),max(0,horizontal),max(0,vertical),max(0,-horizontal),max(0,.4-abs(horizontal)-abs(vertical))])
            colors=np.array([(250,51,40),(35,179,249),(43,190,65),(255,224,47),(122,230,125)])
            rgb=(weights[:,None]*colors).sum(axis=0)/weights.sum()
            return tuple(int(v) for v in rgb)
        for r0,r1,half in spans:
            cols=2*half+1
            rows=r1-r0
            left=375+(-half-.5)*cell; right=375+(half+.5)*cell
            top=127.5+r0*cell; bottom=127.5+r1*cell
            origin=_world(left,bottom,612.5)
            size=((right-left)/PPU,(bottom-top)/PPU,(614.6-612.5)/PPU)
            for bone,is_base,label in (("Star",False,"SolidPixelStarBar"),("StarBase",True,"SolidPixelStarBaseBar")):
                grid=np.zeros((rows,cols,4),dtype=np.uint8)
                for dr in range(rows):
                    for dc in range(cols):
                        grid[dr,dc,:3]=_star_rgb(r0+dr,-half+dc,is_base)
                        grid[dr,dc,3]=255
                def _paint_bar(face,w,h,g=grid):
                    img=Image.fromarray(g,"RGBA")
                    if face=="south":
                        img=img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
                    elif face in ("east","west"):
                        col_img=g[:,0:1,:] if face=="east" else g[:,-1:,:]
                        img=Image.fromarray(col_img,"RGBA")
                    elif face in ("up","down"):
                        row_img=g[0:1,:,:] if face=="up" else g[-1:,:,:]
                        img=Image.fromarray(row_img,"RGBA")
                    return np.asarray(img.resize((max(1,w),max(1,h)),Image.Resampling.NEAREST))
                dims={"north":(cols*2,rows*2),"south":(cols*2,rows*2),"east":(2,rows*2),"west":(2,rows*2),"up":(cols*2,2),"down":(cols*2,2)}
                cube=self.model.add_cube(bone,origin,size,name=label,face_painter=_paint_bar,face_dims_override=dims)
                if not is_base:
                    self.star_uv.append({"row":r0,"column":-half,"faces":cube["uv"],"base_color":list(_star_rgb(r0,0,True))})

        # --- 投石子：标准 Minecraft 方形圆石小方块（单一正方体 + 8x8 经典圆石像素纹理，以 (0,12,0) 为旋转中心）喵 ---
        cobble_palette = {
            0: (106, 108, 114, 255),  # 缝隙深灰
            1: (132, 136, 142, 255),  # 石面中灰
            2: (156, 160, 166, 255),  # 亮石面
            3: (178, 182, 188, 255),  # 高光棱
            4: ( 84,  86,  92, 255),  # 暗裂纹
        }
        cobble_grid = [
            [1, 2, 2, 0, 1, 2, 1, 0],
            [2, 3, 2, 0, 2, 3, 2, 1],
            [1, 1, 0, 4, 1, 1, 0, 4],
            [0, 4, 1, 2, 2, 0, 1, 2],
            [1, 2, 2, 3, 1, 0, 2, 3],
            [2, 1, 0, 1, 0, 4, 1, 1],
            [0, 4, 1, 2, 1, 2, 2, 0],
            [1, 2, 1, 0, 2, 1, 0, 4],
        ]
        cobble_img = np.zeros((8, 8, 4), dtype=np.uint8)
        for r in range(8):
            for c in range(8):
                cobble_img[r, c] = cobble_palette[cobble_grid[r][c]]
        def _paint_mc_stone(face, w, h, img=cobble_img):
            tile = Image.fromarray(img, "RGBA")
            if face in ("east", "west"):
                tile = tile.transpose(Image.Transpose.ROTATE_90)
            elif face == "down":
                tile = tile.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
            return np.asarray(tile.resize((max(1, w), max(1, h)), Image.Resampling.NEAREST))
        self.model.add_cube(
            "PropPebble", (-0.95, 12.0 - 0.95, -0.95), (1.90, 1.90, 1.90),
            face_painter=_paint_mc_stone,
            face_dims_override={f: (8, 8) for f in ("north", "south", "east", "west", "up", "down")},
            name="MinecraftStoneBlock",
        )


    def scale_head(self, factor: float = HEAD_SCALE):
        """以 AllHead 颈部枢轴为中心等比缩放整个头部子树，保持脖颈无缝贴合与旋转/UV零畸变喵。"""
        if abs(factor - 1.0) < 1e-9:
            return
        subtree = {"AllHead"}
        changed = True
        while changed:
            changed = False
            for name, bone in self.model.bones.items():
                if name not in subtree and bone.get("parent") in subtree:
                    subtree.add(name)
                    changed = True
        anchor = np.asarray(self.model.bones["AllHead"]["pivot"], dtype=float)
        for name in subtree:
            bone = self.model.bones[name]
            bp = np.asarray(bone["pivot"], dtype=float)
            bone["pivot"] = [round(float(v), 4) for v in (anchor + (bp - anchor) * factor)]
            for cube in bone.get("cubes", []):
                orig = np.asarray(cube["origin"], dtype=float)
                size = np.asarray(cube["size"], dtype=float)
                cube["origin"] = [round(float(v), 4) for v in (anchor + (orig - anchor) * factor)]
                cube["size"] = [round(float(v), 4) for v in (size * factor)]
                if "pivot" in cube:
                    cp = np.asarray(cube["pivot"], dtype=float)
                    cube["pivot"] = [round(float(v), 4) for v in (anchor + (cp - anchor) * factor)]

    def normalize_height(self, target_height: float = HEIGHT):
        """头部缩放后以地面 (0,0,0) 为基准等比微调全身，使总身高严格保持 1.60 格（25.6 单位）不变喵。"""
        unit_corners = np.array(list(itertools.product((0.0, 1.0), repeat=3)))
        foot_min = []
        ear_max = []
        for name, bucket in (("RightFoot", foot_min), ("LeftFoot", foot_min), ("EarRight", ear_max), ("EarLeft", ear_max)):
            for cube in self.model.bones[name]["cubes"]:
                orig = np.asarray(cube["origin"], dtype=float)
                size = np.asarray(cube["size"], dtype=float)
                pts = orig + unit_corners * size
                pts[:, 0] *= -1
                piv = np.array(cube.get("pivot", orig + size * 0.5), dtype=float)
                piv[0] *= -1
                pts = (pts - piv) @ bedrock_rot_matrix(cube.get("rotation", [0, 0, 0])).T + piv
                bucket.extend(pts[:, 1])
        cur_min = min(foot_min)
        cur_max = max(ear_max)
        cur_h = cur_max - cur_min
        if cur_h <= 1e-6 or abs(cur_h - target_height) < 1e-5:
            return
        s = target_height / cur_h
        for name, bone in self.model.bones.items():
            if name == "PropPebble":
                continue
            bp = np.asarray(bone["pivot"], dtype=float)
            bp[1] -= cur_min
            bone["pivot"] = [round(float(v), 4) for v in (bp * s)]
            for cube in bone.get("cubes", []):
                orig = np.asarray(cube["origin"], dtype=float)
                size = np.asarray(cube["size"], dtype=float)
                orig[1] -= cur_min
                cube["origin"] = [round(float(v), 4) for v in (orig * s)]
                cube["size"] = [round(float(v), 4) for v in (size * s)]
                if "pivot" in cube:
                    cp = np.asarray(cube["pivot"], dtype=float)
                    cp[1] -= cur_min
                    cube["pivot"] = [round(float(v), 4) for v in (cp * s)]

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
        report={"name":"gemini","author":"gpt-6-astra, gemini-4-neon, deepseek-v4.1-flash","authors":["gpt-6-astra","gemini-4-neon","deepseek-v4.1-flash"],"geometry_height_units":float(high[1]-low[1]),"height_scale":1.0,"effective_height_blocks":float((high[1]-low[1])/16),"bounds_min":low.tolist(),"bounds_max":high.tolist(),"bones":len(self.model.bones),"cubes":sum(len(b["cubes"]) for b in self.model.bones.values()),"internal_faces_removed":hidden_faces,"star_uv":self.star_uv,"atlas_size":[2048,2048],"parts":self.parts}
        (WORK/"reports").mkdir(exist_ok=True)
        (WORK/"reports/model_measurements.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
        print(json.dumps({k:v for k,v in report.items() if k not in ("parts","star_uv")},indent=2))

    def _align_endpoints(self):
        """只补偿导出四位小数造成的耳尖与脚底微小误差，使真实旋转后高度恰好为 25.6 喵。"""
        unit_corners=np.array(list(itertools.product((0.0,1.0),repeat=3)))
        targets = ("RightFoot","LeftFoot","EarRight","EarLeft") if abs(HEAD_SCALE - 1.0) < 1e-9 else ("RightFoot","LeftFoot")
        for name in targets:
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
    character.skeleton(); character.body(); character.head(); character.details(); character.scale_head(HEAD_SCALE); character.normalize_height(HEIGHT); character.first_person_arm(); character.export()
    # 用户要求每次建模都同步生成预览；这一步直接渲染刚导出的真实几何喵。
    from render_model import render
    render()


if __name__=="__main__":
    build()
