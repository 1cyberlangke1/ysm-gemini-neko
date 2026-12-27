"""把凸轮廓表面分配给旋转 cubic；长直边由整根立方体覆盖，内部填充不参与剪影喵。"""
from __future__ import annotations

import itertools
import math

import numpy as np


def profile_faces(front_profile, side_profile):
    """输入顺时针图像轮廓，返回其三维交集的外法线和有序面顶点；空体积报错喵。"""
    planes=[]
    for profile,side in ((front_profile,False),(side_profile,True)):
        if len(profile)<3:
            raise ValueError("轮廓至少需要三个顶点喵")
        for start,end in zip(profile,profile[1:]+profile[:1]):
            delta=np.subtract(end,start)
            normal=np.array([0,-delta[0],delta[1]] if side else [delta[1],-delta[0],0],dtype=float)
            length=float(np.linalg.norm(normal))
            if length<1e-8:
                raise ValueError("轮廓不能包含重复相邻顶点喵")
            normal/=length
            anchor=np.array([0,start[1],start[0]] if side else [start[0],start[1],0])
            limit=float(normal@anchor)
            if not any(np.allclose(normal,existing,atol=1e-8) and abs(limit-bound)<1e-7 for existing,bound in planes):
                planes.append((normal,limit))
    normals=np.array([plane[0] for plane in planes])
    limits=np.array([plane[1] for plane in planes])
    vertices=[]
    for indices in itertools.combinations(range(len(planes)),3):
        matrix=normals[list(indices)]
        if abs(float(np.linalg.det(matrix)))<1e-8:
            continue
        point=np.linalg.solve(matrix,limits[list(indices)])
        if np.all(normals@point<=limits+1e-6) and not any(np.linalg.norm(point-other)<1e-5 for other in vertices):
            vertices.append(point)
    if len(vertices)<4:
        raise ValueError("正侧轮廓没有形成可用体积，请检查方向与交集喵")
    vertices=np.array(vertices)
    faces=[]
    for normal,limit in planes:
        points=vertices[np.abs(vertices@normal-limit)<1e-5]
        if len(points)<3:
            continue
        center=points.mean(axis=0)
        axis=points[0]-center
        axis/=np.linalg.norm(axis)
        other=np.cross(normal,axis)
        angles=np.arctan2((points-center)@other,(points-center)@axis)
        faces.append((normal,points[np.argsort(angles)]))
    return faces


def surface_rectangles(polygon):
    """输入平面内的逆时针凸多边形，输出无外溢的精简内部块及必要斜边条，大幅降低方块数且不损剪影喵。"""
    polygon=np.asarray(polygon,dtype=float)
    if polygon.ndim!=2 or polygon.shape[1]!=2 or len(polygon)<3 or not np.isfinite(polygon).all():
        raise ValueError("壳面需要至少三个有限二维坐标喵")
    area=sum(start[0]*end[1]-start[1]*end[0] for start,end in zip(polygon,np.roll(polygon,-1,axis=0)))
    if abs(area)<1e-7:
        return []
    if area<0:
        polygon=polygon[::-1]
    rectangles=[]
    edges=list(zip(polygon,np.roll(polygon,-1,axis=0)))
    if len(polygon)==4:
        first=polygon[1]-polygon[0]; second=polygon[2]-polygon[1]
        if abs(float(first@second))<1e-6 and np.allclose(polygon[0]+polygon[2],polygon[1]+polygon[3],atol=1e-6):
            return [(polygon.mean(axis=0),np.array([np.linalg.norm(first),np.linalg.norm(second)]),math.atan2(first[1],first[0]),0.0)]
    def span(height):
        """输入截面高度，返回凸面的左右边界；顶点使用邻接边线性求交喵。"""
        crossings=[]
        for start,end in edges:
            if abs(end[1]-start[1])>1e-8 and min(start[1],end[1])-1e-7<=height<=max(start[1],end[1])+1e-7:
                crossings.append(float(start[0]+(height-start[1])*(end[0]-start[0])/(end[1]-start[1])))
        return min(crossings),max(crossings)
    heights=sorted(set(round(float(point[1]),7) for point in polygon))
    # 合并极窄高度带（<1.2px），避免微小顶点错位拆出多余水平切片喵。
    merged_heights=[heights[0]]
    for h in heights[1:-1]:
        if h-merged_heights[-1]>=1.2 and heights[-1]-h>=1.2:
            merged_heights.append(h)
    if heights[-1]-merged_heights[-1]>1e-5:
        merged_heights.append(heights[-1])
    for lower,upper in zip(merged_heights,merged_heights[1:]):
        if upper-lower<1e-5:
            continue
        low_span=span(lower+1e-6); high_span=span(upper-1e-6)
        # 斜边宽 4.5px 已能完整覆盖内缘折差，内部块只需粗分段即可无缝不露底喵。
        count=max(1,math.ceil((upper-lower)/96),math.ceil(max(abs(high_span[index]-low_span[index]) for index in (0,1))/14))
        y_min, y_max = heights[0], heights[-1]
        for step in range(count):
            bottom=lower+(upper-lower)*step/count+1e-6
            top=lower+(upper-lower)*(step+1)/count-1e-6
            b_ov = max(y_min + 1e-6, bottom - 0.14) if (step > 0 or lower > y_min + 1e-4) else bottom
            t_ov = min(y_max - 1e-6, top + 0.14) if (step < count - 1 or upper < y_max - 1e-4) else top
            start=span(b_ov); end=span(t_ov)
            left=max(start[0],end[0]); right=min(start[1],end[1])
            if right-left>0.4 and t_ov-b_ov>0.4:
                # 邻接水平条纵向轻微搭接 0.14px 且按搭接后高度重算左右边界，严格落在凸轮廓内，同时内收降至 0.015px 彻底消除横向细缝喵。
                rectangles.append((np.array([(left+right)/2,(b_ov+t_ov)/2]),np.array([right-left,t_ov-b_ov]),0.0,.015))
    # 只对真正倾斜的边（非纯水平/纯竖直边）补旋转斜边条；纯水平/竖直边已由内部块严丝合缝贴齐喵。
    for edge_index,(start,end) in enumerate(edges):
        axis=end-start
        length=float(np.linalg.norm(axis))
        if length<1.0:
            continue
        axis/=length
        is_axis_aligned=(abs(axis[0])<0.025 or abs(axis[1])<0.025)
        if is_axis_aligned and rectangles:
            continue
        inward=np.array([-axis[1],axis[0]])
        for level,width in enumerate((4.5,1.4,0.45)):
            lower=0.0; upper=length
            for other_start,other_end in edges:
                delta=other_end-other_start
                normal=np.array([delta[1],-delta[0]])
                available=float(normal@(other_start-start-inward*width))
                slope=float(normal@axis)
                if abs(slope)<1e-9:
                    if available < -1e-7:
                        upper=-1
                        break
                elif slope>0:
                    upper=min(upper,available/slope)
                else:
                    lower=max(lower,available/slope)
            if upper-lower>0.8:
                center=start+axis*(lower+upper)/2+inward*width/2
                rectangles.append((center,np.array([upper-lower,width]),math.atan2(axis[1],axis[0]),.006*level+.001*edge_index))
                if level==0 and (upper-lower)>=length-1.2:
                    break
                if level==1 and (upper-lower)>=length-0.5:
                    break
    return rectangles


def bedrock_angles(matrix):
    """输入右手正交旋转矩阵，返回 Bedrock XYZ 度数，包含俯仰九十度的退化情况喵。"""
    matrix=np.asarray(matrix,dtype=float)
    if matrix.shape!=(3,3) or not np.allclose(matrix.T@matrix,np.eye(3),atol=1e-6) or np.linalg.det(matrix)<.999:
        raise ValueError("壳面坐标必须是右手正交基喵")
    angle_y=math.asin(float(np.clip(-matrix[2,0],-1,1)))
    if abs(math.cos(angle_y))>1e-7:
        angle_x=math.atan2(matrix[2,1],matrix[2,2])
        angle_z=math.atan2(matrix[1,0],matrix[0,0])
    else:
        angle_x=math.atan2(-matrix[1,2],matrix[1,1])
        angle_z=0.0
    return [-math.degrees(angle_x),-math.degrees(angle_y),math.degrees(angle_z)]
