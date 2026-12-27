"""复用上游 Bedrock 变换和网格，缓存刚性骨骼顶点以快速检查动画接地及真实方块相交喵。"""
from __future__ import annotations

import copy

import numpy as np
from ysm_engine.renderer import bedrock_rot_matrix


class PoseGeometry:
    """输入已加载的 BedrockScene；所有测量使用同一份真实几何和上游递归骨骼变换喵。"""

    def __init__(self,scene):
        self.scene=scene
        self.local_points={}
        bind=scene.compute_bone_transforms()
        for bone in scene.bones_list:
            if not bone.get("cubes"):
                continue
            selected=copy.copy(scene)
            selected.bones_list=[bone]
            vertices,_,_=selected.build_triangles()
            if not len(vertices):
                continue
            inverse=np.linalg.inv(bind[bone["name"]][0])
            points=vertices.reshape(-1,3)@inverse[:3,:3].T+inverse[:3,3]
            # 静止几何只逆变换一次；每帧复用原始骨骼矩阵，不重复计算 UV 或错误叠加绑定旋转喵。
            self.local_points[bone["name"]]=np.unique(points.round(12),axis=0)

    def bounds(self,pose=None,bones=None):
        """输入姿态和可选骨名集合，输出真实可见顶点的最小/最大坐标；全隐藏时沿用上游空场景界限喵。"""
        transforms=self.scene.compute_bone_transforms(pose)
        lower=[]; upper=[]
        for name,points in self.local_points.items():
            if bones is not None and name not in bones:
                continue
            matrix,_,visible=transforms[name]
            if not visible:
                continue
            world=points@matrix[:3,:3].T+matrix[:3,3]
            if not np.isfinite(world).all():
                raise ValueError(f"骨骼 {name} 产生非有限坐标，请检查动画通道喵")
            lower.append(world.min(axis=0)); upper.append(world.max(axis=0))
        if not lower:
            return np.array([-4.0,0.0,-4.0]),np.array([4.0,32.0,4.0])
        return np.min(lower,axis=0),np.max(upper,axis=0)

    def points(self,bone,pose=None):
        """输入骨名及姿态，输出其可见世界顶点；未知骨名报错，空骨或隐藏骨返回空数组喵。"""
        if bone not in self.scene.bones_map:
            raise ValueError(f"没有名为 {bone} 的骨骼喵")
        matrix,_,visible=self.scene.compute_bone_transforms(pose)[bone]
        if not visible or bone not in self.local_points:
            return np.empty((0,3))
        return self.local_points[bone]@matrix[:3,:3].T+matrix[:3,3]

    def boxes(self,bone,pose=None):
        """输入骨名及姿态，输出该骨各 cubic 的世界中心、正交轴和半边长，用于精确连接检查喵。"""
        if bone not in self.scene.bones_map:
            raise ValueError(f"没有名为 {bone} 的骨骼喵")
        transform,_,visible=self.scene.compute_bone_transforms(pose)[bone]
        if not visible:
            return []
        result=[]
        for cube in self.scene.bones_map[bone].get("cubes",[]):
            origin=np.asarray(cube["origin"],dtype=float); size=np.asarray(cube["size"],dtype=float)
            center=origin+size*.5; center[0]*=-1
            pivot=np.array(cube.get("pivot",origin+size*.5),dtype=float); pivot[0]*=-1
            rotation=bedrock_rot_matrix(cube.get("rotation",[0,0,0]))
            center=rotation@(center-pivot)+pivot
            center=transform[:3,:3]@center+transform[:3,3]
            axes=transform[:3,:3]@rotation
            scales=np.linalg.norm(axes,axis=0)
            axes=axes/scales
            if not np.allclose(axes.T@axes,np.eye(3),atol=1e-6):
                raise ValueError("方块碰撞检查不支持剪切变换，不能把它当作已验证喵")
            result.append((center,axes,(size*.5+float(cube.get("inflate",0)))*scales))
        return result


class FrontSurface:
    """输入身体骨骼，缓存其真实朝前表面，用射线检查细绳是否进入服装喵。"""

    def __init__(self,scene,bone):
        if bone not in scene.bones_map:
            raise ValueError(f"没有名为 {bone} 的骨骼喵")
        selected=copy.copy(scene)
        selected.bones_list=[scene.bones_map[bone]]
        triangles,_,normals=selected.build_triangles()
        bind=scene.compute_bone_transforms()[bone][0]
        inverse=np.linalg.inv(bind)
        triangles=triangles@inverse[:3,:3].T+inverse[:3,3]
        normals=normals@bind[:3,:3]
        self.triangles=triangles[normals[:,2]<-.001]

    def clearance(self,points):
        """输入身体局部坐标，返回到最前衣面的 Z 间隙；负数表示穿入，投影未落在身体上返回无穷喵。"""
        points=np.asarray(points,dtype=float)
        if points.ndim!=2 or points.shape[1]!=3 or not np.isfinite(points).all():
            raise ValueError("间隙检查需要有限的三维点阵喵")
        if not len(points) or not len(self.triangles):
            return np.full(len(points),np.inf)
        low=points[:,:2].min(axis=0)-1e-7; high=points[:,:2].max(axis=0)+1e-7
        mask=np.all(self.triangles[:,:,:2].max(axis=1)>=low,axis=1)&np.all(self.triangles[:,:,:2].min(axis=1)<=high,axis=1)
        triangles=self.triangles[mask]
        if not len(triangles):
            return np.full(len(points),np.inf)
        first=triangles[:,1]-triangles[:,0]; second=triangles[:,2]-triangles[:,0]
        determinant=first[:,0]*second[:,1]-first[:,1]*second[:,0]
        usable=np.abs(determinant)>1e-9
        first=first[usable]; second=second[usable]; determinant=determinant[usable]; triangles=triangles[usable]
        if not len(triangles):
            return np.full(len(points),np.inf)
        delta=points[:,None,:2]-triangles[None,:,0,:2]
        along=(delta[:,:,0]*second[:,1]-delta[:,:,1]*second[:,0])/determinant
        across=(first[:,0]*delta[:,:,1]-first[:,1]*delta[:,:,0])/determinant
        inside=(along>=-1e-7)&(across>=-1e-7)&(along+across<=1+1e-7)
        # 重心坐标直接在真实三角面内插值，不用包围盒或手写胸部曲线代替碰撞表面喵。
        depth=triangles[:,0,2]+along*first[:,2]+across*second[:,2]
        depth=np.where(inside,depth,np.inf).min(axis=1)
        return depth-points[:,2]


def box_overlap(first,second):
    """输入两个正交方块，返回最小分离轴重叠量；正数为相交，零为接触，负数为间隙喵。"""
    first_center,first_axes,first_half=first
    second_center,second_axes,second_half=second
    candidates=list(first_axes.T)+list(second_axes.T)
    candidates.extend(np.cross(first_axis,second_axis) for first_axis in first_axes.T for second_axis in second_axes.T)
    margins=[]
    # 分离轴定理检查六个面法线和九个边叉积，避免 AABB 看似连着而真实旋转实体已断开的误判喵。
    for candidate in candidates:
        length=float(np.linalg.norm(candidate))
        if length<1e-8:
            continue
        axis=candidate/length
        first_radius=float(np.abs(first_axes.T@axis)@first_half)
        second_radius=float(np.abs(second_axes.T@axis)@second_half)
        distance=abs(float((second_center-first_center)@axis))
        margins.append(first_radius+second_radius-distance)
    return min(margins)
