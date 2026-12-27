"""缓存测量必须与上游真实网格一致，连接判定必须识别旋转盒之间的真实间隙喵。"""
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image
from ysm_engine.renderer import BedrockScene,bedrock_rot_matrix

WORK=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(WORK))
from motion_geometry import FrontSurface,PoseGeometry,box_overlap


class MotionGeometryTests(unittest.TestCase):
    """使用工作区临时夹具覆盖层级旋转、隐藏、异常和 OBB 分离轴边界喵。"""

    def setUp(self):
        """输入小型已知骨架，创建本地临时几何与材质供上游渲染器和缓存共同读取喵。"""
        self.temp=tempfile.TemporaryDirectory(dir=WORK/"reports")
        folder=Path(self.temp.name)
        uv={face:{"uv":[1,1],"uv_size":[2,2]} for face in ("north","south","east","west","up","down")}
        bones=[{"name":"Root","pivot":[0,0,0],"rotation":[0,8,0],"cubes":[{"origin":[-1,0,-1],"size":[2,2,2],"uv":uv}]},{"name":"Child","parent":"Root","pivot":[0,2,0],"rotation":[3,11,-7],"cubes":[{"origin":[-1,2,-.5],"size":[2,3,1],"pivot":[0,2,0],"rotation":[12,36,7],"uv":uv}]},{"name":"Empty","parent":"Root","pivot":[0,0,0]}]
        geometry={"minecraft:geometry":[{"description":{"texture_width":8,"texture_height":8},"bones":bones}]}
        (folder/"model.json").write_text(json.dumps(geometry),encoding="utf-8")
        Image.new("RGBA",(8,8),(180,170,150,255)).save(folder/"skin.png")
        self.scene=BedrockScene(folder/"model.json",folder/"skin.png")
        self.probe=PoseGeometry(self.scene)

    def tearDown(self):
        """只清理 TemporaryDirectory 创建且仍位于工作区 reports 内的夹具喵。"""
        self.temp.cleanup()

    def test_cached_bounds_equal_renderer(self):
        """静止、父子旋转及均匀缩放的真实网格边界应与缓存结果一致喵。"""
        poses=({}, {"Root":{"rotation":np.array([13,18,-4]),"position":np.array([1,2,3])},"Child":{"rotation":np.array([-25,13,7])}}, {"Root":{"scale":np.array([.8,.8,.8])}})
        for pose in poses:
            for actual,expected in zip(self.probe.bounds(pose),self.scene.compute_bounds(pose)):
                np.testing.assert_allclose(actual,expected,atol=1e-9)

    def test_points_filter_and_hidden_bones(self):
        """骨名筛选只包含指定几何，隐藏和空骨均不产生伪顶点喵。"""
        points=self.probe.points("Child")
        lower,upper=self.probe.bounds(bones={"Child"})
        np.testing.assert_allclose(lower,points.min(axis=0))
        np.testing.assert_allclose(upper,points.max(axis=0))
        self.assertEqual(len(self.probe.points("Empty")),0)
        hidden={"Root":{"scale":np.zeros(3)}}
        self.assertEqual(len(self.probe.points("Child",hidden)),0)
        self.assertEqual(self.probe.boxes("Child",hidden),[])
        for actual,expected in zip(self.probe.bounds(hidden),self.scene.compute_bounds(hidden)):
            np.testing.assert_allclose(actual,expected)

    def test_boxes_enclose_actual_rotated_vertices(self):
        """从 cubic 导出的 OBB 必须包含真实旋转网格顶点并与其包围范围一致喵。"""
        center,axes,half=self.probe.boxes("Child")[0]
        points=self.probe.points("Child")
        np.testing.assert_allclose(center-np.abs(axes)@half,points.min(axis=0),atol=1e-8)
        np.testing.assert_allclose(center+np.abs(axes)@half,points.max(axis=0),atol=1e-8)

    def test_errors_are_explicit(self):
        """未知骨名、非有限动画和剪切变换必须明确报错，不能产生假通过喵。"""
        for method in (self.probe.points,self.probe.boxes):
            with self.assertRaises(ValueError):
                method("Missing")
        with self.assertRaises(ValueError):
            self.probe.bounds({"Root":{"position":np.array([float('nan'),0,0])}})
        with self.assertRaises(ValueError):
            self.probe.boxes("Child",{"Root":{"scale":np.array([2,1,1])}})

    def test_overlap_contact_and_separation(self):
        """已知轴向方块的穿入量、接触零点和分离间隙应精确匹配喵。"""
        first=(np.zeros(3),np.eye(3),np.ones(3))
        for offset,expected in ((1.5,.5),(2,0),(2.5,-.5)):
            second=(np.array([offset,0,0]),np.eye(3),np.ones(3))
            self.assertAlmostEqual(box_overlap(first,second),expected)

    def test_aabb_overlap_is_not_real_connection(self):
        """两根平行斜杆的 AABB 重叠仍可有真实间隙，SAT 必须识别喵。"""
        axes=bedrock_rot_matrix([0,0,45])
        first=(np.zeros(3),axes,np.array([2,.1,.1]))
        second=(axes[:,1]*.5,axes,np.array([2,.1,.1]))
        self.assertAlmostEqual(box_overlap(first,second),-.3)

    def test_front_surface_measures_real_clearance(self):
        """方块前方、内部与投影外的采样点分别返回正间隙、负间隙和无穷喵。"""
        surface=FrontSurface(self.scene,"Root")
        result=surface.clearance([[0,1,-1.2],[.99,.1,-.8],[3,1,-1.2]])
        np.testing.assert_allclose(result[:2],[.2,-.2],atol=1e-8)
        self.assertTrue(np.isinf(result[2]))
        self.assertTrue(np.isinf(surface.clearance([[30,30,30]])[0]))

    def test_front_surface_empty_and_invalid_inputs(self):
        """空骨不会虚构碰撞，错误坐标或骨名必须清晰报错喵。"""
        empty=FrontSurface(self.scene,"Empty")
        self.assertTrue(np.isinf(empty.clearance([[0,1,-1]])[0]))
        self.assertEqual(len(empty.clearance(np.empty((0,3)))),0)
        with self.assertRaises(ValueError):
            FrontSurface(self.scene,"Missing")
        for invalid in ([[0,1]],[[0,float('nan'),2]]):
            with self.assertRaises(ValueError):
                empty.clearance(invalid)


if __name__=="__main__":
    unittest.main()
