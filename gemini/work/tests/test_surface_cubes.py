"""验证壳面 cubic 不越出给定轮廓、角度变换可逆，以及退化输入能清晰报错喵。"""
import math
import sys
import unittest
from pathlib import Path

import numpy as np
from ysm_engine.renderer import bedrock_rot_matrix

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from surface_cubes import bedrock_angles,profile_faces,surface_rectangles


class SurfaceCubeTests(unittest.TestCase):
    """输入边界、常规和异常轮廓，要求输出保持几何约束与坐标契约喵。"""

    def test_cube_profiles_have_six_faces(self):
        """两个正方形轮廓的交集应产生六个外朝向矩形面喵。"""
        profile=[(0,0),(10,0),(10,10),(0,10)]
        faces=profile_faces(profile,profile)
        self.assertEqual(len(faces),6)
        for normal,points in faces:
            self.assertEqual(points.shape,(4,3))
            self.assertGreater(float(normal@(points.mean(axis=0)-5)),0)
            self.assertTrue(np.all((points>=-1e-6)&(points<=10+1e-6)))

    def test_invalid_profiles(self):
        """少点、重复点及没有体积的轮廓都必须中止生成喵。"""
        valid=[(0,0),(10,0),(10,10),(0,10)]
        for invalid in ([(0,0)],[(0,0),(0,0),(10,10)],[(0,20),(10,20),(10,30),(0,30)]):
            with self.subTest(profile=invalid),self.assertRaises(ValueError):
                profile_faces(invalid,valid)

    def test_rectangle_is_one_cube(self):
        """轴向及反向矩形都应合并为一整块，避免无用拆分喵。"""
        for profile in ([(0,0),(10,0),(10,30),(0,30)],[(0,30),(10,30),(10,0),(0,0)]):
            rectangles=surface_rectangles(profile)
            self.assertEqual(len(rectangles),1)
            self.assertAlmostEqual(float(np.prod(rectangles[0][1])),300)

    def test_rotated_tiles_stay_inside_convex_faces(self):
        """三角面和斜梯形每个 cubic 的外表面四角必须位于轮廓内喵。"""
        profiles=([(0,0),(90,0),(43,65)],[(0,0),(70,4),(58,75),(8,72)],[(0,0),(120,0),(8,2)])
        for profile in profiles:
            points=np.array(profile,dtype=float)
            for center,size,angle,inset in surface_rectangles(points):
                matrix=np.array([[math.cos(angle),-math.sin(angle)],[math.sin(angle),math.cos(angle)]])
                corners=np.array([[-.5,-.5],[.5,-.5],[.5,.5],[-.5,.5]])*size
                corners=corners@matrix.T+center
                self.assertGreaterEqual(inset,0)
                for start,end in zip(points,np.roll(points,-1,axis=0)):
                    delta=end-start
                    self.assertTrue(np.all((corners-start)@np.array([delta[1],-delta[0]])<=1e-5))

    def test_invalid_and_degenerate_surfaces(self):
        """无效维数与非有限坐标报错，零面积面没有几何输出喵。"""
        for invalid in ([],[[0,0],[1,1]],[[0,0],[1,1],[float('nan'),2]]):
            with self.subTest(profile=invalid),self.assertRaises(ValueError):
                surface_rectangles(invalid)
        self.assertEqual(surface_rectangles([[0,0],[1,1],[2,2]]),[])

    def test_rotation_roundtrip_with_gimbal_positions(self):
        """包括正负九十度和多轴斜面的 Bedrock 旋转必须往返一致喵。"""
        for angles in ([0,0,0],[22,41,-65],[-134,-11,77],[15,90,20],[15,-90,20],[90,0,90]):
            expected=bedrock_rot_matrix(angles)
            actual=bedrock_rot_matrix(bedrock_angles(expected))
            np.testing.assert_allclose(actual,expected,atol=1e-7)

    def test_rejects_scaled_and_reflected_frames(self):
        """缩放、镜像及错误尺寸不能伪装成旋转矩阵喵。"""
        for matrix in (np.eye(2),np.diag([1,1,2]),np.diag([-1,1,1])):
            with self.subTest(matrix=matrix),self.assertRaises(ValueError):
                bedrock_angles(matrix)


if __name__=="__main__":
    unittest.main()
