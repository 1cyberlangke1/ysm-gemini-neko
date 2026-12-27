"""可编辑工程必须遵循 Blockbench 官方 Bedrock 动画轴向约定，并保留模型高度精度喵。"""
import copy
import sys
import unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from package_model import AUTHORS,AUTHOR,_correct_project,_negative


class PackageModelTests(unittest.TestCase):
    """覆盖数值/复合 Molang、缩放保留、重名动画及几何数量错误喵。"""

    def test_negation_preserves_expression_precedence(self):
        """复合表达式取反必须包住整体，不能仅取反第一个运算项喵。"""
        self.assertEqual(_negative("30"),"-30.0")
        self.assertEqual(_negative(-15),"15.0")
        self.assertEqual(_negative("-0"),"0")
        expression="flag ? 0 : math.clamp(ysm.head_pitch,-30,30)"
        self.assertEqual(_negative(expression),"-("+expression+")")
        for invalid in (None,"","nan",float("inf")):
            with self.assertRaises(ValueError):
                _negative(invalid)

    def test_axis_contract_and_precision(self):
        """X/Y 旋转与 X 位移取反，缩放和 Z 旋转保持原值，几何端点不再被四位小数截断喵。"""
        frames=[{"channel":channel,"data_points":[{"x":"30","y":"-20","z":"10"}]} for channel in ("rotation","position","scale")]
        project={"animations":[{"name":"test","animators":{"bone":{"keyframes":frames}}}],"elements":[{}]}
        geometry={"minecraft:geometry":[{"bones":[{"cubes":[{"origin":[1,25.500123456,-2],"size":[2,.099876544,3]}]}]}]}
        unchanged=copy.deepcopy(geometry)
        self.assertEqual(_correct_project(project,geometry),3)
        self.assertEqual(frames[0]["data_points"][0],{"x":"-30.0","y":"20.0","z":"10"})
        self.assertEqual(frames[1]["data_points"][0],{"x":"-30.0","y":"-20","z":"10"})
        self.assertEqual(frames[2]["data_points"][0],{"x":"30","y":"-20","z":"10"})
        self.assertEqual(project["elements"][0]["from"],[-3,25.500123456,-2])
        self.assertAlmostEqual(project["elements"][0]["to"][1],25.6,places=10)
        self.assertEqual(geometry,unchanged)
        self.assertEqual(project["credit"],AUTHOR)
        self.assertEqual(AUTHORS,["GPT-6-Astra","gemini-4-neon","deepseek-v4.1-flash"])

    def test_rejects_duplicate_names_and_missing_geometry(self):
        """重名剪辑或几何数量不一致时不生成看似有效的工程喵。"""
        geometry={"minecraft:geometry":[{"bones":[]}]}
        with self.assertRaises(ValueError):
            _correct_project({"animations":[{"name":"parallel0"},{"name":"parallel0"}],"elements":[]},geometry)
        with self.assertRaises(ValueError):
            _correct_project({"animations":[],"elements":[{}]},geometry)


if __name__=="__main__":
    unittest.main()
