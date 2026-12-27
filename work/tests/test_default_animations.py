"""官方默认动作重定向、作者清单、轮盘头饰设置与第一人称手臂动画的回归测试喵。"""
import json
import sys
import unittest
from pathlib import Path

WORK = Path(__file__).resolve().parents[1]
ROOT = WORK.parents[1]
sys.path.insert(0, str(WORK))

from default_animations import (
    HELD_ITEM_SCALE,
    STAR_BASE_VISIBILITY,
    STAR_VISIBILITY,
    apply_runtime_overrides,
    close_loop_seams,
    load_default_templates,
    retarget_animation_set,
    set_centered_gui,
    shift_root_y,
)


class DefaultAnimationTests(unittest.TestCase):
    """覆盖骨骼映射、通道叠加、眼睑转换、实时通道和成品包约束喵。"""

    def test_retarget_maps_combines_and_drops_unsupported_bones(self):
        """父子映射必须叠加而非覆盖，位移缩放且无等价物的官方骨骼不能进入成品喵。"""
        targets = {
            "All", "Waist", "Body", "Head", "LeftArm", "RightArm",
            "LeftLeg", "RightLeg", "HoodieHem", "Star", "EyeRight",
            "EyeRightLash", "EyeLeft", "EyeLeftLash",
        }
        source = {
            "format_version": "1.8.0",
            "animations": {
                "probe": {
                    "loop": True,
                    "animation_length": 1,
                    "bones": {
                        "Root": {"position": {"0.0": [10, 0, -10], "1.0": [20, 0, -20]}},
                        "UpBody": {
                            "rotation": {
                                "0.0": {"post": [10, 0, 0], "lerp_mode": "catmullrom"},
                                "0.5": {"post": [20, 0, 0], "lerp_mode": "catmullrom"},
                            }
                        },
                        "UpperBody": {
                            "rotation": {
                                "0.0": {"post": [1, 0, 0], "lerp_mode": "catmullrom"},
                                "0.5": {"post": [2, 0, 0], "lerp_mode": "catmullrom"},
                            }
                        },
                        "DownBody": {"rotation": [0, 10, 0]},
                        "LeftLeg": {"rotation": {"0.0": [5, 0, 0], "0.5": [15, 0, 0]}},
                        "Head": {"rotation": ["ysm.head_pitch", "ysm.head_yaw", 0]},
                        "Ribbon": {"scale": "v.roaming.red_bow_headdress??1"},
                        "RightEyelid": {
                            "scale": {
                                "0.0": {"post": [1, 1, 1], "lerp_mode": "catmullrom"},
                                "0.1": {"post": [1, 0, 1], "lerp_mode": "catmullrom"},
                                "0.2": {"post": [1, 1, 1], "lerp_mode": "catmullrom"},
                            }
                        },
                        "Breast": {"rotation": [50, 0, 0]},
                        "UnknownBone": {"rotation": [90, 0, 0]},
                    },
                }
            },
        }
        result = retarget_animation_set(source, targets)["animations"]["probe"]["bones"]
        self.assertNotIn("Breast", result)
        self.assertNotIn("UnknownBone", result)
        self.assertEqual(result["All"]["position"]["0.0"], [6, 0, -6])
        self.assertEqual(result["All"]["position"]["1.0"], [12, 0, -12])
        self.assertEqual(result["Body"]["rotation"]["0.0"]["post"], [11, 0, 0])
        self.assertEqual(result["Body"]["rotation"]["0.5"]["post"], [22, 0, 0])
        self.assertEqual(result["LeftLeg"]["rotation"]["0.0"], [5, 10, 0])
        self.assertEqual(result["HoodieHem"]["rotation"], [0, 10, 0])
        self.assertEqual(result["Head"]["rotation"], ["ysm.head_pitch", "ysm.head_yaw", 0])
        self.assertEqual(result["Star"]["scale"], "v.roaming.gemini_star_headdress??1")
        self.assertEqual(result["EyeRight"]["scale"]["0.1"]["post"], [1, 0, 1])
        self.assertEqual(result["EyeRightLash"]["position"]["0.0"]["post"], [0, 0, 0])
        self.assertEqual(result["EyeRightLash"]["position"]["0.1"]["post"], [0, -0.48, 0])
        self.assertEqual(result["EyeRightLash"]["position"]["0.2"]["post"], [0, 0, 0])

    def test_identity_channel_does_not_destroy_keyed_motion(self):
        """静态零旋转与动态旋转叠加时应原样保留动态曲线和插值模式喵。"""
        targets = {"Body"}
        source = {
            "format_version": "1.8.0",
            "animations": {
                "probe": {
                    "loop": True,
                    "bones": {
                        "UpBody": {"rotation": {"pre": [0, 0, 0], "post": [0, 0, 0]}},
                        "UpperBody": {
                            "rotation": {
                                "0.0": {"post": [3, 4, 5], "lerp_mode": "catmullrom"},
                                "1.0": {"post": [6, 7, 8], "lerp_mode": "catmullrom"},
                            }
                        },
                    },
                }
            },
        }
        result = retarget_animation_set(source, targets)["animations"]["probe"]["bones"]
        self.assertEqual(result["Body"]["rotation"]["0.0"]["post"], [3, 4, 5])
        self.assertEqual(result["Body"]["rotation"]["1.0"]["post"], [6, 7, 8])

    def test_terminal_semicolon_is_removed_from_bone_expressions(self):
        """官方骨骼表达式末尾分号应在重定向时清理，避免静态审计误判为缺少 return 喵。"""
        source = {
            "format_version": "1.8.0",
            "animations": {
                "probe": {
                    "loop": True,
                    "bones": {"LeftArm": {"rotation": ["(v.qh==1?(0)) + (v.jump?(0));", 0, 0]}},
                }
            },
        }
        result = retarget_animation_set(source, {"LeftArm"})["animations"]["probe"]["bones"]
        self.assertEqual(result["LeftArm"]["rotation"], ["(v.qh==1?(0)) + (v.jump?(0))", 0, 0])

    def test_runtime_overrides_grounding_and_gui(self):
        """实时层必须写入双星切换、附件挂点缩放、鬓发与抽绳，不得重复叠加 Head 跟随喵。"""
        animations = {"parallel1": {"loop": True, "bones": {"Star": {"scale": "old"}}}}
        apply_runtime_overrides(animations)
        parallel = animations["parallel1"]["bones"]
        self.assertEqual(parallel["Star"]["scale"], STAR_VISIBILITY)
        self.assertEqual(parallel["StarBase"]["scale"], STAR_BASE_VISIBILITY)
        self.assertNotIn("RightHandLocator", parallel)
        self.assertNotIn("LeftHandLocator", parallel)
        for locator in ("ElytraLocator", "BackpackLocator", "RifleLocator", "LeftShoulderLocator", "RightShoulderLocator"):
            self.assertEqual(parallel[locator]["scale"], HELD_ITEM_SCALE)
        self.assertNotIn("ViewLocator", parallel)
        self.assertNotIn("Head", parallel)
        self.assertIn("HairRightWind", parallel)
        self.assertIn("HairLeftWind", parallel)
        self.assertIn("DrawstringRightPhysics", parallel)
        self.assertIn("DrawstringLeftPhysics", parallel)
        # 表情与道具默认显隐必须留在低优先级 pre_parallel2，绝不能塞进高优先级 parallel1 覆盖轮盘 extra 动作喵。
        pre_expr = animations["pre_parallel2"]["bones"]
        for must_pre in ("PropPebble", "PropHeart", "PropMiniHearts", "EyeStyleCry", "MouthTaunt", "MouthSmile", "ExprBlush"):
            self.assertNotIn(must_pre, parallel)
            self.assertIn(must_pre, pre_expr)

        clip = {
            "loop": True,
            "animation_length": 1,
            "bones": {"All": {"position": {"0.0": [0, 1, 0], "1.0": [0, 2, 0]}}},
        }
        shift_root_y(clip, 0.5)
        self.assertEqual(clip["bones"]["All"]["position"]["0.0"], [0, 1.5, 0])
        self.assertEqual(clip["bones"]["All"]["position"]["1.0"], [0, 2.5, 0])

        gui = {"loop": True, "bones": {}}
        set_centered_gui(gui, [0, -15, 0], 2)
        self.assertEqual(gui["bones"]["Waist"], {"position": [0, -15, 0], "scale": 2})

    def test_loop_endpoints_are_closed(self):
        """循环剪辑首尾关键帧存在微小差异时应对齐末值，非循环剪辑保持原样喵。"""
        animations = {
            "loop": {
                "loop": True,
                "animation_length": 1,
                "bones": {
                    "RightArm": {
                        "rotation": {
                            "0.0": {"post": [10, 20, 30], "lerp_mode": "catmullrom"},
                            "1.0": {"post": [10.1, 20, 30], "lerp_mode": "catmullrom"},
                        }
                    }
                },
            },
            "once": {
                "loop": False,
                "animation_length": 1,
                "bones": {
                    "RightArm": {
                        "rotation": {"0.0": [10, 20, 30], "1.0": [10.1, 20, 30]}
                    }
                },
            },
        }
        close_loop_seams(animations)
        self.assertEqual(animations["loop"]["bones"]["RightArm"]["rotation"]["1.0"]["post"], [10, 20, 30])
        self.assertEqual(animations["once"]["bones"]["RightArm"]["rotation"]["1.0"], [10.1, 20, 30])

    def test_local_template_and_exported_pack_contract(self):
        """本地模板应完整存在，成品包需含双作者、头饰设置、默认动作和有效第一人称动画喵。"""
        main, arm, fp = load_default_templates()
        self.assertEqual(len(main["animations"]), 50)
        self.assertEqual(len(arm["animations"]), 57)
        self.assertEqual(len(fp["animations"]), 8)

        pack = ROOT / "models/gemini"
        manifest = json.loads((pack / "ysm.json").read_text(encoding="utf-8"))
        self.assertEqual(
            [author["name"] for author in manifest["metadata"]["authors"]],
            ["gpt-6-astra", "gemini-4-neon", "deepseek-v4.1-flash", "cyberlangke"],
        )
        self.assertEqual(manifest["properties"]["extra_animation"]["extra9"], "#gemini_settings")
        button = manifest["properties"]["extra_animation_buttons"][0]
        self.assertEqual(button["id"], "gemini_settings")
        self.assertEqual(button["config_forms"][0]["type"], "checkbox")
        self.assertEqual(button["config_forms"][1]["type"], "checkbox")
        self.assertEqual(button["config_forms"][0]["value"], "v.roaming.gemini_star_headdress")
        self.assertEqual(button["config_forms"][1]["value"], "v.roaming.gemini_cat_tail")
        self.assertEqual(button["config_forms"][2]["type"], "radio")
        self.assertEqual(button["config_forms"][2]["value"], "v.roaming.gemini_star_style")
        self.assertEqual(button["config_forms"][2]["labels"]["蓝紫星"], "v.roaming.gemini_star_style=0;")
        self.assertEqual(button["config_forms"][2]["labels"]["彩色星"], "v.roaming.gemini_star_style=1;")
        types = [cf["type"] for cf in button["config_forms"]]
        first_range = types.index("range")
        self.assertTrue(all(t != "range" for t in types[:first_range]))
        self.assertTrue(all(t == "range" for t in types[first_range:]))

        main_geo = json.loads((pack / "models/main.json").read_text(encoding="utf-8"))
        arm_geo = json.loads((pack / "models/arm.json").read_text(encoding="utf-8"))
        main_bones = {b["name"] for b in main_geo["minecraft:geometry"][0]["bones"]}
        arm_bones = {b["name"] for b in arm_geo["minecraft:geometry"][0]["bones"]}
        self.assertIn("StarBase", main_bones)
        self.assertEqual(
            arm_bones,
            {"LeftArm", "LeftForeArm", "LeftHandLocator", "RightArm", "RightForeArm", "RightHandLocator"},
        )
        main_anim = json.loads((pack / "animations/main.animation.json").read_text(encoding="utf-8"))
        arm_anim = json.loads((pack / "animations/arm.animation.json").read_text(encoding="utf-8"))
        fp_anim = json.loads((pack / "animations/fp.arm.animation.json").read_text(encoding="utf-8"))
        self.assertEqual(main_anim["animations"]["parallel1"]["bones"]["Star"]["scale"], STAR_VISIBILITY)
        self.assertEqual(main_anim["animations"]["parallel1"]["bones"]["StarBase"]["scale"], STAR_BASE_VISIBILITY)
        self.assertNotIn("Head", main_anim["animations"]["parallel1"]["bones"])
        for clip in main_anim["animations"].values():
            self.assertLessEqual(set(clip.get("bones", {})), main_bones)
            self.assertFalse({"HairRight", "HairLeft"} & set(clip.get("bones", {})))
        for clip in arm_anim["animations"].values():
            self.assertLessEqual(set(clip.get("bones", {})), main_bones)
        fp_referenced = {
            bone
            for clip in fp_anim["animations"].values()
            for bone in clip.get("bones", {})
        }
        self.assertLessEqual(fp_referenced, arm_bones)
        self.assertEqual(set(fp_anim["animations"]), {f"parallel{i}" for i in range(8)})
        for clip in fp_anim["animations"].values():
            self.assertTrue(clip.get("loop"))
            self.assertFalse(clip.get("bones"))


if __name__ == "__main__":
    unittest.main()
