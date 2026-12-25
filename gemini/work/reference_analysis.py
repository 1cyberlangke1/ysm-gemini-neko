"""输入用户三视图，输出只读测量、裁切与像素标尺，原始图片不改动喵。"""
from __future__ import annotations

import json
from pathlib import Path

from PIL import Image, ImageDraw

WORK = Path(__file__).resolve().parent
ROOT = WORK.parents[1]
FLOOR = 697.0
TOP = 73.0
HEIGHT = 25.6
PPU = (FLOOR - TOP) / HEIGHT
FRONT_X = 326.5
BACK_X = 1039.5
SIDE_Z = 690.5

# 多边形来自原始正交图轮廓，数值单位为原图像素；采样高度决定世界比例喵。
FRONT_PARTS = {
    "hood": [(326,81),(386,108),(414,160),(415,233),(386,252),(269,252),(238,233),(238,161),(265,113)],
    "ear_r": [(238,91),(243,83),(237,80),(246,74),(254,82),(260,77),(306,95),(271,149),(255,141)],
    "ear_l": [(348,96),(398,77),(403,74),(409,80),(417,81),(412,89),(417,94),(398,141),(382,149)],
    "torso": [(276,249),(299,243),(354,243),(380,254),(389,347),(379,374),(403,422),(399,436),(252,436),(248,422),(268,374),(264,345)],
    "hem": [(252,436),(399,436),(400,446),(252,446)],
    "arm_r": [(242,251),(279,261),(257,341),(219,339)],
    "forearm_r": [(219,334),(257,341),(246,388),(235,414),(193,403),(198,387)],
    "cuff_r": [(193,403),(239,416),(234,430),(189,417)],
    "hand_r": [(192,418),(234,431),(225,456),(186,444)],
    "arm_l": [(375,261),(412,251),(436,338),(397,347)],
    "forearm_l": [(397,342),(436,334),(453,380),(460,404),(416,417)],
    "cuff_l": [(416,417),(460,404),(464,418),(421,433)],
    "hand_l": [(421,432),(464,418),(468,444),(429,456)],
    "thigh_r": [(256,446),(322,448),(321,487),(259,487)],
    "thigh_l": [(331,448),(396,446),(394,487),(333,487)],
    "stocking_r": [(259,487),(322,487),(318,531),(317,559),(312,605),(311,668),(313,678),(313,697),(273,697),(271,666),(270,612),(268,565)],
    "stocking_l": [(333,487),(394,487),(390,530),(385,560),(384,602),(379,669),(381,680),(380,697),(340,697),(340,671),(337,609),(335,563)],
}

SIDE_HOOD = [(622,98),(740,95),(751,108),(761,155),(762,222),(741,251),(672,258),(639,236),(621,193)]
SIDE_EAR = [(674,73),(686,74),(691,87),(711,109),(697,140),(675,143),(665,103)]
SIDE_TORSO = [(657,247),(714,252),(719,328),(715,375),(735,422),(727,438),(642,440),(636,423),(638,363),(623,333),(623,304),(644,275)]
SIDE_LEG = [(651,446),(727,446),(714,488),(707,556),(714,589),(710,670),(711,697),(640,697),(639,681),(672,666),(664,597),(658,563),(654,521)]


def reference_report() -> None:
    """输入固定参考图；输出裁切 PNG 和测量 JSON，失败时保留具体文件错误喵。"""
    out = WORK / "reference"
    out.mkdir(parents=True, exist_ok=True)
    native = Image.open(ROOT / "gemini/gemini.jpg").convert("RGB")
    # 查看器会缩放大图，统一测量画布后再使用人工标点，保留原图供纹理高分辨率采样喵。
    source = native.resize((1366,768), Image.Resampling.LANCZOS)
    source.save(out / "canonical_reference.png")
    crops = {"front":(175,65,480,708), "side":(607,65,774,708), "back":(887,65,1192,708)}
    for name, box in crops.items():
        source.crop(box).save(out / f"ref_{name}.png")
    for name, box in {"head_front":(230,72,421,274), "face":(270,167,383,236), "head_side":(611,71,767,273), "head_back":(946,71,1134,267), "star_pixel":(350,124,397,177)}.items():
        patch = source.crop(box)
        patch.resize((patch.width*4, patch.height*4), Image.Resampling.NEAREST).save(out / f"zoom_{name}.png")
    board = source.copy()
    draw = ImageDraw.Draw(board)
    for y in (73,81,234,253,341,446,487,559,697):
        draw.line([(175,y),(480,y)], fill=(203,63,109), width=1)
        draw.text((480,y-8), f"{(FLOOR-y)/PPU:.3f}u", fill=(139,23,71))
    draw.line([(FRONT_X,73),(FRONT_X,697)], fill=(21,130,189), width=1)
    board.save(out / "measured_reference.png")
    report={"target_blocks":1.6,"geometry_units":HEIGHT,"pixels_per_unit":PPU,"foot_y_px":FLOOR,"top_y_px":TOP,"front_center_px":FRONT_X,"back_center_px":BACK_X,"side_z0_px":SIDE_Z,"landmarks":{name:{"reference_y":y,"world_y":round((FLOOR-y)/PPU,6)} for name,y in [("ear_top",73),("hood_peak",81),("chin",234),("shoulder",253),("elbow",341),("hem",446),("sock_top",487),("knee",559),("ground",697)]},"star_variants":["pixel rainbow","base cyan-blue-purple"]}
    (out / "measurements.json").write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding="utf-8")
    print(json.dumps(report,indent=2,ensure_ascii=False))


if __name__ == "__main__":
    reference_report()
