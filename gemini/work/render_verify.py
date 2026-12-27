import json, math, pathlib
import numpy as np
from PIL import Image, ImageDraw

ROOT = pathlib.Path(r"C:\Users\35317\Desktop\YSM\models\gemini")
OUT = pathlib.Path(r"D:\Git_Repository\_tmp_ysm_preview")
OUT.mkdir(parents=True, exist_ok=True)

main = json.loads((ROOT / "models/main.json").read_text(encoding="utf-8"))
geo = main["minecraft:geometry"][0]
tw, th = geo["description"]["texture_width"], geo["description"]["texture_height"]
tex = np.array(Image.open(ROOT / "textures/pixel.png").convert("RGBA"))
bones = {b["name"]: b for b in geo["bones"]}
arm_anim = json.loads((ROOT / "animations/arm.animation.json").read_text(encoding="utf-8"))["animations"]

def rx(d):
    a = math.radians(-d); c, s = math.cos(a), math.sin(a)
    return np.array([[1,0,0],[0,c,-s],[0,s,c]])
def ry(d):
    a = math.radians(d); c, s = math.cos(a), math.sin(a)
    return np.array([[c,0,s],[0,1,0],[-s,0,c]])
def rz(d):
    a = math.radians(d); c, s = math.cos(a), math.sin(a)
    return np.array([[c,-s,0],[s,c,0],[0,0,1]])

def eval_val(v, d=0.0):
    if isinstance(v, (int, float)): return float(v)
    if isinstance(v, str):
        s = v.replace("ysm.head_pitch", "0").replace("ysm.head_yaw", "0")
        try: return float(eval(s, {"__builtins__": {}}, {}))
        except Exception: return 0.0
    return 0.0

def bone_matrices(xforms):
    mats = {}
    def get_m(name):
        if name in mats: return mats[name]
        b = bones[name]
        par = b.get("parent")
        pm = get_m(par) if par and par in bones else np.eye(4)
        piv = np.array(b.get("pivot", [0,0,0]), dtype=float)
        xf = xforms.get(name, {})
        r = xf.get("rotation", [0,0,0])
        sc = xf.get("scale", [1,1,1])
        pos = xf.get("position", [0,0,0])
        R = rz(r[2]) @ ry(r[1]) @ rx(r[0])
        S = np.diag(sc)
        T1 = np.eye(4); T1[:3,3] = piv
        T2 = np.eye(4); T2[:3,3] = -piv
        TR = np.eye(4); TR[:3,:3] = R @ S
        TP = np.eye(4); TP[:3,3] = pos
        mats[name] = pm @ TP @ T1 @ TR @ T2
        return mats[name]
    for n in bones: get_m(n)
    return mats

def cube_color(c, face):
    uv = c.get("uv")
    if isinstance(uv, dict) and face in uv:
        u0, v0 = uv[face]["uv"]; us, vs = uv[face]["uv_size"]
        cx = int(max(0, min(tex.shape[1]-1, (u0 + us*0.5) * tex.shape[1] / tw)))
        cy = int(max(0, min(tex.shape[0]-1, (v0 + vs*0.5) * tex.shape[0] / th)))
        rgba = tex[cy, cx]
        if rgba[3] > 20: return tuple(int(x) for x in rgba[:3])
    return (35, 35, 42)

FACES = [("north",(0,1,2,3)),("south",(5,4,7,6)),("west",(4,0,3,7)),("east",(1,5,6,2)),("up",(3,2,6,7)),("down",(4,5,1,0))]

def render_view(xforms, cam_yaw=0.0, cam_pitch=0.0, center=(0,17.2,0), scale=28.0, size=(340,340), spyglass_bone=None, label=""):
    mats = bone_matrices(xforms)
    cy, sy = math.cos(math.radians(cam_yaw)), math.sin(math.radians(cam_yaw))
    cp, sp = math.cos(math.radians(cam_pitch)), math.sin(math.radians(cam_pitch))
    Rcam = np.array([[1,0,0],[0,cp,-sp],[0,sp,cp]]) @ np.array([[cy,0,sy],[0,1,0],[-sy,0,cy]])
    c0 = np.array(center, dtype=float)
    tris = []
    def add_cube(M, o, sz, cr=None, cpiv=None, col_fn=None):
        x0,y0,z0 = o; x1,y1,z1 = o[0]+sz[0], o[1]+sz[1], o[2]+sz[2]
        verts = np.array([[x0,y0,z0],[x1,y0,z0],[x1,y1,z0],[x0,y1,z0],[x0,y0,z1],[x1,y0,z1],[x1,y1,z1],[x0,y1,z1]], dtype=float)
        if cr:
            Rc = rz(cr[2]) @ ry(cr[1]) @ rx(cr[0])
            pv = np.array(cpiv if cpiv else o, dtype=float)
            verts = pv + (verts - pv) @ Rc.T
        vw = (np.hstack([verts, np.ones((8,1))]) @ M.T)[:,:3]
        vc = (vw - c0) @ Rcam.T
        for fname, idx in FACES:
            pts = vc[list(idx)]
            nrm = np.cross(pts[1]-pts[0], pts[2]-pts[0])
            nl = np.linalg.norm(nrm)
            if nl < 1e-8: continue
            nrm /= nl
            col = col_fn(fname)
            shade = 0.62 + 0.38 * max(0.0, abs(nrm[2])*0.7 + max(0.0, nrm[1])*0.3)
            c_rgb = tuple(int(min(255, ch * shade)) for ch in col)
            poly = [(size[0]*0.5 + pt[0]*scale, size[1]*0.5 - pt[1]*scale) for pt in pts]
            tris.append((float(pts[:,2].mean()), poly, c_rgb))
    for bname, b in bones.items():
        if bname.startswith("ysmGlow_BodyGemini"):
            for c in b.get("cubes", []): add_cube(mats[bname], c["origin"], c["size"], c.get("rotation"), c.get("pivot"), lambda f: (75,165,255))
            continue
        if "Drawstring" in bname and "Blue" in bname:
            for c in b.get("cubes", []): add_cube(mats[bname], c["origin"], c["size"], c.get("rotation"), c.get("pivot"), lambda f: (70,120,245))
            continue
        if bname.startswith("ysmGlow_") or any(w in bname.lower() for w in ("heart","love","sweat","angry","tear","drool","effect","prop")): continue
        for c in b.get("cubes", []): add_cube(mats[bname], c["origin"], c["size"], c.get("rotation"), c.get("pivot"), lambda f, cc=c: cube_color(cc, f))
    if spyglass_bone and spyglass_bone in mats:
        pv = bones[spyglass_bone]["pivot"]
        add_cube(mats[spyglass_bone], [pv[0]-0.55, pv[1]-0.55, pv[2]-0.2], [1.1,1.1,2.8], col_fn=lambda f: (225,185,70) if f!="south" else (140,215,255))
    tris.sort(key=lambda t: t[0], reverse=True)
    img = Image.new("RGB", size, (235,240,248))
    dr = ImageDraw.Draw(img)
    for _, poly, col in tris: dr.polygon(poly, fill=col)
    if label:
        dr.rectangle([0,0,size[0],22], fill=(20,24,34)); dr.text((8,4), label, fill=(240,245,255))
    return img

def bust_xf(d):
    return {
        "ChestVolume": {"scale": [1+0.05*d, 1+0.04*d, 1+0.72*d], "position": [0, 0.30*d, -0.04*d]},
        "DrawstringRightPhysics": {"rotation": [-16.5*d, 0, 0], "position": [0, 0, -0.18*d], "scale": [1, 1+0.06*d, 1]},
        "DrawstringLeftPhysics":  {"rotation": [-16.5*d, 0, 0], "position": [0, 0, -0.18*d], "scale": [1, 1+0.06*d, 1]},
        "DrawstringRightLower": {"rotation": [16.5*d, 0, 0], "scale": [1, 1+0.16*d, 1]},
        "DrawstringLeftLower":  {"rotation": [16.5*d, 0, 0], "scale": [1, 1+0.16*d, 1]},
    }

s1 = Image.new("RGB", (1020, 680), (20, 20, 25))
for row, d in enumerate((0.0, 2.0)):
    xf = bust_xf(d)
    s1.paste(render_view(xf, 0, 0, (0, 16.2, -1.0), 42, (340,340), label=f"d={d} Front"), (0, row*340))
    s1.paste(render_view(xf, 28, -14, (0, 16.2, -1.0), 42, (340,340), label=f"d={d} 3/4 Above"), (340, row*340))
    s1.paste(render_view(xf, 82, 0, (0, 16.2, -1.0), 42, (340,340), label=f"d={d} Side"), (680, row*340))
s1.save(OUT / "bust_d0_vs_d2.png")

def anim_xf(aname):
    xf = {}
    for b, bd in arm_anim[aname]["bones"].items():
        xf[b] = {}
        if "rotation" in bd: xf[b]["rotation"] = [eval_val(x) for x in bd["rotation"]]
        if "position" in bd: xf[b]["position"] = [eval_val(x) for x in bd["position"]]
        if "scale" in bd:
            sc = bd["scale"]
            xf[b]["scale"] = [sc]*3 if isinstance(sc,(int,float)) else [eval_val(x) for x in sc]
    return xf

s2 = Image.new("RGB", (680, 680), (20, 20, 25))
for row, (aname, sb) in enumerate((("use_mainhand:spyglass", "RightHandLocator"), ("use_offhand:spyglass", "LeftHandLocator"))):
    xf = anim_xf(aname)
    s2.paste(render_view(xf, 0, 0, (0, 19.5, -1.0), 34, (340,340), spyglass_bone=sb, label=f"{aname} Front"), (0, row*340))
    s2.paste(render_view(xf, 35, -8, (0, 19.5, -1.0), 34, (340,340), spyglass_bone=sb, label=f"{aname} 3/4"), (340, row*340))
s2.save(OUT / "spyglass_verify.png")
print("Rendered bust_d0_vs_d2.png and spyglass_verify.png")
