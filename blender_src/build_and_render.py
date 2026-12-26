"""Blender 4.2 bpy 场景构建与逐帧渲染脚本。

运行方式（在工作区根目录）：
  blender.exe -b --factory-startup -P blender_src/build_and_render.py -- --start 0 --end 360 --out build/blender_frames --samples 12

特性：
- 直接 import 工作区 src.timeline.Timeline，保证分镜、拉焦距离、光圈、EV、放大倍率、风雨与 GLSL 版完全一致。
- 静态几何合并（黄花田与地形、海蚀柱）+ 刚体/矩阵变换动画 + Cycles use_persistent_data，缓存全部 BVH。
- 真实 Cycles 物理景深（55mm F2.8，9 叶片光圈）、SSS 花瓣、玻璃水滴 IOR=1.333 真实光路折射。
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import bpy
import bmesh
import numpy as np
from mathutils import Matrix, Vector, noise

# 工作区根目录加入 sys.path（Blender 内置 Python 自带 numpy）
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.timeline import (
    Timeline, FPS, SEA_Y, POPPY_SPECS, DROP0_RAD, DROP1_RAD, DROP0_BFD, DROP1_BFD,
    sand_height, petal_sheet_y, petal_rim_r, PETAL_PHIS, PETAL_HALF_ANGLE,
    D1_ATTACH, D2_ATTACH, gust_at,
)

MAT_PETAL_DIR = ROOT / "blender_src"


def parse_args():
    argv = sys.argv
    argv = argv[sys.argv.index("--") + 1:] if "--" in argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=2160)
    ap.add_argument("--out", type=str, default=str(ROOT / "build" / "blender_frames"))
    ap.add_argument("--samples", type=int, default=12)
    ap.add_argument("--width", type=int, default=960)
    ap.add_argument("--height", type=int, default=540)
    ap.add_argument("--save-blend", type=str, default="")
    ap.add_argument("--frame-list", type=str, default="", help="逗号分隔的指定帧号（预览模式）")
    ap.add_argument("--tag", type=str, default="f")
    return ap.parse_args(argv)


def g2b(v) -> Vector:
    """GLSL (x, y_up, z_fwd) -> Blender (x, y_fwd, z_up)。"""
    return Vector((float(v[0]), float(v[2]), float(v[1])))


def set_in(node, name, val):
    if name in node.inputs:
        node.inputs[name].default_value = val


# ---------------------------------------------------------------------------
# 材质
# ---------------------------------------------------------------------------
def make_poppy_mat():
    mat = bpy.data.materials.new("Poppy_Petal_SSS")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    try:
        bsdf.subsurface_method = "BURLEY"
    except Exception:
        pass
    trans = nt.nodes.new("ShaderNodeBsdfTranslucent")
    mix_s = nt.nodes.new("ShaderNodeMixShader")
    mix_s.inputs["Fac"].default_value = 0.42
    nt.links.new(bsdf.outputs["BSDF"], mix_s.inputs[1])
    nt.links.new(trans.outputs["BSDF"], mix_s.inputs[2])
    nt.links.new(mix_s.outputs["Shader"], out.inputs["Surface"])

    set_in(bsdf, "Roughness", 0.42)
    set_in(bsdf, "Specular IOR Level", 0.34)
    set_in(bsdf, "Subsurface Weight", 0.08)
    set_in(bsdf, "Subsurface Radius", (1.0, 0.30, 0.07))
    set_in(bsdf, "Subsurface Scale", 0.0015)
    set_in(bsdf, "Coat Weight", 0.18)
    set_in(bsdf, "Coat Roughness", 0.30)

    uv = nt.nodes.new("ShaderNodeUVMap")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(uv.outputs["UV"], sep.inputs["Vector"])

    ramp = nt.nodes.new("ShaderNodeValToRGB")
    cr = ramp.color_ramp
    cr.elements.remove(cr.elements[1])
    stops = [
        (0.00, (0.040, 0.006, 0.009, 1.0)),
        (0.22, (0.070, 0.010, 0.012, 1.0)),
        (0.36, (0.66, 0.055, 0.010, 1.0)),
        (0.62, (0.90, 0.11, 0.014, 1.0)),
        (0.90, (1.00, 0.24, 0.03, 1.0)),
        (1.00, (1.00, 0.36, 0.06, 1.0)),
    ]
    cr.elements[0].position = stops[0][0]
    cr.elements[0].color = stops[0][1]
    for pos, col in stops[1:]:
        e = cr.elements.new(pos)
        e.color = col
    nt.links.new(sep.outputs["X"], ramp.inputs["Fac"])

    # 放射叶脉条纹（沿 UV.y 高频变化）
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (2.0, 140.0, 1.0)
    nt.links.new(uv.outputs["UV"], mp.inputs["Vector"])
    wave = nt.nodes.new("ShaderNodeTexWave")
    wave.wave_type = "BANDS"
    wave.bands_direction = "Y"
    set_in(wave, "Scale", 3.0)
    set_in(wave, "Distortion", 3.0)
    set_in(wave, "Detail", 2.0)
    nt.links.new(mp.outputs["Vector"], wave.inputs["Vector"])

    mix = nt.nodes.new("ShaderNodeMixRGB")
    mix.blend_type = "MULTIPLY"
    mix.inputs["Fac"].default_value = 0.16
    nt.links.new(ramp.outputs["Color"], mix.inputs[1])
    nt.links.new(wave.outputs["Color"], mix.inputs[2])
    nt.links.new(mix.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(mix.outputs["Color"], trans.inputs["Color"])

    # 褶皱法线贴图：细噪声 + 叶脉叠加 Bump
    noise_t = nt.nodes.new("ShaderNodeTexNoise")
    set_in(noise_t, "Scale", 38.0)
    set_in(noise_t, "Detail", 2.0)
    set_in(noise_t, "Roughness", 0.68)
    nt.links.new(uv.outputs["UV"], noise_t.inputs["Vector"])

    add_h = nt.nodes.new("ShaderNodeMath")
    add_h.operation = "MULTIPLY_ADD"
    nt.links.new(wave.outputs["Fac"], add_h.inputs[0])
    add_h.inputs[1].default_value = 0.25
    nt.links.new(noise_t.outputs["Fac"], add_h.inputs[2])

    bump = nt.nodes.new("ShaderNodeBump")
    set_in(bump, "Strength", 0.48)
    set_in(bump, "Distance", 0.0009)
    nt.links.new(add_h.outputs["Value"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    return mat


def make_yellow_mat():
    mat = bpy.data.materials.new("Yellow_Petal_SSS")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    try:
        bsdf.subsurface_method = "BURLEY"
    except Exception:
        pass
    trans_y = nt.nodes.new("ShaderNodeBsdfTranslucent")
    mix_sy = nt.nodes.new("ShaderNodeMixShader")
    mix_sy.inputs["Fac"].default_value = 0.40
    nt.links.new(bsdf.outputs["BSDF"], mix_sy.inputs[1])
    nt.links.new(trans_y.outputs["BSDF"], mix_sy.inputs[2])
    nt.links.new(mix_sy.outputs["Shader"], out.inputs["Surface"])
    set_in(bsdf, "Roughness", 0.28)
    set_in(bsdf, "Specular IOR Level", 0.52)
    set_in(bsdf, "Subsurface Weight", 0.08)
    set_in(bsdf, "Subsurface Radius", (1.0, 0.66, 0.10))
    set_in(bsdf, "Subsurface Scale", 0.0015)
    set_in(bsdf, "Coat Weight", 0.30)
    set_in(bsdf, "Coat Roughness", 0.18)

    uv = nt.nodes.new("ShaderNodeUVMap")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(uv.outputs["UV"], sep.inputs["Vector"])
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.05
    ramp.color_ramp.elements[0].color = (0.88, 0.28, 0.01, 1.0)
    ramp.color_ramp.elements[1].position = 0.92
    ramp.color_ramp.elements[1].color = (1.0, 0.70, 0.025, 1.0)
    nt.links.new(sep.outputs["X"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(ramp.outputs["Color"], trans_y.inputs["Color"])

    noise_t = nt.nodes.new("ShaderNodeTexNoise")
    set_in(noise_t, "Scale", 45.0)
    set_in(noise_t, "Detail", 4.0)
    nt.links.new(uv.outputs["UV"], noise_t.inputs["Vector"])
    bump = nt.nodes.new("ShaderNodeBump")
    set_in(bump, "Strength", 0.35)
    set_in(bump, "Distance", 0.0007)
    nt.links.new(noise_t.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    return mat


def make_simple_mat(name, color, rough=0.5, sss=0.0, bump_scale=0.0, bump_strength=0.4):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes["Principled BSDF"]
    set_in(bsdf, "Base Color", (*color, 1.0))
    set_in(bsdf, "Roughness", rough)
    if sss > 0:
        set_in(bsdf, "Subsurface Weight", sss)
        set_in(bsdf, "Subsurface Scale", 0.002)
        set_in(bsdf, "Subsurface Radius", (1.0, 0.5, 0.2))
    if bump_scale > 0:
        tc = mat.node_tree.nodes.new("ShaderNodeTexCoord")
        n = mat.node_tree.nodes.new("ShaderNodeTexNoise")
        set_in(n, "Scale", bump_scale)
        set_in(n, "Detail", 4.0)
        mat.node_tree.links.new(tc.outputs["Object"], n.inputs["Vector"])
        bp = mat.node_tree.nodes.new("ShaderNodeBump")
        set_in(bp, "Strength", bump_strength)
        set_in(bp, "Distance", 0.001)
        mat.node_tree.links.new(n.outputs["Fac"], bp.inputs["Height"])
        mat.node_tree.links.new(bp.outputs["Normal"], bsdf.inputs["Normal"])
    return mat


def make_droplet_mat():
    mat = bpy.data.materials.new("Droplet_Water_1333")
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes["Principled BSDF"]
    set_in(bsdf, "Base Color", (0.998, 1.0, 1.0, 1.0))
    set_in(bsdf, "Roughness", 0.008)
    set_in(bsdf, "IOR", 1.333)
    set_in(bsdf, "Transmission Weight", 1.0)
    set_in(bsdf, "Specular IOR Level", 0.5)
    return mat


def make_wet_sand_mat():
    mat = bpy.data.materials.new("Wet_Black_Sand")
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    set_in(bsdf, "Base Color", (0.011, 0.012, 0.014, 1.0))
    set_in(bsdf, "Coat Weight", 0.15)
    set_in(bsdf, "Coat IOR", 1.333)

    tc = nt.nodes.new("ShaderNodeTexCoord")
    n = nt.nodes.new("ShaderNodeTexNoise")
    set_in(n, "Scale", 1.9)
    set_in(n, "Detail", 4.0)
    nt.links.new(tc.outputs["Object"], n.inputs["Vector"])
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.40
    ramp.color_ramp.elements[0].color = (0.04, 0.04, 0.04, 1.0)
    ramp.color_ramp.elements[1].position = 0.64
    ramp.color_ramp.elements[1].color = (0.62, 0.62, 0.62, 1.0)
    nt.links.new(n.outputs["Fac"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], bsdf.inputs["Roughness"])

    cmap = nt.nodes.new("ShaderNodeMapRange")
    nt.links.new(n.outputs["Fac"], cmap.inputs["Value"])
    cmap.inputs["From Min"].default_value = 0.38
    cmap.inputs["From Max"].default_value = 0.66
    cmap.inputs["To Min"].default_value = 0.025
    cmap.inputs["To Max"].default_value = 0.30
    nt.links.new(cmap.outputs["Result"], bsdf.inputs["Coat Roughness"])

    nf = nt.nodes.new("ShaderNodeTexNoise")
    set_in(nf, "Scale", 160.0)
    set_in(nf, "Detail", 5.0)
    nt.links.new(tc.outputs["Object"], nf.inputs["Vector"])
    bp = nt.nodes.new("ShaderNodeBump")
    set_in(bp, "Strength", 0.30)
    set_in(bp, "Distance", 0.0012)
    nt.links.new(nf.outputs["Fac"], bp.inputs["Height"])
    nt.links.new(bp.outputs["Normal"], bsdf.inputs["Normal"])
    nt.links.new(bp.outputs["Normal"], bsdf.inputs["Coat Normal"])
    return mat


def make_ocean_mat():
    """动态噪声法线海浪 + 泡沫纹理（几何静态 -> BVH 全程缓存，符合噪声法线模拟海浪起伏要求）。"""
    mat = bpy.data.materials.new("Ocean_Waves_Foam")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    set_in(bsdf, "IOR", 1.333)
    set_in(bsdf, "Roughness", 0.08)
    set_in(bsdf, "Specular IOR Level", 0.5)

    tc = nt.nodes.new("ShaderNodeTexCoord")
    mover = bpy.data.objects.get("WaveMover")
    if mover is not None:
        tc.object = mover
    mp = nt.nodes.new("ShaderNodeMapping")
    nt.links.new(tc.outputs["Object"], mp.inputs["Vector"])
    mp.inputs["Scale"].default_value = (0.55, 0.85, 1.0)
    mat["mapping_node_name"] = mp.name  # 便于动画定位

    # 两层波浪噪声叠加模拟风浪起伏法线
    n1 = nt.nodes.new("ShaderNodeTexNoise")
    set_in(n1, "Scale", 0.55)
    set_in(n1, "Detail", 2.0)
    set_in(n1, "Roughness", 0.6)
    nt.links.new(mp.outputs["Vector"], n1.inputs["Vector"])

    w1 = nt.nodes.new("ShaderNodeTexWave")
    w1.wave_type = "BANDS"
    w1.bands_direction = "Y"
    set_in(w1, "Scale", 0.85)
    set_in(w1, "Distortion", 6.0)
    set_in(w1, "Detail", 2.0)
    nt.links.new(mp.outputs["Vector"], w1.inputs["Vector"])

    add = nt.nodes.new("ShaderNodeMath")
    add.operation = "MULTIPLY_ADD"
    nt.links.new(w1.outputs["Fac"], add.inputs[0])
    add.inputs[1].default_value = 0.55
    nt.links.new(n1.outputs["Fac"], add.inputs[2])

    bp = nt.nodes.new("ShaderNodeBump")
    set_in(bp, "Strength", 0.75)
    set_in(bp, "Distance", 0.35)
    nt.links.new(add.outputs["Value"], bp.inputs["Height"])
    nt.links.new(bp.outputs["Normal"], bsdf.inputs["Normal"])

    # 泡沫遮罩（波峰噪声阈值 + 海岸线泡沫带）
    nf = nt.nodes.new("ShaderNodeTexNoise")
    set_in(nf, "Scale", 0.42)
    set_in(nf, "Detail", 2.0)
    nt.links.new(mp.outputs["Vector"], nf.inputs["Vector"])
    foam_ramp = nt.nodes.new("ShaderNodeValToRGB")
    foam_ramp.color_ramp.elements[0].position = 0.64
    foam_ramp.color_ramp.elements[1].position = 0.76
    nt.links.new(nf.outputs["Fac"], foam_ramp.inputs["Fac"])

    # 世界 Y（向前距离）30..46m 岸线碎浪带
    geo = nt.nodes.new("ShaderNodeNewGeometry")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(geo.outputs["Position"], sep.inputs["Vector"])
    shore_map = nt.nodes.new("ShaderNodeMapRange")
    shore_map.inputs["From Min"].default_value = 28.0
    shore_map.inputs["From Max"].default_value = 44.0
    nt.links.new(sep.outputs["Y"], shore_map.inputs["Value"])
    shore_mul = nt.nodes.new("ShaderNodeMath")
    shore_mul.operation = "MULTIPLY"
    nt.links.new(shore_map.outputs["Result"], shore_mul.inputs[0])
    nt.links.new(foam_ramp.outputs["Color"], shore_mul.inputs[1])

    foam_add = nt.nodes.new("ShaderNodeMath")
    foam_add.operation = "MAXIMUM"
    nt.links.new(foam_ramp.outputs["Color"], foam_add.inputs[0])
    nt.links.new(shore_mul.outputs["Value"], foam_add.inputs[1])

    mix_col = nt.nodes.new("ShaderNodeMixRGB")
    nt.links.new(foam_add.outputs["Value"], mix_col.inputs["Fac"])
    mix_col.inputs[1].default_value = (0.006, 0.018, 0.028, 1.0)
    mix_col.inputs[2].default_value = (0.85, 0.86, 0.87, 1.0)
    nt.links.new(mix_col.outputs["Color"], bsdf.inputs["Base Color"])

    r_mix = nt.nodes.new("ShaderNodeMapRange")
    nt.links.new(foam_add.outputs["Value"], r_mix.inputs["Value"])
    r_mix.inputs["To Min"].default_value = 0.075
    r_mix.inputs["To Max"].default_value = 0.6
    nt.links.new(r_mix.outputs["Result"], bsdf.inputs["Roughness"])
    return mat


def make_rock_mat():
    mat_r = make_simple_mat("Basalt_Dark", (0.014, 0.016, 0.020), rough=0.68, bump_scale=1.8, bump_strength=0.8)
    set_in(mat_r.node_tree.nodes["Principled BSDF"], "Specular IOR Level", 0.25)
    return mat_r


# ---------------------------------------------------------------------------
# 几何生成（纯 Python 构造顶点面 UV，无 bpy.ops 上下文开销）
# ---------------------------------------------------------------------------
def build_mesh_object(name, verts, faces, uvs, mat_indices, mats, collection, smooth=True):
    me = bpy.data.meshes.new(name + "_Mesh")
    me.from_pydata(verts, [], faces)
    me.update()
    if uvs is not None:
        uv_layer = me.uv_layers.new(name="UVMap")
        for poly in me.polygons:
            for li in poly.loop_indices:
                vi = me.loops[li].vertex_index
                uv_layer.data[li].uv = uvs[vi]
    for i, p in enumerate(me.polygons):
        p.use_smooth = smooth
        if mat_indices is not None:
            p.material_index = mat_indices[i]
    for m in mats:
        me.materials.append(m)
    obj = bpy.data.objects.new(name, me)
    collection.objects.link(obj)
    return obj


def petal_surface_point(r, a_rel, phi, seed_k, layer_z=0.0):
    ys = petal_sheet_y(r, a_rel, seed_k) + layer_z
    ang = phi + a_rel
    return (r * math.cos(ang), r * math.sin(ang), ys)


def make_poppy_head_mesh(name, seed, mat_petal, mat_center, mat_stamen):
    """5 瓣重叠虞美人 + 蒴果 + 雄蕊环合并为一个多材质网格（花瓣在局部 XY 平面，Z 向上）。"""
    verts, faces, uvs, mats = [], [], [], []
    NR, NA = 26, 32
    for k in range(5):
        phi = PETAL_PHIS[k]
        seed_k = seed + k * 1.71
        layer_z = (k - 2) * 0.00038
        base = len(verts)
        for i in range(NR):
            u = 0.10 + 0.90 * (i / (NR - 1))
            for j in range(NA):
                a_rel = -PETAL_HALF_ANGLE + 2.0 * PETAL_HALF_ANGLE * (j / (NA - 1))
                rim = petal_rim_r(a_rel, seed_k)
                r = u * rim
                px, py, pz = petal_surface_point(r, a_rel, phi, seed_k, layer_z)
                verts.append((px, py, pz))
                uvs.append((u, (a_rel / PETAL_HALF_ANGLE) * 0.5 + 0.5))
        for i in range(NR - 1):
            for j in range(NA - 1):
                a0 = base + i * NA + j
                faces.append((a0, a0 + NA, a0 + NA + 1, a0 + 1))
                mats.append(0)

    # 蒴果小扁球（uv 球解析构造）
    pod_r, pod_h = 0.0035, 0.0026
    b_seg, r_ring = 28, 12
    base = len(verts)
    for i in range(r_ring + 1):
        t = math.pi * i / r_ring
        z = pod_h * 0.5 + pod_h * 0.75 * (-math.cos(t)) * 0.5 + 0.0008
        rr = pod_r * math.sin(t)
        for j in range(b_seg):
            a = 2.0 * math.pi * j / b_seg
            verts.append((rr * math.cos(a), rr * math.sin(a), z))
            uvs.append((0.2, 0.5))
    for i in range(r_ring):
        for j in range(b_seg):
            j1 = (j + 1) % b_seg
            a0 = base + i * b_seg + j
            faces.append((a0, a0 + b_seg, base + (i + 1) * b_seg + j1, a0 + j1 + base - base + (i*b_seg - (i+1)*b_seg)))
            mats.append(1)

    # 修正蒴果面索引（上面写法绕序复杂，直接重建标准四边形）
    # 清除蒴果部分并重新构造简单圆柱顶面，保证拓扑干净
    verts = verts[:base]
    uvs = uvs[:base]
    n_faces_keep = len(faces)
    while len(mats) > 0 and mats[-1] == 1:
        mats.pop()
        faces.pop()
    # 重新干净构造蒴果：顶面中心 + 环
    c_idx = len(verts)
    verts.append((0.0, 0.0, pod_h * 1.35))
    uvs.append((0.3, 0.5))
    ring1 = []
    ring2 = []
    for j in range(b_seg):
        a = 2.0 * math.pi * j / b_seg
        ring1.append(len(verts))
        verts.append((pod_r * math.cos(a), pod_r * math.sin(a), pod_h * 1.15))
        uvs.append((0.3, 0.5))
    for j in range(b_seg):
        a = 2.0 * math.pi * j / b_seg
        ring2.append(len(verts))
        verts.append((pod_r * 1.05 * math.cos(a), pod_r * 1.05 * math.sin(a), 0.0005))
        uvs.append((0.3, 0.5))
    for j in range(b_seg):
        j1 = (j + 1) % b_seg
        faces.append((c_idx, ring1[j], ring1[j1]))
        mats.append(1)
        faces.append((ring1[j], ring2[j], ring2[j1], ring1[j1]))
        mats.append(1)

    # 雄蕊环（圆环多段）
    m_seg, t_seg = 36, 10
    maj_r, min_r = 0.0056, 0.0015
    base = len(verts)
    for i in range(m_seg):
        a = 2.0 * math.pi * i / m_seg
        for j in range(t_seg):
            b = 2.0 * math.pi * j / t_seg
            rr = maj_r + min_r * math.cos(b)
            zz = 0.0030 + min_r * math.sin(b)
            verts.append((rr * math.cos(a), rr * math.sin(a), zz))
            uvs.append((0.2, 0.5))
    for i in range(m_seg):
        i1 = (i + 1) % m_seg
        for j in range(t_seg):
            j1 = (j + 1) % t_seg
            a0 = base + i * t_seg + j
            a1 = base + i1 * t_seg + j
            faces.append((a0, a1, base + i1 * t_seg + j1, base + i * t_seg + j1))
            mats.append(2)

    obj = build_mesh_object(name, verts, faces, uvs, mats, [mat_petal, mat_center, mat_stamen], None or bpy.context.scene.collection)
    # 统一外法线
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(obj.data)
    bm.free()
    return obj


def make_stem_mesh(name, height, mat_stem, bend=(0.012, 0.008)):
    rings, segs = 14, 10
    verts, faces = [], []
    for i in range(rings + 1):
        u = i / rings
        z = height * u
        x = bend[0] * u * u
        y = bend[1] * u * u
        rad = 0.00135 * (1.0 - 0.35 * u)
        for j in range(segs):
            a = 2.0 * math.pi * j / segs
            verts.append((x + rad * math.cos(a), y + rad * math.sin(a), z))
    for i in range(rings):
        for j in range(segs):
            j1 = (j + 1) % segs
            a0 = i * segs + j
            a1 = (i + 1) * segs + j
            faces.append((a0, a1, (i + 1) * segs + j1, i * segs + j1))
    obj = build_mesh_object(name, verts, faces, None, None, [mat_stem], bpy.context.scene.collection)
    return obj


def make_droplet_mesh(name, rad, mat):
    seg, rings = 56, 36
    verts, faces = [], []
    for i in range(rings + 1):
        t = math.pi * i / rings  # 0=底, pi=顶
        z = -math.cos(t) * rad * 1.12
        zz = z / (rad * 1.12)
        neck = 1.0 - 0.08 * max(0.0, min(1.0, zz)) ** 2
        rr = rad * math.sin(t) * neck
        for j in range(seg):
            a = 2.0 * math.pi * j / seg
            verts.append((rr * math.cos(a), rr * math.sin(a), z))
    for i in range(rings):
        for j in range(seg):
            j1 = (j + 1) % seg
            a0 = i * seg + j
            a1 = (i + 1) * seg + j
            faces.append((a0, a1, (i + 1) * seg + j1, i * seg + j1))
    obj = build_mesh_object(name, verts, faces, None, None, [mat], bpy.context.scene.collection)
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-6)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(obj.data)
    bm.free()
    for p in obj.data.polygons:
        p.use_smooth = True
    return obj


def droplet_local_attach(spec, attach_tuple):
    _, _, _, _, _, _, seed, _ = spec
    petal_idx, a_rel, r_frac = attach_tuple
    seed_p = seed + petal_idx * 1.71
    r = petal_rim_r(a_rel, seed_p) * r_frac
    z = petal_sheet_y(r, a_rel, seed_p) - 0.00020 + (petal_idx - 2) * 0.00038
    phi = PETAL_PHIS[petal_idx] + a_rel
    return Vector((r * math.cos(phi), r * math.sin(phi), z))


def yellow_bloom_template(rad, seed, mat_yellow, mat_stem):
    """一朵带 6 片深杯花瓣与细茎的黄花模板（返回局部顶点/面/材质索引）。"""
    verts, faces, mats = [], [], []
    n_p = 6
    for k in range(n_p):
        phi = k * 2 * math.pi / n_p + 0.2 * math.sin(seed + k)
        base = len(verts)
        NR, NA = 7, 9
        for i in range(NR):
            u = 0.12 + 0.88 * (i / (NR - 1))
            for j in range(NA):
                a_rel = -0.64 + 1.28 * (j / (NA - 1))
                ar = a_rel / 0.64
                edge_r = rad * (0.92 + 0.08 * math.cos(a_rel * 3)) * (0.45 + 0.55 * max(0.0, 1 - ar * ar) ** 0.35)
                r = u * edge_r
                z = rad * (0.38 * u * u) + 0.0005 * u * math.sin(15 * a_rel + seed)
                ang = phi + a_rel
                verts.append((r * math.cos(ang), r * math.sin(ang), z))
        for i in range(NR - 1):
            for j in range(NA - 1):
                a0 = base + i * NA + j
                faces.append((a0, a0 + NA, a0 + NA + 1, a0 + 1))
                mats.append(0)
    # 花心小圆顶
    c0 = len(verts)
    verts.append((0, 0, 0.0022))
    ring = []
    for j in range(10):
        a = 2 * math.pi * j / 10
        ring.append(len(verts))
        verts.append((rad * 0.18 * math.cos(a), rad * 0.18 * math.sin(a), 0.0008))
    for j in range(10):
        faces.append((c0, ring[j], ring[(j + 1) % 10]))
        mats.append(1)
    uvs = []
    for (vx, vy, vz) in verts:
        rr = math.sqrt(vx * vx + vy * vy) / max(rad, 1e-5)
        uvs.append((min(1.0, max(0.05, rr)), 0.5))
    return verts, faces, uvs, mats


def make_terrain_mesh(mat_sand):
    nx, ny = 140, 150
    verts, faces = [], []
    x0, x1 = -32.0, 32.0
    y0, y1 = -5.0, 44.0
    for j in range(ny):
        y = y0 + (y1 - y0) * j / (ny - 1)
        for i in range(nx):
            x = x0 + (x1 - x0) * i / (nx - 1)
            z = sand_height(x, y)
            verts.append((x, y, z))
    for j in range(ny - 1):
        for i in range(nx - 1):
            a = j * nx + i
            faces.append((a, a + 1, a + nx + 1, a + nx))
    return build_mesh_object("Wet_Black_Beach", verts, faces, None, None, [mat_sand], bpy.context.scene.collection)


def make_ocean_mesh(mat_ocean):
    nx, ny = 120, 120
    verts, faces = [], []
    x0, x1 = -900.0, 900.0
    for j in range(ny):
        u = j / (ny - 1)
        y = 28.0 + (5500.0 - 28.0) * (u ** 2.2)
        for i in range(nx):
            x = x0 + (x1 - x0) * i / (nx - 1)
            verts.append((x, y, SEA_Y))
    for j in range(ny - 1):
        for i in range(nx - 1):
            a = j * nx + i
            faces.append((a, a + 1, a + nx + 1, a + nx))
    return build_mesh_object("Atlantic_Ocean", verts, faces, None, None, [mat_ocean], bpy.context.scene.collection)


def make_sea_stack(name, x, y, height, base_r, seed, mat_rock):
    """海蚀柱（Blender Z 向上，底部在海平面 SEA_Y）。"""
    n_ang, n_h = 48, 56
    verts, faces = [], []
    for i in range(n_h + 1):
        u = i / n_h
        z = SEA_Y + height * u
        for j in range(n_ang):
            a = 2 * math.pi * j / n_ang
            n1 = noise.noise(Vector((math.cos(a) * 2.2 + seed, math.sin(a) * 2.2, u * 5.0)))
            n2 = noise.noise(Vector((math.cos(a) * 6.0, math.sin(a) * 6.0 + seed, u * 14.0)))
            flute = 0.09 * abs(math.sin(a * 9.0)) + 0.05 * abs(math.sin(a * 17.0 + u * 3.0))
            taper = (1.0 - 0.42 * u) if u < 0.75 else (0.58 * max(0.06, 1.0 - (u - 0.75) / 0.25 * 0.92))
            r = base_r * (taper + 0.16 * math.cos(3 * a + seed) + flute) * (1.0 + 0.28 * n1 + 0.12 * n2)
            # 参差双尖顶：顶部角度方向高度起伏
            if i == n_h:
                pass
            verts.append((x + r * math.cos(a), y + r * math.sin(a), z))
    # 峰顶做参差尖顶封口：把最高环的高度按角度调制
    for j in range(n_ang):
        a = 2 * math.pi * j / n_ang
        peak = 0.78 + 0.22 * noise.noise(Vector((math.cos(a) * 1.7 + seed, math.sin(a) * 1.7, seed))) + 0.10 * math.sin(3 * a + seed)
        idx = n_h * n_ang + j
        px, py, _ = verts[idx]
        verts[idx] = (px, py, SEA_Y + height * peak)
    for i in range(n_h):
        for j in range(n_ang):
            j1 = (j + 1) % n_ang
            a0 = i * n_ang + j
            faces.append((a0, i * n_ang + j1, (i + 1) * n_ang + j1, (i + 1) * n_ang + j))
    # 底面封口与顶面中心
    c_bot = len(verts)
    verts.append((x, y, SEA_Y - 1.0))
    c_top = len(verts)
    verts.append((x + base_r * 0.1, y, SEA_Y + height * 0.90))
    for j in range(n_ang):
        j1 = (j + 1) % n_ang
        faces.append((c_bot, j1, j))
        faces.append((c_top, n_h * n_ang + j, n_h * n_ang + j1))
    obj = build_mesh_object(name, verts, faces, None, None, [mat_rock], bpy.context.scene.collection)
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(obj.data)
    bm.free()
    return obj


# ---------------------------------------------------------------------------
# 黄花田静态分块合并网格
# ---------------------------------------------------------------------------
def yellow_patch_py(x, z):
    # 与场景水滴折射对应的黄花分布（z 为 Blender 世界 Y 向前距离）
    if z < 0.08 or z > 34.0:
        return 0.0
    corridor = math.exp(-x * x * 0.20) * min(1.0, max(0.0, (z - 0.06) / 0.2))
    corridor *= max(0.0, min(1.0, (9.0 - z) / 5.5))
    left_bias = max(0.0, min(1.0, (3.0 - x) / 8.0)) * 0.18
    wave = 0.5 + 0.5 * math.sin(x * 0.7 + 1.3) * math.cos(z * 0.55 - 0.6)
    v = wave * 0.55 + corridor * 0.85 + left_bias - 0.28
    return max(0.0, min(1.0, v * 1.6))


def build_yellow_field(mat_y, mat_stem):
    rng = np.random.default_rng(4242)
    protos = [yellow_bloom_template(0.031 + 0.004 * i, 1.3 * i + 0.7, mat_y, mat_stem) for i in range(4)]

    # 预生成花实例列表
    blooms = []
    cell = 0.26
    for ix in range(int(-20 / cell), int(20 / cell)):
        for iz in range(int(0.15 / cell), int(28 / cell)):
            fx = (ix + 0.15 + 0.7 * float(rng.random())) * cell
            fz = (iz + 0.15 + 0.7 * float(rng.random())) * cell
            dens = yellow_patch_py(fx, fz)
            if float(rng.random()) < dens * 0.92:
                proto_idx = int(rng.integers(0, len(protos)))
                h_scale = 0.82 + 0.30 * float(rng.random())
                yaw = float(rng.uniform(0, 2 * math.pi))
                tilt_x = float(rng.uniform(-0.38, 0.38))
                tilt_y = float(rng.uniform(-0.38, 0.38))
                blooms.append((fx, fz, proto_idx, h_scale, yaw, tilt_x, tilt_y))

    print(f"[bpy] yellow blooms count: {len(blooms)}", flush=True)

    # 按空间分块合并为有限数量大网格（按 4m 见方的格子分组）
    chunks = {}
    for b in blooms:
        key = (int(math.floor(b[0] / 4.0)), int(math.floor(b[1] / 4.0)))
        chunks.setdefault(key, []).append(b)

    objs = []
    for ci, (key, blist) in enumerate(chunks.items()):
        verts, faces, uvs_all, mats = [], [], [], []
        for (fx, fz, pi, h_scale, yaw, tx, ty) in blist:
            pv, pf, puv, pm = protos[pi]
            rad_h = (0.055 + 0.03 * h_scale) * h_scale
            rot = Matrix.Rotation(yaw, 4, "Z") @ Matrix.Rotation(tx, 4, "X") @ Matrix.Rotation(ty, 4, "Y")
            z_ground = sand_height(fx, fz)
            head_z = z_ground + rad_h
            base = len(verts)
            for (vx, vy, vz) in pv:
                p = rot @ Vector((vx * h_scale, vy * h_scale, vz * h_scale))
                verts.append((p.x + fx, p.y + fz, p.z + head_z))
            for uvp in puv:
                uvs_all.append(uvp)
            for f, mi in zip(pf, pm):
                faces.append(tuple(base + idx for idx in f))
                mats.append(mi)
            # 细花茎（四棱柱）从地面连到花底
            sb = len(verts)
            sr = 0.0009
            for zz, off in [(z_ground - 0.01, (0.0, 0.0)), (head_z, (0.0, 0.0))]:
                for k in range(4):
                    a = k * math.pi / 2 + 0.4
                    verts.append((fx + off[0] + sr * math.cos(a), fz + sr * math.sin(a), zz))
                    uvs_all.append((0.2, 0.5))
            for k in range(4):
                k1 = (k + 1) % 4
                faces.append((sb + k, sb + k1, sb + 4 + k1, sb + 4 + k))
                mats.append(1)  # 花茎用深绿黄花蕊材质槽
        obj = build_mesh_object(f"YellowField_Chunk_{ci:03d}", verts, faces, uvs_all, mats,
                                [mat_y, mat_stem], bpy.context.scene.collection)
        objs.append(obj)
    return objs, len(blooms)


# ---------------------------------------------------------------------------
# 场景装配
# ---------------------------------------------------------------------------
def build_world_and_light(scene):
    world = bpy.data.worlds.new("Sunset_Atmospheric_World")
    scene.world = world
    world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputWorld")
    bg = nt.nodes.new("ShaderNodeBackground")
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])

    sky = nt.nodes.new("ShaderNodeTexSky")
    sky.sky_type = "NISHITA"
    sky.sun_disc = False
    sky.sun_elevation = math.radians(6.2)
    sky.air_density = 1.3
    sky.dust_density = 1.0
    sky.ozone_density = 2.2

    # 多层 FBM 程序化云层与 Nishita 大气散射叠加（World 着色器，无需体积步进，速度快且反射/折射同样可见）
    tc = nt.nodes.new("ShaderNodeTexCoord")
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (1.6, 1.6, 3.2)
    nt.links.new(tc.outputs["Generated"], mp.inputs["Vector"])

    n_low = nt.nodes.new("ShaderNodeTexNoise")
    set_in(n_low, "Scale", 1.5)
    set_in(n_low, "Detail", 3.0)
    set_in(n_low, "Roughness", 0.62)
    nt.links.new(mp.outputs["Vector"], n_low.inputs["Vector"])

    n_high = nt.nodes.new("ShaderNodeTexNoise")
    set_in(n_high, "Scale", 4.2)
    set_in(n_high, "Detail", 2.0)
    nt.links.new(mp.outputs["Vector"], n_high.inputs["Vector"])

    add_n = nt.nodes.new("ShaderNodeMath")
    add_n.operation = "MULTIPLY_ADD"
    nt.links.new(n_high.outputs["Fac"], add_n.inputs[0])
    add_n.inputs[1].default_value = 0.35
    nt.links.new(n_low.outputs["Fac"], add_n.inputs[2])

    cov_ramp = nt.nodes.new("ShaderNodeValToRGB")
    cov_ramp.color_ramp.elements[0].position = 0.38
    cov_ramp.color_ramp.elements[1].position = 0.62
    nt.links.new(add_n.outputs["Value"], cov_ramp.inputs["Fac"])

    # 地平线附近衰减云遮罩（云在海平线上方，不糊住地平线）
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(tc.outputs["Generated"], sep.inputs["Vector"])
    hz_map = nt.nodes.new("ShaderNodeMapRange")
    hz_map.inputs["From Min"].default_value = 0.0
    hz_map.inputs["From Max"].default_value = 0.12
    nt.links.new(sep.outputs["Z"], hz_map.inputs["Value"])
    cov_mul = nt.nodes.new("ShaderNodeMath")
    cov_mul.operation = "MULTIPLY"
    nt.links.new(cov_ramp.outputs["Color"], cov_mul.inputs[0])
    nt.links.new(hz_map.outputs["Result"], cov_mul.inputs[1])

    cloud_tint = nt.nodes.new("ShaderNodeMixRGB")
    cloud_tint.blend_type = "MULTIPLY"
    cloud_tint.inputs["Fac"].default_value = 1.0
    cloud_tint.inputs[2].default_value = (0.20, 0.24, 0.33, 1.0)
    nt.links.new(sky.outputs["Color"], cloud_tint.inputs[1])

    mix_sky = nt.nodes.new("ShaderNodeMixRGB")
    mix_sky.location = (-100, 0)
    nt.links.new(cov_mul.outputs["Value"], mix_sky.inputs["Fac"])
    nt.links.new(sky.outputs["Color"], mix_sky.inputs[1])
    nt.links.new(cloud_tint.outputs["Color"], mix_sky.inputs[2])

    nt.links.new(mix_sky.outputs["Color"], bg.inputs["Color"])
    bg.inputs["Strength"].default_value = 0.15

    # 低角度逆光夕阳灯
    bpy.ops.object.light_add(type="SUN", location=(0, 0, 10))
    sun = bpy.context.object
    sun.name = "Sun_Backlight"
    sun.data.energy = 6.2
    sun.data.color = (1.0, 0.68, 0.36)
    sun.data.angle = math.radians(1.4)
    return world, sky, bg, mp, sun


def build_scene(args):
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    scene = bpy.context.scene

    mat_poppy = make_poppy_mat()
    mat_yellow = make_yellow_mat()
    mat_center = make_simple_mat("Poppy_Pod", (0.08, 0.12, 0.065), rough=0.52, bump_scale=900, bump_strength=0.5)
    mat_stamen = make_simple_mat("Poppy_Stamen", (0.04, 0.022, 0.045), rough=0.5, bump_scale=1200, bump_strength=0.7)
    mat_stem = make_simple_mat("Flower_Stem", (0.06, 0.10, 0.03), rough=0.5, sss=0.2, bump_scale=700, bump_strength=0.4)
    mat_drop = make_droplet_mat()
    mat_sand = make_wet_sand_mat()
    mat_ocean = make_ocean_mat()
    mat_rock = make_rock_mat()

    wave_mover = bpy.data.objects.new("WaveMover", None)
    scene.collection.objects.link(wave_mover)
    make_terrain_mesh(mat_sand)
    make_ocean_mesh(mat_ocean)

    # 海蚀柱布局（Blender 坐标：X 横向，Y 向海方向，Z 高度），太阳方位左侧框景
    stacks_spec = [
        (-218.0, 780.0, 96.0, 21.0, 1.7),
        (-118.0, 720.0, 68.0, 16.0, 3.4),
        (95.0, 820.0, 112.0, 26.0, 5.1),
        (185.0, 900.0, 76.0, 20.0, 7.8),
        (265.0, 1050.0, 62.0, 22.0, 9.2),
    ]
    for i, (x, y, h, r, sd) in enumerate(stacks_spec):
        make_sea_stack(f"Basalt_Stack_{i}", x, y, h, r, sd, mat_rock)

    # 黄花田（静态分块合并）
    build_yellow_field(mat_yellow, mat_stem)

    # 9 株虞美人（花茎 Empty 根部 pivot + 花头合并网格）
    poppy_heads = []
    poppy_rigs = []
    for k, spec in enumerate(POPPY_SPECS):
        bx0, bz0, stem_h, tilt_x, tilt_z, scale, seed, phi0 = spec
        base_x, base_y, base_z = bx0, bz0, sand_height(bx0, bz0)
        rig = bpy.data.objects.new(f"PoppyRig_{k}", None)
        scene.collection.objects.link(rig)
        rig.location = (base_x, base_y, base_z)

        stem = make_stem_mesh(f"PoppyStem_{k}", stem_h, mat_stem, bend=(0.0, 0.0))
        stem.parent = rig

        head_mesh = make_poppy_head_mesh(f"PoppyHead_{k}", seed, mat_poppy, mat_center, mat_stamen)
        # 将网格对象父级设为 rig，局部位置在花茎顶端，局部倾侧
        head_mesh.parent = rig
        head_mesh.location = (0.0, 0.0, stem_h)
        head_mesh.scale = (scale, scale, scale)
        # 头部朝向：GLSL tilt_x / tilt_z 映射到 Blender X/Y 倾侧
        head_mesh.rotation_euler = (math.atan(-tilt_z) * 0.85, math.atan(tilt_x) * 0.85, 0.0)
        # 花茎网格也保持自然弯曲到花头（静态网格，基部扎根）
        poppy_heads.append(head_mesh)
        poppy_rigs.append(rig)

    # 主花上的两颗水滴（先挂在世界根，逐帧用花瓣世界矩阵精确定位）
    d0 = make_droplet_mesh("HeroDroplet_D1", DROP0_RAD, mat_drop)
    d1 = make_droplet_mesh("HeroDroplet_D2", DROP1_RAD, mat_drop)

    world, sky, bg, cloud_mp, sun = build_world_and_light(scene)

    bpy.ops.object.camera_add(location=(0, -0.3, 0.2))
    cam = bpy.context.object
    cam.name = "Sony_55mm_Camera"
    scene.camera = cam
    cam.data.lens = 55.0
    cam.data.sensor_width = 36.0
    cam.data.sensor_fit = "HORIZONTAL"
    cam.data.dof.use_dof = True
    cam.data.dof.aperture_blades = 9
    cam.data.dof.aperture_fstop = 2.8
    cam.data.clip_start = 0.02
    cam.data.clip_end = 10000.0

    # Cycles 渲染与色彩管理配置
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.render.use_persistent_data = True
    scene.cycles.samples = args.samples
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.14
    scene.cycles.adaptive_min_samples = 4
    scene.cycles.use_denoising = True
    scene.cycles.denoiser = "OPENIMAGEDENOISE"
    scene.cycles.denoising_input_passes = "RGB_ALBEDO_NORMAL"
    scene.cycles.denoising_prefilter = "FAST"
    scene.cycles.denoising_quality = "BALANCED"
    try:
        scene.cycles.denoising_use_gpu = True
    except Exception:
        pass
    scene.cycles.max_bounces = 4
    scene.cycles.diffuse_bounces = 1
    scene.cycles.glossy_bounces = 2
    scene.cycles.transmission_bounces = 6
    scene.cycles.transparent_max_bounces = 6
    scene.cycles.volume_bounces = 0
    scene.cycles.caustics_reflective = False
    scene.cycles.caustics_refractive = False
    scene.cycles.blur_glossy = 0.5
    scene.cycles.sample_clamp_indirect = 8.0
    scene.cycles.filter_width = 1.5

    scene.render.resolution_x = args.width
    scene.render.resolution_y = args.height
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.image_settings.color_depth = "16"
    scene.render.film_transparent = False
    scene.render.fps = FPS

    scene.view_settings.view_transform = "AgX"
    for lk in ("AgX - Medium High Contrast", "Medium High Contrast", "AgX - Base Contrast"):
        try:
            scene.view_settings.look = lk
            break
        except Exception:
            continue
    scene.view_settings.exposure = 0.0
    scene.view_settings.gamma = 1.0

    return {
        "scene": scene, "cam": cam, "sun": sun, "world": world, "bg": bg,
        "sky": sky,
        "poppy_heads": poppy_heads, "poppy_rigs": poppy_rigs,
        "d0": d0, "d1": d1,
        "mat_poppy": mat_poppy, "mat_yellow": mat_yellow, "mat_ocean": mat_ocean,
        "local_d0": droplet_local_attach(POPPY_SPECS[0], D1_ATTACH),
        "local_d1": droplet_local_attach(POPPY_SPECS[0], D2_ATTACH),
        "wave_mover": wave_mover,
    }


def update_frame(ctx_b, tl: Timeline, frame: int):
    scene = ctx_b["scene"]
    st = tl.evaluate(frame)
    t = st.t

    # 1. 花茎基部风摆（绕根部 Empty 旋转，花头随动；茎基部保持扎根）
    for k, rig in enumerate(ctx_b["poppy_rigs"]):
        spec = POPPY_SPECS[k]
        seed = spec[6]
        sway_a = 0.035 + 0.075 * min(gust_at(t), 2.0)
        ph = seed * 1.37
        rx = sway_a * (0.6 * math.sin(1.7 * t + ph) + 0.4 * math.sin(3.1 * t + 2 * ph))
        ry = sway_a * (0.6 * math.cos(1.3 * t + ph) + 0.4 * math.sin(2.7 * t))
        rig.rotation_euler = (rx, ry, 0.0)
    bpy.context.view_layer.update()

    # 2. 水滴世界位置 = 花瓣局部挂点随花头矩阵变换 + 世界重力下垂/摆动 + 坠落偏移
    head0 = ctx_b["poppy_heads"][0]
    head_m = head0.matrix_world.copy()
    sc0 = POPPY_SPECS[0][5]
    # 挂点局部坐标需乘 scale 已含在 head_mesh.scale 中，matrix_world 已带 scale
    att0_w = head_m @ ctx_b["local_d0"]
    att1_w = head_m @ ctx_b["local_d1"]

    swing_x = (0.00035 * math.sin(3.1 * t) + 0.00022 * math.sin(7.3 * t + 1.1)) * (0.5 + st.wind_amp + 1.8 * st.gust)
    swing_z = (0.00028 * math.cos(2.7 * t + 0.6) + 0.00018 * math.sin(6.1 * t)) * (0.5 + st.wind_amp + 1.8 * st.gust)
    # Blender 中水平面为 XY，Z 为重力向下
    d0_w = att0_w + Vector((swing_x, swing_z, -DROP0_RAD * 0.95))
    d1_w = att1_w + Vector((-swing_x * 0.7, swing_z * 0.8, -DROP1_RAD * 0.95))

    fall_t = max(0.0, t - 56.5)
    if fall_t > 0.0:
        fall_dist = 0.5 * 1.35 * fall_t * fall_t + 0.02 * fall_t
        d0_w = d0_w + Vector((0.006 * fall_t, -0.010 * fall_t, -fall_dist))
        sc_f = 1.0 if fall_t < 1.35 else max(0.0, 1.0 - (fall_t - 1.35) / 0.15)
    else:
        sc_f = 1.0

    stretch0 = 1.0 + 0.09 * min(st.gust, 2.0) * math.sin(9.3 * t) + 0.04 * math.sin(13.1 * t)
    s0 = st.drop0_scale
    stretch1 = 1.0 + 0.05 * min(st.gust, 2.0) * math.sin(11.7 * t + 2.0)

    ctx_b["d0"].matrix_world = Matrix.Translation(d0_w) @ Matrix.Diagonal((sc_f / math.sqrt(stretch0), sc_f / math.sqrt(stretch0), sc_f * stretch0, 1.0))
    ctx_b["d1"].matrix_world = Matrix.Translation(d1_w) @ Matrix.Diagonal((1.0 / math.sqrt(stretch1), 1.0 / math.sqrt(stretch1), stretch1, 1.0))

    # 3. 相机位姿（GLSL cam_pos/cam_fwd -> Blender 坐标）
    cam = ctx_b["cam"]
    cam_pos_b = g2b(st.cam_pos)
    fwd_b = g2b(st.cam_fwd).normalized()
    cam.location = cam_pos_b
    rot = fwd_b.to_track_quat("-Z", "Y")
    cam.rotation_euler = rot.to_euler()

    from src.timeline import lerp
    drop_track = d0_w if t < 62.5 else d1_w
    # 水滴对焦（经 Cycles 焦点扫描校准：像平面在球心沿光轴 -0.0085m 处）
    z_center_b = float((drop_track - cam_pos_b).dot(fwd_b))
    if 25.6 <= t <= 46.5:
        focus_dist = z_center_b - 0.0092
        if 25.6 <= t < 27.4:
            focus_dist = lerp(st.focus_dist, focus_dist, min(1.0, (t - 25.6) / 1.8))
        if 34.0 <= t < 38.6:
            focus_dist += 0.0022 * math.sin((t - 34.0) * 3.4) * (1.0 - min(1.0, max(0.0, (t - 36.5) / 2.1))) + 0.0012 * max(0.0, (38.6 - t) / 2.2)
    elif 64.0 <= t <= 80.8:
        fd_sharp = z_center_b - 0.0005
        if t < 71.8:
            from src.timeline import lerp
            focus_dist = lerp(st.focus_dist, fd_sharp, max(0.0, (t - 67.0) / 4.8))
        else:
            focus_dist = fd_sharp
    else:
        focus_dist = st.focus_dist

    focus_dist += float(os.environ.get("FD_EXTRA", "0.0"))
    cam.data.dof.focus_distance = max(0.21, focus_dist)
    cam.data.dof.aperture_fstop = st.f_number

    # 放大器：传感器裁切（镜头保持 55mm，物理光圈不变）
    mag = st.magnify
    cam.data.sensor_width = 36.0 / mag
    cam.data.shift_x = 0.0
    cam.data.shift_y = 0.0
    bpy.context.view_layer.update()

    if mag > 1.001:
        from bpy_extras.object_utils import world_to_camera_view
        for _ in range(4):
            co = world_to_camera_view(scene, cam, drop_track)
            cam.data.shift_x += (co.x - 0.5) * 0.99
            cam.data.shift_y += (co.y - 0.5) * 0.99
            bpy.context.view_layer.update()

    # 4. 仅通过相机曝光与后处理表达风暴/雨后变化（保持 World 与灯光缓存全程有效）
    sky_dark = st.sky_dark
    shaft = st.shaft
    scene.view_settings.exposure = st.ev_comp * 0.80 + 0.15 - 0.65 * sky_dark * 0.3 + 0.15 * shaft
    ctx_b["wave_mover"].location = (t * 0.35, -t * 1.45, 0.0)

    bpy.context.view_layer.update()

    # 计算水滴在最终画面的 NDC 供 OSD 对焦框精确锁定
    from bpy_extras.object_utils import world_to_camera_view
    co = world_to_camera_view(scene, cam, drop_track)
    ndc_x = float(2.0 * co.x - 1.0)
    ndc_y = float(2.0 * co.y - 1.0)
    meta = {
        "frame": frame,
        "af_ndc": [max(-0.86, min(0.86, ndc_x)), max(-0.82, min(0.82, ndc_y))],
        "focus_dist": float(cam.data.dof.focus_distance),
        "magnify": float(mag),
        "f_number": float(st.f_number),
        "iso": float(st.iso),
        "shutter": float(st.shutter_denom),
        "ev_comp": float(st.ev_comp),
        "tremor": float(st.tremor),
        "grain": float(st.grain),
        "moire": float(st.moire),
        "eyepiece": float(st.eyepiece),
        "ca": float(st.ca),
        "peaking": float(st.peaking),
        "iris": float(st.iris),
        "fade_osd": float(st.fade_osd),
        "title_alpha": float(st.title_alpha),
        "end_title_alpha": float(st.end_title_alpha),
        "rec": bool(st.rec),
        "rec_time": float(st.rec_time),
        "clip_num": int(st.clip_num),
        "af_mode": st.af_mode,
        "af_locked": bool(st.af_locked),
        "af_hunting": bool(st.af_hunting),
        "af_box_size": float(st.af_box_size * 0.85),
        "show_dist_scale": bool(st.show_dist_scale),
        "battery": int(st.battery),
        "t": float(t),
    }
    return meta


def main():
    args = parse_args()
    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    ctx_b = build_scene(args)
    if args.save_blend:
        blend_path = Path(args.save_blend)
        blend_path.parent.mkdir(parents=True, exist_ok=True)
        bpy.ops.wm.save_as_mainfile(filepath=str(blend_path))
        print(f"[bpy] saved .blend: {blend_path}", flush=True)

    tl = Timeline()
    scene = ctx_b["scene"]

    if args.frame_list:
        frames = [int(x) for x in args.frame_list.split(",") if x.strip()]
    else:
        frames = list(range(args.start, args.end))

    t0_all = time.time()
    for i, f in enumerate(frames):
        meta = update_frame(ctx_b, tl, f)
        out_path = out_dir / f"{args.tag}_{f:05d}.png"
        meta_path = out_dir / f"{args.tag}_{f:05d}.json"
        tt_sec = f / FPS
        if 27.4 <= tt_sec <= 45.5 or 71.8 <= tt_sec <= 80.8:
            smp = 10
        elif 46.0 <= tt_sec <= 64.0:
            smp = 6
        else:
            smp = 8
        scene.cycles.samples = int(os.environ.get("CYCLES_SAMPLES_OVERRIDE", str(smp)))
        scene.render.filepath = str(out_path)
        t0 = time.time()
        bpy.ops.render.render(write_still=True)
        dt = time.time() - t0
        meta["render_sec"] = dt
        meta_path.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
        print(f"[BLENDER_FRAME] {f} time={dt:.3f}s path={out_path.name}", flush=True)

    print(f"[bpy] finished {len(frames)} frames in {(time.time()-t0_all)/60:.2f} min", flush=True)


if __name__ == "__main__":
    main()
