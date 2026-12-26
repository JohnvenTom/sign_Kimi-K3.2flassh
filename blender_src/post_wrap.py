"""把 Blender Cycles 渲染帧封装进统一的 Sony EVF 外壳与手机翻拍物理层（GPU ModernGL）。"""
from __future__ import annotations

import sys
import types
from pathlib import Path

import cv2
import moderngl
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.timeline import Timeline
from src.scene_renderer import load_shader, make_fullscreen_vao, set_uniform
from src.ui_link import EVFOverlay

OW, OH = 1280, 720
PIC_RECT_720 = (165, 93, 949, 534)
GLASS_C = (640.0, 360.0)
GLASS_H = (474.67, 337.33)
RUBBER_H = (524.0, 365.33)


class BlenderEVFWrapper:
    def __init__(self, ctx: moderngl.Context, rw: int = 800, rh: int = 450):
        self.ctx = ctx
        self.rw = rw
        self.rh = rh

        def prog(f):
            return ctx.program(vertex_shader=load_shader("fullscreen.vert"),
                               fragment_shader=load_shader(f))

        self.p_bloom = prog("bloom.frag")
        self.v_bloom = make_fullscreen_vao(ctx, self.p_bloom)
        self.p_comp = prog("compose_blender.frag")
        self.v_comp = make_fullscreen_vao(ctx, self.p_comp)
        self.p_phone = prog("phone.frag")
        self.v_phone = make_fullscreen_vao(ctx, self.p_phone)

        self.tex_img = ctx.texture((rw, rh), 4, dtype="f2")
        self.tex_img.filter = (moderngl.LINEAR, moderngl.LINEAR)

        self.bloom_texs, self.bloom_fbos, self.bloom_sizes = [], [], []
        bw, bh = rw, rh
        for i in range(5):
            bw, bh = max(1, bw // 2), max(1, bh // 2)
            t = ctx.texture((bw, bh), 4, dtype="f2")
            t.filter = (moderngl.LINEAR, moderngl.LINEAR)
            self.bloom_texs.append(t)
            self.bloom_fbos.append(ctx.framebuffer([t]))
            self.bloom_sizes.append((bw, bh))

        self.tex_osd = ctx.texture((OW, OH), 4, dtype="f1")
        self.tex_osd.filter = (moderngl.LINEAR, moderngl.LINEAR)

        self.tex_screen = ctx.texture((OW, OH), 4, dtype="f1")
        self.tex_screen.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self.fbo_screen = ctx.framebuffer([self.tex_screen])

        self.tex_final = ctx.texture((OW, OH), 4, dtype="f1")
        self.tex_final.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self.fbo_final = ctx.framebuffer([self.tex_final])

        self.ui = EVFOverlay(1920, 1080)
        self.tl = Timeline()
        ctx.disable(moderngl.DEPTH_TEST)
        ctx.disable(moderngl.BLEND)

    def wrap(self, png_path: str | Path, meta: dict, hist=None):
        im = cv2.imread(str(png_path), cv2.IMREAD_UNCHANGED)
        if im is None:
            raise FileNotFoundError(f"Cannot read Blender render: {png_path}")
        if im.dtype == np.uint16:
            disp = im.astype(np.float32) / 65535.0
        else:
            disp = im.astype(np.float32) / 255.0
        rgb = disp[:, :, ::-1] if disp.shape[2] >= 3 else np.repeat(disp[:, :, None], 3, axis=2)
        lin = np.power(np.clip(rgb, 0.0, 1.0), 2.2).astype(np.float32)
        # 上传为 GL 底行优先，GL 顶部对应图像顶部
        rgba = np.ones((self.rh, self.rw, 4), dtype=np.float32)
        rgba[:, :, :3] = lin
        self.tex_img.write(np.ascontiguousarray(rgba[::-1]).astype(np.float16).tobytes())

        # Bloom 金字塔（线性光软阈值）
        bp = self.p_bloom
        bp["uSrc"].value = 0
        src = self.tex_img
        for i in range(5):
            src.use(0)
            bw, bh = self.bloom_sizes[i]
            set_uniform(bp, "uTexel", (1.0 / src.width, 1.0 / src.height))
            set_uniform(bp, "uThreshold", 0.62 if i == 0 else -1.0)
            self.bloom_fbos[i].use()
            self.ctx.viewport = (0, 0, bw, bh)
            self.v_bloom.render(moderngl.TRIANGLES)
            src = self.bloom_texs[i]

        # OSD（在 1080p 画布绘制后 Lanczos 超采样到 720p，文字平滑锐利）
        base = self.tl.evaluate(int(meta["frame"]))
        st = types.SimpleNamespace(**base.__dict__)
        st.t = float(meta["t"])
        st.focus_dist = float(meta["focus_dist"])
        st.f_number = float(meta["f_number"])
        st.iso = float(meta["iso"])
        st.shutter_denom = float(meta["shutter"])
        st.ev_comp = float(meta["ev_comp"])
        st.magnify = float(meta["magnify"])
        st.tremor = float(meta["tremor"])
        st.grain = float(meta["grain"])
        st.moire = float(meta["moire"])
        st.eyepiece = float(meta["eyepiece"])
        st.ca = float(meta["ca"])
        st.peaking = float(meta["peaking"])
        st.iris = float(meta["iris"])
        st.fade_osd = float(meta["fade_osd"])
        st.title_alpha = float(meta["title_alpha"])
        st.end_title_alpha = float(meta["end_title_alpha"])
        st.rec = bool(meta["rec"])
        st.rec_time = float(meta["rec_time"])
        st.clip_num = int(meta["clip_num"])
        st.af_mode = str(meta["af_mode"])
        st.af_locked = bool(meta["af_locked"])
        st.af_hunting = bool(meta["af_hunting"])
        st.af_box = (float(meta["af_ndc"][0]), float(meta["af_ndc"][1]))
        st.af_box_size = float(meta["af_box_size"])
        st.show_dist_scale = bool(meta["show_dist_scale"])
        st.battery = int(meta["battery"])

        osd_full = self.ui.draw(st, hist)
        osd_720 = osd_full.resize((OW, OH), Image.Resampling.LANCZOS)
        self.tex_osd.write(osd_720.tobytes())

        # 合成屏幕帧
        pc = self.p_comp
        self.tex_img.use(0)
        self.tex_osd.use(1)
        for i in range(5):
            self.bloom_texs[i].use(2 + i)
        pc["uImg"].value = 0
        pc["uOsd"].value = 1
        for i in range(5):
            pc[f"uBloom{i}"].value = 2 + i
        set_uniform(pc, "uOutRes", (float(OW), float(OH)))
        set_uniform(pc, "uPicRect", tuple(float(v) for v in PIC_RECT_720))
        set_uniform(pc, "uGlassCenter", GLASS_C)
        set_uniform(pc, "uGlassHalf", GLASS_H)
        set_uniform(pc, "uBloomStrength", 0.28)
        set_uniform(pc, "uIris", st.iris)
        set_uniform(pc, "uPeaking", st.peaking)
        set_uniform(pc, "uContrast", 1.0)
        self.fbo_screen.use()
        self.ctx.viewport = (0, 0, OW, OH)
        self.v_comp.render(moderngl.TRIANGLES)

        # 手机目镜物理层
        pp = self.p_phone
        self.tex_screen.use(0)
        pp["uScreen"].value = 0
        set_uniform(pp, "uOutRes", (float(OW), float(OH)))
        set_uniform(pp, "uTime", st.t)
        set_uniform(pp, "uFrame", int(meta["frame"]))
        set_uniform(pp, "uTremor", st.tremor)
        set_uniform(pp, "uGrain", st.grain)
        set_uniform(pp, "uMoire", st.moire)
        set_uniform(pp, "uEyepiece", st.eyepiece)
        set_uniform(pp, "uCA", st.ca)
        set_uniform(pp, "uFadeOsdBlack", 0.0)
        set_uniform(pp, "uGlassCenter", GLASS_C)
        set_uniform(pp, "uGlassHalf", GLASS_H)
        set_uniform(pp, "uRubberHalf", RUBBER_H)
        self.fbo_final.use()
        self.ctx.viewport = (0, 0, OW, OH)
        self.v_phone.render(moderngl.TRIANGLES)

        raw = self.fbo_final.read(components=4, alignment=1, dtype="f1")
        arr = np.frombuffer(raw, dtype=np.uint8).reshape(OH, OW, 4)[:, :, :3]
        out = np.ascontiguousarray(arr[::-1])
        new_hist = self.ui.compute_histogram(out)
        return out, new_hist
