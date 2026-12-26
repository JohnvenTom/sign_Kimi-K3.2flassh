"""物理后处理管线：薄透镜光学散景 -> 自然 Bloom -> 影调映射/OSD/虹膜 -> 手机翻拍目镜物理层。"""
from __future__ import annotations

import moderngl
import numpy as np
from PIL import Image

from .scene_renderer import load_shader, make_fullscreen_vao, set_uniform

PIC_RECT = (248, 139, 1424, 801)  # x0, y0, w, h（左上角像素坐标）


class PhysicalPostPipeline:
    def __init__(self, ctx: moderngl.Context, cfg: dict):
        self.ctx = ctx
        self.cfg = cfg
        self.sw = int(cfg["scene_width"])
        self.sh = int(cfg["scene_height"])
        self.ow = int(cfg["output_width"])
        self.oh = int(cfg["output_height"])

        def prog(frag_name):
            return ctx.program(vertex_shader=load_shader("fullscreen.vert"),
                               fragment_shader=load_shader(frag_name))

        self.p_coc = prog("coc_dilate.frag")
        self.v_coc = make_fullscreen_vao(ctx, self.p_coc)
        self.p_bokeh = prog("bokeh.frag")
        self.v_bokeh = make_fullscreen_vao(ctx, self.p_bokeh)
        self.p_bloom = prog("bloom.frag")
        self.v_bloom = make_fullscreen_vao(ctx, self.p_bloom)
        self.p_screen = prog("screen.frag")
        self.v_screen = make_fullscreen_vao(ctx, self.p_screen)
        self.p_phone = prog("phone.frag")
        self.v_phone = make_fullscreen_vao(ctx, self.p_phone)

        cw, ch = self.sw // 4, self.sh // 4
        self.tex_coc_a = ctx.texture((cw, ch), 4, dtype="f2")
        self.tex_coc_b = ctx.texture((cw, ch), 4, dtype="f2")
        for t in (self.tex_coc_a, self.tex_coc_b):
            t.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self.fbo_coc_a = ctx.framebuffer([self.tex_coc_a])
        self.fbo_coc_b = ctx.framebuffer([self.tex_coc_b])

        self.tex_dof = ctx.texture((self.sw, self.sh), 4, dtype="f2")
        self.tex_dof.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self.fbo_dof = ctx.framebuffer([self.tex_dof])

        self.bloom_texs = []
        self.bloom_fbos = []
        self.bloom_sizes = []
        bw, bh = self.sw, self.sh
        for i in range(5):
            bw, bh = max(1, bw // 2), max(1, bh // 2)
            t = ctx.texture((bw, bh), 4, dtype="f2")
            t.filter = (moderngl.LINEAR, moderngl.LINEAR)
            self.bloom_texs.append(t)
            self.bloom_fbos.append(ctx.framebuffer([t]))
            self.bloom_sizes.append((bw, bh))

        # dtype='f1' 对应标准归一化 GL_RGBA8（'u1' 在 ModernGL 中是整型 RGBA8UI）
        self.tex_osd = ctx.texture((self.ow, self.oh), 4, dtype="f1")
        self.tex_osd.filter = (moderngl.LINEAR, moderngl.LINEAR)

        self.tex_screen = ctx.texture((self.ow, self.oh), 4, dtype="f1")
        self.tex_screen.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self.fbo_screen = ctx.framebuffer([self.tex_screen])

        self.tex_final = ctx.texture((self.ow, self.oh), 4, dtype="f1")
        self.tex_final.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self.fbo_final = ctx.framebuffer([self.tex_final])

        self.ctx.disable(moderngl.DEPTH_TEST)
        self.ctx.disable(moderngl.BLEND)

    def render(self, st, scene_tex, osd_img: Image.Image) -> np.ndarray:
        """scene_tex: RGBA16F（rgb=HDR 辐射亮度，a=有效对焦深度 z_dof）；返回顶行在前的 RGB uint8 数组。"""
        ctx = self.ctx
        ctx.disable(moderngl.BLEND)

        # 1. CoC 局部最大值膨胀
        p = self.p_coc
        scene_tex.use(0)
        p["uScene"].value = 0
        set_uniform(p, "uSceneTexel", (1.0 / self.sw, 1.0 / self.sh))
        set_uniform(p, "uPxScale", self.sw / 0.036)
        set_uniform(p, "uMaxBlur", float(self.cfg["max_blur_px"]))
        set_uniform(p, "uFocusDist", st.focus_dist)
        set_uniform(p, "uFNumber", st.f_number)
        set_uniform(p, "uMagnify", st.magnify)
        set_uniform(p, "uFirst", 1)
        self.fbo_coc_a.use()
        ctx.viewport = (0, 0, self.sw // 4, self.sh // 4)
        self.v_coc.render(moderngl.TRIANGLES)

        self.tex_coc_a.use(0)
        set_uniform(p, "uFirst", 0)
        self.fbo_coc_b.use()
        self.v_coc.render(moderngl.TRIANGLES)

        # 2. 薄透镜光学散景
        pb = self.p_bokeh
        scene_tex.use(0)
        self.tex_coc_b.use(1)
        pb["uScene"].value = 0
        pb["uCocDil"].value = 1
        set_uniform(pb, "uRes", (float(self.sw), float(self.sh)))
        set_uniform(pb, "uMaxBlur", float(self.cfg["max_blur_px"]))
        set_uniform(pb, "uFNumber", st.f_number)
        set_uniform(pb, "uFocusDist", st.focus_dist)
        set_uniform(pb, "uMagnify", st.magnify)
        set_uniform(pb, "uMaxTaps", int(self.cfg["bokeh_taps_max"]))
        self.fbo_dof.use()
        ctx.viewport = (0, 0, self.sw, self.sh)
        self.v_bokeh.render(moderngl.TRIANGLES)

        # 3. Bloom 光晕金字塔
        bp = self.p_bloom
        bp["uSrc"].value = 0
        src_tex = self.tex_dof
        for i in range(5):
            src_tex.use(0)
            bw, bh = self.bloom_sizes[i]
            set_uniform(bp, "uTexel", (1.0 / src_tex.width, 1.0 / src_tex.height))
            set_uniform(bp, "uThreshold", 1.15 if i == 0 else -1.0)
            self.bloom_fbos[i].use()
            ctx.viewport = (0, 0, bw, bh)
            self.v_bloom.render(moderngl.TRIANGLES)
            src_tex = self.bloom_texs[i]

        # 4. 影调 + OSD + 峰值对焦 + 光圈虹膜 -> EVF 屏幕纹理
        self.tex_osd.write(osd_img.tobytes())
        sp = self.p_screen
        self.tex_dof.use(0)
        scene_tex.use(1)
        self.tex_osd.use(2)
        for i in range(5):
            self.bloom_texs[i].use(3 + i)
        sp["uDof"].value = 0
        sp["uMeta"].value = 1
        sp["uOsd"].value = 2
        for i in range(5):
            sp[f"uBloom{i}"].value = 3 + i
        set_uniform(sp, "uOutRes", (float(self.ow), float(self.oh)))
        set_uniform(sp, "uSceneRes", (float(self.sw), float(self.sh)))
        set_uniform(sp, "uPicRect", tuple(float(v) for v in PIC_RECT))
        set_uniform(sp, "uEV", st.ev_comp)
        set_uniform(sp, "uBaseExposure", float(self.cfg.get("base_exposure", 0.95)))
        set_uniform(sp, "uBloomStrength", float(self.cfg.get("bloom_strength", 0.40)))
        set_uniform(sp, "uPeaking", st.peaking)
        set_uniform(sp, "uIris", st.iris)
        set_uniform(sp, "uTime", st.t)
        set_uniform(sp, "uFocusDist", st.focus_dist)
        set_uniform(sp, "uFNumber", st.f_number)
        set_uniform(sp, "uMagnify", st.magnify)
        self.fbo_screen.use()
        ctx.viewport = (0, 0, self.ow, self.oh)
        self.v_screen.render(moderngl.TRIANGLES)

        # 5. 手机翻拍目镜物理层（tremor / moire / eyepiece / CA / grain）
        pp = self.p_phone
        self.tex_screen.use(0)
        pp["uScreen"].value = 0
        set_uniform(pp, "uOutRes", (float(self.ow), float(self.oh)))
        set_uniform(pp, "uTime", st.t)
        set_uniform(pp, "uFrame", st.frame)
        set_uniform(pp, "uTremor", st.tremor)
        set_uniform(pp, "uGrain", st.grain)
        set_uniform(pp, "uMoire", st.moire)
        set_uniform(pp, "uEyepiece", st.eyepiece)
        set_uniform(pp, "uCA", st.ca)
        set_uniform(pp, "uFadeOsdBlack", 0.0)
        set_uniform(pp, "uGlassCenter", (960.0, 540.0))
        set_uniform(pp, "uGlassHalf", (712.0, 506.0))
        set_uniform(pp, "uRubberHalf", (786.0, 548.0))
        self.fbo_final.use()
        ctx.viewport = (0, 0, self.ow, self.oh)
        self.v_phone.render(moderngl.TRIANGLES)

        raw = self.fbo_final.read(components=4, alignment=1, dtype="f1")
        arr = np.frombuffer(raw, dtype=np.uint8).reshape(self.oh, self.ow, 4)[:, :, :3]
        return np.ascontiguousarray(arr[::-1])
