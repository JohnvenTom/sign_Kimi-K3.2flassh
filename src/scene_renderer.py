"""3D 场景渲染器：双层 GPU 光线步进（环境层 env.frag + 植被水滴层 objects.frag）。"""
from __future__ import annotations

from pathlib import Path

import moderngl
import numpy as np

from .timeline import POPPY_SPECS

ROOT = Path(__file__).resolve().parent.parent
SHADERS = ROOT / "src" / "shaders"


def load_shader(name: str) -> str:
    return (SHADERS / name).read_text(encoding="utf-8")


def build_frag(name: str) -> str:
    return "#version 430 core\n" + load_shader("common.glsl") + "\n" + load_shader(name)


def make_fullscreen_vao(ctx: moderngl.Context, prog: moderngl.Program) -> moderngl.VertexArray:
    verts = np.array([-1.0, -1.0, 3.0, -1.0, -1.0, 3.0], dtype="f4")
    vbo = ctx.buffer(verts.tobytes())
    vao = ctx.vertex_array(prog, [(vbo, "2f", "in_pos")], None)
    vao.extra = vbo  # 保持 VBO 强引用，避免被垃圾回收
    return vao


def set_uniform(prog: moderngl.Program, name: str, value) -> None:
    try:
        u = prog[name]
    except KeyError:
        return
    u.value = value


def set_uniform_array(prog: moderngl.Program, name: str, arr: np.ndarray) -> None:
    try:
        u = prog[name]
    except KeyError:
        return
    u.write(np.ascontiguousarray(arr, dtype=np.float32).tobytes())


class SceneRenderer:
    def __init__(self, ctx: moderngl.Context, cfg: dict):
        self.ctx = ctx
        self.cfg = cfg
        self.w = int(cfg["scene_width"])
        self.h = int(cfg["scene_height"])
        self.max_blur = float(cfg["max_blur_px"])

        vs = load_shader("fullscreen.vert")
        self.p_env = ctx.program(vertex_shader=vs, fragment_shader=build_frag("env.frag"))
        self.p_obj = ctx.program(vertex_shader=vs, fragment_shader=build_frag("objects.frag"))
        self.v_env = make_fullscreen_vao(ctx, self.p_env)
        self.v_obj = make_fullscreen_vao(ctx, self.p_obj)

        self.tex_env = ctx.texture((self.w, self.h), 4, dtype="f2")
        self.tex_env.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self.fbo_env = ctx.framebuffer([self.tex_env])

        self.tex_scene = ctx.texture((self.w, self.h), 4, dtype="f2")
        self.tex_scene.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
        self.fbo_scene = ctx.framebuffer([self.tex_scene])

        ctx.disable(moderngl.DEPTH_TEST)
        ctx.disable(moderngl.BLEND)

        # 非恒定循环上界 uniform（设定一次，防止编译器循环暴力展开）
        loop_consts = {
            "uCloudSteps": 14,
            "uSandSteps": 88,
            "uWaveSteps": 6,
            "uStackSteps": 64,
            "uDdaSteps": 52,
            "uYMarchSteps": 28,
            "uPetSteps": 56,
            "uNumPops": 9,
            "uStemSegs": 4,
            "uStemSteps": 12,
            "uMaxBlurPx": self.max_blur,
            "uTanHX": 18.0 / 55.0,
            "uTanHY": 12.0 / 55.0,
        }
        for prog in (self.p_env, self.p_obj):
            for k, v in loop_consts.items():
                set_uniform(prog, k, v)
        self.p_obj["uEnvTex"].value = 0

    def _apply_common(self, p, st) -> None:
        set_uniform(p, "uRes", (float(self.w), float(self.h)))
        set_uniform(p, "uTime", st.t)
        set_uniform(p, "uMagnify", st.magnify)
        set_uniform(p, "uMagCenter", tuple(st.mag_center))
        set_uniform(p, "uFocusDist", st.focus_dist)
        set_uniform(p, "uFNumber", st.f_number)

        set_uniform(p, "uCamPos", tuple(float(v) for v in st.cam_pos))
        set_uniform(p, "uCamFwd", tuple(float(v) for v in st.cam_fwd))
        set_uniform(p, "uCamRight", tuple(float(v) for v in st.cam_right))
        set_uniform(p, "uCamUp", tuple(float(v) for v in st.cam_up))
        set_uniform(p, "uSunDir", tuple(float(v) for v in st.sun_dir))
        set_uniform(p, "uWindAmp", st.wind_amp)
        set_uniform(p, "uGust", st.gust)
        set_uniform(p, "uRain", st.rain)
        set_uniform(p, "uSkyDark", st.sky_dark)
        set_uniform(p, "uShaft", st.shaft)

    def render(self, st) -> None:
        self._apply_common(self.p_env, st)
        self.fbo_env.use()
        self.ctx.viewport = (0, 0, self.w, self.h)
        self.v_env.render(moderngl.TRIANGLES)

        p = self.p_obj
        self._apply_common(p, st)
        self.tex_env.use(0)

        pop_c = np.zeros((9, 4), dtype=np.float32)
        pop_bx = np.zeros((9, 4), dtype=np.float32)
        pop_by = np.zeros((9, 4), dtype=np.float32)
        pop_bz = np.zeros((9, 4), dtype=np.float32)
        pop_base = np.zeros((9, 4), dtype=np.float32)
        pop_param = np.zeros((9, 4), dtype=np.float32)
        for k in range(9):
            pop_c[k, :3] = st.pop_centers[k]
            pop_bx[k, :3] = st.pop_bx[k]
            pop_by[k, :3] = st.pop_by[k]
            pop_bz[k, :3] = st.pop_bz[k]
            pop_base[k, :3] = st.pop_bases[k]
            pop_param[k, 0] = st.pop_scales[k]
            pop_param[k, 1] = float(POPPY_SPECS[k][6])

        set_uniform_array(p, "uPopCenter", pop_c)
        set_uniform_array(p, "uPopBX", pop_bx)
        set_uniform_array(p, "uPopBY", pop_by)
        set_uniform_array(p, "uPopBZ", pop_bz)
        set_uniform_array(p, "uPopBase", pop_base)
        set_uniform_array(p, "uPopParam", pop_param)

        set_uniform(p, "uDrop0Pos", (float(st.drop0_pos[0]), float(st.drop0_pos[1]), float(st.drop0_pos[2]), float(st.drop0_rad)))
        set_uniform(p, "uDrop1Pos", (float(st.drop1_pos[0]), float(st.drop1_pos[1]), float(st.drop1_pos[2]), float(st.drop1_rad)))
        set_uniform(p, "uDrop0Scale", tuple(float(v) for v in st.drop0_scale))
        set_uniform(p, "uDrop1Scale", tuple(float(v) for v in st.drop1_scale))
        set_uniform(p, "uDrop0Zc", st.drop0_zcenter)
        set_uniform(p, "uDrop1Zc", st.drop1_zcenter)
        set_uniform(p, "uDrop0BFD", st.drop0_bfd)
        set_uniform(p, "uDrop1BFD", st.drop1_bfd)

        self.fbo_scene.use()
        self.ctx.viewport = (0, 0, self.w, self.h)
        self.v_obj.render(moderngl.TRIANGLES)

        self.tex_scene.build_mipmaps()
        self.ctx.finish()
