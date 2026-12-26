"""时间轴调度器：分镜、镜头运动、光学参数、天气与 OSD 联动的唯一数据源。"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

FPS = 24
DURATION = 90.0
TOTAL_FRAMES = 2160

SEA_Y = -1.60
FOCAL_M = 0.055
SENSOR_W = 0.036
SENSOR_H = 0.024
TAN_HALF_FOV_X = (SENSOR_W * 500.0) / 55.0
TAN_HALF_FOV_Y = (SENSOR_H * 500.0) / 55.0

WATER_IOR = 1.333
DROP0_RAD = 0.0046
DROP1_RAD = 0.0038
# 球透镜后焦面距球心 EFL = n*R/(2(n-1)) ≈ 2R
DROP0_BFD = DROP0_RAD * (WATER_IOR / (2.0 * (WATER_IOR - 1.0)))  # ≈ 0.0092m
DROP1_BFD = DROP1_RAD * (WATER_IOR / (2.0 * (WATER_IOR - 1.0)))  # ≈ 0.0066m

PETAL_PHIS = [-0.62 + k * (2.0 * math.pi / 5.0) for k in range(5)]
PETAL_HALF_ANGLE = 0.96
HERO_SEED = 1.37
HERO_BASE_UP = np.array([0.07, 1.0, -0.64], dtype=np.float64)

# (base_x, base_z, stem_h, tilt_x, tilt_z, scale, seed, phi_offset)
POPPY_SPECS = [
    (0.00, 0.00, 0.145, 0.06, -0.44, 1.00, HERO_SEED, -0.62),       # 0: 主花（带两颗水滴）
    (-0.23, 0.22, 0.21, -0.18, -0.42, 0.94, 2.91, 0.35),           # 1: 左中景橙色花
    (0.27, 0.48, 0.23, 0.22, -0.38, 1.04, 4.12, -0.2),             # 2: 右中景橙色花
    (-0.42, 1.35, 0.25, -0.25, -0.35, 1.08, 5.77, 0.9),            # 3: 中景橙色花丛
    (0.44, 1.85, 0.26, 0.30, -0.30, 1.02, 7.03, -0.7),             # 4: 右侧橙色花
    (-0.12, 2.45, 0.24, -0.12, -0.48, 0.96, 8.41, 1.4),            # 5: 水滴后方橙色花（参与折射）
    (0.24, 3.10, 0.27, 0.18, -0.44, 1.05, 9.68, -1.1),             # 6: 水滴后方橙色花
    (-1.05, 2.20, 0.28, -0.32, -0.36, 1.12, 11.2, 0.5),            # 7: 左花田中的橙色点缀
    (-0.31, -0.21, 0.16, -0.35, -0.52, 1.12, 12.7, 0.15),          # 8: 镜头左前景虚化成色块的花
]

# 水滴挂点：(petal_idx, a_rel, r_frac)，固定于花瓣局部坐标，随花瓣刚性摆动
D1_ATTACH = (0, -0.15, 0.985)
D2_ATTACH = (4, -0.44, 0.985)


def clamp(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, x))


def smoothstep(a: float, b: float, x: float) -> float:
    if a == b:
        return 1.0 if x >= b else 0.0
    t = clamp((x - a) / (b - a))
    return t * t * (3.0 - 2.0 * t)


def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def _pchip_slopes(xs, ys):
    n = len(xs)
    h = [xs[i + 1] - xs[i] for i in range(n - 1)]
    d = [(ys[i + 1] - ys[i]) / h[i] for i in range(n - 1)]
    m = [0.0] * n
    m[0] = d[0]
    m[-1] = d[-1]
    for k in range(1, n - 1):
        if d[k - 1] * d[k] <= 0.0:
            m[k] = 0.0
        else:
            w1 = 2.0 * h[k] + h[k - 1]
            w2 = h[k] + 2.0 * h[k - 1]
            m[k] = (w1 + w2) / (w1 / d[k - 1] + w2 / d[k])
    return m


class Curve:
    def __init__(self, keys):
        self.xs = [float(k[0]) for k in keys]
        self.ys = [float(k[1]) for k in keys]
        self.ms = _pchip_slopes(self.xs, self.ys)

    def __call__(self, t: float) -> float:
        xs, ys, ms = self.xs, self.ys, self.ms
        if t <= xs[0]:
            return ys[0]
        if t >= xs[-1]:
            return ys[-1]
        lo, hi = 0, len(xs) - 1
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if xs[mid] <= t:
                lo = mid
            else:
                hi = mid
        h = xs[hi] - xs[lo]
        s = (t - xs[lo]) / h
        h00 = 2 * s ** 3 - 3 * s ** 2 + 1
        h10 = s ** 3 - 2 * s ** 2 + s
        h01 = -2 * s ** 3 + 3 * s ** 2
        h11 = s ** 3 - s ** 2
        return h00 * ys[lo] + h10 * h * ms[lo] + h01 * ys[hi] + h11 * h * ms[hi]


def sand_height(x: float, z: float) -> float:
    slope = -0.043 * max(0.0, z - 7.0)
    dune = 0.055 * math.sin(x * 0.31 + 0.4) * math.cos(z * 0.23 - 0.2)
    return slope + dune


def petal_sheet_y(r: float, a_rel: float, seed: float) -> float:
    u = r / 0.0285
    cup = 0.0102 * u * u + 0.0030 * (u ** 4)
    crinkle = (0.00120 * (u ** 1.2) * math.sin(23.0 * a_rel + seed)
               + 0.00058 * u * math.sin(41.0 * a_rel - 1.7 * seed)
               + 0.00030 * u * math.sin(9.0 * a_rel + 2.0 * seed))
    return cup + crinkle


def petal_rim_r(a_rel: float, seed: float, a_max: float = PETAL_HALF_ANGLE) -> float:
    edge = max(0.0, 1.0 - (a_rel / a_max) ** 2)
    r_scale = 0.94 + 0.10 * math.sin(seed * 7.13)
    base = 0.0285 * r_scale * (0.62 + 0.38 * (edge ** 0.30))
    lobes = 0.00065 * math.sin(a_rel * 13.0 + seed) + 0.00035 * math.sin(a_rel * 29.0 - seed)
    serr = 0.00030 * (0.5 + 0.5 * math.sin(a_rel * 97.0 + seed * 3.1))
    return base + lobes * edge - serr * (0.4 + 0.6 * edge)


def ortho_basis(up):
    up = np.asarray(up, dtype=np.float64)
    up = up / np.linalg.norm(up)
    ref = np.array([0.0, 0.0, 1.0])
    if abs(np.dot(up, ref)) > 0.95:
        ref = np.array([1.0, 0.0, 0.0])
    bx = np.cross(up, ref)
    bx = bx / np.linalg.norm(bx)
    bz = np.cross(bx, up)
    bz = bz / np.linalg.norm(bz)
    return bx, up, bz


def droplet_attach_local(spec, attach_tuple):
    _, _, _, _, _, _, seed, _ = spec
    petal_idx, a_rel, r_frac = attach_tuple
    seed_p = seed + petal_idx * 1.71
    r = petal_rim_r(a_rel, seed_p) * r_frac
    y = petal_sheet_y(r, a_rel, seed_p) - 0.00020
    phi = PETAL_PHIS[petal_idx] + a_rel
    return np.array([r * math.cos(phi), y, r * math.sin(phi)], dtype=np.float64), seed_p


D1_LOC, _ = droplet_attach_local(POPPY_SPECS[0], D1_ATTACH)
D2_LOC, _ = droplet_attach_local(POPPY_SPECS[0], D2_ATTACH)


def gust_at(t: float) -> float:
    base = Curve([
        (0.0, 0.18), (8.0, 0.24), (20.0, 0.20), (34.0, 0.14), (44.0, 0.28),
        (48.0, 0.85), (51.0, 1.35), (54.0, 1.0), (56.5, 1.65), (59.0, 1.45),
        (62.0, 0.95), (65.0, 0.42), (70.0, 0.18), (80.0, 0.12), (90.0, 0.08),
    ])(t)
    pulse = 0.25 * math.sin(t * 1.9) * math.sin(t * 0.73 + 1.2)
    return max(0.05, base + pulse * (0.4 + base))


GUST_CURVE = gust_at
RAIN_CURVE = Curve([
    (0.0, 0.0), (43.0, 0.0), (46.0, 0.35), (50.0, 0.85), (55.0, 1.0),
    (60.0, 0.95), (63.0, 0.45), (66.0, 0.0), (90.0, 0.0),
])


def poppy_transform(spec, t: float, wind_amp: float, gust: float):
    bx0, bz0, stem_h, tilt_x, tilt_z, scale, seed, phi0 = spec
    ph = seed * 1.37
    sway_amp = 0.0045 + 0.0075 * min(gust, 2.0)
    sx = sway_amp * (0.65 * math.sin(1.7 * t + ph) + 0.35 * math.sin(3.1 * t + 2.0 * ph))
    sz = sway_amp * (0.6 * math.cos(1.3 * t + ph) + 0.4 * math.sin(4.3 * t + ph) * min(1.0, gust))
    base_y = sand_height(bx0, bz0)
    # stem_h 已对应主花花心高度；花头中心随弯曲偏移
    hx = bx0 + sx + 0.012 * scale * math.sin(ph)
    hz = bz0 + sz + 0.008 * scale * math.cos(ph)
    hy = base_y + stem_h
    center = np.array([hx, hy, hz], dtype=np.float64)
    up = np.array([tilt_x + sx * 5.0, 1.0, tilt_z + sz * 5.0], dtype=np.float64)
    up /= np.linalg.norm(up)
    ref = np.array([0.0, 0.0, 1.0])
    bx = np.cross(up, ref)
    bx /= np.linalg.norm(bx)
    bz = np.cross(bx, up)
    # 绕花轴自转 phi0 偏移（主花 phi0=-0.62 需映射到 PETAL_PHIS 的基准 -0.62）
    rot = phi0 - (-0.62)
    c, s = math.cos(rot), math.sin(rot)
    bx_r = c * bx + s * bz
    bz_r = -s * bx + c * bz
    return center, scale, bx_r, up, bz_r, base_y


CAM_POS_KEYS = [
    (0.0, (-0.30, 0.38, -1.42)),
    (5.0, (-0.28, 0.37, -1.36)),
    (12.0, (-0.20, 0.30, -0.92)),
    (19.0, (-0.11, 0.235, -0.64)),
    (23.0, (-0.06, 0.205, -0.52)),
    (24.2, (0.006, 0.181, -0.332)),
    (30.0, (0.009, 0.178, -0.329)),
    (44.0, (0.011, 0.179, -0.326)),
    (48.0, (0.008, 0.180, -0.329)),
    (53.0, (-0.012, 0.192, -0.365)),
    (56.4, (-0.025, 0.204, -0.39)),
    (60.5, (-0.045, 0.232, -0.46)),
    (63.5, (-0.045, 0.196, -0.375)),
    (66.5, (-0.046, 0.177, -0.345)),
    (80.0, (-0.045, 0.176, -0.345)),
    (90.0, (-0.040, 0.181, -0.350)),
]

FNUMBER_KEYS = [
    (0.0, 5.6), (5.6, 5.6), (8.8, 2.8), (44.0, 2.8), (49.0, 2.8),
    (53.0, 4.0), (62.0, 4.0), (66.0, 2.8), (85.4, 2.8), (87.4, 16.0), (90.0, 16.0),
]

ISO_KEYS = [
    (0.0, 200.0), (10.0, 200.0), (15.0, 320.0), (24.0, 320.0), (28.0, 400.0),
    (44.0, 400.0), (48.5, 800.0), (51.5, 1600.0), (55.0, 3200.0), (61.0, 3200.0),
    (65.5, 800.0), (69.0, 100.0), (84.0, 100.0), (87.5, 100.0), (90.0, 100.0),
]

SHUTTER_KEYS = [
    (0.0, 50.0), (45.0, 50.0), (48.0, 120.0), (52.0, 250.0), (62.0, 250.0),
    (65.0, 50.0), (90.0, 50.0),
]

MAGNIFY_KEYS = [
    (0.0, 1.0), (28.4, 1.0), (29.3, 5.9), (31.8, 5.9), (32.9, 11.7),
    (50.6, 11.7), (51.5, 5.9), (53.8, 5.9), (54.8, 1.0), (73.8, 1.0),
    (75.2, 5.9), (79.6, 5.9), (80.6, 1.0), (90.0, 1.0),
]

EV_KEYS = [
    (0.0, 0.0), (44.0, 0.0), (49.0, -0.9), (53.0, -0.5), (58.8, 0.4),
    (60.2, 1.25), (62.5, 0.45), (66.0, 0.1), (78.0, 0.1), (84.0, 0.0),
    (86.5, -0.6), (88.5, -1.5), (90.0, -1.5),
]

SKY_DARK_KEYS = [
    (0.0, 0.18), (40.0, 0.15), (47.0, 0.78), (58.0, 0.88), (64.0, 0.55),
    (70.0, 0.16), (90.0, 0.10),
]

SHAFT_KEYS = [
    (0.0, 0.35), (42.0, 0.30), (49.0, 0.0), (62.0, 0.0), (68.0, 0.85),
    (75.0, 1.0), (90.0, 1.05),
]

TREMOR_KEYS = [
    (0.0, 0.30), (24.0, 0.24), (32.0, 0.18), (44.0, 0.20), (48.5, 1.15),
    (52.0, 1.75), (56.5, 2.05), (60.5, 2.2), (63.5, 0.85), (66.5, 0.24),
    (70.0, 0.14), (80.0, 0.12), (88.0, 0.10), (90.0, 0.10),
]


@dataclass
class FrameState:
    frame: int
    t: float
    cam_pos: np.ndarray
    cam_fwd: np.ndarray
    cam_right: np.ndarray
    cam_up: np.ndarray
    focus_dist: float
    f_number: float
    iso: float
    iso_auto: bool
    shutter_denom: float
    ev_comp: float
    magnify: float
    mag_center: tuple
    tremor: float
    grain: float
    moire: float
    eyepiece: float
    ca: float
    peaking: float
    iris: float
    fade_osd: float
    title_alpha: float
    end_title_alpha: float
    rec: bool
    rec_time: float
    clip_num: int
    af_mode: str
    af_box: tuple
    af_locked: bool
    af_hunting: bool
    af_box_size: float
    show_dist_scale: bool
    pop_centers: np.ndarray
    pop_scales: np.ndarray
    pop_bx: np.ndarray
    pop_by: np.ndarray
    pop_bz: np.ndarray
    pop_bases: np.ndarray
    drop0_pos: np.ndarray
    drop1_pos: np.ndarray
    drop0_rad: float
    drop1_rad: float
    drop0_scale: tuple
    drop1_scale: tuple
    drop0_bfd: float
    drop1_bfd: float
    drop0_zcenter: float
    drop1_zcenter: float
    wind_amp: float
    gust: float
    rain: float
    sky_dark: float
    shaft: float
    sun_dir: np.ndarray
    battery: int


class Timeline:
    def __init__(self):
        self.fnum = Curve(FNUMBER_KEYS)
        self.iso = Curve(ISO_KEYS)
        self.shutter = Curve(SHUTTER_KEYS)
        self.magnify = Curve(MAGNIFY_KEYS)
        self.ev = Curve(EV_KEYS)
        self.sky_dark = Curve(SKY_DARK_KEYS)
        self.shaft = Curve(SHAFT_KEYS)
        self.tremor = Curve(TREMOR_KEYS)
        self._cam_curves = [Curve([(k[0], k[1][c]) for k in CAM_POS_KEYS]) for c in range(3)]
        off0_keys = [
            (23.0, (-0.007, 0.034, -0.252)),
            (44.0, (-0.005, 0.033, -0.254)),
            (48.0, (-0.007, 0.034, -0.256)),
            (54.0, (-0.016, 0.052, -0.36)),
            (58.5, (-0.030, 0.075, -0.43)),
            (63.0, (-0.010, 0.045, -0.34)),
        ]
        self._off0_curves = [Curve([(k[0], k[1][c]) for k in off0_keys]) for c in range(3)]
        self.sun_dir = np.array([-0.215, 0.108, 1.0], dtype=np.float64)
        self.sun_dir /= np.linalg.norm(self.sun_dir)

    def poppies(self, t: float):
        wind_amp = 0.55 + 0.45 * gust_at(t)
        gust = gust_at(t)
        centers, scales, bxs, bys, bzs, bases = [], [], [], [], [], []
        for spec in POPPY_SPECS:
            c, s, bx, by, bz, by0 = poppy_transform(spec, t, wind_amp, gust)
            centers.append(c)
            scales.append(s)
            bxs.append(bx)
            bys.append(by)
            bzs.append(bz)
            bases.append(np.array([spec[0] + (c[0] - spec[0]) * 0.12, by0, spec[1] + (c[2] - spec[1]) * 0.12]))
        return (np.array(centers), np.array(scales), np.array(bxs),
                np.array(bys), np.array(bzs), np.array(bases), wind_amp, gust)

    def rec_state(self, t: float):
        segments = [(5.0, 23.0, 1), (24.2, 65.4, 2), (65.4, 80.0, 3)]
        for a, b, num in segments:
            if a <= t < b:
                return True, t - a, num
        clip = 1 if t < 23.0 else (2 if t < 65.4 else 3)
        return False, 0.0, clip

    def af_info(self, t: float):
        if t < 3.4:
            return "AF-C", False, True
        if 25.6 <= t < 27.4 or 34.0 <= t < 38.4:
            return "AF-C", False, True
        if 46.5 <= t < 64.0:
            return "AF-C", False, True
        if 64.0 <= t < 90.0:
            return "MF", True, False
        return "AF-C", True, False

    def evaluate(self, frame: int) -> FrameState:
        t = frame / FPS
        rain = float(RAIN_CURVE(t))
        cam_free = np.array([c(t) for c in self._cam_curves], dtype=np.float64)
        (pcs, pss, pbx, pby, pbz, pbases, wind_amp, gust) = self.poppies(t)
        hc, scale0, hbx, hby, hbz = pcs[0], pss[0], pbx[0], pby[0], pbz[0]

        def to_world(loc, k=0):
            s = pss[k]
            return pcs[k] + (pbx[k] * loc[0] + pby[k] * loc[1] + pbz[k] * loc[2]) * s

        att0 = to_world(D1_LOC, 0)
        att1 = to_world(D2_LOC, 0)
        swing_x = (0.00035 * math.sin(3.1 * t) + 0.00022 * math.sin(7.3 * t + 1.1)) * (0.5 + wind_amp + 1.8 * gust)
        swing_z = (0.00028 * math.cos(2.7 * t + 0.6) + 0.00018 * math.sin(6.1 * t)) * (0.5 + wind_amp + 1.8 * gust)
        d0 = att0 + np.array([swing_x, -DROP0_RAD * 0.92, swing_z])
        d0_nofall = d0.copy()
        d1 = att1 + np.array([-swing_x * 0.7, -DROP1_RAD * 0.92, swing_z * 0.8])

        fall_t = max(0.0, t - 56.5)
        if fall_t > 0.0:
            fall_dist = 0.5 * 1.35 * fall_t * fall_t + 0.02 * fall_t
            d0 = d0 + np.array([0.006 * fall_t, -fall_dist, -0.010 * fall_t])
        drop0_rad = DROP0_RAD if fall_t < 1.35 else DROP0_RAD * max(0.0, 1.0 - (fall_t - 1.35) / 0.15)
        drop1_rad = DROP1_RAD

        stretch = 1.0 + 0.09 * min(gust, 2.0) * math.sin(9.3 * t) + 0.04 * math.sin(13.1 * t)
        s0 = (1.0 / math.sqrt(stretch), stretch, 1.0 / math.sqrt(stretch))
        stretch1 = 1.0 + 0.05 * min(gust, 2.0) * math.sin(11.7 * t + 2.0)
        s1 = (1.0 / math.sqrt(stretch1), stretch1, 1.0 / math.sqrt(stretch1))

        off0 = np.array([c(t) for c in self._off0_curves], dtype=np.float64)
        cam_macro0 = d0_nofall + off0
        cam_macro1 = d1 + np.array([-0.003, 0.036, -0.282])
        w_d1_cam = smoothstep(62.8, 66.0, t)
        cam_macro = (1.0 - w_d1_cam) * cam_macro0 + w_d1_cam * cam_macro1
        w_mac = smoothstep(22.5, 24.2, t)
        cam_pos = (1.0 - w_mac) * cam_free + w_mac * cam_macro

        # ---- 视线目标（平滑混合） ----
        p_far_yellow = np.array([-0.45, 0.17, 3.8])
        p_mid_yellow = np.array([-0.75, 0.13, 4.6])
        p_pop1 = pcs[1]
        p_pop0 = hc + pbz[0] * (-0.004)

        b_to_pop = smoothstep(5.0, 8.4, t) * (1.0 - smoothstep(11.0, 14.4, t))
        b_to_yel = smoothstep(11.0, 14.4, t) * (1.0 - smoothstep(17.4, 20.6, t))
        pos_target = (1.0 - b_to_pop - b_to_yel) * p_far_yellow + b_to_pop * p_pop1 + b_to_yel * p_mid_yellow
        hero_b = smoothstep(19.4, 24.2, t)
        pos_target = (1.0 - hero_b) * pos_target + hero_b * d0

        # 高潮段 56.4-65.5：水滴坠落轻跟 -> 甩向海面夕阳散景 -> 找回 D2
        p_fall_dip = d0_nofall + np.array([0.0, -0.055, 0.0])
        sun_view_pt = cam_pos + self.sun_dir * 6.0 + np.array([0.0, -0.95, 0.0])
        pos_late = (1.0 - smoothstep(56.3, 57.3, t)) * d0_nofall + smoothstep(56.3, 57.3, t) * p_fall_dip
        b_sun = smoothstep(57.8, 59.8, t) * (1.0 - smoothstep(61.8, 65.2, t))
        pos_late = (1.0 - b_sun) * pos_late + b_sun * sun_view_pt
        w_d1_look = smoothstep(62.8, 66.0, t)
        pos_late = (1.0 - w_d1_look) * pos_late + w_d1_look * d1
        w_late = smoothstep(56.2, 56.5, t)
        pos_target = (1.0 - w_late) * pos_target + w_late * pos_late

        # ---- 相机右手正交基 ----
        world_up = np.array([0.0, 1.0, 0.0])
        cam_fwd = pos_target - cam_pos
        cam_fwd /= np.linalg.norm(cam_fwd)
        cam_right = np.cross(world_up, cam_fwd)
        cam_right /= np.linalg.norm(cam_right)
        cam_up = np.cross(cam_fwd, cam_right)

        ibis_amp = 0.0018 * (1.0 + 0.9 * min(gust, 2.0)) * (1.0 - 0.6 * smoothstep(28.0, 30.0, t) * (1.0 - smoothstep(50.0, 52.0, t)))
        yaw_jit = ibis_amp * (0.6 * math.sin(1.13 * t) + 0.4 * math.sin(2.71 * t + 1.0))
        pitch_jit = ibis_amp * (0.6 * math.cos(0.97 * t) + 0.4 * math.sin(2.31 * t))
        cam_fwd = cam_fwd + yaw_jit * cam_right + pitch_jit * cam_up
        cam_fwd /= np.linalg.norm(cam_fwd)
        cam_right = np.cross(world_up, cam_fwd)
        cam_right /= np.linalg.norm(cam_right)
        cam_up = np.cross(cam_fwd, cam_right)

        # ---- 对焦距离（与对焦框内目标严格一致） ----
        def vdist(p):
            return float(np.dot(p - cam_pos, cam_fwd))

        dist_d0_img = vdist(d0) + DROP0_BFD
        dist_d1_img = vdist(d1) + DROP1_BFD
        d_far = vdist(p_far_yellow)
        d_pop1 = vdist(p_pop1)
        d_yel = vdist(p_mid_yellow)

        # 基础焦点曲线：远黄花 -> P1 橙花 -> 中景黄花 -> 主花 D1
        f_base = (1.0 - b_to_pop - b_to_yel) * d_far + b_to_pop * d_pop1 + b_to_yel * d_yel
        f_base = (1.0 - hero_b) * f_base + hero_b * dist_d0_img

        if t < 3.4:
            focus_dist = 7.2 + 2.5 * math.sin(t * 2.6)
        elif t < 4.4:
            focus_dist = lerp(7.2, d_far, smoothstep(3.4, 4.4, t))
        elif t < 25.6:
            focus_dist = f_base
        elif t < 27.6:
            focus_dist = lerp(f_base, dist_d0_img, smoothstep(25.6, 27.4, t))
        elif t < 34.0:
            focus_dist = dist_d0_img
        elif t < 38.6:
            hunt = math.sin((t - 34.0) * 3.4) * 0.0045 * (1.0 - smoothstep(36.5, 38.6, t))
            focus_dist = dist_d0_img + hunt + 0.0016 * (1.0 - smoothstep(37.8, 38.6, t))
        elif t < 46.5:
            focus_dist = dist_d0_img
        elif t < 56.4:
            base_f = dist_d0_img + 0.11 * abs(math.sin(t * 2.7)) + 0.06 * math.sin(t * 7.9)
            focus_dist = max(0.26, base_f)
        elif t < 64.0:
            osc = 0.5 + 0.5 * math.sin(t * 4.3)
            hunt_f = lerp(0.24, 1.8, osc * 0.7)
            focus_dist = lerp(hunt_f, 0.30, smoothstep(58.8, 60.5, t))
        elif t < 66.8:
            focus_dist = lerp(0.26, vdist(d1) + 0.018, smoothstep(64.0, 66.8, t))
        elif t < 71.8:
            focus_dist = lerp(vdist(d1) + 0.018, dist_d1_img, smoothstep(66.8, 71.8, t))
        elif t < 80.8:
            focus_dist = dist_d1_img
        else:
            # 终章：从 D2 内部像平面缓慢拉向无穷远
            k_inf = Curve([
                (80.8, 0.0), (82.4, 0.16), (83.8, 0.30), (85.0, 0.50),
                (86.0, 0.75), (86.8, 1.0), (90.0, 1.0),
            ])(t)
            # 对数距离插值更符合镜头对焦环手感
            focus_dist = dist_d1_img * ((400.0 / dist_d1_img) ** k_inf)
        focus_dist = max(0.21, focus_dist)

        fnum = float(self.fnum(t))
        iso = max(100.0, float(self.iso(t)))
        iso_auto = t < 24.0 or 44.0 <= t < 69.5
        shutter = float(self.shutter(t))
        mag = float(self.magnify(t))

        # ---- 放大器裁切中心（在基础 NDC 坐标系中） ----
        drop_mag_target = d0 if t < 62.5 else d1
        b_ndc = self._project_ndc(drop_mag_target, cam_pos, cam_fwd, cam_right, cam_up)
        w_center = smoothstep(1.0, 3.0, mag)
        mag_cx = clamp(b_ndc[0], -0.85, 0.85) * w_center
        mag_cy = clamp(b_ndc[1], -0.85, 0.85) * w_center
        # 放大倍率中心随倍率线性作用：s = (b - magCenter) * mag
        # 当 w_center=1 时 droplet 恰好在 s=(0,0)

        # ---- AF 框（计算基础 NDC 后转换为放大画面 NDC） ----
        af_mode, af_locked, af_hunting = self.af_info(t)
        if t < 4.4:
            search_pt = cam_pos + cam_fwd * focus_dist + cam_right * (0.18 * math.sin(t * 2.5)) + cam_up * (0.10 * math.cos(t * 3.3))
            af_b = self._project_ndc(search_pt, cam_pos, cam_fwd, cam_right, cam_up)
        elif t < 23.2:
            target_for_box = p_far_yellow * (1.0 - b_to_pop - b_to_yel) + p_pop1 * b_to_pop + p_mid_yellow * b_to_yel
            target_for_box = (1.0 - hero_b) * target_for_box + hero_b * d0
            af_b = self._project_ndc(target_for_box, cam_pos, cam_fwd, cam_right, cam_up)
        elif t < 56.4:
            af_b = self._project_ndc(d0, cam_pos, cam_fwd, cam_right, cam_up)
        elif t < 64.0:
            p_t = cam_pos + cam_fwd * focus_dist + cam_right * (0.06 * math.sin(t * 8.3)) + cam_up * (0.04 * math.cos(t * 6.7))
            af_b = self._project_ndc(p_t, cam_pos, cam_fwd, cam_right, cam_up)
        else:
            af_b = self._project_ndc(d1, cam_pos, cam_fwd, cam_right, cam_up)
        if af_hunting and 46.5 <= t < 64.0:
            af_b = (af_b[0] + 0.18 * math.sin(t * 11.3), af_b[1] + 0.15 * math.cos(t * 9.1))
        af_s = ((af_b[0] - mag_cx) * mag, (af_b[1] - mag_cy) * mag)
        af_box = (clamp(af_s[0], -0.86, 0.86), clamp(af_s[1], -0.82, 0.82))
        af_size = (0.078 if mag < 1.5 else (0.068 if mag < 8.0 else 0.052)) if af_locked else 0.095
        if af_hunting:
            af_size *= 1.0 + 0.22 * math.sin(t * 9.0)

        tremor = float(self.tremor(t))
        grain = float(0.0040 + 0.058 * (max(0.0, (iso - 100.0) / 3100.0) ** 0.85))
        moire = 0.15 + 0.05 * smoothstep(1.0, 11.7, mag)
        eyepiece = 1.0
        ca = 0.0016 + 0.0004 * clamp(gust, 0, 2)
        peaking = Curve([(0.0, 0.0), (67.0, 0.0), (67.6, 1.0), (72.2, 1.0), (73.0, 0.0), (90.0, 0.0)])(t)
        iris = smoothstep(1.3, 3.3, t) * (1.0 - smoothstep(87.1, 88.85, t))
        fade_osd = smoothstep(1.6, 3.1, t) * (1.0 - smoothstep(88.0, 88.9, t))
        title_alpha = smoothstep(0.25, 0.9, t) * (1.0 - smoothstep(1.8, 2.9, t))
        end_title_alpha = smoothstep(88.5, 89.15, t) * (1.0 - smoothstep(89.75, 90.0, t))

        rec, rec_t, clip_num = self.rec_state(t)
        show_dist_scale = af_mode == "MF" or mag > 1.5 or 19.5 < t < 23.0 or 25.5 < t < 28.0
        battery = int(round(86 - (t / 90.0) * 9))

        return FrameState(
            frame=frame, t=t, cam_pos=cam_pos, cam_fwd=cam_fwd, cam_right=cam_right, cam_up=cam_up,
            focus_dist=focus_dist, f_number=fnum, iso=iso, iso_auto=iso_auto,
            shutter_denom=shutter, ev_comp=float(self.ev(t)), magnify=mag, mag_center=(mag_cx, mag_cy),
            tremor=tremor, grain=grain, moire=moire, eyepiece=eyepiece, ca=ca, peaking=float(peaking),
            iris=float(iris), fade_osd=float(fade_osd), title_alpha=float(title_alpha),
            end_title_alpha=float(end_title_alpha), rec=rec, rec_time=rec_t, clip_num=clip_num,
            af_mode=af_mode, af_box=af_box, af_locked=af_locked, af_hunting=af_hunting,
            af_box_size=af_size, show_dist_scale=show_dist_scale,
            pop_centers=pcs, pop_scales=pss, pop_bx=pbx, pop_by=pby, pop_bz=pbz, pop_bases=pbases,
            drop0_pos=d0, drop1_pos=d1, drop0_rad=drop0_rad, drop1_rad=drop1_rad,
            drop0_scale=s0, drop1_scale=s1, drop0_bfd=DROP0_BFD, drop1_bfd=DROP1_BFD,
            drop0_zcenter=vdist(d0), drop1_zcenter=vdist(d1),
            wind_amp=wind_amp, gust=gust, rain=rain, sky_dark=float(self.sky_dark(t)),
            shaft=float(self.shaft(t)), sun_dir=self.sun_dir, battery=battery,
        )

    @staticmethod
    def _project_ndc(p, cam_pos, cam_fwd, cam_right, cam_up):
        rel = p - cam_pos
        z = max(float(np.dot(rel, cam_fwd)), 1e-4)
        nx = float(np.dot(rel, cam_right)) / z / TAN_HALF_FOV_X
        ny = float(np.dot(rel, cam_up)) / z / TAN_HALF_FOV_Y
        return nx, ny
