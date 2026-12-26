"""UI 联动器：Sony α 系列 EVF OSD，与真实三维目标投影、曝光参数、放大倍率、ISO 严格同步。"""
from __future__ import annotations

import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from .post_pipeline import PIC_RECT

ROOT = Path(__file__).resolve().parent.parent
FONT_DIR = ROOT / "assets" / "fonts"

WHITE = (242, 243, 245)
DIM_WHITE = (195, 198, 204)
SONY_GREEN = (36, 232, 102)
SONY_RED = (238, 42, 38)
AMBER = (255, 178, 46)


class EVFOverlay:
    def __init__(self, ow: int = 1920, oh: int = 1080):
        self.ow = ow
        self.oh = oh
        self.fonts = {}
        self.last_hist = None

    def font(self, kind: str, size: int, weight: int = 500):
        key = (kind, size, weight)
        if key in self.fonts:
            return self.fonts[key]
        fname = {"sans": "Roboto.ttf", "mono": "JetBrainsMono.ttf", "sc": "NotoSansSC.ttf"}[kind]
        f = ImageFont.truetype(str(FONT_DIR / fname), size)
        try:
            axes = f.get_variation_axes()
            vals = [int(a.get("default", weight)) for a in axes]
            for i, a in enumerate(axes):
                if a.get("name", b"") in (b"Weight", b"wght") or a.get("name") == "Weight":
                    vals[i] = weight
            f.set_variation_by_axes(vals)
        except Exception:
            pass
        self.fonts[key] = f
        return f

    @staticmethod
    def text_shadow(d: ImageDraw.ImageDraw, xy, text, font, fill=WHITE, stroke=3, anchor=None):
        d.text(xy, text, font=font, fill=fill, stroke_width=stroke,
               stroke_fill=(8, 10, 14, 210), anchor=anchor)

    @staticmethod
    def line_shadow(d: ImageDraw.ImageDraw, pts, fill=WHITE, width=3):
        d.line(pts, fill=(5, 6, 8, 190), width=width + 2)
        d.line(pts, fill=fill, width=width)

    def draw(self, st, hist_bins=None) -> Image.Image:
        if hist_bins is not None:
            self.last_hist = hist_bins
        img = Image.new("RGBA", (self.ow, self.oh), (0, 0, 0, 0))
        d = ImageDraw.Draw(img)
        fa = st.fade_osd

        # 开场与结尾字幕（叠加于玻璃中央）
        if st.title_alpha > 0.003:
            self._center_title(d, st.title_alpha, 62, y_shift=-8)
        if st.end_title_alpha > 0.003:
            self._center_title(d, st.end_title_alpha, 54, y_shift=0)

        if fa > 0.004:
            ov = Image.new("RGBA", (self.ow, self.oh), (0, 0, 0, 0))
            od = ImageDraw.Draw(ov)
            self._draw_osd(od, st)
            if fa < 0.999:
                alpha = ov.getchannel("A").point(lambda v: int(v * fa))
                ov.putalpha(alpha)
            img = Image.alpha_composite(img, ov)
            d = ImageDraw.Draw(img)

        return img

    def _center_title(self, d, alpha: float, size: int, y_shift: int = 0):
        a = int(255 * alpha)
        f_sc = self.font("sc", size, 500)
        cx, cy = self.ow // 2, self.oh // 2 + y_shift
        # 手动加宽字距
        chars = ["视", "焦"]
        spacing = int(size * 0.55)
        widths = [d.textlength(c, font=f_sc) for c in chars]
        total = sum(widths) + spacing
        x = cx - total / 2
        for c, w in zip(chars, widths):
            d.text((x, cy - size * 0.62), c, font=f_sc, fill=(236, 234, 228, a))
            x += w + spacing
        # 细装饰线
        lw = int(96 * alpha)
        d.line([(cx - lw, cy + size * 0.55), (cx + lw, cy + size * 0.55)], fill=(230, 228, 220, int(a * 0.65)), width=2)
        f_sub = self.font("sans", 19, 400)
        sub = "T H R O U G H   T H E   D R O P"
        sw = d.textlength(sub, font=f_sub)
        d.text((cx - sw / 2, cy + size * 0.80), sub, font=f_sub, fill=(210, 208, 202, int(a * 0.85)))

    def _draw_osd(self, d: ImageDraw.ImageDraw, st) -> None:
        px0, py0, pw, ph = PIC_RECT
        py1 = py0 + ph
        px1 = px0 + pw

        f_med = self.font("sans", 28, 500)
        f_big = self.font("mono", 30, 500)
        f_small = self.font("sans", 21, 500)
        f_mono_sm = self.font("mono", 23, 500)

        # ---------------- 顶部 OSD 栏 (y: 34..139) ----------------
        ty = 76
        # AF 对焦模式
        mode_col = SONY_GREEN if (st.af_mode != "MF" and st.af_locked and st.magnify > 1.05) else WHITE
        self.text_shadow(d, (272, ty), st.af_mode, f_med, fill=mode_col)
        # 对焦区域小图标
        bx = 366
        self.line_shadow(d, [(bx, ty - 8), (bx + 22, ty - 8), (bx + 22, ty + 14), (bx, ty + 14), (bx, ty - 8)], width=2)

        # REC / STBY 与录影时间码
        if st.rec:
            blink = int(st.t * 2.0) % 2 == 0 or st.rec_time < 0.5
            if blink:
                d.ellipse([(444, ty - 4), (462, ty + 14)], fill=SONY_RED)
            self.text_shadow(d, (472, ty), "REC", f_med, fill=SONY_RED)
        else:
            self.text_shadow(d, (444, ty), "STBY", f_med, fill=WHITE)

        # 时间码 HH:MM:SS:FF
        rt = st.rec_time if st.rec else 0.0
        hh = int(rt // 3600)
        mm = int((rt % 3600) // 60)
        ss = int(rt % 60)
        ff = int(st.frame % 24)
        tc = f"{hh:02d}:{mm:02d}:{ss:02d}:{ff:02d}"
        self.text_shadow(d, (568, ty + 1), tc, f_mono_sm, fill=WHITE)

        # 顶部中央记录格式
        fmt = "4K 24p 100M"
        fw = d.textlength(fmt, font=f_med)
        self.text_shadow(d, (960 - fw / 2, ty), fmt, f_med, fill=WHITE)
        # 文件编号小标签
        clip_txt = f"C{st.clip_num:04d}"
        cw = d.textlength(clip_txt, font=f_small)
        self.text_shadow(d, (960 - cw / 2, ty + 31), clip_txt, f_small, fill=DIM_WHITE, stroke=2)

        # 右上电池、防抖、存储卡
        bat_x = 1470
        self.text_shadow(d, (bat_x - 58, ty + 2), f"{st.battery}%", f_small, fill=WHITE)
        d.rounded_rectangle([bat_x, ty - 5, bat_x + 38, ty + 17], radius=4, outline=WHITE, width=2)
        d.rectangle([bat_x + 38, ty + 1, bat_x + 42, ty + 11], fill=WHITE)
        bars = max(1, min(4, int(st.battery / 25) + 1))
        for b in range(bars):
            bx0 = bat_x + 4 + b * 8
            d.rectangle([bx0, ty - 1, bx0 + 5, ty + 13], fill=WHITE)
        # SteadyShot 图标
        sx = 1532
        self.text_shadow(d, (sx, ty + 1), "SteadyShot", self.font("sans", 15, 400), fill=DIM_WHITE, stroke=2)
        # 卡槽图标
        cx = 1630
        self.line_shadow(d, [(cx, ty - 2), (cx + 22, ty - 2), (cx + 22, ty + 20), (cx, ty + 20), (cx, ty - 2)], width=2)
        self.text_shadow(d, (cx + 6, ty - 3), "1", self.font("sans", 17, 600), fill=WHITE, stroke=1)

        # ---------------- 活动画面区域元素 ----------------
        # 对焦框（Sony Flexible Spot 方框）
        if st.af_mode != "MF" and st.iris > 0.05:
            ax = px0 + (st.af_box[0] * 0.5 + 0.5) * pw
            ay = py0 + (0.5 - st.af_box[1] * 0.5) * ph
            half = max(28.0, st.af_box_size * pw * 0.5)
            col = SONY_GREEN if st.af_locked else (SONY_RED if st.af_hunting and st.magnify > 8 and int(st.t * 6) % 3 == 0 else WHITE)
            if st.af_hunting and st.magnify < 8:
                col = WHITE
            x0, y0, x1, y1 = ax - half, ay - half, ax + half, ay + half
            d.rectangle([x0, y0, x1, y1], outline=(5, 8, 10, 175), width=5)
            d.rectangle([x0, y0, x1, y1], outline=col, width=3)
            # 四角加粗 L 角标（Sony AF-C 框视觉特征）
            cl = half * 0.24
            for (sx0, sy0, dx, dy) in [(x0, y0, 1, 1), (x1, y0, -1, 1), (x0, y1, 1, -1), (x1, y1, -1, -1)]:
                d.line([(sx0, sy0 + dy * cl), (sx0, sy0), (sx0 + dx * cl, sy0)], fill=col, width=5)
            if st.af_locked:
                # 合焦确认小绿点
                d.ellipse([ax - 3, ay - 3, ax + 3, ay + 3], fill=SONY_GREEN)

        # 放大器白色取景框与倍率标识
        if st.magnify > 1.05:
            m_in = 34
            fx0, fy0 = px0 + m_in, py0 + m_in
            fx1, fy1 = px0 + pw - m_in, py1 - m_in
            L = 86
            for (cx0, cy0, dx, dy) in [(fx0, fy0, 1, 1), (fx1, fy0, -1, 1), (fx0, fy1, 1, -1), (fx1, fy1, -1, -1)]:
                self.line_shadow(d, [(cx0, cy0 + dy * L), (cx0, cy0), (cx0 + dx * L, cy0)], fill=WHITE, width=4)
            # 上下边中央短刻度（Sony 对焦放大框特征）
            mx = (fx0 + fx1) / 2
            self.line_shadow(d, [(mx - 16, fy0), (mx + 16, fy0)], width=3)
            self.line_shadow(d, [(mx - 16, fy1), (mx + 16, fy1)], width=3)

            # 放大框内右上角倍率徽标（x5.9 / x11.7），避开右下直方图
            mag_txt = f"x{st.magnify:.1f}"
            f_mag = self.font("sans", 32, 600)
            tw = d.textlength(mag_txt, font=f_mag)
            tx_end = fx1 - 24
            ty_mag = fy0 + 26
            d.rounded_rectangle([tx_end - tw - 58, ty_mag - 8, tx_end + 10, ty_mag + 38], radius=8, fill=(0, 0, 0, 135))
            # 放大镜小图标
            gx, gy = tx_end - tw - 40, ty_mag + 13
            d.ellipse([gx - 10, gy - 10, gx + 8, gy + 8], outline=WHITE, width=3)
            d.line([(gx + 7, gy + 7), (gx + 15, gy + 15)], fill=WHITE, width=4)
            self.text_shadow(d, (tx_end - tw - 8, ty_mag), mag_txt, f_mag, fill=WHITE)

        # 对焦距离标尺（MF / 放大 / 拉焦时显示）
        if st.show_dist_scale and st.iris > 0.05:
            sx0, sy0 = px0 + 42, py1 - 40
            sw, sh = 430, 66
            d.rounded_rectangle([sx0 - 16, sy0 - sh - 12, sx0 + sw + 16, sy0 + 14], radius=8, fill=(0, 0, 0, 105))
            # 对数距离标尺：0.2m .. 20m .. ∞
            labels = [(0.2, "0.2"), (0.3, "0.3"), (0.5, "0.5"), (1.0, "1"), (2.0, "2"), (5.0, "5"), (10.0, "10")]
            lmin, lmax = math.log10(0.2), math.log10(20.0)

            def pos_of(dist):
                if dist >= 20.0:
                    # 20m 到无穷映射到末段 88%..100%
                    return sw * (0.86 + 0.14 * min(1.0, (dist - 20.0) / 200.0))
                u = (math.log10(max(0.2, dist)) - lmin) / (lmax - lmin)
                return sw * 0.86 * u

            d.line([(sx0, sy0), (sx0 + sw, sy0)], fill=WHITE, width=2)
            for val, lab in labels:
                xx = sx0 + pos_of(val)
                d.line([(xx, sy0 - 6), (xx, sy0 + 5)], fill=WHITE, width=2)
                d.text((xx - d.textlength(lab, font=self.font("sans", 16, 500)) / 2, sy0 + 6), lab,
                       font=self.font("sans", 16, 500), fill=WHITE)
            x_inf = sx0 + sw
            d.line([(x_inf, sy0 - 8), (x_inf, sy0 + 5)], fill=WHITE, width=2)
            d.text((x_inf - 5, sy0 + 6), "∞", font=self.font("sans", 18, 500), fill=WHITE)
            # 当前焦点游标
            xp = sx0 + pos_of(st.focus_dist)
            d.polygon([(xp - 7, sy0 - 18), (xp + 7, sy0 - 18), (xp, sy0 - 8)], fill=AMBER)
            d.line([(xp, sy0 - 20), (xp, sy0 + 4)], fill=AMBER, width=3)
            dist_lab = "∞" if st.focus_dist > 150.0 else f"{st.focus_dist:.2f}m"
            self.text_shadow(d, (sx0 - 8, sy0 - sh + 2), f"MF  {dist_lab}" if st.af_mode == "MF" else dist_lab,
                             f_small, fill=WHITE)

        # 实时直方图（画面右下）
        if self.last_hist is not None and len(self.last_hist) == 40:
            hx0, hy0 = px1 - 212, py1 - 106
            hw, hh = 180, 74
            d.rectangle([hx0 - 8, hy0 - 8, hx0 + hw + 8, hy0 + hh + 8], fill=(10, 12, 16, 130), outline=(210, 210, 210, 120), width=1)
            mx = max(max(self.last_hist), 1e-5)
            pts = []
            for i, v in enumerate(self.last_hist):
                xx = hx0 + i * (hw / 39.0)
                yy = hy0 + hh - min(1.0, (v / mx) ** 0.75) * hh
                pts.append((xx, yy))
            poly = [(hx0, hy0 + hh)] + pts + [(hx0 + hw, hy0 + hh)]
            d.polygon(poly, fill=(225, 228, 232, 165))
            # RGB 通道淡色叠加
            d.line(pts, fill=(255, 255, 255, 220), width=1)

        # ---------------- 底部 OSD 栏 (y: 940..1046) ----------------
        by = 982
        # 曝光模式 M
        self.text_shadow(d, (272, by), "M", f_big, fill=WHITE)
        # 快门
        sh_val = st.shutter_denom
        sh_txt = f"1/{int(round(sh_val))}"
        self.text_shadow(d, (324, by), sh_txt, f_big, fill=WHITE)
        # 光圈
        fn = st.f_number
        f_txt = f"F{fn:.1f}" if fn < 10.0 else f"F{fn:.0f}"
        self.text_shadow(d, (478, by), f_txt, f_big, fill=WHITE)
        # ISO（AUTO 时橙色标签，高感数值暖色提示）
        iso_lbl = "ISO AUTO" if st.iso_auto else "ISO"
        self.text_shadow(d, (642, by - 5), iso_lbl, f_small, fill=AMBER if st.iso_auto else WHITE)
        iso_val = f"{int(round(st.iso))}"
        iso_col = AMBER if (st.iso_auto and st.iso >= 1600) else WHITE
        self.text_shadow(d, (642, by + 21), iso_val, self.font("sans", 28, 500), fill=iso_col)
        # 重排 ISO 为单行紧凑显示：清掉重画区域由上方统一布局保证不重叠

        # 曝光标尺 (-3 .. 0 .. +3)，游标位置由曝光参数物理联动 + EV 补偿
        ex0, ex1 = 880, 1300
        ey = by + 22
        f_tick = self.font("mono", 17, 500)
        for lab, u in [("-3", 0.0), ("-2", 1 / 6), ("-1", 2 / 6), ("0", 0.5), ("+1", 4 / 6), ("+2", 5 / 6), ("+3", 1.0)]:
            xx = ex0 + (ex1 - ex0) * u
            d.text((xx - d.textlength(lab, font=f_tick) / 2, ey + 12), lab, font=f_tick, fill=WHITE, stroke_width=2, stroke_fill=(8, 10, 14, 200))
        d.line([(ex0, ey), (ex1, ey)], fill=WHITE, width=2)
        for i in range(13):
            xx = ex0 + (ex1 - ex0) * (i / 12.0)
            th = 10 if i % 2 == 0 else 5
            d.line([(xx, ey - th), (xx, ey)], fill=WHITE, width=2)
        # 测光指针：光圈、快门、ISO 变化与 EV 补偿共同驱动
        gain = (2.8 / st.f_number) ** 2 * (st.shutter_denom / 50.0) ** 0.0 * (50.0 / st.shutter_denom) * (st.iso / 200.0)
        meter_ev = -math.log2(max(gain, 1e-4)) * 0.42 - st.ev_comp * 0.55
        meter_ev = max(-3.0, min(3.0, meter_ev))
        mx = ex0 + (ex1 - ex0) * (0.5 + meter_ev / 6.0)
        d.polygon([(mx - 8, ey - 16), (mx + 8, ey - 16), (mx, ey - 5)], fill=AMBER)
        self.text_shadow(d, (ex0 - 44, ey - 16), "EV", f_small, fill=WHITE)

        self.text_shadow(d, (1355, by), "AWB", f_small, fill=WHITE)
        # 右下拍摄参数小图标组
        self.text_shadow(d, (1515, by), "S-Log2" if False else "Rec.709", self.font("sans", 21, 500), fill=DIM_WHITE)
        self.text_shadow(d, (1515, by + 28), "PP10", f_small, fill=DIM_WHITE, stroke=2)

    @staticmethod
    def compute_histogram(frame_topdown_rgb, bins: int = 40):
        import numpy as np
        sub = frame_topdown_rgb[::6, ::6].astype(np.float32) / 255.0
        lum = 0.2126 * sub[:, :, 0] + 0.7152 * sub[:, :, 1] + 0.0722 * sub[:, :, 2]
        h, _ = np.histogram(lum, bins=bins, range=(0.0, 1.0))
        return h.astype(np.float32)
