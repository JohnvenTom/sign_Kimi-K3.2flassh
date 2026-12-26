"""程序化音效与环境配乐合成：与 Timeline 的风雨、拉焦、AF 锁定、REC 状态逐帧同步。"""
from __future__ import annotations

import wave
from pathlib import Path

import numpy as np

from .timeline import Timeline, gust_at, RAIN_CURVE, FPS, DURATION

SR = 48000


def _fft_bandpass(x: np.ndarray, f_lo: float, f_hi: float, order: float = 2.0) -> np.ndarray:
    n = len(x)
    freqs = np.fft.rfftfreq(n, d=1.0 / SR)
    h = np.ones_like(freqs)
    h[freqs <= 1e-3] = 0.0
    lo = np.maximum(freqs, 1e-3) / max(f_lo, 1e-3)
    hi = np.maximum(freqs, 1e-3) / max(f_hi, 1e-3)
    h = 1.0 / np.sqrt(1.0 + lo ** (-2.0 * order))
    h *= 1.0 / np.sqrt(1.0 + hi ** (2.0 * order))
    return np.fft.irfft(np.fft.rfft(x) * h, n=n).astype(np.float32)


def _lowpass(x: np.ndarray, fc: float) -> np.ndarray:
    n = len(x)
    freqs = np.fft.rfftfreq(n, d=1.0 / SR)
    h = 1.0 / (1.0 + (freqs / fc) ** 4)
    return np.fft.irfft(np.fft.rfft(x) * h, n=n).astype(np.float32)


def _interp_ctrl(ctrl_t: np.ndarray, ctrl_v: np.ndarray, n: int) -> np.ndarray:
    t = np.arange(n, dtype=np.float64) / SR
    return np.interp(t, ctrl_t, ctrl_v).astype(np.float32)


def _beep(freq: float, dur: float, amp: float = 0.2, harmonics=(1.0, 0.22)) -> np.ndarray:
    n = int(SR * dur)
    t = np.arange(n, dtype=np.float64) / SR
    sig = np.zeros(n, dtype=np.float64)
    for k, w in enumerate(harmonics, start=1):
        sig += w * np.sin(2.0 * np.pi * freq * k * t)
    att = max(1, int(SR * 0.004))
    rel = max(1, int(SR * 0.012))
    env = np.ones(n, dtype=np.float64)
    env[:att] = np.linspace(0.0, 1.0, att)
    env[-rel:] = np.linspace(1.0, 0.0, rel)
    return (sig * env * amp).astype(np.float32)


def _af_beep(double: bool = True, freq: float = 2250.0) -> np.ndarray:
    b1 = _beep(freq, 0.065, 0.16)
    if not double:
        return b1
    gap = np.zeros(int(SR * 0.05), dtype=np.float32)
    b2 = _beep(freq, 0.075, 0.16)
    return np.concatenate([b1, gap, b2])


def _click(amp: float = 0.28) -> np.ndarray:
    n = int(SR * 0.035)
    t = np.arange(n, dtype=np.float64) / SR
    body = np.sin(2.0 * np.pi * 210.0 * t) * np.exp(-t * 260.0) * 0.7
    tick = np.sin(2.0 * np.pi * 3600.0 * t) * np.exp(-t * 1800.0) * 0.6
    rng = np.random.default_rng(int(amp * 10000) + 7)
    noise = rng.standard_normal(n) * np.exp(-t * 2500.0) * 0.5
    return ((body + tick + noise) * amp).astype(np.float32)


def _water_drop_bloop(f_start: float = 620.0, f_end: float = 1850.0, dur: float = 0.075, amp: float = 0.25) -> np.ndarray:
    n = int(SR * dur)
    t = np.arange(n, dtype=np.float64) / SR
    # Minnaert 气泡上升扫频模型：频率随时间指数上升
    k = 28.0
    inst_f = f_start * np.exp(np.log(f_end / f_start) * (1.0 - np.exp(-k * t)) / (1.0 - np.exp(-k * dur)))
    phase = 2.0 * np.pi * np.cumsum(inst_f) / SR
    env = (1.0 - np.exp(-t * 900.0)) * np.exp(-t * 42.0)
    return (np.sin(phase) * env * amp).astype(np.float32)


def _bell(base_freq: float, dur: float = 5.0, amp: float = 0.16) -> np.ndarray:
    n = int(SR * dur)
    t = np.arange(n, dtype=np.float64) / SR
    ratios = [1.0, 2.0, 2.756, 4.07, 5.404]
    decays = [0.75, 1.1, 1.8, 2.6, 3.8]
    weights = [1.0, 0.42, 0.25, 0.14, 0.08]
    sig = np.zeros(n, dtype=np.float64)
    for r, d, w in zip(ratios, decays, weights):
        sig += w * np.sin(2.0 * np.pi * base_freq * r * t) * np.exp(-t * d)
    att = np.minimum(1.0, t / 0.012)
    return (sig * att * amp).astype(np.float32)


def _place(buf_l: np.ndarray, buf_r: np.ndarray, start_sec: float, mono: np.ndarray, pan: float = 0.0) -> None:
    i0 = int(round(start_sec * SR))
    if i0 >= len(buf_l) or i0 + len(mono) < 0:
        return
    s0 = max(0, -i0)
    d0 = max(0, i0)
    length = min(len(mono) - s0, len(buf_l) - d0)
    if length <= 0:
        return
    gl = np.sqrt(0.5 * (1.0 - pan))
    gr = np.sqrt(0.5 * (1.0 + pan))
    buf_l[d0:d0 + length] += mono[s0:s0 + length] * gl
    buf_r[d0:d0 + length] += mono[s0:s0 + length] * gr


def _reverb_ir(duration: float = 2.8, seed: int = 123) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    n = int(SR * duration)
    t = np.arange(n, dtype=np.float64) / SR
    env = np.exp(-t * 2.1) * np.minimum(1.0, t / 0.015)
    l = rng.standard_normal(n) * env
    r = rng.standard_normal(n) * env
    l = _lowpass(l, 3200.0)
    r = _lowpass(r, 3200.0)
    l /= (np.sqrt(np.sum(l * l)) + 1e-9)
    r /= (np.sqrt(np.sum(r * r)) + 1e-9)
    return l.astype(np.float32), r.astype(np.float32)


def _apply_stereo_reverb(mono_send_l: np.ndarray, mono_send_r: np.ndarray, wet: float = 0.25) -> tuple[np.ndarray, np.ndarray]:
    ir_l, ir_r = _reverb_ir()
    n = len(mono_send_l)
    nfft = 1 << int(np.ceil(np.log2(n + len(ir_l))))
    Lr = np.fft.irfft(np.fft.rfft(mono_send_l, nfft) * np.fft.rfft(ir_l, nfft), nfft)[:n]
    Rr = np.fft.irfft(np.fft.rfft(mono_send_r, nfft) * np.fft.rfft(ir_r, nfft), nfft)[:n]
    return (mono_send_l + Lr * wet).astype(np.float32), (mono_send_r + Rr * wet).astype(np.float32)


def generate_soundtrack(out_wav: str | Path) -> Path:
    out_wav = Path(out_wav)
    out_wav.parent.mkdir(parents=True, exist_ok=True)

    n = int(SR * DURATION)
    rng = np.random.default_rng(20261225)

    # 预计算逐帧时间轴状态用于 AF 锁定事件与拉焦马达速度
    tl = Timeline()
    frames_t = np.arange(int(DURATION * FPS)) / FPS
    focus_arr = np.zeros(len(frames_t), dtype=np.float64)
    af_lock_arr = np.zeros(len(frames_t), dtype=bool)
    af_mode_arr = []
    for i in range(len(frames_t)):
        st = tl.evaluate(i)
        focus_arr[i] = st.focus_dist
        af_lock_arr[i] = st.af_locked and st.af_mode != "MF"
        af_mode_arr.append(st.af_mode)

    af_lock_times = []
    for i in range(1, len(frames_t)):
        if af_lock_arr[i] and not af_lock_arr[i - 1]:
            af_lock_times.append(float(frames_t[i]))
    print(f"[audio] AF lock events at: {[round(x, 2) for x in af_lock_times]}", flush=True)

    ctrl_t = np.linspace(0.0, DURATION, 1801)
    gust_curve = np.array([gust_at(float(t)) for t in ctrl_t])
    rain_curve = np.array([RAIN_CURVE(float(t)) for t in ctrl_t])
    gust_env = _interp_ctrl(ctrl_t, gust_curve, n)
    rain_env = _interp_ctrl(ctrl_t, rain_curve, n)

    L = np.zeros(n, dtype=np.float32)
    R = np.zeros(n, dtype=np.float32)
    sendL = np.zeros(n, dtype=np.float32)
    sendR = np.zeros(n, dtype=np.float32)

    # 1. 海浪基础声床（低频涌动 + 拍岸浪花高频白沫）
    raw_l = rng.standard_normal(n).astype(np.float32)
    raw_r = rng.standard_normal(n).astype(np.float32)
    surf_low_l = _fft_bandpass(raw_l, 45.0, 380.0)
    surf_low_r = _fft_bandpass(raw_r, 45.0, 380.0)
    hiss_l = _fft_bandpass(raw_l, 900.0, 5200.0)
    hiss_r = _fft_bandpass(raw_r, 900.0, 5200.0)

    t_all = np.arange(n, dtype=np.float32) / SR
    swell = 0.55 + 0.30 * np.sin(2.0 * np.pi * 0.115 * t_all) + 0.15 * np.sin(2.0 * np.pi * 0.173 * t_all + 1.2)
    storm_boost = 1.0 + 0.9 * np.clip(gust_env - 0.5, 0.0, 2.0)
    calm_ending = 1.0 - 0.35 * np.clip((t_all - 80.0) / 9.0, 0.0, 1.0)
    L += (surf_low_l * swell * 0.42 + hiss_l * (swell ** 2.2) * 0.055) * storm_boost * calm_ending
    R += (surf_low_r * swell * 0.42 + hiss_r * (swell ** 2.2) * 0.055) * storm_boost * calm_ending

    # 2. 风（与 gust_at 曲线严格同步）
    wind_l = _fft_bandpass(rng.standard_normal(n).astype(np.float32), 140.0, 1150.0)
    wind_r = _fft_bandpass(rng.standard_normal(n).astype(np.float32), 140.0, 1150.0)
    whistle_l = _fft_bandpass(rng.standard_normal(n).astype(np.float32), 700.0, 1350.0)
    whistle_r = _fft_bandpass(rng.standard_normal(n).astype(np.float32), 700.0, 1350.0)
    wind_amp = 0.025 + 0.14 * np.power(np.clip(gust_env, 0.0, 2.2), 1.7)
    L += wind_l * wind_amp + whistle_l * np.power(np.clip(gust_env - 0.6, 0.0, 2.0), 2.0) * 0.04
    R += wind_r * wind_amp + whistle_r * np.power(np.clip(gust_env - 0.6, 0.0, 2.0), 2.0) * 0.04

    # 3. 雨点（冲激串 + 滤波）
    rain_l = np.zeros(n, dtype=np.float32)
    rain_r = np.zeros(n, dtype=np.float32)
    n_drops = 42000
    drop_t = rng.uniform(42.0, 67.0, n_drops)
    w = np.array([RAIN_CURVE(float(tt)) for tt in drop_t], dtype=np.float64)
    keep = rng.uniform(0.0, 1.0, n_drops) < w
    drop_t = drop_t[keep]
    drop_amp = rng.uniform(0.015, 0.07, len(drop_t)).astype(np.float32)
    idx = (drop_t * SR).astype(np.int64)
    lens = np.minimum(idx + 64, n)
    # 用短指数衰减脉冲核生成稀疏雨声
    kern_t = np.arange(48, dtype=np.float32) / SR
    kern = np.sin(2.0 * np.pi * 2800.0 * kern_t) * np.exp(-kern_t * 420.0)
    for i, a in zip(idx, drop_amp):
        if i + 48 < n:
            rain_l[i:i + 48] += kern * a * rng.uniform(0.5, 1.0)
            rain_r[i:i + 48] += kern * a * rng.uniform(0.5, 1.0)
    rain_hiss_l = _fft_bandpass(rng.standard_normal(n).astype(np.float32), 1800.0, 8000.0) * rain_env * 0.045
    rain_hiss_r = _fft_bandpass(rng.standard_normal(n).astype(np.float32), 1800.0, 8000.0) * rain_env * 0.045
    L += rain_l + rain_hiss_l
    R += rain_r + rain_hiss_r

    # 4. 对焦马达声（振幅与音高随对焦速度变化）
    df = np.abs(np.gradient(np.log(np.maximum(focus_arr, 0.2)))) * FPS
    df_frames = df.tolist()
    df_ctrl_t = np.linspace(0.0, DURATION, len(df_frames))
    speed_env = _interp_ctrl(df_ctrl_t, np.array(df_frames), n)
    speed_s = _lowpass(speed_env, 18.0)
    motor_amp = np.clip(speed_s * 3.2, 0.0, 1.0)
    motor_freq = 1250.0 + 950.0 * np.clip(speed_s * 2.5, 0.0, 1.0)
    phase_m = np.cumsum(motor_freq) * (2.0 * np.pi / SR)
    motor_tone = (np.sin(phase_m) + 0.35 * np.sin(2.0 * phase_m)) * motor_amp * 0.010
    L += motor_tone
    R += motor_tone

    # 5. 机身提示音、快门与 AF 合焦蜂鸣（精确事件时间）
    _place(sendL, sendR, 0.32, _click(0.45), 0.0)          # EVF 开机
    _place(sendL, sendR, 1.35, _click(0.30), -0.1)         # 虹膜开启机械声
    _place(sendL, sendR, 87.15, _click(0.32), 0.1)         # 收光圈机械声
    for t_rec in (5.0, 24.2):
        _place(sendL, sendR, t_rec, _af_beep(False, 1960.0), 0.0)
    for t_stop in (23.0, 65.4, 80.0):
        if t_stop == 65.4:
            # 65.4 处实际未停录（连续高潮录制），只在 65.4 给极轻 MF 切换提示
            continue
        _place(sendL, sendR, t_stop, _beep(1480.0, 0.10, 0.12), 0.0)

    for lt in af_lock_times:
        # 合焦确认双蜂鸣
        _place(sendL, sendR, lt, _af_beep(True, 2250.0), 0.05)
    for t_mf in (64.1,):
        _place(sendL, sendR, t_mf, _beep(1650.0, 0.06, 0.11), 0.0)
    for t_click in (25.6, 28.5, 32.0, 51.0, 53.9, 67.0, 74.0, 79.8):
        _place(sendL, sendR, t_click, _click(0.26), -0.08)

    # 水滴坠落与细小水滴声
    _place(sendL, sendR, 56.52, _water_drop_bloop(520.0, 1650.0, 0.11, 0.32), 0.1)
    sub_n = int(SR * 1.4)
    sub_t = np.arange(sub_n) / SR
    sub = (np.sin(2.0 * np.pi * 42.0 * sub_t) * np.exp(-sub_t * 3.8) * 0.35).astype(np.float32)
    _place(L, R, 56.52, sub, 0.0)
    rng_b = np.random.default_rng(77)
    for _ in range(38):
        tb = rng_b.uniform(44.0, 64.0)
        _place(sendL, sendR, tb, _water_drop_bloop(rng_b.uniform(900, 1700), 2600, 0.05, rng_b.uniform(0.02, 0.06)), rng_b.uniform(-0.6, 0.6))
    _place(sendL, sendR, 71.8, _water_drop_bloop(780.0, 2100.0, 0.09, 0.10), -0.05)

    # 6. 极简环境配乐（长音铺底 + 五度共鸣钟）
    pad_l = np.zeros(n, dtype=np.float32)
    pad_r = np.zeros(n, dtype=np.float32)

    def add_pad_voice(freq: float, t0: float, t1: float, peak_amp: float, pan: float):
        mask = (t_all >= t0) & (t_all <= t1)
        tt = t_all[mask] - t0
        span = t1 - t0
        env = np.maximum(np.sin(np.pi * np.clip(tt / span, 0.0, 1.0)), 0.0) ** 1.4
        ph = 2.0 * np.pi * freq * tt
        voice = (np.sin(ph) * 0.75 + np.sin(ph * 1.003) * 0.25 + 0.18 * np.sin(2.0 * ph)) * env * peak_amp
        # 简单立体声去相关
        pan_l = np.sqrt(0.5 * (1.0 - pan))
        pan_r = np.sqrt(0.5 * (1.0 + pan))
        pad_l[mask] += voice * pan_l
        pad_r[mask] += voice * pan_r

    # 开端 D 小调/五声暗色铺底
    add_pad_voice(73.42, 3.5, 46.0, 0.045, -0.3)    # D2
    add_pad_voice(110.0, 4.0, 46.0, 0.032, 0.3)     # A2
    add_pad_voice(174.61, 8.0, 44.0, 0.018, -0.5)   # F3
    # 风暴紧张低音与不协和张力
    add_pad_voice(69.30, 43.0, 64.0, 0.060, 0.0)    # Db2 半音张力
    add_pad_voice(55.0, 46.0, 63.5, 0.075, 0.0)     # A1 低频压迫
    add_pad_voice(164.81, 48.0, 62.0, 0.030, 0.4)   # E3 摩擦音程
    # 雨后转暖：D 大调 add9 开放五度铺底
    add_pad_voice(73.42, 64.5, 88.0, 0.050, -0.2)   # D2
    add_pad_voice(110.0, 65.0, 88.0, 0.042, 0.2)    # A2
    add_pad_voice(164.81, 66.5, 87.5, 0.030, -0.4)  # E3
    add_pad_voice(185.0, 67.0, 86.5, 0.026, 0.4)    # F#3 大三度明亮感
    add_pad_voice(220.0, 69.0, 86.0, 0.022, 0.0)    # A3

    pad_l = _lowpass(pad_l, 900.0)
    pad_r = _lowpass(pad_r, 900.0)
    L += pad_l
    R += pad_r
    sendL += pad_l * 0.8
    sendR += pad_r * 0.8

    # 钟琴/颂钵泛音事件
    bell_events = [
        (1.5, 293.66, 5.5, 0.075),
        (38.65, 440.0, 5.0, 0.060),
        (56.52, 146.83, 7.0, 0.105),
        (71.8, 587.33, 5.5, 0.055),
        (75.0, 880.0, 5.0, 0.035),
        (85.4, 440.0, 4.4, 0.055),
    ]
    for tb, fb, dur, amp in bell_events:
        b = _bell(fb, dur, amp)
        _place(sendL, sendR, tb, b, -0.2)
        _place(sendL, sendR, tb + 0.04, b * 0.6, 0.3)

    L, R = _apply_stereo_reverb(L + sendL, R + sendR, wet=0.32)

    # 7. 淡入淡出与母线限幅
    fade_in = np.minimum(1.0, t_all / 0.4)
    fade_out = np.clip((DURATION - t_all) / 1.4, 0.0, 1.0)
    master_env = fade_in * fade_out
    L *= master_env
    R *= master_env

    drive = 1.25
    L = np.nan_to_num(np.tanh(L * drive) / np.tanh(drive), nan=0.0, posinf=0.0, neginf=0.0)
    R = np.nan_to_num(np.tanh(R * drive) / np.tanh(drive), nan=0.0, posinf=0.0, neginf=0.0)
    peak = max(float(np.max(np.abs(L))), float(np.max(np.abs(R))), 1e-6)
    scale = 0.89 / peak
    inter = np.empty(n * 2, dtype=np.int16)
    inter[0::2] = np.clip(L * scale * 32767.0, -32768, 32767).astype(np.int16)
    inter[1::2] = np.clip(R * scale * 32767.0, -32768, 32767).astype(np.int16)

    with wave.open(str(out_wav), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(inter.tobytes())
    rms = float(np.sqrt(np.mean((inter.astype(np.float32) / 32768.0) ** 2)))
    print(f"[audio] wrote {out_wav} ({DURATION}s, {SR}Hz stereo), rms={rms:.4f}", flush=True)
    return out_wav
