"""成片端到端验收：帧数、时长、音视频流、音量、逐秒亮度分布、抽帧分镜图。"""
from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent


def main(mp4_path: str | None = None):
    ff = imageio_ffmpeg.get_ffmpeg_exe()
    mp4 = Path(mp4_path) if mp4_path else ROOT / "output" / "视焦_90s.mp4"
    assert mp4.exists(), f"File not found: {mp4}"

    info = subprocess.run([ff, "-hide_banner", "-i", str(mp4)], capture_output=True, text=True, encoding="utf-8", errors="replace")
    print("=== ffmpeg stream info ===")
    for line in info.stderr.splitlines():
        if "Duration" in line or "Stream #" in line:
            print(line.strip())

    # 全片解码计数
    dec = subprocess.run([ff, "-hide_banner", "-i", str(mp4), "-map", "0:v:0", "-f", "null", "-"],
                         capture_output=True, text=True, encoding="utf-8", errors="replace")
    frames_m = re.findall(r"frame=\s*(\d+)", dec.stderr)
    decoded_frames = int(frames_m[-1]) if frames_m else -1
    print(f"[verify] decoded video frames = {decoded_frames} (expected 2160)")
    assert decoded_frames == 2160, f"Unexpected frame count {decoded_frames}"

    # 音量检测
    vol = subprocess.run([ff, "-hide_banner", "-i", str(mp4), "-map", "0:a:0", "-af", "volumedetect", "-f", "null", "-"],
                         capture_output=True, text=True, encoding="utf-8", errors="replace")
    for line in vol.stderr.splitlines():
        if "mean_volume" in line or "max_volume" in line:
            print("[verify][audio]", line.strip())

    # 每秒亮度扫描（1 fps 抽帧缩略图）
    ow, oh = 320, 180
    raw = subprocess.run([
        ff, "-loglevel", "error", "-i", str(mp4), "-vf", f"fps=1,scale={ow}:{oh}",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"
    ], capture_output=True, check=True)
    arr = np.frombuffer(raw.stdout, dtype=np.uint8).reshape(-1, oh, ow, 3)
    means = arr.mean(axis=(1, 2, 3))
    print(f"[verify] per-second luma means ({len(means)} samples): min={means.min():.1f} median={np.median(means):.1f} max={means.max():.1f}")
    print("[verify] darkest 6 seconds:", [(int(i), round(float(means[i]), 1)) for i in np.argsort(means)[:6]])

    # 从成片抽取 12 个关键帧生成最终分镜总览图
    key_secs = [2.0, 8.75, 14.4, 24.2, 29.2, 38.2, 45.8, 52.0, 60.2, 69.4, 75.0, 85.2]
    out_kf = ROOT / "output" / "keyframes"
    out_kf.mkdir(parents=True, exist_ok=True)
    font = ImageFont.truetype(str(ROOT / "assets" / "fonts" / "Roboto.ttf"), 22)
    thumbs = []
    for i, sec in enumerate(key_secs):
        png = out_kf / f"key_{i:02d}_{sec:05.2f}s.png"
        subprocess.run([ff, "-y", "-loglevel", "error", "-ss", f"{sec:.3f}", "-i", str(mp4),
                        "-frames:v", "1", str(png)], check=True)
        im = Image.open(png).convert("RGB")
        th = im.resize((640, 360), Image.Resampling.LANCZOS)
        d = ImageDraw.Draw(th)
        d.rectangle([0, 330, 640, 360], fill=(0, 0, 0))
        d.text((10, 334), f"FINAL MP4  t = {sec:05.2f}s", font=font, fill=(235, 235, 235))
        thumbs.append(th)
    sheet = Image.new("RGB", (1920, 1440), (12, 12, 14))
    for i, th in enumerate(thumbs):
        sheet.paste(th, ((i % 3) * 640, (i // 3) * 360))
    sheet.save(ROOT / "output" / "storyboard.jpg", quality=92)
    print(f"[verify] storyboard from final MP4 saved: {ROOT / 'output' / 'storyboard.jpg'}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
