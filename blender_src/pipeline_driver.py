"""Blender Cycles 分段渲染 + EVF 封装 + FFmpeg 拼接混流总驱动（支持断点续渲）。"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import imageio_ffmpeg
import moderngl
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from blender_src.post_wrap import BlenderEVFWrapper, OW, OH
from src.timeline import FPS, DURATION

BLENDER_EXE = ROOT / "tools" / "blender" / "blender-4.2.23-windows-x64" / "blender.exe"
BUILD_SCRIPT = ROOT / "blender_src" / "build_and_render.py"

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass


def run_blender(start: int | None = None, end: int | None = None, frame_list: str | None = None,
                out_dir: Path | None = None, rw: int = 800, rh: int = 450, samples: int = 10,
                save_blend: str | None = None, tag: str = "f") -> None:
    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [str(BLENDER_EXE), "-b", "--factory-startup", "-P", str(BUILD_SCRIPT), "--",
           "--out", str(out_dir), "--width", str(rw), "--height", str(rh),
           "--samples", str(samples), "--tag", tag]
    if frame_list is not None:
        cmd += ["--frame-list", frame_list]
    else:
        cmd += ["--start", str(start), "--end", str(end)]
    if save_blend:
        cmd += ["--save-blend", str(Path(save_blend).resolve())]

    t0 = time.time()
    proc = subprocess.Popen(cmd, cwd=str(ROOT), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, encoding="utf-8", errors="replace", bufsize=1)
    log_path = out_dir / f"blender_{tag}_{start}_{end}.log"
    with open(log_path, "w", encoding="utf-8") as lf:
        for line in proc.stdout:
            lf.write(line)
            if line.startswith("[BLENDER_FRAME]") or "yellow blooms" in line or "saved .blend" in line:
                print("  " + line.strip(), flush=True)
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"Blender failed rc={rc}, see {log_path}")
    print(f"[driver] Blender batch done in {(time.time()-t0):.1f}s -> {out_dir}", flush=True)


def make_ffmpeg_seg(seg_path: Path) -> subprocess.Popen:
    ff = imageio_ffmpeg.get_ffmpeg_exe()
    cmd = [ff, "-y", "-loglevel", "error",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{OW}x{OH}", "-r", str(FPS),
           "-i", "pipe:0", "-an", "-c:v", "libx264", "-preset", "fast", "-crf", "18",
           "-pix_fmt", "yuv420p", "-profile:v", "high", "-level", "4.1",
           "-g", "48", "-keyint_min", "24", "-sc_threshold", "0",
           "-video_track_timescale", "24000",
           "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709",
           str(seg_path)]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)


def cmd_preview() -> None:
    frames = [110, 580, 915, 1230, 1720, 2040]
    raw_dir = ROOT / "build" / "blender_raw_preview"
    run_blender(frame_list=",".join(map(str, frames)), out_dir=raw_dir, rw=800, rh=450, samples=10)
    ctx = moderngl.create_standalone_context(require=430)
    wrap = BlenderEVFWrapper(ctx, 800, 450)
    out_dir = ROOT / "output" / "blender_preview"
    out_dir.mkdir(parents=True, exist_ok=True)
    hist = None
    for f in frames:
        meta = json.loads((raw_dir / f"f_{f:05d}.json").read_text(encoding="utf-8"))
        arr, hist = wrap.wrap(raw_dir / f"f_{f:05d}.png", meta, hist)
        from PIL import Image
        Image.fromarray(arr).save(out_dir / f"evf_{f:05d}.png")
        print(f"[preview] wrapped frame {f} render_sec={meta.get('render_sec'):.2f}s", flush=True)


def cmd_render() -> None:
    seg_root = ROOT / "build" / "blender_segments"
    seg_root.mkdir(parents=True, exist_ok=True)
    raw_root = ROOT / "build" / "blender_raw"
    raw_root.mkdir(parents=True, exist_ok=True)

    ctx = moderngl.create_standalone_context(require=430)
    wrap = BlenderEVFWrapper(ctx, 800, 450)

    segments = [(i * 180, (i + 1) * 180) for i in range(12)]
    hist_file = seg_root / "hist.npy"
    t_start_all = time.time()

    for i, (a, b) in enumerate(segments):
        seg_mp4 = seg_root / f"seg_{i:02d}.mp4"
        done_file = seg_root / f"seg_{i:02d}.done.json"
        if done_file.exists() and seg_mp4.exists():
            meta = json.loads(done_file.read_text(encoding="utf-8"))
            if meta.get("size") == seg_mp4.stat().st_size and meta.get("frames") == b - a:
                print(f"[driver] skip completed segment {i} [{a},{b})", flush=True)
                continue

        raw_dir = raw_root / f"s{i:02d}"
        if raw_dir.exists():
            shutil.rmtree(raw_dir)
        save_blend = str(ROOT / "output" / "视焦_Cycles_Scene.blend") if i == 0 else None
        print(f"[driver] === Segment {i+1}/{len(segments)} [{a},{b}) rendering in Cycles ===", flush=True)
        run_blender(start=a, end=b, out_dir=raw_dir, rw=800, rh=450, samples=10, save_blend=save_blend)

        # 检查齐全
        for f in range(a, b):
            if not (raw_dir / f"f_{f:05d}.png").exists():
                raise FileNotFoundError(f"Missing rendered frame {f}")

        hist = np.load(hist_file) if hist_file.exists() else None
        ff_proc = make_ffmpeg_seg(seg_mp4)
        t_w = time.time()
        try:
            for f in range(a, b):
                meta = json.loads((raw_dir / f"f_{f:05d}.json").read_text(encoding="utf-8"))
                arr, hist = wrap.wrap(raw_dir / f"f_{f:05d}.png", meta, hist)
                ff_proc.stdin.write(arr.tobytes())
        finally:
            if ff_proc.stdin and not ff_proc.stdin.closed:
                ff_proc.stdin.close()
        err = ff_proc.stderr.read().decode("utf-8", errors="replace") if ff_proc.stderr else ""
        rc = ff_proc.wait()
        if rc != 0:
            raise RuntimeError(f"Wrapper FFmpeg failed rc={rc}: {err}")
        np.save(hist_file, hist)
        done_file.write_text(json.dumps({"frames": b - a, "size": seg_mp4.stat().st_size}), encoding="utf-8")
        shutil.rmtree(raw_dir)  # 清理已编码的原始 PNG，保持工作区精简
        print(f"[driver] Segment {i} wrapped & encoded in {time.time()-t_w:.1f}s -> {seg_mp4.name} "
              f"(total elapsed {(time.time()-t_start_all)/60:.1f} min)", flush=True)

    # 无损拼接 + 音轨混流
    ff = imageio_ffmpeg.get_ffmpeg_exe()
    concat_txt = seg_root / "concat.txt"
    concat_txt.write_text("\n".join(f"file '{(seg_root / f'seg_{i:02d}.mp4').as_posix()}'" for i in range(len(segments))) + "\n", encoding="utf-8")
    audio = ROOT / "output" / "audio.wav"
    final_mp4 = ROOT / "output" / "视焦_BlenderCycles_90s.mp4"
    cmd = [ff, "-y", "-loglevel", "warning",
           "-f", "concat", "-safe", "0", "-i", str(concat_txt), "-i", str(audio),
           "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
           "-ar", "48000", "-t", str(DURATION), "-movflags", "+faststart", str(final_mp4)]
    res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if res.returncode != 0:
        raise RuntimeError(f"Final assemble failed: {res.stderr}")
    ascii_copy = ROOT / "output" / "shijiao_blender_cycles_90s.mp4"
    shutil.copyfile(final_mp4, ascii_copy)
    print(f"[driver] ALL DONE -> {final_mp4} ({final_mp4.stat().st_size/1e6:.2f} MB)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preview", action="store_true")
    ap.add_argument("--render", action="store_true")
    args = ap.parse_args()
    if args.preview:
        cmd_preview()
    if args.render:
        cmd_render()


if __name__ == "__main__":
    main()
