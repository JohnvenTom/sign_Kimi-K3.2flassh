#!/usr/bin/env python
"""《视焦》总调度入口：预览分镜、测速、音效合成、分段断点续渲、拼接混流。"""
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
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.timeline import Timeline, FPS, DURATION, TOTAL_FRAMES
from src.scene_renderer import SceneRenderer
from src.post_pipeline import PhysicalPostPipeline
from src.ui_link import EVFOverlay
from src.audio import generate_soundtrack

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

DEFAULT_FRAMES = [72, 210, 345, 580, 700, 915, 1100, 1355, 1445, 1665, 1800, 2080]


def load_cfg(path: str = "config.json") -> dict:
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def make_engine(cfg: dict):
    ctx = moderngl.create_standalone_context(require=430)
    ctx.disable(moderngl.DEPTH_TEST)
    ctx.disable(moderngl.BLEND)
    sr = SceneRenderer(ctx, cfg)
    pp = PhysicalPostPipeline(ctx, cfg)
    ui = EVFOverlay(int(cfg["output_width"]), int(cfg["output_height"]))
    tl = Timeline()
    return ctx, sr, pp, ui, tl


def render_frame(sr, pp, ui, tl, hist, f: int):
    st = tl.evaluate(f)
    sr.render(st)
    osd = ui.draw(st, hist)
    arr = pp.render(st, sr.tex_scene, osd)
    hist = ui.compute_histogram(arr)
    return arr, hist, st


def cmd_preview(cfg: dict, frames: list[int]) -> None:
    out_dir = ROOT / "output" / "preview"
    out_dir.mkdir(parents=True, exist_ok=True)
    _, sr, pp, ui, tl = make_engine(cfg)
    hist = None
    thumbs = []
    font = ImageFont.truetype(str(ROOT / "assets" / "fonts" / "Roboto.ttf"), 22)
    t_all = time.time()
    for f in frames:
        arr, hist, st = render_frame(sr, pp, ui, tl, hist, f)
        Image.fromarray(arr).save(out_dir / f"story_{f:04d}.png")
        th = Image.fromarray(arr).resize((640, 360), Image.Resampling.LANCZOS)
        d = ImageDraw.Draw(th)
        d.rectangle([0, 330, 640, 360], fill=(0, 0, 0))
        d.text((10, 334), f"t = {st.t:05.2f}s   F{f:04d}   {st.af_mode}   F{st.f_number:.1f}   ISO {int(round(st.iso))}   x{st.magnify:.1f}",
               font=font, fill=(235, 235, 235))
        thumbs.append(th)
    sheet = Image.new("RGB", (1920, 1440), (12, 12, 14))
    for i, th in enumerate(thumbs[:12]):
        sheet.paste(th, ((i % 3) * 640, (i // 3) * 360))
    sheet.save(ROOT / "output" / "storyboard.jpg", quality=92)
    print(f"[preview] rendered {len(frames)} frames + storyboard.jpg in {time.time()-t_all:.1f}s", flush=True)


def cmd_benchmark(cfg: dict) -> None:
    _, sr, pp, ui, tl = make_engine(cfg)
    hist = None
    samples = [24, 210, 580, 700, 915, 1230, 1445, 1800]
    t_scene_sum = 0.0
    t_all_sum = 0.0
    for f in samples:
        st = tl.evaluate(f)
        t0 = time.perf_counter()
        sr.render(st)
        t1 = time.perf_counter()
        osd = ui.draw(st, hist)
        arr = pp.render(st, sr.tex_scene, osd)
        hist = ui.compute_histogram(arr)
        t2 = time.perf_counter()
        t_scene_sum += (t1 - t0)
        t_all_sum += (t2 - t0)
        print(f"[bench] f={f:4d} t={st.t:5.2f}s scene={1000*(t1-t0):6.1f}ms post+osd+read={1000*(t2-t1):6.1f}ms total={1000*(t2-t0):6.1f}ms", flush=True)
    avg = t_all_sum / len(samples)
    print(f"[bench] avg {avg*1000:.1f} ms/frame -> est full 2160 frames = {avg*2160/60:.1f} min", flush=True)


def _start_ffmpeg_pipe(cfg: dict, out_mp4: Path) -> subprocess.Popen:
    ff = imageio_ffmpeg.get_ffmpeg_exe()
    ow, oh = int(cfg["output_width"]), int(cfg["output_height"])
    cmd = [
        ff, "-y", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{ow}x{oh}", "-r", str(FPS),
        "-i", "pipe:0", "-an",
        "-c:v", "libx264", "-preset", str(cfg.get("x264_preset", "fast")),
        "-crf", str(cfg.get("crf", 18)),
        "-pix_fmt", "yuv420p", "-profile:v", "high", "-level", "4.1",
        "-g", "48", "-keyint_min", "24", "-sc_threshold", "0",
        "-video_track_timescale", "24000",
        "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709",
        str(out_mp4),
    ]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)


def render_range(cfg: dict, f0: int, f1: int, out_mp4: Path, hist_file: Path | None = None) -> None:
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    _, sr, pp, ui, tl = make_engine(cfg)
    hist = None
    if hist_file is not None and hist_file.exists():
        hist = np.load(hist_file)

    proc = _start_ffmpeg_pipe(cfg, out_mp4)
    t_start = time.time()
    n_total = f1 - f0
    try:
        for idx, f in enumerate(range(f0, f1)):
            arr, hist, st = render_frame(sr, pp, ui, tl, hist, f)
            proc.stdin.write(arr.tobytes())
            if (idx + 1) % 24 == 0 or idx == 0 or idx == n_total - 1:
                elapsed = time.time() - t_start
                fps = (idx + 1) / max(elapsed, 1e-6)
                eta_min = (n_total - idx - 1) / max(fps, 1e-3) / 60.0
                print(f"[render] {out_mp4.name} frame {f+1}/{f1} ({(idx+1)/n_total*100:5.1f}%) "
                      f"t={st.t:5.2f}s | {fps:.2f} fps | elapsed {elapsed/60:.1f}m | ETA {eta_min:.1f}m", flush=True)
    except BrokenPipeError:
        err = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
        raise RuntimeError(f"FFmpeg pipe broken: {err}")
    finally:
        if proc.stdin and not proc.stdin.closed:
            try:
                proc.stdin.close()
            except Exception:
                pass
    err = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"FFmpeg exited rc={rc}: {err}")
    if hist_file is not None:
        np.save(hist_file, hist)
    done_file = out_mp4.with_suffix(".done.json")
    done_file.write_text(json.dumps({"f0": f0, "f1": f1, "frames": f1 - f0, "size": out_mp4.stat().st_size}), encoding="utf-8")
    print(f"[render] segment complete: {out_mp4} ({out_mp4.stat().st_size/1e6:.1f} MB)", flush=True)


def assemble(cfg: dict) -> Path:
    ff = imageio_ffmpeg.get_ffmpeg_exe()
    seg_dir = ROOT / "build" / "segments"
    segs = [seg_dir / f"seg_{i:02d}_{a}_{b}.mp4" for i, (a, b) in enumerate(cfg["segments"])]
    for s in segs:
        if not s.exists():
            raise FileNotFoundError(f"Missing segment: {s}")
    concat_file = seg_dir / "concat.txt"
    lines = [f"file '{p.as_posix()}'" for p in segs]
    concat_file.write_text("\n".join(lines) + "\n", encoding="utf-8")

    audio_wav = ROOT / "output" / "audio.wav"
    if not audio_wav.exists():
        generate_soundtrack(audio_wav)

    final_mp4 = ROOT / "output" / "视焦_90s.mp4"
    cmd = [
        ff, "-y", "-loglevel", "warning",
        "-f", "concat", "-safe", "0", "-i", str(concat_file),
        "-i", str(audio_wav),
        "-map", "0:v:0", "-map", "1:a:0",
        "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-ar", "48000",
        "-t", "90", "-movflags", "+faststart", str(final_mp4),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if res.returncode != 0:
        raise RuntimeError(f"Assemble failed: {res.stderr}")
    ascii_copy = ROOT / "output" / "shijiao_focus_90s.mp4"
    shutil.copyfile(final_mp4, ascii_copy)
    print(f"[assemble] final video: {final_mp4} ({final_mp4.stat().st_size/1e6:.2f} MB)", flush=True)
    print(f"[assemble] ascii copy : {ascii_copy}", flush=True)
    return final_mp4


def main():
    ap = argparse.ArgumentParser(description="《视焦》EVF 实验短片渲染器")
    ap.add_argument("--config", default="config.json")
    ap.add_argument("--preview", nargs="*", type=int, default=None, help="渲染指定帧号的分镜预览 PNG 与分镜拼图")
    ap.add_argument("--benchmark", action="store_true")
    ap.add_argument("--audio", action="store_true")
    ap.add_argument("--render", action="store_true", help="按 config.json segments 渲染全部片段（自动跳过已完成片段）")
    ap.add_argument("--force", action="store_true", help="强制重渲已完成的片段")
    ap.add_argument("--start-frame", type=int, default=None)
    ap.add_argument("--end-frame", type=int, default=None)
    ap.add_argument("--assemble", action="store_true")
    args = ap.parse_args()

    cfg = load_cfg(args.config)

    if args.preview is not None:
        frames = args.preview if len(args.preview) > 0 else DEFAULT_FRAMES
        cmd_preview(cfg, frames)

    if args.benchmark:
        cmd_benchmark(cfg)

    if args.audio:
        generate_soundtrack(ROOT / "output" / "audio.wav")

    if args.render:
        if args.start_frame is not None and args.end_frame is not None:
            render_range(cfg, args.start_frame, args.end_frame, ROOT / "build" / f"test_{args.start_frame}_{args.end_frame}.mp4")
        else:
            t_all = time.time()
            for i, (a, b) in enumerate(cfg["segments"]):
                seg_dir = ROOT / "build" / "segments"
                seg_dir.mkdir(parents=True, exist_ok=True)
                seg_path = seg_dir / f"seg_{i:02d}_{a}_{b}.mp4"
                done_path = seg_path.with_suffix(".done.json")
                if done_path.exists() and seg_path.exists() and not args.force:
                    meta = json.loads(done_path.read_text(encoding="utf-8"))
                    if meta.get("frames") == b - a and seg_path.stat().st_size == meta.get("size"):
                        print(f"[render] skip completed {seg_path.name}", flush=True)
                        continue
                render_range(cfg, a, b, seg_path, seg_dir / "hist.npy")
            print(f"[render] all segments finished in {(time.time()-t_all)/60:.1f} min", flush=True)
            assemble(cfg)

    if args.assemble and not args.render:
        assemble(cfg)


if __name__ == "__main__":
    main()
