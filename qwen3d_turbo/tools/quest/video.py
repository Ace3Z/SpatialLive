"""Narrated progress video for the Quest experiments (tools/quest_experiments.py, tools/quest/report.py).

    python tools/quest/video.py --data <dataset root> --exp outputs/quest_exp --spec video.json --out <dir>

The spec is a list of segments, each {"audio": narration file, "visual": {...}}, visual one of
  {"kind": "card", "title", "lines": [...], "image": optional path, "eyebrow": optional}
  {"kind": "card", ..., "images": [{"path", "caption"}, ...], "cols": n}  a grid of captioned pictures instead of "image"
  {"kind": "walk", "sequence", "queries": [...], "title", "step": 2}   reference masks filled on every step-th frame
  {"kind": "clip", "path", "title"}                                    an existing video, letterboxed
  {"kind": "clip", "paths": [...], "title", "cols": 2, "caption"}       videos in a grid, slowed (up to 2x) to the narration
A segment lasts as long as its narration plus a pause; a walk or clip is slowed, sped up or cut to fit.
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from quest_experiments import Sequence, render_depth  # noqa: E402

W, H, FPS = 1920, 1080, 30
BG, INK, MUTED, ACCENT = (20, 24, 33), (238, 236, 230), (170, 176, 188), (255, 170, 60)
COLOURS = [(255, 64, 200), (60, 200, 255), (255, 200, 40), (120, 230, 110), (255, 120, 60)]
FONT_DIR = Path.home() / ".local/tools/fonts"


def font(size, bold=False):
    return ImageFont.truetype(str(FONT_DIR / ("Ubuntu-B.ttf" if bold else "Ubuntu-R.ttf")), size)


def wrap(draw, text, f, width):
    words, lines, cur = text.split(), [], ""
    for w in words:
        t = (cur + " " + w).strip()
        if draw.textlength(t, font=f) <= width:
            cur = t
        else:
            lines.append(cur)
            cur = w
    return lines + [cur] if cur else lines


def card(v):
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    y = 120
    if v.get("eyebrow"):
        d.text((140, y), v["eyebrow"].upper(), font=font(36, True), fill=ACCENT)
        y += 72
    tf = font(96 if not (v.get("image") or v.get("images")) else 72, True)
    for line in wrap(d, v["title"], tf, W - 280):
        d.text((140, y), line, font=tf, fill=INK)
        y += int(tf.size * 1.18)
    y += 50
    pictures = v.get("image") or v.get("images")
    f = font(50 if not pictures else 42)
    text_h = sum(len(wrap(d, line, f, W - 340)) * int(f.size * 1.3) + 16 for line in v.get("lines", []))
    if v.get("image"):
        pic = Image.open(v["image"]).convert("RGB")
        room_h = H - y - 100 - text_h
        s = min((W - 280) / pic.width, room_h / pic.height)
        pic = pic.resize((int(pic.width * s), int(pic.height * s)), Image.LANCZOS)
        img.paste(pic, ((W - pic.width) // 2, y))
        y += pic.height + 30
    elif v.get("images"):
        y = image_grid(img, d, v["images"], v.get("cols", len(v["images"])), y, H - y - 100 - text_h) + 30
    for line in v.get("lines", []):
        for i, part in enumerate(wrap(d, line, f, W - 340)):
            if i == 0:
                d.ellipse([140, y + f.size // 2 - 4, 156, y + f.size // 2 + 12], fill=ACCENT)
            d.text((190, y), part, font=f, fill=INK if not pictures else MUTED)
            y += int(f.size * 1.3)
        y += 16
    return img


def image_grid(img, d, items, cols, y, room_h):
    """Paste captioned pictures in rows of `cols` into the box (140..W-140, y..y+room_h), top-aligned; returns the new y."""
    rows = -(-len(items) // cols)
    gap, cf = 28, font(30)
    cell_w = (W - 280 - gap * (cols - 1)) / cols
    cap_h = max(len(wrap(d, it.get("caption", ""), cf, cell_w)) for it in items) * 38
    cell_h = (room_h - gap * (rows - 1)) / rows - cap_h - 8
    pics = []
    for it in items:
        pic = Image.open(it["path"]).convert("RGB")
        s = min(cell_w / pic.width, cell_h / pic.height)
        pics.append(pic.resize((int(pic.width * s), int(pic.height * s)), Image.LANCZOS))
    for r in range(rows):
        row = list(zip(pics, items))[r * cols:(r + 1) * cols]
        rh = max(pic.height for pic, _ in row)
        for c, (pic, it) in enumerate(row):
            x0 = 140 + c * (cell_w + gap)
            img.paste(pic, (int(x0 + (cell_w - pic.width) / 2), int(y + (rh - pic.height) / 2)))
            for j, part in enumerate(wrap(d, it.get("caption", ""), cf, cell_w)):
                d.text((x0 + (cell_w - d.textlength(part, font=cf)) / 2, y + rh + 8 + j * 38), part, font=cf,
                       fill=it.get("colour", INK))
        y += rh + 8 + cap_h + gap
    return int(y - gap)


def side_panel(v, colours):
    """Right-hand panel of a walk: title and colour legend."""
    panel = Image.new("RGB", (W - H, H), BG)
    d = ImageDraw.Draw(panel)
    y = 90
    d.text((60, y), v.get("eyebrow", "Reference masks").upper(), font=font(28, True), fill=ACCENT)
    y += 56
    for line in wrap(d, v["title"], font(56, True), W - H - 110):
        d.text((60, y), line, font=font(56, True), fill=INK)
        y += 68
    y += 40
    for q, c in zip(v["queries"], colours):
        d.rectangle([60, y + 6, 100, y + 46], fill=c)
        d.text((124, y), q, font=font(42), fill=INK)
        note = v.get("notes", {}).get(q)
        if note:
            d.text((124, y + 52), note, font=font(30), fill=MUTED)
            y += 44
        y += 74
    d.text((60, H - 120), "Masks from the 32-view reference run, filled along", font=font(26), fill=MUTED)
    d.text((60, H - 86), "the observed depth. Playback 2x.", font=font(26), fill=MUTED)
    return panel


def walk_frames(data, exp, v):
    """Every step-th frame of the walk with the reference masks of v["queries"] filled in, as 1920x1080 images."""
    from scipy.spatial import cKDTree
    import cv2
    seq = Sequence(data / v["sequence"])
    m = np.load(exp / "reference" / f"{v['sequence']}__ref" / "masks.npz")
    pts = m["coords"]
    allq = list(m["queries"])
    masks = [m["probs"][allq.index(q)][0] > 0.5 for q in v["queries"]]
    tree = cKDTree(pts)
    size = 720
    K = seq.K(size)
    rows = {int(r["video_frame"]): i for i, r in enumerate(seq.rows)}
    colours = COLOURS[:len(masks)]
    panel = side_panel(v, colours)
    step = v.get("step", 2)
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(seq.root / "rgb" / "left.mp4"), "-vf", f"scale={size}:{size}",
                          "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                         capture_output=True, check=True).stdout
    video = np.frombuffer(raw, np.uint8).reshape(-1, size, size, 3)
    for vf in range(0, len(video), step):
        if vf not in rows:
            continue
        i = rows[vf]
        T = seq.T[i]
        did = seq.nearest_depth(int(seq.rows[i]["timestamp_ns"]))
        depth = render_depth(seq.depth_points(did), T, K, size, K[0, 0] / float(seq.depth[did]["fx"]) * 1.5)
        out = video[vf].astype(np.float32).copy()
        yy, xx = np.nonzero(depth)
        z = depth[yy, xx]
        cam = np.stack([(xx - K[0, 2]) / K[0, 0] * z, (yy - K[1, 2]) / K[1, 1] * z, z], 1)
        dist, idx = tree.query(cam @ T[:3, :3].T + T[:3, 3], k=1, distance_upper_bound=0.06)
        ok = np.isfinite(dist)
        for mask, c in zip(masks, colours):
            pm = np.zeros((size, size), np.uint8)
            pm[yy[ok], xx[ok]] = mask[idx[ok]]
            pm = cv2.morphologyEx(pm, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
            sel = pm > 0
            out[sel] = 0.45 * out[sel] + 0.55 * np.array(c, np.float32)
            contours, _ = cv2.findContours(pm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(out, contours, -1, tuple(float(x) for x in c), 2)
        frame = Image.new("RGB", (W, H), BG)
        frame.paste(Image.fromarray(np.clip(out, 0, 255).astype(np.uint8)).resize((H, H), Image.BILINEAR), (0, 0))
        frame.paste(panel, (H, 0))
        yield frame


def duration(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
                         capture_output=True, text=True, check=True).stdout
    return float(out.strip())


ENC = ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-preset", "medium", "-r", str(FPS),
       "-c:a", "aac", "-b:a", "160k", "-ar", "48000", "-ac", "2"]


def esc(text):
    """Text for an ffmpeg drawtext value inside single quotes."""
    return text.replace("\\", "").replace(":", "\\:").replace("'", "\u2019").replace(",", "\\,")


def grid_clip(v, audio, length, afilter, out):
    """ffmpeg command: videos in a grid under the title, slowed (at most 2x) so the longest spans the narration."""
    paths, cols = v["paths"], v.get("cols", 2)
    rows = -(-len(paths) // cols)
    longest = max(duration(p) for p in paths)
    slow = min(2.0, max(1.0, length / longest))
    box_w, box_h = W - 280, H - 260 - (70 if v.get("caption") else 0)
    cw, ch = 640, 480
    s = min(box_w / (cols * cw + (cols - 1) * 16), box_h / (rows * ch + (rows - 1) * 16))
    cw, ch, g = int(cw * s) // 2 * 2, int(ch * s) // 2 * 2, int(16 * s)
    parts, layout = [], []
    for k, _ in enumerate(paths):
        parts.append(f"[{k}:v]scale={cw}:{ch},setpts={slow:.4f}*PTS,fps={FPS},tpad=stop_mode=clone:stop_duration={length}[v{k}]")
        r, c = divmod(k, cols)
        layout.append(f"{c * (cw + g)}_{r * (ch + g)}")
    gh = rows * ch + (rows - 1) * g
    font_b, font_r = FONT_DIR / "Ubuntu-B.ttf", FONT_DIR / "Ubuntu-R.ttf"
    inputs_v = "".join(f"[v{k}]" for k in range(len(paths)))
    stack = f"xstack=inputs={len(paths)}:layout={'|'.join(layout)}:fill=0x141821," if len(paths) > 1 else ""
    chain = (f"{inputs_v}{stack}pad={W}:{H}:(ow-iw)/2:230:color=0x141821,"
             f"drawtext=fontfile={font_b}:text='{esc(v.get('title', ''))}':fontcolor=0xEEECE6:fontsize=60:x=140:y=110")
    if v.get("caption"):
        chain += (f",drawtext=fontfile={font_r}:text='{esc(v['caption'])}':fontcolor=0xAAB0BC:fontsize=34:"
                  f"x=(w-text_w)/2:y={230 + gh + 30}")
    graph = ";".join(parts) + ";" + chain + "[vout]"
    inputs = [x for p in paths for x in ("-i", str(p))]
    return ["ffmpeg", "-y", "-v", "error", *inputs, "-i", str(audio), "-filter_complex", graph, "-map", "[vout]",
            "-map", f"{len(paths)}:a", *afilter, "-t", f"{length:.3f}", *ENC, str(out)]


def segment(i, seg, args, work):
    audio = Path(seg["audio"])
    length = duration(audio) + seg.get("pause", 0.8)
    v = seg["visual"]
    out = work / f"seg{i:02d}.mp4"
    afilter = ["-af", f"apad=whole_dur={length}"]
    if v["kind"] == "card":
        png = work / f"seg{i:02d}.png"
        card(v).save(png)
        cmd = ["ffmpeg", "-y", "-v", "error", "-loop", "1", "-framerate", str(FPS), "-i", str(png), "-i", str(audio),
               *afilter, "-t", f"{length:.3f}", *ENC, str(out)]
    elif v["kind"] == "walk":
        fdir = work / f"seg{i:02d}_frames"
        fdir.mkdir(exist_ok=True)
        n = 0
        for n, frame in enumerate(walk_frames(args.data, args.exp, v), 1):
            frame.save(fdir / f"{n:05d}.jpg", quality=92)
        # Natural walk speed is 30 fps / step; stretch or squeeze to the narration if they differ much.
        rate = max(FPS / v.get("step", 2) * 0.75, min(FPS, n / length))
        cmd = ["ffmpeg", "-y", "-v", "error", "-framerate", f"{rate:.4f}", "-i", str(fdir / "%05d.jpg"), "-i", str(audio),
               *afilter, "-vf", f"tpad=stop_mode=clone:stop_duration={length}", "-t", f"{length:.3f}", *ENC, str(out)]
    elif v["kind"] == "clip" and v.get("paths"):
        cmd = grid_clip(v, audio, length, afilter, out)
    elif v["kind"] == "clip":
        title = v.get("title", "").replace(":", "\\:").replace("'", "")
        vf = (f"scale={W}:-2,pad={W}:{H}:(ow-iw)/2:(oh-ih)/2+60:color=0x141821,"
              f"drawtext=fontfile={FONT_DIR / 'Ubuntu-B.ttf'}:text='{title}':fontcolor=0xEEECE6:fontsize=60:x=140:y=120,"
              f"tpad=stop_mode=clone:stop_duration={length}")
        cmd = ["ffmpeg", "-y", "-v", "error", "-i", v["path"], "-i", str(audio), "-map", "0:v", "-map", "1:a",
               *afilter, "-vf", vf, "-t", f"{length:.3f}", *ENC, str(out)]
    else:
        raise ValueError(v["kind"])
    subprocess.run(cmd, check=True)
    print(f"segment {i}: {v['kind']} {length:.1f} s", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--exp", type=Path, required=True)
    ap.add_argument("--spec", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--only", type=int, nargs="*", help="rebuild only these segment numbers")
    ap.add_argument("--name", default="qwen3d_quest_progress.mp4", help="file name of the final video in --out")
    args = ap.parse_args()
    work = args.out / "work"
    work.mkdir(parents=True, exist_ok=True)
    spec = json.loads(args.spec.read_text())
    segs = []
    for i, seg in enumerate(spec):
        path = work / f"seg{i:02d}.mp4"
        segs.append(segment(i, seg, args, work) if not args.only or i in args.only or not path.exists() else path)
    lst = work / "list.txt"
    lst.write_text("".join(f"file '{p.resolve()}'\n" for p in segs))
    final = args.out / args.name
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy",
                    "-movflags", "+faststart", str(final)], check=True)
    print(final, f"{duration(final):.1f} s")


if __name__ == "__main__":
    main()
