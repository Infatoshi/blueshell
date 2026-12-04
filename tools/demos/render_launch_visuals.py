"""Launch visuals: GPU search swarm -> live Dolphin hard cut, and a synced hero mosaic.

Run with: uv run --no-project --with numpy --with pillow python render_launch_visuals.py ...

  # 10,000-kart swarm over the real course (KCL road + KMP checkpoints), elite line
  # glowing gold/cyan, then a hard cut into the Dolphin MP4 of that winning run
  render_launch_visuals.py --swarm-to-dolphin --swarm swarm_xyz.bin --course old_obake_sfc \
      --dolphin-mp4 gv2_dolphin.mp4 --out launch_swarm.mp4 [--elite-id K] [--seconds 8]

  # 4 / 9 / 16 live Dolphin MP4s, trimmed to each clip's GO frame, captioned grid
  render_launch_visuals.py --mosaic --clips a.mp4 b.mp4 c.mp4 d.mp4 \
      --captions "Luigi Circuit" ... --badges "UNSEEN ZERO-SHOT" "" ... --times "1'08\"733" ... \
      [--go-frames 250 250 250 250] --out hero_grid.mp4

  # self-test of both modes on synthetic inputs (no GPU, ~1 min)
  render_launch_visuals.py --selftest --out-dir /tmp/lv_test

Swarm file (cuda/mkw_search --out-swarm): u32 magic 0x4D4B5357 'MKSW', u32 n_records,
then packed little-endian {u32 frame (race_timer), u32 kart_id, f32 x, y, z, comp, u32 lap}.
The elite line is --elite-id, else the kart with the highest final completion.
GO sync: Dolphin clips from tools/demos start at the countdown start (race_timer 0
plus up to 10 kept pre-countdown frames), so GO sits ~240-250 frames in; pass
--go-frames per clip to override (default 250).
"""
import argparse
import os
import shutil
import struct
import subprocess
import sys
import tempfile

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mkw_demo_common as M  # noqa: E402

BG = (0x07, 0x09, 0x0F)
GOLD = (255, 196, 64)
CYAN = (64, 224, 255)
FONT_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"


def font(size, bold=False):
    try:
        return ImageFont.truetype(FONT_BOLD if bold else FONT, size)
    except OSError:
        return ImageFont.load_default()


# ---------------------------------------------------------------- course assets
def u8_files(arc):
    """U8 archive -> {name: bytes} (flat; course archives have unique names)"""
    if struct.unpack(">I", arc[:4])[0] != 0x55AA382D:
        raise ValueError("not a U8 archive")
    root = struct.unpack(">I", arc[4:8])[0]
    n = struct.unpack(">I", arc[root + 8:root + 12])[0]
    strtab = root + n * 12
    out = {}
    for i in range(1, n):
        o = root + i * 12
        typ = arc[o]
        name_off = struct.unpack(">I", b"\0" + arc[o + 1:o + 4])[0]
        data_off, size = struct.unpack(">II", arc[o + 4:o + 12])
        end = arc.index(b"\0", strtab + name_off)
        name = arc[strtab + name_off:end].decode("ascii", "replace")
        if typ == 0:
            out[name] = arc[data_off:data_off + size]
    return out


def load_course(szs):
    raw = open(f"{M.DISC_ROOT}/Race/Course/{szs}.szs", "rb").read()
    files = u8_files(M._yaz(raw) if raw[:4] == b"Yaz0" else raw)
    return files.get("course.kmp"), files.get("course.kcl")


def kmp_sections(kmp):
    n, hlen = struct.unpack(">HH", kmp[8:12])
    offs = struct.unpack(f">{n}I", kmp[16:16 + 4 * n])
    secs = {}
    for o in offs:
        p = hlen + o
        secs[kmp[p:p + 4].decode("ascii", "replace")] = (p + 8, struct.unpack(">H", kmp[p + 4:p + 6])[0])
    return secs


def kmp_checkpoints(kmp):
    p, n = kmp_sections(kmp)["CKPT"]
    out = []
    for i in range(n):
        lx, lz, rx, rz = struct.unpack(">4f", kmp[p + 0x14 * i:p + 0x14 * i + 16])
        out.append((lx, lz, rx, rz))
    return np.array(out, np.float32)


def kmp_enemy_points(kmp):
    p, n = kmp_sections(kmp)["ENPT"]
    return np.array([struct.unpack(">3f", kmp[p + 0x14 * i:p + 0x14 * i + 12]) for i in range(n)], np.float32)


def kcl_triangles(kcl, road_only=True):
    """KCL prisms -> (N,3,3) triangles; road_only drops walls/invisible/OOB types"""
    pos_off, nrm_off, pr_off, oct_off = struct.unpack(">4I", kcl[:16])
    pos = np.frombuffer(kcl[pos_off:nrm_off], ">f4").reshape(-1, 3).astype(np.float64)
    nrm = np.frombuffer(kcl[nrm_off:pr_off + 0x10], ">f4")
    nrm = nrm[:len(nrm) // 3 * 3].reshape(-1, 3).astype(np.float64)
    n = (oct_off - (pr_off + 0x10)) // 0x10
    dt = np.dtype([("h", ">f4"), ("p", ">u2"), ("fn", ">u2"), ("e1", ">u2"), ("e2", ">u2"), ("e3", ">u2"),
                   ("a", ">u2")])
    pr = np.frombuffer(kcl[pr_off + 0x10:pr_off + 0x10 + n * 0x10], dt)
    if road_only:
        typ = pr["a"] & 0x1F
        # road/offroad/boost/ramp/stickyroad/halfpipe-ish surfaces; skip walls (0x0C-0x0F),
        # invisible (0x10,0x19,0x1E,0x1F), fall boundaries (0x0A,0x0B? kept as dark), effects
        keep = ~np.isin(typ, [0x0A, 0x0C, 0x0D, 0x0F, 0x10, 0x11, 0x12, 0x13, 0x14, 0x15, 0x16, 0x17, 0x19,
                              0x1A, 0x1B, 0x1C, 0x1D, 0x1E, 0x1F])
        pr = pr[keep]
    ok = (pr["p"] < len(pos)) & (np.maximum.reduce([pr["fn"], pr["e1"], pr["e2"], pr["e3"]]) < len(nrm))
    pr = pr[ok]
    v1 = pos[pr["p"]]
    fn, e1, e2, e3 = nrm[pr["fn"]], nrm[pr["e1"]], nrm[pr["e2"]], nrm[pr["e3"]]
    ca, cb = np.cross(e1, fn), np.cross(e2, fn)
    h = pr["h"].astype(np.float64)[:, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        v2 = v1 + cb * (h / np.sum(cb * e3, axis=1, keepdims=True))
        v3 = v1 + ca * (h / np.sum(ca * e3, axis=1, keepdims=True))
    tri = np.stack([v1, v2, v3], 1)
    good = np.all(np.isfinite(tri), axis=(1, 2)) & (np.abs(tri).max(axis=(1, 2)) < 1e6)
    return tri[good]


# ---------------------------------------------------------------- swarm
REC = np.dtype([("frame", "<u4"), ("kart", "<u4"), ("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("comp", "<f4"),
                ("lap", "<u4")])


def read_swarm(path):
    raw = open(path, "rb").read()
    magic, n = struct.unpack("<II", raw[:8])
    if magic != 0x4D4B5357:
        raise ValueError(f"{path}: bad swarm magic {magic:#x}")
    n = min(n, (len(raw) - 8) // REC.itemsize)
    return np.frombuffer(raw[8:8 + n * REC.itemsize], REC)


def write_swarm(path, recs):
    with open(path, "wb") as f:
        f.write(struct.pack("<II", 0x4D4B5357, len(recs)))
        f.write(recs.astype(REC).tobytes())


class View:
    """world (x, z) -> pixel, fitted to the course with a margin"""

    def __init__(self, xz, w, h, margin=0.07, top=0.12):
        lo, hi = xz.min(0), xz.max(0)
        span = np.maximum(hi - lo, 1.0)
        aw, ah = w * (1 - 2 * margin), h * (1 - 2 * margin - top)
        self.s = min(aw / span[0], ah / span[1])
        self.c = (lo + hi) / 2
        self.o = np.array([w / 2, h * (top + (1 - top) / 2)])

    def __call__(self, xz):
        p = (np.asarray(xz, np.float64) - self.c) * self.s
        return np.stack([self.o[0] + p[..., 0], self.o[1] + p[..., 1]], -1)


def render_course_base(w, h, view, tris, ckpt):
    img = Image.new("RGB", (w, h), BG)
    d = ImageDraw.Draw(img)
    if tris is not None and len(tris):
        P = view(tris[:, :, [0, 2]])
        for t in P:
            d.polygon([tuple(t[0]), tuple(t[1]), tuple(t[2])], fill=(24, 28, 40))
    if ckpt is not None and len(ckpt):
        L, R = view(ckpt[:, 0:2]), view(ckpt[:, 2:4])
        for k in range(len(ckpt)):
            d.line([tuple(L[k]), tuple(L[(k + 1) % len(ckpt)])], fill=(52, 60, 84), width=2)
            d.line([tuple(R[k]), tuple(R[(k + 1) % len(ckpt)])], fill=(52, 60, 84), width=2)
    return img


def splat(acc, a, b, w, h, nsamp=6):
    """add each segment a->b (N,2 px) into the density buffer"""
    t = np.linspace(0, 1, nsamp)[:, None, None]
    pts = (a[None] * (1 - t) + b[None] * t).reshape(-1, 2)
    xi, yi = pts[:, 0].astype(np.int64), pts[:, 1].astype(np.int64)
    ok = (xi >= 0) & (xi < w) & (yi >= 0) & (yi < h)
    np.add.at(acc, (yi[ok], xi[ok]), 1.0)


def swarm_frames(recs, szs, out_png_dir, w=1920, h=1080, seconds=8.0, fps=60, elite_id=None, title=None,
                 tail_seconds=1.0):
    kmp, kcl = load_course(szs)
    ckpt = kmp_checkpoints(kmp) if kmp else None
    tris = kcl_triangles(kcl) if kcl else None
    ids = np.unique(recs["kart"])
    if elite_id is None:
        order = np.lexsort((recs["frame"], recs["kart"]))
        rs = recs[order]
        ends = np.r_[np.nonzero(np.diff(rs["kart"]))[0], len(rs) - 1]
        best = ends[np.argmax(rs["comp"][ends])]
        elite_id = int(rs["kart"][best])
    frames = np.unique(recs["frame"])
    kix = {k: i for i, k in enumerate(ids)}
    fix = {f: i for i, f in enumerate(frames)}
    X = np.full((len(ids), len(frames), 2), np.nan, np.float64)
    ki = np.array([kix[k] for k in recs["kart"]])
    fi = np.array([fix[f] for f in recs["frame"]])
    X[ki, fi, 0], X[ki, fi, 1] = recs["x"], recs["z"]
    # forward-fill gaps per kart so segments stay continuous
    for j in range(1, len(frames)):
        m = np.isnan(X[:, j, 0])
        X[m, j] = X[m, j - 1]
    allxz = np.concatenate([X[~np.isnan(X[:, :, 0])].reshape(-1, 2)] +
                           ([ckpt[:, 0:2], ckpt[:, 2:4]] if ckpt is not None else []))
    view = View(allxz, w, h)
    base = np.asarray(render_course_base(w, h, view, tris, ckpt), np.float32)
    P = view(X)
    E = P[kix[elite_id]]
    n_out = int(seconds * fps)
    reveal = n_out - int(tail_seconds * fps)
    acc = np.zeros((h, w), np.float32)
    done = 0
    f_title, f_sub, f_small = font(46, True), font(28), font(22)
    title = title or f"{len(ids):,}-KART GPU SEARCH"
    for o in range(n_out):
        upto = min(len(frames) - 1, int(round((o + 1) / max(1, reveal) * (len(frames) - 1))))
        for j in range(done + 1, upto + 1):
            a, b = P[:, j - 1], P[:, j]
            ok = ~(np.isnan(a[:, 0]) | np.isnan(b[:, 0]))
            splat(acc, a[ok], b[ok], w, h)
        done = max(done, upto)
        den = np.log1p(acc) / np.log1p(max(acc.max(), 1.0))
        glow = den[..., None] * np.array([70, 120, 255], np.float32) * 1.6
        img = np.clip(base + glow, 0, 255).astype(np.uint8)
        im = Image.fromarray(img)
        # elite line: blurred wide gold under-glow + crisp cyan core
        pts = [tuple(p) for p in E[:upto + 1] if not np.isnan(p[0])]
        if len(pts) > 1:
            layer = Image.new("RGB", (w, h), (0, 0, 0))
            ImageDraw.Draw(layer).line(pts, fill=GOLD, width=14, joint="curve")
            layer = layer.filter(ImageFilter.GaussianBlur(9))
            im = Image.fromarray(np.clip(np.asarray(im, np.int16) + np.asarray(layer, np.int16), 0, 255)
                                 .astype(np.uint8))
            d = ImageDraw.Draw(im)
            d.line(pts, fill=GOLD, width=5, joint="curve")
            d.line(pts, fill=CYAN, width=2, joint="curve")
            hx, hy = pts[-1]
            d.ellipse([hx - 9, hy - 9, hx + 9, hy + 9], fill=(255, 255, 255))
        heads = P[:, upto]
        d = ImageDraw.Draw(im)
        for hx, hy in heads[~np.isnan(heads[:, 0])][::max(1, len(ids) // 600)]:
            d.point((hx, hy), fill=(150, 190, 255))
        d.text((60, 40), title, font=f_title, fill=(235, 240, 255))
        d.text((60, 100), f"{szs}   race frame {int(frames[upto]):>5}   elite kart #{elite_id}",
               font=f_sub, fill=(150, 165, 200))
        d.text((w - 420, h - 60), "blueshell  |  CUDA beam search", font=f_small, fill=(90, 100, 130))
        im.save(f"{out_png_dir}/{o:06d}.png")
    return elite_id


def ffmpeg(args):
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error"] + args, check=True)


def swarm_to_dolphin(args):
    recs = read_swarm(args.swarm)
    if args.max_karts and len(np.unique(recs["kart"])) > args.max_karts:
        keep = np.unique(recs["kart"])[:args.max_karts]
        recs = recs[np.isin(recs["kart"], keep)]
    tmp = tempfile.mkdtemp(prefix="mkw_lv_", dir=M.CACHE)
    try:
        el = swarm_frames(recs, M.course_lookup(args.course)["szs"], tmp, args.width, args.height,
                          args.seconds, 60, args.elite_id, args.title)
        swarm_mp4 = f"{tmp}/swarm.mp4"
        ffmpeg(["-framerate", "60", "-i", f"{tmp}/%06d.png", "-c:v", "libx264", "-preset", "medium", "-crf", "18",
                "-pix_fmt", "yuv420p", swarm_mp4])
        if args.dolphin_mp4:
            W, H = args.width, args.height
            ffmpeg(["-i", swarm_mp4, "-i", args.dolphin_mp4, "-filter_complex",
                    f"[0:v]fps=60,setsar=1[a];[1:v]fps=60,scale={W}:{H}:force_original_aspect_ratio=decrease,"
                    f"pad={W}:{H}:(ow-iw)/2:(oh-ih)/2:color=0x07090F,setsar=1[b];[a][b]concat=n=2:v=1:a=0[v]",
                    "-map", "[v]", "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p",
                    "-movflags", "+faststart", args.out])
        else:
            shutil.copy(swarm_mp4, args.out)
        print(f"[swarm] {len(np.unique(recs['kart'])):,} karts, {len(recs):,} records, elite kart {el} -> {args.out}",
              flush=True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def caption_png(path, w, h, caption, badge, ftime):
    im = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    s = max(14, h // 22)
    d.rectangle([0, h - int(s * 2.4), w, h], fill=(7, 9, 15, 190))
    if caption:
        d.text((int(s * 0.7), h - int(s * 1.8)), caption, font=font(s, True), fill=(235, 240, 255, 255))
    if ftime:
        tw = d.textlength(ftime, font=font(s, True))
        d.text((w - tw - int(s * 0.7), h - int(s * 1.8)), ftime, font=font(s, True), fill=GOLD + (255,))
    if badge:
        bs = max(12, int(s * 0.8))
        bw = d.textlength(badge, font=font(bs, True)) + bs
        d.rounded_rectangle([int(s * 0.6), int(s * 0.6), int(s * 0.6 + bw), int(s * 0.6 + bs * 1.7)],
                            radius=bs // 2, fill=(7, 9, 15, 210), outline=CYAN + (255,), width=2)
        d.text((int(s * 0.6 + bs / 2), int(s * 0.6 + bs * 0.3)), badge, font=font(bs, True), fill=CYAN + (255,))
    im.save(path)


def mosaic(args):
    n = len(args.clips)
    g = {4: 2, 9: 3, 16: 4}.get(n)
    if g is None:
        raise SystemExit("--mosaic needs 4, 9 or 16 clips")
    pad = lambda v: (list(v or []) + [""] * n)[:n]  # noqa: E731
    caps, badges, times = pad(args.captions), pad(args.badges), pad(args.times)
    gos = [int(x) for x in (args.go_frames or [])] + [250] * n
    W, H = args.width // g, args.height // g
    tmp = tempfile.mkdtemp(prefix="mkw_mosaic_", dir=M.CACHE)
    try:
        inputs, filt = [], []
        for i, c in enumerate(args.clips):
            png = f"{tmp}/cap{i}.png"
            caption_png(png, W, H, caps[i], badges[i], times[i])
            inputs += ["-i", c]
        for i in range(n):
            inputs += ["-i", f"{tmp}/cap{i}.png"]
        lead = int(args.lead * 60)
        for i in range(n):
            start = max(0, gos[i] - lead)
            filt.append(f"[{i}:v]fps=60,trim=start_frame={start},setpts=PTS-STARTPTS,"
                        f"scale={W}:{H}:force_original_aspect_ratio=decrease,pad={W}:{H}:(ow-iw)/2:(oh-ih)/2:"
                        f"color=0x07090F,setsar=1,tpad=stop_mode=clone:stop=-1[v{i}];"
                        f"[v{i}][{n + i}:v]overlay=0:0[c{i}]")
        layout = "|".join(f"{(i % g) * W}_{(i // g) * H}" for i in range(n))
        filt.append("".join(f"[c{i}]" for i in range(n)) + f"xstack=inputs={n}:layout={layout}:fill=0x07090F[out]")
        dur = args.duration or max(probe_seconds(c) - max(0, gos[i] - lead) / 60 for i, c in enumerate(args.clips))
        ffmpeg(inputs + ["-filter_complex", ";".join(filt), "-map", "[out]", "-t", f"{dur:.3f}", "-r", "60",
                         "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p",
                         "-movflags", "+faststart", args.out])
        print(f"[mosaic] {g}x{g} grid {args.width}x{args.height} {dur:.2f}s -> {args.out}", flush=True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def probe_seconds(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", path],
                         capture_output=True, text=True, check=True).stdout.strip()
    return float(out)


def probe(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames", "-show_entries",
                          "stream=width,height,r_frame_rate,nb_read_frames", "-of", "csv=p=0", path],
                         capture_output=True, text=True, check=True).stdout.strip()
    return out


def selftest(args):
    od = args.out_dir
    os.makedirs(od, exist_ok=True)
    szs = "old_obake_sfc"
    kmp, _ = load_course(szs)
    en = kmp_enemy_points(kmp)
    rng = np.random.default_rng(0)
    nk, steps = 2000, 200
    recs = []
    path = np.concatenate([en[:, [0, 2]], en[:1, [0, 2]]])
    seg = np.linalg.norm(np.diff(path, axis=0), axis=1)
    cum = np.r_[0, np.cumsum(seg)]
    for k in range(nk):
        speed = rng.uniform(0.7, 1.0)
        off = rng.normal(0, 250, 2)
        for s in range(steps):
            dist = (s / steps) * cum[-1] * speed
            i = min(np.searchsorted(cum, dist) - 1, len(seg) - 1)
            t = (dist - cum[i]) / max(seg[i], 1e-6)
            p = path[i] * (1 - t) + path[i + 1] * t + off * np.sin(s / 17 + k)
            recs.append((240 + 4 * s, k, p[0], 0.0, p[1], 1 + dist / cum[-1], 1))
    recs = np.array(recs, REC)
    sw = f"{od}/synthetic_swarm.bin"
    write_swarm(sw, recs)
    clips = []
    colors = ["0x203040", "0x402020", "0x204020", "0x404020"]
    for i in range(4):
        c = f"{od}/dummy_dolphin_{i}.mp4"
        ffmpeg(["-f", "lavfi", "-i", f"testsrc2=size=912x684:rate=60:duration={5 + i}", "-vf",
                f"drawbox=x=0:y=0:w=912:h=684:color={colors[i]}@0.5:t=fill", "-c:v", "libx264", "-pix_fmt",
                "yuv420p", c])
        clips.append(c)
    a = argparse.Namespace(swarm=sw, course=szs, dolphin_mp4=clips[0], out=f"{od}/swarm_to_dolphin.mp4",
                           elite_id=None, seconds=3.0, width=1280, height=720, title=None, max_karts=10000)
    swarm_to_dolphin(a)
    m = argparse.Namespace(clips=clips, captions=["Luigi Circuit", "Koopa Cape", "Rainbow Road", "GV2"],
                           badges=["UNSEEN ZERO-SHOT", "", "UNSEEN ZERO-SHOT", ""],
                           times=["1'08\"733", "2'17\"176", "1'24\"751", "0'49\"992"], go_frames=[60, 60, 60, 60],
                           lead=0.5, duration=None, width=1280, height=720, out=f"{od}/mosaic_2x2.mp4")
    mosaic(m)
    for f in (a.out, m.out):
        print(f"[selftest] {f}: {probe(f)} ({os.path.getsize(f) / 1e6:.2f} MB)", flush=True)
    for f, t in ((a.out, 1.5), (a.out, 3.5), (m.out, 1.0)):
        png = f"{f[:-4]}_t{t}.png"
        ffmpeg(["-ss", str(t), "-i", f, "-frames:v", "1", png])
        print(f"[selftest] still {png}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    m = ap.add_mutually_exclusive_group(required=True)
    m.add_argument("--swarm-to-dolphin", action="store_true")
    m.add_argument("--mosaic", action="store_true")
    m.add_argument("--selftest", action="store_true")
    ap.add_argument("--swarm")
    ap.add_argument("--course")
    ap.add_argument("--dolphin-mp4", default="")
    ap.add_argument("--elite-id", type=int, default=None)
    ap.add_argument("--max-karts", type=int, default=10000)
    ap.add_argument("--seconds", type=float, default=8.0)
    ap.add_argument("--title", default=None)
    ap.add_argument("--clips", nargs="+")
    ap.add_argument("--captions", nargs="+")
    ap.add_argument("--badges", nargs="+")
    ap.add_argument("--times", nargs="+")
    ap.add_argument("--go-frames", nargs="+")
    ap.add_argument("--lead", type=float, default=1.0, help="seconds kept before GO")
    ap.add_argument("--duration", type=float, default=None)
    ap.add_argument("--width", type=int, default=1920)
    ap.add_argument("--height", type=int, default=1080)
    ap.add_argument("--out")
    ap.add_argument("--out-dir", default="/tmp/mkw_lv_selftest")
    args = ap.parse_args()
    if args.selftest:
        selftest(args)
    elif args.swarm_to_dolphin:
        if not (args.swarm and args.course and args.out):
            raise SystemExit("--swarm-to-dolphin needs --swarm, --course, --out")
        swarm_to_dolphin(args)
    else:
        if not (args.clips and args.out):
            raise SystemExit("--mosaic needs --clips and --out")
        mosaic(args)


if __name__ == "__main__":
    main()
