#!/usr/bin/env python3
"""Build the "Guess the Animal Sound!" YouTube Short.

    python make_video.py                 # full 1080x1920 @ 30 fps video
    python make_video.py --preview       # fast low-quality check (15 fps)
    python make_video.py --storyboard    # only storyboard.png + thumbnail (seconds)

Output goes to build/:
    guess_the_animal.mp4   the video to upload
    captions_en.srt        English subtitles (upload to YouTube Studio)
    storyboard.png         contact sheet of key frames
    thumbnail.png          cover frame
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import subprocess
import sys
import time
from pathlib import Path

from PIL import Image, ImageDraw

from kidsvideo import audio as A
from kidsvideo import scenes
from kidsvideo.timeline import build

ROOT = Path(__file__).resolve().parent
BUILD = ROOT / "build"

_TL = None


def _init(tl):
    global _TL
    _TL = tl


def _frame(i):
    return scenes.render_frame(_TL, i / _TL.fps).tobytes()


def srt_time(t):
    ms = int(round(t * 1000))
    h, ms = divmod(ms, 3600000)
    m, ms = divmod(ms, 60000)
    s, ms = divmod(ms, 1000)
    return f"{h:02}:{m:02}:{s:02},{ms:03}"


def write_srt(tl, path):
    rows = []
    for k, c in enumerate(sorted(tl.cues, key=lambda c: c.at), 1):
        text = c.text if c.kind == "voice" else f"[{c.text.title()}]"
        rows.append(f"{k}\n{srt_time(c.at)} --> {srt_time(c.at + max(c.dur, 0.8))}\n{text}\n")
    path.write_text("\n".join(rows), encoding="utf-8")


def key_moments(tl):
    """(time, label) pairs used for the storyboard sheet."""
    out = []
    for s in tl.segments:
        if s.kind == "intro":
            out.append((s.start + 1.2, "HOOK: can you guess all 6?"))
        elif s.kind == "animal":
            d, nm = s.data, s.data["animal"]["name"]
            out += [(d["ticks"][1] + 0.2, f"{nm}: who is this? 3-2-1"),
                    (d["reveal"] + 0.6, f"{nm}: reveal!"),
                    (d["snd_on"] + min(0.3, d["snd_dur"] / 2), f"{nm}: {d['animal']['sound_text']}")]
        else:
            out.append((s.end - 0.8, "OUTRO: great job / play again"))
    return out


def storyboard(tl, path, cols=5, w=270):
    moments = key_moments(tl)
    h = int(w * 16 / 9)
    lab = 56
    rows = (len(moments) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * (w + 16) + 16, rows * (h + lab + 16) + 16), (245, 243, 250))
    d = ImageDraw.Draw(sheet)
    f = scenes.font(19)
    for k, (t, label) in enumerate(moments):
        r, c = divmod(k, cols)
        x, y = 16 + c * (w + 16), 16 + r * (h + lab + 16)
        fr = scenes.render_frame(tl, t).resize((w, h), Image.LANCZOS)
        sheet.paste(fr, (x, y))
        d.text((x + 4, y + h + 6), f"{k + 1}. {t:05.2f}s", font=f, fill=(90, 80, 110))
        d.text((x + 4, y + h + 28), label, font=f, fill=(43, 35, 64))
    sheet.save(path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--script", default=str(ROOT / "script.json"))
    ap.add_argument("--out", default=str(BUILD / "guess_the_animal.mp4"))
    ap.add_argument("--preview", action="store_true", help="15 fps, fast encode")
    ap.add_argument("--storyboard", action="store_true", help="only storyboard + thumbnail")
    ap.add_argument("--workers", type=int, default=max(1, mp.cpu_count() - 1))
    args = ap.parse_args()

    BUILD.mkdir(exist_ok=True)
    script = json.loads(Path(args.script).read_text(encoding="utf-8"))
    fps = 15 if args.preview else 30

    print("1/4 Voice, sounds and timeline...")
    tl, mix = build(script, fps)
    print(f"    duration: {tl.duration:.1f}s")
    if tl.duration > 59.5:
        print("    ! WARNING: longer than 60 s - YouTube may not treat it as a Short-length video.")
    wav = BUILD / "soundtrack.wav"
    A.write_wav(wav, mix)
    write_srt(tl, BUILD / "captions_en.srt")

    print("2/4 Storyboard + thumbnail...")
    storyboard(tl, BUILD / "storyboard.png")
    scenes.render_frame(tl, tl.segments[1].data["reveal"] + 0.8).save(BUILD / "thumbnail.png")
    if args.storyboard:
        print(f"Done: {BUILD / 'storyboard.png'}")
        return

    n = int(tl.duration * fps)
    print(f"3/4 Rendering {n} frames with {args.workers} workers...")
    cmd = ["ffmpeg", "-y", "-loglevel", "error",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{scenes.W}x{scenes.H}", "-r", str(fps), "-i", "-",
           "-i", str(wav),
           "-c:v", "libx264", "-preset", "ultrafast" if args.preview else "slow",
           "-crf", "28" if args.preview else "18", "-pix_fmt", "yuv420p", "-profile:v", "high",
           "-c:a", "aac", "-b:a", "192k", "-af", "loudnorm=I=-14:TP=-1.5:LRA=11",
           "-shortest", "-movflags", "+faststart", args.out]
    ff = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    t0 = time.time()
    with mp.get_context("fork" if sys.platform != "win32" else "spawn").Pool(
            args.workers, initializer=_init, initargs=(tl,)) as pool:
        for i, buf in enumerate(pool.imap(_frame, range(n), chunksize=4)):
            ff.stdin.write(buf)
            if i % (fps * 5) == 0:
                el = time.time() - t0
                eta = el / (i + 1) * (n - i - 1)
                print(f"    frame {i}/{n}  ({el:.0f}s elapsed, ~{eta:.0f}s left)", flush=True)
    ff.stdin.close()
    if ff.wait() != 0:
        sys.exit("ffmpeg failed")
    print(f"4/4 Done in {time.time() - t0:.0f}s -> {args.out}")


if __name__ == "__main__":
    main()
