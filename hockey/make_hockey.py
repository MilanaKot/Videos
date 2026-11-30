#!/usr/bin/env python3
"""Монтаж доброго шуточного ролика «Экстралига дурачится на льду».

    python3 hockey/make_hockey.py <папка с исходниками .mov> <выходной.mp4>

Исходники в репозиторий не кладём (личное видео, большие файлы) - скрипт ищет
их в папке по хвосту имени файла и длительности.  Весь монтаж описан списком
SEGMENTS ниже: откуда кусок, скорость, кадрирование и подпись.  Музыка и
звуковые эффекты синтезируются (kidsvideo.audio), поэтому авторских прав на
звук ни у кого, кроме нас, нет.
"""

from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from kidsvideo import audio as au  # noqa: E402

W, H, FPS = 1080, 1920, 30
FONT = str(Path(__file__).resolve().parent.parent / "assets/fonts/BalsamiqSans-Bold.ttf")  # детский, с кириллицей
NAVY = (14, 38, 84)
YELLOW = (255, 214, 64)

# Исходники: ключ -> (хвост имени файла, примерная длительность в секундах).
# Три файла называются IMG_9246.mov, поэтому различаем их по длительности.
CLIPS = {
    "A": ("IMG_9243.mov", 29.0),   # сбор шайб на коленках у ворот
    "B": ("IMG_9244.mov", 13.7),   # «кёрлинг»: стойка и подметальщики
    "C2": ("IMG_9246.mov", 11.6),  # шпагат, толпа у ворот
    "C3": ("IMG_9246.mov", 16.5),  # сбор шайб крупно
    "D": ("IMG_9247.mov", 27.8),   # камень-ножницы-бумага, канистру везут клюшкой
}

# kind: "still" - стоп-кадр с медленным наездом, "clip" - кусок видео.
# caps: [(текст, появление, исчезновение)] в секундах от начала куска
# (None - до конца куска); текст с "!" в начале - жёлтый (реплика, финал);
# cap_y - высота подписи, если герой внизу кадра; title - большая заставка.
# crop: (x, y, w, h) в исходном кадре 1080x1920 - приблизить мелкого героя.
# sfx: [(имя эффекта, время от начала куска, громкость)].
SEGMENTS = [
    dict(kind="still", src="A", at=0.0, dur=2.0,
         title=("ЧЕШСКАЯ\nЭКСТРАЛИГА", "Тренировка. Суровые профессионалы."),
         sfx=[("tick_low", 0.15, 0.5)]),
    dict(kind="clip", src="A", start=0.0, end=6.2,
         caps=[("Суровые профессионалы\nсобирают шайбы,\nкак малыши в песочнице", 1.4, None)],
         sfx=[("whoosh", 0.0, 0.6), ("pop", 1.4, 0.45)]),
    dict(kind="clip", src="C3", start=12.3, end=16.0,
         caps=[("Старшая группа детсада\n«Шайбочка»", 0.3, None)],
         sfx=[("blip", 0.3, 0.5)]),
    dict(kind="clip", src="C2", start=1.0, end=3.4, speed=0.65,
         caps=[("Тем временем —\nбалет на льду", 0.4, None)], cap_y=250,
         sfx=[("whoosh", 0.0, 0.5), ("boing", 0.9, 0.6), ("sparkle", 1.6, 0.4)]),
    dict(kind="clip", src="D", start=1.0, end=3.6,
         caps=[("Кто повезёт канистру?", 0.2, None)],
         sfx=[("pop", 0.2, 0.45)]),
    dict(kind="clip", src="D", start=8.0, end=11.2,
         caps=[("Камень… ножницы…\nбумага!", 0.2, None)],
         sfx=[("tick1", 0.3, 0.6), ("tick2", 1.0, 0.6), ("tick3", 1.7, 0.6), ("tick4", 2.4, 0.7)]),
    dict(kind="clip", src="D", start=12.3, end=20.3, speed=1.6,
         caps=[("Проигравший открывает\nтурнир по кёрлингу", 0.8, None)],
         sfx=[("whoosh", 0.0, 0.6), ("pop", 0.8, 0.45)]),
    dict(kind="clip", src="B", start=0.2, end=4.4, crop=(190, 330, 800, 1422),
         caps=[("Стойка — хоть сейчас\nна Олимпиаду", 0.5, None)],
         sfx=[("blip", 0.5, 0.5)]),
    dict(kind="clip", src="B", start=5.6, end=11.6, speed=1.25,
         caps=[("Метём лёд! Метём!", 0.3, 2.7),
               ("!— Мама, мама, ты видела?\nЯ попал!", 3.2, None)],
         sfx=[("whoosh", 0.2, 0.35), ("whoosh", 0.9, 0.35), ("whoosh", 1.6, 0.35),
              ("tick4", 3.2, 0.6), ("sparkle", 3.3, 0.5)]),
    dict(kind="clip", src="C2", start=7.6, end=11.6,
         caps=[("!Хоккей — дело серьёзное.\nИногда.", 0.3, None)],
         sfx=[("sparkle", 0.3, 0.6)]),
]

MUSIC_GAIN, AMBIENT_GAIN, SFX_GAIN = 0.55, 0.30, 0.9


def run(cmd):
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)


def find_clips(folder: Path):
    found = {}
    for key, (tail, dur) in CLIPS.items():
        for p in sorted(folder.glob("*.mov")) + sorted(folder.glob("*.MOV")):
            if not p.name.endswith(tail):
                continue
            d = float(subprocess.check_output(
                ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(p)]))
            if abs(d - dur) < 0.6:
                found[key] = p
                break
        if key not in found:
            sys.exit(f"Не найден исходник {tail} (~{dur} c) в {folder}")
    return found


# ---------------------------------------------------------------------------
# подписи
# ---------------------------------------------------------------------------

def _text(d, xy, text, font, fill, stroke=5):
    """Текст с синей обводкой и мягкой тенью - читается и на льду, и на трибунах."""
    x, y = xy
    kw = dict(font=font, anchor="mm", align="center", spacing=10)
    d.multiline_text((x + 3, y + 5), text, fill=(0, 0, 0, 90), stroke_width=stroke, stroke_fill=(0, 0, 0, 90), **kw)
    d.multiline_text((x, y), text, fill=fill, stroke_width=stroke, stroke_fill=NAVY, **kw)


def caption_png(path, text, y0=1400):
    """Подпись без плашки, чтобы не закрывать кадр."""
    img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    accent = text.startswith("!")
    _text(ImageDraw.Draw(img), (W / 2, y0), text.lstrip("!"), ImageFont.truetype(FONT, 58),
          YELLOW if accent else (255, 255, 255))
    img.save(path)


def title_png(path, big, small):
    img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.rectangle((0, 0, W, H), fill=NAVY + (70,))
    _text(d, (W / 2, 760), big, ImageFont.truetype(FONT, 128), (255, 255, 255), stroke=8)
    _text(d, (W / 2, 980), small, ImageFont.truetype(FONT, 50), YELLOW)
    img.save(path)


# ---------------------------------------------------------------------------
# видео
# ---------------------------------------------------------------------------

def seg_frames(s):
    if s["kind"] == "still":
        return round(s["dur"] * FPS)
    return round((s["end"] - s["start"]) / s.get("speed", 1.0) * FPS)


def render_segment(s, clips, out, tmp, idx):
    n = seg_frames(s)
    dur = n / FPS
    src = str(clips[s["src"]])
    overlays = []  # (png, появление, исчезновение)
    if "title" in s:
        png = tmp / f"cap{idx}.png"
        title_png(png, *s["title"])
        overlays.append((png, 0.0, None))
    for k, (text, t_in, t_out) in enumerate(s.get("caps", [])):
        png = tmp / f"cap{idx}_{k}.png"
        caption_png(png, text, s.get("cap_y", 1400))
        overlays.append((png, t_in, t_out))

    if s["kind"] == "still":
        still = tmp / f"still{idx}.png"
        run(["ffmpeg", "-y", "-ss", str(s["at"]), "-i", src, "-frames:v", "1", str(still)])
        inputs = ["-loop", "1", "-framerate", str(FPS), "-i", str(still)]
        base = (f"scale={2 * W}:{2 * H},zoompan=z='1+0.06*on/{n}':x='iw/2-(iw/zoom/2)':"
                f"y='ih/2-(ih/zoom/2)':d={n}:s={W}x{H}:fps={FPS}")
    else:
        inputs = ["-ss", str(s["start"]), "-t", str(s["end"] - s["start"]), "-i", src]
        base = f"setpts=PTS/{s.get('speed', 1.0)},fps={FPS}"
        if "crop" in s:
            x, y, w, h = s["crop"]
            base += f",crop={w}:{h}:{x}:{y}"
        base += f",scale={W}:{H}:flags=lanczos"
    fc = [f"[0:v]{base},setsar=1,format=yuv420p[v0]"]
    for k, (png, t_in, t_out) in enumerate(overlays):
        inputs += ["-loop", "1", "-framerate", str(FPS), "-t", str(dur + 1), "-i", str(png)]
        fade = f"fade=in:st={t_in}:d=0.25:alpha=1"
        if t_out is not None:
            fade += f",fade=out:st={t_out - 0.2}:d=0.2:alpha=1"
        fc.append(f"[{k + 1}:v]format=rgba,{fade}[c{k}]")
        fc.append(f"[v{k}][c{k}]overlay=0:0[v{k + 1}]")
    run(["ffmpeg", "-y", *inputs, "-filter_complex", ";".join(fc), "-map", f"[v{len(overlays)}]",
         "-frames:v", str(n), "-an",
         "-c:v", "libx264", "-preset", "medium", "-crf", "20", "-pix_fmt", "yuv420p", str(out)])
    return dur


# ---------------------------------------------------------------------------
# звук
# ---------------------------------------------------------------------------

def sfx_bank():
    return {
        "whoosh": au.sfx_whoosh(), "pop": au.sfx_pop(), "blip": au.sfx_blip(),
        "boing": au.sfx_boing(), "sparkle": au.sfx_sparkle(),
        "tick_low": au.sfx_tick(392.0), "tick1": au.sfx_tick(784.0), "tick2": au.sfx_tick(880.0),
        "tick3": au.sfx_tick(987.8), "tick4": au.sfx_tick(1046.5),
    }


def ambient(s, clips, tmp, idx):
    """Живой звук арены для кусков на обычной/ускоренной скорости."""
    speed = s.get("speed", 1.0)
    if s["kind"] == "still" or speed < 1.0:
        return None
    wav = tmp / f"amb{idx}.wav"
    af = f"atempo={speed}," if speed != 1.0 else ""
    run(["ffmpeg", "-y", "-ss", str(s["start"]), "-t", str(s["end"] - s["start"]), "-i", str(clips[s["src"]]),
         "-vn", "-af", f"{af}highpass=f=120", "-ac", "1", "-ar", str(au.SR), "-c:a", "pcm_s16le", str(wav)])
    x = au.read_wav(wav)
    fade = int(0.08 * au.SR)
    if len(x) > 2 * fade:
        x[:fade] *= np.linspace(0, 1, fade)
        x[-fade:] *= np.linspace(1, 0, fade)
    return x


def build_audio(clips, durs, tmp, out_wav):
    total = sum(durs)
    n = int(total * au.SR)
    mus = au.normalize(au.music(total, bpm=116), 1.0)
    amb, fx = np.zeros(n), np.zeros(n)
    bank = sfx_bank()
    t0 = 0.0
    for i, (s, d) in enumerate(zip(SEGMENTS, durs)):
        a = ambient(s, clips, tmp, i)
        if a is not None:
            au.place(amb, a[: int(d * au.SR)], t0)
        for name, at, gain in s.get("sfx", []):
            au.place(fx, bank[name], t0 + at, gain)
        t0 += d
    # живой звук записан с очень разной громкостью: приводим к общему уровню
    peak = np.percentile(np.abs(amb), 99.5) or 1.0
    amb = np.tanh(amb / peak * 0.9)
    mix = MUSIC_GAIN * mus[:n] + AMBIENT_GAIN * amb + SFX_GAIN * fx
    fo = int(1.2 * au.SR)
    mix[-fo:] *= np.linspace(1, 0, fo) ** 1.5
    mix[: int(0.05 * au.SR)] *= np.linspace(0, 1, int(0.05 * au.SR))
    au.write_wav(out_wav, au.normalize(np.tanh(mix * 1.2), 0.92))


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    clips = find_clips(Path(sys.argv[1]))
    out = Path(sys.argv[2])
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as t:
        tmp = Path(t)
        durs, lst = [], tmp / "list.txt"
        with open(lst, "w") as f:
            for i, s in enumerate(SEGMENTS):
                seg = tmp / f"seg{i:02d}.mp4"
                durs.append(render_segment(s, clips, seg, tmp, i))
                f.write(f"file '{seg}'\n")
                print(f"кусок {i + 1}/{len(SEGMENTS)}: {durs[-1]:.2f} c", flush=True)
        wav = tmp / "mix.wav"
        build_audio(clips, durs, tmp, wav)
        run(["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(lst), "-i", str(wav),
             "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-shortest", "-movflags", "+faststart", str(out)])
    print(f"готово: {out} ({sum(durs):.1f} c)")


if __name__ == "__main__":
    main()
