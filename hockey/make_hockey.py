#!/usr/bin/env python3
"""Монтаж доброго шуточного ролика «Экстралига дурачится на льду».

    python3 hockey/make_hockey.py <папка с исходниками .mov> <выходной.mp4> [--no-music | --both] [--en | --cs | --no-captions]

--en, --cs - подписи на английском или чешском (словари EN и CS ниже).

--no-music - только шум арены и эффекты, чтобы наложить музыку в Instagram.
--no-captions - без подписей (и без звуков, которыми подписи появляются).
--both     - сразу два файла: с музыкой и <имя>_no_music без неё.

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
FONT = str(Path(__file__).resolve().parent.parent / "assets/fonts/PlaypenSans.ttf")  # детский почерк, с кириллицей
NAVY = (14, 38, 84)
YELLOW = (255, 214, 64)

# Исходники: ключ -> (хвост имени файла, примерная длительность в секундах).
# Три файла называются IMG_9246.mov, поэтому различаем их по длительности.
CLIPS = {
    "A": ("IMG_9243.mov", 29.0),   # сбор шайб на коленках у ворот
    "B": ("IMG_9244.mov", 13.7),
    "C1": ("IMG_9246.mov", 3.9),   # команда у ворот, тихий кусок   # «кёрлинг»: стойка и подметальщики
    "C2": ("IMG_9246.mov", 11.6),  # шпагат, толпа у ворот
    "C3": ("IMG_9246.mov", 16.5),  # сбор шайб крупно
    "D": ("IMG_9247.mov", 27.8),
    "E": ("IMG_9241.mov", 9.0),    # вся команда стоит на льду
    "Z": ("IMG_9252.mov", 6.0),    # ледовый комбайн   # камень-ножницы-бумага, канистру везут клюшкой
}

# kind: "still" - стоп-кадр с медленным наездом, "clip" - кусок видео.
# caps: [(текст, появление, исчезновение[, высота])] в секундах от начала куска
# (None - до конца куска).  Подписи - диалог: белые реплики говорит мама,
# жёлтые (текст с "!" в начале) - «малыши»-хоккеисты.
# cap_y - высота подписей куска, если герой внизу кадра.
# crop: (x, y, w, h) в исходном кадре 1080x1920 - приблизить мелкого героя.
# sfx: [(имя эффекта, время от начала куска, громкость)].
CAP_Y, TOP_Y = 1480, 465   # высота подписи внизу кадра и вверху (когда низ занят героями)

SEGMENTS = [
    dict(kind="clip", src="E", start=0.2, end=4.0,
         caps=[("— Дышим-дышим\nсвежим воздухом, ребята!", 0.4, None)],
         sfx=[("pop", 0.4, 0.45)]),
    dict(kind="clip", src="A", start=1.0, end=6.2,
         caps=[("— Мальчики,\nсобираем игрушки!", 0.6, None)],
         sfx=[("whoosh", 0.0, 0.6), ("pop", 0.6, 0.45)]),
    dict(kind="clip", src="C3", start=12.3, end=16.0,
         caps=[("!— Это моя шайба!\nЯ первый нашёл!", 0.3, None)],
         sfx=[("blip", 0.3, 0.5)]),
    dict(kind="clip", src="C2", start=1.0, end=3.0,           # едет в шпагате с шайбой
         sfx=[("whoosh", 0.0, 0.5), ("boing", 0.9, 0.6)]),
    dict(kind="clip", src="C2", start=5.3, end=9.3,           # довёз и положил в канистру (на 7.2 c)
         caps=[("!— Мама, мама, ты видела?\nЯ попал!", 1.9, None)],
         sfx=[("tick4", 1.9, 0.6), ("sparkle", 2.0, 0.5)]),
    dict(kind="clip", src="B", start=0.2, end=4.4, crop=(190, 330, 800, 1422),
         caps=[("!— Вжууух!\nСмотри, как умею!", 0.5, None)],
         sfx=[("pop", 0.5, 0.45)]),
    dict(kind="clip", src="B", start=5.6, end=9.2,
         caps=[("!— Мети-мети лёд!", 0.3, None)],
         sfx=[("whoosh", 0.2, 0.35), ("whoosh", 0.9, 0.35), ("whoosh", 1.6, 0.35)]),
    dict(kind="clip", src="C1", start=0.0, end=3.9,
         caps=[("— Мальчики, домой!", 0.2, None, 350),
               ("!— Ну ещё пять минуточек!", 1.5, None, 460)],
         sfx=[("pop", 0.2, 0.45), ("sparkle", 1.5, 0.6)]),
    # мама велит убрать корзину -> разыгрывают на руках -> проигравший везёт
    dict(kind="clip", src="D", start=1.0, end=4.2,
         caps=[("— И отнесите корзину\nс игрушками на место", 0.2, None)], cap_y=TOP_Y,
         sfx=[("pop", 0.2, 0.45)]),
    dict(kind="clip", src="D", start=8.0, end=11.2,
         caps=[("!— Так нечестно,\nдавай ещё раз!", 0.4, None)], cap_y=TOP_Y,
         sfx=[("tick1", 0.3, 0.6), ("tick2", 1.0, 0.6), ("tick3", 1.7, 0.6), ("tick4", 2.4, 0.7)]),
    dict(kind="clip", src="D", start=12.3, end=20.3, speed=1.6,
         caps=[("!— Ну вот,\nопять проиграл…", 0.8, None)],
         sfx=[("whoosh", 0.0, 0.6), ("blip", 0.8, 0.5)]),
    dict(kind="clip", src="Z", start=0.9, end=5.7,
         caps=[("!— Батя на льду!\nРазбежались, пацаны!", 0.3, None)],
         sfx=[("whoosh", 0.0, 0.6), ("tick_low", 0.3, 0.6), ("tick_low", 0.55, 0.6)]),
]

# Английские подписи: не дословный перевод, а то, как это сказали бы
# англоязычные мама и малыши.  Ключ - русский текст из SEGMENTS.
EN = {
    "— Дышим-дышим\nсвежим воздухом, ребята!": "Deep breaths, boys!\nFresh air is good for you!",
    "— Мальчики,\nсобираем игрушки!": "Clean-up time, boys!\nToys away!",
    "!— Это моя шайба!\nЯ первый нашёл!": "!That's MY puck!\nI found it first!",
    "!— Мама, мама, ты видела?\nЯ попал!": "!Mommy, Mommy, did you see?\nI got it in!",
    "!— Так нечестно,\nдавай ещё раз!": "!No fair!\nDo-over!",
    "— И отнесите корзину\nс игрушками на место": "And take the toy basket\nback where it goes",
    "!— Ну вот,\nопять проиграл…": "!Aww,\nI lost again…",
    "!— Вжууух!\nСмотри, как умею!": "!Wheee!\nLook what I can do!",
    "!— Мети-мети лёд!": "!Sweepy sweepy sweep!",
    "— Мальчики, домой!": "Boys, time to go home!",
    "!— Ну ещё пять минуточек!": "!Five more minutes, pleeease!",
    "!— Батя на льду!\nРазбежались, пацаны!": "!Uh-oh, Dad's on the ice!\nEverybody scatter!",
}
CS = {
    "— Дышим-дышим\nсвежим воздухом, ребята!": "Dýcháme, dýcháme, kluci!\nČerstvý vzduch je zdravý!",
    "— Мальчики,\nсобираем игрушки!": "Kluci,\nuklízíme hračky!",
    "!— Это моя шайба!\nЯ первый нашёл!": "!To je MŮJ puk!\nJá ho našel první!",
    "!— Мама, мама, ты видела?\nЯ попал!": "!Mami, mami, vidělas to?\nJá se trefil!",
    "!— Так нечестно,\nдавай ещё раз!": "!To není fér!\nJeště jednou!",
    "— И отнесите корзину\nс игрушками на место": "A košík s hračkami\nodneste na místo",
    "!— Ну вот,\nопять проиграл…": "!Ach jo,\nzase jsem prohrál…",
    "!— Вжууух!\nСмотри, как умею!": "!Vžžžum!\nKoukej, co umím!",
    "!— Мети-мети лёд!": "!Zametej, zametej led!",
    "— Мальчики, домой!": "Kluci, jde se domů!",
    "!— Ну ещё пять минуточек!": "!Ještě pět minutek, prosím!",
    "!— Батя на льду!\nРазбежались, пацаны!": "!Pozor, táta je na ledě!\nKluci, utíkejte!",
}
TRANSLATION = EN if "--en" in sys.argv else CS if "--cs" in sys.argv else None
NO_CAPTIONS = "--no-captions" in sys.argv
CAPTION_SFX = {"pop", "blip", "sparkle", "tick_low"}   # звуки появления подписей

MUSIC_GAIN, AMBIENT_GAIN, SFX_GAIN = 0.50, 0.9, 0.8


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

def font(size):
    f = ImageFont.truetype(FONT, size)
    f.set_variation_by_axes([800])  # вариативный шрифт: ось одна, жирность
    return f


def caption_png(path, text, y0=CAP_Y):
    """Подпись на подложке «как в сторис»: полупрозрачная синяя плашка
    со скруглёнными углами плотно облегает каждую строку."""
    accent = text.startswith("!")
    lines = text.lstrip("!").split("\n")
    f = font(60)
    lh, pad_x, pad_y = 84, 30, 6
    img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    top = y0 - lh * len(lines) / 2
    for i, line in enumerate(lines):                      # плашки строк слегка перекрываются и сливаются
        w = d.textlength(line, font=f)
        d.rounded_rectangle((W / 2 - w / 2 - pad_x, top + lh * i - pad_y, W / 2 + w / 2 + pad_x, top + lh * (i + 1) + pad_y),
                            26, fill=NAVY + (215,))
    for i, line in enumerate(lines):
        d.text((W / 2, top + lh * i + lh / 2), line, font=f, anchor="mm",
               fill=YELLOW if accent else (255, 255, 255))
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
    for k, (text, t_in, t_out, *y) in enumerate([] if NO_CAPTIONS else s.get("caps", [])):
        png = tmp / f"cap{idx}_{k}.png"
        caption_png(png, TRANSLATION[text] if TRANSLATION else text, y[0] if y else s.get("cap_y", CAP_Y))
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


def _whistle(freq, d):
    """Художественный свист: синус с вибрато и лёгким придыханием."""
    t = au.t_axis(d)
    f = freq * (1 + 0.012 * np.sin(2 * np.pi * 5.5 * t) * np.minimum(1, t / 0.12))
    f *= 1 - 0.03 * np.exp(-t * 40)                       # подъезд к ноте снизу
    y = np.sin(2 * np.pi * np.cumsum(f) / au.SR) + 0.08 * np.sin(4 * np.pi * np.cumsum(f) / au.SR)
    y += 0.03 * au.rng.standard_normal(len(t))
    return y * au.env_adsr(len(t), 0.03, 0.06)


def _tuba(freq, d):
    t = au.t_axis(d)
    y = sum(np.sin(2 * np.pi * freq * k * t) / k ** 1.6 for k in range(1, 7))
    return y * np.exp(-t * 3.5) * au.env_adsr(len(t), 0.012, 0.05)


# Полька «ум-па» в до мажоре: туба на сильные доли, щипки на слабые, мелодию
# насвистывают.  Такт = 2 доли; на такт: аккорд и 4 восьмых мелодии (0 - пауза).
_POLKA = [
    ((48, 55), (64, 67, 72), (76, 79, 84, 79)), ((48, 55), (64, 67, 72), (76, 79, 84, 0)),
    ((43, 50), (62, 65, 71), (74, 79, 83, 79)), ((43, 50), (62, 65, 71), (74, 79, 83, 0)),
    ((43, 50), (62, 65, 71), (77, 81, 83, 86)), ((43, 50), (62, 65, 71), (86, 83, 79, 77)),
    ((48, 55), (64, 67, 72), (76, 79, 84, 88)), ((48, 55), (64, 67, 72), (84, 0, 0, 0)),
    ((41, 48), (65, 69, 72), (81, 84, 89, 84)), ((41, 48), (65, 69, 72), (81, 84, 89, 0)),
    ((48, 55), (64, 67, 72), (79, 84, 88, 84)), ((48, 55), (64, 67, 72), (79, 84, 88, 0)),
    ((43, 50), (62, 65, 71), (77, 79, 83, 86)), ((43, 50), (62, 65, 71), (89, 86, 83, 79)),
    ((48, 55), (64, 67, 72), (84, 88, 91, 88)), ((48, 55), (64, 67, 72), (84, 0, 0, 0)),
]


def music_polka(duration, bpm=126):
    beat = 60 / bpm
    out = np.zeros(int(duration * au.SR) + 2 * au.SR)
    t0 = 0.0
    while t0 < duration:
        for bass, chord, mel in _POLKA:
            for k in range(2):
                au.place(out, _tuba(au._midi(bass[k]), beat * 0.9), t0 + k * beat, 0.34)
                for j, m in enumerate(chord):                                   # «па» на слабую долю
                    au.place(out, au._pluck(au._midi(m), beat * 0.35, 0.9), t0 + k * beat + beat / 2 + j * 0.008, 0.10)
                au.place(out, au.sfx_tick(1400.0), t0 + k * beat + beat / 2, 0.05)  # коробочка
            i = 0
            while i < 4:
                if mel[i]:
                    n = 1
                    while i + n < 4 and mel[i + n] == 0:                         # пауза продлевает ноту
                        n += 1
                    au.place(out, _whistle(au._midi(mel[i]), beat / 2 * n * 0.95), t0 + i * beat / 2, 0.20)
                    i += n
                else:
                    i += 1
            t0 += 2 * beat
    return au.reverb(out, wet=0.12, decay=0.12, length=0.3)[: int(duration * au.SR)]


def arena_bed(clips, total, tmp):
    """Шум арены без голосов рядом с камерой.

    Голоса у камеры и крики гораздо громче ровного гула катка, поэтому берём
    из всех исходников только тихие участки (по энергии в речевой полосе
    250-3500 Гц), склеиваем их внахлёст и растягиваем на весь ролик.  Звук
    при этом не синхронен с картинкой - для ровного гула это незаметно.
    """
    sr, hop = au.SR, int(0.25 * au.SR)
    tracks = []
    for key, path in sorted(clips.items()):
        wav = tmp / f"src_{key}.wav"
        run(["ffmpeg", "-y", "-i", str(path), "-vn", "-af", "highpass=f=100", "-ac", "1", "-ar", str(sr),
             "-c:a", "pcm_s16le", str(wav)])
        x = au.read_wav(wav)
        f = np.fft.rfftfreq(hop, 1 / sr)
        band = (f > 250) & (f < 3500)
        lvl = np.array([10 * np.log10((np.abs(np.fft.rfft(x[i:i + hop] * np.hanning(hop))) ** 2)[band].sum() / hop + 1e-12)
                        for i in range(0, len(x) - hop, hop)])
        tracks.append((x, lvl))
    all_lvl = np.concatenate([lv for _, lv in tracks])
    med = np.median(all_lvl)
    hi = np.percentile(all_lvl, 35)           # тише этого - гул без близких голосов
    lo = med - 12                             # ещё тише - запись ещё не «проснулась»
    pieces = []
    for x, lvl in tracks:
        ok = (lvl < hi) & (lvl > lo)
        i = 0
        while i < len(ok):
            j = i
            while j < len(ok) and ok[j]:
                j += 1
            if j - i >= 4:                    # участки от секунды
                pieces.append(x[i * hop: j * hop])
            i = max(j, i + 1)
    if not pieces:
        return np.zeros(int(total * sr))
    xf = int(0.3 * sr)
    bed = np.zeros(0)
    k = 0
    while len(bed) < int(total * sr) + xf:
        pc = pieces[k % len(pieces)].copy()
        k += 1
        pc[:xf] *= np.linspace(0, 1, xf)
        pc[-xf:] *= np.linspace(1, 0, xf)
        if len(bed) >= xf:
            bed[-xf:] += pc[:xf]
            bed = np.concatenate([bed, pc[xf:]])
        else:
            bed = pc
    bed = bed[: int(total * sr)]
    return bed / (np.sqrt(np.mean(bed ** 2)) or 1.0) * 0.07   # ровный негромкий фон


def build_audio(clips, durs, tmp, out_wav, with_music=True):
    total = sum(durs)
    n = int(total * au.SR)
    fx = np.zeros(n)
    bank = sfx_bank()
    t0 = 0.0
    for s, d in zip(SEGMENTS, durs):
        for name, at, gain in s.get("sfx", []):
            if NO_CAPTIONS and name in CAPTION_SFX:
                continue
            au.place(fx, bank[name], t0 + at, gain)
        t0 += d
    mix = AMBIENT_GAIN * arena_bed(clips, total, tmp) + SFX_GAIN * fx * (1.0 if with_music else 0.6)
    if with_music:
        mix += MUSIC_GAIN * au.normalize(music_polka(total), 1.0)[:n]
    else:
        mix *= 2.0
    fo = int(1.2 * au.SR)
    mix[-fo:] *= np.linspace(1, 0, fo) ** 1.5
    mix[: int(0.05 * au.SR)] *= np.linspace(0, 1, int(0.05 * au.SR))
    au.write_wav(out_wav, np.tanh(mix * 1.3) * 0.92)


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if len(args) != 2:
        sys.exit(__doc__)
    clips = find_clips(Path(args[0]))
    out = Path(args[1])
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
        # --both: одна и та же картинка с музыкой и рядом файл *_no_music без неё
        variants = [(out, "--no-music" not in sys.argv)]
        if "--both" in sys.argv:
            variants = [(out, True), (out.with_name(out.stem + "_no_music" + out.suffix), False)]
        for target, with_music in variants:
            wav = tmp / "mix.wav"
            build_audio(clips, durs, tmp, wav, with_music=with_music)
            run(["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(lst), "-i", str(wav),
                 "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-shortest", "-movflags", "+faststart", str(target)])
            print(f"готово: {target} ({sum(durs):.1f} c)")


if __name__ == "__main__":
    main()
