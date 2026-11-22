"""Audio: synthesized animal sounds, sound effects, background music, mixing.

Everything is generated with numpy (no samples / no copyrighted audio), so the
whole soundtrack is original and safe for YouTube Content ID.
"""

from __future__ import annotations

import math
import wave

import numpy as np

SR = 44100


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def t_axis(dur):
    return np.arange(int(dur * SR)) / SR


def curve(points, n):
    """Piecewise-linear curve through (time_fraction, value) points, n samples."""
    xs = np.array([p[0] for p in points], float)
    ys = np.array([p[1] for p in points], float)
    return np.interp(np.linspace(0, 1, n), xs, ys)


def env_adsr(n, a=0.02, r=0.1, curve_pow=1.0):
    e = np.ones(n)
    na, nr = max(1, int(a * SR)), max(1, int(r * SR))
    e[:na] = np.linspace(0, 1, na)
    e[-nr:] *= np.linspace(1, 0, nr) ** curve_pow
    return e


def saw_from_f0(f0, max_harm=40):
    """Band-limited sawtooth with time-varying pitch (additive)."""
    phase = 2 * np.pi * np.cumsum(f0) / SR
    out = np.zeros_like(f0)
    nyq = SR / 2
    for k in range(1, max_harm + 1):
        mask = (k * f0) < nyq * 0.9
        out += mask * np.sin(k * phase) / k
    return out


def pulse_from_f0(f0, duty=0.2, max_harm=40):
    phase = 2 * np.pi * np.cumsum(f0) / SR
    out = np.zeros_like(f0)
    for k in range(1, max_harm + 1):
        mask = (k * f0) < SR * 0.45
        out += mask * np.sin(k * phase) * np.sin(math.pi * k * duty) / k
    return out


def resonator(x, freq, bw):
    """Two-pole resonant band-pass with time-varying centre frequency.

    `freq`/`bw` may be scalars or arrays. Coefficients are updated every 32
    samples which is plenty for formant sweeps and keeps pure Python fast.
    """
    n = len(x)
    freq = np.broadcast_to(np.asarray(freq, float), (n,))
    bw = np.broadcast_to(np.asarray(bw, float), (n,))
    y = np.zeros(n)
    y1 = y2 = 0.0
    xl = x.tolist()
    for start in range(0, n, 32):
        f, b = freq[start], bw[start]
        r = math.exp(-math.pi * b / SR)
        a1 = 2 * r * math.cos(2 * math.pi * f / SR)
        a2 = -r * r
        g = 1 - r
        for i in range(start, min(start + 32, n)):
            v = g * xl[i] + a1 * y1 + a2 * y2
            y2, y1 = y1, v
            y[i] = v
    return y


def formants(src, fs):
    """Sum of resonators: fs = [(freq_curve, bandwidth, gain), ...]."""
    out = np.zeros_like(src)
    for f, bw, g in fs:
        out += g * resonator(src, f, bw)
    return out


def normalize(x, peak=0.9):
    m = np.max(np.abs(x)) or 1.0
    return x / m * peak


def lowpass(x, cutoff):
    """One-pole low-pass (cheap)."""
    a = math.exp(-2 * math.pi * cutoff / SR)
    y = np.zeros_like(x)
    acc = 0.0
    for i, v in enumerate(x.tolist()):
        acc = (1 - a) * v + a * acc
        y[i] = acc
    return y


def place(dst, src, at, gain=1.0):
    i = int(at * SR)
    if i >= len(dst):
        return
    j = min(len(dst), i + len(src))
    dst[i:j] += src[: j - i] * gain


rng = np.random.default_rng(7)


# ---------------------------------------------------------------------------
# animal sounds (source-filter "vocal" synthesis)
# ---------------------------------------------------------------------------

def moo():
    d = 1.7
    n = int(d * SR)
    t = t_axis(d)
    f0 = curve([(0, 92), (0.2, 128), (0.65, 122), (1, 84)], n) * (1 + 0.012 * np.sin(2 * np.pi * 5 * t))
    src = saw_from_f0(f0, 60) + 0.05 * rng.standard_normal(n)
    f1 = curve([(0, 260), (0.2, 420), (0.7, 380), (1, 300)], n)
    f2 = curve([(0, 600), (0.2, 850), (0.7, 800), (1, 650)], n)
    y = formants(src, [(f1, 90, 1.0), (f2, 120, 0.55), (2400, 250, 0.08)])
    y *= curve([(0, 0), (0.08, 0.7), (0.25, 1), (0.8, 0.9), (1, 0)], n)
    return normalize(lowpass(y, 2500))


def woof():
    out = np.zeros(int(0.75 * SR))
    for k, at in enumerate((0.0, 0.36)):
        d = 0.24
        n = int(d * SR)
        f0 = curve([(0, 380), (0.25, 460), (1, 230)], n) * (1 - 0.05 * k)
        src = saw_from_f0(f0, 30) + 0.45 * rng.standard_normal(n)
        f1 = curve([(0, 450), (0.3, 750), (1, 500)], n)
        y = formants(src, [(f1, 160, 1.0), (1300, 220, 0.6), (2600, 400, 0.2)])
        y *= np.exp(-t_axis(d) * 14) * env_adsr(n, a=0.006, r=0.04)
        place(out, normalize(y), at)
    return normalize(out)


def meow():
    d = 1.0
    n = int(d * SR)
    t = t_axis(d)
    f0 = curve([(0, 520), (0.3, 780), (0.6, 700), (1, 480)], n) * (1 + 0.01 * np.sin(2 * np.pi * 6 * t))
    src = saw_from_f0(f0, 25)
    f1 = curve([(0, 300), (0.12, 350), (0.4, 850), (0.75, 700), (1, 450)], n)
    f2 = curve([(0, 1800), (0.12, 2300), (0.4, 1500), (0.75, 1100), (1, 900)], n)
    y = formants(src, [(f1, 110, 1.0), (f2, 160, 0.7), (3200, 300, 0.15)])
    y *= curve([(0, 0), (0.06, 0.5), (0.3, 1), (0.8, 0.8), (1, 0)], n)
    return normalize(y)


def quack():
    out = np.zeros(int(0.85 * SR))
    for k, at in enumerate((0.0, 0.42)):
        d = 0.3
        n = int(d * SR)
        f0 = curve([(0, 260), (0.3, 290), (1, 200)], n)
        src = pulse_from_f0(f0, duty=0.12, max_harm=60) + 0.1 * rng.standard_normal(n)
        y = formants(src, [(curve([(0, 700), (0.25, 1100), (1, 900)], n), 120, 1.0),
                           (1800, 150, 0.9), (2900, 220, 0.4)])
        y *= curve([(0, 0), (0.05, 1), (0.6, 0.8), (1, 0)], n)
        place(out, normalize(y), at)
    return normalize(out)


def oink():
    out = np.zeros(int(0.8 * SR))
    for at in (0.0, 0.38):
        d = 0.28
        n = int(d * SR)
        t = t_axis(d)
        f0 = curve([(0, 140), (0.4, 170), (1, 120)], n)
        rattle = 0.55 + 0.45 * np.sign(np.sin(2 * np.pi * 34 * t))  # snorty grunt
        src = (saw_from_f0(f0, 50) + 0.6 * rng.standard_normal(n)) * rattle
        y = formants(src, [(curve([(0, 350), (0.4, 600), (1, 400)], n), 120, 1.0),
                           (1100, 180, 0.6), (2300, 300, 0.2)])
        y *= curve([(0, 0), (0.08, 1), (0.7, 0.8), (1, 0)], n)
        place(out, normalize(y), at)
    return normalize(lowpass(out, 3500))


def baa():
    d = 1.15
    n = int(d * SR)
    t = t_axis(d)
    trem = 1 + 0.07 * np.sin(2 * np.pi * 7.5 * t)  # the "bleat" wobble
    f0 = curve([(0, 300), (0.15, 340), (1, 300)], n) * trem
    src = saw_from_f0(f0, 30) + 0.12 * rng.standard_normal(n)
    f1 = curve([(0, 400), (0.15, 800), (1, 750)], n)
    f2 = curve([(0, 1900), (0.15, 1300), (1, 1250)], n)
    y = formants(src, [(f1, 140, 1.0), (f2, 180, 0.7), (2800, 300, 0.25)])
    y *= curve([(0, 0), (0.05, 0.8), (0.2, 1), (0.85, 0.9), (1, 0)], n) * (0.8 + 0.2 * trem)
    return normalize(y)


ANIMAL_SOUNDS = {"cow": moo, "dog": woof, "cat": meow, "duck": quack, "pig": oink, "sheep": baa}


# ---------------------------------------------------------------------------
# sound effects
# ---------------------------------------------------------------------------

def sfx_tick(pitch=1200):
    d = 0.09
    t = t_axis(d)
    return np.sin(2 * np.pi * pitch * t) * np.exp(-t * 60) * 0.8


def sfx_pop():
    d = 0.35
    t = t_axis(d)
    f = 300 + 1500 * (t / d)
    chirp = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * 9)
    noise = rng.standard_normal(len(t)) * np.exp(-t * 40) * 0.4
    return normalize(chirp + noise, 0.8)


def sfx_sparkle():
    out = np.zeros(int(0.9 * SR))
    for k, note in enumerate((1568, 2093, 2637, 3136)):
        d = 0.5
        t = t_axis(d)
        tone = (np.sin(2 * np.pi * note * t) + 0.3 * np.sin(2 * np.pi * note * 2.01 * t)) * np.exp(-t * 8)
        place(out, tone, k * 0.07)
    return normalize(out, 0.5)


def sfx_whoosh():
    d = 0.4
    n = int(d * SR)
    noise = rng.standard_normal(n)
    y = resonator(noise, curve([(0, 400), (1, 3000)], n), 600)
    y *= np.sin(np.linspace(0, np.pi, n))
    return normalize(y, 0.45)


# ---------------------------------------------------------------------------
# background music: cheerful 4-chord loop (I-V-vi-IV in C), 120 BPM
# ---------------------------------------------------------------------------

def _pluck(freq, d, bright=1.0):
    t = t_axis(d)
    w = (np.sin(2 * np.pi * freq * t) + 0.35 * bright * np.sin(4 * np.pi * freq * t)
         + 0.12 * bright * np.sin(6 * np.pi * freq * t))
    return w * np.exp(-t * 5) * env_adsr(len(t), 0.004, 0.03)


def _midi(m):
    return 440.0 * 2 ** ((m - 69) / 12)


def music(duration, bpm=120):
    beat = 60 / bpm
    out = np.zeros(int(duration * SR) + SR)
    chords = [(60, 64, 67), (55, 59, 62), (57, 60, 64), (53, 57, 60)]  # C G Am F
    melody = [  # (beat offset within the 4-bar phrase, midi note)
        (0, 72), (1, 76), (2, 79), (3, 76), (4, 74), (5, 71), (6, 74), (7, 79),
        (8, 76), (9, 72), (10, 76), (11, 81), (12, 77), (13, 76), (14, 74), (15, 72)]
    phrase = 16 * beat
    t0 = 0.0
    while t0 < duration:
        for bar, ch in enumerate(chords):
            b0 = t0 + bar * 4 * beat
            place(out, _pluck(_midi(ch[0] - 24), beat * 2, 0.3), b0, 0.5)          # bass
            place(out, _pluck(_midi(ch[0] - 24), beat * 2, 0.3), b0 + 2 * beat, 0.4)
            for k in range(4):                                                   # off-beat chord stabs
                for m in ch:
                    place(out, _pluck(_midi(m), beat * 0.5, 0.6), b0 + k * beat + beat / 2, 0.09)
            for k in range(8):                                                   # shaker
                n = int(0.04 * SR)
                hh = rng.standard_normal(n) * np.exp(-np.arange(n) / SR * 90)
                place(out, hh, b0 + k * beat / 2, 0.03 if k % 2 else 0.05)
        for off, m in melody:                                                    # xylophone melody
            place(out, _pluck(_midi(m), beat * 0.9, 1.0), t0 + off * beat, 0.22)
        t0 += phrase
    return out[: int(duration * SR)]


# ---------------------------------------------------------------------------
# io
# ---------------------------------------------------------------------------

def read_wav(path):
    with wave.open(str(path), "rb") as w:
        sr, ch, sw = w.getframerate(), w.getnchannels(), w.getsampwidth()
        data = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(float) / 32768
    if ch > 1:
        data = data.reshape(-1, ch).mean(axis=1)
    if sr != SR:
        data = np.interp(np.arange(int(len(data) * SR / sr)) * sr / SR, np.arange(len(data)), data)
    assert sw == 2
    return data


def write_wav(path, x):
    x = np.clip(x, -1, 1)
    stereo = np.repeat((x * 32767).astype(np.int16)[:, None], 2, axis=1)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(stereo.tobytes())


def trim_silence(x, thr=0.01, pad=0.03):
    idx = np.where(np.abs(x) > thr)[0]
    if len(idx) == 0:
        return x
    a = max(0, idx[0] - int(pad * SR))
    b = min(len(x), idx[-1] + int(pad * SR))
    return x[a:b]


def duck_envelope(voice, depth=0.35, attack=0.05, release=0.35):
    """Gain curve for the music: dips while the voice is speaking (side-chain)."""
    n = len(voice)
    hop = 441
    lvl = np.array([np.sqrt(np.mean(voice[i:i + hop] ** 2)) for i in range(0, n, hop)])
    active = (lvl > 0.01).astype(float)
    g = np.ones_like(active)
    cur = 1.0
    ka = hop / SR / attack
    kr = hop / SR / release
    for i, a in enumerate(active):
        target = depth if a else 1.0
        k = ka if target < cur else kr
        cur += (target - cur) * min(1.0, k)
        g[i] = cur
    return np.interp(np.arange(n), np.arange(len(g)) * hop, g)
