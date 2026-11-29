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


def smooth_noise(n, rate=30.0, seed_rng=None):
    """Slow random wobble in -1..1 (linear interpolation of `rate` values/s)."""
    r = seed_rng or rng
    k = max(2, int(n / SR * rate) + 2)
    return np.interp(np.linspace(0, k - 1, n), np.arange(k), r.uniform(-1, 1, k))


def voiced(f0, tilt=1.0, max_harm=40, rough=0.0, jitter=0.008, duty=None):
    """Band-limited "vocal cord" buzz with a time-varying pitch (additive).

    tilt   : harmonic k has amplitude 1/k**tilt (1 = sawtooth, higher = softer)
    duty   : if set, use a narrow pulse spectrum instead (nasal / reedy: duck)
    rough  : 0..1 amplitude of a period-doubling sub-harmonic; real animal
             calls are rarely clean, this is what makes them growl / rasp
    jitter : slow random pitch drift so the tone never sounds like a synth
    """
    n = len(f0)
    f0 = f0 * (1 + jitter * smooth_noise(n))
    phase = 2 * np.pi * np.cumsum(f0) / SR
    out = np.zeros(n)
    for k in range(1, max_harm + 1):
        amp = (math.sin(math.pi * k * duty) / k) if duty else 1 / k ** tilt
        out += ((k * f0) < SR * 0.45) * np.sin(k * phase) * amp
    if np.any(rough):
        out *= 1 + rough * np.sin(phase / 2 + 0.7)
    return out


_IR = {}


def reverb(x, wet=0.12, decay=0.09, length=0.22):
    """Tiny "room": convolution with decaying noise (FFT), keeps a short tail."""
    key = (decay, length)
    if key not in _IR:
        r = np.random.default_rng(99)
        t = t_axis(length)
        ir = r.standard_normal(len(t)) * np.exp(-t / decay)
        ir[: int(0.006 * SR)] = 0
        _IR[key] = ir / np.sqrt(np.sum(ir ** 2))
    ir = _IR[key]
    n = len(x) + len(ir) - 1
    size = 1 << (n - 1).bit_length()
    y = np.fft.irfft(np.fft.rfft(x, size) * np.fft.rfft(ir, size), size)[:n]
    out = np.concatenate([x, np.zeros(len(ir) - 1)]) + wet * y
    fade = int(0.05 * SR)
    out[-fade:] *= np.linspace(1, 0, fade)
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
        # unity gain at the resonance peak, whatever the frequency (a plain 1-r
        # would boost low formants ~10x and make everything boomy)
        g = (1 - r) * math.sqrt(1 - 2 * r * math.cos(4 * math.pi * f / SR) + r * r)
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
#
# Each call = a buzzy source (pitch contour f0, some roughness and breath
# noise) pushed through 3 moving formant resonators that imitate the mouth
# shape of the onomatopoeia: M-OO, W-OO-F, M-I-A-O-W, QU-A-CK, OI-NK, B-AA.
# Pitches are kept above ~110 Hz and the 2nd formant is strong, so the calls
# survive tiny phone speakers.
# ---------------------------------------------------------------------------

def _finish(y, lp=None, hp=150):
    y = y - lowpass(y, hp)  # thin out the rumble a phone cannot play anyway
    if lp:
        y = lowpass(y, lp)
    return normalize(reverb(normalize(y)), 0.9)


def moo():
    """Long, low "mmMOOOOoo": closed-lips hum that opens into a round OO, pitch
    arches up and sags at the end, raspy at both ends."""
    d = 1.75
    n = int(d * SR)
    f0 = curve([(0, 118), (0.12, 125), (0.35, 172), (0.7, 160), (1, 112)], n)
    rough = curve([(0, 0.4), (0.3, 0.12), (0.8, 0.12), (1, 0.35)], n)
    src = voiced(f0, tilt=1.15, max_harm=60, rough=rough, jitter=0.012) + 0.03 * rng.standard_normal(n)
    f1 = curve([(0, 250), (0.14, 270), (0.3, 430), (0.75, 400), (1, 300)], n)
    f2 = curve([(0, 700), (0.14, 720), (0.3, 880), (0.75, 820), (1, 700)], n)
    lips = curve([(0, 0.15), (0.12, 0.2), (0.28, 1), (1, 1)], n)  # "mm" -> mouth opens
    y = formants(src, [(f1, 80, 1.0), (f2, 110, 1.6 * lips), (2300, 250, 0.3 * lips)])
    y *= curve([(0, 0), (0.06, 0.55), (0.14, 0.6), (0.32, 1), (0.8, 0.9), (1, 0)], n)
    return _finish(y, 3200, hp=260)


def woof():
    """Two short barks: explosive start, pitch drops fast, lots of breath."""
    out = np.zeros(int(0.6 * SR))
    for at, scale, gain in ((0.0, 1.0, 1.0), (0.34, 0.93, 0.9)):
        d = 0.2
        n = int(d * SR)
        f0 = curve([(0, 430), (0.2, 520), (1, 250)], n) * scale
        src = voiced(f0, tilt=1.0, max_harm=40, rough=0.4, jitter=0.02) + 0.55 * rng.standard_normal(n)
        f1 = curve([(0, 350), (0.2, 820), (1, 520)], n)     # W -> O
        f2 = curve([(0, 800), (0.2, 1500), (1, 1100)], n)
        y = formants(src, [(f1, 140, 1.0), (f2, 200, 1.0), (2700, 350, 0.45)])
        y *= curve([(0, 0), (0.04, 1), (0.5, 0.6), (1, 0)], n)
        place(out, normalize(y), at, gain)
    return _finish(out)


def meow():
    """M-I-A-O-W: pitch climbs then falls, mouth opens wide in the middle."""
    d = 1.05
    n = int(d * SR)
    t = t_axis(d)
    vib = 1 + curve([(0, 0), (0.5, 0.004), (1, 0.016)], n) * np.sin(2 * np.pi * 6 * t)
    f0 = curve([(0, 470), (0.25, 700), (0.6, 660), (1, 430)], n) * vib
    src = voiced(f0, tilt=1.25, max_harm=30, rough=0.05) + 0.03 * rng.standard_normal(n)
    f1 = curve([(0, 300), (0.1, 330), (0.42, 950), (0.7, 750), (1, 450)], n)
    f2 = curve([(0, 2300), (0.1, 2600), (0.42, 1700), (0.7, 1200), (1, 900)], n)
    y = formants(src, [(f1, 120, 1.0), (f2, 170, 1.2), (3400, 300, 0.35)])
    y *= curve([(0, 0), (0.07, 0.45), (0.35, 1), (0.75, 0.8), (1, 0)], n)
    return _finish(y)


def quack():
    """Two nasal, reedy quacks: narrow-pulse source, strong rasp, bright formants."""
    out = np.zeros(int(0.56 * SR))
    for at, scale, gain in ((0.0, 1.0, 1.0), (0.3, 0.92, 0.85)):
        d = 0.21
        n = int(d * SR)
        f0 = curve([(0, 300), (0.25, 310), (1, 235)], n) * scale
        src = voiced(f0, duty=0.1, max_harm=60, rough=0.5, jitter=0.015) + 0.12 * rng.standard_normal(n)
        f1 = curve([(0, 650), (0.2, 1250), (1, 1050)], n)   # QU -> A
        y = formants(src, [(f1, 140, 1.0), (2300, 200, 0.8), (3300, 300, 0.4)])
        y *= curve([(0, 0), (0.05, 1), (0.7, 0.85), (1, 0)], n)
        place(out, normalize(y), at, gain)
    return _finish(out)


def oink():
    """Two snorty grunts that squeal upwards: O (rattling, low) -> I (higher) -> NK."""
    out = np.zeros(int(0.72 * SR))
    for at, gain in ((0.0, 1.0), (0.4, 0.9)):
        d = 0.3
        n = int(d * SR)
        t = t_axis(d)
        f0 = curve([(0, 110), (0.45, 128), (0.8, 215), (1, 195)], n)
        snort = 0.5 + 0.5 * np.tanh(4 * np.sin(2 * np.pi * 32 * t))         # 32 Hz rattle
        amp = 1 - curve([(0, 0.85), (0.5, 0.7), (1, 0.2)], n) * (1 - snort)
        src = (voiced(f0, tilt=1.0, max_harm=50, rough=0.3) + 0.5 * rng.standard_normal(n)) * amp
        f1 = curve([(0, 480), (0.5, 420), (1, 300)], n)
        f2 = curve([(0, 950), (0.4, 1200), (0.85, 2100), (1, 2000)], n)
        y = formants(src, [(f1, 130, 0.8), (f2, 200, 1.5), (2900, 350, 0.5)])
        y *= curve([(0, 0), (0.06, 1), (0.75, 0.9), (1, 0)], n)
        place(out, normalize(y), at, gain)
    return _finish(out, 5000, hp=320)


def baa():
    """B-AAAA: bright "a" vowel with the trembling bleat getting stronger."""
    d = 1.1
    n = int(d * SR)
    t = t_axis(d)
    vib = np.sin(2 * np.pi * 9 * t)
    depth = curve([(0, 0.2), (0.2, 0.7), (1, 1.0)], n)
    f0 = curve([(0, 340), (0.12, 385), (0.7, 360), (1, 315)], n) * (1 + 0.05 * depth * vib)
    src = voiced(f0, tilt=1.0, max_harm=40, rough=0.2) + 0.08 * rng.standard_normal(n)
    f1 = curve([(0, 350), (0.07, 780), (1, 740)], n)      # lips pop open: B -> AA
    f2 = curve([(0, 1100), (0.07, 1750), (1, 1680)], n)
    y = formants(src, [(f1, 150, 1.0), (f2, 190, 1.3), (2700, 300, 0.5)])
    y *= curve([(0, 0), (0.03, 0.9), (0.15, 1), (0.85, 0.85), (1, 0)], n)
    y *= 1 - 0.38 * depth * (0.5 - 0.5 * vib)
    return _finish(y)


ANIMAL_SOUNDS = {"cow": moo, "dog": woof, "cat": meow, "duck": quack, "pig": oink, "sheep": baa}


# ---------------------------------------------------------------------------
# sound effects
# ---------------------------------------------------------------------------

def sfx_tick(pitch=784.0):
    """Woodblock/xylophone note - the countdown plays G-A-B and the reveal lands on C."""
    d = 0.22
    t = t_axis(d)
    y = np.sin(2 * np.pi * pitch * t) * np.exp(-t * 22) + 0.4 * np.sin(2 * np.pi * pitch * 3.9 * t) * np.exp(-t * 60)
    return y * env_adsr(len(t), 0.002, 0.02) * 0.8


def sfx_blip(pitch=1046.5):
    """Bubbly "bloop" for things popping onto the screen."""
    d = 0.14
    t = t_axis(d)
    f = pitch * (0.75 + 0.25 * np.minimum(1, t / 0.04))
    return np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * 26) * env_adsr(len(t), 0.003, 0.02) * 0.8


def sfx_boing():
    """Springy hop."""
    d = 0.28
    t = t_axis(d)
    f = 280 + 420 * (t / d) ** 0.6 + 25 * np.sin(2 * np.pi * 30 * t)
    y = np.sin(2 * np.pi * np.cumsum(f) / SR) + 0.3 * np.sin(4 * np.pi * np.cumsum(f) / SR)
    return normalize(y * np.exp(-t * 7) * env_adsr(len(t), 0.005, 0.05), 0.6)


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
# background music: original bouncy loop in C major, 120 BPM
# chords C | G | Am | F G, two alternating 4-bar melodies (A / B)
# ---------------------------------------------------------------------------

def _pluck(freq, d, bright=1.0):
    t = t_axis(d)
    w = (np.sin(2 * np.pi * freq * t) + 0.35 * bright * np.sin(4 * np.pi * freq * t)
         + 0.12 * bright * np.sin(6 * np.pi * freq * t))
    return w * np.exp(-t * 5) * env_adsr(len(t), 0.004, 0.03)


def _mallet(freq, d):
    """Marimba / xylophone bar: fundamental + fast-dying 4th and 10th partials."""
    t = t_axis(max(d, 0.25))
    w = (np.sin(2 * np.pi * freq * t) * np.exp(-t * 7)
         + 0.45 * np.sin(2 * np.pi * freq * 4 * t) * np.exp(-t * 20)
         + 0.2 * np.sin(2 * np.pi * freq * 10 * t) * np.exp(-t * 55))
    return w * env_adsr(len(t), 0.002, 0.04)


def _kick():
    t = t_axis(0.22)
    f = 55 + 110 * np.exp(-t * 35)
    return np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * 16)


def _clap():
    n = int(0.12 * SR)
    t = np.arange(n) / SR
    y = resonator(rng.standard_normal(n), 1700, 1400) * np.exp(-t * 38)
    return normalize(y, 1.0)


def _midi(m):
    return 440.0 * 2 ** ((m - 69) / 12)


_C, _G, _AM, _F = (60, 64, 67), (55, 59, 62), (57, 60, 64), (53, 57, 60)
_CHORDS = [_C, _C, _G, _G, _AM, _AM, _F, _G]  # one entry per half bar (2 beats)
_MELODY_A = [(0, 76, .5), (.5, 79, .5), (1, 84, 1), (2, 79, .5), (2.5, 76, .5), (3, 79, 1),
             (4, 74, .5), (4.5, 79, .5), (5, 83, 1), (6, 79, .5), (6.5, 74, .5), (7, 79, 1),
             (8, 76, .5), (8.5, 81, .5), (9, 84, 1), (10, 81, .5), (10.5, 76, .5), (11, 81, 1),
             (12, 77, .5), (12.5, 81, .5), (13, 84, 1), (14, 83, .5), (14.5, 86, .5), (15, 79, 1)]
_MELODY_B = [(0, 84, 1), (1, 79, .5), (1.5, 76, .5), (2, 79, 1), (3, 76, .5), (3.5, 79, .5),
             (4, 83, 1), (5, 79, .5), (5.5, 74, .5), (6, 79, 1), (7, 74, .5), (7.5, 79, .5),
             (8, 81, 1), (9, 76, .5), (9.5, 72, .5), (10, 76, 1), (11, 81, .5), (11.5, 84, .5),
             (12, 81, .5), (12.5, 79, .5), (13, 77, 1), (14, 79, .5), (14.5, 83, .5), (15, 86, 1)]


def music(duration, bpm=120):
    beat = 60 / bpm
    out = np.zeros(int(duration * SR) + 2 * SR)
    kick, clap = _kick(), _clap()
    phrase = 16 * beat
    t0, k_phrase = 0.0, 0
    while t0 < duration:
        for half, ch in enumerate(_CHORDS):
            b0 = t0 + half * 2 * beat
            root = ch[0] - 12 if ch[0] - 12 >= 45 else ch[0]                     # keep the bass phone-audible
            place(out, _pluck(_midi(root), beat * 1.2, 0.8), b0, 0.42)           # bouncing bass: root, fifth
            place(out, _pluck(_midi(root + 7), beat * 0.6, 0.8), b0 + 1.5 * beat, 0.26)
            place(out, kick, b0, 0.5)
            place(out, clap, b0 + beat, 0.11)
            for k in range(2):                                                   # off-beat ukulele-ish strum
                for j, m in enumerate(ch):
                    place(out, _pluck(_midi(m + 12), beat * 0.5, 0.7), b0 + k * beat + beat / 2 + j * 0.012, 0.075)
            for k in range(4):                                                   # shaker
                n = int(0.04 * SR)
                hh = rng.standard_normal(n) * np.exp(-np.arange(n) / SR * 90)
                place(out, hh, b0 + k * beat / 2, 0.028 if k % 2 == 0 else 0.05)
        second = k_phrase % 2 == 1
        for off, m, dur in (_MELODY_B if second else _MELODY_A):
            place(out, _mallet(_midi(m), beat * dur), t0 + off * beat, 0.24)
            if second:                                                           # glockenspiel doubling
                place(out, _mallet(_midi(m + 12), beat * dur), t0 + off * beat, 0.06)
        t0 += phrase
        k_phrase += 1
    return reverb(out, wet=0.10, decay=0.12, length=0.3)[: int(duration * SR)]


def soft_limit(x, drive=1.4):
    """Gentle tanh limiter: louder average level without hard clipping."""
    x = normalize(x, 1.0)
    return normalize(np.tanh(x * drive), 0.95)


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
