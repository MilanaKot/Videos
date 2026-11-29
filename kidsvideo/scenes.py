"""Frame compositor: turns a Timeline + time `t` into a 1080x1920 RGB frame.

Screen layout (YouTube Shorts safe zones respected):
    y    0-220   Shorts UI (search/camera) - background only
    y  230-290   progress dots (1..6)
    y  330-560   caption ("WHO IS THIS?", "IT'S A COW!")
    y  580-1360  stage: the animal stands on a hill, feet at y=1360
                 (sprite 860 px wide centred on x=540 -> character stays x<950)
    y 1400-1620  countdown 3-2-1  /  big animal NAME
    y 1650-1920  Shorts UI (title, channel) - background only
    x  >950      Shorts UI buttons on the right - nothing important there

Only decoration (clouds, twinkles, sound-wave arcs, confetti) may drift into
the UI zones; text and characters never do.
"""

from __future__ import annotations

import math
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .characters import puppet

W, H = 1080, 1920
FEET_Y = 1360
STAGE_CX = 540
SPRITE_W = 860
DARK = (43, 35, 64)
ROOT = Path(__file__).resolve().parent.parent
FONT_BOLD = ROOT / "assets" / "fonts" / "Fredoka-700.ttf"

INTRO_BG = ("#5b8cff", "#b9d0ff")
OUTRO_BG = ("#ff7eb6", "#ffd36e")
CONFETTI = [(255, 94, 98), (255, 200, 61), (82, 214, 129), (70, 160, 255), (180, 110, 255), (255, 140, 200)]


# ---------------------------------------------------------------------------
# easing / small utils
# ---------------------------------------------------------------------------

def clamp(x, a=0.0, b=1.0):
    return max(a, min(b, x))


def ease_out_back(x, s=1.9):
    x = clamp(x) - 1
    return 1 + (s + 1) * x ** 3 + s * x ** 2


def ease_out_cubic(x):
    return 1 - (1 - clamp(x)) ** 3


def prog(t, start, dur):
    return clamp((t - start) / dur) if dur > 0 else float(t >= start)


def hex_rgb(h):
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


# ---------------------------------------------------------------------------
# cached drawing resources
# ---------------------------------------------------------------------------

@lru_cache(maxsize=None)
def font(size):
    return ImageFont.truetype(str(FONT_BOLD), size)


@lru_cache(maxsize=512)
def text_img(text, size, fill=(255, 255, 255), stroke=(43, 35, 64), sw=None, shadow=True):
    """Chunky outlined kid-style text, rendered once and cached."""
    sw = sw if sw is not None else max(4, size // 11)
    f = font(size)
    probe = ImageDraw.Draw(Image.new("RGBA", (1, 1)))
    box = probe.multiline_textbbox((0, 0), text, font=f, stroke_width=sw, align="center", spacing=size // 8)
    pad = sw + 14
    w, h = int(box[2] - box[0] + pad * 2), int(box[3] - box[1] + pad * 2)
    im = Image.new("RGBA", (w, h + 12), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    org = (pad - box[0], pad - box[1])
    if shadow:
        d.multiline_text((org[0], org[1] + 10), text, font=f, fill=stroke + (150,), stroke_width=sw,
                         stroke_fill=stroke + (150,), align="center", spacing=size // 8)
    d.multiline_text(org, text, font=f, fill=fill, stroke_width=sw, stroke_fill=stroke,
                     align="center", spacing=size // 8)
    return im


@lru_cache(maxsize=32)
def gradient(top, bottom):
    a, b = np.array(hex_rgb(top), float), np.array(hex_rgb(bottom), float)
    k = np.linspace(0, 1, H // 2)[:, None, None]
    col = a * (1 - k) + b * k
    return np.repeat(col, W // 2, axis=1)  # half-res H/2 x W/2 x 3


@lru_cache(maxsize=1)
def _theta():
    ys, xs = np.mgrid[0:H // 2, 0:W // 2]
    return np.arctan2(ys - 900 / 2, xs - STAGE_CX / 2), np.hypot(ys - 450, xs - 270)


@lru_cache(maxsize=8)
def cloud_img(w):
    """Soft white cartoon cloud (decoration only, slightly transparent)."""
    h = int(w * 0.5)
    s2 = 2
    im = Image.new("RGBA", (w * s2, h * s2), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    for cx, cy, r in ((0.25, 0.66, 0.2), (0.45, 0.45, 0.28), (0.68, 0.56, 0.24), (0.84, 0.72, 0.15),
                      (0.5, 0.74, 0.22)):
        d.ellipse([(cx - r) * w * s2, cy * h * s2 - r * w * s2, (cx + r) * w * s2, cy * h * s2 + r * w * s2],
                  fill=(255, 255, 255, 215))
    d.rectangle([0, int(h * 0.86) * s2, w * s2, h * s2], fill=(0, 0, 0, 0))  # flat bottom
    return im.resize((w, h), Image.LANCZOS)


CLOUDS = ((40, 120, 330, 16), (620, 610, 240, -11), (300, 880, 190, 22))  # x0, y, width, px/s
TWINKLES = [(90, 420), (985, 560), (150, 980), (1010, 1010), (70, 720), (940, 300), (520, 160), (800, 130)]


def background(colors, t):
    """Gradient + slowly rotating sun-rays + drifting clouds and twinkles."""
    th, r = _theta()
    rays = 0.5 + 0.5 * np.sin(14 * (th + t * 0.25))
    rays = np.clip((rays - 0.35) * 3, 0, 1) * np.clip(r / 120, 0, 1) * 0.22
    col = gradient(*colors)
    out = col + (255 - col) * rays[..., None]
    im = Image.fromarray(out.astype(np.uint8), "RGB").resize((W, H), Image.BILINEAR).convert("RGBA")
    for x0, y, w, v in CLOUDS:
        x = (x0 + v * t) % (W + w) - w
        blit(im, cloud_img(w), x, y + 8 * math.sin(t * 0.7 + x0))
    d = ImageDraw.Draw(im)
    for i, (x, y) in enumerate(TWINKLES):  # four-point sparkles that pulse in and out
        k = math.sin(t * 2.6 + i * 1.9)
        if k > 0:
            rr = 26 * k
            d.polygon([(x, y - rr), (x + rr * 0.22, y - rr * 0.22), (x + rr, y), (x + rr * 0.22, y + rr * 0.22),
                       (x, y + rr), (x - rr * 0.22, y + rr * 0.22), (x - rr, y), (x - rr * 0.22, y - rr * 0.22)],
                      fill=(255, 255, 255, 255))
    return im


@lru_cache(maxsize=1)
def ground():
    im = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    d.ellipse([-420, FEET_Y - 70, W + 420, FEET_Y + 1100], fill=(134, 222, 92), outline=DARK, width=10)
    d.ellipse([-300, FEET_Y - 20, W + 300, FEET_Y + 1100], fill=(108, 199, 72))
    d.ellipse([-200, FEET_Y + 260, W + 200, FEET_Y + 1300], fill=(96, 186, 66))
    rng = np.random.default_rng(3)
    for _ in range(26):  # grass tufts
        x = int(rng.uniform(20, W - 20))
        y = int(rng.uniform(FEET_Y + 40, H - 20))
        for dx, hgt in ((-13, 22), (0, 34), (13, 24)):
            d.line([(x + dx * 0.4, y), (x + dx, y - hgt)], fill=(74, 160, 56), width=7)
    for _ in range(14):  # little flowers on the hill
        x = int(rng.uniform(40, W - 40))
        y = int(rng.uniform(FEET_Y + 60, H - 40))
        c = CONFETTI[int(rng.integers(len(CONFETTI)))]
        for a in range(5):
            ang = a * 2 * math.pi / 5
            px, py = x + 16 * math.cos(ang), y + 16 * math.sin(ang)
            d.ellipse([px - 12, py - 12, px + 12, py + 12], fill=c + (255,))
        d.ellipse([x - 9, y - 9, x + 9, y + 9], fill=(255, 236, 120, 255))
    return im


def star_pts(cx, cy, r, rot=0.0):
    pts = []
    for i in range(10):
        rr = r if i % 2 == 0 else r * 0.45
        a = rot + i * math.pi / 5 - math.pi / 2
        pts.append((cx + rr * math.cos(a), cy + rr * math.sin(a)))
    return pts


# ---------------------------------------------------------------------------
# blitting with transforms
# ---------------------------------------------------------------------------

def blit(base, im, x, y, alpha=1.0):
    """alpha_composite `im` with its top-left at (x, y), clipping to the frame."""
    x, y = int(round(x)), int(round(y))
    if alpha < 1.0:
        im = im.copy()
        im.putalpha(im.getchannel("A").point(lambda v: int(v * alpha)))
    sx0, sy0 = max(0, -x), max(0, -y)
    sx1, sy1 = min(im.width, W - x), min(im.height, H - y)
    if sx1 <= sx0 or sy1 <= sy0:
        return
    if (sx0, sy0, sx1, sy1) != (0, 0, im.width, im.height):
        im = im.crop((sx0, sy0, sx1, sy1))
    base.alpha_composite(im, (x + sx0, y + sy0))


def transform(im, sx=1.0, sy=None, angle=0.0):
    sy = sx if sy is None else sy
    if abs(sx - 1) > 1e-3 or abs(sy - 1) > 1e-3:
        im = im.resize((max(1, int(im.width * sx)), max(1, int(im.height * sy))), Image.BILINEAR)
    if abs(angle) > 0.05:
        im = im.rotate(angle, resample=Image.BICUBIC, expand=True)
    return im


def blit_center(base, im, cx, cy, scale=1.0, angle=0.0, alpha=1.0):
    if scale <= 0.01 or alpha <= 0.01:
        return
    im = transform(im, scale, scale, angle)
    blit(base, im, cx - im.width / 2, cy - im.height / 2, alpha)


def blit_feet(base, im, cx, feet_y, sx=1.0, sy=1.0, angle=0.0, alpha=1.0):
    """Anchor at bottom-centre so squash & stretch keeps the feet on the ground."""
    h0 = im.height
    im = transform(im, sx, sy, angle)
    blit(base, im, cx - im.width / 2, feet_y - h0 * sy - (im.height - h0 * sy) / 2, alpha)


def iris(base, new_bg, p):
    """Circle-wipe transition: reveals `new_bg` from the centre, p in 0..1."""
    if p >= 1:
        return new_bg
    r = ease_out_cubic(p) * 1250
    mask = Image.new("L", (W, H), 0)
    ImageDraw.Draw(mask).ellipse([STAGE_CX - r, 960 - r, STAGE_CX + r, 960 + r], fill=255)
    return Image.composite(new_bg, base, mask)


# ---------------------------------------------------------------------------
# UI pieces
# ---------------------------------------------------------------------------

def zoom(base, k, cx=STAGE_CX, cy=980):
    """Camera punch-in around (cx, cy)."""
    if k <= 1.001:
        return base
    box = (cx - cx / k, cy - cy / k, cx + (W - cx) / k, cy + (H - cy) / k)
    return base.transform((W, H), Image.EXTENT, box, Image.BILINEAR)


def caption(base, text, t, t_on, y=450, size=118, color=(255, 255, 255), pulse=0.0):
    p = prog(t, t_on, 0.35)
    k = 1 + pulse * math.sin(t * 7)
    blit_center(base, text_img(text, size, color), W / 2, y, scale=(0.4 + 0.6 * ease_out_back(p)) * k)


def progress_dots(base, idx, total, t, accent):
    d = ImageDraw.Draw(base)
    gap = 92
    x0 = W / 2 - gap * (total - 1) / 2
    for i in range(total):
        x, y = x0 + i * gap, 262
        if i < idx:
            d.ellipse([x - 24, y - 24, x + 24, y + 24], fill=(255, 255, 255), outline=DARK, width=6)
            d.line([(x - 11, y + 1), (x - 2, y + 10), (x + 13, y - 9)], fill=(46, 184, 92), width=8)
        elif i == idx:
            r = 31 + 4 * math.sin(t * 8)
            d.ellipse([x - r, y - r, x + r, y + r], fill=hex_rgb(accent), outline=DARK, width=6)
            num = text_img(str(i + 1), 40, sw=4, shadow=False)
            blit_center(base, num, x, y - 2)
        else:
            d.ellipse([x - 22, y - 22, x + 22, y + 22], fill=(255, 255, 255), outline=DARK, width=5)


def countdown(base, t, ticks, reveal, accent):
    """3-2-1 bubble with a ring that empties until the reveal."""
    if not ticks[0] <= t < reveal:
        return
    k = max(i for i, tk in enumerate(ticks) if tk <= t)
    p = prog(t, ticks[k], 0.3)
    s = 0.3 + 0.7 * ease_out_back(p)
    size = 300
    bub = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    dd = ImageDraw.Draw(bub)
    left = 1 - (t - ticks[0]) / (reveal - ticks[0])
    dd.ellipse([6, 6, size - 6, size - 6], fill=DARK + (255,))
    dd.pieslice([14, 14, size - 14, size - 14], -90, -90 + 360 * left, fill=(255, 255, 255, 255))
    dd.ellipse([34, 34, size - 34, size - 34], fill=hex_rgb(accent) + (255,), outline=DARK, width=10)
    num = text_img(str(3 - k), 160, sw=12, shadow=False)
    bub.alpha_composite(num, ((size - num.width) // 2, (size - num.height) // 2 - 4))
    blit_center(base, bub, W / 2, 1505, scale=s * 0.92, angle=math.sin(t * 10) * 5)


def question_marks(base, t, accent, spots=((210, 760, 150), (880, 690, 190), (850, 1120, 120))):
    for k, (x, y, sz) in enumerate(spots):
        q = text_img("?", sz, hex_rgb(accent) if k % 2 else (255, 255, 255))
        blit_center(base, q, x, y + 22 * math.sin(t * 4 + k * 2), angle=12 * math.sin(t * 3 + k))


def butterfly(base, t, color, phase=0.0):
    """A tiny butterfly wandering around the sky (pure decoration)."""
    x = 500 + 380 * math.sin(t * 0.55 + phase)
    y = 690 + 90 * math.sin(t * 1.3 + phase * 2) + 30 * math.sin(t * 3.1)
    flap = abs(math.sin(t * 16))
    d = ImageDraw.Draw(base)
    for side in (-1, 1):
        w = 10 + 30 * flap
        d.ellipse([min(x, x + side * w), y - 34, max(x, x + side * w), y + 4], fill=color, outline=DARK, width=4)
        d.ellipse([min(x, x + side * w * 0.7), y - 2, max(x, x + side * w * 0.7), y + 24], fill=color,
                  outline=DARK, width=4)
    d.rounded_rectangle([x - 4, y - 26, x + 4, y + 20], radius=4, fill=DARK)


def ground_shadow(base, x, feet, w, lift=0.0):
    k = clamp(1 - lift / 260, 0.4, 1)
    rx, ry = int(w * 0.36 * k), int(w * 0.045 * k) + 4
    if rx < 4:
        return
    sh = Image.new("RGBA", (rx * 2, ry * 2), (0, 0, 0, 0))
    ImageDraw.Draw(sh).ellipse([0, 0, rx * 2 - 1, ry * 2 - 1], fill=(30, 80, 40, int(95 * k)))
    blit(base, sh, x - rx - w * 0.05, feet - ry - 2)


def stand(base, x, feet, w, hop, row, t):
    """Group shots: the back row rides on little clouds, the front row is on the hill."""
    if row:
        ground_shadow(base, x, feet, w, hop)
    else:
        c = cloud_img(int(w * 1.15))
        blit(base, c, x - c.width / 2 - w * 0.04, feet - c.height * 0.42 + 6 * math.sin(t * 2))


def burst(base, t, t0, accent):
    """Shockwave ring + stars and confetti exploding from the animal at the reveal."""
    p = (t - t0) / 1.1
    if not 0 <= p <= 1:
        return
    d = ImageDraw.Draw(base)
    if p < 0.45:
        q = p / 0.45
        r = 220 + 760 * ease_out_cubic(q)
        d.ellipse([STAGE_CX - r, 980 - r, STAGE_CX + r, 980 + r], outline=(255, 255, 255), width=int(34 * (1 - q)) + 2)
    rng = np.random.default_rng(int(t0 * 100))
    cols = CONFETTI + [hex_rgb(accent), (255, 255, 255)]
    for i in range(30):
        ang = rng.uniform(0, 2 * math.pi)
        dist = rng.uniform(300, 640) * ease_out_cubic(p)
        cx = STAGE_CX + math.cos(ang) * dist
        cy = 980 + math.sin(ang) * dist * 0.9 + 320 * p * p
        r = rng.uniform(30, 62) * (1 - p ** 3)
        c = cols[i % len(cols)]
        if r < 4:
            continue
        if i % 3:
            d.polygon(star_pts(cx, cy, r, rot=p * 6 + i), fill=c, outline=DARK, width=max(2, int(r / 9)))
        else:
            d.ellipse([cx - r * 0.45, cy - r * 0.45, cx + r * 0.45, cy + r * 0.45], fill=c, outline=DARK,
                      width=max(2, int(r / 9)))


def flash(base, t, t0, dur=0.3):
    p = prog(t, t0, dur)
    if 0 < p < 1 or t == t0:
        a = int(230 * (1 - p))
        base.alpha_composite(Image.new("RGBA", (W, H), (255, 255, 255, a)))


def name_banner(base, name, t, t0, accent, beat=0.0):
    """Letters drop in one by one: C - O - W."""
    size = 210 if len(name) <= 4 else 180
    letters = [text_img(ch, size, hex_rgb(accent), stroke=(255, 255, 255), sw=16) for ch in name]
    kern = 0.80
    widths = [im.width * kern for im in letters]
    x = W / 2 - sum(widths) / 2
    for i, im in enumerate(letters):
        p = prog(t, t0 + i * 0.08, 0.35)
        if p > 0:
            y = 1505 - 140 * (1 - ease_out_back(p)) + 10 * math.sin(t * 6 + i)
            blit_center(base, im, x + widths[i] / 2, y, scale=(0.5 + 0.5 * ease_out_back(p)) * (1 + 0.08 * beat),
                        angle=6 * math.sin(t * 5 + i * 1.3))
        x += widths[i]


def sound_waves(base, t, t0, e, accent, cx, cy):
    """Curved "((( )))" arcs radiating from the head while the animal is loud."""
    if e < 0.08:
        return
    d = ImageDraw.Draw(base)
    col = hex_rgb(accent)
    for k in range(3):
        f = ((t - t0) * 1.6 + k / 3) % 1.0
        r = 215 + 150 * f
        wd = int((1 - f) * 16 * min(1, e * 2)) + 1
        if wd < 3:
            continue
        box = [cx - r, cy - r, cx + r, cy + r]
        for a0 in (178, -28):  # left of the head, right of the head
            d.arc(box, a0, a0 + 30, fill=DARK, width=wd + 8)
            d.arc(box, a0 + 1, a0 + 29, fill=col, width=wd)


def speech_bubble(base, text, t, t0, accent, e=0.0):
    p = prog(t, t0, 0.3)
    if p <= 0:
        return
    txt = text_img(text, 112 if len(text) < 8 else 92, hex_rgb(accent), stroke=DARK, sw=10, shadow=False)
    bw, bh = txt.width + 80, txt.height + 70
    bub = Image.new("RGBA", (bw, bh + 70), (0, 0, 0, 0))
    d = ImageDraw.Draw(bub)
    d.polygon([(bw * 0.22, bh - 30), (bw * 0.42, bh - 30), (bw * 0.18, bh + 60)], fill=(255, 255, 255),
              outline=DARK, width=10)
    d.rounded_rectangle([6, 6, bw - 6, bh - 6], radius=60, fill=(255, 255, 255), outline=DARK, width=10)
    d.polygon([(bw * 0.24, bh - 40), (bw * 0.40, bh - 40), (bw * 0.20, bh + 40)], fill=(255, 255, 255))
    bub.alpha_composite(txt, ((bw - txt.width) // 2, (bh - txt.height) // 2 + 4))
    wob = 4 * math.sin(t * 14)
    blit_center(base, bub, W / 2 + 40, 470, scale=(0.3 + 0.7 * ease_out_back(p)) * (1 + 0.07 * e), angle=wob)


# ---------------------------------------------------------------------------
# segment renderers
# ---------------------------------------------------------------------------

def _blink(t, phase=0.0):
    return ((t + phase) % 2.9) < 0.13


def _peek(t, phase=0.0):
    """Eye state of a mystery silhouette: looks left, right, blinks."""
    ph = (t + phase) % 2.6
    if ph < 0.12 or 1.25 < ph < 1.36:
        return "blink"
    if 0.35 < ph < 1.1:
        return "left"
    if 1.5 < ph < 2.25:
        return "right"
    return "open"


def render_intro(seg, t, tl):
    """The hook. Frame 0 already shows the title and the challenge; the six
    mystery animals pop up one after another during the first second."""
    base = background(INTRO_BG, t)
    base.alpha_composite(ground())
    question_marks(base, t, "#ffd640", spots=((105, 640, 120), (930, 650, 140)))
    for i, a in enumerate(tl.animals):
        row, col = divmod(i, 3)
        x = 195 + col * 305 + (20 if row else 0)
        feet = 1000 + row * 350
        p = ease_out_back(prog(t, seg.data["pops"][i], 0.3), 2.6)
        if p <= 0:
            continue
        hop = abs(math.sin(t * 5 + i * 0.9)) * 26
        im = puppet(a["id"], width=360, sil=_peek(t, i * 0.47), tail=12 * math.sin(t * 9 + i),
                    head=5 * math.sin(t * 3 + i * 1.7))
        stand(base, x, feet, 360 * p, hop, row, t + i)
        blit_feet(base, im, x, feet - hop, sx=p, sy=p, angle=3 * math.sin(t * 4 + i))
    p = prog(t, seg.start - 0.2, 0.4)
    blit_center(base, text_img(seg.data["title"], 132), W / 2, 440,
                scale=(0.4 + 0.6 * ease_out_back(p)) * (1 + 0.03 * math.sin(t * 8)))
    badge = text_img(seg.data["badge"], 92, (255, 226, 80))
    blit_center(base, badge, W / 2, 1530, scale=ease_out_back(prog(t, seg.start - 0.25, 0.4)) *
                (1 + 0.05 * math.sin(t * 9)), angle=-3)
    return base


def render_animal(seg, t, tl):
    a = seg.data["animal"]
    ev = seg.data
    colors = tuple(a["bg"])
    accent = a["accent"]
    base = background(colors, t)
    if t < seg.start + 0.35:  # iris wipe from the previous scene's colours
        base = iris(background(tuple(ev["prev_bg"]), t), base, prog(t, seg.start, 0.35))
    base.alpha_composite(ground())
    progress_dots(base, ev["index"], len(tl.animals), t, accent)
    butterfly(base, t, hex_rgb(accent), ev["index"] * 1.7)

    revealed = t >= ev["reveal"]
    if not revealed:
        enter = ease_out_back(prog(t, seg.start + 0.1, 0.4))
        # anticipation: the shadow trembles and crouches right before the reveal
        ant = prog(t, ev["ticks"][-1], ev["reveal"] - ev["ticks"][-1]) ** 2
        wobble = 2.5 * math.sin(t * 6) + 4 * ant * math.sin(t * 46)
        breathe = 1 + 0.02 * math.sin(t * 9) - 0.10 * ant
        sil = puppet(a["id"], width=SPRITE_W, sil=_peek(t, ev["index"] * 0.6), tail=8 * math.sin(t * 5),
                     head=4 * math.sin(t * 2.4))
        ground_shadow(base, STAGE_CX, FEET_Y, SPRITE_W * enter)
        blit_feet(base, sil, STAGE_CX, FEET_Y, sx=enter * (1 + 0.05 * ant), sy=enter * breathe, angle=wobble)
        question_marks(base, t, accent)
        if t >= ev["q_on"]:
            caption(base, "WHO IS THIS?", t, ev["q_on"], pulse=0.03)
        countdown(base, t, ev["ticks"], ev["reveal"], accent)
    else:
        pose = "normal"
        sx = sy = 1.0
        jump = e = 0.0
        tail = 14 * math.sin(t * 11)
        head = 3.5 * math.sin(t * 2.6)
        snd_end = ev["snd_on"] + ev["snd_dur"]
        if ev["snd_on"] <= t < snd_end:
            i = int((t - ev["snd_on"]) * tl.fps)
            e = ev["snd_env"][min(i, len(ev["snd_env"]) - 1)]
            pose = "talk" if e > 0.18 else "normal"
            sy, sx = 1 + 0.10 * e, 1 - 0.06 * e
            jump = 30 * e
            head += 7 * e  # throws the head back to call
        elif t >= snd_end:  # proud little hop after the sound
            h = prog(t, snd_end + 0.05, 0.45)
            jump = 80 * math.sin(math.pi * h)
            pose = "happy"
            land = prog(t, snd_end + 0.5, 0.15)
            if 0 < land < 1:
                sy, sx = 1 - 0.08 * math.sin(math.pi * land), 1 + 0.06 * math.sin(math.pi * land)
        elif t < ev["reveal"] + 0.7:
            pose = "happy"
        elif _blink(t, ev["index"]):
            pose = "blink"
        punch = 1 + 0.25 * (1 - ease_out_back(prog(t, ev["reveal"], 0.45), 2.5))
        idle = 1 + 0.015 * math.sin(t * 2 * math.pi * 1.6)
        spr = puppet(a["id"], pose, SPRITE_W, tail=tail, head=head)
        ground_shadow(base, STAGE_CX, FEET_Y, SPRITE_W, jump)
        if e:
            sound_waves(base, t, ev["snd_on"], e, accent, STAGE_CX + 0.15 * SPRITE_W, FEET_Y - 0.52 * SPRITE_W - jump)
        blit_feet(base, spr, STAGE_CX, FEET_Y - jump, sx=sx * punch, sy=sy * punch * idle,
                  angle=3 * math.sin(t * 3))
        burst(base, t, ev["reveal"], accent)
        if t < ev["says_on"]:
            caption(base, f"IT'S A {a['name']}!", t, ev["reveal"] + 0.05)
        elif t < ev["snd_on"]:
            caption(base, f"THE {a['name']} SAYS...", t, ev["says_on"], size=100)
        else:
            speech_bubble(base, a["sound_text"], t, ev["snd_on"], accent, e)
        name_banner(base, a["name"], t, ev["reveal"] + 0.15, accent, e)
        flash(base, t, ev["reveal"])
        base = zoom(base, 1 + 0.07 * (1 - ease_out_cubic(prog(t, ev["reveal"], 0.4))))
    return base


def render_outro(seg, t, tl):
    base = background(OUTRO_BG, t)
    base.alpha_composite(ground())
    progress_dots(base, len(tl.animals), len(tl.animals), t, "#ffffff")
    animals = [a["id"] for a in tl.animals]
    # two rows of three happy animals doing a wave
    for i, a in enumerate(animals):
        row, col = divmod(i, 3)
        x = 205 + col * 310 + (25 if row else 0)
        feet = 1050 + row * 330
        p = ease_out_back(prog(t, seg.start + 0.1 + i * 0.1, 0.4))
        if p <= 0:
            continue
        hop = max(0, math.sin(t * 6 - i * 0.9)) * 55
        pose = "happy" if hop > 12 else ("blink" if _blink(t, i) else "normal")
        im = puppet(a, pose, 340, tail=16 * math.sin(t * 12 + i), head=6 * math.sin(t * 6 - i * 0.9))
        stand(base, x, feet, 340, hop, row, t + i)
        blit_feet(base, im, x, feet - hop, sx=p, sy=p)
    # falling confetti
    d = ImageDraw.Draw(base)
    rng = np.random.default_rng(11)
    for i in range(40):
        x = rng.uniform(0, W) + 40 * math.sin(t * 2 + i)
        y = (rng.uniform(-H, 0) + (t - seg.start) * rng.uniform(300, 600)) % (H + 100) - 50
        c = CONFETTI[i % len(CONFETTI)]
        d.polygon(star_pts(x, y, 24, rot=t * 3 + i), fill=c + (255,), outline=DARK, width=3)
    caption(base, seg.data["title"], t, seg.start + 0.05, y=530, size=140, pulse=0.03)
    if t >= seg.data["again_on"]:
        caption(base, "PLAY AGAIN!", t, seg.data["again_on"], y=1540, size=110, color=(255, 236, 120), pulse=0.05)
    # loop seam: wipe into the intro colours so the replay feels seamless
    if t > seg.end - 0.35:
        base = iris(base, background(INTRO_BG, t), prog(t, seg.end - 0.35, 0.35))
    return base


RENDERERS = {"intro": render_intro, "animal": render_animal, "outro": render_outro}


def render_frame(tl, t) -> Image.Image:
    seg = tl.segment_at(t)
    return RENDERERS[seg.kind](seg, t, tl).convert("RGB")
