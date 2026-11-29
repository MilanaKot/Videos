"""Procedurally drawn cartoon animals (little puppet rigs).

Every animal is drawn in a 1000x900 "logical" coordinate space with a thick
dark outline, soft cel shading and glossy eyes, supersampled and downscaled
for smooth edges. A drawer paints three layers, back to front:

    tail  - rotates around its root (wagging)
    body  - legs + torso, static
    head  - rotates around the neck (tilts / nods), one image per pose

Poses (only the head changes):

    normal  - eyes open, smiling
    blink   - eyes closed
    talk    - mouth open (used while the animal makes its sound)
    happy   - laughing eyes + open smile (celebration hop)

`puppet()` assembles the layers for one frame; `sprite()` / `silhouette()`
are the cached, un-animated versions. The feet sit on the bottom edge of the
canvas (y = 860), so the compositor can anchor sprites at the feet for squash
& stretch.

Adding an animal: write `draw_<animal>(pt, pose)`, call `pt.cut("tail", pivot)`
after the tail and `pt.cut("body", pivot)` (pivot = neck) after the torso, and
register it in DRAWERS.
"""

from __future__ import annotations

import math
from functools import lru_cache

from PIL import Image, ImageChops, ImageDraw

LOGICAL_W, LOGICAL_H = 1000, 900
FEET_Y = 860
SS = 2  # supersampling factor
OUTLINE = (43, 35, 64, 255)
OW = 11  # outline width in logical px
SHADE = (88, 60, 130)  # cool violet shadow tint, works on every fur colour

POSES = ("normal", "blink", "talk", "happy")
LAYERS = ("tail", "body", "head")


def _rgba(c):
    if isinstance(c, str):
        c = c.lstrip("#")
        return tuple(int(c[i:i + 2], 16) for i in (0, 2, 4)) + (255,)
    return c if len(c) == 4 else tuple(c) + (255,)


def _active(fn):
    """Skip drawing while the painter is on a layer nobody asked for."""
    def wrapper(self, *a, **k):
        if self.on:
            return fn(self, *a, **k)
    return wrapper


class Painter:
    """Small helper around ImageDraw working in logical coordinates."""

    def __init__(self, scale: float, want=LAYERS):
        self.s = scale
        self.size = (int(LOGICAL_W * scale), int(LOGICAL_H * scale))
        self.want = want
        self.layers = {}
        self.pivots = {"tail": (250, 560), "head": (640, 520)}
        self.eye_spots = []
        self._idx = 0
        self._new()

    def _new(self):
        self.on = self._idx < len(LAYERS) and LAYERS[self._idx] in self.want
        self.img = Image.new("RGBA", self.size if self.on else (1, 1), (0, 0, 0, 0))
        self.d = ImageDraw.Draw(self.img)

    def cut(self, name, pivot=None):
        """Finish the current layer. `pivot` = joint of this layer (tail) or of
        the next one (the neck, when cutting the body)."""
        assert LAYERS[self._idx] == name, f"layers must be cut in order {LAYERS}"
        if self.on:
            self.layers[name] = self.img
        if pivot:
            self.pivots["tail" if name == "tail" else "head"] = pivot
        self._idx += 1
        self._new()

    def sub(self):
        return Painter.__new__(Painter)._as_scratch(self.s, self.size)

    def _as_scratch(self, scale, size):
        self.s, self.size, self.on = scale, size, True
        self.eye_spots = []
        self.img = Image.new("RGBA", size, (0, 0, 0, 0))
        self.d = ImageDraw.Draw(self.img)
        return self

    # -- coordinate helpers -------------------------------------------------
    def p(self, x, y):
        return (x * self.s, y * self.s)

    def _ellipse_pts(self, cx, cy, rx, ry, angle=0.0, n=90):
        a = math.radians(angle)
        ca, sa = math.cos(a), math.sin(a)
        pts = []
        for i in range(n):
            t = 2 * math.pi * i / n
            x, y = rx * math.cos(t), ry * math.sin(t)
            pts.append(self.p(cx + x * ca - y * sa, cy + x * sa + y * ca))
        return pts

    # -- primitives ---------------------------------------------------------
    @_active
    def ell(self, cx, cy, rx, ry, fill, angle=0.0, outline=True, ow=OW):
        fill = _rgba(fill)
        if fill[3] == 0:  # outline only
            fill = None
        w = int(ow * self.s) if outline else 0
        if angle == 0.0:
            box = [self.p(cx - rx, cy - ry), self.p(cx + rx, cy + ry)]
            self.d.ellipse(box, fill=fill, outline=OUTLINE if outline else None, width=w)
        else:
            self.d.polygon(self._ellipse_pts(cx, cy, rx, ry, angle), fill=fill,
                           outline=OUTLINE if outline else None, width=w)

    @_active
    def poly(self, pts, fill, outline=True, ow=OW):
        self.d.polygon([self.p(x, y) for x, y in pts], fill=_rgba(fill),
                       outline=OUTLINE if outline else None,
                       width=int(ow * self.s) if outline else 0)

    @_active
    def rrect(self, x0, y0, x1, y1, r, fill, outline=True, ow=OW):
        self.d.rounded_rectangle([self.p(x0, y0), self.p(x1, y1)], radius=r * self.s,
                                 fill=_rgba(fill), outline=OUTLINE if outline else None,
                                 width=int(ow * self.s) if outline else 0)

    @_active
    def pie(self, cx, cy, rx, ry, start, end, fill, ow=9):
        self.d.pieslice([self.p(cx - rx, cy - ry), self.p(cx + rx, cy + ry)], start, end,
                        fill=_rgba(fill), outline=OUTLINE, width=int(ow * self.s))

    @_active
    def stroke(self, pts, width, color, outline=True, ow=OW):
        """Thick rounded polyline (tails, whiskers...), optionally outlined."""
        passes = [(width + 2 * ow, OUTLINE)] if outline else []
        passes.append((width, _rgba(color)))
        for w, col in passes:
            sp = [self.p(x, y) for x, y in pts]
            self.d.line(sp, fill=col, width=int(w * self.s), joint="curve")
            r = w * self.s / 2
            for x, y in sp:  # round caps and joints
                self.d.ellipse([x - r, y - r, x + r, y + r], fill=col)

    @_active
    def arc(self, cx, cy, rx, ry, start, end, width=9, color=OUTLINE):
        self.d.arc([self.p(cx - rx, cy - ry), self.p(cx + rx, cy + ry)], start, end,
                   fill=_rgba(color), width=int(width * self.s))

    @_active
    def cloud(self, circles, fill, ow=OW):
        """Fluffy shape made of circles with a single outer outline."""
        for cx, cy, r in circles:
            self.ell(cx, cy, r + ow, r + ow, OUTLINE, outline=False)
        for cx, cy, r in circles:
            self.ell(cx, cy, r, r, fill, outline=False)

    # -- layer tricks -------------------------------------------------------
    @_active
    def masked(self, mask_fn, draw_fn):
        """Draw `draw_fn` only inside the shape drawn by `mask_fn` (e.g. cow spots)."""
        layer, mask = self.sub(), self.sub()
        draw_fn(layer)
        mask_fn(mask)
        alpha = ImageChops.multiply(layer.img.getchannel("A"), mask.img.getchannel("A"))
        layer.img.putalpha(alpha)
        self.img.alpha_composite(layer.img)

    @_active
    def glaze(self, draw_fn, alpha=0.5):
        """Semi-transparent overlay (ImageDraw itself cannot blend)."""
        layer = self.sub()
        draw_fn(layer)
        layer.img.putalpha(layer.img.getchannel("A").point(lambda v: int(v * alpha)))
        self.img.alpha_composite(layer.img)

    @_active
    def shade(self, mask_fn, dx=-10, dy=-30, alpha=0.2):
        """Cel shading: a soft crescent of shadow on the lower-right of a shape."""
        mask = self.sub()
        mask_fn(mask)
        a = mask.img.getchannel("A")
        lit = ImageChops.offset(a, int(dx * self.s), int(dy * self.s))
        sh = ImageChops.multiply(a, ImageChops.invert(lit)).point(lambda v: int(v * alpha))
        layer = Image.new("RGBA", self.size, SHADE + (0,))
        layer.putalpha(sh)
        self.img.alpha_composite(layer)

    @_active
    def blob(self, cx, cy, rx, ry, fill, angle=0.0, inner=None, shade=0.2, ow=OW):
        """Outlined ellipse with optional markings clipped inside + cel shading."""
        shape = lambda p: p.ell(cx, cy, rx, ry, fill, angle=angle, ow=ow)
        shape(self)
        if inner:
            self.masked(shape, inner)
        if shade:
            self.shade(shape, alpha=shade)
        self.ell(cx, cy, rx, ry, (0, 0, 0, 0), angle=angle, ow=ow)  # crisp outline back on top

    def gloss(self, cx, cy, rx=34, ry=13, angle=-34, alpha=0.6):
        self.glaze(lambda p: p.ell(cx, cy, rx, ry, "#ffffff", angle=angle, outline=False), alpha)

    # -- shared face parts --------------------------------------------------
    def eyes(self, pose, left, right, r=30, white_eyes=False, iris="#7a4a2a"):
        self.eye_spots = [(left[0], left[1], r), (right[0], right[1], r)]
        for (x, y) in (left, right):
            if pose == "blink":
                self.arc(x, y - 8, r * 1.05, r * 0.8, 20, 160, width=10)
                continue
            if pose == "happy":  # laughing ^ ^ eyes
                self.arc(x, y + r * 0.55, r * 1.05, r * 1.05, 205, 335, width=12)
                continue
            if white_eyes:
                self.ell(x, y, r * 1.3, r * 1.45, "#ffffff", ow=7)
                self.ell(x + 3, y + 4, r * 0.82, r * 0.98, OUTLINE, outline=False)
                self.ell(x + 3, y + r * 0.42, r * 0.5, r * 0.4, iris, outline=False)
            else:
                self.ell(x, y, r, r * 1.2, OUTLINE, outline=False)
                self.ell(x, y + r * 0.5, r * 0.62, r * 0.5, iris, outline=False)  # warm iris glow
            self.ell(x + r * 0.30, y - r * 0.42, r * 0.40, r * 0.40, "#ffffff", outline=False)
            self.ell(x - r * 0.34, y + r * 0.40, r * 0.17, r * 0.17, "#ffffff", outline=False)

    def cheeks(self, left, right, color="#ff8fb0", rx=34, ry=21):
        self.glaze(lambda p: [p.ell(x, y, rx, ry, color, outline=False) for x, y in (left, right)], 0.75)

    def mouth(self, pose, cx, cy, w=46, open_h=44, tongue=True):
        if pose == "talk":
            self.ell(cx, cy + open_h * 0.35, w * 0.75, open_h, "#8a1f3d", ow=9)
            if tongue:
                self.ell(cx, cy + open_h * 0.85, w * 0.48, open_h * 0.42, "#ff6f91", outline=False)
        elif pose == "happy":  # big open smile
            ry = open_h * 1.25
            self.pie(cx, cy - 10, w * 0.95, ry, 0, 180, "#8a1f3d")
            if tongue:
                self.ell(cx, cy - 10 + ry * 0.6, w * 0.45, ry * 0.26, "#ff6f91", outline=False)
        else:
            self.arc(cx, cy - 8, w, 30, 25, 155, width=10)


# ---------------------------------------------------------------------------
# Legs helper (side-view body, front-facing head - chibi style)
# ---------------------------------------------------------------------------

def _mix(c, k):
    r, g, b, a = _rgba(c)
    return (int(r * k), int(g * k), int(b * k), a)


def _legs(pt, xs_far, xs_near, top, color, hoof=None, w=74, far_shade=0.82):
    for x in xs_far:
        pt.rrect(x, top, x + w, FEET_Y - 8, 30, _mix(color, far_shade))
        if hoof:
            pt.rrect(x, FEET_Y - 50, x + w, FEET_Y - 8, 18, _mix(hoof, far_shade))
    for x in xs_near:
        pt.rrect(x, top + 10, x + w, FEET_Y, 30, color)
        if hoof:
            pt.rrect(x, FEET_Y - 44, x + w, FEET_Y, 18, hoof)


# ---------------------------------------------------------------------------
# Animals
# ---------------------------------------------------------------------------

def draw_cow(pt: Painter, pose: str):
    white, spot, pink = "#ffffff", "#3a3145", "#ffb6c9"
    # tail with tuft
    pt.stroke([(215, 545), (160, 590), (135, 680)], 16, white)
    pt.ell(130, 708, 30, 42, spot)
    pt.cut("tail", (215, 545))

    _legs(pt, [255, 545], [200, 485], 640, white, hoof=spot, far_shade=0.86)
    pt.blob(400, 735, 58, 34, pink, shade=0.25)  # udder
    pt.blob(410, 590, 245, 160, white, inner=lambda p: (
        p.ell(300, 520, 85, 65, spot, outline=False),
        p.ell(520, 650, 70, 55, spot, outline=False),
        p.ell(250, 680, 50, 40, spot, outline=False)))
    pt.cut("body", (640, 520))

    # horns & ears
    pt.poly([(565, 255), (535, 150), (600, 225)], "#ffe7a8")
    pt.poly([(735, 255), (765, 150), (700, 225)], "#ffe7a8")
    pt.ell(478, 330, 78, 34, white, angle=-18)
    pt.ell(482, 332, 46, 17, pink, angle=-18, outline=False)
    pt.ell(822, 330, 78, 34, white, angle=18)
    pt.ell(818, 332, 46, 17, pink, angle=18, outline=False)
    pt.blob(650, 385, 180, 165, white, inner=lambda p: p.ell(540, 300, 80, 70, spot, outline=False))
    pt.gloss(752, 300, angle=34)
    pt.cloud([(625, 222, 26), (655, 212, 28), (685, 224, 24)], spot)  # hair tuft
    # muzzle
    pt.blob(655, 478, 135, 82, pink, shade=0.22)
    pt.ell(605, 462, 15, 20, "#c9607f", outline=False)
    pt.ell(705, 462, 15, 20, "#c9607f", outline=False)
    pt.eyes(pose, (588, 352), (714, 352), r=31)
    pt.mouth(pose, 655, 520, w=42, open_h=30)


def draw_dog(pt: Painter, pose: str):
    fur, light, dark = "#eda551", "#fff1dc", "#8b4a24"
    # wagging tail (up)
    pt.stroke([(225, 555), (165, 470), (150, 390)], 36, fur)
    pt.ell(151, 374, 25, 27, light, outline=False)
    pt.cut("tail", (225, 555))

    _legs(pt, [265, 530], [210, 475], 640, fur, hoof=light)
    pt.blob(410, 600, 225, 140, fur, inner=lambda p: p.ell(430, 700, 160, 70, light, outline=False))
    # collar + tag
    pt.rrect(530, 500, 760, 542, 18, "#e8304f")
    pt.ell(645, 565, 25, 25, "#ffd23f")
    pt.cut("body", (645, 520))

    # floppy ears hang outside the head -> readable silhouette
    pt.blob(645, 380, 172, 158, fur, inner=lambda p: (
        p.ell(712, 330, 66, 62, dark, outline=False),          # eye patch
        p.ell(645, 250, 26, 60, light, outline=False)))        # forehead blaze
    pt.gloss(562, 296)
    pt.blob(482, 405, 58, 125, dark, angle=18, shade=0.28)
    pt.blob(808, 405, 58, 125, dark, angle=-18, shade=0.28)
    # muzzle + nose
    pt.blob(648, 470, 100, 72, light, shade=0.16)
    pt.ell(648, 432, 42, 30, OUTLINE, outline=False)
    pt.ell(660, 422, 12, 8, "#ffffff", outline=False)
    pt.eyes(pose, (582, 352), (712, 352), r=31)
    pt.cheeks((535, 435), (760, 435), rx=28, ry=17)
    pt.mouth(pose, 648, 498, w=38, open_h=34)
    if pose in ("normal", "blink"):  # little tongue out when calm
        pt.ell(662, 515, 18, 24, "#ff6f91", ow=7)


def draw_cat(pt: Painter, pose: str):
    fur, stripe, light, pink = "#f9a93f", "#dc7420", "#fff3e0", "#ff9db8"
    # long curly tail (key silhouette feature)
    tail = [(240, 570), (160, 525), (122, 420), (160, 332), (222, 300)]
    pt.stroke(tail, 34, fur)
    pt.stroke([(175, 318), (222, 300)], 34, stripe, outline=False)  # dark tip
    pt.cut("tail", (240, 570))

    _legs(pt, [270, 520], [220, 470], 650, fur, hoof=light, w=68)
    pt.blob(410, 615, 205, 130, fur, inner=lambda p: (
        [p.ell(x, 510, 18, 70, stripe, outline=False) for x in (330, 400, 470)],
        p.ell(440, 715, 130, 55, light, outline=False)))
    pt.cut("body", (650, 525))

    # pointy ears
    pt.poly([(500, 330), (520, 165), (620, 270)], fur)
    pt.poly([(528, 300), (538, 210), (590, 268)], pink, outline=False)
    pt.poly([(800, 330), (780, 165), (680, 270)], fur)
    pt.poly([(772, 300), (762, 210), (710, 268)], pink, outline=False)
    pt.blob(650, 395, 175, 150, fur, inner=lambda p: (
        [p.ell(x, 255, 14, 55, stripe, outline=False) for x in (610, 650, 690)],
        p.ell(650, 500, 120, 70, light, outline=False)))
    pt.gloss(566, 312)
    # whiskers stick out of the head
    for dy, ang in ((-10, -8), (18, 6)):
        pt.stroke([(560, 455 + dy), (420, 445 + dy + ang * 3)], 6, OUTLINE, outline=False)
        pt.stroke([(740, 455 + dy), (880, 445 + dy + ang * 3)], 6, OUTLINE, outline=False)
    pt.poly([(630, 438), (670, 438), (650, 462)], pink, ow=6)
    pt.eyes(pose, (582, 375), (718, 375), r=32, iris="#3f8f4f")
    pt.cheeks((540, 442), (760, 442))
    if pose in ("talk", "happy"):
        pt.mouth(pose, 650, 487, w=34, open_h=30)
    else:
        pt.arc(632, 470, 18, 16, 10, 170, width=8)
        pt.arc(668, 470, 18, 16, 10, 170, width=8)


def draw_duck(pt: Painter, pose: str):
    yellow, wing, orange = "#ffd93b", "#f7c21f", "#ff8c1a"
    # tail feathers
    pt.poly([(230, 575), (120, 455), (275, 505)], yellow)
    pt.cut("tail", (245, 545))

    # webbed feet + thin legs
    for x in (360, 470):
        pt.stroke([(x, 720), (x, 830)], 18, orange)
        pt.poly([(x - 55, FEET_Y), (x + 55, FEET_Y), (x, 815)], orange)
    pt.blob(420, 610, 215, 140, yellow, inner=lambda p: p.ell(470, 720, 150, 60, "#fff0a0", outline=False))
    pt.blob(385, 600, 122, 72, wing, angle=-12, shade=0.25)
    pt.arc(385, 592, 80, 40, 25, 155, width=8)
    pt.arc(385, 622, 60, 30, 30, 150, width=8)
    pt.cut("body", (630, 500))

    pt.cloud([(625, 222, 20), (650, 208, 24), (674, 226, 18)], yellow)  # head crest
    pt.blob(640, 360, 150, 145, yellow)
    pt.gloss(572, 290)
    pt.eyes(pose, (585, 332), (695, 332), r=30)
    pt.cheeks((552, 400), (728, 398))
    # beak sticks out to the right -> recognisable silhouette
    if pose in ("talk", "happy"):
        pt.ell(770, 440, 100, 32, "#e86400", angle=14)
        pt.ell(762, 428, 52, 14, "#ff6f91", angle=10, outline=False)
        pt.ell(776, 392, 110, 34, orange, angle=-9)
    else:
        pt.blob(770, 420, 112, 40, orange, shade=0.3)
        pt.arc(770, 405, 90, 22, 10, 170, width=7)
    pt.ell(742, 398, 7, 5, "#b85a00", outline=False)


def draw_pig(pt: Painter, pose: str):
    pink, dark = "#ffb3c7", "#f0809f"
    # curly tail (spiral)
    spiral = [(205 - 30 * math.cos(t) * (1 - t / 14), 560 - 30 * math.sin(t) * (1 - t / 14) - t * 4)
              for t in [i * 0.35 for i in range(19)]]
    pt.stroke(spiral, 14, pink)
    pt.cut("tail", (215, 565))

    _legs(pt, [275, 520], [225, 470], 680, pink, hoof=dark, w=76)
    pt.blob(410, 615, 225, 150, pink, shade=0.24)
    pt.cut("body", (645, 525))

    # floppy triangle ears
    pt.poly([(505, 290), (500, 170), (610, 230)], pink)
    pt.poly([(795, 290), (800, 170), (690, 230)], pink)
    pt.poly([(520, 270), (518, 200), (585, 238)], dark, outline=False)
    pt.poly([(780, 270), (782, 200), (715, 238)], dark, outline=False)
    pt.blob(645, 400, 172, 155, pink, shade=0.24)
    pt.gloss(562, 318)
    pt.eyes(pose, (578, 358), (692, 353), r=29)
    pt.cheeks((540, 440), (722, 512), color="#ff7fa5", rx=28, ry=17)
    # big snout, pushed right so it shows in the silhouette
    pt.blob(760, 445, 80, 60, dark, shade=0.25)
    pt.ell(738, 445, 13, 22, "#8a2c4b", outline=False)
    pt.ell(782, 445, 13, 22, "#8a2c4b", outline=False)
    pt.mouth(pose, 650, 505, w=36, open_h=28)


def draw_sheep(pt: Painter, pose: str):
    wool, face, legc = "#ffffff", "#5b4a5e", "#3d3448"
    pt.cloud([(195, 590, 58), (160, 575, 34)], wool)  # woolly tail
    pt.cut("tail", (250, 595))

    _legs(pt, [285, 515], [235, 465], 680, legc, w=56, far_shade=0.75)
    body = [(410, 600, 165), (270, 600, 100), (550, 600, 100), (330, 500, 95), (480, 500, 95),
            (300, 690, 90), (520, 690, 90), (410, 720, 90)]
    pt.cloud(body, wool)
    pt.shade(lambda p: [p.ell(cx, cy, r, r, wool, outline=False) for cx, cy, r in body], dx=-14, dy=-40,
             alpha=0.16)
    for cx, cy, r in ((330, 560, 30), (470, 620, 34), (380, 660, 26), (300, 640, 22)):
        pt.arc(cx, cy, r, r * 0.7, 200, 340, width=7, color="#cfc6e2")
    pt.cut("body", (650, 530))

    # ears
    pt.ell(510, 360, 70, 28, face, angle=-22)
    pt.ell(790, 360, 70, 28, face, angle=22)
    pt.blob(650, 405, 125, 150, face, shade=0.3)
    # wool hair cloud on top
    pt.cloud([(560, 270, 50), (615, 240, 58), (680, 238, 58), (740, 270, 50), (650, 290, 50)], wool)
    pt.eyes(pose, (603, 392), (697, 392), r=22, white_eyes=True)
    pt.cheeks((572, 455), (728, 455), color="#ff7fa5", rx=24, ry=15)
    pt.ell(632, 472, 9, 7, "#2a2030", outline=False)
    pt.ell(668, 472, 9, 7, "#2a2030", outline=False)
    if pose == "talk":
        pt.ell(650, 522, 30, 32, "#8a1f3d", ow=7)
        pt.ell(650, 538, 17, 12, "#ff6f91", outline=False)
    elif pose == "happy":
        pt.pie(650, 496, 36, 40, 0, 180, "#8a1f3d", ow=7)
    else:
        pt.arc(650, 495, 28, 18, 25, 155, width=8, color="#f3e8ff")


DRAWERS = {
    "cow": draw_cow,
    "dog": draw_dog,
    "cat": draw_cat,
    "duck": draw_duck,
    "pig": draw_pig,
    "sheep": draw_sheep,
}

SIL_COLOR = (30, 22, 48)
PAD = 70  # room around a layer so it can rotate without clipping


class Layer:
    """A cropped layer image + where it goes on the sprite canvas + its joint."""

    def __init__(self, img, pivot):
        box = img.getbbox() or (0, 0, 1, 1)
        box = (max(0, box[0] - PAD), max(0, box[1] - PAD),
               min(img.width, box[2] + PAD), min(img.height, box[3] + PAD))
        self.img = img.crop(box)
        self.pos = box[:2]
        self.pivot = (pivot[0] - box[0], pivot[1] - box[1])

    def flat(self, color):
        im = Image.new("RGBA", self.img.size, color + (255,))
        im.putalpha(self.img.getchannel("A"))
        out = Layer.__new__(Layer)
        out.img, out.pos, out.pivot = im, self.pos, self.pivot
        return out

    def paste_on(self, canvas, angle=0.0):
        im = self.img
        if abs(angle) > 0.05:
            im = im.rotate(angle, resample=Image.BICUBIC, center=self.pivot)
        canvas.alpha_composite(im, self.pos)


def _paint(animal, pose, width, want):
    scale = width / LOGICAL_W * SS
    pt = Painter(scale, want)
    DRAWERS[animal](pt, pose)
    pt.cut("head")
    size = (width, int(LOGICAL_H * width / LOGICAL_W))
    k = width / LOGICAL_W
    piv = {n: (x * k, y * k) for n, (x, y) in pt.pivots.items()}
    piv["body"] = (0, 0)
    out = {n: Layer(im.resize(size, Image.LANCZOS), piv[n]) for n, im in pt.layers.items()}
    return out, [(x * k, y * k, r * k) for x, y, r in pt.eye_spots], size


@lru_cache(maxsize=32)
def _base(animal, width):
    """tail + body layers (pose independent) and the eye positions."""
    return _paint(animal, "normal", width, ("tail", "body", "head"))


@lru_cache(maxsize=64)
def _head(animal, pose, width):
    if pose == "normal":
        return _base(animal, width)[0]["head"]
    return _paint(animal, pose, width, ("head",))[0]["head"]


@lru_cache(maxsize=64)
def _sil_layers(animal, width, eyes):
    """Flat dark layers; the head keeps a pair of curious eyes peeking out."""
    layers, spots, size = _base(animal, width)
    out = {n: l.flat(SIL_COLOR) for n, l in layers.items()}
    if eyes and eyes != "blink":
        look = {"left": -1, "right": 1}.get(eyes, 0)
        s = SS
        ov = Image.new("RGBA", (size[0] * s, size[1] * s), (0, 0, 0, 0))
        d = ImageDraw.Draw(ov)
        for x, y, r in spots:
            rx, ry = r * 1.08, r * 1.3
            d.ellipse([(x - rx) * s, (y - ry) * s, (x + rx) * s, (y + ry) * s], fill=(255, 255, 255, 255))
            px, py, pr = x + look * r * 0.42, y + r * 0.12, r * 0.58
            d.ellipse([(px - pr) * s, (py - pr) * s, (px + pr) * s, (py + pr) * s], fill=SIL_COLOR + (255,))
        ov = ov.resize(size, Image.LANCZOS)
        head = out["head"]
        im = head.img.copy()
        im.alpha_composite(ov.crop((head.pos[0], head.pos[1], head.pos[0] + im.width, head.pos[1] + im.height)))
        new = Layer.__new__(Layer)
        new.img, new.pos, new.pivot = im, head.pos, head.pivot
        out["head"] = new
    return out, size


def puppet(animal: str, pose: str = "normal", width: int = 820, tail: float = 0.0, head: float = 0.0,
           sil: str | None = None) -> Image.Image:
    """Assemble one animation frame of an animal.

    tail / head : rotation of those layers in degrees (wag / tilt)
    sil         : None for the coloured character, or the eye state of the
                  mystery silhouette: "open" | "left" | "right" | "blink" | "none"
    """
    if sil:
        layers, size = _sil_layers(animal, width, None if sil == "none" else sil)
        head_layer = layers["head"]
    else:
        layers, _, size = _base(animal, width)
        head_layer = _head(animal, pose, width)
    canvas = Image.new("RGBA", size, (0, 0, 0, 0))
    layers["tail"].paste_on(canvas, tail)
    layers["body"].paste_on(canvas)
    head_layer.paste_on(canvas, head)
    return canvas


@lru_cache(maxsize=64)
def sprite(animal: str, pose: str = "normal", width: int = 820) -> Image.Image:
    """Return an antialiased RGBA sprite `width` px wide (feet on bottom edge)."""
    return puppet(animal, pose, width)


@lru_cache(maxsize=16)
def silhouette(animal: str, width: int = 820) -> Image.Image:
    """Solid single-colour silhouette for the "Who is this?" phase."""
    return puppet(animal, width=width, sil="none")
