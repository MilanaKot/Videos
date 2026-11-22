"""Procedurally drawn cartoon animals.

Every animal is drawn in a 1000x900 "logical" coordinate space with a thick
dark outline (classic kids-cartoon look), supersampled and downscaled for
smooth edges. Each animal has three poses:

    normal  - eyes open, smiling
    blink   - eyes closed
    talk    - mouth open (used while the animal makes its sound)

The sprite's feet sit on the bottom edge of the canvas (y = 860), so the
compositor can anchor sprites at the feet for squash & stretch.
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

POSES = ("normal", "blink", "talk")


def _rgba(c):
    if isinstance(c, str):
        c = c.lstrip("#")
        return tuple(int(c[i:i + 2], 16) for i in (0, 2, 4)) + (255,)
    return c if len(c) == 4 else tuple(c) + (255,)


class Painter:
    """Small helper around ImageDraw working in logical coordinates."""

    def __init__(self, scale: float):
        self.s = scale
        self.img = Image.new("RGBA", (int(LOGICAL_W * scale), int(LOGICAL_H * scale)), (0, 0, 0, 0))
        self.d = ImageDraw.Draw(self.img)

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

    def poly(self, pts, fill, outline=True, ow=OW):
        self.d.polygon([self.p(x, y) for x, y in pts], fill=_rgba(fill),
                       outline=OUTLINE if outline else None,
                       width=int(ow * self.s) if outline else 0)

    def rrect(self, x0, y0, x1, y1, r, fill, outline=True, ow=OW):
        self.d.rounded_rectangle([self.p(x0, y0), self.p(x1, y1)], radius=r * self.s,
                                 fill=_rgba(fill), outline=OUTLINE if outline else None,
                                 width=int(ow * self.s) if outline else 0)

    def stroke(self, pts, width, color, outline=True, ow=OW):
        """Thick rounded polyline (tails, whiskers...), optionally outlined."""
        passes = [(width + 2 * ow, OUTLINE)] if outline else []
        passes.append((width, _rgba(color)))
        for w, col in passes:
            sp = [self.p(x, y) for x, y in pts]
            self.d.line(sp, fill=col, width=int(w * self.s), joint="curve")
            r = w * self.s / 2
            for x, y in (sp[0], sp[-1]):
                self.d.ellipse([x - r, y - r, x + r, y + r], fill=col)

    def arc(self, cx, cy, rx, ry, start, end, width=9, color=OUTLINE):
        self.d.arc([self.p(cx - rx, cy - ry), self.p(cx + rx, cy + ry)], start, end,
                   fill=_rgba(color), width=int(width * self.s))

    def cloud(self, circles, fill, ow=OW):
        """Fluffy shape made of circles with a single outer outline."""
        for cx, cy, r in circles:
            self.ell(cx, cy, r + ow, r + ow, OUTLINE, outline=False)
        for cx, cy, r in circles:
            self.ell(cx, cy, r, r, fill, outline=False)

    def masked(self, mask_fn, draw_fn):
        """Draw `draw_fn` only inside the shape drawn by `mask_fn` (e.g. cow spots)."""
        layer = Painter(self.s)
        draw_fn(layer)
        mask = Painter(self.s)
        mask_fn(mask)
        alpha = ImageChops.multiply(layer.img.getchannel("A"), mask.img.getchannel("A"))
        layer.img.putalpha(alpha)
        self.img.alpha_composite(layer.img)

    # -- shared face parts --------------------------------------------------
    def eyes(self, pose, left, right, r=26, white_eyes=False):
        for (x, y) in (left, right):
            if pose == "blink":
                self.arc(x, y - 6, r * 1.1, r * 0.8, 20, 160, width=10)
                continue
            if white_eyes:
                self.ell(x, y, r * 1.35, r * 1.5, "#ffffff", ow=7)
                self.ell(x + 3, y + 4, r * 0.8, r * 0.95, OUTLINE, outline=False)
            else:
                self.ell(x, y, r, r * 1.22, OUTLINE, outline=False)
            self.ell(x + r * 0.32, y - r * 0.42, r * 0.38, r * 0.38, "#ffffff", outline=False)
            self.ell(x - r * 0.3, y + r * 0.45, r * 0.16, r * 0.16, "#ffffff", outline=False)

    def cheeks(self, left, right, color="#ff9db8", rx=34, ry=20):
        for (x, y) in (left, right):
            self.ell(x, y, rx, ry, color, outline=False)

    def mouth(self, pose, cx, cy, w=46, open_h=44, tongue=True):
        if pose == "talk":
            self.ell(cx, cy + open_h * 0.35, w * 0.75, open_h, "#8a1f3d", ow=9)
            if tongue:
                self.ell(cx, cy + open_h * 0.85, w * 0.48, open_h * 0.42, "#ff6f91", outline=False)
        else:
            self.arc(cx, cy - 8, w, 30, 25, 155, width=10)


# ---------------------------------------------------------------------------
# Legs helper (side-view body, front-facing head - chibi style)
# ---------------------------------------------------------------------------

def _legs(pt, xs_far, xs_near, top, color, hoof=None, w=74, far_shade=0.82):
    def shade(c, k):
        r, g, b, a = _rgba(c)
        return (int(r * k), int(g * k), int(b * k), a)

    for x in xs_far:
        pt.rrect(x, top, x + w, FEET_Y - 8, 30, shade(color, far_shade))
        if hoof:
            pt.rrect(x, FEET_Y - 50, x + w, FEET_Y - 8, 18, shade(hoof, far_shade))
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
    pt.stroke([(205, 540), (150, 590), (130, 680)], 16, white)
    pt.ell(128, 705, 30, 42, spot)
    _legs(pt, [255, 545], [200, 485], 640, white, hoof=spot)
    # udder
    pt.ell(400, 730, 58, 34, pink)
    # body + spots
    body = lambda p: p.ell(410, 590, 245, 160, white)
    body(pt)
    pt.masked(body, lambda p: (
        p.ell(300, 520, 85, 65, spot, outline=False),
        p.ell(520, 650, 70, 55, spot, outline=False),
        p.ell(250, 680, 50, 40, spot, outline=False)))
    pt.ell(410, 590, 245, 160, (0, 0, 0, 0))  # re-outline (transparent fill keeps spots)
    # horns & ears
    pt.poly([(565, 255), (535, 150), (600, 225)], "#ffe7a8")
    pt.poly([(735, 255), (765, 150), (700, 225)], "#ffe7a8")
    pt.ell(478, 330, 78, 34, white, angle=-18)
    pt.ell(482, 332, 46, 17, pink, angle=-18, outline=False)
    pt.ell(822, 330, 78, 34, white, angle=18)
    pt.ell(818, 332, 46, 17, pink, angle=18, outline=False)
    # head
    head = lambda p: p.ell(650, 385, 180, 165, white)
    head(pt)
    pt.masked(head, lambda p: p.ell(540, 300, 80, 70, spot, outline=False))
    pt.ell(650, 385, 180, 165, (0, 0, 0, 0))
    # hair tuft
    pt.cloud([(625, 222, 26), (655, 212, 28), (685, 224, 24)], "#3a3145")
    # muzzle
    pt.ell(655, 478, 135, 82, pink)
    pt.ell(605, 465, 15, 20, OUTLINE, outline=False)
    pt.ell(705, 465, 15, 20, OUTLINE, outline=False)
    pt.eyes(pose, (590, 360), (712, 360))
    pt.mouth(pose, 655, 520, w=42, open_h=30)


def draw_dog(pt: Painter, pose: str):
    fur, light, dark = "#e9a24f", "#fff1dc", "#8b4a24"
    # wagging tail (up)
    pt.stroke([(215, 545), (160, 470), (150, 390)], 36, fur)
    pt.ell(152, 372, 26, 28, light, outline=False)
    _legs(pt, [265, 530], [210, 475], 640, fur, hoof=light)
    body = lambda p: p.ell(410, 600, 225, 140, fur)
    body(pt)
    pt.masked(body, lambda p: p.ell(430, 690, 150, 70, light, outline=False))
    pt.ell(410, 600, 225, 140, (0, 0, 0, 0))
    # collar
    pt.rrect(530, 500, 760, 540, 18, "#e8304f")
    pt.ell(645, 560, 24, 24, "#ffd23f")
    # head
    head = lambda p: p.ell(645, 380, 172, 158, fur)
    head(pt)
    pt.masked(head, lambda p: p.ell(705, 330, 62, 58, dark, outline=False))  # eye patch
    pt.ell(645, 380, 172, 158, (0, 0, 0, 0))
    # floppy ears (hang outside the head -> readable silhouette)
    pt.ell(482, 405, 58, 125, dark, angle=18)
    pt.ell(808, 405, 58, 125, dark, angle=-18)
    # muzzle + nose
    pt.ell(648, 470, 100, 72, light)
    pt.ell(648, 432, 42, 30, OUTLINE, outline=False)
    pt.ell(660, 422, 12, 8, "#ffffff", outline=False)
    pt.eyes(pose, (585, 355), (708, 355))
    pt.mouth(pose, 648, 498, w=38, open_h=34)
    if pose != "talk":  # little tongue out when happy
        pt.ell(662, 515, 18, 24, "#ff6f91", ow=7)


def draw_cat(pt: Painter, pose: str):
    fur, stripe, light, pink = "#f7a83e", "#d9701e", "#fff3e0", "#ff9db8"
    # long curly tail (key silhouette feature)
    pt.stroke([(230, 560), (150, 520), (120, 420), (160, 330), (220, 300)], 34, fur)
    _legs(pt, [270, 520], [220, 470], 650, fur, hoof=light, w=68)
    body = lambda p: p.ell(410, 615, 205, 130, fur)
    body(pt)
    pt.masked(body, lambda p: [p.ell(x, 520, 18, 70, stripe, outline=False) for x in (330, 400, 470)])
    pt.ell(410, 615, 205, 130, (0, 0, 0, 0))
    # pointy ears
    pt.poly([(500, 330), (520, 165), (620, 270)], fur)
    pt.poly([(528, 300), (538, 210), (590, 268)], pink, outline=False)
    pt.poly([(800, 330), (780, 165), (680, 270)], fur)
    pt.poly([(772, 300), (762, 210), (710, 268)], pink, outline=False)
    head = lambda p: p.ell(650, 395, 175, 150, fur)
    head(pt)
    pt.masked(head, lambda p: [p.ell(x, 255, 14, 55, stripe, outline=False) for x in (610, 650, 690)])
    pt.ell(650, 395, 175, 150, (0, 0, 0, 0))
    # whiskers stick out of the head
    for dy, ang in ((-10, -8), (18, 6)):
        pt.stroke([(560, 455 + dy), (420, 445 + dy + ang * 3)], 6, OUTLINE, outline=False)
        pt.stroke([(740, 455 + dy), (880, 445 + dy + ang * 3)], 6, OUTLINE, outline=False)
    pt.ell(620, 470, 42, 32, light, outline=False)
    pt.ell(680, 470, 42, 32, light, outline=False)
    pt.poly([(632, 440), (668, 440), (650, 462)], pink, ow=6)
    pt.eyes(pose, (585, 380), (715, 380), r=27)
    pt.cheeks((548, 440), (752, 440))
    if pose == "talk":
        pt.mouth(pose, 650, 485, w=34, open_h=32)
    else:
        pt.arc(632, 470, 18, 16, 10, 170, width=8)
        pt.arc(668, 470, 18, 16, 10, 170, width=8)


def draw_duck(pt: Painter, pose: str):
    yellow, wing, orange = "#ffd93b", "#f5c21b", "#ff8c1a"
    # webbed feet + thin legs
    for x in (360, 470):
        pt.stroke([(x, 720), (x, 830)], 18, orange)
        pt.poly([(x - 55, FEET_Y), (x + 55, FEET_Y), (x, 815)], orange)
    # tail tip
    pt.poly([(215, 560), (130, 470), (250, 520)], yellow)
    pt.ell(420, 610, 215, 140, yellow)
    pt.ell(390, 600, 120, 70, wing, angle=-12)
    pt.arc(390, 590, 80, 40, 20, 160, width=8)
    # head
    pt.cloud([(625, 222, 20), (650, 210, 24), (672, 226, 18)], yellow)
    pt.ell(640, 360, 150, 145, yellow)
    pt.eyes(pose, (590, 335), (690, 335), r=25)
    pt.cheeks((560, 395), (720, 395))
    # beak sticks out to the right -> recognisable silhouette
    if pose == "talk":
        pt.ell(770, 435, 100, 30, "#f06d00", angle=12)
        pt.ell(775, 395, 110, 34, orange, angle=-8)
    else:
        pt.ell(770, 420, 112, 40, orange)
        pt.arc(770, 405, 90, 22, 10, 170, width=7)


def draw_pig(pt: Painter, pose: str):
    pink, dark = "#ffb3c7", "#f0809f"
    # curly tail (spiral)
    spiral = [(200 - 30 * math.cos(t) * (1 - t / 14), 560 - 30 * math.sin(t) * (1 - t / 14) - t * 4)
              for t in [i * 0.35 for i in range(19)]]
    pt.stroke(spiral, 14, pink)
    _legs(pt, [275, 520], [225, 470], 680, pink, hoof=dark, w=76)
    pt.ell(410, 615, 225, 150, pink)
    # floppy triangle ears
    pt.poly([(505, 290), (500, 170), (610, 230)], pink)
    pt.poly([(795, 290), (800, 170), (690, 230)], pink)
    pt.poly([(520, 270), (518, 200), (585, 238)], dark, outline=False)
    pt.poly([(780, 270), (782, 200), (715, 238)], dark, outline=False)
    pt.ell(645, 400, 172, 155, pink)
    pt.eyes(pose, (580, 360), (690, 355), r=24)
    pt.cheeks((545, 440), (735, 425))
    # big snout, pushed right so it shows in the silhouette
    pt.ell(760, 445, 80, 60, dark)
    pt.ell(738, 445, 13, 22, "#8a2c4b", outline=False)
    pt.ell(782, 445, 13, 22, "#8a2c4b", outline=False)
    pt.mouth(pose, 650, 500, w=36, open_h=30)


def draw_sheep(pt: Painter, pose: str):
    wool, face, legc = "#ffffff", "#5b4a5e", "#3d3448"
    _legs(pt, [285, 515], [235, 465], 680, legc, w=56, far_shade=0.75)
    # wool body cloud
    body = [(410, 600, 165), (270, 600, 100), (550, 600, 100), (330, 500, 95), (480, 500, 95),
            (300, 690, 90), (520, 690, 90), (410, 720, 90), (190, 590, 60)]
    pt.cloud(body, wool)
    for cx, cy, r in ((330, 560, 30), (470, 620, 34), (380, 660, 26)):
        pt.arc(cx, cy, r, r * 0.7, 200, 340, width=6, color="#d9d2e6")
    # ears
    pt.ell(510, 360, 70, 28, face, angle=-22)
    pt.ell(790, 360, 70, 28, face, angle=22)
    # face
    pt.ell(650, 405, 125, 150, face)
    # wool hair cloud on top
    pt.cloud([(560, 270, 50), (615, 240, 58), (680, 238, 58), (740, 270, 50), (650, 290, 50)], wool)
    pt.eyes(pose, (605, 390), (695, 390), r=20, white_eyes=True)
    pt.ell(630, 470, 9, 7, "#2a2030", outline=False)
    pt.ell(670, 470, 9, 7, "#2a2030", outline=False)
    if pose == "talk":
        pt.ell(650, 520, 30, 34, "#8a1f3d", ow=7)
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


@lru_cache(maxsize=64)
def sprite(animal: str, pose: str = "normal", width: int = 820) -> Image.Image:
    """Return an antialiased RGBA sprite `width` px wide (feet on bottom edge)."""
    scale = width / LOGICAL_W * SS
    pt = Painter(scale)
    DRAWERS[animal](pt, pose)
    img = pt.img.resize((width, int(LOGICAL_H * width / LOGICAL_W)), Image.LANCZOS)
    return img


@lru_cache(maxsize=16)
def silhouette(animal: str, width: int = 820, color=(30, 22, 48)) -> Image.Image:
    """Solid single-colour silhouette for the "Who is this?" phase."""
    src = sprite(animal, "normal", width)
    sil = Image.new("RGBA", src.size, color + (255,))
    sil.putalpha(src.getchannel("A"))
    return sil
