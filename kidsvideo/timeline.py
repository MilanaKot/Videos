"""Builds the timeline: when every line is spoken, every tick, reveal and sound.

Timing is derived from the real length of each voice clip, so changing the
voice or the text in script.json never breaks the sync.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import audio as A
from .scenes import INTRO_BG
from .tts import speak

ROOT = Path(__file__).resolve().parent.parent
SOUND_OVERRIDES = ROOT / "assets" / "sounds"


@dataclass
class Segment:
    kind: str
    start: float
    end: float
    data: dict = field(default_factory=dict)


@dataclass
class Cue:
    """One audio event placed on the timeline (also used for subtitles)."""
    at: float
    kind: str  # voice | animal | sfx
    text: str = ""
    dur: float = 0.0


@dataclass
class Timeline:
    fps: int
    animals: list
    segments: list = field(default_factory=list)
    cues: list = field(default_factory=list)
    duration: float = 0.0

    def segment_at(self, t):
        for s in self.segments:
            if s.start <= t < s.end:
                return s
        return self.segments[-1]


def animal_sound(animal_id):
    """Real recording if provided in assets/sounds/<id>.wav, otherwise synthesized."""
    f = SOUND_OVERRIDES / f"{animal_id}.wav"
    if f.exists():
        return A.normalize(A.trim_silence(A.read_wav(f)), 0.9)
    return A.ANIMAL_SOUNDS[animal_id]()


def frame_envelope(x, fps):
    hop = A.SR // fps
    env = np.array([np.sqrt(np.mean(x[i:i + hop] ** 2)) if len(x[i:i + hop]) else 0
                    for i in range(0, len(x), hop)])
    return (env / (env.max() or 1)).tolist()


def build(script: dict, fps: int = 30):
    """Return (timeline, mixed_audio)."""
    vcfg = script["voice"]
    tl = Timeline(fps=fps, animals=script["animals"])
    clips = []  # (at, audio, gain, bus)

    def say(text, at):
        x = A.normalize(speak(text, vcfg), 0.95)
        clips.append((at, x, 1.0, "voice"))
        d = len(x) / A.SR
        tl.cues.append(Cue(at, "voice", text, d))
        return at + d

    def sfx(x, at, gain=0.5):
        clips.append((at, x, gain, "sfx"))

    # ---- intro (the hook: must grab attention in the first second) ------
    # Frame 0 already shows the title; the voice starts almost immediately and
    # six mystery animals pop in one by one on a rising scale (C D E G A C).
    t = 0.0
    sfx(A.sfx_pop(), 0.02, 0.45)
    pops = [-0.2 + 0.12 * i for i in range(len(script["animals"]))]
    for at, m in zip(pops, (84, 86, 88, 91, 93, 96, 98, 100)):
        sfx(A.sfx_blip(A._midi(m)), max(0.03, at + 0.1), 0.32)
    end = t + 0.15
    for line in script["intro"]["lines"]:
        end = say(line, end) + 0.12
    tl.segments.append(Segment("intro", 0.0, max(2.4, end + 0.1), {
        "title": script["intro"]["title"], "pops": pops,
        "badge": script["intro"].get("badge", "CAN YOU GUESS\nALL %d?" % len(script["animals"]))}))
    t = tl.segments[-1].end

    # ---- one quiz round per animal ----------------------------------------
    prev_bg = INTRO_BG
    L = script["lines"]
    for i, a in enumerate(script["animals"]):
        s = t
        nm = a["name"].lower()
        sfx(A.sfx_whoosh(), s, 0.5)
        q_on = s + 0.35
        q_end = say(L["question"], q_on)
        c0 = q_end + 0.15
        ticks = [c0, c0 + 0.55, c0 + 1.1]
        for k, tk in enumerate(ticks):
            sfx(A.sfx_tick(A._midi(79 + 2 * k)), tk, 0.6)  # G A B ... resolved by the reveal
        reveal = c0 + 1.65
        sfx(A.sfx_pop(), reveal, 0.55)
        sfx(A.sfx_sparkle(), reveal + 0.05, 0.5)
        ans_end = say(L["answer"].format(name=nm), reveal + 0.25)
        says_on = ans_end + 0.2
        says_end = say(L["says"].format(name=nm), says_on)
        snd = animal_sound(a["id"])
        snd_on = says_end + 0.1
        snd_dur = len(snd) / A.SR
        clips.append((snd_on, snd, 0.95, "animal"))
        tl.cues.append(Cue(snd_on, "animal", a["sound_text"], snd_dur))
        sfx(A.sfx_boing(), snd_on + snd_dur + 0.05, 0.35)  # proud hop
        end = snd_on + snd_dur + 0.7
        tl.segments.append(Segment("animal", s, end, {
            "animal": a, "index": i, "prev_bg": list(prev_bg), "q_on": q_on, "ticks": ticks,
            "reveal": reveal, "says_on": says_on, "snd_on": snd_on, "snd_dur": snd_dur,
            "snd_env": frame_envelope(snd, fps)}))
        prev_bg = tuple(a["bg"])
        t = end

    # ---- outro + loop seam -------------------------------------------------
    s = t
    sfx(A.sfx_sparkle(), s, 0.5)
    lines = script["outro"]["lines"]
    end = say(lines[0], s + 0.3) + 0.15
    again_on = end
    for line in lines[1:]:
        end = say(line, end) + 0.15
    end += 0.6
    tl.segments.append(Segment("outro", s, end, {"title": script["outro"]["title"], "again_on": again_on}))
    tl.duration = end

    # ---- mix ---------------------------------------------------------------
    n = int(tl.duration * A.SR)
    voice = np.zeros(n)
    fx = np.zeros(n)
    for at, x, g, bus in clips:
        A.place(voice if bus == "voice" else fx, x, at, g)
    mus = A.music(tl.duration) * 0.30
    mus[: int(0.02 * A.SR)] *= np.linspace(0, 1, int(0.02 * A.SR))
    # duck the music under voice AND animal sounds so kids hear them clearly
    mus *= A.duck_envelope(voice + fx * 0.5, depth=0.4)
    mix = voice + fx + mus
    return tl, A.soft_limit(mix)
