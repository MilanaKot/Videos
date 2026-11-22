"""Text-to-speech with caching.

Engines (tried in order, configurable in script.json -> voice.engine):
  edge   - Microsoft Edge neural voices via the free `edge-tts` package
           (needs internet). Default voice en-US-AnaNeural is a child voice.
  espeak - offline fallback (robotic; fine for previews only).

You can also record your own voice: put a WAV file at
  assets/voice/<cache-key>.wav   (the key is printed during the build)
and it will be used instead of TTS.
"""

from __future__ import annotations

import asyncio
import hashlib
import os
import shutil
import subprocess
from pathlib import Path

from . import audio as A

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "build" / "tts"
OVERRIDE = ROOT / "assets" / "voice"


def _key(text: str, cfg: dict) -> str:
    raw = f"{text}|{cfg.get('edge_voice')}|{cfg.get('edge_rate')}|{cfg.get('edge_pitch')}"
    slug = "".join(c.lower() if c.isalnum() else "_" for c in text).strip("_")[:40]
    return f"{slug}_{hashlib.md5(raw.encode()).hexdigest()[:6]}"


def _to_wav(src: Path, dst: Path):
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(src), "-ac", "1",
                    "-ar", str(A.SR), "-sample_fmt", "s16", str(dst)], check=True)


def _edge(text: str, cfg: dict, mp3: Path):
    import edge_tts  # noqa: WPS433 (optional dependency)

    proxy = os.environ.get("HTTPS_PROXY") or os.environ.get("https_proxy")

    async def run():
        com = edge_tts.Communicate(text, cfg.get("edge_voice", "en-US-AnaNeural"),
                                   rate=cfg.get("edge_rate", "+0%"),
                                   pitch=cfg.get("edge_pitch", "+0Hz"), proxy=proxy)
        await com.save(str(mp3))

    asyncio.run(run())
    if not mp3.exists() or mp3.stat().st_size == 0:
        raise RuntimeError("edge-tts produced no audio")


def _espeak(text: str, cfg: dict, wav: Path):
    exe = shutil.which("espeak-ng") or shutil.which("espeak")
    if not exe:
        raise RuntimeError("espeak-ng not installed")
    subprocess.run([exe, "-v", cfg.get("espeak_voice", "en-us+f3"), "-s", "150", "-p", "70",
                    "-w", str(wav), text], check=True)


_warned = set()


def speak(text: str, cfg: dict):
    """Return mono float audio (numpy) for `text`, generating & caching as needed."""
    CACHE.mkdir(parents=True, exist_ok=True)
    key = _key(text, cfg)
    override = OVERRIDE / f"{key}.wav"
    if override.exists():
        return A.trim_silence(A.read_wav(override))

    preferred = cfg.get("engine", "edge")
    last_err = None
    for eng in dict.fromkeys([preferred, "edge", "espeak"]):
        wav = CACHE / f"{key}.{eng}.wav"
        if wav.exists():
            break
        try:
            if eng == "edge":
                mp3 = CACHE / f"{key}.mp3"
                _edge(text, cfg, mp3)
                _to_wav(mp3, wav)
            elif eng == "espeak":
                raw = CACHE / f"{key}.raw.wav"
                _espeak(text, cfg, raw)
                _to_wav(raw, wav)
                raw.unlink()
            else:
                raise ValueError(f"unknown engine {eng}")
            print(f"  voice [{key}] ({eng}) \"{text}\"")
            break
        except Exception as e:  # try the next engine
            last_err = f"{eng}: {type(e).__name__}: {str(e)[:100]}"
            wav.unlink(missing_ok=True)
    else:
        raise RuntimeError(f"No TTS engine worked for {text!r}. Last error: {last_err}")
    if eng != preferred and eng not in _warned:
        print(f"  ! TTS fell back to '{eng}' ({last_err}). Use it for previews only.")
        _warned.add(eng)
    return A.trim_silence(A.read_wav(wav))
