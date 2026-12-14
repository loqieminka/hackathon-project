"""Server-side ElevenLabs TTS proxy using Python stdlib only.

Reads configuration strictly from environment variables:
- ELEVENLABS_API_KEY (never hardcoded)
- ELEVENLABS_VOICE_ID (default: II57mSZ4wfjeSQ1Za21Q)
- ELEVENLABS_MODEL_ID (default: eleven_flash_v2_5)

Enforces the 1,000-char text length limit and returns safe generic errors.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from typing import Tuple

from safety import MAX_INPUT_CHARS, generic_error

ELEVENLABS_API_BASE = "https://api.elevenlabs.io/v1/text-to-speech"
DEFAULT_VOICE_ID = "II57mSZ4wfjeSQ1Za21Q"
DEFAULT_MODEL_ID = "eleven_flash_v2_5"


class TTSUnavailableError(RuntimeError):
    """Raised when ElevenLabs is not configured."""


class TTSUpstreamError(RuntimeError):
    """Raised when ElevenLabs returns an error or network call fails."""


def get_elevenlabs_api_key() -> str:
    return os.getenv("ELEVENLABS_API_KEY", "").strip()


def get_elevenlabs_voice_id() -> str:
    return os.getenv("ELEVENLABS_VOICE_ID", DEFAULT_VOICE_ID).strip() or DEFAULT_VOICE_ID


def get_elevenlabs_model_id() -> str:
    return os.getenv("ELEVENLABS_MODEL_ID", DEFAULT_MODEL_ID).strip() or DEFAULT_MODEL_ID


def is_tts_configured() -> bool:
    return bool(get_elevenlabs_api_key())


def synthesize_speech(
    text: str,
    timeout_seconds: float = 15.0,
) -> Tuple[bytes, str]:
    """Convert plain text (<= 1,000 chars) into MP3 audio bytes via ElevenLabs.

    Returns (audio_bytes, "audio/mpeg").
    """
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Text must be a non-empty string")
    if len(text) > MAX_INPUT_CHARS:
        raise ValueError(f"Text exceeds maximum length of {MAX_INPUT_CHARS} characters")

    api_key = get_elevenlabs_api_key()
    if not api_key:
        raise TTSUnavailableError("Voice synthesis service is not configured")

    voice_id = get_elevenlabs_voice_id()
    model_id = get_elevenlabs_model_id()
    url = f"{ELEVENLABS_API_BASE}/{voice_id}"
    payload = json.dumps(
        {
            "text": text.strip(),
            "model_id": model_id,
        }
    ).encode("utf-8")

    req = urllib.request.Request(
        url,
        data=payload,
        headers={
            "Content-Type": "application/json",
            "Accept": "audio/mpeg",
            "xi-api-key": api_key,
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_seconds) as resp:
            audio = resp.read()
        if not audio:
            raise TTSUpstreamError(generic_error(text))
        return audio, "audio/mpeg"
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError) as exc:
        raise TTSUpstreamError(generic_error(text)) from exc
