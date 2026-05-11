# app.py
import os
from pathlib import Path

# Load `.env` from this folder so Fish keys work when you start uvicorn/Cursor (not only CLI tests).
_ENV_FILE = Path(__file__).resolve().parent / ".env"
try:
    from dotenv import load_dotenv

    # utf-8-sig: avoids a BOM on Windows breaking the first variable name
    # override=True: values in `.env` win over empty user-level env vars
    _dotenv_loaded = load_dotenv(_ENV_FILE, encoding="utf-8-sig", override=True)
    if _ENV_FILE.is_file():
        print(f"[ENV] .env file: {_ENV_FILE} (applied={_dotenv_loaded})")
    else:
        print(f"[ENV] No file at {_ENV_FILE} — Fish keys must be set in the shell or create `.env` here.")
except ImportError:
    _dotenv_loaded = False
    if _ENV_FILE.is_file():
        print(
            "[ENV] `python-dotenv` not installed; `.env` is ignored. "
            "Run: py -m pip install python-dotenv"
        )

from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse, RedirectResponse, Response, HTMLResponse
from starlette.middleware.sessions import SessionMiddleware
from pydantic import BaseModel
from datetime import datetime
from collections import defaultdict
from time import perf_counter, sleep, time
from typing import Optional, AsyncIterator, Callable
import asyncio
import logging
import threading
import numpy as np
import io
import html as html_module
import json
import re
import uuid
import string
import secrets
import base64
import urllib.error
import urllib.parse
import urllib.request
from pydub.playback import play
from actions.check_time import handle_time_request
from actions.check_time import handle_date_request
from actions.check_time import handle_date_delta_request
from actions.check_time import is_supported_date_target
from actions.check_time import prepare_time_stream_messages
from actions.check_time import prepare_date_stream_messages
from actions.check_time import prepare_date_delta_stream_messages
from actions.finance import handle_finance_context_request, handle_finance_quote_request
from actions.finance import prepare_finance_quote_streaming, prepare_finance_context_streaming
from actions.news import prepare_news_streaming_messages
from actions.weather import handle_weather_request
from actions.weather import (
    DEFAULT_LOCATION,
    fetch_weather_facts_for_action,
    cache_weather_action_result,
    build_weather_prompt,
    normalize_location_key,
)
from intent import is_command, is_mute_voice_command
from ASR import transcribe_long
# from LLM import VeraAI
from TTS import speak_to_file, split_sentences_for_tts, pop_first_complete_segment
from bmo_tts import bmo_fish_configured, generate_bmo_audio
from pydub import AudioSegment
import random
from fastapi.staticfiles import StaticFiles
from actions.news import handle_news_request
from actions.checklist import (
    apply_checklist_action,
    is_checklist_action_request,
    parse_checklist_command,
)
from actions.spotify_search import (
    SpotifyNotConfiguredError,
    SpotifyUpstreamError,
    album_tracks_normalized,
    artist_albums_normalized,
    artist_top_tracks_normalized,
    search_catalog_normalized,
    search_tracks_normalized,
)
from actions.music import (
    build_music_album_query,
    build_music_playlist_name_query,
    build_music_search_query,
    handle_music_close_panel,
    handle_music_open_panel,
    handle_music_pause,
    handle_music_resume,
    handle_music_play_album,
    handle_music_play_for_user_text,
    handle_music_play_playlist,
    handle_music_play_track,
    handle_music_volume_down,
    handle_music_volume_up,
)
# from QWEN import VeraAI
# from CHAT2 import VeraAI
from CHAT3 import VeraAI
from CHAT_REASONING import ReasoningAI
from CHAT_REASONING_DEEP import ReasoningDeepAI

# =========================
# CONFIG
# =========================

USERS_FILES_DIR = Path(__file__).resolve().parent / "users_files"

MODEL_PATH = None
# MODEL_PATH = r"C:\Users\User\Documents\Fine_Tuning_Projects\LLAMA_LLM_3B_instruct"
SERVER_STATE = "starting"
vera = None
reasoning_ai: ReasoningAI | None = None
reasoning_deep_ai: ReasoningDeepAI | None = None
MAX_ACTIVE_USERS = 10
SESSION_TTL = 30 * 60
MAX_TURNS = 20

TARGET_SR = 16000
MIN_AUDIO_BYTES = 1500
MIN_AUDIO_RMS = 0.0030 # 🔑 ENERGY GATE for quiet/short speech
MIN_VOICED_SECONDS = 0.05   # 🔑 NEW
ZCR_MIN = 0.01
ZCR_MAX = 0.40            # 🔑 NEW (TUNER; fast speech fails with lower number)

MAX_FEEDBACK_BYTES = 1 * 1024 * 1024  # 1 MB
EMPTY_REPLY_FALLBACK = "I'm sorry but there's some limitations that prevents me from answering this question."

# Sentence-level TTS: one file per segment (paragraph and/or sentence). Default ON; set VERA_TTS_SENTENCE_CHUNKS=0 to disable.
_RAW_TTS_CHUNK = os.environ.get("VERA_TTS_SENTENCE_CHUNKS", "1")


def tts_sentence_chunks_enabled() -> bool:
    """Read env each call so deploys without .env still default to chunked mode unless explicitly disabled."""
    raw = os.environ.get("VERA_TTS_SENTENCE_CHUNKS", "1")
    return raw.strip().lower() not in ("0", "false", "no")


TTS_SENTENCE_CHUNKS = tts_sentence_chunks_enabled()
print(
    f"[TTS] VERA_TTS_SENTENCE_CHUNKS raw={_RAW_TTS_CHUNK!r} → "
    f"sentence_chunking={'ON' if TTS_SENTENCE_CHUNKS else 'OFF'} "
    f"(opt-out: set to 0 | false | no)"
)


def _ndjson_stream_headers() -> dict[str, str]:
    """Reduce proxy buffering so each synthesized chunk can reach the client promptly."""
    return {
        "Cache-Control": "no-cache, no-store, no-transform",
        "Pragma": "no-cache",
        "X-Accel-Buffering": "no",
    }
WEATHER_LOCATION_PROMPT = "Which location should I check?"
WEATHER_LOCATION_INVALID_REPLY = "I couldn't recognize that location."
MUSIC_TRACK_QUERY_PROMPT = "What song or artist should I play?"
MUSIC_ALBUM_QUERY_PROMPT = "Which album should I play, and by which artist if you know?"
MUSIC_PLAYLIST_NAME_PROMPT = "Which playlist should I play from your library?"
FINANCE_QUOTE_SUBJECT_PROMPT = "Which stock or ticker should I check?"
FINANCE_CONTEXT_SUBJECT_PROMPT = "Which company or ticker do you want finance context for?"
FINANCE_SUBJECT_INVALID_REPLY = "I couldn't tell which stock or company you meant."
PENDING_ACTION_TTL = 90
RECENT_ACTION_TTL = 300
# =========================
# APP
# =========================

app = FastAPI()

_SESSION_SECRET = os.environ.get("SESSION_SECRET", "").strip()
if not _SESSION_SECRET:
    _SESSION_SECRET = secrets.token_hex(32)
    print(
        "[WARN] SESSION_SECRET not set; using a random secret (sessions reset on restart). "
        "Set SESSION_SECRET in .env for stable Spotify login across restarts."
    )

# GitHub Pages (or any static origin) + separate API host: fetch(..., credentials) is cross-site.
# SameSite=Lax session cookies are NOT sent on those requests — Spotify stays "disconnected" in the opener tab.
# Set VERA_SESSION_CROSS_SITE=1 on the HTTPS API (Worker/tunnel). Leave unset for local http://127.0.0.1 same-origin dev.
_SESSION_CROSS_SITE = os.environ.get("VERA_SESSION_CROSS_SITE", "").strip().lower() in ("1", "true", "yes")
app.add_middleware(
    SessionMiddleware,
    secret_key=_SESSION_SECRET,
    max_age=14 * 24 * 3600,
    same_site="none" if _SESSION_CROSS_SITE else "lax",
    https_only=_SESSION_CROSS_SITE,
)

app.mount("/static", StaticFiles(directory="static"), name="static")
_assets_dir = Path(__file__).resolve().parent / "assets"
if _assets_dir.is_dir():
    app.mount("/assets", StaticFiles(directory=str(_assets_dir)), name="assets")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# =========================
# MODELS & LOCKS
# =========================


asr_lock = asyncio.Lock()
llm_lock = asyncio.Lock()
tts_lock = asyncio.Lock()

# =========================
# SESSION STATE
# =========================

user_histories = defaultdict(list)
reasoning_lane_histories = defaultdict(list)
reasoning_global_memory = defaultdict(list)
user_last_seen = {}
total_sessions_seen = set()
pending_action = {}
recent_action_context = {}
latest_client_context_snapshot = {}
anonymous_work_mode_checklists = {}

# =========================
# HELPERS
# =========================

def safe_id(value: str) -> str:
    return "".join(c for c in value if c.isalnum() or c in ("_", "-"))

def today():
    return datetime.now().strftime("%Y-%m-%d")

def timestamp():
    return datetime.now().strftime("%H-%M-%S")

def cleanup_sessions():
    now = time()
    expired = [
        sid for sid, last in user_last_seen.items()
        if now - last > SESSION_TTL
    ]
    for sid in expired:
        user_histories.pop(sid, None)
        reasoning_global_memory.pop(sid, None)
        for key in [k for k in list(reasoning_lane_histories.keys()) if str(k).startswith(f"{sid}:")]:
            reasoning_lane_histories.pop(key, None)
        user_last_seen.pop(sid, None)
        pending_action.pop(sid, None)
        recent_action_context.pop(sid, None)
        latest_client_context_snapshot.pop(sid, None)
        anonymous_work_mode_checklists.pop(sid, None)
        # These were never pruned → unbounded growth and slower dict/GC over days.
    expired_pending = [
        sid for sid, state in pending_action.items()
        if state.get("expires_at", 0) < now
    ]
    for sid in expired_pending:
        pending_action.pop(sid, None)

    expired_recent = [
        sid for sid, state in recent_action_context.items()
        if now - state.get("updated_at", now) > RECENT_ACTION_TTL
    ]
    for sid in expired_recent:
        recent_action_context.pop(sid, None)

    expired_snapshot = [sid for sid in latest_client_context_snapshot.keys() if sid not in user_last_seen]
    for sid in expired_snapshot:
        latest_client_context_snapshot.pop(sid, None)
    expired_anon_checklists = [sid for sid in anonymous_work_mode_checklists.keys() if sid not in user_last_seen]
    for sid in expired_anon_checklists:
        anonymous_work_mode_checklists.pop(sid, None)

def zero_crossing_rate(samples: np.ndarray) -> float:
    return np.mean(samples[:-1] * samples[1:] < 0)

def voiced_duration(samples: np.ndarray, sr: int, thresh: float) -> float:
    mask = np.abs(samples) > thresh
    if not mask.any():
        return 0.0
    idx = np.where(mask)[0]
    return (idx[-1] - idx[0]) / sr

def spectral_ratio(samples, sr):
    spec = np.abs(np.fft.rfft(samples))
    freqs = np.fft.rfftfreq(len(samples), 1/sr)

    low = spec[(freqs >= 80) & (freqs <= 500)].mean()
    high = spec[(freqs >= 2000) & (freqs <= 6000)].mean()

    return high / (low + 1e-6)


def get_pending_action(session_id: str):
    state = pending_action.get(session_id)
    if not state:
        return None

    if state.get("expires_at", 0) < time():
        pending_action.pop(session_id, None)
        return None

    return state


def set_pending_action(session_id: str, action_name: str, missing_slot: str, slots: dict | None = None):
    pending_action[session_id] = {
        "action_name": action_name,
        "missing_slot": missing_slot,
        "slots": slots or {},
        "expires_at": time() + PENDING_ACTION_TTL,
    }


def clear_pending_action(session_id: str):
    pending_action.pop(session_id, None)


def get_recent_action_context(session_id: str):
    state = recent_action_context.get(session_id)
    if not state:
        return None

    if time() - state.get("updated_at", 0) > RECENT_ACTION_TTL:
        recent_action_context.pop(session_id, None)
        return None

    return state


def set_recent_action_context(session_id: str, action_name: str, slots: dict, result: dict):
    recent_action_context[session_id] = {
        "action_name": action_name,
        "slots": slots or {},
        "result": result,
        "updated_at": time(),
    }


def action_result_reply(action_result: dict | None) -> str | None:
    if not action_result:
        return None
    return action_result.get("spoken_reply")


def extract_short_followup_value(text: str) -> str | None:
    raw = text.strip().strip(string.punctuation + " ")
    if not raw:
        return None

    has_followup_prefix = bool(
        re.match(
            r"^(how about|what about|and|about|then|instead|for|actually(?:,\s*)?i meant|i meant|no,?\s*i meant)\b",
            raw,
            flags=re.IGNORECASE,
        )
    )
    if not has_followup_prefix:
        return None

    cleaned = raw
    cleaned = re.sub(
        r"^(how about|what about|and|about|then|instead|for|actually(?:,\s*)?i meant|i meant|no,?\s*i meant)\s+",
        "",
        cleaned,
        flags=re.IGNORECASE,
    )
    cleaned = re.sub(
        r"\s+(?:as well|too|also|right now|for me|please)\s*$",
        "",
        cleaned,
        flags=re.IGNORECASE,
    )
    cleaned = cleaned.strip().strip(string.punctuation + " ")
    if not cleaned:
        return None

    words = cleaned.lower().split()
    if len(words) > 4:
        return None

    return cleaned


def is_i_meant_followup(text: str) -> bool:
    raw = (text or "").strip().strip(string.punctuation + " ")
    if not raw:
        return False
    return bool(
        re.match(
            r"^(?:actually(?:,\s*)?i meant|i meant|no,?\s*i meant)\b",
            raw,
            flags=re.IGNORECASE,
        )
    )


def _normalized_reply_text(text: str | None) -> str:
    s = (text or "").strip().lower()
    s = re.sub(r"\s+", " ", s)
    return s.strip(string.punctuation + " ")


def _last_assistant_reply(history: list[dict]) -> str:
    for msg in reversed(history or []):
        if msg.get("role") == "assistant":
            return str(msg.get("content") or "")
    return ""


def should_allow_i_meant_recent_followup(recent: dict | None, history: list[dict]) -> bool:
    if not recent:
        return False

    allowed_actions = {"news.latest", "weather.current", "weather.followup", "time.current"}
    action_name = recent.get("action_name")
    if action_name not in allowed_actions:
        return False

    recent_reply = _normalized_reply_text(action_result_reply(recent.get("result")))
    last_assistant_reply = _normalized_reply_text(_last_assistant_reply(history))
    if not recent_reply or not last_assistant_reply:
        return False

    # Enforce "previous turn only": the latest assistant message must be the recent action reply.
    return recent_reply == last_assistant_reply


def clean_location_text(text: str | None) -> str:
    if text is None:
        return ""

    location = str(text).strip().strip(string.punctuation + " ")
    location = re.sub(r"^(in|for|at)\s+", "", location, flags=re.IGNORECASE)
    location = re.sub(
        r"\s+(?:as well|too|also|right now|for me|please)\s*$",
        "",
        location,
        flags=re.IGNORECASE,
    )
    return location.strip().strip(string.punctuation + " ")


def extract_weather_location(text: str) -> str | None:
    prefix = r"(?:hey vera[\s,]+|vera[\s,]+|can you\s+|could you\s+|would you\s+|please\s+)*"
    patterns = [
        rf"^{prefix}what(?:'s|s| is) the weather in (?P<location>.+)$",
        rf"^{prefix}what(?:'s|s| is) the weather like in (?P<location>.+)$",
        rf"^{prefix}tell me the weather in (?P<location>.+)$",
        rf"^{prefix}tell me what the weather is like in (?P<location>.+)$",
        rf"^{prefix}check the weather in (?P<location>.+)$",
        rf"^{prefix}current weather in (?P<location>.+)$",
        rf"^{prefix}how(?:'s|s| is) the weather in (?P<location>.+)$",
        rf"^{prefix}how(?:'s|s| is) the weather like in (?P<location>.+)$",
        rf"^{prefix}is it raining in (?P<location>.+)$",
        rf"^{prefix}is it rainy in (?P<location>.+)$",
        rf"^{prefix}is there rain in (?P<location>.+)$",
        rf"^{prefix}is it snowing in (?P<location>.+)$",
        rf"^{prefix}is it snowy in (?P<location>.+)$",
        rf"^{prefix}is there snow in (?P<location>.+)$",
        rf"^{prefix}is it sunny in (?P<location>.+)$",
        rf"^{prefix}is it clear in (?P<location>.+)$",
        rf"^{prefix}is it cloudy in (?P<location>.+)$",
        rf"^{prefix}is it overcast in (?P<location>.+)$",
        rf"^{prefix}is it foggy in (?P<location>.+)$",
        rf"^{prefix}is it humid in (?P<location>.+)$",
        rf"^{prefix}is it windy in (?P<location>.+)$",
        rf"^{prefix}how much rain is there in (?P<location>.+)$",
        rf"^{prefix}what(?:'s|s| is) the precipitation in (?P<location>.+)$",
        rf"^{prefix}weather for (?P<location>.+)$",
        rf"^{prefix}weather in (?P<location>.+)$",
    ]

    for pattern in patterns:
        match = re.match(pattern, text.strip(), flags=re.IGNORECASE)
        if not match:
            continue

        location = clean_location_text(match.group("location"))
        if location:
            return location

    return None


def is_plausible_location(text: str) -> bool:
    location = clean_location_text(text)
    if not location or len(location) > 80:
        return False

    if not re.search(r"[A-Za-z]", location):
        return False

    lowered = location.lower()
    if lowered in {
        "pause",
        "unpause",
        "resume",
        "stop",
        "cancel",
        "never mind",
        "nevermind",
    }:
        return False

    if any(phrase in lowered for phrase in ["what time", "what date", "the news", "the weather"]):
        return False

    return True


def resolve_pending_weather_request(session_id: str, text: str, filler_generation: int | None = None):
    clear_pending_action(session_id)

    extracted = vera.extract_location_slot(text)
    location = clean_location_text(extracted.get("location"))
    if not location:
        location = extract_weather_location(text) or clean_location_text(text)
    if not is_plausible_location(location):
        return {
            "spoken_reply": WEATHER_LOCATION_INVALID_REPLY,
            "action_type": "weather",
            "data": None,
            "ui_payload": None,
        }, 0.0

    t0 = perf_counter()
    action_result = handle_weather_request(vera, location=location)
    if action_result.get("data"):
        set_recent_action_context(
            session_id,
            "weather.current",
            {"location": location},
            action_result,
        )
    t_llm = perf_counter() - t0
    return action_result, t_llm


def is_weather_followup(text: str) -> bool:
    lowered = text.lower()
    keywords = [
        "weather",
        "rain",
        "raining",
        "precipitation",
        "sunny",
        "clear",
        "cloudy",
        "overcast",
        "foggy",
        "humid",
        "humidity",
        "wind",
        "windy",
        "temperature",
        "temp",
        "feels like",
        "cloud",
        "visibility",
        "pressure",
        "snow",
    ]
    return any(keyword in lowered for keyword in keywords)


def build_weather_context_message(weather_facts: dict) -> str:
    return (
        "Use this recent weather snapshot as context for follow-up weather questions. "
        "It describes current conditions only, not a forecast. "
        "Answer in a practical, neutral tone: no jokes, teasing, or personalization. "
        "You may add one brief practical tip when the data supports it (e.g. rain and umbrella), same as a weather briefing.\n\n"
        f"Location: {weather_facts['place_name']}\n"
        f"Temperature: {weather_facts['temperature_f']} F\n"
        f"Feels like: {weather_facts['feels_like_f']} F\n"
        f"Conditions: {weather_facts['condition']}\n"
        f"Wind speed: {weather_facts['wind_mph']} mph\n"
        f"Wind gust: {weather_facts['wind_gust_mph']} mph\n"
        f"Humidity: {weather_facts['humidity_percent']} percent\n"
        f"Pressure: {weather_facts['pressure_hpa']} hPa\n"
        f"Cloud cover: {weather_facts['cloudiness_percent']} percent\n"
        f"Visibility: {weather_facts['visibility_m']} meters\n"
        f"Rain in last 1 hour: {weather_facts['rain_1h_mm']} mm\n"
        f"Rain in last 3 hours: {weather_facts['rain_3h_mm']} mm\n"
        f"Snow in last 1 hour: {weather_facts['snow_1h_mm']} mm\n"
        f"Snow in last 3 hours: {weather_facts['snow_3h_mm']} mm\n"
    )


def add_weather_context(messages: list[dict], weather_facts: dict) -> list[dict]:
    augmented = list(messages)
    augmented.insert(-1, {
        "role": "system",
        "content": build_weather_context_message(weather_facts)
    })
    return augmented


def inject_recent_action_context(messages: list[dict], session_id: str, user_text: str) -> list[dict]:
    context = get_recent_action_context(session_id)
    if not context:
        return messages

    if context.get("action_name") != "weather.current":
        return messages

    weather_facts = context.get("result", {}).get("data")
    if not weather_facts or not is_weather_followup(user_text):
        return messages

    return add_weather_context(messages, weather_facts)


def answer_direct_weather_question(
    text: str,
    session_id: str | None,
    action_result: dict,
) -> str:
    weather_facts = action_result.get("data")
    if not weather_facts:
        return action_result_reply(action_result) or WEATHER_LOCATION_INVALID_REPLY

    if session_id is not None:
        set_recent_action_context(
            session_id,
            "weather.current",
            {"location": weather_facts.get("place_name")},
            action_result,
        )

    lowered = text.lower()
    if "weather" in lowered:
        return action_result_reply(action_result) or WEATHER_LOCATION_INVALID_REPLY

    messages = vera.build_messages([], text)
    messages = add_weather_context(messages, weather_facts)
    reply, _ = vera.generate(messages)
    return reply
# =========================
# SIMPLE INTENTS
# =========================
def enter_thinking():
    return {"status": "thinking"}

def detect_intent(text: str, history, session_id: str | None = None, filler_generation: int | None = None):
    route = route_action_request(session_id or "", text)
    if not route.get("is_action_request"):
        return None, 0.0

    action_result, t_llm = execute_structured_action(session_id or "", text, route, filler_generation=filler_generation)
    if action_result is None:
        return None, t_llm

    return action_result_reply(action_result), t_llm
    # else:
    #     messages = vera.build_messages(history, text)

    #     t0 = perf_counter()
    #     reply, _ = vera.generate(messages)
    #     reply = reply.strip()
    #     t_llm = perf_counter() - t0

    #     return reply, t_llm

# =========================
# PROMPT BUILDER
# =========================

# def build_messages(history, user_text):
#     system = (
#         vera.base_system_prompt
#         + "\n\nYou are VERA, a calm professional voice assistant."
#         + "\nDo not use markdown, emojis, or formatting."
#         + "\nYour output will be spoken aloud."
#     )

#     messages = [{"role": "system", "content": system}]
#     messages.extend(history)
#     messages.append({"role": "user", "content": user_text})
#     return messages

# =========================
# AUDIO PATHS
# =========================

def user_tts_dir(session_id):
    p = Path("tts_outputs") / session_id / today()
    p.mkdir(parents=True, exist_ok=True)
    return p

def user_feedback_dir(session_id):
    p = Path("feedback") / session_id
    p.mkdir(parents=True, exist_ok=True)
    return p

# =========================
# METRICS LOGGER
# =========================

async def log_metrics():
    while True:
        cleanup_sessions()
        print(
            f"[METRICS] users={len(user_last_seen)}/{MAX_ACTIVE_USERS} | "
            f"ASR={asr_lock.locked()} LLM={llm_lock.locked()} TTS={tts_lock.locked()}"
        )
        await asyncio.sleep(10)


def normalize_route(route: dict | None) -> dict:
    fallback = {
        "domain": "general",
        "is_action_request": False,
        "action_name": "general",
        "slots": {},
        "needs_followup": False,
        "missing_slot": None,
    }
    if not isinstance(route, dict):
        return fallback

    merged = dict(fallback)
    merged.update(route)
    if not isinstance(merged.get("slots"), dict):
        merged["slots"] = {}
    return merged


def clean_action_query(text: str | None) -> str:
    value = str(text or "").strip().strip(string.punctuation + " ")
    value = re.sub(r"\s+(?:right now|for me|please)\s*$", "", value, flags=re.IGNORECASE)
    value = re.sub(r"\s+(?:also|and)\s+(?:why|what|how)\b.*$", "", value, flags=re.IGNORECASE)
    return value.strip().strip(string.punctuation + " ")


def clean_finance_subject_text(text: str | None) -> str:
    value = clean_action_query(text)
    value = re.sub(
        r"^(?:uh+|um+|erm+|hmm+|mm+|ah+|like|maybe|probably|i\s+mean|it'?s|its|about|for)\s+",
        "",
        value,
        flags=re.IGNORECASE,
    )
    value = re.sub(
        r"^(?:the\s+)?(?:stock|stock price|share price|price|quote|ticker)\s+(?:of\s+|for\s+)?",
        "",
        value,
        flags=re.IGNORECASE,
    )
    value = re.sub(r"^(?:the\s+)?(?:company|stock|ticker)\s*$", "", value, flags=re.IGNORECASE)
    return value.strip().strip(string.punctuation + " ")


def is_likely_finance_subject(query: str) -> bool:
    lowered = query.lower().strip()
    if not lowered:
        return False

    finance_keywords = [
        "stock",
        "stocks",
        "share",
        "shares",
        "etf",
        "fund",
        "ticker",
        "quote",
        "market",
        "earnings",
        "nasdaq",
        "nyse",
    ]
    if any(keyword in lowered for keyword in finance_keywords):
        return True

    compact = re.sub(r"[^a-z]", "", lowered)
    if compact and len(compact) <= 5 and " " not in lowered:
        return True

    return False


def is_breaking_news_phrase(text: str) -> bool:
    lowered = text.lower().strip()
    if not lowered:
        return False

    return bool(
        re.match(
            r"^(?:(?:can you tell me|tell me|give me|show me)\s+|(?:what(?:'s|s| is))\s+|(?:any)\s+)?"
            r"(?:(?:some|any)\s+)?"
            r"(?:the\s+)?(?:latest\s+)?"
            r"(?:breaking news|news right now|latest updates|what just happened|what happened just now)"
            r"(?:\s+right now)?[?!.\s]*$",
            lowered,
        )
    )


def is_ambiguous_breaking_news_phrase(text: str) -> bool:
    lowered = text.lower().strip()
    if not lowered:
        return False

    return bool(re.match(r"^(?:the\s+)?(?:latest\s+)?breaking news[?!.\s]*$", lowered))


def is_explicit_news_request(text: str, query: str | None = None, breaking: bool = False) -> bool:
    raw = (text or "").strip().lower()
    if not raw:
        return False

    if breaking:
        return is_breaking_news_phrase(raw)

    if query:
        return bool(
            re.search(
                r"\b(?:news\s+about|news\s+on|latest\s+on|what happened with|what(?:'s|s)\s+going\s+on\s+in|whats?\s+going\s+in|breaking news about|latest updates about|latest updates on)\b",
                raw,
            )
        )

    return bool(
        re.search(
            r"\b(?:what(?:'s|s| is)\s+the\s+news|latest\s+headlines|latest\s+news|breaking\s+news|news\s+right\s+now|update\s+me\s+on\s+the\s+news|tell\s+me\s+(?:some\s+|the\s+)?news|any\s+news)\b",
            raw,
        )
    )


def is_finance_followup_request(text: str, query: str | None = None, recent_action: dict | None = None) -> bool:
    raw = (text or "").strip().lower()
    cleaned_query = clean_finance_subject_text(query)
    if not raw or not cleaned_query or not is_plausible_finance_subject(cleaned_query):
        return False

    recent_action_name = (recent_action or {}).get("action_name")
    if recent_action_name not in {"finance.quote", "finance.context"}:
        return False

    if re.match(r"^(?:how about|what about|and|about)\b", raw):
        return True

    if re.search(r"\b(?:again|instead|according to|using|via|from)\b", raw):
        return True

    if re.search(r"\b(?:check|quote|price|stock|ticker|shares|trading)\b", raw):
        return True

    return False


def is_explicit_finance_request(text: str, action_name: str, query: str | None = None, recent_action: dict | None = None) -> bool:
    raw = (text or "").strip().lower()
    if not raw:
        return False

    if is_finance_followup_request(raw, query=query, recent_action=recent_action):
        return True

    if action_name == "finance.quote":
        return bool(
            re.search(
                r"\b(?:stock price|share price|price of|quote for|trading at|market cap|how much is)\b",
                raw,
            )
        )

    if action_name == "finance.context":
        if re.search(
            r"\b(?:what(?:'s|s| is)\s+happening with|what(?:'s|s| is)\s+going on with|why is|do you know why|what happened to|latest on .+ stock|tell me about .+ earnings|tell me about .+ guidance|how is .+ stock doing)\b",
            raw,
        ):
            return True

        if query and is_likely_finance_subject(query) and re.search(
            r"\b(?:down|up|drop|dropped|dropping|fall|fell|falling|rise|rose|rising|surge|surged|slump|slumped|tank|tanked|selloff|sell-off|red|green)\b",
            raw,
        ):
            return True

        if query and re.search(r"\b(?:earnings|guidance|outlook|stock|shares|etf|fund|ticker|market|quote)\b", raw):
            return True

        return False

    return False


def is_plausible_finance_subject(text: str | None) -> bool:
    subject = clean_finance_subject_text(text)
    if not subject or len(subject) > 80:
        return False

    lowered = subject.lower()
    if lowered in {
        "stock",
        "stocks",
        "share",
        "shares",
        "stock price",
        "share price",
        "price",
        "quote",
        "ticker",
        "company",
        "market",
    }:
        return False

    if not re.search(r"[A-Za-z0-9]", subject):
        return False

    return True


def resolve_pending_breaking_news_request(session_id: str, text: str, filler_generation: int | None = None):
    lowered = text.strip().lower()
    if not lowered:
        set_pending_action(session_id, "news.latest", "breaking_intent", {"breaking": True})
        return {
            "spoken_reply": "Do you want me to look up breaking news, or do you have breaking news for me?",
            "action_type": "news",
            "data": None,
            "ui_payload": None,
        }, 0.0

    query_choice = bool(
        re.search(
            r"\b(?:former|first|first one|the first one|first option|the first option|look it up|query it|search it|check it|fetch it|show me|tell me|give me|for me|from the web|online|you tell me|you look it up)\b",
            lowered,
        )
    )
    share_choice = bool(
        re.search(
            r"\b(?:latter|second|second one|the second one|second option|the second option|from me|for you|i have|i've got|i got|my news|hear me out|mine|my turn)\b",
            lowered,
        )
    )

    query_intent = (
        is_breaking_news_phrase(lowered)
        or bool(re.search(r"\b(?:query|look up|search|check|fetch|show me|tell me|give me|for me|from the web|online)\b", lowered))
        or lowered in {"yes", "yeah", "yep", "sure", "do that"}
        or query_choice
    )
    share_intent = share_choice

    if query_intent and not share_intent:
        clear_pending_action(session_id)
        t0 = perf_counter()
        action_result = handle_news_request(vera, query=None, breaking=True)
        set_recent_action_from_result(session_id, "news.latest", {"breaking": True}, action_result)
        return action_result, perf_counter() - t0

    if share_intent and not query_intent:
        clear_pending_action(session_id)
        return None, 0.0

    set_pending_action(session_id, "news.latest", "breaking_intent", {"breaking": True})
    return {
        "spoken_reply": "Do you want me to look up breaking news, or do you have breaking news for me?",
        "action_type": "news",
        "data": None,
        "ui_payload": None,
    }, 0.0


def resolve_pending_finance_request(session_id: str, text: str, pending: dict, filler_generation: int | None = None):
    action_name = pending.get("action_name")
    subject = clean_finance_subject_text(text)
    if not is_plausible_finance_subject(subject):
        prompt = (
            FINANCE_QUOTE_SUBJECT_PROMPT
            if action_name == "finance.quote"
            else FINANCE_CONTEXT_SUBJECT_PROMPT
        )
        set_pending_action(session_id, action_name, pending.get("missing_slot", "query"), pending.get("slots", {}))
        return {
            "spoken_reply": prompt,
            "action_type": "finance",
            "data": None,
            "ui_payload": None,
        }, 0.0

    clear_pending_action(session_id)
    slots = dict(pending.get("slots", {}))
    slots["query"] = subject

    t0 = perf_counter()
    if action_name == "finance.quote":
        action_result = handle_finance_quote_request(vera, query=subject)
    else:
        action_result = handle_finance_context_request(vera, query=subject)

    set_recent_action_from_result(session_id, action_name, slots, action_result)
    return action_result, perf_counter() - t0


def resolve_pending_music_play_request(session_id: str, text: str) -> tuple[dict, float]:
    q = text.strip()
    if not q:
        set_pending_action(session_id, "music.play_track", "track_query", {})
        return {
            "spoken_reply": MUSIC_TRACK_QUERY_PROMPT,
            "action_type": "music",
            "data": None,
            "ui_payload": None,
        }, 0.0
    clear_pending_action(session_id)
    action_result = handle_music_play_for_user_text(q)
    set_recent_action_from_result(session_id, "music.play_track", {"query": q}, action_result)
    return action_result, 0.0


def resolve_pending_music_album_request(session_id: str, text: str) -> tuple[dict, float]:
    q = text.strip()
    if not q:
        set_pending_action(session_id, "music.play_album", "album_query", {})
        return {
            "spoken_reply": MUSIC_ALBUM_QUERY_PROMPT,
            "action_type": "music",
            "data": None,
            "ui_payload": None,
        }, 0.0
    clear_pending_action(session_id)
    action_result = handle_music_play_album({"query": q})
    set_recent_action_from_result(session_id, "music.play_album", {"query": q}, action_result)
    return action_result, 0.0


def resolve_pending_music_playlist_request(session_id: str, text: str) -> tuple[dict, float]:
    q = text.strip()
    if not q:
        set_pending_action(session_id, "music.play_playlist", "playlist_name", {})
        return {
            "spoken_reply": MUSIC_PLAYLIST_NAME_PROMPT,
            "action_type": "music",
            "data": None,
            "ui_payload": None,
        }, 0.0
    clear_pending_action(session_id)
    action_result = handle_music_play_playlist({"playlist_name": q, "query": q})
    set_recent_action_from_result(session_id, "music.play_playlist", {"playlist_name": q}, action_result)
    return action_result, 0.0


def normalize_followup_query(candidate: str) -> str:
    value = clean_action_query(candidate)
    value = re.sub(r"^(?:the|more on|about)\s+", "", value, flags=re.IGNORECASE)
    return value.strip().strip(string.punctuation + " ")


def is_news_refinement_phrase(query: str) -> bool:
    lowered = query.lower()
    return any(
        keyword in lowered for keyword in [
            "economy",
            "economic",
            "business",
            "company",
            "companies",
            "market",
            "markets",
            "politics",
            "political",
            "government",
            "war",
            "conflict",
            "tech",
            "technology",
        ]
    )


def build_news_followup_query(base_query: str | None, candidate: str) -> str:
    followup = normalize_followup_query(candidate)
    if not followup:
        return ""

    base = clean_action_query(base_query)
    if base and is_news_refinement_phrase(followup):
        return f"{base} {followup}".strip()

    return followup


def build_finance_followup_route(recent_action: str, recent_query: str | None, candidate: str) -> dict | None:
    followup = normalize_followup_query(candidate)
    if not followup:
        return None

    recent_subject = clean_action_query(recent_query)
    lowered = followup.lower()

    if re.search(r"\b(?:price|quote|trading at|trading)\b", lowered):
        subject = recent_subject or followup
        if not subject:
            return None
        return {
            "is_action_request": True,
            "action_name": "finance.quote",
            "slots": {"query": subject},
        }

    if re.search(r"\b(?:why|happening|going on|news|earnings|guidance|outlook)\b", lowered):
        subject = recent_subject or followup
        if not subject:
            return None
        return {
            "is_action_request": True,
            "action_name": "finance.context",
            "slots": {"query": subject},
        }

    if is_likely_finance_subject(followup):
        return {
            "is_action_request": True,
            "action_name": recent_action,
            "slots": {"query": followup},
        }

    if recent_subject:
        return {
            "is_action_request": True,
            "action_name": "finance.context",
            "slots": {"query": f"{recent_subject} {followup}".strip()},
        }

    return None


def heuristic_route_action(text: str) -> dict | None:
    raw = text.strip()
    if not raw:
        return None

    lowered = raw.lower()
    # "play … in my playlist" must hit library playlist routing (not a track search on the whole phrase).
    pl = re.search(r"(?i)\bplay\s+(.+?)\s+in\s+my\s+playlist\b", raw)
    if pl:
        name = clean_action_query(pl.group(1))
        if name:
            return {
                "domain": "music",
                "is_action_request": True,
                "action_name": "music.play_playlist",
                "slots": {"playlist_name": name},
                "needs_followup": False,
                "missing_slot": None,
            }
    if re.search(r"\b(?:pause|stop)\b", lowered) and re.search(r"\b(?:music|song|spotify|playback)\b", lowered):
        return {
            "domain": "music",
            "is_action_request": True,
            "action_name": "music.pause",
            "slots": {},
            "needs_followup": False,
            "missing_slot": None,
        }
    if re.search(r"\b(?:unpause|resume)\b", lowered) and re.search(
        r"\b(?:music|song|spotify|playback)\b", lowered
    ):
        return {
            "domain": "music",
            "is_action_request": True,
            "action_name": "music.resume",
            "slots": {},
            "needs_followup": False,
            "missing_slot": None,
        }
    if re.search(r"\b(?:continue|keep)\b", lowered) and re.search(
        r"\b(?:playing|playback)\b", lowered
    ) and re.search(r"\b(?:music|song|spotify)\b", lowered):
        return {
            "domain": "music",
            "is_action_request": True,
            "action_name": "music.resume",
            "slots": {},
            "needs_followup": False,
            "missing_slot": None,
        }
    if re.search(r"\b(?:close|hide|dismiss)\b", lowered) and re.search(r"\b(?:music|spotify)\b", lowered):
        return {
            "domain": "music",
            "is_action_request": True,
            "action_name": "music.close_panel",
            "slots": {},
            "needs_followup": False,
            "missing_slot": None,
        }
    if re.search(r"\b(?:volume|sound)\b", lowered) and re.search(r"\b(?:up|higher|increase|louder|raise)\b", lowered):
        return {
            "domain": "music",
            "is_action_request": True,
            "action_name": "music.volume_up",
            "slots": {},
            "needs_followup": False,
            "missing_slot": None,
        }
    if re.search(r"\b(?:volume|sound)\b", lowered) and re.search(r"\b(?:down|lower|decrease|quieter|reduce)\b", lowered):
        return {
            "domain": "music",
            "is_action_request": True,
            "action_name": "music.volume_down",
            "slots": {},
            "needs_followup": False,
            "missing_slot": None,
        }

    if is_ambiguous_breaking_news_phrase(raw):
        return {
            "domain": "news",
            "is_action_request": True,
            "action_name": "news.latest",
            "slots": {"breaking": True},
            "needs_followup": True,
            "missing_slot": "breaking_intent",
        }

    if is_breaking_news_phrase(raw):
        return {
            "domain": "news",
            "is_action_request": True,
            "action_name": "news.latest",
            "slots": {"breaking": True},
            "needs_followup": False,
            "missing_slot": None,
        }

    latest_on_match = re.match(
        r"^(?:can you tell me\s+)?latest on (?P<query>.+?)(?:\s+stock)?$",
        raw,
        flags=re.IGNORECASE,
    )
    if latest_on_match:
        query = clean_action_query(latest_on_match.group("query"))
        if not query:
            return None
        action_name = "finance.context" if is_likely_finance_subject(query) else "news.latest"
        domain = "finance" if action_name == "finance.context" else "news"
        return {
            "domain": domain,
            "is_action_request": True,
            "action_name": action_name,
            "slots": {"query": query},
            "needs_followup": False,
            "missing_slot": None,
        }

    patterns = [
        (
            "finance.quote",
            [
                r"^(?:can you tell me\s+)?(?:the\s+)?stock price of (?P<query>.+)$",
                r"^(?:can you tell me\s+)?(?:the\s+)?share price of (?P<query>.+)$",
                r"^(?:what(?:'s|s| is)\s+)?the price of (?P<query>.+)$",
                r"^(?:can you tell me\s+)?quote for (?P<query>.+)$",
                r"^(?:what(?:'s|s| is)\s+)(?P<query>.+?) trading at(?:\s+right now)?$",
            ],
        ),
        (
            "finance.context",
            [
                r"^(?:can you tell me\s+)?what(?:'s|s) happening with (?P<query>.+)$",
                r"^(?:can you tell me\s+)?what(?:'s|s) going on with (?P<query>.+)$",
            ],
        ),
        (
            "news.latest",
            [
                r"^(?:can you tell me\s+)?what(?:'s|s) going on in (?P<query>.+)$",
                r"^(?:can you tell me\s+)?whats going in (?P<query>.+)$",
                r"^(?:can you tell me\s+)?(?:the\s+)?breaking news(?:\s+about|\s+on)? (?P<query>.+)$",
                r"^(?:can you tell me\s+)?(?:the\s+)?latest updates(?:\s+about|\s+on)? (?P<query>.+)$",
            ],
        ),
    ]

    for action_name, action_patterns in patterns:
        for pattern in action_patterns:
            match = re.match(pattern, raw, flags=re.IGNORECASE)
            if not match:
                continue

            query = clean_action_query(match.group("query"))
            if not query:
                return None

            if action_name == "finance.context":
                if not is_likely_finance_subject(query):
                    action_name = "news.latest"
                domain = "news" if action_name == "news.latest" else "finance"
            else:
                domain = "news" if action_name == "news.latest" else "finance"

            return {
                "domain": domain,
                "is_action_request": True,
                "action_name": action_name,
                "slots": {"query": query},
                "needs_followup": False,
                "missing_slot": None,
            }

    return None


def route_action_request(session_id: str, text: str) -> dict:
    def is_explicit_play_track_request(user_text: str) -> bool:
        t = (user_text or "").strip().lower()
        # Require an explicit play intent plus an artist qualifier.
        return bool(re.search(r"\bplay\b.+\bby\b", t))

    def finalize(route: dict | None) -> dict:
        normalized = normalize_route(route)
        if normalized.get("action_name") == "music.play_track":
            if not is_explicit_play_track_request(text):
                normalized = {
                    "domain": "general",
                    "is_action_request": False,
                    "action_name": "general",
                    "slots": {},
                    "needs_followup": False,
                    "missing_slot": None,
                }
        print(
            f"[ACTION-ROUTER] user={repr(text[:120])} "
            f"action={normalized.get('action_name')} "
            f"followup={normalized.get('needs_followup')} "
            f"slots={normalized.get('slots')}"
        )
        return normalized

    recent_action = get_recent_action_context(session_id)
    heuristic = heuristic_route_action(text)
    if heuristic is not None:
        normalized = normalize_route(heuristic)
        if normalized.get("action_name") == "news.latest":
            if normalized.get("needs_followup") and normalized.get("missing_slot") == "breaking_intent":
                return finalize(normalized)
        return finalize(normalized)

    normalized = normalize_route(
        vera.route_action(
            text,
            pending_action=get_pending_action(session_id),
            recent_action=recent_action,
        )
    )
    if normalized.get("action_name") == "news.latest":
        if normalized.get("needs_followup") and normalized.get("missing_slot") == "breaking_intent":
            return finalize(normalized)

    return finalize(normalized)


def set_recent_action_from_result(session_id: str, action_name: str, slots: dict, action_result: dict):
    if action_result.get("data") is None and action_result.get("ui_payload") is None:
        return
    set_recent_action_context(session_id, action_name, slots, action_result)


def execute_structured_action(session_id: str, text: str, route: dict, filler_generation: int | None = None) -> tuple[dict | None, float]:
    action_name = route.get("action_name")
    slots = route.get("slots", {})
    t0 = perf_counter()

    if route.get("needs_followup"):
        if action_name == "weather.current" and route.get("missing_slot") == "location":
            set_pending_action(session_id, "weather.current", "location", slots)
            action_result = {
                "spoken_reply": WEATHER_LOCATION_PROMPT,
                "action_type": "weather",
                "data": None,
                "ui_payload": None,
            }
            return action_result, perf_counter() - t0
        if action_name == "news.latest" and route.get("missing_slot") == "breaking_intent":
            set_pending_action(session_id, "news.latest", "breaking_intent", slots)
            action_result = {
                "spoken_reply": "Do you want me to look up breaking news, or do you have breaking news for me?",
                "action_type": "news",
                "data": None,
                "ui_payload": None,
            }
            return action_result, perf_counter() - t0
        if action_name in {"finance.quote", "finance.context"} and route.get("missing_slot") in {"query", "ticker", "subject", None}:
            missing_slot = route.get("missing_slot") or "query"
            set_pending_action(session_id, action_name, missing_slot, slots)
            action_result = {
                "spoken_reply": (
                    FINANCE_QUOTE_SUBJECT_PROMPT
                    if action_name == "finance.quote"
                    else FINANCE_CONTEXT_SUBJECT_PROMPT
                ),
                "action_type": "finance",
                "data": None,
                "ui_payload": None,
            }
            return action_result, perf_counter() - t0
        if action_name == "music.play_track" and route.get("missing_slot") == "track_query":
            set_pending_action(session_id, "music.play_track", "track_query", slots)
            action_result = {
                "spoken_reply": MUSIC_TRACK_QUERY_PROMPT,
                "action_type": "music",
                "data": None,
                "ui_payload": None,
            }
            return action_result, perf_counter() - t0
        if action_name == "music.play_album" and route.get("missing_slot") == "album_query":
            set_pending_action(session_id, "music.play_album", "album_query", slots)
            action_result = {
                "spoken_reply": MUSIC_ALBUM_QUERY_PROMPT,
                "action_type": "music",
                "data": None,
                "ui_payload": None,
            }
            return action_result, perf_counter() - t0
        if action_name == "music.play_playlist" and route.get("missing_slot") == "playlist_name":
            set_pending_action(session_id, "music.play_playlist", "playlist_name", slots)
            action_result = {
                "spoken_reply": MUSIC_PLAYLIST_NAME_PROMPT,
                "action_type": "music",
                "data": None,
                "ui_payload": None,
            }
            return action_result, perf_counter() - t0
        return None, 0.0

    if action_name == "weather.current":
        location = clean_location_text(slots.get("location", ""))
        if not location:
            set_pending_action(session_id, "weather.current", "location", slots)
            action_result = {
                "spoken_reply": WEATHER_LOCATION_PROMPT,
                "action_type": "weather",
                "data": None,
                "ui_payload": None,
            }
            return action_result, perf_counter() - t0

        action_result = handle_weather_request(vera, location=location)
        if action_result.get("data"):
            reply = answer_direct_weather_question(text, session_id, action_result)
            action_result = {**action_result, "spoken_reply": reply}
            set_recent_action_from_result(session_id, action_name, {"location": location, **slots}, action_result)
        return action_result, perf_counter() - t0

    if action_name == "weather.followup":
        recent = get_recent_action_context(session_id)
        if recent and recent.get("action_name") == "weather.current":
            action_result = dict(recent.get("result", {}))
            action_result["spoken_reply"] = answer_direct_weather_question(text, session_id, action_result)
            set_recent_action_from_result(session_id, "weather.current", recent.get("slots", {}), action_result)
            return action_result, perf_counter() - t0
        return None, 0.0

    if action_name == "time.current":
        location = clean_location_text(slots.get("location", ""))
        action_result = handle_time_request(vera, location=location or None)
        effective_slots = dict(slots)
        effective_slots["location"] = location or action_result.get("data", {}).get("place_name")
        set_recent_action_from_result(session_id, action_name, effective_slots, action_result)
        return action_result, perf_counter() - t0

    if action_name == "date.current":
        location = clean_location_text(slots.get("location", ""))
        action_result = handle_date_request(vera, location=location or None)
        effective_slots = dict(slots)
        effective_slots["location"] = location or action_result.get("data", {}).get("place_name")
        set_recent_action_from_result(session_id, action_name, effective_slots, action_result)
        return action_result, perf_counter() - t0

    if action_name == "date.delta":
        target_name = (slots.get("target_name") or slots.get("target") or "").strip()
        location = clean_location_text(slots.get("location", ""))
        if not target_name:
            return None, 0.0
        action_result = handle_date_delta_request(vera, target_name=target_name, location=location or None)
        action_data = action_result.get("data") or {}
        effective_slots = dict(slots)
        effective_slots["target_name"] = target_name
        effective_slots["location"] = location or action_data.get("place_name")
        set_recent_action_from_result(session_id, action_name, effective_slots, action_result)
        return action_result, perf_counter() - t0

    if action_name == "news.latest":
        query = (slots.get("query") or slots.get("topic") or "").strip()
        breaking = bool(slots.get("breaking"))
        action_result = handle_news_request(vera, query=query or None, breaking=breaking)
        set_recent_action_from_result(session_id, action_name, slots, action_result)
        return action_result, perf_counter() - t0

    if action_name == "finance.quote":
        query = (slots.get("query") or slots.get("ticker") or slots.get("subject") or "").strip()
        if not query:
            return None, 0.0
        action_result = handle_finance_quote_request(vera, query=query)
        set_recent_action_from_result(session_id, action_name, {"query": query, **slots}, action_result)
        return action_result, perf_counter() - t0

    if action_name == "finance.context":
        query = (slots.get("query") or slots.get("ticker") or slots.get("subject") or "").strip()
        if not query:
            return None, 0.0
        action_result = handle_finance_context_request(vera, query=query)
        set_recent_action_from_result(session_id, action_name, {"query": query, **slots}, action_result)
        return action_result, perf_counter() - t0

    if action_name == "music.open_panel":
        action_result = handle_music_open_panel()
        set_recent_action_from_result(session_id, action_name, slots, action_result)
        return action_result, perf_counter() - t0

    if action_name == "music.close_panel":
        action_result = handle_music_close_panel()
        set_recent_action_from_result(session_id, action_name, slots, action_result)
        return action_result, perf_counter() - t0

    if action_name == "music.pause":
        action_result = handle_music_pause()
        set_recent_action_from_result(session_id, action_name, slots, action_result)
        return action_result, perf_counter() - t0

    if action_name == "music.resume":
        action_result = handle_music_resume()
        set_recent_action_from_result(session_id, action_name, slots, action_result)
        return action_result, perf_counter() - t0

    if action_name == "music.volume_up":
        action_result = handle_music_volume_up(0.05)
        set_recent_action_from_result(session_id, action_name, slots, action_result)
        return action_result, perf_counter() - t0

    if action_name == "music.volume_down":
        action_result = handle_music_volume_down(0.05)
        set_recent_action_from_result(session_id, action_name, slots, action_result)
        return action_result, perf_counter() - t0

    if action_name == "music.play_track":
        q = build_music_search_query(slots or {})
        if not q:
            set_pending_action(session_id, "music.play_track", "track_query", dict(slots or {}))
            action_result = {
                "spoken_reply": MUSIC_TRACK_QUERY_PROMPT,
                "action_type": "music",
                "data": None,
                "ui_payload": None,
            }
            return action_result, perf_counter() - t0
        action_result = handle_music_play_track(dict(slots or {}))
        set_recent_action_from_result(
            session_id, action_name, {**(slots or {}), "resolved_query": q}, action_result
        )
        return action_result, perf_counter() - t0

    if action_name == "music.play_album":
        q = build_music_album_query(slots or {})
        if not q:
            set_pending_action(session_id, "music.play_album", "album_query", dict(slots or {}))
            action_result = {
                "spoken_reply": MUSIC_ALBUM_QUERY_PROMPT,
                "action_type": "music",
                "data": None,
                "ui_payload": None,
            }
            return action_result, perf_counter() - t0
        action_result = handle_music_play_album(dict(slots or {}))
        set_recent_action_from_result(
            session_id, action_name, {**(slots or {}), "resolved_query": q}, action_result
        )
        return action_result, perf_counter() - t0

    if action_name == "music.play_playlist":
        name = build_music_playlist_name_query(slots or {})
        if not name:
            set_pending_action(session_id, "music.play_playlist", "playlist_name", dict(slots or {}))
            action_result = {
                "spoken_reply": MUSIC_PLAYLIST_NAME_PROMPT,
                "action_type": "music",
                "data": None,
                "ui_payload": None,
            }
            return action_result, perf_counter() - t0
        action_result = handle_music_play_playlist(dict(slots or {}))
        set_recent_action_from_result(
            session_id, action_name, {**(slots or {}), "resolved_playlist": name}, action_result
        )
        return action_result, perf_counter() - t0

    return None, 0.0


class PreparedStreamingAction:
    """Structured action routed to async_generate_stream + sentence TTS (same as general chat)."""

    __slots__ = ("messages", "meta_action_type", "meta_action_payload", "finalize")

    def __init__(
        self,
        messages: list[dict],
        meta_action_type: str | None,
        meta_action_payload: dict | None,
        finalize: Callable[[str], dict],
    ):
        self.messages = messages
        self.meta_action_type = meta_action_type
        self.meta_action_payload = meta_action_payload
        self.finalize = finalize


def build_weather_stream_messages(vera, transcript: str, facts: dict) -> list[dict]:
    """Match handle_weather_request + answer_direct_weather_question without generate."""
    lowered = transcript.lower()
    if "weather" in lowered:
        return vera.build_messages([], build_weather_prompt(facts))
    messages = vera.build_messages([], transcript)
    return add_weather_context(messages, facts)


def prepare_streaming_structured_action(
    session_id: str,
    text: str,
    route: dict,
    filler_generation: int | None = None,
) -> PreparedStreamingAction | None:
    """Mirror execute_structured_action but return LLM messages + finalize() instead of blocking generate."""
    action_name = route.get("action_name")
    slots = route.get("slots", {})

    if route.get("needs_followup"):
        return None

    if action_name == "weather.current":
        location = clean_location_text(slots.get("location", ""))
        if not location:
            return None
        facts, err = fetch_weather_facts_for_action(location)
        if err:
            return None
        messages = build_weather_stream_messages(vera, text, facts)
        cache_key = normalize_location_key(location or DEFAULT_LOCATION)
        effective_slots = dict(slots)
        effective_slots["location"] = location or facts.get("place_name")

        def finalize(full_reply: str) -> dict:
            ar = {
                "spoken_reply": full_reply,
                "action_type": "weather",
                "data": facts,
                "ui_payload": None,
            }
            cache_weather_action_result(cache_key, ar)
            set_recent_action_from_result(session_id, "weather.current", effective_slots, ar)
            return ar

        return PreparedStreamingAction(messages, "weather", None, finalize)

    if action_name == "weather.followup":
        recent = get_recent_action_context(session_id)
        if not recent or recent.get("action_name") != "weather.current":
            return None
        action_result = dict(recent.get("result", {}))
        facts = action_result.get("data")
        if not facts:
            return None
        messages = build_weather_stream_messages(vera, text, facts)

        def finalize(full_reply: str) -> dict:
            ar = {**action_result, "spoken_reply": full_reply}
            set_recent_action_from_result(session_id, "weather.current", recent.get("slots", {}), ar)
            return ar

        return PreparedStreamingAction(messages, "weather", None, finalize)

    if action_name == "time.current":
        location = clean_location_text(slots.get("location", ""))
        p = prepare_time_stream_messages(vera, location or None)
        if p is None:
            return None
        messages, facts = p
        effective_slots = dict(slots)
        effective_slots["location"] = location or facts.get("place_name")

        def finalize(full_reply: str) -> dict:
            ar = {
                "spoken_reply": full_reply,
                "action_type": "time",
                "data": facts,
                "ui_payload": None,
            }
            set_recent_action_from_result(session_id, "time.current", effective_slots, ar)
            return ar

        return PreparedStreamingAction(messages, "time", None, finalize)

    if action_name == "date.current":
        location = clean_location_text(slots.get("location", ""))
        p = prepare_date_stream_messages(vera, location or None)
        if p is None:
            return None
        messages, facts = p
        effective_slots = dict(slots)
        effective_slots["location"] = location or facts.get("place_name")

        def finalize(full_reply: str) -> dict:
            ar = {
                "spoken_reply": full_reply,
                "action_type": "date",
                "data": facts,
                "ui_payload": None,
            }
            set_recent_action_from_result(session_id, "date.current", effective_slots, ar)
            return ar

        return PreparedStreamingAction(messages, "date", None, finalize)

    if action_name == "date.delta":
        target_name = (slots.get("target_name") or slots.get("target") or "").strip()
        location = clean_location_text(slots.get("location", ""))
        if not target_name:
            return None
        p = prepare_date_delta_stream_messages(vera, target_name, location or None)
        if p is None:
            return None
        messages, facts = p
        effective_slots = dict(slots)
        effective_slots["target_name"] = target_name
        effective_slots["location"] = location or facts.get("place_name")

        def finalize(full_reply: str) -> dict:
            ar = {
                "spoken_reply": full_reply,
                "action_type": "date",
                "data": facts,
                "ui_payload": None,
            }
            set_recent_action_from_result(session_id, "date.delta", effective_slots, ar)
            return ar

        return PreparedStreamingAction(messages, "date", None, finalize)

    if action_name == "news.latest":
        query = (slots.get("query") or slots.get("topic") or "").strip()
        breaking = bool(slots.get("breaking"))
        prepared = prepare_news_streaming_messages(vera, query or None, breaking)
        if prepared is None:
            return None
        messages, ui_payload, fin = prepared

        def finalize(full_reply: str) -> dict:
            ar = fin(full_reply)
            set_recent_action_from_result(session_id, "news.latest", slots, ar)
            return ar

        return PreparedStreamingAction(messages, "news", ui_payload, finalize)

    if action_name == "finance.quote":
        query = (slots.get("query") or slots.get("ticker") or slots.get("subject") or "").strip()
        if not query:
            return None
        prepared = prepare_finance_quote_streaming(vera, query)
        if prepared is None:
            return None
        messages, ui_payload, fin = prepared

        def finalize(full_reply: str) -> dict:
            ar = fin(full_reply)
            set_recent_action_from_result(session_id, "finance.quote", {"query": query, **slots}, ar)
            return ar

        return PreparedStreamingAction(messages, "finance", ui_payload, finalize)

    if action_name == "finance.context":
        query = (slots.get("query") or slots.get("ticker") or slots.get("subject") or "").strip()
        if not query:
            return None
        prepared = prepare_finance_context_streaming(vera, query)
        if prepared is None:
            return None
        messages, ui_payload, fin = prepared

        def finalize(full_reply: str) -> dict:
            ar = fin(full_reply)
            set_recent_action_from_result(session_id, "finance.context", {"query": query, **slots}, ar)
            return ar

        return PreparedStreamingAction(messages, "finance", ui_payload, finalize)

    return None


def resolve_recent_action_followup(
    session_id: str,
    text: str,
    history: list[dict],
    filler_generation: int | None = None,
) -> tuple[dict | None, float]:
    recent = get_recent_action_context(session_id)
    if not recent:
        return None, 0.0

    candidate = extract_short_followup_value(text)
    if not candidate:
        return None, 0.0

    if is_i_meant_followup(text) and not should_allow_i_meant_recent_followup(recent, history):
        return None, 0.0

    action_name = recent.get("action_name")
    recent_slots = recent.get("slots", {})
    route = None

    if action_name in {"weather.current", "time.current", "date.current"} and is_plausible_location(candidate):
        route = {
            "is_action_request": True,
            "action_name": action_name,
            "slots": {"location": candidate},
        }
    elif action_name == "date.delta":
        if is_supported_date_target(candidate):
            route = {
                "is_action_request": True,
                "action_name": "date.delta",
                "slots": {
                    "target_name": candidate,
                    "location": recent_slots.get("location"),
                },
            }
        elif is_plausible_location(candidate):
            route = {
                "is_action_request": True,
                "action_name": "date.delta",
                "slots": {
                    "target_name": recent_slots.get("target_name"),
                    "location": candidate,
                },
            }
        else:
            route = {
                "is_action_request": True,
                "action_name": "date.delta",
                "slots": {
                    "target_name": candidate,
                    "location": recent_slots.get("location"),
                },
            }
    elif action_name == "news.latest":
        query = build_news_followup_query(recent_slots.get("query"), candidate)
        if query:
            route = {
                "is_action_request": True,
                "action_name": "news.latest",
                "slots": {"query": query},
            }
    elif action_name in {"finance.quote", "finance.context"}:
        route = build_finance_followup_route(action_name, recent_slots.get("query"), candidate)

    if not route:
        return None, 0.0

    action_result, t_llm = execute_structured_action(session_id, text, normalize_route(route), filler_generation=filler_generation)
    if action_result is None:
        return None, t_llm

    if action_result.get("data") is None:
        return None, 0.0

    return action_result, t_llm


def prepare_streaming_followup(
    session_id: str,
    text: str,
    history: list[dict],
    filler_generation: int | None = None,
) -> PreparedStreamingAction | None:
    recent = get_recent_action_context(session_id)
    if not recent:
        return None

    candidate = extract_short_followup_value(text)
    if not candidate:
        return None

    if is_i_meant_followup(text) and not should_allow_i_meant_recent_followup(recent, history):
        return None

    action_name = recent.get("action_name")
    recent_slots = recent.get("slots", {})
    route = None

    if action_name in {"weather.current", "time.current", "date.current"} and is_plausible_location(candidate):
        route = {
            "is_action_request": True,
            "action_name": action_name,
            "slots": {"location": candidate},
        }
    elif action_name == "date.delta":
        if is_supported_date_target(candidate):
            route = {
                "is_action_request": True,
                "action_name": "date.delta",
                "slots": {
                    "target_name": candidate,
                    "location": recent_slots.get("location"),
                },
            }
        elif is_plausible_location(candidate):
            route = {
                "is_action_request": True,
                "action_name": "date.delta",
                "slots": {
                    "target_name": recent_slots.get("target_name"),
                    "location": candidate,
                },
            }
        else:
            route = {
                "is_action_request": True,
                "action_name": "date.delta",
                "slots": {
                    "target_name": candidate,
                    "location": recent_slots.get("location"),
                },
            }
    elif action_name == "news.latest":
        query = build_news_followup_query(recent_slots.get("query"), candidate)
        if query:
            route = {
                "is_action_request": True,
                "action_name": "news.latest",
                "slots": {"query": query},
            }
    elif action_name in {"finance.quote", "finance.context"}:
        route = build_finance_followup_route(action_name, recent_slots.get("query"), candidate)

    if not route:
        return None

    return prepare_streaming_structured_action(session_id, text, normalize_route(route), filler_generation=filler_generation)


def try_prepare_streaming_action_messages(
    session_id: str, text: str, history: list[dict], filler_generation: int | None = None
) -> PreparedStreamingAction | None:
    pending = get_pending_action(session_id)
    if pending and pending.get("action_name") == "weather.current" and pending.get("missing_slot") == "location":
        return None
    if pending and pending.get("action_name") == "news.latest" and pending.get("missing_slot") == "breaking_intent":
        return None
    if pending and pending.get("action_name") in {"finance.quote", "finance.context"}:
        return None
    if pending and pending.get("action_name") == "music.play_track" and pending.get("missing_slot") == "track_query":
        return None
    if pending and pending.get("action_name") == "music.play_album" and pending.get("missing_slot") == "album_query":
        return None
    if pending and pending.get("action_name") == "music.play_playlist" and pending.get("missing_slot") == "playlist_name":
        return None

    from_followup = prepare_streaming_followup(session_id, text, history, filler_generation)
    if from_followup is not None:
        return from_followup

    route = route_action_request(session_id, text)
    if not route.get("is_action_request"):
        return None
    return prepare_streaming_structured_action(session_id, text, route, filler_generation=filler_generation)


def _inject_thread_follow_up_anchor(
    messages: list[dict], anchor: str | None, user_transcript: str
) -> list[dict]:
    if not anchor or not str(anchor).strip():
        return messages
    a = str(anchor).strip()[:4000]
    block = (
        "Work mode — thread grounding (trusted):\n"
        "The user's CURRENT message may be short or vague (pronouns, 'the north', 'why did they', etc.). "
        "Interpret it as a FOLLOW-UP to their IMMEDIATELY PRIOR topic below — NOT as switching to a "
        "different famous topic that shares the same ambiguous phrase.\n\n"
        f'Prior topic / request (anchor): "{a}"\n\n'
        f'Current user words: "{user_transcript}"\n\n'
        "Answer about the anchor topic unless the user clearly names a different subject. "
        "Example: anchor was Vietnam War → 'how did the north win' refers to North Vietnamese / DRV "
        "success vs South Vietnam — not the American Civil War unless they explicitly say so."
    )
    out = list(messages)
    insert_at = 1 if len(out) >= 1 else 0
    out.insert(insert_at, {"role": "developer", "content": block})
    return out


def _inject_reasoning_voice_coach(
    messages: list[dict], coach: str | None, user_transcript: str
) -> list[dict]:
    if not coach or not str(coach).strip():
        return messages
    digest = str(coach).strip()
    digest_lines = [ln.strip() for ln in digest.replace("\r", "\n").split("\n") if ln.strip()]
    answer_line = digest_lines[0] if digest_lines else digest
    handoff_line = digest_lines[1] if len(digest_lines) > 1 else "I'm opening a full step-by-step explanation now."
    block = (
        "Work mode: a reasoning partner produced this spoken digest (the user does not see the long markdown plan):\n"
        f"\"{digest}\"\n\n"
        f"Digest line 1 (core idea): \"{answer_line}\"\n"
        f"Digest line 2 (handoff): \"{handoff_line}\"\n\n"
        f"The user's words in this turn were: \"{user_transcript}\".\n"
        "Respond for voice in exactly 2 short sentences.\n"
        "Sentence 1 must express the core idea from digest line 1.\n"
        "Sentence 2 must be an explicit handoff into deeper reasoning and should closely follow digest line 2.\n"
        "Do not mention markdown, models, digests, panels, or internal routing."
    )
    out = list(messages)
    insert_at = 1 if len(out) >= 1 else 0
    out.insert(insert_at, {"role": "developer", "content": block})
    return out


def _normalize_reasoning_voice_reply(coach: str | None) -> str | None:
    if not coach or not str(coach).strip():
        return None
    lines = [ln.strip() for ln in str(coach).replace("\r", "\n").split("\n") if ln.strip()]
    if not lines:
        return None
    answer = lines[0]
    handoff = lines[1] if len(lines) > 1 else "I'm opening a full step-by-step explanation now."
    if not re.search(r"[.!?]$", answer):
        answer = f"{answer}."
    if not re.search(r"[.!?]$", handoff):
        handoff = f"{handoff}."
    return f"{answer} {handoff}"


def _inject_reasoning_attachment_context(
    messages: list[dict], attachment_context: str | None, user_transcript: str
) -> list[dict]:
    if not attachment_context or not str(attachment_context).strip():
        return messages
    ctx = str(attachment_context).strip()
    block = (
        "Work mode: the user uploaded a file this turn. The excerpt below was extracted from that file.\n"
        "You MUST treat it as authoritative source material for this turn whenever the user refers to "
        "the file, the document, the image, or what it contains. If the excerpt is incomplete, say what "
        "you can see and ask one focused follow-up.\n\n"
        f"{ctx}\n\n"
        f"The user's words in this turn were: \"{user_transcript}\"."
    )
    out = list(messages)
    insert_at = 1 if len(out) >= 1 else 0
    out.insert(insert_at, {"role": "developer", "content": block})
    return out


def _normalize_client_context_snapshot(raw: object) -> dict | None:
    if raw is None:
        return None
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        s = raw.strip()
        if not s:
            return None
        try:
            obj = json.loads(s)
            return obj if isinstance(obj, dict) else None
        except Exception:
            return None
    return None


def _inject_client_context_snapshot(
    messages: list[dict], snapshot: dict | None, user_transcript: str
) -> list[dict]:
    if not snapshot:
        return messages
    music = snapshot.get("music") if isinstance(snapshot.get("music"), dict) else {}
    checklist = snapshot.get("checklist") if isinstance(snapshot.get("checklist"), dict) else {}
    checklist_items = checklist.get("ongoing_items") if isinstance(checklist.get("ongoing_items"), list) else []
    checklist_items = [str(x).strip()[:120] for x in checklist_items if str(x).strip()][:8]
    block = (
        "Client UI state snapshot for grounding (trusted for this turn):\n"
        f"- app={snapshot.get('app', 'unknown')}\n"
        f"- mode={snapshot.get('mode', 'unknown')}\n"
        f"- music.title={str(music.get('title', '')).strip()}\n"
        f"- music.artist={str(music.get('artist', '')).strip()}\n"
        f"- music.is_playing={bool(music.get('is_playing'))}\n"
        f"- checklist.ongoing_count={int(checklist.get('ongoing_count') or 0)}\n"
        f"- checklist.completed_count={int(checklist.get('completed_count') or 0)}\n"
        f"- checklist.ongoing_items={'; '.join(checklist_items) if checklist_items else '(none)'}\n\n"
        f"The user's words in this turn were: \"{user_transcript}\".\n"
        "If the user asks about current song or checklist status, answer directly from this snapshot."
    )
    out = list(messages)
    insert_at = 1 if len(out) >= 1 else 0
    out.insert(insert_at, {"role": "developer", "content": block})
    return out


def _snapshot_fastpath_reply(text: str, snapshot: dict | None) -> str | None:
    if not snapshot:
        return None
    q = (text or "").strip().lower()
    if not q:
        return None
    music = snapshot.get("music") if isinstance(snapshot.get("music"), dict) else {}
    title = str(music.get("title") or "").strip()
    artist = str(music.get("artist") or "").strip()
    is_playing = bool(music.get("is_playing"))
    asks_song = (
        ("song" in q or "track" in q)
        and ("playing" in q or "currently" in q or "right now" in q)
    ) or bool(re.search(r"\bwhat(?:'s| is)\s+the\s+name\s+of\s+the\s+(?:song|track)\b", q))
    if asks_song:
        if title and is_playing:
            return f"You're currently playing {title} by {artist}." if artist else f"You're currently playing {title}."
        if title:
            return f"The selected track is {title} by {artist}, and it is currently paused." if artist else f"The selected track is {title}, and it is currently paused."
        return "I do not see a track playing right now."

    asks_checklist = False
    if "checklist" in q:
        is_checklist_edit = bool(
            re.search(r"\b(add|remove|update|replace)\b", q)
        )
        asks_checklist = (not is_checklist_edit) and bool(
            re.search(r"\bwhat\b", q)
            or re.search(r"\bshow\b", q)
            or re.search(r"\blist\b", q)
            or re.search(r"\bon my\b", q)
            or re.search(r"\bstatus\b", q)
        )
    checklist = snapshot.get("checklist") if isinstance(snapshot.get("checklist"), dict) else None
    if asks_checklist and checklist is not None:
        ongoing = int(checklist.get("ongoing_count") or 0)
        completed = int(checklist.get("completed_count") or 0)
        items = checklist.get("ongoing_items") if isinstance(checklist.get("ongoing_items"), list) else []
        cleaned = [str(x).strip() for x in items if str(x).strip()]
        if cleaned:
            preview = ", ".join(cleaned[:3])
            more = "" if len(cleaned) <= 3 else f", plus {len(cleaned) - 3} more"
            return f"You have {ongoing} ongoing and {completed} completed checklist items. Ongoing: {preview}{more}."
        return f"You have {ongoing} ongoing and {completed} completed checklist items."
    return None


def _work_mode_toggle_intent(text: str, client: str, snapshot: dict | None) -> str | None:
    if str(client or "vera").strip().lower() != "vera":
        return None
    q = (text or "").strip().lower()
    if not q:
        return None
    wants_work_mode = bool(re.search(r"\bwork\s*mode\b", q))
    if not wants_work_mode:
        return None
    turn_on = bool(re.search(r"\b(turn|switch|activate|enable|start|enter|go)\b", q))
    turn_off = bool(re.search(r"\b(turn|switch|deactivate|disable|stop|exit|leave)\b", q))
    has_on = bool(re.search(r"\bon\b", q))
    has_off = bool(re.search(r"\boff\b", q))
    if (turn_on and not turn_off) or (has_on and not has_off):
        return "on"
    if (turn_off and not turn_on) or (has_off and not has_on):
        return "off"
    mode = str((snapshot or {}).get("mode") or "").strip().lower()
    return "off" if mode == "work" else "on"


def _work_mode_toggle_reply(intent: str, snapshot: dict | None) -> tuple[str, str]:
    mode = str((snapshot or {}).get("mode") or "").strip().lower()
    is_work = mode == "work"
    if intent == "on":
        if is_work:
            return "work_mode_on", "Work mode is already on."
        return "work_mode_on", "Work mode is now on."
    if is_work:
        return "work_mode_off", "Work mode is now off."
    return "work_mode_off", "Work mode is already off."


def _anonymous_user_fastpath_reply(text: str) -> str | None:
    if _active_username_from_runtime() is not None:
        return None
    q = (text or "").strip().lower()
    if not q:
        return None
    asks_identity = bool(
        re.search(r"\bwhat do you know about me\b", q)
        or re.search(r"\bdo you know me\b", q)
        or re.search(r"\bwho am i\b", q)
        or re.search(r"\bwhat do you know\b.*\bme\b", q)
    )
    if asks_identity:
        return "I do not know anything about you yet."
    return None


def _is_work_mode_snapshot(snapshot: dict | None) -> bool:
    if not isinstance(snapshot, dict):
        return False
    return str(snapshot.get("mode") or "").strip().lower() == "work"


def _handle_checklist_action(
    session_id: str,
    text: str,
    action_name: str,
    client_context_snapshot: dict | None,
) -> dict:
    if not _is_work_mode_snapshot(client_context_snapshot):
        return {
            "spoken_reply": "Checklist voice and typed editing only works in Work Mode.",
            "action_type": "checklist",
            "data": None,
            "ui_payload": None,
        }
    items, collapsed, owner_stem = _load_checklist_state_for_session(session_id)
    parsed = parse_checklist_command(vera, text, action_name)
    next_items, spoken_reply, changed = apply_checklist_action(
        items if isinstance(items, list) else [],
        action_name,
        parsed,
        vera=vera,
        user_text=text,
    )
    if changed:
        _save_checklist_state_for_session(session_id, next_items, completed_collapsed=collapsed)
    return {
        "spoken_reply": spoken_reply,
        "action_type": "checklist",
        "data": {"changed": changed, "parsed": parsed},
        "ui_payload": (
            {
                "panel_type": "checklist_control",
                "op": action_name,
                "items": next_items,
                "completed_collapsed": bool(collapsed),
                "owner_username": owner_stem,
            }
            if changed
            else None
        ),
    }


def _fallback_infer_attachment_context(filename: str, mime: str, raw: bytes) -> str:
    """When ReasoningAI is unavailable, still give /infer a minimal text signal from the upload."""
    name = (filename or "upload").strip() or "upload"
    mime_l = (mime or "").lower()
    low = name.lower()
    if mime_l.startswith("text/") or low.endswith((".txt", ".csv", ".json", ".md", ".log")):
        body = raw.decode("utf-8", errors="replace")[:120000]
        return f"[Attachment: {name} — plain-text decode]\n{body}"
    return (
        f"[Attachment: {name} — type {mime or 'unknown'}, {len(raw)} bytes]\n"
        "Structured PDF/image extraction is unavailable on this server instance. "
        "Acknowledge the upload and ask the user to paste the key passage or try again when extraction is enabled."
    )


def run_general_llm(
    history: list[dict],
    text: str,
    session_id: str,
    reasoning_voice_coach: str | None = None,
    reasoning_attachment_context: str | None = None,
    client_context_snapshot: dict | None = None,
    thread_follow_up_anchor: str | None = None,
) -> tuple[str, float]:
    messages = vera.build_messages(history, text)
    messages = _inject_client_context_snapshot(messages, client_context_snapshot, text)
    messages = _inject_thread_follow_up_anchor(messages, thread_follow_up_anchor, text)
    messages = _inject_reasoning_voice_coach(messages, reasoning_voice_coach, text)
    messages = _inject_reasoning_attachment_context(messages, reasoning_attachment_context, text)
    messages = inject_recent_action_context(messages, session_id, text)

    t0 = perf_counter()
    reply, confidence = vera.generate(messages)
    t_llm = perf_counter() - t0
    print(f"[LLM] conf={confidence:.3f}")

    return reply, t_llm


def resolve_reply_if_not_general_llm(
    session_id: str,
    text: str,
    history: list[dict],
    filler_generation: int | None = None,
    client_context_snapshot: dict | None = None,
) -> tuple[str, float, dict | None] | None:
    """
    If routing would call run_general_llm, return None.
    Otherwise return the same (reply, t_llm, action_result) as process_user_input for action/followup paths.
    """
    pending = get_pending_action(session_id)
    if pending and pending.get("action_name") == "weather.current" and pending.get("missing_slot") == "location":
        action_result, t_llm = resolve_pending_weather_request(session_id, text, filler_generation=filler_generation)
        return action_result_reply(action_result) or WEATHER_LOCATION_INVALID_REPLY, t_llm, action_result
    if pending and pending.get("action_name") == "news.latest" and pending.get("missing_slot") == "breaking_intent":
        action_result, t_llm = resolve_pending_breaking_news_request(session_id, text, filler_generation=filler_generation)
        if action_result is not None:
            return action_result_reply(action_result) or EMPTY_REPLY_FALLBACK, t_llm, action_result
    if pending and pending.get("action_name") in {"finance.quote", "finance.context"}:
        action_result, t_llm = resolve_pending_finance_request(session_id, text, pending, filler_generation=filler_generation)
        return action_result_reply(action_result) or FINANCE_SUBJECT_INVALID_REPLY, t_llm, action_result
    if pending and pending.get("action_name") == "music.play_track" and pending.get("missing_slot") == "track_query":
        action_result, t_llm = resolve_pending_music_play_request(session_id, text)
        return action_result_reply(action_result) or EMPTY_REPLY_FALLBACK, t_llm, action_result
    if pending and pending.get("action_name") == "music.play_album" and pending.get("missing_slot") == "album_query":
        action_result, t_llm = resolve_pending_music_album_request(session_id, text)
        return action_result_reply(action_result) or EMPTY_REPLY_FALLBACK, t_llm, action_result
    if pending and pending.get("action_name") == "music.play_playlist" and pending.get("missing_slot") == "playlist_name":
        action_result, t_llm = resolve_pending_music_playlist_request(session_id, text)
        return action_result_reply(action_result) or EMPTY_REPLY_FALLBACK, t_llm, action_result

    followup_result, followup_t_llm = resolve_recent_action_followup(
        session_id,
        text,
        history,
        filler_generation=filler_generation,
    )
    if followup_result is not None:
        reply = action_result_reply(followup_result) or EMPTY_REPLY_FALLBACK
        return reply, followup_t_llm, followup_result

    checklist_action = is_checklist_action_request(text)
    if checklist_action:
        action_result = _handle_checklist_action(
            session_id, text, checklist_action, client_context_snapshot
        )
        return action_result_reply(action_result) or EMPTY_REPLY_FALLBACK, 0.0, action_result

    route = route_action_request(session_id, text)
    if route.get("is_action_request"):
        action_result, t_llm = execute_structured_action(session_id, text, route, filler_generation=filler_generation)
        if action_result is not None:
            reply = action_result_reply(action_result) or EMPTY_REPLY_FALLBACK
            return reply, t_llm, action_result

    return None


def process_user_input(
    session_id: str,
    text: str,
    history: list[dict],
    filler_generation: int | None = None,
    reasoning_voice_coach: str | None = None,
    reasoning_attachment_context: str | None = None,
    client_context_snapshot: dict | None = None,
    thread_follow_up_anchor: str | None = None,
) -> tuple[str, float, dict | None]:
    resolved = resolve_reply_if_not_general_llm(
        session_id,
        text,
        history,
        filler_generation=filler_generation,
        client_context_snapshot=client_context_snapshot,
    )
    if resolved is not None:
        return resolved
    reply, t_llm = run_general_llm(
        history,
        text,
        session_id,
        reasoning_voice_coach,
        reasoning_attachment_context,
        client_context_snapshot,
        thread_follow_up_anchor,
    )
    return reply, t_llm, None


def _sync_synthesize_segment(
    seg: str,
    session_id: str,
    date_str: str,
    tts_dir: Path,
    use_bmo_fish: bool,
    client: str,
) -> str:
    """Blocking TTS for one segment; returns relative URL /audio/..."""
    ext = ".mp3" if use_bmo_fish else ".wav"
    fname = f"{timestamp()}-{uuid.uuid4().hex[:10]}{ext}"
    path = tts_dir / fname

    if use_bmo_fish:
        try:
            generate_bmo_audio(seg, path)
        except Exception as e:
            print(f"[TTS][BMO][FISH] fallback to local SpeechT5: {e}")
            fname = f"{timestamp()}-{uuid.uuid4().hex[:10]}.wav"
            path = tts_dir / fname
            speak_to_file(seg, path)
    else:
        if (client or "vera").strip().lower() == "bmo" and not bmo_fish_configured():
            print(
                "[TTS][BMO] Fish not configured — set FISH_API_KEY + REFERENCE_ID "
                "for the same process that runs app.py (e.g. `.env` next to app.py + "
                "`pip install python-dotenv`), or export vars before starting uvicorn."
            )
        speak_to_file(seg, path)

    return f"/audio/{session_id}/{date_str}/{fname}"


def _segments_for_tts(reply: str) -> list[str]:
    if not reply or not str(reply).strip():
        reply = EMPTY_REPLY_FALLBACK
    if tts_sentence_chunks_enabled():
        segments = split_sentences_for_tts(reply)
        if not segments:
            segments = [reply.strip() or EMPTY_REPLY_FALLBACK]
    else:
        segments = [reply.strip() or EMPTY_REPLY_FALLBACK]
    return segments


def _cumulative_reply_display(parts: list[str]) -> str:
    """Join completed TTS segments for incremental assistant bubble text."""
    return " ".join(s.strip() for s in parts if s and str(s).strip()).strip()


async def iter_tts_chunk_ndjson_lines(session_id: str, reply: str, client: str) -> AsyncIterator[str]:
    """
    Yield one NDJSON line per synthesized chunk as soon as it's ready (streaming TTS).
    Each line: {"type":"chunk","index":i,"url":"/audio/..."}
    """
    if not reply or not str(reply).strip():
        reply = EMPTY_REPLY_FALLBACK
    tts_dir = user_tts_dir(session_id)
    use_bmo_fish = (client or "vera").strip().lower() == "bmo" and bmo_fish_configured()
    segments = _segments_for_tts(reply)
    date_str = today()
    cum_parts: list[str] = []
    for i, seg in enumerate(segments):
        async with tts_lock:
            rel = await asyncio.to_thread(
                _sync_synthesize_segment,
                seg,
                session_id,
                date_str,
                tts_dir,
                use_bmo_fish,
                client,
            )
        cum_parts.append(seg)
        reply_so_far = _cumulative_reply_display(cum_parts)
        line = json.dumps(
            {"type": "chunk", "index": i, "url": rel, "reply_so_far": reply_so_far},
            ensure_ascii=False,
        ) + "\n"
        yield line
        await asyncio.sleep(0)

async def iter_infer_tts_ndjson_stream(
    *,
    infer_t0: float,
    session_id: str,
    transcript: str,
    reply: str,
    client: str,
    action_result,
    t_pre_asr: float,
    t_asr_lock: float,
    t_asr_transcribe: float,
    t_asr_lock_end: float,
    t_llm_start: float,
    t_llm_end: float,
    t_llm_reported: float,
) -> AsyncIterator[str]:
    """NDJSON: meta → chunk lines → done (full infer latency)."""
    if not reply or not str(reply).strip():
        reply = EMPTY_REPLY_FALLBACK

    t_bridge = t_llm_start - t_asr_lock_end
    t_llm_wall = t_llm_end - t_llm_start
    segs = _segments_for_tts(reply)

    meta = {
        "type": "meta",
        "transcript": transcript,
        "reply": reply,
        "session_id": session_id,
        "client": client,
        "tts_segment_count": len(segs),
        "action_payload": action_result.get("ui_payload") if action_result else None,
        "action_type": action_result.get("action_type") if action_result else None,
    }
    yield json.dumps(meta, ensure_ascii=False) + "\n"
    await asyncio.sleep(0)

    t_tts_start = perf_counter()
    t_post_llm = t_tts_start - t_llm_end
    audio_urls: list[str] = []
    first_chunk_ts: float | None = None

    async for line in iter_tts_chunk_ndjson_lines(session_id, reply, client):
        if first_chunk_ts is None:
            first_chunk_ts = perf_counter() - t_tts_start
        yield line
        obj = json.loads(line.strip())
        if obj.get("type") == "chunk" and obj.get("url"):
            audio_urls.append(obj["url"])

    t_tts = perf_counter() - t_tts_start
    t_total = perf_counter() - infer_t0

    _print_infer_latency_breakdown(
        pre_asr=t_pre_asr,
        asr_lock=t_asr_lock,
        asr_transcribe=t_asr_transcribe,
        bridge=t_bridge,
        llm=t_llm_wall,
        post_llm=t_post_llm,
        tts=t_tts,
        total=t_total,
    )
    print(
        f"[LATENCY_DETAIL] process_user_input internal t_llm={t_llm_reported:.3f}s "
        f"(subset of LLM column when paths return partial timings)"
    )

    latency_payload = _infer_latency_json(
        pre_asr=t_pre_asr,
        asr_lock=t_asr_lock,
        asr_transcribe=t_asr_transcribe,
        bridge=t_bridge,
        llm=t_llm_wall,
        post_llm=t_post_llm,
        tts=t_tts,
        total=t_total,
        llm_internal_reported=t_llm_reported,
    )
    if first_chunk_ts is not None:
        latency_payload["tts_first_chunk_s"] = round(first_chunk_ts, 4)

    done = {
        "type": "done",
        "transcript": transcript,
        "reply": reply,
        "audio_url": audio_urls[0] if audio_urls else "",
        "audio_urls": audio_urls,
        "tts_segment_count": len(audio_urls),
        "latency": latency_payload,
    }
    yield json.dumps(done, ensure_ascii=False) + "\n"
    await asyncio.sleep(0)


async def iter_text_tts_ndjson_stream(
    *,
    t_start: float,
    session_id: str,
    user_text: str,
    reply: str,
    client: str,
    action_result,
    t_llm_end: float,
    t_llm_wall: float,
) -> AsyncIterator[str]:
    """NDJSON: meta → chunk lines → done (text path latency)."""
    if not reply or not str(reply).strip():
        reply = EMPTY_REPLY_FALLBACK

    segs = _segments_for_tts(reply)
    meta = {
        "type": "meta",
        "user_text": user_text,
        "reply": reply,
        "session_id": session_id,
        "client": client,
        "tts_segment_count": len(segs),
        "action_payload": action_result.get("ui_payload") if action_result else None,
        "action_type": action_result.get("action_type") if action_result else None,
    }
    yield json.dumps(meta, ensure_ascii=False) + "\n"
    await asyncio.sleep(0)

    t_tts_start = perf_counter()
    t_post_llm = t_tts_start - t_llm_end
    audio_urls: list[str] = []
    first_chunk_ts: float | None = None

    async for line in iter_tts_chunk_ndjson_lines(session_id, reply, client):
        if first_chunk_ts is None:
            first_chunk_ts = perf_counter() - t_tts_start
        yield line
        obj = json.loads(line.strip())
        if obj.get("type") == "chunk" and obj.get("url"):
            audio_urls.append(obj["url"])

    t_tts = perf_counter() - t_tts_start
    t_total = perf_counter() - t_start

    print(
        "[LATENCY][TEXT] "
        f"LLM={t_llm_wall:.3f}s TTS={t_tts:.3f}s TOTAL={t_total:.3f}s"
    )

    latency = {
        "total_s": round(t_total, 4),
        "llm_s": round(t_llm_wall, 4),
        "post_llm_s": round(t_post_llm, 4),
        "tts_s": round(t_tts, 4),
        "short_circuit": "text",
    }
    if first_chunk_ts is not None:
        latency["tts_first_chunk_s"] = round(first_chunk_ts, 4)

    done = {
        "type": "done",
        "reply": reply,
        "audio_url": audio_urls[0] if audio_urls else "",
        "audio_urls": audio_urls,
        "tts_segment_count": len(audio_urls),
        "latency": latency,
    }
    yield json.dumps(done, ensure_ascii=False) + "\n"
    await asyncio.sleep(0)


async def _pump_llm_segments_to_queue(
    messages: list[dict],
    segment_queue: asyncio.Queue,
    out_state: dict,
) -> None:
    """
    Consume the LLM token stream and push complete sentence segments onto segment_queue.
    Ends with None sentinel. LLM keeps running while TTS works in parallel (do not await TTS here).

    out_state keys set: reply_accum (str), t_llm_first_token_ts (float | None), t_llm_end (float | None).
    """
    buffer = ""
    out_state["reply_accum"] = ""
    out_state["t_llm_first_token_ts"] = None
    out_state["t_llm_end"] = None
    try:
        async for delta in vera.async_generate_stream(messages):
            if out_state["t_llm_first_token_ts"] is None:
                out_state["t_llm_first_token_ts"] = perf_counter()
            out_state["reply_accum"] += delta
            buffer += delta
            while True:
                popped, buffer = pop_first_complete_segment(buffer)
                if not popped:
                    break
                await segment_queue.put(popped)
        out_state["t_llm_end"] = perf_counter()
        if buffer.strip():
            await segment_queue.put(buffer.strip())
    finally:
        await segment_queue.put(None)


async def iter_infer_tts_ndjson_stream_llm_stream(
    *,
    infer_t0: float,
    session_id: str,
    transcript: str,
    client: str,
    t_pre_asr: float,
    t_asr_lock: float,
    t_asr_transcribe: float,
    t_asr_lock_end: float,
    t_llm_start: float,
    t_bridge: float,
    history: list[dict],
    messages_override: list[dict] | None = None,
    meta_action_type: str | None = None,
    meta_action_payload: dict | None = None,
    finalize_action_result: Callable[[str], dict] | None = None,
    reasoning_voice_coach: str | None = None,
    reasoning_attachment_context: str | None = None,
    client_context_snapshot: dict | None = None,
    thread_follow_up_anchor: str | None = None,
) -> AsyncIterator[str]:
    """
    NDJSON: meta (reply empty until done) → TTS chunk lines as each sentence is ready
    while the LLM streams; then done. Pipelines first-sentence TTS with later LLM tokens.
    """
    if messages_override is not None:
        messages = list(messages_override)
        messages = _inject_client_context_snapshot(messages, client_context_snapshot, transcript)
        messages = _inject_thread_follow_up_anchor(messages, thread_follow_up_anchor, transcript)
        messages = _inject_reasoning_voice_coach(messages, reasoning_voice_coach, transcript)
        messages = _inject_reasoning_attachment_context(messages, reasoning_attachment_context, transcript)
    else:
        messages = vera.build_messages(history, transcript)
        messages = _inject_client_context_snapshot(messages, client_context_snapshot, transcript)
        messages = _inject_thread_follow_up_anchor(messages, thread_follow_up_anchor, transcript)
        messages = _inject_reasoning_voice_coach(messages, reasoning_voice_coach, transcript)
        messages = _inject_reasoning_attachment_context(messages, reasoning_attachment_context, transcript)
        messages = inject_recent_action_context(messages, session_id, transcript)

    meta = {
        "type": "meta",
        "transcript": transcript,
        "reply": "",
        "session_id": session_id,
        "client": client,
        "tts_segment_count": 0,
        "action_payload": meta_action_payload,
        "action_type": meta_action_type,
        "llm_streaming": True,
    }
    yield json.dumps(meta, ensure_ascii=False) + "\n"
    await asyncio.sleep(0)

    tts_dir = user_tts_dir(session_id)
    use_bmo_fish = (client or "vera").strip().lower() == "bmo" and bmo_fish_configured()
    date_str = today()
    audio_urls: list[str] = []
    chunk_index = 0
    reply_so_far_parts: list[str] = []
    t_tts_start: float | None = None
    first_chunk_ts: float | None = None
    t_first_chunk_emitted: float | None = None
    t_first_tts_segment_done: float | None = None

    # Producer keeps pulling LLM tokens while TTS runs — do not await TTS inside async_generate_stream.
    segment_queue: asyncio.Queue = asyncio.Queue()
    llm_stream_state: dict = {}
    prod_task = asyncio.create_task(_pump_llm_segments_to_queue(messages, segment_queue, llm_stream_state))

    while True:
        popped = await segment_queue.get()
        if popped is None:
            break
        if t_tts_start is None:
            t_tts_start = perf_counter()
        async with tts_lock:
            rel = await asyncio.to_thread(
                _sync_synthesize_segment,
                popped,
                session_id,
                date_str,
                tts_dir,
                use_bmo_fish,
                client,
            )
        if t_first_tts_segment_done is None:
            t_first_tts_segment_done = perf_counter()
        if first_chunk_ts is None and t_tts_start is not None:
            first_chunk_ts = perf_counter() - t_tts_start
        audio_urls.append(rel)
        reply_so_far_parts.append(popped)
        reply_so_far = _cumulative_reply_display(reply_so_far_parts)
        line = (
            json.dumps(
                {"type": "chunk", "index": chunk_index, "url": rel, "reply_so_far": reply_so_far},
                ensure_ascii=False,
            )
            + "\n"
        )
        chunk_index += 1
        if t_first_chunk_emitted is None:
            t_first_chunk_emitted = perf_counter()
        yield line
        await asyncio.sleep(0)

    await prod_task

    reply_accum = llm_stream_state.get("reply_accum", "")
    t_llm_first_token_ts = llm_stream_state.get("t_llm_first_token_ts")
    t_llm_end = llm_stream_state.get("t_llm_end") or perf_counter()
    t_llm_wall = t_llm_end - t_llm_start
    t_llm_reported = t_llm_wall

    full_reply = reply_accum.strip() or EMPTY_REPLY_FALLBACK
    if not audio_urls and full_reply:
        if t_tts_start is None:
            t_tts_start = perf_counter()
        async with tts_lock:
            rel = await asyncio.to_thread(
                _sync_synthesize_segment,
                full_reply,
                session_id,
                date_str,
                tts_dir,
                use_bmo_fish,
                client,
            )
        if t_first_tts_segment_done is None:
            t_first_tts_segment_done = perf_counter()
        if first_chunk_ts is None and t_tts_start is not None:
            first_chunk_ts = perf_counter() - t_tts_start
        audio_urls.append(rel)
        if t_first_chunk_emitted is None:
            t_first_chunk_emitted = perf_counter()
        yield (
            json.dumps(
                {"type": "chunk", "index": 0, "url": rel, "reply_so_far": full_reply},
                ensure_ascii=False,
            )
            + "\n"
        )
        await asyncio.sleep(0)

    t_tts_wall = t_tts_start if t_tts_start is not None else t_llm_end
    t_tts = perf_counter() - t_tts_wall
    t_post_llm = max(0.0, (t_tts_start or t_llm_end) - t_llm_end)
    t_total = perf_counter() - infer_t0

    llm_first_token_s = (
        (t_llm_first_token_ts - t_llm_start) if t_llm_first_token_ts is not None else None
    )
    llm_first_sentence_ready_s = (
        (t_first_chunk_emitted - t_llm_start) if t_first_chunk_emitted is not None else None
    )

    first_tts_audio_ready_total_s = None
    first_tts_audio_ready_after_pre_asr_s = None
    first_tts_audio_ready_after_asr_end_s = None
    if t_first_tts_segment_done is not None:
        first_tts_audio_ready_total_s = t_first_tts_segment_done - infer_t0
        first_tts_audio_ready_after_pre_asr_s = t_first_tts_segment_done - infer_t0 - t_pre_asr
        first_tts_audio_ready_after_asr_end_s = t_first_tts_segment_done - t_asr_lock_end

    if finalize_action_result is not None:
        finalize_action_result(full_reply)

    history.append({"role": "user", "content": transcript})
    history.append({"role": "assistant", "content": full_reply})
    if len(history) > MAX_TURNS * 2:
        history[:] = history[-MAX_TURNS * 2 :]

    _print_infer_latency_breakdown(
        pre_asr=t_pre_asr,
        asr_lock=t_asr_lock,
        asr_transcribe=t_asr_transcribe,
        bridge=t_bridge,
        llm=t_llm_wall,
        post_llm=t_post_llm,
        tts=t_tts,
        total=t_total,
    )
    print(
        f"[LATENCY_DETAIL] stream LLM + sentence TTS t_llm={t_llm_reported:.3f}s "
        f"tts_segments={len(audio_urls)}"
    )
    if llm_first_token_s is not None:
        print(
            f"[LATENCY_DETAIL] LLM first token (TTFT from LLM phase start)={llm_first_token_s:.3f}s | "
            f"first sentence TTS + NDJSON chunk ready={llm_first_sentence_ready_s:.3f}s"
            if llm_first_sentence_ready_s is not None
            else f"[LATENCY_DETAIL] LLM first token (TTFT)={llm_first_token_s:.3f}s"
        )
    if first_tts_audio_ready_total_s is not None:
        print(
            "[LATENCY_DETAIL] first TTS segment file ready (server): "
            f"infer_start→{first_tts_audio_ready_total_s:.3f}s | "
            f"after_PreASR→{first_tts_audio_ready_after_pre_asr_s:.3f}s | "
            f"after_ASR_end→{first_tts_audio_ready_after_asr_end_s:.3f}s"
        )

    latency_payload = _infer_latency_json(
        pre_asr=t_pre_asr,
        asr_lock=t_asr_lock,
        asr_transcribe=t_asr_transcribe,
        bridge=t_bridge,
        llm=t_llm_wall,
        post_llm=t_post_llm,
        tts=t_tts,
        total=t_total,
        llm_internal_reported=t_llm_reported,
        llm_first_token_s=llm_first_token_s,
        llm_first_sentence_ready_s=llm_first_sentence_ready_s,
        first_tts_audio_ready_total_s=first_tts_audio_ready_total_s,
        first_tts_audio_ready_after_pre_asr_s=first_tts_audio_ready_after_pre_asr_s,
        first_tts_audio_ready_after_asr_end_s=first_tts_audio_ready_after_asr_end_s,
    )
    if first_chunk_ts is not None:
        latency_payload["tts_first_chunk_s"] = round(first_chunk_ts, 4)

    done = {
        "type": "done",
        "transcript": transcript,
        "reply": full_reply,
        "audio_url": audio_urls[0] if audio_urls else "",
        "audio_urls": audio_urls,
        "tts_segment_count": len(audio_urls),
        "latency": latency_payload,
    }
    yield json.dumps(done, ensure_ascii=False) + "\n"
    await asyncio.sleep(0)


async def iter_text_tts_ndjson_stream_llm_stream(
    *,
    t_start: float,
    t_llm_start: float,
    session_id: str,
    user_text: str,
    client: str,
    history: list[dict],
    messages_override: list[dict] | None = None,
    meta_action_type: str | None = None,
    meta_action_payload: dict | None = None,
    finalize_action_result: Callable[[str], dict] | None = None,
    reasoning_voice_coach: str | None = None,
    reasoning_attachment_context: str | None = None,
    client_context_snapshot: dict | None = None,
) -> AsyncIterator[str]:
    """Text path: stream LLM → sentence TTS chunks; meta has empty reply until done."""
    if messages_override is not None:
        messages = list(messages_override)
        messages = _inject_reasoning_voice_coach(messages, reasoning_voice_coach, user_text)
        messages = _inject_reasoning_attachment_context(messages, reasoning_attachment_context, user_text)
        messages = _inject_client_context_snapshot(messages, client_context_snapshot, user_text)
    else:
        messages = vera.build_messages(history, user_text)
        messages = _inject_reasoning_voice_coach(messages, reasoning_voice_coach, user_text)
        messages = _inject_reasoning_attachment_context(messages, reasoning_attachment_context, user_text)
        messages = _inject_client_context_snapshot(messages, client_context_snapshot, user_text)
        messages = inject_recent_action_context(messages, session_id, user_text)

    meta = {
        "type": "meta",
        "user_text": user_text,
        "reply": "",
        "session_id": session_id,
        "client": client,
        "tts_segment_count": 0,
        "action_payload": meta_action_payload,
        "action_type": meta_action_type,
        "llm_streaming": True,
    }
    yield json.dumps(meta, ensure_ascii=False) + "\n"
    await asyncio.sleep(0)

    tts_dir = user_tts_dir(session_id)
    use_bmo_fish = (client or "vera").strip().lower() == "bmo" and bmo_fish_configured()
    date_str = today()
    audio_urls: list[str] = []
    chunk_index = 0
    reply_so_far_parts: list[str] = []
    t_tts_start: float | None = None
    first_chunk_ts: float | None = None
    t_first_chunk_emitted: float | None = None
    t_first_tts_segment_done: float | None = None

    segment_queue: asyncio.Queue = asyncio.Queue()
    llm_stream_state: dict = {}
    prod_task = asyncio.create_task(_pump_llm_segments_to_queue(messages, segment_queue, llm_stream_state))

    while True:
        popped = await segment_queue.get()
        if popped is None:
            break
        if t_tts_start is None:
            t_tts_start = perf_counter()
        async with tts_lock:
            rel = await asyncio.to_thread(
                _sync_synthesize_segment,
                popped,
                session_id,
                date_str,
                tts_dir,
                use_bmo_fish,
                client,
            )
        if t_first_tts_segment_done is None:
            t_first_tts_segment_done = perf_counter()
        if first_chunk_ts is None and t_tts_start is not None:
            first_chunk_ts = perf_counter() - t_tts_start
        audio_urls.append(rel)
        reply_so_far_parts.append(popped)
        reply_so_far = _cumulative_reply_display(reply_so_far_parts)
        if t_first_chunk_emitted is None:
            t_first_chunk_emitted = perf_counter()
        yield (
            json.dumps(
                {"type": "chunk", "index": chunk_index, "url": rel, "reply_so_far": reply_so_far},
                ensure_ascii=False,
            )
            + "\n"
        )
        chunk_index += 1
        await asyncio.sleep(0)

    await prod_task

    reply_accum = llm_stream_state.get("reply_accum", "")
    t_llm_first_token_ts = llm_stream_state.get("t_llm_first_token_ts")
    t_llm_end = llm_stream_state.get("t_llm_end") or perf_counter()
    t_llm_wall = t_llm_end - t_llm_start

    full_reply = reply_accum.strip() or EMPTY_REPLY_FALLBACK
    if not audio_urls and full_reply:
        if t_tts_start is None:
            t_tts_start = perf_counter()
        async with tts_lock:
            rel = await asyncio.to_thread(
                _sync_synthesize_segment,
                full_reply,
                session_id,
                date_str,
                tts_dir,
                use_bmo_fish,
                client,
            )
        if t_first_tts_segment_done is None:
            t_first_tts_segment_done = perf_counter()
        if first_chunk_ts is None and t_tts_start is not None:
            first_chunk_ts = perf_counter() - t_tts_start
        audio_urls.append(rel)
        if t_first_chunk_emitted is None:
            t_first_chunk_emitted = perf_counter()
        yield (
            json.dumps(
                {"type": "chunk", "index": 0, "url": rel, "reply_so_far": full_reply},
                ensure_ascii=False,
            )
            + "\n"
        )
        await asyncio.sleep(0)

    t_tts_wall = t_tts_start if t_tts_start is not None else t_llm_end
    t_tts = perf_counter() - t_tts_wall
    t_post_llm = max(0.0, (t_tts_start or t_llm_end) - t_llm_end)
    t_total = perf_counter() - t_start

    llm_first_token_s = (
        (t_llm_first_token_ts - t_llm_start) if t_llm_first_token_ts is not None else None
    )
    llm_first_sentence_ready_s = (
        (t_first_chunk_emitted - t_llm_start) if t_first_chunk_emitted is not None else None
    )

    first_tts_audio_ready_total_s = None
    if t_first_tts_segment_done is not None:
        first_tts_audio_ready_total_s = t_first_tts_segment_done - t_start

    if finalize_action_result is not None:
        finalize_action_result(full_reply)

    history.append({"role": "user", "content": user_text})
    history.append({"role": "assistant", "content": full_reply})
    if len(history) > MAX_TURNS * 2:
        history[:] = history[-MAX_TURNS * 2 :]

    print(
        "[LATENCY][TEXT][stream_llm] "
        f"LLM={t_llm_wall:.3f}s TTS={t_tts:.3f}s TOTAL={t_total:.3f}s segments={len(audio_urls)}"
    )
    if llm_first_token_s is not None:
        if llm_first_sentence_ready_s is not None:
            print(
                f"[LATENCY_DETAIL][TEXT] LLM first token (TTFT)={llm_first_token_s:.3f}s | "
                f"first sentence TTS + NDJSON chunk ready={llm_first_sentence_ready_s:.3f}s"
            )
        else:
            print(f"[LATENCY_DETAIL][TEXT] LLM first token (TTFT)={llm_first_token_s:.3f}s")
    if first_tts_audio_ready_total_s is not None:
        print(
            "[LATENCY_DETAIL][TEXT] first TTS segment file ready (server): "
            f"text_start→{first_tts_audio_ready_total_s:.3f}s"
        )

    latency = {
        "total_s": round(t_total, 4),
        "llm_s": round(t_llm_wall, 4),
        "post_llm_s": round(t_post_llm, 4),
        "tts_s": round(t_tts, 4),
        "short_circuit": "text",
    }
    if first_chunk_ts is not None:
        latency["tts_first_chunk_s"] = round(first_chunk_ts, 4)
    if llm_first_token_s is not None:
        latency["llm_first_token_s"] = round(llm_first_token_s, 4)
    if llm_first_sentence_ready_s is not None:
        latency["llm_first_sentence_ready_s"] = round(llm_first_sentence_ready_s, 4)
    if first_tts_audio_ready_total_s is not None:
        latency["first_tts_audio_ready_total_s"] = round(first_tts_audio_ready_total_s, 4)

    done = {
        "type": "done",
        "reply": full_reply,
        "audio_url": audio_urls[0] if audio_urls else "",
        "audio_urls": audio_urls,
        "tts_segment_count": len(audio_urls),
        "latency": latency,
    }
    yield json.dumps(done, ensure_ascii=False) + "\n"
    await asyncio.sleep(0)


async def synthesize_reply_audio(session_id: str, reply: str, client: str = "vera") -> tuple[str, list[str]]:
    """
    Returns (reply_text, list of /audio/... paths). Multiple paths when sentence chunking is on.
    """
    tts_dir = user_tts_dir(session_id)
    use_bmo_fish = (client or "vera").strip().lower() == "bmo" and bmo_fish_configured()

    if not reply or not str(reply).strip():
        reply = EMPTY_REPLY_FALLBACK

    segments = _segments_for_tts(reply)
    urls: list[str] = []
    date_str = today()

    for seg in segments:
        async with tts_lock:
            rel = await asyncio.to_thread(
                _sync_synthesize_segment,
                seg,
                session_id,
                date_str,
                tts_dir,
                use_bmo_fish,
                client,
            )
        urls.append(rel)

    if tts_sentence_chunks_enabled():
        preview = (reply[:120] + "…") if len(reply) > 120 else reply
        print(f"[TTS] sentence chunking: segments={len(urls)} preview={preview!r}")
        if len(urls) == 1:
            print(
                "[TTS] hint: only 1 segment — very long single line with no .?! or blank lines; "
                "or chunking disabled (VERA_TTS_SENTENCE_CHUNKS=0)."
            )

    return reply, urls

# =========================
# INFERENCE
# =========================
@app.post("/command")
async def command(
    session_id: str = Form(...),
    action: str = Form(...)
):
    raise HTTPException(400, "Unknown command")

def _infer_latency_json(
    *,
    pre_asr: float,
    asr_lock: float,
    asr_transcribe: float,
    total: float,
    bridge: float | None = None,
    llm: float | None = None,
    post_llm: float | None = None,
    tts: float | None = None,
    llm_internal_reported: float | None = None,
    short_circuit: str | None = None,
    llm_first_token_s: float | None = None,
    llm_first_sentence_ready_s: float | None = None,
    first_tts_audio_ready_total_s: float | None = None,
    first_tts_audio_ready_after_pre_asr_s: float | None = None,
    first_tts_audio_ready_after_asr_end_s: float | None = None,
) -> dict:
    """Structured timings for `/infer` JSON + browser console (seconds)."""
    out: dict = {
        "pre_asr_s": round(pre_asr, 4),
        "asr_lock_s": round(asr_lock, 4),
        "asr_transcribe_s": round(asr_transcribe, 4),
        "total_s": round(total, 4),
    }
    if short_circuit:
        out["short_circuit"] = short_circuit
    if bridge is not None:
        out["bridge_s"] = round(bridge, 4)
    if llm is not None:
        out["llm_s"] = round(llm, 4)
    if post_llm is not None:
        out["post_llm_s"] = round(post_llm, 4)
    if tts is not None:
        out["tts_s"] = round(tts, 4)
    if llm_internal_reported is not None:
        out["llm_internal_reported_s"] = round(llm_internal_reported, 4)
    if llm_first_token_s is not None:
        out["llm_first_token_s"] = round(llm_first_token_s, 4)
    if llm_first_sentence_ready_s is not None:
        out["llm_first_sentence_ready_s"] = round(llm_first_sentence_ready_s, 4)
    if first_tts_audio_ready_total_s is not None:
        out["first_tts_audio_ready_total_s"] = round(first_tts_audio_ready_total_s, 4)
    if first_tts_audio_ready_after_pre_asr_s is not None:
        out["first_tts_audio_ready_after_pre_asr_s"] = round(
            first_tts_audio_ready_after_pre_asr_s, 4
        )
    if first_tts_audio_ready_after_asr_end_s is not None:
        out["first_tts_audio_ready_after_asr_end_s"] = round(
            first_tts_audio_ready_after_asr_end_s, 4
        )
    if (
        bridge is not None
        and llm is not None
        and post_llm is not None
        and tts is not None
    ):
        summed = pre_asr + asr_lock + bridge + llm + post_llm + tts
        out["sum_segments_s"] = round(summed, 4)
        out["drift_s"] = round(total - summed, 4)
    return out


def _infer_latency_early(infer_t0: float, reason: str) -> dict:
    """Before ASR or no ASR split (e.g. tiny audio, audio gate)."""
    return {
        "short_circuit": reason,
        "total_s": round(perf_counter() - infer_t0, 4),
    }


def _print_infer_latency_breakdown(
    *,
    pre_asr: float,
    asr_lock: float,
    asr_transcribe: float,
    bridge: float,
    llm: float,
    post_llm: float,
    tts: float,
    total: float,
) -> None:
    """Sequential phases should sum to ~TOTAL; drift is unaccounted overhead / timer granularity."""
    summed = pre_asr + asr_lock + bridge + llm + post_llm + tts
    drift = total - summed
    print(
        "[LATENCY] "
        f"PreASR={pre_asr:.3f}s | ASR={asr_lock:.3f}s | Bridge={bridge:.3f}s | "
        f"LLM={llm:.3f}s | PostLLM={post_llm:.3f}s | TTS={tts:.3f}s | "
        f"TOTAL={total:.3f}s | Σ={summed:.3f}s Δ={drift:+.4f}s"
    )
    print(
        f"[LATENCY_DETAIL] ASR transcribe_long only={asr_transcribe:.3f}s "
        f"(rest of ASR lock = gate/mute/prints inside lock)"
    )


@app.post("/infer")
async def infer(
    audio: Optional[UploadFile] = File(None),
    context_file: Optional[UploadFile] = File(None),
    session_id: str = Form(...),
    mode: str = Form("continuous"),
    client: str = Form("vera"),
    interrupt_debug: Optional[str] = Form(None),
    stream_tts: str = Form("0"),
    context_snapshot: Optional[str] = Form(None),
    transcript: Optional[str] = Form(None),
    use_browser_asr: str = Form("0"),
    transcribe_only: str = Form("0"),
    reasoning_voice_coach: Optional[str] = Form(None),
    thread_follow_up_anchor: Optional[str] = Form(None),
):
    infer_t0 = perf_counter()
    want_stream_tts = str(stream_tts or "").strip().lower() in ("1", "true", "yes", "on")

    is_interrupt = (mode or "").strip().lower() == "interrupt"
    infer_mode = (mode or "").strip().lower()

    session_id = safe_id(session_id)
    cleanup_sessions()

    if session_id not in user_last_seen and len(user_last_seen) >= MAX_ACTIVE_USERS:
        raise HTTPException(429, "Server at capacity")

    user_last_seen[session_id] = time()
    total_sessions_seen.add(session_id)

    audio_bytes = b""
    if audio is not None:
        audio_bytes = await audio.read()

    use_browser = str(use_browser_asr or "").strip().lower() in ("1", "true", "yes", "on")
    client_transcript = (transcript or "").strip() if transcript else ""
    browser_transcript = use_browser and bool(client_transcript)

    if browser_transcript:
        transcript = client_transcript
        t_pre_asr = perf_counter() - infer_t0
        t_asr_transcribe = 0.0
        t_asr_lock_start = infer_t0
        t_asr_lock = 0.0
        t_asr_lock_end = perf_counter()
        print(
            f"[ASR] browser_client mode={infer_mode} session={session_id} text=\"{transcript}\""
        )
        if is_interrupt and interrupt_debug:
            try:
                dbg = json.loads(interrupt_debug)
                print(f"[INTERRUPT][CLIENT] {json.dumps(dbg, ensure_ascii=False)}")
            except Exception:
                print(f"[INTERRUPT][CLIENT] invalid_json len={len(interrupt_debug)}")

        if (
            infer_mode in ("continuous", "interrupt")
            and transcript
            and is_mute_voice_command(transcript)
        ):
            print(
                f"[INTENT] mute_voice_command mode={infer_mode} session={session_id} "
                f"text={transcript!r} conf=n/a_browser"
            )
            t_short = perf_counter() - infer_t0
            return {
                "client_action": "mute_input",
                "transcript": transcript,
                "latency": _infer_latency_json(
                    pre_asr=t_pre_asr,
                    asr_lock=t_asr_lock,
                    asr_transcribe=t_asr_transcribe,
                    total=t_short,
                    short_circuit="mute",
                ),
            }

        if not transcript:
            if is_interrupt:
                print("[INTERRUPT] skip: empty transcript (browser)")
            return {
                "skip": True,
                "latency": _infer_latency_early(infer_t0, "empty_transcript"),
            }

    elif len(audio_bytes) < MIN_AUDIO_BYTES:
        if is_interrupt:
            print(
                f"[INTERRUPT] skip: bytes={len(audio_bytes)} "
                f"(<{MIN_AUDIO_BYTES}) session={session_id}"
            )
        return {"skip": True, "latency": _infer_latency_early(infer_t0, "bytes_too_small")}

    else:
        try:
            seg = AudioSegment.from_file(io.BytesIO(audio_bytes))
        except Exception:
            raise HTTPException(400, "Invalid audio format")

        seg = seg.set_channels(1).set_frame_rate(TARGET_SR)

        samples = np.array(seg.get_array_of_samples(), dtype=np.float32)
        if seg.sample_width == 2:          # int16
            samples /= 32768.0
        elif seg.sample_width == 4:        # int32
            samples /= 2147483648.0
        # robust normalization (always correct)
        raw = samples.copy()

        raw_rms = np.sqrt(np.mean(raw ** 2))
        zcr = zero_crossing_rate(raw)
        voiced_sec = voiced_duration(raw, TARGET_SR, thresh=0.02)
        spec_ratio = spectral_ratio(raw, TARGET_SR)
        peak_raw = float(np.max(np.abs(raw))) if len(raw) else 0.0
        crest = peak_raw / (raw_rms + 1e-8)
        dur_s = len(raw) / float(TARGET_SR)

        if is_interrupt:
            if interrupt_debug:
                try:
                    dbg = json.loads(interrupt_debug)
                    print(f"[INTERRUPT][CLIENT] {json.dumps(dbg, ensure_ascii=False)}")
                except Exception:
                    print(f"[INTERRUPT][CLIENT] invalid_json len={len(interrupt_debug)}")
            print(
                f"[INTERRUPT][AUDIO] session={session_id} bytes={len(audio_bytes)} "
                f"dur_s={dur_s:.3f} rms={raw_rms:.4f} zcr={zcr:.3f} "
                f"voiced={voiced_sec:.3f}s spec={spec_ratio:.2f} crest={crest:.1f} "
                f"gate: min_rms={MIN_AUDIO_RMS} zcr_range=[{ZCR_MIN},{ZCR_MAX}] "
                f"min_voiced={MIN_VOICED_SECONDS}s"
            )
        else:
            print(
                f"[AUDIO] rms={raw_rms:.4f} "
                f"zcr={zcr:.3f} "
                f"voiced={voiced_sec:.3f}s "
                f"spec={spec_ratio:.2f}"
            )

        if (
            raw_rms < MIN_AUDIO_RMS or
            voiced_sec < MIN_VOICED_SECONDS
        ):
            if is_interrupt:
                print(
                    "[INTERRUPT] dropped: audio_gate "
                    f"(rms_ok={raw_rms >= MIN_AUDIO_RMS} "
                    f"zcr_in_band={ZCR_MIN <= zcr <= ZCR_MAX} (not gated) "
                    f"voiced_ok={voiced_sec >= MIN_VOICED_SECONDS})"
                )
            else:
                print("[AUDIO] Dropped non-headset / noise")
            return {"skip": True, "latency": _infer_latency_early(infer_t0, "audio_gate")}

        # remove DC offset
        samples -= np.mean(samples)

        # normalize AFTER gating
        peak = np.max(np.abs(samples))
        if peak > 0:
            samples /= peak

        # =========================
        # ASR
        # =========================

        t_asr_lock_start = perf_counter()
        t_pre_asr = t_asr_lock_start - infer_t0

        async with asr_lock:
            t_tr0 = perf_counter()
            transcript, confidence = transcribe_long(samples)
            t_asr_transcribe = perf_counter() - t_tr0

            # Mute intent first: bypass ASR confidence gate and all downstream "thinking".
            if (
                infer_mode in ("continuous", "interrupt")
                and transcript
                and is_mute_voice_command(transcript)
            ):
                print(
                    f"[INTENT] mute_voice_command mode={infer_mode} session={session_id} "
                    f"text={transcript!r} conf={confidence:.3f}"
                )
                t_asr_lock_end = perf_counter()
                t_asr_lock = t_asr_lock_end - t_asr_lock_start
                print(
                    "[LATENCY] short_circuit=mute "
                    f"PreASR={t_pre_asr:.3f}s | ASR={t_asr_lock:.3f}s "
                    f"(transcribe={t_asr_transcribe:.3f}s) | "
                    f"TOTAL={perf_counter() - infer_t0:.3f}s"
                )
                t_short = perf_counter() - infer_t0
                return {
                    "client_action": "mute_input",
                    "transcript": transcript,
                    "latency": _infer_latency_json(
                        pre_asr=t_pre_asr,
                        asr_lock=t_asr_lock,
                        asr_transcribe=t_asr_transcribe,
                        total=t_short,
                        short_circuit="mute",
                    ),
                }

            print(f"[ASR] conf={confidence:.3f} text=\"{transcript}\"")
            if is_interrupt:
                print(
                    f"[INTERRUPT][ASR] session={session_id} conf={confidence:.3f} "
                    f"text={transcript!r}"
                )

            if confidence < -0.5: #(TUNER)
                if is_interrupt:
                    print("[INTERRUPT] skip: low ASR confidence")
                else:
                    print("[ASR] Dropped low-confidence transcription")
                t_asr_lock_end = perf_counter()
                t_asr_lock = t_asr_lock_end - t_asr_lock_start
                print(
                    "[LATENCY] short_circuit=asr_confidence "
                    f"PreASR={t_pre_asr:.3f}s | ASR={t_asr_lock:.3f}s "
                    f"(transcribe={t_asr_transcribe:.3f}s) | "
                    f"TOTAL={perf_counter() - infer_t0:.3f}s"
                )
                t_short = perf_counter() - infer_t0
                return {
                    "skip": True,
                    "latency": _infer_latency_json(
                        pre_asr=t_pre_asr,
                        asr_lock=t_asr_lock,
                        asr_transcribe=t_asr_transcribe,
                        total=t_short,
                        short_circuit="asr_confidence",
                    ),
                }

        t_asr_lock_end = perf_counter()
        t_asr_lock = t_asr_lock_end - t_asr_lock_start

        if not transcript:
            if is_interrupt:
                print("[INTERRUPT] skip: empty transcript")
            print(
                "[LATENCY] short_circuit=empty_transcript "
                f"PreASR={t_pre_asr:.3f}s | ASR={t_asr_lock:.3f}s "
                f"(transcribe={t_asr_transcribe:.3f}s) | "
                f"TOTAL={perf_counter() - infer_t0:.3f}s"
            )
            t_short = perf_counter() - infer_t0
            return {
                "skip": True,
                "latency": _infer_latency_json(
                    pre_asr=t_pre_asr,
                    asr_lock=t_asr_lock,
                    asr_transcribe=t_asr_transcribe,
                    total=t_short,
                    short_circuit="empty_transcript",
                ),
            }

        print(f"[ASR] \"{transcript}\"")

    want_transcribe_preflight = str(transcribe_only or "").strip().lower() in ("1", "true", "yes", "on")
    if want_transcribe_preflight and not is_interrupt:
        t_short = perf_counter() - infer_t0
        return {
            "transcript": transcript,
            "preflight_only": True,
            "latency": _infer_latency_json(
                pre_asr=t_pre_asr,
                asr_lock=t_asr_lock,
                asr_transcribe=t_asr_transcribe,
                total=t_short,
                short_circuit="transcribe_only",
            ),
        }

    # =========================
    # COMMAND HANDLING
    # =========================

    history = user_histories[session_id]
    t_llm_start = perf_counter()
    t_bridge = t_llm_start - t_asr_lock_end
    coach_imp = (reasoning_voice_coach or "").strip() or None
    coach_reply = _normalize_reasoning_voice_reply(coach_imp)
    anchor_imp = (thread_follow_up_anchor or "").strip() or None
    client_context = _normalize_client_context_snapshot(context_snapshot)
    if client_context:
        latest_client_context_snapshot[session_id] = client_context
    else:
        client_context = latest_client_context_snapshot.get(session_id)
    anonymous_reply = _anonymous_user_fastpath_reply(transcript)
    snapshot_reply = _snapshot_fastpath_reply(transcript, client_context)
    work_mode_intent = _work_mode_toggle_intent(transcript, client, client_context)
    checklist_action_name = is_checklist_action_request(transcript)
    if checklist_action_name:
        # Checklist edit commands should execute immediately in work mode, never be replaced by reasoning coach voice.
        coach_reply = None
    attachment_ctx_imp: str | None = None
    if context_file is not None:
        try:
            context_bytes = await context_file.read()
            if context_bytes:
                if len(context_bytes) > WORK_MODE_UPLOAD_MAX_BYTES:
                    raise HTTPException(413, "File too large (max 25MB)")
                fname = context_file.filename or "upload"
                ctype = context_file.content_type or ""
                if reasoning_ai is not None:
                    attachment_ctx_imp = await asyncio.to_thread(
                        reasoning_ai.extract_attachment_context,
                        fname,
                        ctype,
                        context_bytes,
                    )
                else:
                    attachment_ctx_imp = _fallback_infer_attachment_context(fname, ctype, context_bytes)
        except HTTPException:
            raise
        except Exception as e:
            raise HTTPException(400, f"Attachment processing failed: {e}") from e

    if work_mode_intent:
        action_name, reply = _work_mode_toggle_reply(work_mode_intent, client_context)
        t_tts_start = perf_counter()
        reply, audio_urls = await synthesize_reply_audio(session_id, reply, client=client)
        t_tts = perf_counter() - t_tts_start
        t_total = perf_counter() - infer_t0
        return {
            "transcript": transcript,
            "reply": reply,
            "audio_url": audio_urls[0] if audio_urls else "",
            "audio_urls": audio_urls,
            "tts_segment_count": len(audio_urls),
            "client_action": action_name,
            "latency": _infer_latency_json(
                pre_asr=t_pre_asr,
                asr_lock=t_asr_lock,
                asr_transcribe=t_asr_transcribe,
                bridge=max(0.0, t_tts_start - t_asr_lock_end),
                llm=0.0,
                post_llm=0.0,
                tts=t_tts,
                total=t_total,
                short_circuit="work_mode_toggle",
            ),
        }

    if want_stream_tts:
        async def ndjson_infer():
            # First bytes to the client: ASR only — no routing / LLM / TTS yet.
            yield (
                json.dumps({"type": "asr", "transcript": transcript}, ensure_ascii=False) + "\n"
            ).encode("utf-8")

            if anonymous_reply:
                t_llm_end = perf_counter()
                history.append({"role": "user", "content": transcript})
                history.append({"role": "assistant", "content": anonymous_reply})
                if len(history) > MAX_TURNS * 2:
                    history[:] = history[-MAX_TURNS * 2 :]
                async for line in iter_infer_tts_ndjson_stream(
                    infer_t0=infer_t0,
                    session_id=session_id,
                    transcript=transcript,
                    reply=anonymous_reply,
                    client=client,
                    action_result=None,
                    t_pre_asr=t_pre_asr,
                    t_asr_lock=t_asr_lock,
                    t_asr_transcribe=t_asr_transcribe,
                    t_asr_lock_end=t_asr_lock_end,
                    t_llm_start=t_llm_start,
                    t_llm_end=t_llm_end,
                    t_llm_reported=0.0,
                ):
                    yield line.encode("utf-8")
                return

            if coach_reply:
                t_llm_end = perf_counter()
                history.append({"role": "user", "content": transcript})
                history.append({"role": "assistant", "content": coach_reply})
                if len(history) > MAX_TURNS * 2:
                    history[:] = history[-MAX_TURNS * 2 :]
                async for line in iter_infer_tts_ndjson_stream(
                    infer_t0=infer_t0,
                    session_id=session_id,
                    transcript=transcript,
                    reply=coach_reply,
                    client=client,
                    action_result=None,
                    t_pre_asr=t_pre_asr,
                    t_asr_lock=t_asr_lock,
                    t_asr_transcribe=t_asr_transcribe,
                    t_asr_lock_end=t_asr_lock_end,
                    t_llm_start=t_llm_start,
                    t_llm_end=t_llm_end,
                    t_llm_reported=0.0,
                ):
                    yield line.encode("utf-8")
                return

            if snapshot_reply:
                t_llm_end = perf_counter()
                history.append({"role": "user", "content": transcript})
                history.append({"role": "assistant", "content": snapshot_reply})
                if len(history) > MAX_TURNS * 2:
                    history[:] = history[-MAX_TURNS * 2 :]
                async for line in iter_infer_tts_ndjson_stream(
                    infer_t0=infer_t0,
                    session_id=session_id,
                    transcript=transcript,
                    reply=snapshot_reply,
                    client=client,
                    action_result=None,
                    t_pre_asr=t_pre_asr,
                    t_asr_lock=t_asr_lock,
                    t_asr_transcribe=t_asr_transcribe,
                    t_asr_lock_end=t_asr_lock_end,
                    t_llm_start=t_llm_start,
                    t_llm_end=t_llm_end,
                    t_llm_reported=0.0,
                ):
                    yield line.encode("utf-8")
                return

            prepared_stream = try_prepare_streaming_action_messages(session_id, transcript, history)

            if prepared_stream is not None:
                ps = prepared_stream
                async for line in iter_infer_tts_ndjson_stream_llm_stream(
                    infer_t0=infer_t0,
                    session_id=session_id,
                    transcript=transcript,
                    client=client,
                    t_pre_asr=t_pre_asr,
                    t_asr_lock=t_asr_lock,
                    t_asr_transcribe=t_asr_transcribe,
                    t_asr_lock_end=t_asr_lock_end,
                    t_llm_start=t_llm_start,
                    t_bridge=t_bridge,
                    history=history,
                    messages_override=ps.messages,
                    meta_action_type=ps.meta_action_type,
                    meta_action_payload=ps.meta_action_payload,
                    finalize_action_result=ps.finalize,
                    reasoning_voice_coach=coach_imp,
                    reasoning_attachment_context=attachment_ctx_imp,
                    client_context_snapshot=client_context,
                    thread_follow_up_anchor=anchor_imp,
                ):
                    yield line.encode("utf-8")
                return

            resolved = resolve_reply_if_not_general_llm(
                session_id,
                transcript,
                history,
                client_context_snapshot=client_context,
            )

            if resolved is None:
                async for line in iter_infer_tts_ndjson_stream_llm_stream(
                    infer_t0=infer_t0,
                    session_id=session_id,
                    transcript=transcript,
                    client=client,
                    t_pre_asr=t_pre_asr,
                    t_asr_lock=t_asr_lock,
                    t_asr_transcribe=t_asr_transcribe,
                    t_asr_lock_end=t_asr_lock_end,
                    t_llm_start=t_llm_start,
                    t_bridge=t_bridge,
                    history=history,
                    reasoning_voice_coach=coach_imp,
                    reasoning_attachment_context=attachment_ctx_imp,
                    client_context_snapshot=client_context,
                    thread_follow_up_anchor=anchor_imp,
                ):
                    yield line.encode("utf-8")
                return

            reply, t_llm_reported, action_result = resolved
            t_llm_end = perf_counter()

            history.append({"role": "user", "content": transcript})
            history.append({"role": "assistant", "content": reply})

            if len(history) > MAX_TURNS * 2:
                history[:] = history[-MAX_TURNS * 2 :]

            async for line in iter_infer_tts_ndjson_stream(
                infer_t0=infer_t0,
                session_id=session_id,
                transcript=transcript,
                reply=reply,
                client=client,
                action_result=action_result,
                t_pre_asr=t_pre_asr,
                t_asr_lock=t_asr_lock,
                t_asr_transcribe=t_asr_transcribe,
                t_asr_lock_end=t_asr_lock_end,
                t_llm_start=t_llm_start,
                t_llm_end=t_llm_end,
                t_llm_reported=t_llm_reported,
            ):
                yield line.encode("utf-8")

        return StreamingResponse(
            ndjson_infer(),
            media_type="application/x-ndjson",
            headers=_ndjson_stream_headers(),
        )

    if anonymous_reply:
        reply, t_llm_reported, action_result = anonymous_reply, 0.0, None
    elif coach_reply:
        reply, t_llm_reported, action_result = coach_reply, 0.0, None
    elif snapshot_reply:
        reply, t_llm_reported, action_result = snapshot_reply, 0.0, None
    else:
        resolved = resolve_reply_if_not_general_llm(
            session_id,
            transcript,
            history,
            client_context_snapshot=client_context,
        )
        if resolved is not None:
            reply, t_llm_reported, action_result = resolved
        else:
            reply, t_llm_reported, action_result = process_user_input(
                session_id,
                transcript,
                history,
                reasoning_voice_coach=coach_imp,
                reasoning_attachment_context=attachment_ctx_imp,
                client_context_snapshot=client_context,
                thread_follow_up_anchor=anchor_imp,
            )
    t_llm_end = perf_counter()
    t_llm_wall = t_llm_end - t_llm_start

    history.append({"role": "user", "content": transcript})
    history.append({"role": "assistant", "content": reply})

    if len(history) > MAX_TURNS * 2:
        history[:] = history[-MAX_TURNS * 2:]

    t_tts_start = perf_counter()
    t_post_llm = t_tts_start - t_llm_end
    reply, audio_urls = await synthesize_reply_audio(session_id, reply, client=client)
    audio_url = audio_urls[0] if audio_urls else ""
    t_tts = perf_counter() - t_tts_start
    t_total = perf_counter() - infer_t0

    _print_infer_latency_breakdown(
        pre_asr=t_pre_asr,
        asr_lock=t_asr_lock,
        asr_transcribe=t_asr_transcribe,
        bridge=t_bridge,
        llm=t_llm_wall,
        post_llm=t_post_llm,
        tts=t_tts,
        total=t_total,
    )
    print(
        f"[LATENCY_DETAIL] process_user_input internal t_llm={t_llm_reported:.3f}s "
        f"(subset of LLM column when paths return partial timings)"
    )

    latency_payload = _infer_latency_json(
        pre_asr=t_pre_asr,
        asr_lock=t_asr_lock,
        asr_transcribe=t_asr_transcribe,
        bridge=t_bridge,
        llm=t_llm_wall,
        post_llm=t_post_llm,
        tts=t_tts,
        total=t_total,
        llm_internal_reported=t_llm_reported,
    )

    return {
        "transcript": transcript,
        "reply": reply,
        "audio_url": audio_url,
        "audio_urls": audio_urls,
        "tts_segment_count": len(audio_urls),
        "action_payload": action_result.get("ui_payload") if action_result else None,
        "action_type": action_result.get("action_type") if action_result else None,
        "latency": latency_payload,
    }

# =========================
# AUDIO SERVING
# =========================

@app.get("/audio/{session_id}/{date}/{filename}")
def get_audio(session_id: str, date: str, filename: str):
    path = Path("tts_outputs") / safe_id(session_id) / date / filename
    if not path.exists():
        raise HTTPException(404)
    suffix = path.suffix.lower()
    media_type = "audio/mpeg" if suffix == ".mp3" else "audio/wav"
    return FileResponse(path, media_type=media_type)

# =========================
# HEALTH & METRICS
# =========================


class _QuietPollAccessLogFilter(logging.Filter):
    """Hide high-frequency client poll lines from uvicorn access logs."""

    _SUBSTR = ("GET /status ",)

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            msg = record.getMessage()
        except Exception:
            return True
        return not any(s in msg for s in self._SUBSTR)


async def load_model():
    global vera, SERVER_STATE, reasoning_ai, reasoning_deep_ai
    # await asyncio.sleep(3)
    try:
        print("Loading model...")
        vera = VeraAI(MODEL_PATH)
        reasoning_ai = ReasoningAI()
        reasoning_deep_ai = ReasoningDeepAI()
        SERVER_STATE = "ready"
        print("Model ready.")

    except Exception as e:
        SERVER_STATE = "offline"
        print("Model failed:", e)

@app.on_event("startup")
async def startup():
    global SERVER_STATE

    logging.getLogger("uvicorn.access").addFilter(_QuietPollAccessLogFilter())

    SERVER_STATE = "starting"
    try:
        from bmo_tts import bmo_fish_configured

        if bmo_fish_configured():
            print("[BMO Fish] Credentials loaded — BMO page will use Fish TTS.")
        else:
            print(
                "[BMO Fish] Not configured in this process — check `.env` next to app.py "
                "or visit GET /health/bmo-tts"
            )
    except Exception as e:
        print("[BMO Fish] Startup check error:", e)

    asyncio.create_task(load_model())

@app.get("/status")
def status():
    return {"state": SERVER_STATE}

@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/health/tts-settings")
def health_tts_settings():
    """Confirm whether sentence-level TTS chunking is active (default on unless VERA_TTS_SENTENCE_CHUNKS=0)."""
    return {
        "tts_sentence_chunks": tts_sentence_chunks_enabled(),
        "vera_tts_sentence_chunks_env": os.environ.get("VERA_TTS_SENTENCE_CHUNKS", "<unset, default on>"),
    }


@app.get("/health/bmo-tts")
def health_bmo_tts():
    """Debug: shows whether Fish env vars are visible to this server (no secrets returned)."""
    from bmo_tts import bmo_fish_configured, reference_id_source, api_key_source

    key_set = bool(api_key_source())
    ref_set = bool(reference_id_source())
    return {
        "env_file_path": str(_ENV_FILE),
        "env_file_exists": _ENV_FILE.is_file(),
        "fish_api_key_set": key_set,
        "reference_id_set": ref_set,
        "bmo_fish_ready": bmo_fish_configured(),
        "hint": "Open BMO page so requests send client=bmo. Names: FISH_API_KEY or FISH_AUDIO_API_KEY; REFERENCE_ID (or FISH_REFERENCE_ID / BMO_REFERENCE_ID).",
    }

@app.get("/metrics")
def metrics():
    cleanup_sessions()
    return {
        "active_users": len(user_last_seen),
        "total_sessions_seen": len(total_sessions_seen),
    }


_USER_FILE_NAME_RE = re.compile(r"^[a-zA-Z0-9._-]{1,80}$")


def _safe_user_json_stem(username: str) -> str:
    name = (username or "").strip()
    if not _USER_FILE_NAME_RE.fullmatch(name):
        raise HTTPException(status_code=400, detail="Invalid username.")
    return name


class UserSignInBody(BaseModel):
    username: str
    password: str


def _active_username_from_runtime() -> str | None:
    if vera is not None and getattr(vera, "active_user_info_path", None):
        try:
            return Path(str(vera.active_user_info_path)).stem
        except Exception:
            return None
    return None


def _ensure_user_profile_json_path(stem: str) -> Path:
    safe_stem = _safe_user_json_stem(stem)
    path = _resolve_user_profile_path(safe_stem)
    if path is not None:
        return path
    USERS_FILES_DIR.mkdir(parents=True, exist_ok=True)
    p = (USERS_FILES_DIR / f"{safe_stem}.json").resolve()
    base = USERS_FILES_DIR.resolve()
    try:
        p.relative_to(base)
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid username.")
    if not p.exists():
        p.write_text("{}", encoding="utf-8")
    return p


def _read_user_profile_json(path: Path) -> dict:
    try:
        raw = path.read_text(encoding="utf-8-sig")
    except FileNotFoundError:
        return {}
    except Exception:
        return {}
    if not raw.strip():
        return {}
    try:
        obj = json.loads(raw)
        return obj if isinstance(obj, dict) else {}
    except Exception:
        return {}


def _write_user_profile_json(path: Path, payload: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def _normalize_checklist_items(items: object) -> list[dict]:
    if not isinstance(items, list):
        return []
    out: list[dict] = []
    for row in items[:300]:
        if not isinstance(row, dict):
            continue
        rid = str(row.get("id", "")).strip()[:80]
        text = str(row.get("text", "")).replace("\r", " ").replace("\n", " ").strip()[:200]
        done = bool(row.get("done"))
        if not rid:
            rid = f"{int(time() * 1000)}-{uuid.uuid4().hex[:6]}"
        parent_id = row.get("parent_id")
        parent_id_norm = str(parent_id).strip()[:80] if parent_id is not None else None
        if parent_id_norm == rid:
            parent_id_norm = None
        out.append({"id": rid, "text": text, "done": done, "parent_id": parent_id_norm})
    return out


def _load_checklist_state_for_session(session_id: str) -> tuple[list[dict], bool, str | None]:
    active_stem = _active_username_from_runtime()
    if active_stem:
        path = _ensure_user_profile_json_path(active_stem)
        profile = _read_user_profile_json(path)
        state = profile.get("_vera_state")
        if not isinstance(state, dict):
            state = {}
        wm = state.get("work_mode")
        if not isinstance(wm, dict):
            wm = {}
        items = _normalize_checklist_items(wm.get("checklist_items"))
        collapsed = bool(wm.get("completed_collapsed", False))
        return items, collapsed, active_stem
    anon = anonymous_work_mode_checklists.get(session_id) or {}
    items = _normalize_checklist_items(anon.get("items"))
    collapsed = bool(anon.get("completed_collapsed", False))
    return items, collapsed, None


def _save_checklist_state_for_session(
    session_id: str,
    items: list[dict],
    completed_collapsed: bool | None = None,
) -> tuple[int, str | None]:
    active_stem = _active_username_from_runtime()
    norm_items = _normalize_checklist_items(items)
    if active_stem:
        path = _ensure_user_profile_json_path(active_stem)
        profile = _read_user_profile_json(path)
        state = profile.get("_vera_state")
        if not isinstance(state, dict):
            state = {}
        wm = state.get("work_mode")
        if not isinstance(wm, dict):
            wm = {}
        wm["checklist_items"] = norm_items
        if completed_collapsed is not None:
            wm["completed_collapsed"] = bool(completed_collapsed)
        state["work_mode"] = wm
        profile["_vera_state"] = state
        _write_user_profile_json(path, profile)
        return len(norm_items), active_stem

    existing = anonymous_work_mode_checklists.get(session_id) or {}
    entry = {
        "items": norm_items,
        "completed_collapsed": bool(existing.get("completed_collapsed", False)),
    }
    if completed_collapsed is not None:
        entry["completed_collapsed"] = bool(completed_collapsed)
    anonymous_work_mode_checklists[session_id] = entry
    return len(norm_items), None


class WorkChecklistSaveBody(BaseModel):
    items: list[dict]
    completed_collapsed: bool | None = None
    session_id: str | None = None


@app.get("/api/user/active")
def api_user_active():
    """Current active user profile path (None = default / admin-as-current)."""
    if vera is None:
        return {
            "active_user_info_path": None,
            "server_ready": False,
            "username": None,
        }
    p = vera.active_user_info_path
    username = None
    if p:
        try:
            username = Path(p).stem
        except Exception:
            username = None
    return {
        "active_user_info_path": p,
        "server_ready": SERVER_STATE == "ready",
        "username": username,
    }


def _resolve_user_profile_path(stem: str) -> Path | None:
    """Return users_files/<stem>.json if present; else case-insensitive *.json match (Windows-friendly)."""
    base = USERS_FILES_DIR.resolve()
    if not base.is_dir():
        return None
    exact = (base / f"{stem}.json").resolve()
    try:
        exact.relative_to(base)
    except ValueError:
        return None
    if exact.is_file():
        return exact
    stem_lower = stem.lower()
    for p in base.glob("*.json"):
        if p.stem.lower() == stem_lower:
            return p.resolve()
    return None


def _password_matches(expected, submitted: str) -> bool:
    if expected is None:
        return False
    a = str(expected).strip()
    b = (submitted or "").strip()
    return a == b


@app.post("/api/user/sign-in")
def api_user_sign_in(body: UserSignInBody):
    """Authenticate against users_files/<username>.json field \"password\"; set active user profile."""
    global vera
    if vera is None or SERVER_STATE != "ready":
        raise HTTPException(status_code=503, detail="Server not ready.")
    stem = _safe_user_json_stem(body.username)
    path = _resolve_user_profile_path(stem)
    if path is None or not path.is_file():
        raise HTTPException(status_code=401, detail="Wrong password or username.")
    try:
        # utf-8-sig: BOM from some editors must not break the first JSON key
        with open(path, "r", encoding="utf-8-sig") as f:
            data = json.load(f)
    except Exception:
        raise HTTPException(status_code=401, detail="Wrong password or username.")
    expected = data.get("password")
    if not _password_matches(expected, body.password):
        raise HTTPException(status_code=401, detail="Wrong password or username.")
    path_str = str(path)
    vera.set_active_user_info_path(path_str)
    return {"ok": True, "active_user_info_path": path_str, "username": stem}


@app.post("/api/user/sign-out")
def api_user_sign_out():
    """Reset to default (active_user_info_path None — same as Nam.json admin-as-current behavior)."""
    global vera
    if vera is None:
        raise HTTPException(status_code=503, detail="Server not ready.")
    vera.set_active_user_info_path(None)
    return {"ok": True, "active_user_info_path": None, "username": None}


@app.get("/api/work-mode/checklist")
def api_work_mode_checklist_get(session_id: str):
    sid = safe_id(session_id or "")
    if not sid:
        raise HTTPException(status_code=400, detail="Missing session_id.")
    items, completed_collapsed, username = _load_checklist_state_for_session(sid)
    return {"ok": True, "username": username, "items": items, "completed_collapsed": completed_collapsed}


@app.put("/api/work-mode/checklist")
def api_work_mode_checklist_put(body: WorkChecklistSaveBody):
    sid = safe_id(body.session_id or "")
    if not sid:
        raise HTTPException(status_code=400, detail="Missing session_id.")
    count, username = _save_checklist_state_for_session(
        sid,
        body.items,
        completed_collapsed=body.completed_collapsed,
    )
    return {"ok": True, "username": username, "items_count": count}


# =========================
# SPOTIFY (Client Credentials — search; browser uses preview_url for 30s clips)
# Set SPOTIFY_CLIENT_ID and SPOTIFY_CLIENT_SECRET in .env (never commit secrets).
# Token + search live in actions.spotify_search (shared with music.play_track routing).
# =========================


@app.get("/api/spotify/search")
def api_spotify_search(q: str | None = None, limit: int = 50):
    """Search tracks, albums, and artists (``limit`` per category, max 50); returns normalized items for the panel."""
    if not q or not str(q).strip():
        raise HTTPException(status_code=400, detail="Missing search query.")
    limit = max(1, min(50, int(limit)))
    try:
        return search_catalog_normalized(str(q).strip(), limit)
    except SpotifyNotConfiguredError as e:
        raise HTTPException(status_code=503, detail=str(e)) from e
    except SpotifyUpstreamError as e:
        raise HTTPException(status_code=502, detail=str(e)) from e


@app.get("/api/spotify/albums/{album_id}/tracks")
def api_spotify_album_tracks(album_id: str, limit: int = 50):
    """Album track list (client credentials; for music panel drill-in)."""
    limit = max(1, min(50, int(limit)))
    try:
        return album_tracks_normalized(album_id, limit)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except SpotifyNotConfiguredError as e:
        raise HTTPException(status_code=503, detail=str(e)) from e
    except SpotifyUpstreamError as e:
        raise HTTPException(status_code=502, detail=str(e)) from e


@app.get("/api/spotify/artists/{artist_id}/top-tracks")
def api_spotify_artist_top_tracks(artist_id: str):
    """Artist top tracks (Spotify returns up to 10; client credentials)."""
    try:
        return artist_top_tracks_normalized(artist_id)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except SpotifyNotConfiguredError as e:
        raise HTTPException(status_code=503, detail=str(e)) from e
    except SpotifyUpstreamError as e:
        raise HTTPException(status_code=502, detail=str(e)) from e


@app.get("/api/spotify/artists/{artist_id}/albums")
def api_spotify_artist_albums(artist_id: str, limit: int = 200):
    """Artist albums/singles list (client credentials; for artist drill-in)."""
    limit = max(1, min(200, int(limit)))
    try:
        return artist_albums_normalized(artist_id, limit=limit)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except SpotifyNotConfiguredError as e:
        raise HTTPException(status_code=503, detail=str(e)) from e
    except SpotifyUpstreamError as e:
        raise HTTPException(status_code=502, detail=str(e)) from e


# --- Spotify user OAuth (Web Playback SDK) + play proxy ---
# user-read-playback-state: GET /me/player/devices (required so we can see the Web Playback device).
# user-modify-playback-state: transfer + start playback from the API.
# Users who connected before these scopes were added must Disconnect and Connect Spotify again.
SPOTIFY_USER_SCOPES = (
    "streaming user-read-email user-read-private "
    "user-read-playback-state user-modify-playback-state "
    "playlist-read-private playlist-read-collaborative"
)
# Popup completes OAuth on API host; opener (GitHub Pages) often cannot send session cookies (third-party blocks).
# Handoff + Bearer lets the opener claim Spotify without relying on cross-site cookies.
SPOTIFY_HANDOFFS: dict[str, dict] = {}
SPOTIFY_BEARER_TOKENS: dict[str, dict] = {}
SPOTIFY_HANDOFF_TTL_SEC = 600.0

_spotify_bearer_disk_lock = threading.Lock()


def _spotify_bearer_store_path() -> Path:
    raw = os.environ.get("VERA_SPOTIFY_BEARER_STORE", "").strip()
    if raw:
        return Path(raw)
    return _ENV_FILE.parent / ".vera_spotify_bearers.json"


def _load_spotify_bearer_disk() -> None:
    """Restore cross-tab Spotify bearer sessions after API restart (refresh tokens on disk)."""
    path = _spotify_bearer_store_path()
    if not path.is_file():
        return
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        bearers = data.get("bearers")
        if not isinstance(bearers, dict):
            return
        n = 0
        for k, v in bearers.items():
            if not isinstance(k, str) or not isinstance(v, dict):
                continue
            rt = v.get("rt")
            if not rt:
                continue
            SPOTIFY_BEARER_TOKENS[k] = {
                "rt": str(rt),
                "at": v.get("at"),
                "exp": float(v.get("exp") or 0),
            }
            n += 1
        if n:
            print(f"[Spotify] Restored {n} bearer session(s) from {path}")
    except Exception as e:
        print(f"[Spotify] Could not load bearer store {path}: {e}")


def _persist_spotify_bearer_disk() -> None:
    path = _spotify_bearer_store_path()
    tmp = path.with_suffix(path.suffix + ".tmp")
    payload = json.dumps({"bearers": SPOTIFY_BEARER_TOKENS}, ensure_ascii=False, indent=0)
    with _spotify_bearer_disk_lock:
        try:
            tmp.write_text(payload, encoding="utf-8")
            tmp.replace(path)
        except OSError as e:
            print(f"[Spotify] Could not persist bearer store {path}: {e}")


_load_spotify_bearer_disk()


def _spotify_oauth_app_redirect(params: dict[str, str]) -> str:
    """
    After /auth/spotify/callback, redirect here. Default is /?spotify_*=… on the API host.
    Set SPOTIFY_OAUTH_RETURN_URL (e.g. https://you.github.io/Online_demo) so GitHub Pages users
    land on the static site with ?spotify_connected=1 instead of the Worker root.
    """
    base = os.environ.get("SPOTIFY_OAUTH_RETURN_URL", "").strip().rstrip("/")
    qs = urllib.parse.urlencode(params)
    if not base:
        return f"/?{qs}"
    return f"{base}/?{qs}"


def _spotify_request_public_host(request: Request) -> str:
    raw = (request.headers.get("x-vera-public-host") or "").split(",")[0].strip()
    if raw:
        return raw.split(":")[0].lower()
    return (request.headers.get("host") or "").split(":")[0].lower()


def _warn_if_spotify_login_host_differs_from_redirect_uri(request: Request) -> None:
    """Session cookie is set on the host that serves /auth/spotify/login; callback must hit the same site."""
    ru = os.environ.get("SPOTIFY_REDIRECT_URI", "").strip()
    if not ru:
        return
    try:
        pu = urllib.parse.urlparse(ru)
        rh = (pu.hostname or "").lower()
    except Exception:
        return
    h = _spotify_request_public_host(request)
    if not h or not rh:
        return
    if h != rh:
        logging.warning(
            "Spotify OAuth: /auth/spotify/login was opened on host %r but SPOTIFY_REDIRECT_URI is on %r. "
            "Spotify will redirect the browser to %r for /auth/spotify/callback without this session → invalid_state. "
            "Fix: start Connect from the same origin as SPOTIFY_REDIRECT_URI (e.g. GitHub Pages + Worker URL in app.js), "
            "or set SPOTIFY_REDIRECT_URI=http://127.0.0.1:8000/auth/spotify/callback and use only http://127.0.0.1:8000 for Connect.",
            h,
            rh,
            rh,
        )


def _validate_spotify_opener_origin(raw: str) -> str | None:
    """
    Origin of the tab that opened OAuth (for postMessage after callback). Tight allowlist.
    """
    s = (raw or "").strip()
    if not s:
        return None
    try:
        p = urllib.parse.urlparse(s)
    except Exception:
        return None
    if p.scheme not in ("http", "https"):
        return None
    host = (p.hostname or "").lower()
    if not host:
        return None
    netloc = (p.netloc or "").lower()
    allowed = host in ("localhost", "127.0.0.1") or host.endswith(".github.io") or host == "github.io"
    if not allowed:
        return None
    return f"{p.scheme}://{netloc}"


def _spotify_oauth_finish_redirect(request: Request, *, error: str | None = None) -> RedirectResponse:
    """If popup flow stored an opener origin, finish on API host with postMessage; else redirect to app URL."""
    if request.session.get("spotify_oauth_opener_origin"):
        if error:
            q = urllib.parse.urlencode({"error": error})
            return RedirectResponse(f"/auth/spotify/oauth-complete?{q}")
        return RedirectResponse("/auth/spotify/oauth-complete")
    if error:
        return RedirectResponse(_spotify_oauth_app_redirect({"spotify_error": error}))
    return RedirectResponse(_spotify_oauth_app_redirect({"spotify_connected": "1"}))


def _spotify_redirect_uri(request: Request | None = None) -> str:
    """OAuth redirect_uri must match Spotify Dashboard and the URL the browser hits for /auth/spotify/callback."""
    u = os.environ.get("SPOTIFY_REDIRECT_URI", "").strip()
    if u:
        return u
    if request is not None:
        hdr = request.headers
        # Worker sets these; some tunnels strip X-Forwarded-Host before uvicorn.
        raw_host = hdr.get("x-vera-public-host") or hdr.get("x-forwarded-host") or ""
        pub_host = raw_host.split(",")[0].strip()
        if pub_host:
            pub_proto = (
                hdr.get("x-vera-public-proto") or hdr.get("x-forwarded-proto") or ""
            ).split(",")[0].strip().lower()
            scheme = pub_proto or "https"
            return f"{scheme}://{pub_host}/auth/spotify/callback"
    return "http://127.0.0.1:8000/auth/spotify/callback"


def _spotify_post_token(form: dict) -> dict:
    cid = os.environ.get("SPOTIFY_CLIENT_ID", "").strip()
    secret = os.environ.get("SPOTIFY_CLIENT_SECRET", "").strip()
    if not cid or not secret:
        raise HTTPException(503, detail="Spotify app credentials missing (SPOTIFY_CLIENT_ID / SPOTIFY_CLIENT_SECRET).")
    auth = base64.b64encode(f"{cid}:{secret}".encode()).decode()
    data = urllib.parse.urlencode(form).encode()
    req = urllib.request.Request(
        "https://accounts.spotify.com/api/token",
        data=data,
        method="POST",
        headers={
            "Authorization": f"Basic {auth}",
            "Content-Type": "application/x-www-form-urlencoded",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=25) as resp:
            return json.loads(resp.read().decode())
    except urllib.error.HTTPError as e:
        err = e.read().decode() if e.fp else ""
        raise HTTPException(502, detail=f"Spotify token error: {err or e.code}") from e


def _spotify_auth_header_bearer(request: Request) -> str | None:
    auth = (request.headers.get("authorization") or "").strip()
    if not auth.lower().startswith("bearer "):
        return None
    return auth[7:].strip() or None


def _spotify_get_creds(request: Request) -> tuple[str | None, dict] | None:
    bk = _spotify_auth_header_bearer(request)
    if bk and bk in SPOTIFY_BEARER_TOKENS:
        return bk, dict(SPOTIFY_BEARER_TOKENS[bk])
    rt = request.session.get("spotify_refresh_token")
    if rt:
        return None, {
            "rt": rt,
            "at": request.session.get("spotify_access_token"),
            "exp": float(request.session.get("spotify_expires_at") or 0),
        }
    return None


def _spotify_set_creds(request: Request, bearer_key: str | None, rt: str, at: str, exp: float) -> None:
    if bearer_key is not None:
        SPOTIFY_BEARER_TOKENS[bearer_key] = {"rt": rt, "at": at, "exp": exp}
        _persist_spotify_bearer_disk()
    else:
        request.session["spotify_refresh_token"] = rt
        request.session["spotify_access_token"] = at
        request.session["spotify_expires_at"] = exp


def _ensure_spotify_user_access_token(request: Request) -> str:
    now = time()
    got = _spotify_get_creds(request)
    if not got:
        raise HTTPException(401, detail="Not connected to Spotify. Use Connect Spotify first (Premium required).")
    bearer_key, creds = got
    exp = float(creds.get("exp") or 0)
    access = creds.get("at")
    if access and exp > now + 90:
        return str(access)
    rt = creds.get("rt")
    if not rt:
        raise HTTPException(401, detail="Not connected to Spotify. Use Connect Spotify first (Premium required).")
    body = _spotify_post_token(
        {"grant_type": "refresh_token", "refresh_token": str(rt)}
    )
    new_at = body.get("access_token")
    if not new_at:
        if bearer_key:
            SPOTIFY_BEARER_TOKENS.pop(bearer_key, None)
            _persist_spotify_bearer_disk()
        else:
            request.session.pop("spotify_refresh_token", None)
        raise HTTPException(401, detail="Spotify session expired. Connect again.")
    new_exp = now + float(body.get("expires_in", 3600))
    new_rt = body.get("refresh_token") or rt
    _spotify_set_creds(request, bearer_key, new_rt, new_at, new_exp)
    return str(new_at)


@app.get("/auth/spotify/login")
def spotify_oauth_login(request: Request, opener_origin: str | None = None):
    cid = os.environ.get("SPOTIFY_CLIENT_ID", "").strip()
    if not cid:
        raise HTTPException(503, detail="SPOTIFY_CLIENT_ID not configured.")
    oo = _validate_spotify_opener_origin(opener_origin or "")
    if oo:
        request.session["spotify_oauth_opener_origin"] = oo
    else:
        request.session.pop("spotify_oauth_opener_origin", None)
    state = secrets.token_urlsafe(16)
    request.session["spotify_oauth_state"] = state
    redirect_uri = _spotify_redirect_uri(request)
    params = urllib.parse.urlencode(
        {
            "response_type": "code",
            "client_id": cid,
            "scope": SPOTIFY_USER_SCOPES,
            "redirect_uri": redirect_uri,
            "state": state,
        }
    )
    _warn_if_spotify_login_host_differs_from_redirect_uri(request)
    return RedirectResponse(f"https://accounts.spotify.com/authorize?{params}")


@app.get("/auth/spotify/callback")
def spotify_oauth_callback(
    request: Request,
    code: str | None = None,
    state: str | None = None,
    error: str | None = None,
):
    if error:
        return _spotify_oauth_finish_redirect(request, error=error)
    expected = request.session.get("spotify_oauth_state")
    request.session.pop("spotify_oauth_state", None)
    if not state or state != expected:
        logging.warning(
            "Spotify OAuth invalid_state: cookie_state=%s query_state=%s host=%s "
            "(open /auth/spotify/login on the SAME host as SPOTIFY_REDIRECT_URI)",
            "missing" if expected is None else "mismatch",
            state,
            _spotify_request_public_host(request),
        )
        return _spotify_oauth_finish_redirect(request, error="invalid_state")
    if not code:
        return _spotify_oauth_finish_redirect(request, error="missing_code")
    redirect_uri = _spotify_redirect_uri(request)
    try:
        body = _spotify_post_token(
            {
                "grant_type": "authorization_code",
                "code": code,
                "redirect_uri": redirect_uri,
            }
        )
    except HTTPException:
        return _spotify_oauth_finish_redirect(request, error="token_exchange_failed")
    rt = body.get("refresh_token")
    at = body.get("access_token")
    if not rt or not at:
        return _spotify_oauth_finish_redirect(request, error="no_refresh_token")
    exp = time() + float(body.get("expires_in", 3600))
    request.session["spotify_refresh_token"] = rt
    request.session["spotify_access_token"] = at
    request.session["spotify_expires_at"] = exp
    handoff = secrets.token_urlsafe(32)
    SPOTIFY_HANDOFFS[handoff] = {
        "rt": rt,
        "at": at,
        "exp": exp,
        "created_at": time(),
    }
    request.session["spotify_oauth_handoff"] = handoff
    return _spotify_oauth_finish_redirect(request, error=None)


@app.get("/auth/spotify/oauth-complete")
def spotify_oauth_complete_page(request: Request, error: str | None = None):
    """
    Loaded in the OAuth popup tab: postMessage to opener (GitHub Pages / local) then window.close().
    """
    opener = request.session.pop("spotify_oauth_opener_origin", None)
    handoff = request.session.pop("spotify_oauth_handoff", None)
    if not opener:
        if error:
            return RedirectResponse(_spotify_oauth_app_redirect({"spotify_error": error}))
        return RedirectResponse(_spotify_oauth_app_redirect({"spotify_connected": "1"}))
    err_js = json.dumps(error) if error else "null"
    ok_js = "false" if error else "true"
    handoff_js = json.dumps(handoff) if (handoff and not error) else "null"
    html = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"/><meta name="viewport" content="width=device-width,initial-scale=1"/><title>Spotify</title></head>
<body>
<script>
(function() {{
  var err = {err_js};
  try {{
    if (window.opener && !window.opener.closed) {{
      var msg = {{ type: "vera-spotify-oauth", ok: {ok_js}, error: err, handoff: {handoff_js} }};
      window.opener.postMessage(msg, "*");
    }}
  }} catch (e) {{}}
  try {{ window.close(); }} catch (e) {{}}
}})();
</script>
<p style="font-family:system-ui,sans-serif;padding:1rem;color:#ccc;background:#111;margin:0;min-height:100vh;">You can close this tab and return to VERA.</p>
</body></html>"""
    return HTMLResponse(html)


@app.get("/{locale}/login/google")
def spotify_accounts_shim_google_login(locale: str, request: Request):
    """
    Spotify login sometimes resolves /{locale}/login/google against the redirect_uri host
    instead of accounts.spotify.com. Send the browser to the real accounts page.
    """
    if len(locale) != 2 or not locale.isalpha():
        raise HTTPException(404)
    loc = locale.lower()
    qs = request.url.query
    url = f"https://accounts.spotify.com/{loc}/login/google"
    if qs:
        url = f"{url}?{qs}"
    return RedirectResponse(url, status_code=302)


def _parse_form_fields_from_body(body: bytes, content_type: str) -> list[tuple[str, str]]:
    ct = (content_type or "").lower()
    fields: list[tuple[str, str]] = []
    if "application/json" in ct and body:
        try:
            data = json.loads(body.decode("utf-8"))
            if isinstance(data, dict):
                for k, v in data.items():
                    if isinstance(v, (dict, list)):
                        val = json.dumps(v)
                    else:
                        val = "" if v is None else str(v)
                    fields.append((str(k), val))
        except (json.JSONDecodeError, UnicodeDecodeError):
            pass
    elif "application/x-www-form-urlencoded" in ct and body:
        for k, vals in urllib.parse.parse_qs(body.decode("utf-8", errors="replace")).items():
            for v in vals:
                fields.append((k, v))
    return fields


async def _parse_form_fields_from_request(request: Request) -> list[tuple[str, str]]:
    ct = (request.headers.get("content-type") or "").lower()
    if "multipart/form-data" in ct:
        form = await request.form()
        out: list[tuple[str, str]] = []
        for k, v in form.multi_items():
            if isinstance(v, str):
                out.append((k, v))
            else:
                try:
                    raw = await v.read()
                    out.append((k, raw.decode("utf-8", errors="replace") if raw else ""))
                except Exception:
                    out.append((k, ""))
        return out
    body = await request.body()
    return _parse_form_fields_from_body(body, ct)


def _spotify_proxy_cors_headers(request: Request) -> dict[str, str]:
    """Credentialed fetch from accounts.spotify.com requires a specific Allow-Origin, not *."""
    origin = (request.headers.get("origin") or "").strip()
    h: dict[str, str] = {"Access-Control-Expose-Headers": "*"}
    if origin in ("https://accounts.spotify.com", "https://open.spotify.com"):
        h["Access-Control-Allow-Origin"] = origin
        h["Access-Control-Allow-Credentials"] = "true"
    elif origin:
        h["Access-Control-Allow-Origin"] = origin
    else:
        h["Access-Control-Allow-Origin"] = "*"
    return h


def _html_form_auto_post_to(action_url: str, fields: list[tuple[str, str]], title: str) -> str:
    """POST form in-browser so third-party cookies (Spotify/Google) are sent."""
    inputs = "".join(
        f'<input type="hidden" name="{html_module.escape(name)}" value="{html_module.escape(val)}"/>'
        for name, val in fields
    )
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"/><title>{html_module.escape(title)}</title></head>
<body>
<form id="ext-post" method="post" action="{html_module.escape(action_url)}" enctype="application/x-www-form-urlencoded">
{inputs}
</form>
<script>document.getElementById("ext-post").submit();</script>
<noscript><button type="submit">Continue</button></noscript>
</body></html>"""


@app.options("/login/otc/start")
async def spotify_accounts_shim_otc_options(request: Request):
    """CORS preflight for credentialed fetch from accounts.spotify.com to the redirect host."""
    ach = request.headers.get("access-control-request-headers", "*")
    h = {
        **_spotify_proxy_cors_headers(request),
        "Access-Control-Allow-Methods": "POST, OPTIONS",
        "Access-Control-Allow-Headers": ach,
        "Access-Control-Max-Age": "86400",
    }
    return Response(status_code=204, headers=h)


@app.post("/login/otc/start")
async def spotify_accounts_shim_otc_start(request: Request):
    """
    Spotify POSTs here (redirect_uri host). A server-side proxy cannot send Spotify
    session cookies, so Spotify returns 400 {"error":"errorUnknown"}. Respond with 307
    Temporary Redirect so the browser re-POSTs to accounts.spotify.com with the same
    body and first-party cookies (RFC 7231). fetch() follows and reads Spotify's JSON.
    """
    otc = "https://accounts.spotify.com/login/otc/start"
    if request.url.query:
        otc = f"{otc}?{request.url.query}"
    return Response(
        status_code=307,
        headers={"Location": otc, **_spotify_proxy_cors_headers(request)},
    )


@app.api_route("/v3/signin/{path:path}", methods=["GET", "POST", "OPTIONS"])
async def google_accounts_v3_signin_shim(path: str, request: Request):
    """
    Spotify/Google sign-in sometimes POSTs /v3/signin/... to the OAuth redirect host.
    Forward to accounts.google.com so the browser sends Google cookies.
    """
    if request.method == "OPTIONS":
        return Response(
            status_code=204,
            headers={
                "Access-Control-Allow-Origin": "*",
                "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
                "Access-Control-Allow-Headers": "*",
            },
        )
    # CSP violation reports (JSON) are mis-posted to the redirect_uri host; do not
    # return HTML form replay (breaks reporting and can confuse the sign-in page).
    if "cspreport" in path.lower():
        return Response(
            status_code=204,
            headers={"Access-Control-Allow-Origin": "*"},
        )
    target = f"https://accounts.google.com/v3/signin/{path}"
    if request.url.query:
        target = f"{target}?{request.url.query}"
    if request.method == "GET":
        return RedirectResponse(target, status_code=302)
    fields = await _parse_form_fields_from_request(request)
    page = _html_form_auto_post_to(target, fields, "Continue to Google")
    return Response(content=page, status_code=200, media_type="text/html; charset=utf-8")


@app.api_route("/google", methods=["GET", "POST", "HEAD", "OPTIONS"])
async def google_accounts_shim_root_google(request: Request):
    """
    Spotify sometimes links https://{redirect_uri host}/google?continue=... (not under /v3/signin/).
    Without this route, StaticFiles at / can serve the wrong document so the page stays on the
    Worker origin and Google scripts fail CSP/CORS.
    """
    if request.method == "OPTIONS":
        return Response(
            status_code=204,
            headers={
                "Access-Control-Allow-Origin": "*",
                "Access-Control-Allow-Methods": "GET, POST, HEAD, OPTIONS",
                "Access-Control-Allow-Headers": "*",
            },
        )
    qs = request.url.query
    base = "https://accounts.google.com/v3/signin/identifier"
    target = f"{base}?{qs}" if qs else base
    if request.method in ("GET", "HEAD"):
        return RedirectResponse(target, status_code=302)
    fields = await _parse_form_fields_from_request(request)
    page = _html_form_auto_post_to(target, fields, "Continue to Google")
    return Response(content=page, status_code=200, media_type="text/html; charset=utf-8")


@app.get("/api/spotify/connection-status")
def api_spotify_connection_status(request: Request):
    c = _spotify_get_creds(request)
    return {"connected": bool(c and c[1].get("rt"))}


class SpotifyClaimHandoffBody(BaseModel):
    handoff: str


@app.post("/api/spotify/claim-handoff")
def api_spotify_claim_handoff(request: Request, body: SpotifyClaimHandoffBody):
    """Opener tab exchanges one-time handoff from oauth-complete for a Bearer token (no third-party cookie needed)."""
    key = (body.handoff or "").strip()
    data = SPOTIFY_HANDOFFS.pop(key, None)
    if not data:
        raise HTTPException(400, detail="invalid or expired handoff")
    if time() - float(data.get("created_at", 0)) > SPOTIFY_HANDOFF_TTL_SEC:
        raise HTTPException(400, detail="handoff expired")
    rt = data["rt"]
    at = data["at"]
    exp = float(data["exp"])
    request.session["spotify_refresh_token"] = rt
    request.session["spotify_access_token"] = at
    request.session["spotify_expires_at"] = exp
    bearer = secrets.token_urlsafe(32)
    SPOTIFY_BEARER_TOKENS[bearer] = {"rt": rt, "at": at, "exp": exp}
    _persist_spotify_bearer_disk()
    return {"ok": True, "bearer": bearer}


@app.get("/api/spotify/player-token")
def api_spotify_player_token(request: Request):
    token = _ensure_spotify_user_access_token(request)
    return {"access_token": token}


class SpotifyPlayBody(BaseModel):
    uris: list[str]
    device_id: str


class SpotifyPlayContextBody(BaseModel):
    context_uri: str
    device_id: str
    offset_uri: str | None = None


VERA_SPOTIFY_WEB_PLAYER_NAME = "VERA Web"


def _spotify_parse_spotify_api_error(raw: str) -> str:
    if not raw:
        return ""
    try:
        err_j = json.loads(raw)
        return str(err_j.get("error", {}).get("message", raw))
    except Exception:
        return raw


def _spotify_fetch_devices(token: str) -> list[dict]:
    req = urllib.request.Request(
        "https://api.spotify.com/v1/me/player/devices",
        headers={"Authorization": f"Bearer {token}"},
        method="GET",
    )
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            data = json.loads(resp.read().decode())
            return list(data.get("devices") or [])
    except urllib.error.HTTPError as e:
        raw = e.read().decode() if e.fp else ""
        logging.warning(
            "Spotify GET /me/player/devices HTTP %s: %s (need user-read-playback-state scope; reconnect Spotify)",
            e.code,
            raw[:400],
        )
        return []
    except Exception as e:
        logging.warning("Spotify GET /me/player/devices: %s", e)
        return []


def _spotify_pick_device_id(devices: list[dict], client_device_id: str) -> str | None:
    """Match SDK device id, or any device named like our Web Playback player."""
    if not devices:
        return None
    for d in devices:
        if d.get("id") == client_device_id:
            return str(client_device_id)
    for d in devices:
        if (d.get("name") or "") == VERA_SPOTIFY_WEB_PLAYER_NAME:
            did = d.get("id")
            if did:
                return str(did)
    return None


def _spotify_wait_for_web_device(
    token: str, client_device_id: str, attempts: int = 16, delay_sec: float = 0.35
) -> str | None:
    """
    Web Playback SDK can fire 'ready' before GET /me/player/devices lists the device.
    Poll until Spotify sees the browser player (or timeout).
    """
    for _ in range(attempts):
        devices = _spotify_fetch_devices(token)
        picked = _spotify_pick_device_id(devices, client_device_id)
        if picked:
            return picked
        sleep(delay_sec)
    return None


def _spotify_transfer_playback_to_device(token: str, device_id: str) -> None:
    """Make the Web Playback device the active Spotify player (often required before /play)."""
    payload = json.dumps({"device_ids": [device_id], "play": False}).encode()
    req = urllib.request.Request(
        "https://api.spotify.com/v1/me/player",
        data=payload,
        method="PUT",
        headers={
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            if resp.status not in (200, 202, 204):
                logging.warning("Spotify transfer playback: unexpected status %s", resp.status)
    except urllib.error.HTTPError as e:
        # 204 empty body; 404 = no player state yet — still try /play
        if e.code not in (200, 202, 204, 404):
            raw = e.read().decode() if e.fp else ""
            logging.warning("Spotify transfer playback HTTP %s: %s", e.code, raw[:200])


def _spotify_start_playback_on_device(token: str, device_id: str, uris: list[str]) -> None:
    payload = json.dumps({"uris": uris}).encode()
    q = urllib.parse.urlencode({"device_id": device_id})
    url = f"https://api.spotify.com/v1/me/player/play?{q}"
    req = urllib.request.Request(
        url,
        data=payload,
        method="PUT",
        headers={
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
        },
    )
    with urllib.request.urlopen(req, timeout=20):
        pass


def _spotify_start_playback_context_on_device(
    token: str, device_id: str, context_uri: str, offset_uri: str | None = None
) -> None:
    payload_obj: dict = {"context_uri": context_uri}
    if offset_uri:
        payload_obj["offset"] = {"uri": offset_uri}
    payload = json.dumps(payload_obj).encode()
    q = urllib.parse.urlencode({"device_id": device_id})
    url = f"https://api.spotify.com/v1/me/player/play?{q}"
    req = urllib.request.Request(
        url,
        data=payload,
        method="PUT",
        headers={
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
        },
    )
    with urllib.request.urlopen(req, timeout=20):
        pass


def _spotify_user_api_get(token: str, url: str, timeout: int = 20) -> dict:
    req = urllib.request.Request(
        url,
        method="GET",
        headers={"Authorization": f"Bearer {token}"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode())


@app.get("/api/spotify/me/playlists")
def api_spotify_me_playlists(request: Request, limit: int = 20):
    token = _ensure_spotify_user_access_token(request)
    limit = max(1, min(50, int(limit)))
    q = urllib.parse.urlencode({"limit": limit})
    url = f"https://api.spotify.com/v1/me/playlists?{q}"
    try:
        data = _spotify_user_api_get(token, url)
    except urllib.error.HTTPError as e:
        raw = e.read().decode() if e.fp else ""
        detail = _spotify_parse_spotify_api_error(raw)
        raise HTTPException(status_code=502, detail=detail or f"HTTP {e.code}") from e
    except Exception as e:
        raise HTTPException(status_code=502, detail="Spotify playlists request failed.") from e

    items = data.get("items") or []
    out = []
    for p in items:
        if not isinstance(p, dict):
            continue
        imgs = p.get("images") or []
        first_img = imgs[0] if imgs and isinstance(imgs[0], dict) else {}
        owner = p.get("owner") if isinstance(p.get("owner"), dict) else {}
        tracks_obj = p.get("tracks") if isinstance(p.get("tracks"), dict) else {}
        out.append(
            {
                "id": p.get("id") or "",
                "name": p.get("name") or "",
                "uri": p.get("uri") or "",
                "image_url": first_img.get("url") or "",
                "tracks_total": int(tracks_obj.get("total") or 0),
                "owner_name": owner.get("display_name") or owner.get("id") or "",
            }
        )
    return out


@app.get("/api/spotify/playlists/{playlist_id}/tracks")
def api_spotify_playlist_tracks(request: Request, playlist_id: str, limit: int = 100):
    token = _ensure_spotify_user_access_token(request)
    pid = (playlist_id or "").strip()
    if not pid:
        raise HTTPException(status_code=400, detail="playlist_id required.")
    limit = max(1, min(100, int(limit)))
    q = urllib.parse.urlencode({"limit": limit})
    safe_pid = urllib.parse.quote(pid, safe="")
    url = f"https://api.spotify.com/v1/playlists/{safe_pid}/tracks?{q}"
    try:
        data = _spotify_user_api_get(token, url, timeout=25)
    except urllib.error.HTTPError as e:
        raw = e.read().decode() if e.fp else ""
        detail = _spotify_parse_spotify_api_error(raw)
        raise HTTPException(status_code=502, detail=detail or f"HTTP {e.code}") from e
    except Exception as e:
        raise HTTPException(status_code=502, detail="Spotify playlist tracks request failed.") from e

    items = data.get("items") or []
    out = []
    for row in items:
        if not isinstance(row, dict):
            continue
        t = row.get("track") if isinstance(row.get("track"), dict) else {}
        if not t:
            continue
        album = t.get("album") if isinstance(t.get("album"), dict) else {}
        imgs = album.get("images") or []
        first_img = imgs[0] if imgs and isinstance(imgs[0], dict) else {}
        artists = t.get("artists") or []
        out.append(
            {
                "name": t.get("name") or "",
                "uri": t.get("uri") or "",
                "artists": [{"name": a.get("name", "")} for a in artists if isinstance(a, dict)],
                "imageUrl": first_img.get("url") or "",
                "preview_url": t.get("preview_url") or "",
            }
        )
    return out


@app.post("/api/spotify/player/play")
def api_spotify_player_play(request: Request, body: SpotifyPlayBody):
    token = _ensure_spotify_user_access_token(request)
    uris = [u for u in body.uris if u and str(u).startswith("spotify:track:")]
    if not uris:
        raise HTTPException(400, detail="Provide at least one spotify:track: URI.")
    client_device_id = (body.device_id or "").strip()
    if not client_device_id:
        raise HTTPException(400, detail="device_id required (from Web Playback SDK ready event).")

    resolved = _spotify_wait_for_web_device(token, client_device_id)
    # Prefer id from GET /devices when Spotify lists the Web player; else use SDK id (needs scopes below).
    device_id = resolved or client_device_id

    def _do_transfer_and_play() -> None:
        _spotify_transfer_playback_to_device(token, device_id)
        sleep(0.25)
        _spotify_start_playback_on_device(token, device_id, uris)

    try:
        _do_transfer_and_play()
    except urllib.error.HTTPError as e:
        raw = e.read().decode() if e.fp else ""
        detail = _spotify_parse_spotify_api_error(raw)
        deviceish = "device" in (detail or "").lower() or e.code in (403, 404)
        if deviceish:
            resolved2 = _spotify_wait_for_web_device(token, client_device_id, attempts=10)
            if resolved2:
                device_id = resolved2
            try:
                _do_transfer_and_play()
            except urllib.error.HTTPError as e2:
                raw2 = e2.read().decode() if e2.fp else ""
                detail2 = _spotify_parse_spotify_api_error(raw2)
                raise HTTPException(
                    status_code=502, detail=detail2 or f"HTTP {e2.code}"
                ) from e2
        else:
            raise HTTPException(status_code=502, detail=detail or f"HTTP {e.code}") from e
    return {"ok": True}


@app.post("/api/spotify/player/play-context")
def api_spotify_player_play_context(request: Request, body: SpotifyPlayContextBody):
    token = _ensure_spotify_user_access_token(request)
    context_uri = (body.context_uri or "").strip()
    allowed = (
        "spotify:playlist:",
        "spotify:album:",
        "spotify:artist:",
    )
    if not any(context_uri.startswith(p) for p in allowed):
        raise HTTPException(
            400,
            detail="context_uri must be a spotify:playlist:, spotify:album:, or spotify:artist: URI.",
        )
    client_device_id = (body.device_id or "").strip()
    if not client_device_id:
        raise HTTPException(400, detail="device_id required (from Web Playback SDK ready event).")
    offset_uri = (body.offset_uri or "").strip() or None
    if offset_uri and not offset_uri.startswith("spotify:track:"):
        raise HTTPException(400, detail="offset_uri must be a spotify:track: URI.")

    resolved = _spotify_wait_for_web_device(token, client_device_id)
    device_id = resolved or client_device_id

    def _do_transfer_and_play() -> None:
        _spotify_transfer_playback_to_device(token, device_id)
        sleep(0.25)
        _spotify_start_playback_context_on_device(token, device_id, context_uri, offset_uri)

    try:
        _do_transfer_and_play()
    except urllib.error.HTTPError as e:
        raw = e.read().decode() if e.fp else ""
        detail = _spotify_parse_spotify_api_error(raw)
        deviceish = "device" in (detail or "").lower() or e.code in (403, 404)
        if deviceish:
            resolved2 = _spotify_wait_for_web_device(token, client_device_id, attempts=10)
            if resolved2:
                device_id = resolved2
            try:
                _do_transfer_and_play()
            except urllib.error.HTTPError as e2:
                raw2 = e2.read().decode() if e2.fp else ""
                detail2 = _spotify_parse_spotify_api_error(raw2)
                raise HTTPException(
                    status_code=502, detail=detail2 or f"HTTP {e2.code}"
                ) from e2
        else:
            raise HTTPException(status_code=502, detail=detail or f"HTTP {e.code}") from e
    return {"ok": True}


@app.post("/api/spotify/logout")
def api_spotify_logout(request: Request):
    bk = _spotify_auth_header_bearer(request)
    if bk and bk in SPOTIFY_BEARER_TOKENS:
        SPOTIFY_BEARER_TOKENS.pop(bk, None)
        _persist_spotify_bearer_disk()
    request.session.pop("spotify_refresh_token", None)
    request.session.pop("spotify_access_token", None)
    request.session.pop("spotify_expires_at", None)
    return {"ok": True}


# =========================
# WORK MODE — reasoning LLM + classifier (separate from main VERA)
# =========================


class WorkModeTextPayload(BaseModel):
    session_id: str
    text: str
    lane_id: Optional[str] = None
    """When set, classifier may mark the new `text` as continuing the same panel/thread as this prior user line."""
    anchor_for_thread: Optional[str] = None

WORK_MODE_UPLOAD_MAX_BYTES = 25 * 1024 * 1024


def _normalize_reasoning_lane_id(raw_lane_id: str | None) -> str:
    lane = str(raw_lane_id or "").strip().lower()
    if lane in {"atlas", "echo", "nova"}:
        return lane
    if lane in {"0", "thread_1", "thread-1", "thread 1", "panel_1", "panel-1", "panel 1"}:
        return "atlas"
    if lane in {"1", "thread_2", "thread-2", "thread 2", "panel_2", "panel-2", "panel 2"}:
        return "echo"
    if lane in {"2", "thread_3", "thread-3", "thread 3", "panel_3", "panel-3", "panel 3"}:
        return "nova"
    return "atlas"


def _reasoning_lane_history_key(session_id: str, lane_id: str) -> str:
    return f"{session_id}:{lane_id}"


def _reasoning_tokens(text: str) -> set[str]:
    stop = {
        "the", "and", "for", "with", "that", "this", "from", "into", "your", "you",
        "what", "when", "where", "which", "about", "have", "has", "had", "can",
        "could", "would", "should", "then", "than", "just", "more", "most", "some",
        "any", "using", "use", "used", "also", "very", "much", "yes", "yeah", "yep",
        "sure", "help", "okay", "show", "example", "examples", "please", "briefly",
        "quickly", "explain", "answer", "question", "first", "second", "third", "problem",
        "part", "same", "thing", "like",
    }
    toks = {t for t in re.findall(r"[a-z0-9]{3,}", (text or "").lower())}
    return {t for t in toks if t not in stop}


def _is_generic_example_request(user_text: str) -> bool:
    """True when the user asks for an example without naming a new topic.

    Uses phrasing-based detection (not only fixed substrings) so natural forms like
    "can you give me an example" still match — those must route to last-turn context
    instead of unrelated-memory token overlap.
    """
    t = (user_text or "").strip().lower()
    if not t:
        return False
    if re.search(
        r"\b("
        r"show(\s+me)?\s+an?\s+example|"
        r"give(\s+me)?\s+an?\s+example|"
        r"(can|could)\s+you\s+(show|give)(\s+me)?\s+an?\s+example|"
        r"example\s+of\s+that|"
        r"example\s+please|"
        r"(another|one more)\s+example"
        r")\b",
        t,
    ):
        return True
    return bool(re.search(r"\b(need|want|got)\s+an?\s+example\b", t))


def _has_explicit_cross_thread_reference(user_text: str) -> bool:
    t = (user_text or "").strip().lower()
    if not t:
        return False
    return bool(
        re.search(r"\b(thread\s*[123]|panel\s*[123]|atlas|echo|nova)\b", t)
        or re.search(r"\b(previous thread|other thread|earlier thread)\b", t)
    )


def _last_reasoning_memory_message(session_id: str) -> list[dict]:
    entries = reasoning_global_memory.get(session_id) or []
    if not entries:
        return []
    last = entries[-1]
    mem_text = str(last.get("memory", "")).strip()
    if not mem_text:
        return []
    return [{"role": "assistant", "content": f"[Last turn context] {mem_text[:900]}"}]


def _related_reasoning_memory_messages(session_id: str, user_text: str, max_items: int = 2) -> list[dict]:
    if not _has_explicit_cross_thread_reference(user_text):
        return []
    entries = reasoning_global_memory.get(session_id) or []
    if not entries:
        return []
    q = _reasoning_tokens(user_text)
    if len(q) < 2:
        return []
    scored: list[tuple[float, str]] = []
    for e in entries:
        mem_text = str(e.get("memory", "")).strip()
        if not mem_text:
            continue
        t = _reasoning_tokens(mem_text)
        if not t:
            continue
        shared = q & t
        overlap = len(shared) / float(len(q | t))
        # Keep only actually related snippets to prevent cross-topic bleed.
        if overlap >= 0.22 and len(shared) >= 2:
            scored.append((overlap, mem_text[:900]))
    scored.sort(key=lambda x: x[0], reverse=True)
    out = []
    for _, text in scored[:max_items]:
        out.append({"role": "assistant", "content": f"[Related prior context] {text}"})
    return out


def _append_reasoning_turn_memory(
    session_id: str,
    lane_id: str,
    user_text: str,
    summary_text: str,
) -> None:
    lane_key = _reasoning_lane_history_key(session_id, lane_id)
    lane_history = reasoning_lane_histories[lane_key]
    if user_text.strip():
        lane_history.append({"role": "user", "content": user_text.strip()[:2500]})
    if summary_text.strip():
        lane_history.append({"role": "assistant", "content": summary_text.strip()[:2500]})
    if len(lane_history) > MAX_TURNS * 2:
        lane_history[:] = lane_history[-MAX_TURNS * 2 :]

    if user_text.strip() or summary_text.strip():
        reasoning_global_memory[session_id].append(
            {
                "lane_id": lane_id,
                "memory": f"{user_text.strip()[:400]} {summary_text.strip()[:500]}".strip(),
                "ts": time(),
            }
        )
        if len(reasoning_global_memory[session_id]) > 60:
            reasoning_global_memory[session_id] = reasoning_global_memory[session_id][-60:]


def _work_mode_touch_session(session_id: str) -> str:
    sid = safe_id(session_id)
    cleanup_sessions()
    if sid not in user_last_seen and len(user_last_seen) >= MAX_ACTIVE_USERS:
        raise HTTPException(429, "Server at capacity")
    user_last_seen[sid] = time()
    total_sessions_seen.add(sid)
    return sid


@app.post("/work_mode/classify")
async def work_mode_classify(data: WorkModeTextPayload):
    _work_mode_touch_session(data.session_id)
    if reasoning_ai is None:
        raise HTTPException(503, "Reasoning model not loaded")
    text = data.text.strip()
    if not text:
        raise HTTPException(400, "Empty text")
    try:
        route = await asyncio.to_thread(reasoning_ai.classify_route_reasoning, text)
    except Exception as e:
        print(f"[WORK_MODE/classify] error: {e}")
        raise HTTPException(500, "Classifier failed") from e
    out = {
        "reasoning": bool(route.get("prompt_reasoning")),
        "prompt_reasoning": bool(route.get("prompt_reasoning")),
        "category": route.get("category", "none"),
        "confidence": float(route.get("confidence", 0.0)),
        "continue_prior_lane": False,
    }
    anchor = (data.anchor_for_thread or "").strip()
    if anchor and anchor.lower() != text.lower():
        try:
            cont = await asyncio.to_thread(
                reasoning_ai.classify_thread_continuation, anchor, text
            )
            out["continue_prior_lane"] = bool(cont.get("continue_prior_lane"))
        except Exception as e:
            print(f"[WORK_MODE/classify] thread continuation error: {e}")
            out["continue_prior_lane"] = False
    return out


@app.post("/work_mode/reasoning_stream")
async def work_mode_reasoning_stream(data: WorkModeTextPayload):
    sid = _work_mode_touch_session(data.session_id)
    if reasoning_ai is None or reasoning_deep_ai is None:
        raise HTTPException(503, "Reasoning model not loaded")
    text = data.text.strip()
    if not text:
        raise HTTPException(400, "Empty text")
    lane_id = _normalize_reasoning_lane_id(data.lane_id)
    lane_key = _reasoning_lane_history_key(sid, lane_id)
    lane_history = reasoning_lane_histories[lane_key]
    if _is_generic_example_request(text):
        related_memory = _last_reasoning_memory_message(sid)
    else:
        related_memory = _related_reasoning_memory_messages(sid, text)
    history = [*lane_history, *related_memory]

    async def gen():
        try:
            summary = await asyncio.to_thread(reasoning_ai.generate_voice_digest, text, history)
            markdown_acc = ""
            yield (
                json.dumps({"type": "summary", "text": summary}, ensure_ascii=False) + "\n"
            ).encode("utf-8")
            async for delta in reasoning_deep_ai.async_generate_stream_markdown(text, history=history):
                if delta:
                    markdown_acc += str(delta)
                    yield (
                        json.dumps({"type": "markdown", "text": delta}, ensure_ascii=False) + "\n"
                    ).encode("utf-8")
            _append_reasoning_turn_memory(sid, lane_id, text, summary or markdown_acc[:1000])
            yield (json.dumps({"type": "done"}, ensure_ascii=False) + "\n").encode("utf-8")
        except Exception as e:
            print(f"[WORK_MODE/reasoning_stream] error: {e}")
            yield (
                json.dumps({"type": "error", "message": str(e)}, ensure_ascii=False) + "\n"
            ).encode("utf-8")

    return StreamingResponse(
        gen(),
        media_type="application/x-ndjson",
        headers=_ndjson_stream_headers(),
    )


@app.post("/work_mode/reasoning_stream_upload")
async def work_mode_reasoning_stream_upload(
    session_id: str = Form(...),
    text: str = Form(""),
    lane_id: str = Form("atlas"),
    file: UploadFile | None = File(None),
):
    sid = _work_mode_touch_session(session_id)
    if reasoning_ai is None or reasoning_deep_ai is None:
        raise HTTPException(503, "Reasoning model not loaded")
    lane = _normalize_reasoning_lane_id(lane_id)
    lane_key = _reasoning_lane_history_key(sid, lane)
    lane_history = reasoning_lane_histories[lane_key]

    q = (text or "").strip()
    if not q:
        raise HTTPException(400, "Empty text")
    if file is None:
        raise HTTPException(400, "Missing file")

    b = await file.read()
    if len(b) > WORK_MODE_UPLOAD_MAX_BYTES:
        raise HTTPException(413, "File too large (max 25MB)")

    try:
        attachment_context = await asyncio.to_thread(
            reasoning_ai.extract_attachment_context,
            file.filename or "upload",
            file.content_type or "",
            b,
        )
    except Exception as e:
        raise HTTPException(400, f"Attachment processing failed: {e}") from e

    async def gen():
        try:
            if _is_generic_example_request(q):
                related_memory = _last_reasoning_memory_message(sid)
            else:
                related_memory = _related_reasoning_memory_messages(sid, q)
            history = [*lane_history, *related_memory]
            summary = await asyncio.to_thread(
                reasoning_ai.generate_voice_digest, q, history, attachment_context
            )
            markdown_acc = ""
            yield (
                json.dumps({"type": "summary", "text": summary}, ensure_ascii=False) + "\n"
            ).encode("utf-8")
            async for delta in reasoning_deep_ai.async_generate_stream_markdown(
                q, attachment_context=attachment_context, history=history
            ):
                if delta:
                    markdown_acc += str(delta)
                    yield (
                        json.dumps({"type": "markdown", "text": delta}, ensure_ascii=False) + "\n"
                    ).encode("utf-8")
            _append_reasoning_turn_memory(sid, lane, q, summary or markdown_acc[:1000])
            yield (json.dumps({"type": "done"}, ensure_ascii=False) + "\n").encode("utf-8")
        except Exception as e:
            yield (
                json.dumps({"type": "error", "message": str(e)}, ensure_ascii=False) + "\n"
            ).encode("utf-8")

    return StreamingResponse(
        gen(),
        media_type="application/x-ndjson",
        headers=_ndjson_stream_headers(),
    )


# =========================
# FEEDBACK
# =========================

class Feedback(BaseModel):
    session_id: str
    feedback: str
    userAgent: str | None = None
    timestamp: str | None = None

@app.post("/feedback")
async def receive_feedback(data: Feedback):
    size = len(data.feedback.encode("utf-8"))
    if size > MAX_FEEDBACK_BYTES:
        raise HTTPException(413, "Feedback exceeds 1MB limit")

    path = user_feedback_dir(safe_id(data.session_id)) / "feedback.jsonl"

    entry = data.dict()
    entry["timestamp"] = entry.get("timestamp") or datetime.utcnow().isoformat()

    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    return {"status": "ok"}

class TextInput(BaseModel):
    session_id: str
    text: str
    client: str = "vera"
    stream_tts: bool = False
    context_snapshot: dict | None = None
    """When True, skip LLM and synthesize `text` verbatim (sentence-chunked TTS like normal replies)."""
    tts_only: bool = False


class TtsEmotionRouteIn(BaseModel):
    """Batch-classify spoken sentences for BMO face routing (light LLM, JSON only)."""

    session_id: str
    """Original user / narrator text (tts_only input) — use to judge user-related sadness."""
    user_text: str = ""
    sentences: list[str]


_EMOTION_ROUTE_DEV = (
    "You label each sentence of a short spoken script for a cartoon robot face.\n"
    "Output MUST be a single JSON object only, no markdown, no prose.\n"
    "Schema: {\"labels\":[\"sad\"|\"neutral\"|\"happy\", ...]} — same length and order as `sentences`.\n\n"
    "Rules:\n"
    "- sad: grief, loss, fear, shame, regret, pain, loneliness, failure, distress, condolences, or comfort about "
    "something bad — especially when it clearly relates to the USER's feelings, situation, or the `user_text` context.\n"
    "- If `user_text` signals the user is sad, hurt, anxious, or struggling, label empathy, apologies, or gentle "
    "comfort in `sentences` as **sad** (warm tone is OK — sad is about matching their moment, not being tearful).\n"
    "- happy: clearly positive, warm, playful, celebratory, or reassuring (not sad).\n"
    "- neutral: facts, filler, mild small-talk, transitions, or genuinely upbeat reassurance with no sorrow thread.\n"
    "When unsure between neutral and happy, prefer neutral. When unsure between neutral and sad and `user_text` is "
    "distressed, prefer **sad**.\n"
)


def _normalize_tts_emotion_labels(labels: object, n: int) -> list[str]:
    out: list[str] = []
    if not isinstance(labels, list):
        labels = []
    for i in range(n):
        raw = labels[i] if i < len(labels) else "neutral"
        lab = str(raw).strip().lower()
        if lab not in ("sad", "neutral", "happy"):
            lab = "neutral"
        out.append(lab)
    return out


_USER_DISTRESS_HINT_RX = re.compile(
    r"\b(sad|depressed|depressing|feeling\s+down|feel\s+down|down\b|blue\b|empty|numb|anxious|anxiety|"
    r"worried|worry|worries|lonely|alone|hurt|hurts|hurting|pain|aching|cry|crying|tearful|grief|upset|struggl|"
    r"hopeless|can'?t\s+cope|cant\s+cope|not\s+okay|not\s+ok|overwhelmed)\b",
    re.I,
)

_EMPATHY_OR_APLOGY_IN_ASSISTANT_RX = re.compile(
    r"\b(i\s*'?m\s+sorry|i\s+am\s+sorry|sorry\s+you'?re|sorry\s+to\s+hear|"
    r"hearing\s+(?:that|you)|that\s+sounds\s+(?:really\s+)?(?:hard|rough|awful|difficult|tough)|"
    r"i\s+hear\s+you|wish\s+i\s+could|sending\s+(?:you\s+)?(?:a\s+)?hug|"
    r"take\s+(?:a\s+)?breath|i\s+understand\s+(?:how\s+)?(?:hard|difficult)|"
    r"that\s+must\s+be|that\s+is\s+hard|i\s+can\s+imagine|my\s+condolences|"
    r"i\s*'?m\s+here\s+for\s+you|i\s+am\s+here\s+for\s+you)\b",
    re.I,
)


def _boost_sad_for_user_distress_and_empathy(
    user_text: str, sentences: list[str], labels: list[str]
) -> list[str]:
    """If the user sounded distressed but the model said neutral for empathy lines, use sad face."""
    if not sentences or not labels or len(labels) != len(sentences):
        return labels
    ut = (user_text or "").strip()
    if not ut or not _USER_DISTRESS_HINT_RX.search(ut):
        return labels
    out = list(labels)
    for i, s in enumerate(sentences):
        if out[i] in ("sad", "happy"):
            continue
        if _EMPATHY_OR_APLOGY_IN_ASSISTANT_RX.search(s) or re.search(r"\bsorry\b", s, re.I):
            out[i] = "sad"
    return out


def _heuristic_tts_emotion_labels(sentences: list[str]) -> list[str]:
    sad_rx = re.compile(
        r"\b(sorry|sad|cry|tears|afraid|scared|worried|anxious|depress|lonely|hurt|pain|hate|angry|terrible|"
        r"awful|worst|unfortunately|regret|loss|lose|lost|die|death|grief|mourn|hopeless|despair|upset|failure)\b",
        re.I,
    )
    happy_rx = re.compile(
        r"\b(happy|joy|great|wonderful|awesome|love|celebrat|excit|fun|laugh|smile|yay|glad|victory|beautiful)\b",
        re.I,
    )
    out: list[str] = []
    for s in sentences:
        t = (s or "").strip()
        if sad_rx.search(t) and not happy_rx.search(t):
            out.append("sad")
        elif happy_rx.search(t) and not sad_rx.search(t):
            out.append("happy")
        elif sad_rx.search(t):
            out.append("sad")
        elif happy_rx.search(t):
            out.append("happy")
        else:
            out.append("neutral")
    return out


@app.post("/tts_emotion_route")
async def tts_emotion_route(data: TtsEmotionRouteIn):
    """Light LLM: one label per sentence (sad / neutral / happy) for BMO TTS face routing."""
    _ = safe_id(data.session_id)
    sentences = [str(s or "").strip() for s in data.sentences if str(s or "").strip()]
    if not sentences:
        raise HTTPException(400, "No sentences")
    if len(sentences) > 48:
        raise HTTPException(413, "Too many sentences")

    if vera is None or SERVER_STATE != "ready":
        labs = _heuristic_tts_emotion_labels(sentences)
        labs = _boost_sad_for_user_distress_and_empathy(user_text, sentences, labs)
        return {
            "labels": labs,
            "source": "heuristic",
            "detail": "model_not_ready",
        }

    user_text = (data.user_text or "").strip()[:6000]
    payload = json.dumps({"user_text": user_text, "sentences": sentences}, ensure_ascii=False)
    messages = [
        {"role": "developer", "content": _EMOTION_ROUTE_DEV},
        {"role": "user", "content": payload},
    ]

    def _call_llm() -> str:
        response = vera.client.chat.completions.create(
            model=vera.model_name,
            messages=messages,
            temperature=0.12,
            max_completion_tokens=320,
        )
        choice = response.choices[0]
        return (choice.message.content or "").strip()

    try:
        raw = await asyncio.to_thread(_call_llm)
    except Exception as e:
        print(f"[tts_emotion_route] LLM error: {e}")
        labs = _heuristic_tts_emotion_labels(sentences)
        labs = _boost_sad_for_user_distress_and_empathy(user_text, sentences, labs)
        return {
            "labels": labs,
            "source": "heuristic",
            "detail": str(e)[:200],
        }

    parsed = vera._parse_json_object(raw, {})
    labels = parsed.get("labels")
    normalized = _normalize_tts_emotion_labels(labels, len(sentences))
    normalized = _boost_sad_for_user_distress_and_empathy(user_text, sentences, normalized)
    return {"labels": normalized, "source": "llm"}


@app.post("/text")
async def text_input(data: TextInput):
    t_start = perf_counter()

    session_id = safe_id(data.session_id)
    text = data.text.strip()

    if not text:
        raise HTTPException(400, "Empty text")
    
    print(f"[TEXT] \"{text}\"")
    
    cleanup_sessions()

    if session_id not in user_last_seen and len(user_last_seen) >= MAX_ACTIVE_USERS:
        raise HTTPException(429, "Server at capacity")

    user_last_seen[session_id] = time()
    total_sessions_seen.add(session_id)

    # =========================
    # TTS-ONLY (no LLM): speak `text` verbatim
    # =========================
    if data.tts_only:
        t_llm_start = perf_counter()
        t_llm_end = perf_counter()
        t_llm_wall = 0.0
        reply = text
        empty_action: dict = {}
        if data.stream_tts:

            async def ndjson_tts_only():
                async for line in iter_text_tts_ndjson_stream(
                    t_start=t_start,
                    session_id=session_id,
                    user_text=text,
                    reply=reply,
                    client=data.client,
                    action_result=empty_action,
                    t_llm_end=t_llm_end,
                    t_llm_wall=t_llm_wall,
                ):
                    yield line.encode("utf-8")

            return StreamingResponse(
                ndjson_tts_only(),
                media_type="application/x-ndjson",
                headers=_ndjson_stream_headers(),
            )

        reply, audio_urls = await synthesize_reply_audio(session_id, reply, client=data.client)
        audio_url = audio_urls[0] if audio_urls else ""
        t_total = perf_counter() - t_start
        print(f"[LATENCY][TEXT][tts_only] TTS-only TOTAL={t_total:.3f}s segments={len(audio_urls)}")
        return {
            "reply": reply,
            "user_text": text,
            "audio_url": audio_url,
            "audio_urls": audio_urls,
            "tts_segment_count": len(audio_urls),
            "action_payload": None,
            "action_type": None,
            "latency": {
                "total_s": round(t_total, 4),
                "llm_s": 0.0,
                "short_circuit": "tts_only",
            },
        }

    # =========================
    # COMMAND HANDLING
    # =========================

    history = user_histories[session_id]
    t_llm_start = perf_counter()
    client_context = _normalize_client_context_snapshot(data.context_snapshot)
    if client_context:
        latest_client_context_snapshot[session_id] = client_context
    else:
        client_context = latest_client_context_snapshot.get(session_id)
    anonymous_reply = _anonymous_user_fastpath_reply(text)
    snapshot_reply = _snapshot_fastpath_reply(text, client_context)
    work_mode_intent = _work_mode_toggle_intent(text, data.client, client_context)

    if work_mode_intent:
        action_name, reply = _work_mode_toggle_reply(work_mode_intent, client_context)
        reply, audio_urls = await synthesize_reply_audio(session_id, reply, client=data.client)
        history.append({"role": "user", "content": text})
        history.append({"role": "assistant", "content": reply})
        if len(history) > MAX_TURNS * 2:
            history[:] = history[-MAX_TURNS * 2:]
        t_total = perf_counter() - t_start
        return {
            "reply": reply,
            "user_text": text,
            "audio_url": audio_urls[0] if audio_urls else "",
            "audio_urls": audio_urls,
            "tts_segment_count": len(audio_urls),
            "client_action": action_name,
            "action_payload": None,
            "action_type": None,
            "latency": {
                "total_s": round(t_total, 4),
                "llm_s": 0.0,
                "short_circuit": "work_mode_toggle",
            },
        }

    prepared_stream: PreparedStreamingAction | None = None
    if data.stream_tts:
        prepared_stream = try_prepare_streaming_action_messages(session_id, text, history)

    if data.stream_tts and prepared_stream is not None:
        ps = prepared_stream

        async def ndjson_text():
            async for line in iter_text_tts_ndjson_stream_llm_stream(
                t_start=t_start,
                t_llm_start=t_llm_start,
                session_id=session_id,
                user_text=text,
                client=data.client,
                history=history,
                messages_override=ps.messages,
                meta_action_type=ps.meta_action_type,
                meta_action_payload=ps.meta_action_payload,
                finalize_action_result=ps.finalize,
                client_context_snapshot=client_context,
            ):
                yield line.encode("utf-8")

        return StreamingResponse(
            ndjson_text(),
            media_type="application/x-ndjson",
            headers=_ndjson_stream_headers(),
        )

    resolved = (
        None
        if (snapshot_reply or anonymous_reply)
        else resolve_reply_if_not_general_llm(
            session_id,
            text,
            history,
            client_context_snapshot=client_context,
        )
    )

    if data.stream_tts and resolved is None and not snapshot_reply and not anonymous_reply:
        async def ndjson_text():
            async for line in iter_text_tts_ndjson_stream_llm_stream(
                t_start=t_start,
                t_llm_start=t_llm_start,
                session_id=session_id,
                user_text=text,
                client=data.client,
                history=history,
                client_context_snapshot=client_context,
            ):
                yield line.encode("utf-8")

        return StreamingResponse(
            ndjson_text(),
            media_type="application/x-ndjson",
            headers=_ndjson_stream_headers(),
        )

    if resolved is not None:
        reply, _, action_result = resolved
    elif anonymous_reply:
        reply, _, action_result = anonymous_reply, 0.0, None
    elif snapshot_reply:
        reply, _, action_result = snapshot_reply, 0.0, None
    else:
        reply, _, action_result = process_user_input(
            session_id,
            text,
            history,
            client_context_snapshot=client_context,
        )
    t_llm_end = perf_counter()
    t_llm_wall = t_llm_end - t_llm_start

    history.append({"role": "user", "content": text})
    history.append({"role": "assistant", "content": reply})

    if len(history) > MAX_TURNS * 2:
        history[:] = history[-MAX_TURNS * 2:]

    # =========================
    # TTS
    # =========================

    if data.stream_tts:

        async def ndjson_text():
            async for line in iter_text_tts_ndjson_stream(
                t_start=t_start,
                session_id=session_id,
                user_text=text,
                reply=reply,
                client=data.client,
                action_result=action_result,
                t_llm_end=t_llm_end,
                t_llm_wall=t_llm_wall,
            ):
                yield line.encode("utf-8")

        return StreamingResponse(
            ndjson_text(),
            media_type="application/x-ndjson",
            headers=_ndjson_stream_headers(),
        )

    reply, audio_urls = await synthesize_reply_audio(session_id, reply, client=data.client)
    audio_url = audio_urls[0] if audio_urls else ""

    t_total = perf_counter() - t_start

    print(
        "[LATENCY][TEXT] "
        f"LLM={t_llm_wall:.3f}s TOTAL={t_total:.3f}s"
    )

    return {
        "reply": reply,
        "user_text": text,
        "audio_url": audio_url,
        "audio_urls": audio_urls,
        "tts_segment_count": len(audio_urls),
        "action_payload": action_result.get("ui_payload") if action_result else None,
        "action_type": action_result.get("action_type") if action_result else None,
        "latency": {
            "total_s": round(t_total, 4),
            "llm_s": round(t_llm_wall, 4),
            "short_circuit": "text",
        },
    }


# Serve index.html, styles.css, and other repo-root assets from the same origin as the API
# so sign-in and other POST /api/* calls hit this FastAPI process (not file:// or another port).
_REPO_SITE_ROOT = Path(__file__).resolve().parent
app.mount("/", StaticFiles(directory=str(_REPO_SITE_ROOT), html=True), name="vera_site")