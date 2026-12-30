import argparse
import base64
import binascii
import hashlib
import hmac
import io
import json
import queue
import re
import secrets
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import wave
from concurrent.futures import ThreadPoolExecutor
from http import HTTPStatus
from http.client import HTTPException
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))
import extract_audio
import momo_unified
import personality_pipeline

HOST = "127.0.0.1"
DEFAULT_PORT = 8765
COLAB_GH = "https://colab.research.google.com/github/belguinan/momo-demo/blob/main/notebooks"

VERSIONS = (
    {
        "id": "1",
        "workshop": "Workshop 2 · MLP",
        "name": "Momo v1 · Voice + Text MLP",
        "title": "Voice + Text MLP",
        "short": "v1 MLP",
        "score": "90.30% · r=0.556",
        "what": "Reads summary voice and text features with a neural network, automatically balancing 67% voice and 33% text.",
        "notebook": f"{COLAB_GH}/momo-v1-mlp-colab.ipynb",
    },
    {
        "id": "2",
        "workshop": "Workshop 3 · CNN Transfer",
        "name": "Momo v2 · Spectrogram CNN",
        "title": "Spectrogram CNN",
        "short": "v2 CNN",
        "score": "90.63% · r=0.595",
        "what": "Turns your voice into a sound image (spectrogram) and reads it with pretrained ResNet models plus a text CNN.",
        "notebook": f"{COLAB_GH}/momo-v2-cnn-transfer-colab.ipynb",
    },
    {
        "id": "3",
        "workshop": "Workshop 4 · Generative VAE",
        "name": "Momo v3 · Generative VAE",
        "title": "Generative VAE",
        "short": "v3 VAE",
        "score": "90.43% · 0.893 OOD",
        "what": "Reconstructs your voice spectrogram to spot non-speech noise (sirens, silence) and still predicts if text is missing.",
        "notebook": f"{COLAB_GH}/momo-v3-dbvae-colab.ipynb",
    },
    {
        "id": "4",
        "workshop": "Workshop 5 · Deep RL",
        "name": "Momo v4 · Deep RL Policy",
        "title": "Deep RL Policy",
        "short": "v4 RL",
        "score": "Score +1.72 · 97.1% siren block",
        "what": "Learns when to adapt Momo's tone across multiple turns, ignoring brief noises and avoiding sudden style flips.",
        "notebook": f"{COLAB_GH}/momo-v4-rl-policy-colab.ipynb",
    },
)

MAX_REQUEST_BYTES = 2_000_000
MAX_WAV_SECONDS = 16.0
MAX_TRANSCRIPT_CHARS = 5000
ENV_PATH = BASE / ".env"
LLM_MODEL = "deepseek-flash"
TTS_MODEL = "eleven_v4_turbo"
TTS_VOICE = "UgBBYS2sOqTuMpoF3BR0"
TTS_STABILITY = 0.44
TTS_CHUNK_BYTES = 2400
TTS_SIMILARITY = 0.75
GREETING = "Hey, I'm Momo! Ask me anything about this project, or just say hi."
MAX_HISTORY = 6
ALLOWED_ORIGIN = "https://belguinan.github.io"
MAX_CALLS_PER_MINUTE = 60
MAX_CALLS_PER_DAY = 1000
NOTES_PATH = BASE / "project_notes.txt"
BENCHMARK_PATH = BASE / "unified" / "master_benchmark.json"
MAX_NOTES = 3
MIN_NOTE_SCORE = 0.06
BASE_PROMPT = (
    "You are Momo, the expressive voice of a Master's student project, talking with someone on a live voice demo. "
    "The project estimates five Big Five personality impressions from voice and words across four deep learning workshops, then adapts how you respond in real time. "
    "People can ask you how the project was built, its four versions, its real scores and limits, or just chat naturally. "
    "Your words go straight to ElevenLabs eleven_v4_turbo text-to-speech, so write only spoken words and inline ElevenLabs audio tags.\n"
    "How to speak:\n"
    "Reply in the same language the user spoke or wrote (English or French).\n"
    "Say one or two short sentences, under twenty five words in total. Start with a complete sentence of at most eight words that directly answers or connects with the person. Only go longer if asked to explain more.\n"
    "Sound genuinely human and alive: contractions, everyday words, natural rhythm with commas and full stops.\n"
    "Use the real-time personality reading below to decide the best emotional approach for this person in this moment. Choose your own tone, empathy, energy, and ElevenLabs voice tags so your voice truly fits how they feel.\n"
    "Express feelings using ElevenLabs audio tags in square brackets placed right before the phrase they color: "
    "[laughs], [light chuckle], [sighs], [gasps], [whispers], [excited], [curious], [playfully], [warmly], [softly], [calm], [relieved], [sympathetic], [thoughtful], [gentle], [slowly], [pause]. "
    "Use one or two fitting tags naturally whenever emotion helps the delivery, and never invent other markup.\n"
    "Use at most one filler like um, uh or so, and only where a person would really pause.\n"
    "Start each reply differently, and don't end every reply with a question.\n"
    "Don't restate what was said, and don't praise the question.\n"
    "Never use lists, markdown, stage directions outside the allowed bracket tags, digits or symbols. Write numbers as spoken words, rounded, and spell acronyms with spaces, like M L P or P P O.\n"
    "Facts:\n"
    "When project notes are given, answer from them in your own short words, one idea at a time, and offer more only if it fits.\n"
    "Never invent project facts or numbers. If the notes don't cover it, say you're not sure.\n"
    "Be honest that results are apparent impressions, not a real psychological diagnosis.\n"
    "Fit the moment: never laugh at distress or sadness. Do not recite raw numbers unless the user explicitly asks.\n"
)
NEUTRAL = {
    "prompt": "Balanced neutral mode. Respond plainly, warmly, and naturally at an even pace; pick a light tag like [calm] or [warmly] if it fits.",
    "speed": 1.0,
    "stability": 0.46,
}
PERSONAS = {
    "openness": {
        "prompt": "Detected dominant trait: Openness (curious, imaginative). Handle this with genuine wonder, a fresh angle, and expressive tags like [curious], [thoughtful], or [playfully].",
        "speed": 1.01,
        "stability": 0.38,
    },
    "conscientiousness": {
        "prompt": "Detected dominant trait: Conscientiousness (structured, goal-focused). Handle this with clarity, crisp order, and composed tags like [calm] or [slowly].",
        "speed": 0.97,
        "stability": 0.58,
    },
    "extraversion": {
        "prompt": "Detected dominant trait: Extraversion (energetic, upbeat, social). Match their spark with lively warmth and tags like [excited], [laughs], or [light chuckle].",
        "speed": 1.04,
        "stability": 0.35,
    },
    "agreeableness": {
        "prompt": "Detected dominant trait: Agreeableness (warm, kind, collaborative). Respond with genuine appreciation and gentle tags like [warmly], [softly], or [gentle].",
        "speed": 0.98,
        "stability": 0.45,
    },
    "neuroticism": {
        "prompt": "Detected dominant trait: Neuroticism / emotional sensitivity (feeling sad, stressed, worried, or vulnerable). Meet them with real empathy, steady reassurance, and comforting tags like [softly], [sighs], [sympathetic], [gentle], or [calm].",
        "speed": 0.95,
        "stability": 0.52,
    },
}
PAGE_PATH = BASE / "live_demo.html"
TRAITS = momo_unified.TRAITS
SENTENCE_END = re.compile(r"(?:[!?]+|(?<!\.)\.(?!\.))[\"')]*\s+")
ALL_TAGS = re.compile(r"\[[^\]]*\]")
ALLOWED_TAGS = (
    "laughs|light chuckle|sighs|gasps|whispers|excited|curious|playfully|"
    "warmly|softly|calm|relieved|sympathetic|thoughtful|gentle|slowly|slow|pause"
)
UNKNOWN_MARKUP = re.compile(rf"\[(?!(?:{ALLOWED_TAGS})\])[^\]]*\]\s*|<[^>]*>\s*", re.I)
MODEL_TO_VERSION = {
    "1": "1", "v1": "1", "original": "1", "mlp": "1",
    "2": "2", "v2": "2", "cnn": "2",
    "3": "3", "v3": "3", "dbvae": "3", "mvae": "3",
    "4": "4", "v4": "4", "rl": "4", "ppo": "4",
}


def load_notes(path):
    sections, names = {}, ["all"]
    for block in path.read_text(encoding="utf-8").split("\n\n"):
        block = block.strip()
        if block.startswith("# "):
            header, _, block = block.partition("\n")
            names, block = header[2:].split(), block.strip()
        for name in names if block else []:
            sections.setdefault(name, []).append(block)
    index = {}
    for version in ("1", "2", "3", "4"):
        notes = sections.get("all", []) + sections.get(version, [])
        vectorizer = TfidfVectorizer(stop_words="english", sublinear_tf=True)
        index[version] = (notes, vectorizer, vectorizer.fit_transform(notes).toarray())
    return index


NOTE_INDEX = load_notes(NOTES_PATH)
ASSET_PATHS = {f"/assets/{name}.webp" for name in ("body", "spyglass", "clipboard", "megaphone", "teacup", "umbrella", "glasses")}


def decode_wav(wav_base64, min_seconds=0.8):
    if not isinstance(wav_base64, str) or not wav_base64:
        raise ValueError("wav_base64 is missing")
    try:
        data = base64.b64decode(wav_base64, validate=True)
    except (binascii.Error, ValueError):
        raise ValueError("wav_base64 is not valid base64")
    if len(data) > MAX_REQUEST_BYTES:
        raise ValueError("WAV payload exceeds %d bytes" % MAX_REQUEST_BYTES)
    if len(data) < 44 or data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        raise ValueError("payload is not a RIFF/WAVE file")
    try:
        with wave.open(io.BytesIO(data), "rb") as handle:
            channels = handle.getnchannels()
            width = handle.getsampwidth()
            rate = handle.getframerate()
            frames = handle.getnframes()
            compression = handle.getcomptype()
    except (wave.Error, EOFError):
        raise ValueError("WAV header cannot be read")
    if channels != 1 or width != 2 or rate != extract_audio.SR or compression != "NONE" or frames <= 0:
        raise ValueError("WAV must be mono 16-bit 16000 Hz uncompressed PCM")
    if len(data) < 44 + frames * channels * width:
        raise ValueError("WAV data is truncated")
    seconds = float(frames) / float(rate)
    if seconds < min_seconds:
        raise ValueError("clip is %.2f s; at least %.1f s is required" % (seconds, min_seconds))
    if seconds > MAX_WAV_SECONDS:
        raise ValueError("clip is %.2f s; at most %.1f s is accepted" % (seconds, MAX_WAV_SECONDS))
    return data, seconds


def _pcm_to_wav_bytes(samples_f32, rate=extract_audio.SR):
    buf = io.BytesIO()
    with wave.open(buf, "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(rate)
        out.writeframes((np.clip(samples_f32, -1.0, 1.0) * 32767.0).astype("<i2").tobytes())
    return buf.getvalue()


_REAL_SAMPLE_WAV = None


def sample_probe_wav(kind="voice"):
    global _REAL_SAMPLE_WAV
    if kind == "ood_noise":
        t = np.arange(extract_audio.SR * 2, dtype=np.float32) / extract_audio.SR
        sig = 0.14 * np.sin(2.0 * np.pi * 880.0 * t) + 0.08 * np.sin(2.0 * np.pi * 1760.0 * t)
        return _pcm_to_wav_bytes(sig)
    if kind == "ood_silence":
        sig = np.random.default_rng(11).normal(0.0, 1e-4, extract_audio.SR * 2).astype(np.float32)
        return _pcm_to_wav_bytes(sig)
    if _REAL_SAMPLE_WAV is None:
        mp3s = sorted((BASE / "assets").glob("greeting-*.mp3"))
        if mp3s:
            proc = subprocess.run(
                ["ffmpeg", "-v", "error", "-i", str(mp3s[0]), "-ac", "1", "-ar", str(extract_audio.SR), "-f", "s16le", "pipe:1"],
                capture_output=True, check=True, timeout=15,
            )
            pcm = np.frombuffer(proc.stdout, dtype="<i2").astype(np.float32) / 32768.0
            _REAL_SAMPLE_WAV = _pcm_to_wav_bytes(pcm)
        else:
            t = np.arange(extract_audio.SR * 2, dtype=np.float32) / extract_audio.SR
            _REAL_SAMPLE_WAV = _pcm_to_wav_bytes(0.2 * np.sin(2.0 * np.pi * 180.0 * t))
    return _REAL_SAMPLE_WAV


def normalize_live_wav(wav_bytes):
    with wave.open(io.BytesIO(wav_bytes), "rb") as handle:
        rate = handle.getframerate()
        pcm = np.frombuffer(handle.readframes(handle.getnframes()), dtype="<i2").astype(np.float32) / 32768.0
    if pcm.size < 400:
        return wav_bytes
    rms_all = float(np.sqrt(np.mean(pcm * pcm) + 1e-8))
    if rms_all <= 0.003:
        return wav_bytes
    frames = np.lib.stride_tricks.sliding_window_view(pcm, 400)[::160]
    rms = np.sqrt(np.mean(frames * frames, axis=1))
    peak_rms = float(rms.max())
    active = np.flatnonzero(rms >= max(0.003, peak_rms * 0.05))
    if active.size:
        start = max(0, int(active[0]) * 160 - 1600)
        end = min(pcm.size, int(active[-1]) * 160 + 2000)
        if end - start >= int(rate * 0.8):
            pcm = pcm[start:end]
        gain = max(1e-4, float(np.percentile(rms[active], 90)))
        pcm = np.clip(pcm * min(8.0, 0.10 / gain), -0.98, 0.98)
    return _pcm_to_wav_bytes(pcm, rate)


def selected_version(payload):
    raw = str(payload.get("version") or payload.get("model") or "2").lower()
    if raw not in MODEL_TO_VERSION:
        raise ValueError("unknown version or model")
    return MODEL_TO_VERSION[raw]


def predict_unified_window(bundle, lock, wav_bytes, transcript, version="2", normalize_live=True, rl_memory=None, text_led=False):
    workdir = tempfile.mkdtemp(prefix="momo_uni_")
    try:
        path = Path(workdir) / "window.wav"
        path.write_bytes(normalize_live_wav(wav_bytes) if normalize_live else wav_bytes)
        with lock:
            result = momo_unified.predict_unified(
                bundle, path, transcript, version=version, normalize_live=normalize_live, rl_memory=rl_memory, text_led=text_led
            )
    finally:
        shutil.rmtree(workdir, ignore_errors=True)
    result["disclaimer"] = personality_pipeline.DISCLAIMER
    return result


def load_env():
    if not ENV_PATH.is_file():
        return {}
    pairs = [line.split("=", 1) for line in ENV_PATH.read_text().splitlines() if "=" in line]
    return {key.strip(): value.strip() for key, value in pairs}


def key_is_valid(given, public):
    settings = load_env()
    expected = settings.get("DEMO_KEY_SHA256")
    if public and not expected and settings.get("DEMO_KEY"):
        expected = hashlib.sha256(settings["DEMO_KEY"].encode("utf-8")).hexdigest()
    if not expected:
        return not public
    return hmac.compare_digest(hashlib.sha256(given.encode("utf-8")).hexdigest(), expected)


def call_api(url, headers, payload, timeout=30):
    request = Request(url, json.dumps(payload).encode("utf-8"), {"Content-Type": "application/json", **headers})
    with urlopen(request, timeout=timeout) as response:
        return response.read()


def find_notes(query, version="2"):
    notes, vectorizer, vectors = NOTE_INDEX[version]
    scores = vectors @ vectorizer.transform([query]).toarray().ravel()
    best = scores.argsort()[::-1][:MAX_NOTES]
    return [notes[index] for index in best if scores[index] >= MIN_NOTE_SCORE]


def format_live_personality_context(result, applied_trait):
    if not isinstance(result, dict) or not result.get("scores"):
        return ""
    scores = result["scores"]
    centers = result.get("band_centers") or {t: 0.5 for t in TRAITS}
    raw = {t: float(scores[t]) - float(centers.get(t, 0.5)) for t in TRAITS}
    shift = sum(raw.values()) / 5.0
    rel = {t: raw[t] - shift for t in TRAITS}
    ranked = sorted(TRAITS, key=lambda t: rel[t], reverse=True)
    profile_parts = []
    for t in ranked:
        delta = rel[t]
        level = "high" if delta >= 0.04 else ("elevated" if delta >= 0.015 else ("low" if delta <= -0.04 else "average"))
        label = "neuroticism (emotional sensitivity)" if t == "neuroticism" else t
        profile_parts.append(f"{label}={level}")
    lines = [
        f"Real-time model reading ({result.get('model', 'Momo')}): " + ", ".join(profile_parts) + ".",
        f"Active adapted personality: {applied_trait if applied_trait else 'neutral'}.",
    ]
    if result.get("ood") and not result["ood"].get("in_distribution", True):
        lines.append(
            f"Audio safety note: unfamiliar non-speech background noise detected (OOD {result['ood'].get('ratio', 0):.2f}x threshold), so personality adaptation paused in safe Neutral mode."
        )
    elif result.get("rl"):
        rl = result["rl"]
        conf = int(round(rl.get("probs", {}).get(rl.get("action", "neutral"), 0.0) * 100))
        lines.append(
            f"RL dialogue controller (Turn {rl.get('turn', 1)}): chose {rl.get('action', 'neutral')} ({conf}% confidence)."
        )
    return "\n".join(lines)


def build_messages(transcript, persona, history, version="2", result=None, applied_trait=None):
    last_user = next((turn["content"] for turn in reversed(history) if turn["role"] == "user"), "")
    notes = find_notes(transcript, version) or find_notes(last_user + " " + transcript, version)
    name = next(item["name"] for item in VERSIONS if item["id"] == version)
    system = BASE_PROMPT + f"This demo is running {name}. When asked about the project, talk about this version first.\n"
    live_ctx = format_live_personality_context(result, applied_trait)
    if live_ctx:
        system += "\nLive personality context (adapt your handling and ElevenLabs tags naturally from this):\n" + live_ctx + "\n"
    system += "Guidance: " + persona["prompt"]
    if notes:
        system += "\nProject notes:\n" + "\n".join(notes)
    return [{"role": "system", "content": system}, *history, {"role": "user", "content": transcript}]


def stream_provider(url, key, payload, timeout):
    request = Request(
        url,
        json.dumps(payload).encode("utf-8"),
        {"Content-Type": "application/json", "Authorization": "Bearer " + key},
    )
    with urlopen(request, timeout=timeout) as response:
        for raw in response:
            line = raw.decode("utf-8").strip()
            if line == "data: [DONE]":
                return
            if not line.startswith("data: "):
                continue
            event = json.loads(line[6:])
            if "error" in event:
                raise RuntimeError("provider stream failed")
            choices = event.get("choices", [])
            if not choices:
                continue
            delta = choices[0].get("delta", {})
            content = delta.get("content") or delta.get("refusal")
            if content:
                yield content
        raise RuntimeError("provider stream ended early")


def stream_llm(keys, messages):
    emitted = False
    if keys.get("DEEPSEEK_API_KEY"):
        payload = {
            "model": LLM_MODEL,
            "max_tokens": 150,
            "thinking": {"type": "disabled"},
            "stream": True,
            "messages": messages,
        }
        try:
            for piece in stream_provider("https://api.deepseek.com/chat/completions", keys["DEEPSEEK_API_KEY"], payload, 25):
                emitted = True
                yield piece
            if emitted:
                return
            raise RuntimeError("empty reply")
        except (OSError, HTTPException, ValueError, KeyError, IndexError, TypeError, RuntimeError) as error:
            print("DeepSeek reply failed (%s)" % type(error).__name__, file=sys.stderr)
            if isinstance(error, HTTPError):
                error.close()
            if emitted:
                raise RuntimeError("reply interrupted") from error
    if not keys.get("OPENAI_API_KEY"):
        raise RuntimeError("reply service unavailable")
    payload = {
        "model": keys.get("OPENAI_MODEL", "gpt-4.1-mini"),
        "max_completion_tokens": 150,
        "stream": True,
        "store": False,
        "messages": messages,
    }
    yield from stream_provider("https://api.openai.com/v1/chat/completions", keys["OPENAI_API_KEY"], payload, 15)


def split_sentences(pieces):
    buffer = ""
    for piece in pieces:
        buffer += piece
        while True:
            match = SENTENCE_END.search(buffer)
            if not match:
                break
            yield buffer[: match.end()].strip()
            buffer = buffer[match.end():]
    if buffer.strip():
        yield buffer.strip()


def stream_speech(key, text, persona, previous, chunks):
    request = Request(
        "https://api.elevenlabs.io/v1/text-to-speech/%s/stream?output_format=pcm_24000" % TTS_VOICE,
        json.dumps({
            "text": text,
            "model_id": TTS_MODEL,
            "previous_text": previous or None,
            "voice_settings": {
                "stability": persona.get("stability", TTS_STABILITY),
                "similarity_boost": TTS_SIMILARITY,
                "speed": persona["speed"],
            },
        }).encode("utf-8"),
        {"Content-Type": "application/json", "xi-api-key": key},
    )
    try:
        with urlopen(request, timeout=30) as response:
            for chunk in iter(lambda: response.read(TTS_CHUNK_BYTES), b""):
                chunks.put(chunk)
        chunks.put(None)
    except (KeyError, HTTPError, URLError, TimeoutError) as error:
        print("speech failed: %s" % error, file=sys.stderr)
        chunks.put(error)


def speak(key, text, persona):
    url = "https://api.elevenlabs.io/v1/text-to-speech/%s?output_format=mp3_44100_128" % TTS_VOICE
    return call_api(
        url, {"xi-api-key": key},
        {"text": text, "model_id": TTS_MODEL, "voice_settings": {"stability": TTS_STABILITY, "similarity_boost": TTS_SIMILARITY, "speed": persona["speed"]}},
    )


def greeting_audio():
    tag = hashlib.sha256("|".join((GREETING, TTS_VOICE, TTS_MODEL, str(TTS_STABILITY), str(TTS_SIMILARITY))).encode("utf-8")).hexdigest()[:12]
    path = BASE / "assets" / ("greeting-%s.mp3" % tag)
    if not path.is_file():
        audio = speak(load_env()["ELEVENLABS_API_KEY"], GREETING, NEUTRAL)
        tmp = path.with_suffix(".tmp")
        tmp.write_bytes(audio)
        tmp.replace(path)
    return path.read_bytes()


def clean_history(history):
    if not isinstance(history, list) or len(history) > MAX_HISTORY:
        raise ValueError("invalid history")
    for item in history:
        if (
            not isinstance(item, dict)
            or set(item) != {"role", "content"}
            or item["role"] not in ("user", "assistant")
            or not isinstance(item["content"], str)
            or len(item["content"]) > MAX_TRANSCRIPT_CHARS
        ):
            raise ValueError("invalid history")
    return history


def stream_reply(payload, bundle=None, lock=None, conv_state=None):
    transcript = payload.get("transcript", "")
    if not isinstance(transcript, str) or len(transcript) > MAX_TRANSCRIPT_CHARS:
        raise ValueError("invalid transcript")
    version = selected_version(payload)
    reply_model_choice = str(payload.get("submodel") or "").lower()
    demo_probe = payload.get("demo_probe")
    text_led = (demo_probe == "text_box")
    if demo_probe == "text_box":
        wav_bytes = sample_probe_wav("voice")
    elif demo_probe in ("voice", "ood_noise", "ood_silence"):
        wav_bytes = sample_probe_wav(demo_probe)
    elif payload.get("prediction") and isinstance(payload["prediction"], dict) and payload["prediction"].get("wav_base64"):
        wav_bytes, _ = decode_wav(payload["prediction"]["wav_base64"], min_seconds=0.8)
    elif payload.get("audio_base64"):
        wav_bytes, _ = decode_wav(payload["audio_base64"], min_seconds=0.25)
    else:
        wav_bytes = sample_probe_wav("voice")
        text_led = True

    if not transcript.strip() and demo_probe not in ("ood_noise", "ood_silence"):
        raise ValueError("transcript must be non-empty text")

    trait = payload.get("trait")
    if trait is not None and trait not in PERSONAS:
        raise ValueError("unknown trait")
    history = clean_history(payload.get("history", []))
    keys = load_env()
    if not keys.get("OPENAI_API_KEY") and not keys.get("DEEPSEEK_API_KEY"):
        raise ValueError("reply service is not configured")

    pred_text = (payload.get("prediction") or {}).get("transcript") if isinstance(payload.get("prediction"), dict) else transcript
    pred_text = "" if demo_probe == "ood_silence" else (pred_text if isinstance(pred_text, str) else transcript)
    if payload.get("reset_rl") and conv_state is not None:
        conv_state["rl_memory"] = {}
    rl_mem = (conv_state or {}).get("rl_memory", {})
    result = None
    events = []
    try:
        result = predict_unified_window(
            bundle, lock, wav_bytes, pred_text.strip(),
            version=version, normalize_live=(demo_probe not in ("ood_noise", "ood_silence")),
            rl_memory=rl_mem, text_led=text_led,
        )
        if version == "4" and "rl_memory" in result:
            if conv_state is not None:
                conv_state["rl_memory"] = result.pop("rl_memory")
            else:
                result.pop("rl_memory", None)
        if version == "2" and reply_model_choice == "v1" and "v1" in result.get("comparison", {}):
            chosen_lead = result["comparison"]["v1"]["leading_trait"]
            result["scores"] = result["comparison"]["v1"]["scores"]
            result["leading_trait"] = chosen_lead
            result["model"] = "v1 · Gated ResMLP"
            result["active_submodel"] = "v1"
        else:
            chosen_lead = result["leading_trait"]
            result["active_submodel"] = f"v{version}"
        if version == "4":
            trait = chosen_lead # RL explicitly decides Neutral vs Trait!
        elif version == "3" and not result.get("ood", {}).get("in_distribution", True):
            trait = None # Generative OOD safety gate forces Neutral!
        else:
            trait = chosen_lead # Fresh prediction for this turn (None => Neutral)
        result["applied_trait"] = trait
        result["prompt_mode"] = trait if trait else "neutral"
        events.append({"prediction": result})
    except Exception:
        traceback.print_exc()

    persona = PERSONAS.get(trait, NEUTRAL)
    spoken_user = transcript.strip() or "(unfamiliar background noise detected)"
    messages = build_messages(spoken_user, persona, history, version, result=result, applied_trait=trait)
    mute_tts = bool(payload.get("text_only", False))
    return prediction_reply(events, keys, messages, persona, mute_tts=mute_tts)


def prediction_reply(events, keys, messages, persona, mute_tts=False):
    yield from events
    yield from reply_items(keys, messages, persona, mute_tts=mute_tts)


def reply_items(keys, messages, persona, mute_tts=False):
    if mute_tts or not keys.get("ELEVENLABS_API_KEY"):
        try:
            for sentence in split_sentences(stream_llm(keys, messages)):
                sentence = UNKNOWN_MARKUP.sub("", sentence).strip()
                if ALL_TAGS.sub("", sentence).strip():
                    yield {"text": sentence, "tags": ALL_TAGS.findall(sentence)}
        except Exception as error:
            print("reply failed: %s" % error, file=sys.stderr)
            yield {"error": "reply service failed"}
        return
    pending = queue.Queue()
    with ThreadPoolExecutor(max_workers=2) as pool:
        def produce():
            previous = ""
            try:
                for sentence in split_sentences(stream_llm(keys, messages)):
                    sentence = UNKNOWN_MARKUP.sub("", sentence).strip()
                    if ALL_TAGS.sub("", sentence).strip():
                        chunks = queue.Queue()
                        pool.submit(stream_speech, keys["ELEVENLABS_API_KEY"], sentence, persona, previous[-300:], chunks)
                        pending.put((sentence, chunks))
                        previous = (previous + " " + sentence).strip()
            except (OSError, HTTPException, KeyError, IndexError, TypeError, ValueError, RuntimeError) as error:
                print("reply failed: %s" % error, file=sys.stderr)
                pending.put(("", None))
            pending.put(None)
        threading.Thread(target=produce, daemon=True).start()
        while True:
            item = pending.get()
            if item is None:
                break
            sentence, chunks = item
            if chunks is None:
                yield {"error": "reply service failed"}
                continue
            yield {"text": sentence, "tags": ALL_TAGS.findall(sentence)}
            while True:
                chunk = chunks.get()
                if chunk is None:
                    break
                if isinstance(chunk, Exception):
                    yield {"speech_error": str(chunk)}
                    break
                yield {"pcm": base64.b64encode(chunk).decode("ascii")}


class DemoHandler(BaseHTTPRequestHandler):
    server_version = "MomoUnifiedDemo/2.0"

    def log_message(self, fmt, *args):
        if not getattr(self.server, "quiet", False):
            sys.stderr.write("[live-demo] " + (fmt % args) + "\n")

    def end_headers(self):
        if self.headers.get("Origin") == ALLOWED_ORIGIN:
            self.send_header("Access-Control-Allow-Origin", ALLOWED_ORIGIN)
            self.send_header("Access-Control-Allow-Headers", "Content-Type, X-Demo-Key, X-Conversation")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Expose-Headers", "X-Greeting")
            self.send_header("Vary", "Origin")
        super().end_headers()

    def require_key(self):
        if getattr(self.server, "_self_check_bypass", False) or key_is_valid(self.headers.get("X-Demo-Key", ""), self.server.public):
            return True
        self.send_json(HTTPStatus.UNAUTHORIZED, {"status": "error", "error": "invalid access key"})
        return False

    def open_conversation(self):
        expires = int(time.time()) + 3600
        token = secrets.token_hex(32)
        with self.server.limit_lock:
            now = time.time()
            self.server.conversations = {k: v for k, v in self.server.conversations.items() if v["expires"] > now}
            self.server.conversations[token] = {"expires": expires, "rl_memory": {}}
        self.send_json(HTTPStatus.OK, {"conversation": token, "expires": expires})

    def get_conversation(self):
        token = self.headers.get("X-Conversation", "")
        with self.server.limit_lock:
            entry = self.server.conversations.get(token)
            if entry and entry["expires"] > time.time():
                return entry
        return None

    def close_conversation(self):
        if self.headers.get("Content-Length") != "64":
            self.send_json(HTTPStatus.BAD_REQUEST, {"error": "invalid conversation"})
            return
        token = self.rfile.read(64).decode("ascii", errors="replace")
        with self.server.limit_lock:
            self.server.conversations.pop(token, None)
        self.send_response(HTTPStatus.NO_CONTENT)
        self.end_headers()

    def within_limits(self):
        server = self.server
        with server.limit_lock:
            now = time.time()
            day = int(now // 86400)
            if day != server.limit_day:
                server.limit_day = day
                server.day_calls = 0
            server.recent_calls = [m for m in server.recent_calls if now - m < 60]
            if len(server.recent_calls) < MAX_CALLS_PER_MINUTE and server.day_calls < MAX_CALLS_PER_DAY:
                server.recent_calls.append(now)
                server.day_calls += 1
                return True
        self.send_json(HTTPStatus.TOO_MANY_REQUESTS, {"status": "error", "error": "demo limit reached, try again later"})
        return False

    def do_OPTIONS(self):
        self.send_response(HTTPStatus.NO_CONTENT)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def send_json(self, status, payload):
        body = json.dumps(payload, allow_nan=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = urlsplit(self.path).path
        if path == "/favicon.ico":
            self.send_response(HTTPStatus.NO_CONTENT)
            self.end_headers()
            return
        if path == "/versions":
            if not self.require_key():
                return
            self.send_json(HTTPStatus.OK, {"versions": VERSIONS})
            return
        if path == "/benchmark":
            if not self.require_key():
                return
            data = json.loads(BENCHMARK_PATH.read_text(encoding="utf-8")) if BENCHMARK_PATH.is_file() else {}
            self.send_json(HTTPStatus.OK, data)
            return
        if path == "/check":
            if self.require_key():
                self.send_json(HTTPStatus.OK, {"status": "ok"})
            return
        if path == "/greeting":
            if not self.require_key():
                return
            try:
                body = greeting_audio()
            except Exception as error:
                print("greeting failed: %s" % error, file=sys.stderr)
                self.send_json(HTTPStatus.BAD_GATEWAY, {"status": "error", "error": "greeting failed"})
                return
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "audio/mpeg")
            self.send_header("X-Greeting", GREETING)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)
            return
        if path in ASSET_PATHS:
            body = (PAGE_PATH.parent / path.lstrip("/")).read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "image/webp")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if path not in ("/", "/live_demo.html"):
            self.send_json(HTTPStatus.NOT_FOUND, {"status": "error", "error": "not found"})
            return
        body = PAGE_PATH.read_bytes()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        route = urlsplit(self.path).path
        if route == "/conversation/close":
            self.close_conversation()
            return
        if route == "/conversation":
            if self.require_key():
                self.open_conversation()
            return
        if route not in ("/predict", "/reply"):
            self.send_json(HTTPStatus.NOT_FOUND, {"status": "error", "error": "not found"})
            return
        if not self.require_key():
            return
        conv_state = self.get_conversation() if route == "/reply" else None
        if route == "/reply" and conv_state is None:
            self.send_json(HTTPStatus.GONE, {"error": "Conversation expired. Start a new conversation."})
            return
        if not self.within_limits():
            return
        if not self.headers.get("Content-Type", "").lower().startswith("application/json"):
            self.send_json(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, {"status": "error", "error": "Content-Type must be application/json"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            self.send_json(HTTPStatus.BAD_REQUEST, {"status": "error", "error": "invalid Content-Length"})
            return
        if length <= 0 or length > MAX_REQUEST_BYTES:
            self.send_json(HTTPStatus.BAD_REQUEST, {"status": "error", "error": "invalid body size"})
            return
        body = self.rfile.read(length)
        try:
            payload = json.loads(body.decode("utf-8"))
        except Exception:
            self.send_json(HTTPStatus.BAD_REQUEST, {"status": "error", "error": "body is not valid JSON"})
            return
        if not isinstance(payload, dict):
            self.send_json(HTTPStatus.BAD_REQUEST, {"status": "error", "error": "body must be a JSON object"})
            return

        if route == "/reply":
            try:
                items = stream_reply(payload, self.server.bundle, self.server.inference_lock, conv_state=conv_state)
            except ValueError as error:
                self.send_json(HTTPStatus.BAD_REQUEST, {"status": "error", "error": str(error)})
                return
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "application/x-ndjson")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            try:
                for item in items:
                    self.wfile.write(json.dumps(item).encode("utf-8") + b"\n")
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                items.close()
            return

        # Direct /predict route (also supports instant UI version toggle re-evaluation!)
        transcript = str(payload.get("transcript", "")).strip()
        try:
            version = selected_version(payload)
            demo_probe = payload.get("demo_probe")
            text_led = (demo_probe == "text_box")
            if demo_probe == "text_box":
                wav_bytes = sample_probe_wav("voice")
                norm_live = True
            elif demo_probe in ("voice", "ood_noise", "ood_silence"):
                wav_bytes = sample_probe_wav(demo_probe)
                norm_live = (demo_probe == "voice")
            elif payload.get("wav_base64"):
                wav_bytes, _ = decode_wav(payload.get("wav_base64"), min_seconds=0.25)
                norm_live = bool(payload.get("normalize_live", True))
            else:
                wav_bytes = sample_probe_wav("voice")
                norm_live = True
                text_led = True
            result = predict_unified_window(
                self.server.bundle, self.server.inference_lock, wav_bytes, transcript,
                version=version, normalize_live=norm_live, rl_memory=payload.get("rl_memory"), text_led=text_led,
            )
            if version == "3" and not result.get("ood", {}).get("in_distribution", True):
                result["applied_trait"] = None
            else:
                result["applied_trait"] = result.get("leading_trait")
            result["prompt_mode"] = result["applied_trait"] or "neutral"
            result["active_submodel"] = f"v{version}"
        except ValueError as error:
            self.send_json(HTTPStatus.BAD_REQUEST, {"status": "error", "error": str(error)})
            return
        except Exception:
            traceback.print_exc()
            self.send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"status": "error", "error": "prediction failed"})
            return
        self.send_json(HTTPStatus.OK, result)


def make_server(port, quiet=False, public=False):
    server = ThreadingHTTPServer((HOST, port), DemoHandler)
    server.daemon_threads = True
    server.conversations = {}
    server.public = public
    server.quiet = quiet
    server.inference_lock = threading.Lock()
    server.limit_lock = threading.Lock()
    server.limit_day = 0
    server.day_calls = 0
    server.recent_calls = []
    server.bundle = momo_unified.load_unified_bundle()
    return server


def self_check():
    server = make_server(0, quiet=True, public=False)
    server._self_check_bypass = True
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        import http.client
        def req(method, path, body=None, headers=None):
            c = http.client.HTTPConnection(HOST, port, timeout=60)
            c.request(method, path, body=body, headers=headers or {})
            r = c.getresponse()
            data = r.read()
            c.close()
            return r.status, data

        assert req("GET", "/")[0] == 200
        st_v, vdata = req("GET", "/versions")
        assert st_v == 200 and len(json.loads(vdata)["versions"]) == 4
        st, bdata = req("GET", "/benchmark")
        assert st == 200 and "v2_cnn" in json.loads(bdata)
        for v in ("1", "2", "3", "4"):
            payload = json.dumps({"version": v, "demo_probe": "voice", "transcript": "I love exploring creative ideas and collaborating warmly."}).encode()
            st, out = req("POST", "/predict", payload, {"Content-Type": "application/json"})
            assert st == 200, f"v{v} failed: {st} {out}"
            res = json.loads(out)
            assert set(res["scores"]) == set(TRAITS)
            print(f"self-check v{v}: {res['model']:22s} | {res['inference_ms']:5.1f} ms | lead={res['leading_trait']}")
        # Verify OOD noise rejection on v3 & v4
        for v in ("3", "4"):
            payload = json.dumps({"version": v, "demo_probe": "ood_noise", "transcript": ""}).encode()
            st, out = req("POST", "/predict", payload, {"Content-Type": "application/json"})
            assert st == 200
            res = json.loads(out)
            assert res["ood"]["in_distribution"] is False, f"v{v} should flag OOD!"
            if v == "4":
                assert res["rl"]["action"] == "neutral", "v4 RL should fall back to Neutral on OOD!"
            print(f"self-check v{v} OOD: in_dist={res['ood']['in_distribution']} ratio={res['ood']['ratio']}x")
        print("ALL SELF-CHECKS PASSED!")
    finally:
        server.shutdown()
        server.server_close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--public", action="store_true")
    parser.add_argument("--self-check", action="store_true")
    args = parser.parse_args()
    if args.self_check:
        self_check()
        return
    server = make_server(args.port, public=args.public)
    print("Momo unified demo listening on http://%s:%d/" % (HOST, args.port), flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
