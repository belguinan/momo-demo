import argparse
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from scipy.io import wavfile

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))
import extract_audio
import profile_mlp
import text_mlp

BUNDLE_PATH = profile_mlp.MODEL
MIN_SECONDS = 5.0
BAND_HALF_WIDTH = 0.05
BAND_LABELS = ("below_average", "near_average", "above_average")
TRAITS = text_mlp.TRAITS
DISCLAIMER = (
    "Scores are apparent impressions inferred from a short audio clip and its transcript, "
    "not measurements of the person's true personality."
)
STYLE_PHRASES = {
    "openness": {
        "above_average": "offer one fresh option and explain the idea briefly",
        "near_average": "balance a familiar answer with one small new option",
        "below_average": "keep the reply concrete, familiar and step by step",
    },
    "conscientiousness": {
        "above_average": "state the next action, owner and deadline explicitly",
        "near_average": "summarise the next action and confirm it once",
        "below_average": "keep the structure light and confirm only the essential step",
    },
    "extraversion": {
        "above_average": "use a lively opening and invite a short exchange",
        "near_average": "stay friendly and offer a choice of channel",
        "below_average": "be calm, direct and avoid pressure to talk",
    },
    "agreeableness": {
        "above_average": "acknowledge the customer's point before proposing a solution",
        "near_average": "stay courteous and neutral while proposing the solution",
        "below_average": "stay factual and avoid implying agreement you cannot keep",
    },
    "neuroticism": {
        "above_average": "give a clear next step and follow the customer’s stated preference",
        "near_average": "confirm the situation plainly and avoid unnecessary alarm",
        "below_average": "keep the tone matter of fact and move to the solution",
    },
}


def band_for(score, center):
    if score < center - BAND_HALF_WIDTH:
        return BAND_LABELS[0]
    if score > center + BAND_HALF_WIDTH:
        return BAND_LABELS[2]
    return BAND_LABELS[1]


def load_bundle():
    if not BUNDLE_PATH.exists():
        raise FileNotFoundError("missing frozen fusion bundle: %s" % BUNDLE_PATH)
    return profile_mlp.load_model(BUNDLE_PATH)


def prepare_audio(audio_path):
    if audio_path is None or not str(audio_path).strip():
        raise ValueError("audio path is empty")
    path = Path(audio_path).expanduser()
    if path.suffix.lower() not in (".wav", ".mp4"):
        raise ValueError("audio must be a .wav or .mp4 file")
    if not path.is_file():
        raise FileNotFoundError("audio file not found: %s" % path)
    return path


def reply_style(bands):
    parts = [STYLE_PHRASES[trait][bands[trait]] for trait in TRAITS]
    return "Suggested reply style: " + "; ".join(parts) + "."


def predict(audio_path, transcript):
    path = prepare_audio(audio_path)
    if not isinstance(transcript, str) or not transcript.strip():
        raise ValueError("transcript is empty")
    bundle = load_bundle()
    with tempfile.TemporaryDirectory(prefix="personality_pipeline_") as workdir:
        wav = Path(workdir) / "clip.wav"
        extract_audio.to_wav(path, wav)
        samples = extract_audio.read_wav(wav)
        duration = float(samples.size) / float(extract_audio.SR)
        if duration < MIN_SECONDS:
            raise ValueError(
                "clip is %.2f s; at least %.1f s is required" % (duration, MIN_SECONDS)
            )
        raw_audio = extract_audio.extract(wav).reshape(1, -1)
    prediction = np.asarray(
        profile_mlp.predict(bundle, [transcript], raw_audio), dtype=np.float64
    )[0]
    scores = {
        trait: float(np.clip(prediction[index], 0.0, 1.0))
        for index, trait in enumerate(TRAITS)
    }
    centers = {
        trait: float(bundle["target_means"][index]) for index, trait in enumerate(TRAITS)
    }
    bands = {trait: band_for(scores[trait], centers[trait]) for trait in TRAITS}
    return {
        "status": "ok",
        "audio": str(path),
        "duration_seconds": round(duration, 3),
        "scores": scores,
        "bands": bands,
        "band_rule": "below or above the frozen train mean by more than %.2f, otherwise near average"
        % BAND_HALF_WIDTH,
        "band_centers": centers,
        "reply_style_suggestion": {
            "text": reply_style(bands),
            "editable": True,
            "note": "Edit or ignore this suggestion; it does not establish a preferred reply style.",
        },
        "disclaimer": DISCLAIMER,
    }


def self_check():
    rate = extract_audio.SR
    seconds = 6.0
    time_axis = np.arange(int(rate * seconds), dtype=np.float64) / rate
    carrier = np.sin(2.0 * np.pi * 180.0 * time_axis)
    envelope = 0.55 + 0.45 * np.sin(2.0 * np.pi * 0.7 * time_axis)
    signal = 0.25 * carrier * envelope
    with tempfile.TemporaryDirectory(prefix="personality_pipeline_check_") as workdir:
        valid = Path(workdir) / "probe.wav"
        wavfile.write(valid, rate, (signal * 32767.0).astype(np.int16))
        result = predict(valid, "This is a synthetic self check of the reply style pipeline.")
        short = Path(workdir) / "short.wav"
        wavfile.write(short, rate, (signal[: int(rate * 1.5)] * 32767.0).astype(np.int16))
        rejected_short = False
        try:
            predict(short, "This clip is too short for the pipeline.")
        except ValueError:
            rejected_short = True
    assert set(result["scores"]) == set(TRAITS)
    assert all(0.0 <= value <= 1.0 for value in result["scores"].values())
    assert all(value in BAND_LABELS for value in result["bands"].values())
    assert result["reply_style_suggestion"]["editable"] is True
    assert "not measurements" in result["disclaimer"]
    assert rejected_short
    return {
        "status": "ok",
        "checks": 6,
        "duration_seconds": result["duration_seconds"],
        "scores": result["scores"],
        "bands": result["bands"],
        "reply_style_suggestion": result["reply_style_suggestion"],
        "disclaimer": result["disclaimer"],
        "short_clip_rejected": rejected_short,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("audio", nargs="?")
    parser.add_argument("transcript", nargs="?")
    parser.add_argument("--self-check", action="store_true")
    arguments = parser.parse_args()
    if arguments.self_check:
        print(json.dumps(self_check(), indent=2))
        return
    if not arguments.audio or arguments.transcript is None:
        parser.error("audio path and transcript are required")
    try:
        result = predict(arguments.audio, arguments.transcript)
    except (ValueError, FileNotFoundError) as error:
        raise SystemExit(str(error))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
