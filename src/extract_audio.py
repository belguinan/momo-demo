import argparse
import csv
import json
import os
import platform
import shutil
import subprocess
import tempfile
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torchaudio
from scipy.io import wavfile

BASE = Path(__file__).resolve().parent
RAW = BASE / "data" / "raw"
FEATURE_DIR = BASE / "data" / "audio_features"
REPO = "yeray142/first-impressions-v2"
TREE_API = "https://huggingface.co/api/datasets/%s/tree/main" % REPO
RESOLVE = "https://huggingface.co/datasets/%s/resolve/main/" % REPO
SPLITS = ("train", "validation", "test")
USER_AGENT = "coursework-feature-extraction/1.0"

SR = 16000
N_FFT = 400
HOP = 160
WIN = 400
N_MFCC = 40
N_MELS = 40
N_DELTA = 2
STATS = ("mean", "std", "min", "max", "p10", "p90")
CHECKPOINT_EVERY = 25
DOWNLOAD_ATTEMPTS = 3
FFMPEG_ATTEMPTS = 2
FRAME_RATE = SR / float(HOP)

MFCC_TRANSFORM = torchaudio.transforms.MFCC(
    sample_rate=SR,
    n_mfcc=N_MFCC,
    melkwargs={"n_fft": N_FFT, "win_length": WIN, "hop_length": HOP, "n_mels": N_MELS, "power": 2.0, "center": True},
)
MEL_TRANSFORM = torchaudio.transforms.MelSpectrogram(
    sample_rate=SR, n_fft=N_FFT, win_length=WIN, hop_length=HOP, n_mels=N_MELS, power=2.0, center=True
)
WINDOW = np.hanning(WIN).astype(np.float64)
FREQUENCIES = np.fft.rfftfreq(N_FFT, 1.0 / SR)

torch.set_num_threads(1)


def split_names(split):
    with open(RAW / ("transcription_%s.csv" % split), newline="", encoding="utf-8") as handle:
        names = [row["file_name"] for row in csv.DictReader(handle)]
    if not names:
        raise AssertionError("%s has no transcription names" % split)
    return names


def request_bytes(url, timeout):
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read(), response.headers.get("Link", "")


def with_retries(action, attempts):
    for attempt in range(1, attempts + 1):
        try:
            return action()
        except Exception:
            if attempt == attempts:
                raise
            time.sleep(2 ** (attempt - 1))


def tree_paths(split):
    paths = {}
    url = "%s/%s?recursive=true&limit=1000" % (TREE_API, split)
    while url:
        payload, link = with_retries(lambda: request_bytes(url, 60), DOWNLOAD_ATTEMPTS)
        for entry in json.loads(payload.decode("utf-8")):
            if entry.get("type") == "file":
                paths[Path(entry["path"]).name] = entry["path"]
        url = None
        for part in link.split(","):
            if 'rel="next"' in part and "<" in part and ">" in part:
                url = part.split("<", 1)[1].split(">", 1)[0]
    if not paths:
        raise AssertionError("tree listing for %s is empty" % split)
    return paths


def download(repo_path, target):
    url = RESOLVE + urllib.parse.quote(repo_path)
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=180) as response, open(target, "wb") as handle:
        shutil.copyfileobj(response, handle, 1 << 20)
    if target.stat().st_size == 0:
        raise RuntimeError("empty download for %s" % repo_path)


def to_wav(source, target):
    command = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(source),
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(SR),
        "-c:a",
        "pcm_s16le",
        str(target),
    ]
    completed = subprocess.run(command, capture_output=True, text=True, timeout=300)
    if completed.returncode != 0 or not target.exists():
        raise RuntimeError("ffmpeg: %s" % completed.stderr.strip()[:300])


def read_wav(path):
    rate, data = wavfile.read(path)
    if rate != SR:
        raise AssertionError("unexpected sample rate %d" % rate)
    if data.dtype == np.int16:
        samples = data.astype(np.float32) / 32768.0
    elif data.dtype == np.int32:
        samples = data.astype(np.float32) / 2147483648.0
    elif data.dtype == np.uint8:
        samples = (data.astype(np.float32) - 128.0) / 128.0
    else:
        samples = data.astype(np.float32)
    if samples.ndim > 1:
        samples = samples.mean(axis=1)
    return np.ascontiguousarray(samples, dtype=np.float32)


def frames(samples):
    if samples.size < N_FFT:
        samples = np.pad(samples, (0, N_FFT - samples.size))
    padded = np.pad(samples.astype(np.float64), (N_FFT // 2, N_FFT // 2), mode="reflect")
    return np.lib.stride_tricks.sliding_window_view(padded, N_FFT)[::HOP]


def summarise(block):
    values = np.asarray(block, dtype=np.float64)
    if values.ndim == 1:
        values = values[:, None]
    if values.shape[0] == 0:
        raise AssertionError("empty frame series")
    return np.concatenate(
        [
            values.mean(axis=0),
            values.std(axis=0),
            values.min(axis=0),
            values.max(axis=0),
            np.percentile(values, 10, axis=0),
            np.percentile(values, 90, axis=0),
        ]
    )


def stat_names(prefix, count):
    return ["%s_%d_%s" % (prefix, index, stat) for stat in STATS for index in range(count)]


def series_names():
    names = []
    for prefix, count in (
        ("mfcc", N_MFCC),
        ("delta", N_MFCC),
        ("delta2", N_MFCC),
        ("logmel", N_MELS),
    ):
        names.extend("%s_%d" % (prefix, index) for index in range(count))
    names.extend(["rms_0", "zcr_0", "centroid_0", "rolloff_0"])
    return names


def feature_names():
    block = series_names()
    frame_names = ["%s_%s" % (name, stat) for stat in STATS for name in block]
    return frame_names + stat_names("pitch", 1) + ["voiced_ratio", "pause_ratio", "pause_count", "duration"]


def extract(wav_path):
    samples = read_wav(wav_path)
    signal = torch.from_numpy(samples)
    mfcc = MFCC_TRANSFORM(signal.unsqueeze(0))
    delta = torchaudio.functional.compute_deltas(mfcc, win_length=5)
    delta2 = torchaudio.functional.compute_deltas(delta, win_length=5)
    logmel = torch.log(MEL_TRANSFORM(signal.unsqueeze(0)).clamp(min=1e-10))
    spectral = frames(samples)
    magnitude = np.abs(np.fft.rfft(spectral * WINDOW, axis=1))
    power = magnitude ** 2
    total = power.sum(axis=1)
    total = np.where(total > 0, total, 1.0)
    rms = np.sqrt((spectral ** 2).mean(axis=1))
    zcr = np.mean(np.abs(np.diff(np.sign(spectral), axis=1)), axis=1) / 2.0
    centroid = (power * FREQUENCIES).sum(axis=1) / total
    cumulative = np.cumsum(power, axis=1) / total[:, None]
    rolloff = FREQUENCIES[np.argmax(cumulative >= 0.85, axis=1)]
    f0 = torchaudio.functional.detect_pitch_frequency(
        signal.unsqueeze(0), SR, freq_low=60, freq_high=400
    ).squeeze(0).numpy()
    f0 = np.nan_to_num(f0.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    frame_total = min(
        mfcc.shape[-1], delta.shape[-1], logmel.shape[-1], spectral.shape[0], rms.shape[0]
    )
    if frame_total < 1:
        raise AssertionError("no frames")
    if f0.size >= 2 and f0.size != frame_total:
        f0 = np.interp(np.linspace(0.0, 1.0, frame_total), np.linspace(0.0, 1.0, f0.size), f0)
    elif f0.size != frame_total:
        f0 = np.resize(f0, frame_total)
    mfcc_block = mfcc[0, :, :frame_total].T.numpy().astype(np.float64)
    delta_block = delta[0, :, :frame_total].T.numpy().astype(np.float64)
    delta2_block = delta2[0, :, :frame_total].T.numpy().astype(np.float64)
    logmel_block = logmel[0, :, :frame_total].T.numpy().astype(np.float64)
    spectral_block = np.stack(
        [rms[:frame_total], zcr[:frame_total], centroid[:frame_total], rolloff[:frame_total]], axis=1
    )
    block = np.concatenate([mfcc_block, delta_block, delta2_block, logmel_block, spectral_block], axis=1)
    frame_vector = summarise(block)
    level_db = 20.0 * np.log10(rms[:frame_total] + 1e-8)
    threshold = level_db.max() - 35.0
    silent = level_db < threshold
    f0 = np.where(silent, 0.0, f0[:frame_total])
    voiced = f0 > 0.0
    voiced_values = f0[voiced]
    pitch_block = voiced_values if voiced_values.size else np.zeros(1, dtype=np.float64)
    pitch_vector = summarise(pitch_block)
    pause_ratio = float(silent.mean())
    pause_count = 0
    run = 0
    for flag in silent:
        if flag:
            run += 1
        else:
            if run >= 10:
                pause_count += 1
            run = 0
    if run >= 10:
        pause_count += 1
    scalars = np.array(
        [
            float(voiced.mean()),
            pause_ratio,
            float(pause_count),
            float(samples.size) / float(SR),
        ],
        dtype=np.float64,
    )
    vector = np.concatenate([frame_vector, pitch_vector, scalars]).astype(np.float32)
    if vector.size != len(feature_names()):
        raise AssertionError("feature length changed")
    if not np.isfinite(vector).all():
        raise AssertionError("non-finite features")
    return vector


def process(name, repo_path):
    started = time.perf_counter()
    workdir = Path(tempfile.mkdtemp(prefix="fiv2_clip_"))
    source = workdir / "clip.mp4"
    wav = workdir / "clip.wav"
    try:
        with_retries(lambda: download(repo_path, source), DOWNLOAD_ATTEMPTS)
        with_retries(lambda: to_wav(source, wav), FFMPEG_ATTEMPTS)
        vector = extract(wav)
        disk_bytes = source.stat().st_size + wav.stat().st_size
        return vector, time.perf_counter() - started, disk_bytes
    finally:
        shutil.rmtree(workdir, ignore_errors=True)


def read_existing(path):
    if not path.exists():
        return {}, []
    with np.load(path, allow_pickle=False) as payload:
        names = [str(value) for value in payload["names"]]
        matrix = payload["features"]
        stored = [str(value) for value in payload["feature_names"]]
    rows = {name: matrix[index] for index, name in enumerate(names)}
    return rows, stored


def write_checkpoint(path, rows, names):
    if not rows:
        return
    known = set(names)
    ordered = [name for name in names if name in rows] + [name for name in rows if name not in known]
    matrix = np.stack([rows[name] for name in ordered]).astype(np.float32)
    temporary = path.with_suffix(".tmp.npz")
    np.savez_compressed(
        temporary,
        names=np.array(ordered),
        features=matrix,
        feature_names=np.array(feature_names()),
    )
    os.replace(temporary, path)


def read_failures(path):
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8")).get("failures", {})


def write_failures(path, split, failures):
    payload = {
        "split": split,
        "updated": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "failures": failures,
    }
    temporary = path.with_suffix(".tmp.json")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=SPLITS, default="train")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--workers", type=int, default=6)
    arguments = parser.parse_args()
    if arguments.workers < 1:
        raise SystemExit("--workers must be positive")
    if arguments.limit is not None and arguments.limit < 1:
        raise SystemExit("--limit must be positive")

    FEATURE_DIR.mkdir(parents=True, exist_ok=True)
    split = arguments.split
    target = FEATURE_DIR / ("%s.npz" % split)
    failure_path = FEATURE_DIR / ("failed_%s.json" % split)

    all_names = split_names(split)
    selected = all_names[: arguments.limit] if arguments.limit else all_names
    rows, stored_names = read_existing(target)
    if stored_names and stored_names != feature_names():
        raise AssertionError("existing checkpoint uses a different feature layout")
    failures = read_failures(failure_path)
    pending = [name for name in selected if name not in rows]
    skipped = len(selected) - len(pending)
    print("%s: %d selected, %d finished, %d pending, %d workers" % (split, len(selected), skipped, len(pending), arguments.workers))
    if not pending:
        print("nothing to do")
        return

    resolved = tree_paths(split)
    missing = [name for name in pending if name not in resolved]
    if missing:
        for name in missing:
            failures[name] = {"reason": "not present in repository tree", "attempts": 1}
            pending.remove(name)
        write_failures(failure_path, split, failures)
        print("missing from tree:", len(missing))

    started = time.perf_counter()
    durations = []
    disk_peak = 0
    completed = 0
    failed = 0
    checkpoint_rows = dict(rows)

    with ThreadPoolExecutor(max_workers=arguments.workers) as pool:
        futures = {pool.submit(process, name, resolved[name]): name for name in pending}
        try:
            for future in as_completed(futures):
                name = futures[future]
                try:
                    vector, seconds, disk_bytes = future.result()
                except Exception as error:
                    failures[name] = {"reason": str(error)[:400], "attempts": DOWNLOAD_ATTEMPTS}
                    failed += 1
                    write_failures(failure_path, split, failures)
                else:
                    checkpoint_rows[name] = vector
                    rows[name] = vector
                    durations.append(seconds)
                    disk_peak = max(disk_peak, disk_bytes)
                    completed += 1
                    failures.pop(name, None)
                done = completed + failed
                if done % 5 == 0 or done == len(pending):
                    elapsed = time.perf_counter() - started
                    rate = (completed / elapsed * 60.0) if elapsed > 0 else 0.0
                    print(
                        "done %d/%d failures %d %.1f clips/min"
                        % (done, len(pending), failed, rate),
                        flush=True,
                    )
                if done % CHECKPOINT_EVERY == 0:
                    write_checkpoint(target, checkpoint_rows, all_names)
        finally:
            write_checkpoint(target, checkpoint_rows, all_names)
            write_failures(failure_path, split, failures)

    elapsed = time.perf_counter() - started
    mean_seconds = float(np.mean(durations)) if durations else 0.0
    print("processed %d failures %d skipped %d" % (completed, failed, skipped))
    print("seconds per clip %.3f clips per minute %.2f" % (mean_seconds, 60.0 / mean_seconds if mean_seconds else 0.0))
    print("disk peak %.2f MB" % (disk_peak / 1e6))
    print("features %d" % len(feature_names()))
    print("checkpoint %s" % target)


if __name__ == "__main__":
    main()
