r"""Time VoxTurn end-of-turn decisions on CPU, using Fish TTS clips as simulated user speech.

Research only. VoxTurn is CC BY-NC 4.0: never add it (or this script's deps) to a package.
Run it from its own venv, outside the repo's uv environment:

    uv venv /tmp/voxturn-venv --python 3.12
    uv pip install --python /tmp/voxturn-venv/bin/python \
        --index-url https://download.pytorch.org/whl/cpu torch
    uv pip install --python /tmp/voxturn-venv/bin/python \
        "transformers>=5" peft safetensors huggingface_hub scipy soundfile numpy "fish-audio-sdk>=1.9,<2"
    /tmp/voxturn-venv/bin/python -I scripts/experiments/voxturn_bench.py --env-file .env --out /tmp/voxturn

Steps: synthesise a few varied utterances with Fish TTS (FISH_API_KEY, FISH_VOICE_ID from env
or --env-file), resample to 16 kHz mono with 300 ms of trailing silence (the moment a detector
would decide), save them as WAVs, then time VoxTurn's cold load and warm per-decision latency at
several torch thread counts, and record every head's probabilities per clip. It also reports
the bytes per turn and per minute of 16 kHz WAV against a .jsonl turn line. Writes
results.json and report.md into --out.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import sys
import time
from pathlib import Path

import numpy as np

SR = 16_000
TAIL_S = 0.3
QUESTIONS = ["eot", "resume", "state4", "invalid"]

CLIPS = {
    "complete_short": "Okay, let's ship it.",
    "complete_long": "I pushed the fix for the daemon restart, and the tests all pass on my machine now.",
    "question": "Can you check whether the Windows build is still failing?",
    "trail_um": "So I was thinking, um...",
    "trail_and": "I want the plugin to start the daemon, and then",
    "mid_list": "We need three things: the release, the docs, and",
    "backchannel": "Yeah.",
    "question_long": "What do you think, should we make barge-in the default, or keep it as a setting for now?",
}


def load_env(path: str | None) -> None:
    if not path or not Path(path).is_file():
        return
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        v = v.split(" #", 1)[0].strip().strip('"').strip("'")
        if v and not os.environ.get(k):
            os.environ[k] = v


def resample(x: np.ndarray, sr: int) -> np.ndarray:
    if x.ndim > 1:
        x = x.mean(axis=1)
    if sr == SR:
        return x.astype(np.float32)
    from math import gcd

    from scipy.signal import resample_poly

    g = gcd(sr, SR)
    return resample_poly(x, SR // g, sr // g).astype(np.float32)


def synth(out: Path, voice: str | None, model: str) -> dict[str, Path]:
    import io

    import soundfile as sf
    from fishaudio import FishAudio

    client = FishAudio()
    paths: dict[str, Path] = {}
    for name, text in CLIPS.items():
        p = out / f"{name}.wav"
        paths[name] = p
        if p.exists():
            continue
        t0 = time.perf_counter()
        audio = client.tts.convert(text=text, reference_id=voice, format="wav", model=model)
        x, sr = sf.read(io.BytesIO(audio), dtype="float32")
        x = resample(x, sr)
        # Trim TTS's own trailing silence, then add a fixed tail so every clip ends alike.
        nz = np.flatnonzero(np.abs(x) > 0.01)
        if nz.size:
            x = x[: nz[-1] + 1]
        x = np.concatenate([x, np.zeros(int(TAIL_S * SR), np.float32)])
        sf.write(p, x, SR, subtype="PCM_16")
        print(f"tts {name}: {len(x) / SR:.2f}s ({time.perf_counter() - t0:.1f}s)", flush=True)
    return paths


def pct(xs: list[float], q: float) -> float:
    s = sorted(xs)
    return s[min(len(s) - 1, max(0, int(round(q * len(s) + 0.5)) - 1))]


def cpu_name() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def jsonl_line_bytes(log_dir: str | None) -> dict:
    """Median bytes of a real per-turn .jsonl line if logs exist, else a representative one."""
    sizes: list[int] = []
    if log_dir and Path(log_dir).is_dir():
        for f in sorted(Path(log_dir).glob("*.jsonl"))[-20:]:
            for line in f.read_text(errors="ignore").splitlines():
                if '"e2e"' in line or '"turn' in line:
                    sizes.append(len(line.encode()) + 1)
    if sizes:
        return {"source": f"{len(sizes)} real lines in {log_dir}", "median": statistics.median(sizes),
                "max": max(sizes)}
    sample = json.dumps({"ts": "2026-12-16T03:42:12.123Z", "ev": "turn", "turn": 12, "e2e": 1.234,
                         "eou_delay": 0.412, "since_stop": 0.388, "llm_ttft": 0.521, "tts_ttfb": 0.233,
                         "words": 14, "barge": 0, "stt": "fish-realtime"})
    return {"source": "representative sample line (no logs found)", "median": len(sample) + 1}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/tmp/voxturn")
    ap.add_argument("--env-file", default=".env")
    ap.add_argument("--voice", default=None, help="Fish voice id (default FISH_VOICE_ID)")
    ap.add_argument("--tts-model", default="s1")
    ap.add_argument("--clips-dir", default=None, help="use these 16 kHz WAVs instead of Fish TTS")
    ap.add_argument("--runs", type=int, default=30, help="warm runs per clip per thread count")
    ap.add_argument("--threads", default="1,2,4,0", help="torch thread counts; 0 = torch default")
    ap.add_argument("--bf16", action="store_true", help="merge LoRA and use bf16 autocast")
    ap.add_argument("--log-dir", default=None, help="folder of fish-voice .jsonl logs (byte figures)")
    ap.add_argument("--save-dir", default=None, help="FISH_VOICE_STT_SAVE_DIR, for real WAV sizes")
    a = ap.parse_args()

    load_env(a.env_file)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    voice = a.voice or os.environ.get("FISH_VOICE_ID") or None

    import soundfile as sf
    import torch

    if a.clips_dir:
        paths = {p.stem: p for p in sorted(Path(a.clips_dir).glob("*.wav"))}
    else:
        paths = synth(out, voice, a.tts_model)
    clips = {n: sf.read(p, dtype="float32")[0] for n, p in paths.items()}
    # An 8 s clip (the model's full window) built from the others, so timing sees a full window.
    full = np.concatenate(list(clips.values()))[-8 * SR :]
    clips_timed = {"full_8s": full, **clips}

    from huggingface_hub import snapshot_download

    default_threads = torch.get_num_threads()
    t0 = time.perf_counter()
    path = snapshot_download("AustinXiao/voxturn")
    t_dl = time.perf_counter() - t0
    sys.path.insert(0, path)
    from voxturn import VoxTurn  # type: ignore[import-not-found]

    t0 = time.perf_counter()
    model = VoxTurn.from_pretrained(path, device="cpu")
    if a.bf16:
        # Merge LoRA and run in bf16 autocast: about 2x faster on CPUs with AMX/AVX512-bf16.
        model.llm = model.llm.merge_and_unload()
        orig_logits = model.logits

        def logits_bf16(*args, **kw):
            with torch.autocast("cpu", dtype=torch.bfloat16):
                return orig_logits(*args, **kw).float()

        model.logits = logits_bf16
    t_load = time.perf_counter() - t0
    t0 = time.perf_counter()
    model.predict(full, sample_rate=SR, questions=QUESTIONS, lang="en")
    t_first = time.perf_counter() - t0
    print(f"download/cache {t_dl:.1f}s, load {t_load:.1f}s, first decision {t_first * 1e3:.0f} ms", flush=True)

    heads = {n: model.predict(x, sample_rate=SR, questions=QUESTIONS, lang="en") for n, x in clips.items()}

    timing: dict[str, dict] = {}
    for th in [int(t) for t in a.threads.split(",")]:
        torch.set_num_threads(th or default_threads)
        for label, qs in (("4 heads", QUESTIONS), ("eot only", ["eot"])):
            ms: list[float] = []
            for _ in range(3):
                model.predict(full, sample_rate=SR, questions=qs, lang="en")
            for name, x in clips_timed.items():
                for _ in range(a.runs if name == "full_8s" else max(3, a.runs // 5)):
                    t = time.perf_counter()
                    model.predict(x, sample_rate=SR, questions=qs, lang="en")
                    ms.append((time.perf_counter() - t) * 1e3)
            key = f"threads={th or default_threads} {label}"
            timing[key] = {"n": len(ms), "median_ms": statistics.median(ms), "p95_ms": pct(ms, 0.95),
                           "min_ms": min(ms), "max_ms": max(ms)}
            print(key, {k: round(v, 1) for k, v in timing[key].items()}, flush=True)
    torch.set_num_threads(default_threads)

    durs = {n: len(x) / SR for n, x in clips.items()}
    real_wavs = []
    if a.save_dir and Path(a.save_dir).is_dir():
        real_wavs = [f.stat().st_size for f in Path(a.save_dir).glob("*.wav")]
    jl = jsonl_line_bytes(a.log_dir)
    bytes_ = {
        "wav_bytes_per_s": SR * 2,
        "wav_bytes_per_min": SR * 2 * 60 + 44,
        "wav_8s_window": SR * 2 * 8 + 44,
        "tts_clip_wav_bytes": {n: int(d * SR * 2 + 44) for n, d in durs.items()},
        "real_saved_wavs": {"count": len(real_wavs),
                            "median": statistics.median(real_wavs) if real_wavs else None},
        "jsonl_turn_line": jl,
    }

    res = {
        "cpu": cpu_name(), "logical_cpus": os.cpu_count(), "torch_default_threads": default_threads,
        "torch": torch.__version__, "python": platform.python_version(), "platform": platform.platform(),
        "tts_model": a.tts_model, "voice": bool(voice),
        "bf16": a.bf16, "cold": {"download_or_cache_s": t_dl, "load_s": t_load, "first_decision_ms": t_first * 1e3},
        "timing": timing, "clip_seconds": durs, "texts": CLIPS, "heads": heads, "bytes": bytes_,
    }
    (out / "results.json").write_text(json.dumps(res, indent=2, default=float))

    lines = [f"# VoxTurn CPU bench\n", f"CPU: {res['cpu']} ({res['logical_cpus']} logical), "
             f"torch {res['torch']} default threads {default_threads}\n",
             f"Cold: load {t_load:.1f}s, first decision {t_first * 1e3:.0f} ms\n",
             "| config | median ms | p95 ms | n |", "|---|---|---|---|"]
    lines += [f"| {k} | {v['median_ms']:.0f} | {v['p95_ms']:.0f} | {v['n']} |" for k, v in timing.items()]
    lines += ["", "| clip | s | eot.yes | resume.no | state4 top | invalid.no |", "|---|---|---|---|---|---|"]
    for n, h in heads.items():
        s4 = max(h["state4"].items(), key=lambda kv: kv[1])
        lines.append(f"| {n} | {durs[n]:.1f} | {h['eot']['yes']:.2f} | {h['resume']['no']:.2f} | "
                     f"{s4[0]} {s4[1]:.2f} | {h['invalid']['no']:.2f} |")
    lines += ["", f"Bytes: WAV {SR * 2} B/s, {bytes_['wav_bytes_per_min']:,} B/min, 8 s window "
              f"{bytes_['wav_8s_window']:,} B; .jsonl turn line ~{jl['median']:.0f} B ({jl['source']})"]
    (out / "report.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
