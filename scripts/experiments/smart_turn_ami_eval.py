r"""Score Pipecat's Smart Turn v3.2 as an end-of-turn ACCELERATOR on real meeting audio (AMI).

Research only, not shipped. Smart Turn is BSD-2-Clause; AMI is CC BY 4.0. Pauses and their
labels come from AMI's hand-checked word timings exactly as in voxturn_ami_eval.py (same rules,
same Hugging Face ihm segments), so the two reports compare directly.

    python -m venv /tmp/st/venv && /tmp/st/venv/bin/pip install onnxruntime numpy soundfile \
        pyarrow transformers
    /tmp/st/venv/bin/python -I scripts/experiments/smart_turn_ami_eval.py \
        --model /tmp/st/smart-turn-v3.2-cpu.onnx --data /tmp/ami --out /tmp/st-ami \
        --hf-parquet /tmp/ami/ihm-test-0.parquet,/tmp/ami/ihm-test-1.parquet,...

Accelerator, not gate: the baseline ends every turn after a fixed silence T0 (a stand-in for
whatever ends turns today). The model may only end a turn EARLIER than T0, never later; when it
says "not finished" nothing changes. So a model that wrongly says "not finished" costs nothing,
and the only harm is an extra cut-off: a hold pause the model ends before T0 that the baseline
would not have cut. Reported per T0: the extra cut-off rate and the mean time saved on real ends
of turn, at the thresholds that keep extra cut-offs at or under 1 / 2 / 5 %.

Also reported: the gate-style curves (as in the VoxTurn report) and Pipecat's own usage, one
check 0.2 s into the pause.
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
import time
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SR = 16_000
WINDOW_S = 8.0
QUERY_TIMES = [round(0.1 * i, 2) for i in range(1, 11)] + [1.25, 1.5, 1.75, 2.0]

ANN_URL = "https://groups.inf.ed.ac.uk/ami/AMICorpusAnnotations/ami_public_manual_1.6.2.zip"
WAV_URL = "https://groups.inf.ed.ac.uk/ami/AMICorpusMirror/amicorpus/{m}/audio/{m}.Headset-{c}.wav"


@dataclass
class Pause:
    meeting: str
    speaker: str
    start: float  # end of the speaker's last word
    end: float  # when the speaker resumes (or the floor change, for an end of turn)
    label: str  # "hold" | "eot"


def fetch(url: str, dest: Path) -> Path:
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    t0 = time.perf_counter()
    with urllib.request.urlopen(url, timeout=120) as r, open(tmp, "wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)
    tmp.rename(dest)
    print(f"fetched {dest.name} {dest.stat().st_size / 1e6:.0f} MB in {time.perf_counter() - t0:.0f}s", flush=True)
    return dest


def words(ann: zipfile.ZipFile, meeting: str) -> dict[str, list[tuple[float, float]]]:
    out: dict[str, list[tuple[float, float]]] = {}
    pat = re.compile(rf"words/{meeting}\.([A-Z])\.words\.xml$")
    tag = re.compile(r'<w\b[^>]*?starttime="([\d.]+)"[^>]*?endtime="([\d.]+)"[^>]*?(/>|>)')
    for name in ann.namelist():
        m = pat.search(name)
        if not m:
            continue
        txt = ann.read(name).decode("utf-8", "ignore")
        # Only real words: skip punctuation tokens (punc="true").
        ws = []
        for el in re.finditer(r"<w\b[^>]*>", txt):
            s = el.group(0)
            if 'punc="true"' in s:
                continue
            t = tag.search(s)
            if t:
                ws.append((float(t.group(1)), float(t.group(2))))
        out[m.group(1)] = sorted(ws)
    return out


def global_names(ann: zipfile.ZipFile, meeting: str) -> dict[str, str]:
    """Speaker letter -> participant id (e.g. MEE073), from corpusResources/meetings.xml."""
    txt = ann.read(next(n for n in ann.namelist() if n.endswith("meetings.xml"))).decode("latin-1")
    block = re.search(rf'<meeting\b[^>]*observation="{meeting}".*?</meeting>', txt, re.S)
    out: dict[str, str] = {}
    for sp in re.finditer(r"<speaker\b[^>]*>", block.group(0) if block else ""):
        letter = re.search(r'nxt_agent="([A-Z])"', sp.group(0))
        gname = re.search(r'global_name="(\w+)"', sp.group(0))
        if letter and gname:
            out[letter.group(1)] = gname.group(1)
    return out


def hf_tracks(parquets: list[Path], meetings: list[str], gnames: dict[str, dict[str, str]],
              durations: dict[str, float]) -> dict[tuple[str, str], tuple[np.ndarray, np.ndarray]]:
    """Rebuild each speaker's own headset track from the Hugging Face AMI ihm segments.

    Returns (meeting, letter) -> (audio, covered) where covered marks samples a segment filled.
    Uncovered stretches are left as low dither (-66 dBFS); the caller treats them like silence.
    """
    import io

    import pyarrow.parquet as pq
    import soundfile as sf

    rng = np.random.default_rng(1)
    tracks: dict[tuple[str, str], tuple[np.ndarray, np.ndarray]] = {}
    inv = {m: {g: l for l, g in gn.items()} for m, gn in gnames.items()}
    for pqf in parquets:
        f = pq.ParquetFile(pqf)
        for rg in range(f.num_row_groups):
            t = f.read_row_group(rg, columns=["meeting_id", "speaker_id", "begin_time", "audio"]).to_pydict()
            for m, spk, b, au in zip(t["meeting_id"], t["speaker_id"], t["begin_time"], t["audio"]):
                if m not in meetings or spk not in inv[m]:
                    continue
                key = (m, inv[m][spk])
                if key not in tracks:
                    n = int((durations[m] + 10) * SR)
                    tracks[key] = ((rng.standard_normal(n) * 5e-4).astype(np.float32), np.zeros(n, bool))
                x, sr = sf.read(io.BytesIO(au["bytes"]), dtype="float32")
                assert sr == SR, sr
                i = int(round(b * SR))
                tracks[key][0][i : i + len(x)] = x[: len(tracks[key][0]) - i]
                tracks[key][1][i : i + len(x)] = True
    return tracks


def channels(ann: zipfile.ZipFile, meeting: str) -> dict[str, int]:
    """Speaker letter -> headset channel, from corpusResources/meetings.xml."""
    txt = ann.read(next(n for n in ann.namelist() if n.endswith("meetings.xml"))).decode()
    block = re.search(rf'<meeting\b[^>]*observation="{meeting}".*?</meeting>', txt, re.S)
    res: dict[str, int] = {}
    if block:
        for sp in re.finditer(r"<speaker\b[^>]*>", block.group(0)):
            s = sp.group(0)
            letter = re.search(r'nxt_agent="([A-Z])"', s)
            ch = re.search(r'channel="(\d)"', s)
            if letter and ch:
                res[letter.group(1)] = int(ch.group(1))
    return res or {c: i for i, c in enumerate("ABCD")}


def speech_between(ws: list[tuple[float, float]], a: float, b: float) -> float:
    return sum(max(0.0, min(e, b) - max(s, a)) for s, e in ws)


def find_pauses(meeting: str, spk_words: dict[str, list[tuple[float, float]]], min_pause: float) -> list[Pause]:
    pauses: list[Pause] = []
    for spk, ws in spk_words.items():
        others = [w for o, ow in spk_words.items() if o != spk for w in ow]
        others.sort()
        for (_, e0), (s1, _) in zip(ws, ws[1:]):
            gap = s1 - e0
            if gap < min_pause:
                continue
            # Skip if someone else is already talking as the pause starts (overlap).
            if speech_between(others, e0 - 0.2, e0 + 0.05) > 0:
                continue
            first_other = next((s for s, e in others if s >= e0 and s < s1), None)
            if first_other is None:
                if gap <= 5.0:
                    pauses.append(Pause(meeting, spk, e0, s1, "hold"))
                continue
            # Someone else spoke inside the gap: an end of turn only if they started after a real
            # gap (not an interruption), held the floor >= 1 s, and this speaker stayed quiet >= 2 s.
            if (first_other - e0 >= 0.1 and gap >= 2.0
                    and speech_between(others, first_other, first_other + 3.0) >= 1.0):
                pauses.append(Pause(meeting, spk, e0, min(s1, e0 + max(QUERY_TIMES)), "eot"))
    return pauses


def load_model(path: str, threads: int):
    import onnxruntime as ort
    from transformers import WhisperFeatureExtractor

    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(path, sess_options=so)
    fe = WhisperFeatureExtractor(chunk_length=8)

    def predict(clips: list[np.ndarray]) -> list[float]:
        n = int(WINDOW_S * SR)
        fixed = [c[-n:] if len(c) >= n else np.pad(c, (n - len(c), 0)) for c in clips]
        feats = fe(fixed, sampling_rate=SR, return_tensors="np", padding="max_length", max_length=n,
                   truncation=True, do_normalize=True).input_features.astype(np.float32)
        return [float(v) for v in sess.run(None, {"input_features": feats})[0][:, 0]]

    return predict


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", default="/tmp/ami")
    ap.add_argument("--out", default="/tmp/st-ami")
    ap.add_argument("--meetings", default="")
    ap.add_argument("--min-pause", type=float, default=0.2)
    ap.add_argument("--timeout", type=float, default=2.0)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--hf-parquet", required=True)
    a = ap.parse_args()
    data, out = Path(a.data), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    import pyarrow.parquet as pq

    parquets = [Path(p) for p in a.hf_parquet.split(",")]
    meetings = [m.strip() for m in a.meetings.split(",") if m.strip()] or sorted(
        {m for p in parquets for m in pq.read_table(p, columns=["meeting_id"]).column(0).to_pylist()})
    ann = zipfile.ZipFile(fetch(ANN_URL, data / "ami_public_manual_1.6.2.zip"))
    pauses: list[Pause] = []
    for m in meetings:
        ps = find_pauses(m, words(ann, m), a.min_pause)
        pauses += ps
        print(f"{m}: hold={sum(p.label == 'hold' for p in ps)} eot={sum(p.label == 'eot' for p in ps)}", flush=True)

    gn = {m: global_names(ann, m) for m in meetings}
    last = {m: max((e for ws in words(ann, m).values() for _, e in ws), default=0.0) for m in meetings}
    hf = hf_tracks(parquets, meetings, gn, last)
    sel = []
    for p in pauses:
        tr = hf.get((p.meeting, p.speaker))
        if tr is None:
            continue
        i = int(p.start * SR)
        if tr[1][max(0, i - SR // 2): i].mean() < 0.9:
            continue
        sel.append(p)
    n_hold = sum(p.label == "hold" for p in sel)
    n_eot = len(sel) - n_hold
    print(f"{len(hf)} speaker tracks; scoring {len(sel)} pauses ({n_hold} hold, {n_eot} end of turn)", flush=True)

    predict = load_model(a.model, a.threads)
    def clip(i: int, q: float) -> np.ndarray:
        p = sel[i]
        x = hf[(p.meeting, p.speaker)][0]
        b0, nq = int(p.start * SR), int(q * SR)
        lead = x[max(0, b0 + nq - int(WINDOW_S * SR)): b0]
        # Same low dither for every pause's silence, so crosstalk can't give an end of turn away.
        tail = (np.random.default_rng(i).standard_normal(nq) * 5e-4).astype(np.float32)
        return np.concatenate([lead, tail])

    # Clips are built per batch: holding them all would take gigabytes.
    jobs: list[tuple[int, float]] = []
    for i, p in enumerate(sel):
        for q in QUERY_TIMES:
            if p.label == "hold" and q >= p.end - p.start:
                break
            jobs.append((i, q))
    print(f"{len(jobs)} queries", flush=True)

    # Single-clip latency, as a live agent would call it (features + model).
    one = [predict([clip(*jobs[k])]) for k in range(3)]
    t = []
    for k in range(40):
        t0 = time.perf_counter()
        predict([clip(*jobs[k * 7 % len(jobs)])])
        t.append((time.perf_counter() - t0) * 1e3)
    single_ms = {"p50": statistics.median(t), "p90": sorted(t)[int(len(t) * 0.9)]}
    print(f"single check: {single_ms}", flush=True)
    del one

    scores: list[dict[float, float]] = [{} for _ in sel]
    t0 = time.perf_counter()
    for k in range(0, len(jobs), a.batch):
        chunk = jobs[k: k + a.batch]
        for (i, q), s in zip(chunk, predict([clip(i, q) for i, q in chunk])):
            scores[i][q] = s
        if (k // a.batch) % 200 == 0:
            print(f"  {k + len(chunk)}/{len(jobs)}", flush=True)
    print(f"scored in {time.perf_counter() - t0:.0f}s", flush=True)
    (out / "scores.json").write_text(json.dumps(
        [{"meeting": p.meeting, "speaker": p.speaker, "start": p.start, "end": p.end, "label": p.label,
          "scores": {str(q): v for q, v in scores[i].items()}} for i, p in enumerate(sel)]))

    holds = [i for i, p in enumerate(sel) if p.label == "hold"]
    eots = [i for i, p in enumerate(sel) if p.label == "eot"]
    hold_len = {i: sel[i].end - sel[i].start for i in holds}

    def fire(i: int, th: float, times=None) -> float | None:
        return next((q for q in sorted(scores[i]) if (times is None or q in times) and scores[i][q] >= th), None)

    thresholds = [float(v) for v in np.round(np.arange(0.05, 1.0, 0.01), 2)] + [0.995, 0.999]

    # Gate-style curve (comparable with the VoxTurn report).
    def gate(times=None):
        pts = []
        for th in thresholds:
            cut = sum(fire(i, th, times) is not None for i in holds) / len(holds) * 100
            lat = statistics.mean(f if (f := fire(i, th, times)) is not None else a.timeout for i in eots) * 1e3
            pts.append((th, cut, lat))
        return pts

    def budget(pts, ms):
        ok = [c for _, c, l in pts if l <= ms]
        return min(ok) if ok else None

    def at_cut(pts, pc):
        ok = [l for _, c, l in pts if c <= pc]
        return min(ok) if ok else None

    gate_all, gate_pipecat = gate(), gate({0.2})
    timer = [(T, sum(T < hold_len[i] for i in holds) / len(holds) * 100, T * 1e3) for T in QUERY_TIMES]

    # Accelerator: end at min(model fire, T0). An extra cut-off is a hold the model ends (before
    # the speaker resumes and before T0) that the timer alone would have kept (hold <= T0).
    accel = {}
    for T0 in (0.5, 0.6, 0.8, 1.0, 1.2):
        base_cut = sum(T0 < hold_len[i] for i in holds)
        rows = []
        for th in thresholds:
            extra = 0
            for i in holds:
                f = fire(i, th)
                if f is not None and f < T0 and not (T0 < hold_len[i]):
                    extra += 1
            saved = []
            early = 0
            for i in eots:
                f = fire(i, th)
                if f is not None and f < T0:
                    early += 1
                    saved.append(T0 - f)
                else:
                    saved.append(0.0)
            rows.append({"th": th, "extra_cut_pct": extra / len(holds) * 100, "early_pct": early / len(eots) * 100,
                         "mean_saved_ms": statistics.mean(saved) * 1e3})
        best = {}
        for lim in (1.0, 2.0, 5.0):
            ok = [r for r in rows if r["extra_cut_pct"] <= lim]
            best[f"<= {lim:g}%"] = max(ok, key=lambda r: r["mean_saved_ms"]) if ok else None
        accel[T0] = {"baseline_cut_pct": base_cut / len(holds) * 100, "best": best, "rows": rows}

    def mean_at(lab, q):
        v = [scores[i][q] for i, p in enumerate(sel) if p.label == lab and q in scores[i]]
        return round(float(np.mean(v)), 3) if v else None

    res = {"model": a.model, "meetings": meetings, "n_hold": n_hold, "n_eot": n_eot, "queries": len(jobs),
           "single_check_ms": single_ms,
           "gate": {name: {"cut_at_300ms": budget(p, 300), "cut_at_600ms": budget(p, 600),
                           "lat_at_10pct": at_cut(p, 10), "lat_at_5pct": at_cut(p, 5)}
                    for name, p in {"smart turn (re-asked)": gate_all, "smart turn (once at 0.2 s)": gate_pipecat,
                                    "silence timer": timer}.items()},
           "mean_score": {lab: {q: mean_at(lab, q) for q in (0.2, 0.5, 1.0)} for lab in ("hold", "eot")},
           "accelerator": accel}
    (out / "results.json").write_text(json.dumps(res, indent=2))

    def f(v, u=""):
        return "n/a" if v is None else f"{v:.1f}{u}"

    L = [f"# Smart Turn v3.2 on AMI ({len(meetings)} meetings)", "",
         f"{n_hold} hold pauses, {n_eot} end-of-turn pauses, {len(jobs)} checks. "
         f"One check (features + model): p50 {single_ms['p50']:.0f} ms, p90 {single_ms['p90']:.0f} ms.", "",
         "## As an accelerator (fallback silence T0; model may only end sooner)", "",
         "| T0 | timer cut-offs | extra cut-offs limit | threshold | ends sped up | mean saved/turn |",
         "|---|---|---|---|---|---|"]
    for T0, v in accel.items():
        for lim, r in v["best"].items():
            if r is None:
                L.append(f"| {T0} s | {v['baseline_cut_pct']:.1f}% | {lim} | none | 0% | 0 ms |")
            else:
                L.append(f"| {T0} s | {v['baseline_cut_pct']:.1f}% | {lim} (got {r['extra_cut_pct']:.1f}%) | "
                         f"{r['th']} | {r['early_pct']:.1f}% | {r['mean_saved_ms']:.0f} ms |")
    L += ["", "## As a gate (comparable with the VoxTurn report)", "",
          "| policy | cut-offs @300ms | cut-offs @600ms | latency @10% | latency @5% |", "|---|---|---|---|---|"]
    for name, s in res["gate"].items():
        L.append(f"| {name} | {f(s['cut_at_300ms'], '%')} | {f(s['cut_at_600ms'], '%')} | "
                 f"{f(s['lat_at_10pct'], ' ms')} | {f(s['lat_at_5pct'], ' ms')} |")
    L += ["", f"Mean score by class at 0.2 / 0.5 / 1.0 s: {json.dumps(res['mean_score'])}"]
    (out / "report.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
