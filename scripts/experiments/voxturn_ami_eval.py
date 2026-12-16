r"""Score VoxTurn's end-of-turn decisions on real meeting audio (AMI headset mics).

Research only. VoxTurn is CC BY-NC 4.0 and AMI is CC BY 4.0: never ship either. Uses the same
venv as voxturn_bench.py. Downloads only the meetings named (about 250 MB each) plus the
22 MB word-timing annotations, into --data.

    /tmp/voxturn-venv/bin/python -I scripts/experiments/voxturn_ami_eval.py \
        --data /tmp/ami --out /tmp/voxturn-ami --meetings ES2002a,IS1009a,TS3003a

Pauses come from AMI's hand-checked word timings, labelled the way VoxTurn's own tech report
labels its training pauses, plus the spec's "did not continue within 2 s" rule: a silence of at least --min-pause between two of a speaker's words
is a HOLD if nobody else speaks before the speaker resumes (within 5 s), and an END OF TURN if
someone else starts after a gap of at least 100 ms, holds the floor for at least 1 s, and the
speaker stays quiet for at least 2 s. Overlaps and short interjections are
skipped. During each pause VoxTurn is asked again and again (as in a live agent re-querying
while the silence lasts), on the last 8 s of that speaker's own headset channel.

A policy "fires" the first time its score reaches a threshold. On a HOLD, firing before the
speaker resumes is a false cut-off. On an END OF TURN, the firing time is the latency; never
firing falls back to the --timeout. Thresholds are swept and reported the way eot-bench does:
false cut-offs at a 300 / 600 ms mean-latency budget, and mean latency at 5 / 10% cut-offs.
Policies: eot head alone, the fused rule (min of eot.yes, resume.no, state4.complete,
invalid.no), and a plain silence timer as the no-model baseline.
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
QUESTIONS = ["eot", "resume", "state4", "invalid"]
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


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/tmp/ami")
    ap.add_argument("--out", default="/tmp/voxturn-ami")
    ap.add_argument("--meetings", default="ES2002a,IS1009a,TS3003a")
    ap.add_argument("--min-pause", type=float, default=0.2)
    ap.add_argument("--max-pauses", type=int, default=600, help="cap per class, spread over meetings")
    ap.add_argument("--timeout", type=float, default=2.0, help="fallback when a policy never fires")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--hf-parquet", default="", help="comma list of edinburghcstr/ami ihm parquet shards; "
                    "use these segments instead of the Edinburgh full-meeting WAVs")
    ap.add_argument("--bf16", action="store_true", help="merge LoRA and use bf16 autocast (faster on AMX CPUs)")
    a = ap.parse_args()
    data, out = Path(a.data), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    import soundfile as sf

    sel: list[Pause]
    ann = zipfile.ZipFile(fetch(ANN_URL, data / "ami_public_manual_1.6.2.zip"))
    meetings = [m.strip() for m in a.meetings.split(",") if m.strip()]
    pauses: list[Pause] = []
    chmap: dict[str, dict[str, int]] = {}
    for m in meetings:
        sw = words(ann, m)
        chmap[m] = channels(ann, m)
        ps = find_pauses(m, sw, a.min_pause)
        pauses += ps
        print(f"{m}: speakers {sorted(sw)} ch {chmap[m]} pauses hold={sum(p.label == 'hold' for p in ps)} "
              f"eot={sum(p.label == 'eot' for p in ps)}", flush=True)

    rng = np.random.default_rng(a.seed)
    sel: list[Pause] = []
    for lab in ("hold", "eot"):
        group = [p for p in pauses if p.label == lab]
        idx = rng.permutation(len(group))[: a.max_pauses]
        sel += [group[i] for i in sorted(idx)]
    print(f"scoring {len(sel)} pauses ({sum(p.label == 'hold' for p in sel)} hold, "
          f"{sum(p.label == 'eot' for p in sel)} end of turn)", flush=True)

    audio: dict[tuple[str, int], np.ndarray] = {}
    hf: dict[tuple[str, str], tuple[np.ndarray, np.ndarray]] = {}
    if a.hf_parquet:
        gn = {m: global_names(ann, m) for m in meetings}
        last = {m: max((e for ws in words(ann, m).values() for _, e in ws), default=0.0) for m in meetings}
        hf = hf_tracks([Path(p) for p in a.hf_parquet.split(",")], meetings, gn, last)
        # Score only speakers whose audio is present, and only pauses whose lead-in a segment covers.
        keep = []
        for p in sel:
            tr = hf.get((p.meeting, p.speaker))
            if tr is None:
                continue
            i = int(p.start * SR)
            if tr[1][max(0, i - SR // 2) : i].mean() < 0.9:  # last 0.5 s of speech must be real audio
                continue
            keep.append(p)
        print(f"hf segments: {len(hf)} speaker tracks; kept {len(keep)}/{len(sel)} pauses", flush=True)
        sel = keep

    def track(m: str, spk: str) -> np.ndarray:
        if hf:
            return hf[(m, spk)][0]
        c = chmap[m].get(spk, "ABCD".index(spk))
        if (m, c) not in audio:
            p = fetch(WAV_URL.format(m=m, c=c), data / m / f"{m}.Headset-{c}.wav")
            x, sr = sf.read(p, dtype="float32")
            assert sr == SR, sr
            audio[(m, c)] = x if x.ndim == 1 else x.mean(axis=1)
        return audio[(m, c)]

    if not hf:
        for m in meetings:
            for spk in chmap[m]:
                track(m, spk)

    from huggingface_hub import snapshot_download

    path = snapshot_download("AustinXiao/voxturn")
    sys.path.insert(0, path)
    from voxturn import VoxTurn  # type: ignore[import-not-found]

    model = VoxTurn.from_pretrained(path, device="cpu")
    if a.bf16:
        import torch

        model.llm = model.llm.merge_and_unload()
        orig_logits = model.logits

        def logits_bf16(*args, **kw):
            with torch.autocast("cpu", dtype=torch.bfloat16):
                return orig_logits(*args, **kw).float()

        model.logits = logits_bf16
    has_batch = hasattr(model, "predict_batch")

    # Build every query: (pause index, query time, clip).
    jobs: list[tuple[int, float, np.ndarray]] = []
    for i, p in enumerate(sel):
        x = track(p.meeting, p.speaker)
        for q in QUERY_TIMES:
            if p.label == "hold" and q >= p.end - p.start:
                break
            b0 = int(p.start * SR)
            nq = int(q * SR)
            lead = x[max(0, b0 + nq - int(WINDOW_S * SR)) : b0]
            # The silence itself is the same low dither for every pause, so the headset's crosstalk
            # (the next speaker bleeding in) can't give an end of turn away.
            tail = (np.random.default_rng(i).standard_normal(nq) * 5e-4).astype(np.float32)
            jobs.append((i, q, np.concatenate([lead, tail])))
    print(f"{len(jobs)} VoxTurn queries, batch={a.batch if has_batch else 1}", flush=True)

    scores: list[dict[float, dict]] = [{} for _ in sel]
    t0 = time.perf_counter()
    for k in range(0, len(jobs), a.batch if has_batch else 1):
        chunk = jobs[k : k + (a.batch if has_batch else 1)]
        if has_batch:
            res = model.predict_batch([{"audio": c, "lang": "en"} for _, _, c in chunk], questions=QUESTIONS)
        else:
            res = [model.predict(chunk[0][2], sample_rate=SR, questions=QUESTIONS, lang="en")]
        for (i, q, _), r in zip(chunk, res):
            scores[i][q] = r
        if (k // max(1, len(chunk))) % 25 == 0:
            done = k + len(chunk)
            el = time.perf_counter() - t0
            print(f"  {done}/{len(jobs)} queries, {el / done * 1e3:.0f} ms each, eta {el / done * (len(jobs) - done) / 60:.1f} min",
                  flush=True)
    per_query_ms = (time.perf_counter() - t0) / max(1, len(jobs)) * 1e3

    def s_eot(r: dict) -> float:
        return r["eot"]["yes"]

    def s_fused(r: dict) -> float:
        return min(r["eot"]["yes"], r["resume"]["no"], r["state4"]["complete"], r["invalid"]["no"])

    def evaluate(fire_at) -> tuple[float, float]:
        """fire_at(i) -> first query time that fires, or None. Returns (cut-off %, mean eot latency ms)."""
        holds = [i for i, p in enumerate(sel) if p.label == "hold"]
        eots = [i for i, p in enumerate(sel) if p.label == "eot"]
        cut = sum(fire_at(i) is not None for i in holds) / max(1, len(holds)) * 100
        lat = statistics.mean((fire_at(i) if fire_at(i) is not None else a.timeout) for i in eots) * 1e3
        return cut, lat

    def curve(score) -> list[tuple[float, float, float]]:
        pts = []
        for th in np.round(np.arange(0.05, 1.0, 0.01), 2):
            def fire(i, th=th):
                return next((q for q in sorted(scores[i]) if score(scores[i][q]) >= th), None)
            c, l = evaluate(fire)
            pts.append((float(th), c, l))
        return pts

    def timer_curve() -> list[tuple[float, float, float]]:
        pts = []
        for T in QUERY_TIMES:
            def fire(i, T=T):
                p = sel[i]
                return T if (p.label == "eot" or T < p.end - p.start) else None
            c, l = evaluate(fire)
            pts.append((T, c, l))
        return pts

    curves = {"eot head": curve(s_eot), "fused rule": curve(s_fused), "silence timer": timer_curve()}

    def at_budget(pts, ms):
        ok = [c for _, c, l in pts if l <= ms]
        return min(ok) if ok else None

    def at_cut(pts, pc):
        ok = [l for _, c, l in pts if c <= pc]
        return min(ok) if ok else None

    summary = {name: {"cutoff_pct_at_300ms": at_budget(p, 300), "cutoff_pct_at_600ms": at_budget(p, 600),
                      "latency_ms_at_10pct": at_cut(p, 10), "latency_ms_at_5pct": at_cut(p, 5)}
               for name, p in curves.items()}

    # Head means per class at 0.3 s into the pause (a sanity check).
    def mean_head(lab, fn, q=0.3):
        v = [fn(scores[i][q]) for i, p in enumerate(sel) if p.label == lab and q in scores[i]]
        return round(float(np.mean(v)), 3) if v else None

    heads = {lab: {"eot.yes": mean_head(lab, s_eot), "fused": mean_head(lab, s_fused),
                   "resume.no": mean_head(lab, lambda r: r["resume"]["no"]),
                   "state4.complete": mean_head(lab, lambda r: r["state4"]["complete"]),
                   "invalid.no": mean_head(lab, lambda r: r["invalid"]["no"])} for lab in ("hold", "eot")}

    res = {"meetings": meetings, "n_hold": sum(p.label == "hold" for p in sel),
           "n_eot": sum(p.label == "eot" for p in sel), "queries": len(jobs),
           "per_query_ms_batched": per_query_ms, "timeout_s": a.timeout, "summary": summary,
           "mean_heads_at_0.3s": heads, "curves": curves}
    (out / "ami_results.json").write_text(json.dumps(res, indent=2))

    def f(v, unit):
        return "n/a" if v is None else f"{v:.1f}{unit}" if unit == "%" else f"{v:.0f}{unit}"

    lines = [f"# VoxTurn on AMI ({', '.join(meetings)})", "",
             f"{res['n_hold']} hold pauses, {res['n_eot']} end-of-turn pauses, {len(jobs)} queries "
             f"({per_query_ms:.0f} ms each batched)", "",
             "| policy | cut-offs @300ms | cut-offs @600ms | latency @10% | latency @5% |", "|---|---|---|---|---|"]
    for name, s in summary.items():
        lines.append(f"| {name} | {f(s['cutoff_pct_at_300ms'], '%')} | {f(s['cutoff_pct_at_600ms'], '%')} | "
                     f"{f(s['latency_ms_at_10pct'], ' ms')} | {f(s['latency_ms_at_5pct'], ' ms')} |")
    lines += ["", f"Mean head values 0.3 s into a pause: {json.dumps(heads)}"]
    (out / "ami_report.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
