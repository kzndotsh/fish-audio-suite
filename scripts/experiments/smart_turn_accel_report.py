"""Re-score saved Smart Turn checks (scores.json from smart_turn_ami_eval.py) as a speed-up.

Research only. The baseline is taken to be a turn-ender that never cuts a hold and ends every
real turn at T0 (a stand-in for Fish's own end of turn). The model may only end a turn sooner,
so every hold it ends before the speaker resumes counts against it. Policies:

- single: the first check at or after the minimum wait whose score reaches the threshold.
- smoothed: two checks in a row at or above the threshold (the second one ends the turn).
- once@0.2: Pipecat's own use, one check 0.2 s into the pause.

    python3 scripts/experiments/smart_turn_accel_report.py /tmp/st-ami/scores.json \
        /tmp/ami/ami_public_manual_1.6.2.zip

With the AMI annotations, holds are split by the transcript: a "mid-sentence" hold has no
sentence-final punctuation (. ? !) before the pause, so the speaker plainly wasn't done; a
"sentence-end" hold follows a full sentence the same speaker then carried on from. A one-to-one
assistant should answer most sentence-end holds anyway, so mid-sentence holds are the set a
speed-up must not cut.
"""

from __future__ import annotations

import json
import statistics
import re
import sys
import zipfile


def auc(pos: list[float], neg: list[float]) -> float:
    wins = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return wins / (len(pos) * len(neg))


def sentence_ends(zpath: str) -> dict[tuple[str, str, float], bool]:
    """(meeting, speaker, end time of a word) -> whether . ? or ! follows that word."""
    z = zipfile.ZipFile(zpath)
    out: dict[tuple[str, str, float], bool] = {}
    pat = re.compile(r"words/(\w+)\.([A-Z])\.words\.xml$")
    for name in z.namelist():
        m = pat.search(name)
        if not m:
            continue
        toks = re.findall(r"<w\b([^>]*)>([^<]*)</w>", z.read(name).decode("latin-1"))
        for k, (attrs, _) in enumerate(toks):
            if 'punc="true"' in attrs:
                continue
            end = re.search(r'endtime="([\d.]+)"', attrs)
            if not end:
                continue
            done = False
            for a2, txt in toks[k + 1:]:
                if 'punc="true"' not in a2:
                    break
                done |= txt.strip() in {".", "?", "!"}
            out[(m.group(1), m.group(2), float(end.group(1)))] = done
    return out


def main() -> int:
    rows = json.loads(open(sys.argv[1]).read())
    ends = sentence_ends(sys.argv[2]) if len(sys.argv) > 2 else {}
    for r in rows:
        r["done"] = ends.get((r["meeting"], r["speaker"], r["start"]))
    for r in rows:
        r["s"] = sorted((float(q), v) for q, v in r["scores"].items())
    holds = [r for r in rows if r["label"] == "hold"]
    eots = [r for r in rows if r["label"] == "eot"]
    print(f"{len(holds)} holds, {len(eots)} ends of turn")
    if ends:
        mid = [r for r in holds if r["done"] is False]
        print(f"holds: {len(mid)} mid-sentence, {sum(r['done'] is True for r in holds)} sentence-end, "
              f"{sum(r['done'] is None for r in holds)} unmatched; ends of turn after a full stop: "
              f"{sum(r['done'] is True for r in eots)}/{len(eots)}")
        for q in (0.2, 0.5):
            for nm, grp in (("mid-sentence", mid), ("sentence-end", [r for r in holds if r["done"]])):
                pos = [v for r in eots for t, v in r["s"] if t == q]
                neg = [v for r in grp for t, v in r["s"] if t == q]
                print(f"AUC at {q} s, ends vs {nm} holds: {auc(pos, neg):.3f}")
        holds = mid
        print("Speed-up table below counts only mid-sentence holds as cut-offs.")
    for q in (0.2, 0.3, 0.5, 1.0):
        pos = [v for r in eots for t, v in r["s"] if t == q]
        neg = [v for r in holds for t, v in r["s"] if t == q]
        print(f"AUC at {q} s: {auc(pos, neg):.3f} ({len(pos)} ends, {len(neg)} holds)")

    def fires(r, th, min_wait, smooth, only=None):
        prev = False
        for t, v in r["s"]:
            if only is not None and t != only:
                continue
            ok = v >= th and t >= min_wait
            if ok and (not smooth or prev):
                return t
            prev = v >= th
        return None

    ths = [x / 100 for x in range(50, 100)] + [0.995, 0.999]
    print()
    print("| T0 | policy | min wait | limit | threshold | cut-offs | ends sped up | mean saved/turn |")
    print("|---|---|---|---|---|---|---|---|")
    for T0 in (0.6, 0.85, 1.2):
        for name, smooth, only in (("single", False, None), ("smoothed x2", True, None), ("once@0.2", False, 0.2)):
            for mw in ((0.2,) if only else (0.2, 0.3, 0.4)):
                res = []
                for th in ths:
                    cut = sum(1 for r in holds if (f := fires(r, th, mw, smooth, only)) is not None and f < T0)
                    saved = [T0 - f if (f := fires(r, th, mw, smooth, only)) is not None and f < T0 else 0.0
                             for r in eots]
                    res.append((th, cut / len(holds) * 100, sum(x > 0 for x in saved) / len(eots) * 100,
                                statistics.mean(saved) * 1e3))
                for lim in (1.0, 2.0, 5.0):
                    ok = [x for x in res if x[1] <= lim]
                    b = max(ok, key=lambda x: x[3]) if ok else None
                    if b:
                        print(f"| {T0} s | {name} | {mw} s | {lim:g}% | {b[0]} | {b[1]:.1f}% | {b[2]:.1f}% | {b[3]:.0f} ms |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
