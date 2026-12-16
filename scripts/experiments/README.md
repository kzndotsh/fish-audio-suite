# Experiments (not shipped)

One-off research scripts. Nothing here is imported by a package, tested in CI, or released.
They run from their own venv so their dependencies never touch the uv workspace.

- `voxturn_bench.py`: VoxTurn end-of-turn model, CPU cold load and per-decision latency, head
  probabilities on Fish TTS clips, and the WAV vs `.jsonl` byte figures.
- `voxturn_ami_eval.py`: VoxTurn's `eot` head and a fused all-heads rule against a plain silence
  timer, on real AMI meeting audio: false cut-offs at a latency budget.

VoxTurn is CC BY-NC 4.0 (non-commercial) and must never become a dependency of this repo.
AMI is CC BY 4.0.
