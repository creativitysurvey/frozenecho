# FrozenEcho: Compactness-Aware Scene-Adaptive Prototype Scoring for Frozen 3D Occupancy Hosts

Code, NVIDIA A800 80GB benchmark results, and manuscript source for **FrozenEcho**.

- `frozenecho_suite/` — FrozenEcho core (`Algorithm 1`), exact log-integral GPU metrics, and hook adapters.
- `scripts/` — Experiment scripts for VAA-KITTI (Stages 1B/1C/1D) and VAA-KITTI-360 (Stages 2A/2B/2C).
- `results/` — Aggregated JSON summaries (500 scenes/benchmark, 1,000-resample paired bootstrap 95% CIs).
- `paper/` — Filled manuscript (`FrozenEcho_filled.pdf`) and Overleaf `IEEEtran` source (`final_filled.tex`, `references.bib`).
  
[![JCA Tier C](https://img.shields.io/endpoint?url=https%3A%2F%2Fjournal-of-computer-artifacts.github.io%2Fbadges%2Fjca-2026-frozenecho.json)](https://journal-of-computer-artifacts.github.io/#jca-2026-frozenecho)
