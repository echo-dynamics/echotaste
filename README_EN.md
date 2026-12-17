# 🎧 EchoTaste v4.7

**Tag-Free Personal Audio Physics Sound DNA Map · Obscure Track Discovery · Demo Mix & Arrangement Coach**

[한국어](README.md) | [English](README_EN.md) | [日本語](README_JA.md) | [中文](README_ZH.md) · [📐 Architecture Decisions (DECISIONS_EN.md)](DECISIONS_EN.md)

---

## ✨ What's New in v4.7
- **Pure-Linear + Deadzone-Adaptive Orthogonal Late-Fusion (v4.7 Core):** Trains independently regularized linear Taste Heads for static 37-metric acoustics (`Engine A`, weak L2) and 288-dim temporal dynamics (`Engine B`, strong L2). Keeps a fixed `40:60` split whenever `|AUC_A - AUC_B| < 8 pp` to eliminate estimation variance, and shifts smoothly within `25:75–65:35` when one physical axis clearly leads. *(Validated via leak-free Artist-Group Nested CV across 6 real profiles: **61.5% → 69.4% (+7.96 pp)** mean, **75.8%** across 5 focused profiles · 100% compatible with existing `v34_final` caches.)*
- **Strict Artist-Group Nested 5-Fold CV (v4.6–4.7):** Groups all tracks by normalized artist identity and tunes hyperparameters strictly inside inner folds, preventing album-mastering memorization and single-loop optimistic bias.
- **Unified `PHYSICS_CONFIG` & Multi-Edition Deduplication (v4.7):** Consolidates silence/fade thresholds into relative dB gates below track median RMS and unifies excess-decay & logistic calibration helpers. Expands `track_fingerprint` to collapse Vinyl, CD, Deluxe, Remaster, and side-prefix (`A1–B1`) duplicates cleanly.
- **Faster TD-RC & Track-Specific Reverb Perturbation (v4.6):** Skips the unused 4th `Beat(Gated)` loop (~25% faster TD-RC extraction) and seeds `Reverb_Wash` synthesis deterministically from each track's audio hash to prevent fixed-IR memorization.
- **Zero-Key Multi-Source Discovery & Tab 4 Saved Library:** Combines Deezer + Apple iTunes 30 s previews (auto JP/KR/TW/US storefronts), free no-key **ListenBrainz + MusicBrainz** scene graphs, 4-thread parallel prefetch, `-16 LUFS` Auto-Level playback, unbiased autocorrelation BPM/`Free / Rubato` detection, 1-click YouTube links, and 2-step safe profile reset.

---

## 🧠 Dual-Engine Architecture (100% Pure Waveform Scoring)

External APIs (ListenBrainz, MusicBrainz, Deezer, iTunes) are strictly used to gather candidate artists and 30 s audio previews. All match scores and rankings come **100% from audio waveform physics**.

| Engine | Role | Technical Summary |
| :--- | :--- | :--- |
| **Engine A (37 Psychoacoustic Metrics)** | Tonal, Stereo, Texture & Harmonic Balance | 6 bands (`20 Hz–16 kHz`) × 5 metrics (`CLR_dB`, `SideRatio`, `ICCC`, `Flatness`, `ModDepth_dB`) + 7 global metrics (`Percussive_Ratio`, `Crest_P95`, `Peak_to_RMS`, `Global_ModDepth`, `Spectral_Flux`, `Harmonic_Change_Rate`, `Spectral_Entropy`). Discovery uses a 37-dim pure-linear Taste Head + `Soft OOD Gate (1.8σ)`; Demo Coach uses per-archetype IQR corridors (P25–P75). |
| **Engine B (Asymmetric TD-RC, 288-dim)** | Multi-Timescale Attack, Groove & Reverb Dynamics | 14-ch AC-coupled envelopes (`dt ≈ 11.61 ms`) → 3 physical asymmetric banks (`Fast 5–25 ms`, `Mid 30–200 ms`, `Slow 0.15–2 s`, 24 nodes/bank) → 8 s window `[Q10, Q50, Q90, Std]` pooling → **Decoupled Dual-Head** (Pure-Linear Taste Head + 6-Defect Head). |

- **Discovery (`score_candidate`):** With 3+ Contrasts, `w_A × Engine A Taste Head + (1 - w_A) × Engine B Taste Head (prox@1.60)` × `Soft OOD Gate (1.8σ)` (`40:60` default, deadzone-adaptive `25:75–65:35` when `|AUC_A - AUC_B| ≥ 8 pp`).
- **Demo Coach (`diagnose_full_demo`):** `0.60 × Engine A IQR Corridor + 0.40 × Engine B Defect Head` (Mix vs. Arrangement cross-diagnosis, Arrangement Energy Arc, and Low-End Phase/Mono Guard).

---

## 🚀 Quick Start

```bash
git clone https://github.com/echo-dynamics/echotaste.git
cd echotaste
python -m venv .venv
# Windows: .venv\Scripts\activate  |  macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```
- On Windows, double-click `run_windows.bat` to auto-setup `.venv` and launch.
- Drop local audio into `references/`, `contrast/`, and `demo/`, or start immediately in-browser via search, audio upload, or 1-click starter presets.
- Cloud sessions auto-sync via compact URL query parameters (`?p=...`) for F5 refresh recovery and bookmarking, plus full JSON backup/restore.

---

## 📐 Architecture Docs & Citation
- See **[DECISIONS_EN.md](DECISIONS_EN.md)** ([한국어](DECISIONS.md)) for full ADRs, empirically rejected alternatives (Negative Results), and hyperparameter trade-offs.
- See `CITATION.cff` for citation metadata.
