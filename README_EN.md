# 🎧 EchoTaste v4.4

**Tag-Free Personal Audio Physics Sound DNA Map · Obscure Track Discovery · Demo Mix & Arrangement Coach**

[한국어](README.md) | [English](README_EN.md) | [日本語](README_JA.md) | [中文](README_ZH.md)

---

## ✨ What's New in v4.4
- **Decoupled Dual-Head Engine B (v4.4 Core):** Fixes negative-sample dilution where 6× synthetic audio defects (~85% of negatives) overwhelmed real user Contrast tracks (~15%). Once you have 3+ Contrast (👎) tracks, a dedicated **Taste Head** (primary for Discovery) and a dedicated **Defect Head** (primary for Demo Mix Coach) train independently without interference. *(Validated via 5-fold track-group CV: **+7.5 pp** real taste Track AUC and **+3.3 pp** mix-defect AUC simultaneously; 100% compatible with existing `v34_final` caches.)*
- **Unbiased Autocorrelation Tempo & Free-Rubato Detection (v4.3):** High-pass baseline removal (1.5 s) + unbiased autocorrelation + genuine `find_peaks` verification + octave disambiguation eliminates false high-BPM spikes on slow ambient tracks and labels beatless music as `Free / Rubato`.
- **Zero-Key Scene Graph Discovery:** Combines Deezer + Apple iTunes 30 s audio previews with the free, no-key **ListenBrainz + MusicBrainz** collaborative artist graph, 4-thread parallel preview prefetch, and `-16 LUFS` auto-leveling playback.
- **Tab 4 (`📚 My Saved List`) & Direct YouTube Links:** Manage Favorites, Contrast, and Skipped tracks, export playlists as TXT, and open full tracks on YouTube in one click.

---

## 🧠 Dual-Engine Architecture (100% Pure Waveform Scoring)

External APIs (ListenBrainz, MusicBrainz, Deezer, iTunes) are strictly used to fetch candidate 30 s audio previews. All match scores and rankings come **100% from audio waveform physics**.

| Engine | Role | Technical Summary |
| :--- | :--- | :--- |
| **Engine A (37 Psychoacoustic Metrics)** | Tonal, Stereo, Texture & Harmonic Balance | 6 bands (`20 Hz–16 kHz`) × 5 metrics (`CLR_dB`, `SideRatio`, `ICCC`, `Flatness`, `ModDepth_dB`) + 7 global metrics (`Percussive_Ratio`, `Crest_P95`, `Peak_to_RMS`, `Global_ModDepth`, `Spectral_Flux`, `Harmonic_Change_Rate`, `Spectral_Entropy`). Scored via per-archetype IQR corridors (P25–P75). |
| **Engine B (Asymmetric TD-RC, 288-dim)** | Multi-Timescale Attack, Groove & Reverb Dynamics | 14-ch AC-coupled envelopes (`dt ≈ 11.61 ms`) → 3 physical asymmetric banks (`Fast 5–25 ms`, `Mid 30–200 ms`, `Slow 0.15–2 s`, 24 nodes/bank) → 8 s window `[Q10, Q50, Q90, Std]` pooling → **v4.4 Decoupled Dual-Head linear readout**. |

- **Discovery (`score_candidate`):** `0.55 × Engine A + 0.45 × Engine B` (ramps Taste Head up to 85% weight as Contrast tracks grow).
- **Demo Coach (`diagnose_full_demo`):** `0.60 × Engine A + 0.40 × Engine B` (70% Defect Head + 30% Taste Head, plus Mix vs. Arrangement diagnosis, Arrangement Energy Arc, and Low-End Phase/Mono Guard).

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
- Drop local audio into `references/`, `contrast/`, and `demo/`, or start immediately in-browser via search, audio upload, or 1-click starter presets.
- Cloud sessions auto-sync via compact URL query parameters (`?p=...`) for F5 refresh recovery and bookmarking, plus full JSON backup/restore.
- **REAPER DAW Companion (`EchoSketch`):** Generate 4-track × 4-Take DNA-driven MIDI sketches (`EchoSketch_Generate.lua`) and run 1-click timeline mix diagnosis (`EchoSketch_Diagnose.lua`).

---

## 📚 Citation
See `CITATION.cff` for citation metadata.
