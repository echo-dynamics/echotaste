# 🎧 EchoTaste v4.5

**Tag-Free Personal Audio Physics Sound DNA Map · Obscure Track Discovery · Demo Mix & Arrangement Coach**

[한국어](README.md) | [English](README_EN.md) | [日本語](README_JA.md) | [中文](README_ZH.md)

---

## ✨ What's New in v4.5
- **Orthogonal Late-Fusion + Soft OOD Gate (v4.5 Core):** Independently trains a 37-dim tonal/stereo Taste Head (`Engine A`, weak L2) and a 288-dim temporal dynamics Taste Head (`Engine B`, strong L2), fuses them (`40:60`) for Discovery, and repurposes IQR corridors as a `Soft OOD Gate (1.8σ)`. *(Strict Nested 5-Fold Track-Group CV: real taste Track AUC **54.4% → 70.5% (+16.1 pp)**, Top-20 Hit **60% → 80%**; 100% compatible with existing `v34_final` caches.)*
- **Decoupled Dual-Head Readout (v4.4):** Once 3+ Contrast (👎) tracks are added, Discovery's **Taste Head** (Favorites vs. Real Contrast) and Demo Coach's **Defect Head** (Favorites vs. 6 synthetic audio perturbations) train separately without dilution.
- **Unbiased Autocorrelation Tempo & Free-Rubato Detection (v4.3):** High-pass baseline removal (1.5 s) + unbiased autocorrelation + `find_peaks` verification + octave disambiguation eliminates false high-BPM spikes on slow ambient tracks and labels beatless music as `Free / Rubato`.
- **Zero-Key Scene Graph Discovery:** Combines Deezer + Apple iTunes 30 s previews with the free, no-key **ListenBrainz + MusicBrainz** collaborative artist graph, 4-thread parallel prefetch, and `-16 LUFS` auto-leveling playback.
- **Tab 4 (`📚 My Saved List`) & Direct YouTube Links:** Manage Favorites, Contrast, and Skipped tracks, export playlists as TXT, and open full tracks on YouTube in one click.

---

## 🧠 Dual-Engine Architecture (100% Pure Waveform Scoring)

External APIs (ListenBrainz, MusicBrainz, Deezer, iTunes) are strictly used to fetch candidate 30 s audio previews. All match scores and rankings come **100% from audio waveform physics**.

| Engine | Role | Technical Summary |
| :--- | :--- | :--- |
| **Engine A (37 Psychoacoustic Metrics)** | Tonal, Stereo, Texture & Harmonic Balance + Taste Head | 6 bands (`20 Hz–16 kHz`) × 5 metrics (`CLR_dB`, `SideRatio`, `ICCC`, `Flatness`, `ModDepth_dB`) + 7 global metrics (`Percussive_Ratio`, `Crest_P95`, `Peak_to_RMS`, `Global_ModDepth`, `Spectral_Flux`, `Harmonic_Change_Rate`, `Spectral_Entropy`). Uses 37-dim Taste Head + `Soft OOD Gate (1.8σ)` in Discovery and IQR corridors (P25–P75) in Demo Coach. |
| **Engine B (Asymmetric TD-RC, 288-dim)** | Multi-Timescale Attack, Groove & Reverb Dynamics | 14-ch AC-coupled envelopes (`dt ≈ 11.61 ms`) → 3 physical asymmetric banks (`Fast 5–25 ms`, `Mid 30–200 ms`, `Slow 0.15–2 s`, 24 nodes/bank) → 8 s window `[Q10, Q50, Q90, Std]` pooling → **Decoupled Dual-Head linear readout**. |

- **Discovery (`score_candidate`):** With 3+ Contrast tracks, `0.40 × Engine A Taste Head + 0.60 × Engine B Taste Head (prox@1.60)` × `Soft OOD Gate (1.8σ)` (gracefully falls back to IQR corridors below 3 Contrast tracks).
- **Demo Coach (`diagnose_full_demo`):** `0.60 × Engine A IQR Corridor + 0.40 × Engine B Defect Head` (plus Mix vs. Arrangement diagnosis, Arrangement Energy Arc, and Low-End Phase/Mono Guard).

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
- On Windows, you can also double-click `run_windows.bat` to launch directly.
- Drop local audio into `references/`, `contrast/`, and `demo/`, or start immediately in-browser via search, audio upload, or 1-click starter presets.
- Cloud sessions auto-sync via compact URL query parameters (`?p=...`) for F5 refresh recovery and bookmarking, plus full JSON backup/restore.

---

## 📚 Citation
See `CITATION.cff` for citation metadata.