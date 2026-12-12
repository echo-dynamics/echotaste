# 🎧 EchoTaste

> **Personal Sound DNA Map · Obscure Track Discovery · Self-Composed Demo Mix Coach**  
> Powered by an Explicit Psychoacoustic DSP Engine + Asymmetric Multi-Timescale Trap-Dynamics Reservoir (TD-RC). Runs 100% on CPU with zero GPU required.

[한국어](README.md) | **English**

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.32%2B-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

## ✨ Key Features
1. **🧬 My Sound DNA (Zero Local Files Needed):** Build your personal sound profile in 10 seconds via **One-Click Starter Presets**, built-in 30s preview search, or local `FLAC / WAV / MP3` folders. Auto-clusters your taste into 2–4 physical Vibe Types with a self-labeled 2D PCA Sound Map.
2. **🧭 Obscure-First Discovery & Real-Time Active Learning:** Auto-suggests seed artists from your library for balanced 2-hop underground discovery (filtering out mainstream bands), plus a fast 3-point 30s local library scanner. Listen via a custom download-blocked player (auto-pauses other tracks) and click 👍 / 👎 / ✖ to **re-rank remaining candidates in real time** (with Undo support).
3. **🎚️ Demo / Mix Sound Coach:** Upload a demo to inspect a 0s-to-end match timeline (fade-excluded), click-to-jump weakest spots, a 6-band tonal sweet-spot chart, and concrete DAW mixing tips (EQ, compression, reverb, stereo imaging).
4. **💾 Zero-Login JSON Backup & Trilingual UI:** Export/import your profile as clean metadata-only JSON anytime; switch seamlessly between **한국어 / English / 日本語**.

## 🧠 Architecture (Hybrid Decoupled Pipeline)
* **Stage 0 (Leak-Proof Normalization):** Stereo 44.1 kHz load, ITU-R BS.1770 (`-14 LUFS`) loudness alignment, and zero-phase `16 kHz` low-pass filter to eliminate loudness and codec-cutoff leakage.
* **Engine A (Explicit Psychoacoustic DSP — 37 Metrics):** 6-band Centered Log-Ratio (`CLR dB`) tonal balance, bounded stereo width & energy-weighted `ICCC`, spectral flatness, spectral entropy, harmonic change rate (`HCDF`), `Crest P95`, and temporal modulation depth compared against your target Vibe Type's 25–75% sweet-spot corridor.
* **Engine B (Asymmetric Multi-Timescale TD-RC):** Processes static-EQ-invariant AC-coupled Harmonic/Percussive envelopes through an organic-semiconductor trap-dynamics-inspired reservoir (`τ_up ≪ τ_down`) across Fast (`5/25 ms`), Mid (`30/200 ms`), and Slow (`150 ms / 2.0 s`) banks, paired with per-archetype diagonal Mahalanobis proximity and Leave-One-Track-Out (LOTO) CV.

## 🚀 Quick Start
```bash
git clone https://github.com/echo-dynamics/echotaste.git
cd echotaste
pip install -r requirements.txt
streamlit run app.py
```

### Free Cloud Hosting (Streamlit Community Cloud)
Push `app.py`, `echotaste_core.py`, `requirements.txt`, `packages.txt`, `.gitignore`, `LICENSE`, `README.md`, and `README_EN.md` to a public GitHub repo, then deploy `app.py` at [share.streamlit.io](https://share.streamlit.io). Cloud Mode activates automatically with per-visitor session isolation.

## ⚖️ Copyright & Disclaimer
This repository distributes **code only** — no copyrighted audio is stored or redistributed. Public 30-second preview streams (via Deezer Public API) are analyzed temporarily for acoustic feature extraction and discarded immediately; a custom JS player blocks UI downloads/right-click saving and displays official track links.

## 📄 License
Licensed under the [MIT License](LICENSE).