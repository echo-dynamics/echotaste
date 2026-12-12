# 🎧 EchoTaste v4.2

[한국어](README.md) | **English** | [日本語](README_JA.md) | [中文 (简体)](README_ZH.md)

> **A personal audio physics engine that maps your Sound DNA, discovers underground gems purely from waveforms (zero genre tags or listening-log bias), and coaches your demo mixes & arrangements.**

[🚀 Launch Live Demo](https://echotaste.streamlit.app)
---

## ✨ Key Features (4-Tab Workspace)

### 1. 🧬 My Sound DNA (Taste Map & Multi-Source Builder)
* **1-Click Starter Presets:** Try EchoTaste in 10 seconds with built-in Shoegaze/Dream Pop, IDM/Ambient, or Indie/Art Rock presets (6 tracks each).
* **Hybrid Track Search (`Deezer + Apple iTunes`):** Structured `Artist - Title` matching across Deezer and Apple iTunes (30s M4A, great for JP/KR/indie catalogs missing from Deezer). *(Enter artist or track names, not YouTube URLs.)*
* **Upload Your Own Audio Files (Web & Local):** Upload WAV / FLAC / MP3 / M4A files directly into your Favorites or Contrast set. Only numerical acoustic features are extracted; original audio files are deleted immediately.
* **4-Axis Sound DNA & Auto Vibe Types:** Visualizes **Texture Density**, **Stereo Space**, **Groove & Punch**, and **Brightness**, and automatically clusters your library into 2–4 distinct Vibe Types based solely on sonic physics — even splitting songs by the same artist into different sound clusters.
* **Interactive 2D Taste Map (PCA):** Automatically pairs X and Y axes to two distinct sound traits with a track-label toggle for clean browsing on large libraries.

### 2. 🧭 Discover Hidden Gems (Obscure-First Multi-Source Discovery)
* **100% Free, Zero-Key Discovery Sources:**
  * **🌐 Deezer + iTunes Fallback:** Balanced 2-hop related-artist exploration with automatic Apple iTunes 30s M4A fallback when Deezer previews are unavailable.
  * **🧭 ListenBrainz + MusicBrainz Scene Graph + Deezer/iTunes Audio:** Open-source collaborative 2-hop scene graph and tag exploration with listener-count filtering.
* **Pure Waveform Principle:** External APIs are used strictly to gather candidate bands and 30s audio previews. **Final match scores and rankings are 100% pure audio waveform physics** (Engine A 55% + Engine B 45%).
* **Fine-Grained Discovery Controls:** Log-scale two-sided popularity range slider (`0 – ∞`), Max Tracks per Artist (`1–3`), Randomize Within Range, Prioritize Unheard Artists, and `🎲 Shuffle Seeds`.
* **Smooth Listening UX:** 4-thread parallel 30s preview prefetching (~2x faster), **`-16 LUFS` Auto-Level Playback**, automatic/manual preview link refresh, live re-ranking + Undo + persistent deduplication, one-click **`▶ YouTube ↗`** full-song links on every card, and CSV export.
* **Local Folder Fast Scan (Local Mode):** Samples 30s (3 × 10s at 25%/50%/75%) per track across local folders to unearth forgotten gems in your hard drive.

### 3. 🎚️ Demo Mix & Arrangement Coach
* **Second-by-Second Match Timeline:** Evaluates your full track (excluding quiet intro/outro fades) and highlights the Top-3 weakest spots with click-to-jump audio playback.
* **Mix vs. Arrangement Cross-Diagnosis:** Cross-checks spectral level deviations against `Spectral Entropy`, stereo width, and harmonic motion to distinguish `🎛️ Mixing` fixes from `🎹 Arrangement` layer gaps.
* **Arrangement Energy Arc & Low-End Phase Guard:** Evaluates dynamic progression across sections and scans Sub/Bass stereo correlation (`ICCC`) to catch mono phase cancellation risks.
* **6-Band EQ Corridor Chart:** Compares your mix directly against your target Vibe Type's P<sub>25</sub>–P<sub>75</sub> sweet spot.

### 4. 📚 My Saved List
* Dedicated tab to manage `👍 Favorites`, `👎 Contrast`, and `✖ Skipped` tracks with Vibe Type badges, source tags (`Deezer` / `iTunes` / `Local` / `Upload`), one-click `▶ YouTube ↗` links, delete/restore actions, and `.txt` playlist copy/export.

---

## 🧠 Dual-Engine Audio Physics Architecture

| Stage / Engine | Weight (Discovery / Coach) | Core Mechanism |
| :--- | :---: | :--- |
| **Stage 0 (Normalization)** | Shared | 44.1 kHz stereo · 6th-order 16 kHz Butterworth LPF · `-14 LUFS` integrated loudness normalization (eliminates loudness & codec bias) |
| **Engine A (Explicit Psychoacoustics)** | 55% / 60% | 37 physical descriptors (6-band CLR EQ, M/S SideRatio, ICCC phase correlation, Spectral Flatness, Modulation Depth, HPSS Percussive Ratio, Crest Factor, Spectral Flux, Harmonic Change Rate, Spectral Entropy) + Non-parametric IQR Corridor (P<sub>25</sub>–P<sub>75</sub>) |
| **Engine B (Temporal Dynamics)** | 45% / 40% | Continuous Dual-Clock Asymmetric Trap-Dynamics Reservoir (τ<sub>up</sub> ≪ τ<sub>down</sub>: Fast 5–25ms / Mid 30–200ms / Slow 0.15–2s / Beat-Gated) + 6 synthetic mix defect hard negatives + Track-Grouped Cross-Validation (Group CV) + Diagonal Mahalanobis proximity |

---

## 🔒 Privacy & Cloud Persistence

* **URL Auto-Sync (`?p=...`):** In Cloud Mode, online track IDs (Deezer & iTunes) automatically compress into the browser URL so accidental `F5` refreshes restore your profile automatically — and you can bookmark the URL.
* **JSON Backup / Restore:** Download and reload your full profile (likes, contrasts, skipped history) anytime without an account — recommended for 150+ tracks or long-term archives.
* **Demo & Upload Protection:** Uploaded tracks are deleted from temporary storage immediately after feature extraction and are never stored on the server, viewed by the developer, or used for AI training. Running locally keeps 100% of processing offline on your machine.

---

## 🚀 Quick Start & Local Installation

Most users can use **95%+ of EchoTaste directly in the Cloud Web App** with zero setup. Local installation is only needed for scanning large local music folders or 100% offline demo analysis.

### Option 1: Windows 1-Click Launcher (Recommended for Non-Developers)
1. Install [Python 3.10+](https://www.python.org/downloads/) *(be sure to check **Add python.exe to PATH** during setup)*.
2. Download this repository via `Code → Download ZIP`, extract it, and double-click **`run_windows.bat`**.
3. On first launch, dependencies install automatically and your browser opens at `http://localhost:8501`.
4. *(Optional)* For reliable MP3/M4A decoding, install FFmpeg once via Command Prompt: `winget install Gyan.FFmpeg`.

### Option 2: Manual Terminal Setup (Windows / macOS / Linux)
```bash
git clone https://github.com/echo-dynamics/echotaste.git
cd echotaste
pip install -r requirements.txt
streamlit run app.py
```
* Drop local audio files into `references/`, `contrast/`, or `demo/` to include them automatically.
* Install `ffmpeg` (`brew install ffmpeg` on macOS, `sudo apt install ffmpeg` on Ubuntu/Debian) for full M4A/MP3 support.

---

## 🛠️ Development Note & Credits

* **How it was built:** Built through human-led concept design, acoustic direction, and real-track validation, with iterative AI-assisted coding and refactoring.
* **Public Previews & Open Metadata:** [Deezer](https://www.deezer.com), [Apple iTunes Search API](https://music.apple.com), [ListenBrainz](https://listenbrainz.org), [MusicBrainz](https://musicbrainz.org)

## 📄 License

MIT License — free to use, modify, and distribute.
