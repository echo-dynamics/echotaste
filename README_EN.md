# 🎧 EchoTaste v3.7

[한국어](README.md) | **English** | [日本語](README_JA.md) | [中文 (简体)](README_ZH.md)

**Physics-Based Personal Sound DNA Map · Obscure Gem Discovery · Demo Mix & Arrangement Coach**

EchoTaste is a lightweight audio analysis and music discovery tool that models your listening taste purely from **physical sound properties** (EQ balance, stereo width, transient punch, reverb density, and temporal texture)—without relying on genre tags or mainstream listening logs (collaborative filtering). It is especially well-suited for texture-driven genres such as Shoegaze, Dream Pop, IDM, Ambient, and Post-Rock, helping you uncover underground bands/albums and polish your own demo mixes.

* **Full 4-Language UI:** 한국어 · English · 日本語 · 中文 (简体)
* **Zero-Install Cloud Web App & 100% Offline Local Mode**
* **No Login Required:** Back up and restore your favorites, contrast set, and skipped history with a single JSON file

---

## ✨ Key Features

### 1. 🧬 My Sound DNA & 2D Taste Map
* **4-Axis Sonic DNA:** Intuits your sound across Texture Density, Stereo Space, Groove & Punch, and Brightness (smooth sigmoid 0–100 scale).
* **Automatic Vibe Clustering:** Uses silhouette-optimized K-Means to separate your library into 2–4 distinct sonic archetypes without any genre tags.
* **2D Sound Taste Map (PCA):** Compresses 37 physical audio metrics into two non-overlapping principal sound axes.
* **Instant Start Without Local Files:** Load a 1-click starter preset (Shoegaze / IDM / Indie) or search songs (Enter-key supported) to build your profile in 10 seconds.

### 2. 🧭 Obscure-First Discovery
* **Underground-First Online Digging:** Traverses a 2-hop related artist graph from your seed artists, filtering out mainstream acts and re-ranking obscure tracks by your Sound DNA.
* **Fast Local Folder Scan (Local Mode Only):** Rapidly scans your local music folders using 3-point (25% / 50% / 75%) 30-second sampling.
* **Live Active Learning & Deduplication:** Clicking `👍 Like` or `👎 Pass` re-ranks remaining candidates in real time. Already-evaluated or skipped (`✖`) tracks are tracked by normalized `(artist, title)` fingerprints so they never reappear.

### 3. 🎚️ Demo Mix & Arrangement Coach
* **Second-by-Second Match Timeline:** Tracks sonic alignment from 0s to the end in 8-second windows (4-second hop), automatically excluding quiet intro/outro fades from overall averages.
* **Mix vs. Arrangement Cross-Diagnosis (`🎛️ Mixing` / `🎹 Arrangement` / `⚠️ Phase & Mono`):** Cross-checks spectral deviations against `Spectral_Entropy`, `SideRatio`, `Percussive_Ratio`, and `Harmonic_Change_Rate` to distinguish EQ/compression issues from missing instrument layers.
* **Arrangement Energy Arc Diagnosis:** Splits the active body into early/mid/late thirds to check dynamic lift, build-up headroom, and early layer saturation.
* **Low-End Phase & Mono Guard:** Monitors `Sub / Bass ICCC` across the entire track to flag phase cancellation risks with one-click jump playback.
* **Top-3 Focus Spots:** Highlights the 3 weakest sections with exact time ranges, section-specific mix/arrangement prescriptions, and instant audio jump buttons.

---

## ⚙️ Dual-Engine Architecture

| Component | Engine A (Tone & Space Balance) | Engine B (Temporal Flow & Texture) |
| :--- | :--- | :--- |
| **Core Principle** | Non-parametric statistical geometry (per-vibe corridor $P_{25}\text{–}P_{75}$) | Asymmetric trap-dynamics reservoir ($\tau_{\text{up}} \ll \tau_{\text{down}}$) + regularized linear readout + diagonal Mahalanobis proximity |
| **Input** | 37 physical psychoacoustic metrics (`CLR_dB`, `SideRatio`, `ICCC`, `Flatness`, `ModDepth`, `HCR`, `Spectral_Entropy`, etc.) | Static-EQ & mono-invariant 14-channel AC-coupled temporal envelopes (3 timescales: 5–25ms / 30–200ms / 0.15–2s) |
| **Fairness & Validation** | Stage 0 standardizes all audio to 44.1 kHz stereo, 16 kHz zero-phase LPF, and `-14 LUFS` to remove codec/loudness bias | Leak-proof Track-Group CV + 6 synthetic mixing defects (hard negatives) |

---

## 🔒 Privacy, Demo Protection & Copyright

Your unreleased demos and personal audio files are handled with strict privacy:

* **Cloud Web Version:**
  * Uploaded demo files in Tab 3 are **immediately deleted** from temporary storage (`TemporaryDirectory`) right after feature extraction.
  * Your tracks are **never stored permanently on the server, never viewed by the developer, and never used for AI training.**
  * Audio used for section-jump playback stays only in your isolated browser session memory (`st.session_state`) and disappears on refresh or tab close.
  * Your taste profile is not stored on the server—use **`💾 Backup / Restore Profile`** in the sidebar to save/load your JSON file anytime.
* **Local PC Mode (100% Offline Demo Coaching):**
  * Tab 3 demo analysis and `references/` · `contrast/` · `demo/` folder scans run **100% locally on your machine** with zero external uploads.
  * External requests are only made to the public Deezer API when using Online Search or Online Discovery.
* **External Metadata & Copyright:**
  * 30-second previews and track metadata are provided via the [Deezer Public API](https://developers.deezer.com/), played through a custom streaming player with right-click download disabled.
  * `.gitignore` is configured to prevent local audio files and personal profile JSONs from being accidentally committed.

---

## 🚀 Local Installation & Quick Start

1. **Clone & install dependencies**
   ```bash
   git clone https://github.com/<your-username>/echotaste.git
   cd echotaste
   python -m pip install -r requirements.txt
   ```
   *(Ensure `ffmpeg` or `libsndfile` is available on your system for MP3/M4A/FLAC decoding.)*

2. **Run the app**
   ```bash
   python -m streamlit run app.py
   ```
   Open `http://localhost:8501` in your browser.

3. **(Optional) Local Folders**
   * `references/` — Your favorite reference tracks (FLAC, WAV, MP3, M4A, OGG)
   * `contrast/` — Tracks that don't quite click for you
   * `demo/` — Your own demo tracks to diagnose in Tab 3

---

## 🛠️ Development Note

Built through human-led concept design, sonic direction, and real-audio validation, with iterative AI-assisted coding and refactoring.

---

## 📄 License

MIT License