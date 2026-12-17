# 📐 EchoTaste Architecture Decision Records (`DECISIONS_EN.md`)

**Core Engine & Web App (`v1.0` → `v4.7`) — Why EchoTaste Is Built the Way It Is**

[한국어](DECISIONS.md) | [English](DECISIONS_EN.md)

This document records the core audio signal-processing, machine-learning, and UX decisions behind EchoTaste (`echotaste_core.py`, `app.py`), including **empirically rejected alternatives (negative results)** and a **hyperparameter trade-off reference** for future tuning.

---

## 1. Evolution at a Glance (`v1.0` → `v4.7`)

| Version | Problem Encountered | Architectural Decision | Verified Outcome |
| :--- | :--- | :--- | :--- |
| **v1.0 → v2.0** | Original CPU "PRC" draft had 6 structural flaws (hardware terminology mismatch, `N=20 ≪ D=600` Cover's theorem misreading, loudness/codec leakage, beat-sync collapse on ambient, mono/`f0` loss). | Reframed into **Stage 0 Leak-Proof Normalization** + **Engine A (Explicit DSP)** + **Engine B (Asymmetric Trap-Dynamics RC)** + synthetic perturbation validation. | Eliminated loudness/codec shortcuts; established verifiable physical diagnostics. |
| **v3.0** | Synthetic & real FLAC (`Pyramid Song`) tests exposed `-136 dB` log(0) blowup, median crest blind spot, EQ/stereo leakage into Engine B, and dominant-band distortion (`LowMid_Mud` masked by `-3.8 dB` drops elsewhere). | Bounded `SideRatio`, energy-weighted `ICCC`, `Crest_P95`, `ModDepth_dB`, **AC-coupled 14-ch input** for Engine B, **Centered Log-Ratio (`CLR_dB`)**, and `HOP_LENGTH=512`. | `5_Mono_Collapse` Engine B shift dropped to `0.000`; `LowMid_Mud` hit `+5.04 dB` (#1); 2.2× faster (`8.7s → 4.0s`). |
| **v3.1 → v3.4** | Multi-genre library loosened single corridor; `Beat(Gated)` caused zero-inflation cliffs (`0.8` score crash in verses); quiet fades dominated weakest spots; CD vs. LP vinyl rips exposed linear DNA clipping. | K-Means **Sonic Archetypes (2–4)**, removed `Beat(Gated)` from Engine B readout, `rms_p10` fade exclusion, Sigmoid DNA, 3-point 30s local sampling, `Harmonic_Change_Rate` + `Spectral_Entropy` (37 metrics), custom JS audio player (zero DOM `<audio>`). | Stable timeline trajectories, right-click audio download blocked, **`v34_final` cache standard** established. |
| **v3.5 → v3.9** | Duplicate PCA X/Y axis labels; slow 👍/👎 clicks (116-fold LOTO re-fit); expired Deezer URLs; F5 data loss on Cloud; preview loudness jumps (`-7` vs `-18 LUFS`). | Globally distinct PCA axis pairing; RAM cache + 5-Fold Group CV + `fast_refit`; `dismissed` + Unicode fingerprint dedup; Stage 1 Deep Coach (`v3.7`); URL `?p=` zlib/base36 auto-sync (`v3.8`); `-16 LUFS` Auto-Level playback (`v3.9`). | 5–10× faster feedback loop; zero F5 profile loss on Cloud; balanced listening levels across 4 languages. |
| **v4.0 → v4.3** | Repetitive-artist discovery loop; Last.fm discontinued free API keys (Dec 2026); false `172–185 BPM` spikes on slow/ambient tracks (`lag=0` argmax bias & 2× octave traps). | Log-scale two-sided popularity slider + randomized 2-hop + Apple iTunes M4A + zero-key **ListenBrainz/MusicBrainz** scene graph + 4-thread prefetch + **Unbiased Autocorrelation BPM & `Free / Rubato`** detector (`v4.3`). | ~2× faster discovery; free multi-source catalog; ambient false BPM `184.6 → Free`, 68 BPM double-time `136 → 68.0`. |
| **v4.4** | 5-Fold track-group ablation revealed 6× synthetic hard negatives (~85%) diluted real user Contrasts (~15%), pinning real `Contrast Track AUC` at `56.2%`. | **Decoupled Dual-Head Engine B:** separate Taste Head (Favorites vs. Real Contrast) and Defect Head (Favorites vs. 6 synthetic defects). | Taste Track AUC **`+7.5 pp`** (`56.2% → 63.7%`) and Defect AUC **`+3.3 pp`** (`73.4% → 76.7%`) simultaneously. |
| **v4.5** | Nested-CV ablation revealed Engine A IQR Corridor scored **`43.3%`** on Discovery (active-learning selection bias) and A37/B24 needed 400× different L2 scales (`C=2.0` vs `0.005`). | **Orthogonal Late-Fusion (`40:60`) + Soft OOD Gate (`1.8σ`) + Track-Equal Sample Weighting** + decode-before-save ghost fix + NFKC/CJK Unicode & JP/KR iTunes storefronts. | Strict Nested-CV Track AUC **`54.4% → 70.5% (+16.1 pp)`**, Top-20 Hit **`60% → 80%`**; 98.5% library untouched by OOD gate. |
| **v4.6** | First-principles code audit caught unused `Beat(Gated)` compute, single-loop C selection, same-artist/album leakage in track-grouped CV, and fixed `Reverb_Wash` IR seed (`777`). | Zero-filled unused 4th bank (~25% faster TD-RC), **Artist-Group Nested 5-Fold CV**, deterministic audio-hash IR seed. | Exposed **`16.7 pp`** same-artist mastering bubble (`91.1% → 74.4%`) for honest unseen-artist generalization metrics. |
| **v4.7** | Fixed `40:60` fusion lost AUC when one physical engine dominated a profile; experimental nonlinear `WinRBF` overfitted small/medium artist-grouped splits; scattered gate constants & edition duplicates needed cleanup. | **Pure-Linear + Deadzone-Adaptive Late-Fusion** (`40:60` inside `8 pp` deadzone, shifts `[0.25, 0.65]` beyond) + unified **`PHYSICS_CONFIG`** relative-dB/Gaussian gates + expanded multi-edition fingerprint (`Vinyl/CD/Deluxe/A1–B1`). | 6-profile mean **`61.46% → 69.42% (+7.96 pp)`** (`75.79%` across 5 clean profiles), 4–5× faster fitting, 100% `v34_final` cache compatible. |

---

## 2. Core Architecture Decision Records (ADRs)

### ADR-01: Decoupled Dual-Engine Hybrid (Explicit DSP + Asymmetric TD-RC)
* **Context:** Single end-to-end reservoir models mix all frequency bands and stereo channels via random matrices (`W_in`, `W_res`), destroying physical units (dB, ms, correlation) needed for trustworthy DAW mixing prescriptions. Conversely, static frame statistics alone miss nonlinear temporal interactions (drum attack vs. reverb tail dynamics).
* **Decision:** Split the core into two strictly orthogonal engines:
  * **Engine A (37 explicit psychoacoustic metrics):** Preserves physical units (`CLR_dB`, `SideRatio`, `ICCC`, `Flatness`, `ModDepth_dB`, `Crest_P95`, `Harmonic_Change_Rate`, `Spectral_Entropy`) for interpretable coaching and tonal/spatial taste modeling.
  * **Engine B (Asymmetric Multi-Timescale TD-RC, 288-dim):** Receives **14-ch AC-coupled envelopes** (normalized by per-track band medians, stereo stripped) so static EQ and mono collapse cancel out mathematically (`0.000` shift on `Mono_Collapse`), isolating pure temporal dynamics across `Fast (5/25 ms)`, `Mid (30/200 ms)`, and `Slow (150 ms / 2.0 s)` banks.
* **Trade-off:** Cannot model lyrics, melodic hooks, or vocal semantic identity (deliberately scoped as a **sound production, texture, space & dynamics** engine).

### ADR-02: Stage 0 Leak-Proof Normalization & Centered Log-Ratio (`CLR_dB`)
* **Context:** With small personal datasets (10–50 tracks), linear classifiers easily exploit mastering loudness (`-8` vs `-14 LUFS`) or codec cutoff differences (FLAC 22 kHz vs. 128 kbps MP3 16 kHz) instead of musical texture. Furthermore, linear total-power band ratios distorted EQ diagnosis on mid-heavy tracks (`Pyramid Song`: boosting LowMid by `+6 dB` made Air/Sub appear `-3.8 dB` deficient).
* **Decision:** Enforce stereo 44.1 kHz load → 6th-order zero-phase `16 kHz` Butterworth LPF (`sosfiltfilt`) → `-14.0 LUFS` ITU-R BS.1770 normalization (with `0.95` peak ceiling) before all feature extraction, and compute band balance via **Centered Log-Ratio**:

$$
\text{CLR}_b = L_b - \frac{1}{6}\sum_{j=1}^{6} L_j
$$

* **Trade-off:** Intentionally discards ultrasonic content above 16 kHz and absolute mastering loudness so FLAC, WAV, Deezer MP3, and iTunes M4A sit on one fair physical plane.

### ADR-03: Asymmetric Trap-Dynamics Reservoir (τ<sub>up</sub> ≪ τ<sub>down</sub>) & Removing `Beat(Gated)`
* **Context:** Fast-capture / slow-release trap dynamics map mathematically to audio compressor Attack/Release envelopes and reverb decay physics. Early v3.0 also included a 4th BPM-synced `Beat(Gated)` bank, which caused catastrophic `0.8`-point score cliffs on quiet verses due to zero-inflation before `StandardScaler`.
* **Decision:** Restrict Engine B readout strictly to the 3 continuous physical timescales (`Fast / Mid / Slow`, 288 dims) with soft Z-clipping (`3.5 * tanh(z / 3.5)`). In v4.6, skip computing the unused 4th `Beat(Gated)` loop and zero-fill its cache slice (~25% faster TD-RC extraction while preserving exact `(T, 384)` `v34_final` cache shape).
* **Trade-off:** Relies on absolute acoustic timescales rather than tempo-invariant beat phase; tempo itself is tracked separately via v4.3 unbiased autocorrelation.

### ADR-04: Decoupled Dual-Head Readout (v4.4)
* **Context:** Mixing 6 synthetic audio-defect hard negatives per favorite (~85% of negative windows) with real user Contrast tracks (~15%) forced Engine B's linear hyperplane to act as a mastering-defect detector rather than a personal taste boundary (`56.17%` real contrast AUC). Simply upweighting Contrasts `6×` in a pooled classifier broke defect detection (`-10.2 pp`).
* **Decision:** Once ≥ 3 real Contrast tracks exist, train two completely independent Engine B heads:
  1. **Defect Head (`clf_B`):** Favorites vs. 6 synthetic perturbations (primary for Demo Mix Coach).
  2. **Taste Head (`clf_B_taste`):** Favorites vs. real Contrast tracks (primary for Discovery, smoothly ramped from 3 to 8+ Contrasts).
* **Verified Impact:** Simultaneous **`+7.5 pp`** Taste Track AUC and **`+3.3 pp`** Defect AUC with zero cache breakage.

### ADR-05: Orthogonal Late-Fusion + Soft OOD Gate (`1.8σ`) (v4.5)
* **Context:** Under active learning, users mainly add 👎 Contrast tracks that already passed the Engine A IQR Corridor, causing the isotropic corridor to score **`43.3%` AUC** (worse than random) on real Discovery boundaries while diluting Engine B (`68.1%`) down to `54.4%`. Meanwhile, Early Fusion (`[A37 + B24]`, `66.55%`) underperformed because inner CV consistently demanded **400× different L2 scales**: weak L2 for low-dim `A37` (`C = 2.0`) vs. strong L2 for high-dim `B24` (`C = 0.005`).
* **Decision:**
  * Add an independently regularized 37-dim **Engine A Taste Head (`clf_A_taste`)**.
  * Fuse probabilities late (`A37 + B24`) for Discovery (`70.49%` Nested-CV Track AUC, Top-20 Hit `80%`).
  * Demote IQR Corridors in Discovery from a 55% additive score to a **Soft OOD Gate** (`exp(-0.25 * max(0, rms_exc - 1.80)^2)`): leaves 98.5% of in-distribution library tracks untouched while attenuating extreme `+4σ` out-of-domain genres to `36.6%`.
  * Keep IQR Corridors + Defect Head intact for Demo Mix Coach (`0.60 A_cor + 0.40 B_coach`).

### ADR-06: Track-Equal Sample Weighting (v4.5) & Artist-Group Nested 5-Fold CV (v4.6)
* **Context:** Window-level training gave a 4-minute local track (~55 windows) 11× more voting power than a 30s online preview (~5 windows). Additionally, track-grouped single-loop CV leaked album mastering signatures across folds whenever the same artist appeared in both train and validation splits (measured **`+16.7 pp`** artificial inflation on `로컬취향통합`: `91.1%` vs `74.4%`).
* **Decision:**
  * Weight every window by `1 / (track_windows * class_tracks)` normalized to mean `1.0` (`compute_track_balanced_weights`, paired with `class_weight=None` to prevent double reweighting).
  * Group CV folds strictly by normalized **artist identity** and select hyperparameters strictly inside **inner folds** (`Artist-Group Nested 5-Fold CV`).
* **Trade-off:** Reported sidebar AUC numbers look more conservative than single-loop track CV, but accurately reflect unseen-artist generalization.

### ADR-07: Pure-Linear + Deadzone-Adaptive Late-Fusion & Physical Refactor (v4.7)
* **Context:** Across 6 real user profiles, fixed `40:60` fusion penalized profiles strongly dominated by one physical engine (e.g., dynamics-driven `Psyche_Lofi`/`FreakTest` vs. tonal/spatial `로컬취향통합`). Conversely, naive OOF ratio weighting (`ex_a/(ex_a+ex_b)`) drifted unnecessarily toward `0.50` on balanced profiles, and experimental `WinRBF` (`SVC`) suffered inner-CV winner's curse on small/medium artist-grouped splits.
* **Decision:**
  * **Pure-Linear Parsimony:** Keep both Engine A and Engine B Taste Heads strictly L2-regularized linear classifiers (removes `SVC`, 4–5× faster fitting, 100% interpretable, **`+4.72 pp`** higher 6-profile mean than `WinRBF`).
  * **Deadzone-Adaptive Late-Fusion (`compute_deadzone_fusion_weight`):** Keep default **`40:60`** fixed whenever `|AUC_A - AUC_B| < 8 pp` (`0.00 pp` variance loss on balanced profiles), and shift smoothly within **`[0.25, 0.65]`** when one engine clearly leads (`+3.24 pp` leak-free artist-fold gain with zero regressions across all 6 profiles).
  * **Unified `PHYSICS_CONFIG` & Multi-Edition Fingerprinting:** Consolidate all silence/fade thresholds into relative dB gates below track median RMS, unify all excess penalties and probability calibrations into `_gaussian_excess_gate` / `_calibrated_sigmoid`, and upgrade `track_fingerprint` to collapse Vinyl/CD/Deluxe/`A1–B1` side prefixes.

### ADR-08: Zero-Key Free Multi-Source Discovery & Cloud Session Architecture
* **Context:** Spotify deprecated public preview/related endpoints (late 2024) and Last.fm paywalled free API keys (Dec 2026). Cloud visitors also needed zero-login persistence, audio download protection, and non-blocking privacy for uploaded demos.
* **Decision:**
  * Pair **Deezer + Apple iTunes (auto JP/KR/TW/US storefront)** with **ListenBrainz + MusicBrainz** strictly for candidate/preview gathering while keeping scoring **100% pure waveform physics**.
  * Replace Streamlit's `<audio>` element with a custom JS `new Audio()` iframe player (blocks ⋮ download & right-click save + `BroadcastChannel` single playback + `-16 LUFS` attenuation).
  * Sync online IDs into compact `?p=` URL tokens (`zlib + base36`, ~350 chars for 90 tracks) for F5 recovery alongside JSON backup. Delete uploaded temp audio immediately after feature extraction.

---

## 3. Rejected & Deferred Alternatives (Negative Results Log)

Equally important to what we shipped is what we **tested and intentionally rejected** to protect EchoTaste's lightweight CPU identity and generalization:

| Rejected / Deferred Idea | Hypothesis | Empirical Evidence / First-Principles Reason for Rejection |
| :--- | :--- | :--- |
| **NG-RC (Next-Gen Reservoir Computing, 2021)** | Replace random `W_res` with deterministic time-delay polynomials. | On 14 audio channels with 3 lags (`42` linear + `903` quadratic = `945` → `3,780` pooled dims), polynomial explosion causes severe overfitting on 20–50 track profiles and loses 2-second exponential reverb memory. |
| **`scipy.signal.lfilter` Vectorization** | Replace Python loop in `AsymmetricTDRCBank` for speed. | LTI `lfilter` cannot execute nonlinear `tanh` or asymmetric `τ_up ≠ τ_down`, and profiling proved Engine B is only **~2.7% of total CPU time** (`84 ms` vs. STFT+HPSS `3,041 ms`). |
| **CLAP / MERT Deep Embeddings** | Capture melody, vocal timbre, and semantic genre mood. | Requires PyTorch + 600 MB–2 GB weights, breaks 1 GB Streamlit Cloud RAM limit, and destroys white-box DAW coaching interpretability. Deferred exclusively to optional future heavy local plugins. |
| **Pure Linear RC 168-dim (`W_in = I`, no `tanh`)** | Strip `W_in`/`tanh`/`W_res` completely after `W_res = 0` matched ESN (`77.8%`, `73.2%`). | Removing `W_in` cross-channel mixing and `tanh` dropped AUC on **3 of 4 real profiles (`-2.1` to `-11.1 pp`)**, proving `tanh(U @ W_in.T)` + asymmetric RC is essential while saving only ~16–35 ms. |
| **MFCC `C2..C13` Timbre Features (24-dim)** | Separate subtle vocal/guitar timbre inside the same genre. | Caused severe small-sample overfitting across real profiles: Head A dropped **`-12.5 pp`** (`로컬취향통합`), **`-9.1 pp`** (`FreakTest`), **`-5.6 pp`** (`Psyche_Lofi`). |
| **Track-Level Summary (`Arc [Med, Std]`, `Local kNN`)** | Compress windows into 1 vector/track to capture macro song arc. | Collapsing 5–50 windows into 1 row/track starved classifiers of samples, dropping 5-profile mean AUC by **`-6.6` to `-11.2 pp`** (`70.1% → 58.9%–63.5%`). |
| **Time-Domain Sub/5ms Filterbank (`TD16`) & Harmony Color (`HARM8`)** | Fix 3-bin `Sub` FFT & 46 ms STFT attack smearing; add key/dissonance stats. | `TD16` added heavy CPU cost (`+161–339 ms/track`) with inconsistent taste gains (`+6.5 pp` FreakTest vs `-7.1 pp` 로컬취향통합); `HARM8` gave marginal changes (`-0.9` to `+2.4 pp`) — not worth breaking `v34_final` cache compatibility. |
| **Adaptive Window-Level `WinRBF` (`SVC`)** | Capture nonlinear multi-mood boundaries automatically. | Across 6 real profiles under strict Artist-Group Nested CV, inner-fold winner's curse caused severe small/medium-N overfitting (`발라드실험1 -13.75 pp`, `FreakTest -7.96 pp`, `로컬취향통합 -4.16 pp`; 6-profile mean **`Pure Linear 69.42%` vs `WinRBF 64.70%`**). Even on a 173-track mixed library, Pure Linear matched RBF (`62.86%` vs `63.08%`). |
| **OOF Platt Temperature (`T`) Calibration** | Replace fixed `T = 2.2` by fitting log-loss minimizing `T` per head. | Improved probability log-loss (`0.41 → 0.29`) but sharpened `T`, saturating top-ranked probabilities (`0.99+`) and hurting late-fusion ranking AUC by **`-0.3` to `-1.0 pp`**. Conservative `T = 2.2` preserves linear ranking resolution. |

---

## 4. Core Hyperparameter & Trade-off Reference Table (`v4.7`)

| Component | Parameter (`PHYSICS_CONFIG`) | Value (`v4.7`) | Why This Value / Tuning Trade-off |
| :--- | :--- | :--- | :--- |
| **Stage 0** | `SR` / `LPF` / `target_lufs` / `trim_top_db` | `44100 Hz` / `16 kHz` (6th-order) / `-14.0 LUFS` / `42 dB` | Equalizes lossless FLAC vs. 128 kbps MP3/AAC bandwidth & loudness. Raising LPF >16 kHz reintroduces codec leakage. |
| **STFT / Window** | `N_FFT` / `HOP_LENGTH` / `WIN_SEC` / `HOP_SEC` | `2048` / `512` (`11.61 ms`) / `8.0 s` / `4.0 s` | `HOP=512` cuts HPSS+STFT time 2.2× vs. `256` with negligible defect loss; `8s` windows capture 2s slow reverb tails cleanly. |
| **Relative dB Gates** | `extract_quiet` / `body_active` / `tailout` | `-16.5/-26.0 dB` · `-10.5/-22.0 dB` · `-1.4 dB/+8 dB` | Unified EBU R128-style relative dB gates remove silence/tail-outs without dropping quiet verses. |
| **Engine B Banks** | `n_nodes` / `rho` / `density` / `(τ_up, τ_down)` | `24` / `0.85` / `0.30` / `(5/25, 30/200, 150/2000 ms)` | `N=24` (`288` dims) gives `+1.5 pp` over `N=12` (`144` dims) at `< 0.1 s` extra fit time; `N=12` fits extreme edge targets. |
| **Standardization** | `soft_z_limit` / `logit_temp_linear` | `3.5` (`3.5·tanh(z/3.5)`) / `2.2` | Prevents single-window outlier spikes and keeps top-end probabilities in the linear ranking regime. |
| **L2 Grids** | `c_grid_A` / `c_grid_B` | `[0.05..5.0]` (`~2.0`) / `[0.005..2.0]` (`~0.005`) | Reflects 400× optimal regularization gap between 37-dim Engine A and 288-dim Engine B. |
| **Deadzone Fusion** | `default_w_A` / `deadzone_pp` / `shift_gain` / `[min, max]` | `0.40` / `0.08` (`8 pp`) / `1.25` / `[0.25, 0.65]` | Zero variance loss inside `8 pp` deadzone; shifts smoothly to dominant engine beyond (`+3.24 pp` across 6 profiles). |
| **Excess Gates** | `corridor_decay` / `ood_gate` / `prox` (disc·coach) | `0.35` / `1.80σ (0.25)` / `1.60 · 1.10 (0.20)` | Unified `_gaussian_excess_gate`; leaves 98.5% of library untouched while suppressing extreme OOD tracks. |
| **Coach Fusion** | `coach_w_A` / `B Taste:Defect` | `0.60 : 0.40` / `30% : 70%` | Prioritizes physical IQR corridor & 6-defect sensitivity so DAW mixing advice stays causally grounded. |
| **Tempo / Free** | Search range / `Free` cutoff / prior | `50–175 BPM` / `pulse_clarity < 0.14` / `110 BPM` | Eliminates ambient `180 BPM` false positives and 60–90 BPM 2× double-time traps. |
| **Playback** | Auto-Level target / volume floor | `-16.0 LUFS` / `0.15` (attenuation-only) | CORS-safe ReplayGain equivalent; tames loud `-7 LUFS` masters without clipping quiet tracks. |
