# 🎧 EchoTaste

> **물리 음향 DSP & 비대칭 다중 시정수 레저보아(TD-RC) 기반 개인 사운드 취향 지도 · 마이너 명곡 발굴 · 자작곡 믹싱 코치**

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.32%2B-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Languages](https://img.shields.io/badge/UI-%ED%95%9C%EA%B5%AD%EC%96%B4%20%7C%20English%20%7C%20%E6%97%A5%E6%9C%AC%E8%AA%9E%20%7C%20%E4%B8%AD%E6%96%87%28%E7%AE%80%E4%BD%93%29-blueviolet)](#)

**한국어** | [English](README_EN.md)

---

## 📌 프로젝트 소개 (Overview)

**EchoTaste**는 수억 명의 재생 로그(협업 필터링)나 무거운 블랙박스 딥러닝 없이, **단 10~25곡의 소량 레퍼런스와 순수 오디오 신호처리만으로** 개인의 소리 질감 취향을 분석하는 초경량 CPU 기반 음악 도구입니다.

특히 **슈게이즈(Shoegaze), 드림팝(Dream Pop), IDM, 앰비언트, 인디 록**처럼 가사나 장르 태그보다 **잔향 밀도, 스테레오 공간감, 순간 타격감(Transient), 음색 밸런스, 화성 전개**가 핵심인 음악을 위해 설계되었습니다.

---

## ✨ 주요 기능 (Key Features)

1. **🧬 내 사운드 DNA & 자동 취향 지도 (로컬 음원 없어도 가능)**
   * 로컬 음원(`FLAC / WAV / MP3`), 앱 내 **30초 미리듣기 검색**, 또는 **원클릭 스타터 프리셋**만으로 10초 만에 나만의 취향 프로필을 구성합니다.
   * 장르 태그 없이 4가지 절대 물리 축(**질감 밀도 · 공간감 · 리듬/타격감 · 음색 밝기**)을 계산하고, 비슷한 결의 곡들을 2~4개의 **취향 타입(Sonic Archetype)**으로 자동 분류해 축 의미가 자동 해석되는 **2D 사운드 지도(PCA)**로 시각화합니다.
2. **🧭 마이너 곡 우선 숨은 명곡 발굴 & 실시간 능동 학습 (Active Learning)**
   * **온라인 발굴:** 내 라이브러리에서 시드 아티스트를 자동 추천받아 2단계(2-Hop) 연관 아티스트를 균등 탐색하며, 유명 밴드(팬 수 상한)를 제외하고 언더그라운드·마이너 곡부터 분석합니다.
   * **로컬 대용량 폴더 고속 스캔:** 보유한 로컬 음악 폴더를 재귀 스캔하며, 곡의 `25% · 50% · 75%` 3구간(각 10초, 총 30초)을 고속 샘플링해 숨은 트랙을 찾아냅니다.
   * 커스텀 보안 오디오 플레이어(동시 재생 자동 정지 · 우클릭 저장 차단)로 바로 들어보고 **`👍 내 취향` / `👎 스타일 아님` / `✖ 넘기기`**를 누르면 즉시 목록에서 정리되며 **남은 후보들의 순위가 실시간으로 재정렬**됩니다. (실수 시 **↩️ 되돌리기** 지원)
3. **🎚️ 자작곡 데모 사운드 코치**
   * 자작곡 데모를 올리면 가장 가까운 내 취향 타입을 기준으로 **0초~끝 구간별 일치도 타임라인**(인트로/아웃트로 페이드 자동 제외)을 그려줍니다.
   * 가장 아쉬운 구간 Top-3를 클릭해 해당 초로 바로 점프해 들어볼 수 있으며, **6대역 톤 밸런스 차트**와 실제 DAW 믹싱 조치(EQ · 컴프레서 · 리버브 · M/S 이미저)를 제안합니다.
4. **💾 로그인 없는 프로필 백업/복원 & 다국어 UI**
   * 별도 계정이나 DB 없이 내 취향 목록을 `.json`으로 백업·복원할 수 있으며(임시 스트림 URL 제외), **한국어 / English / 日本語**를 실시간 전환합니다.

---

## 🧠 핵심 원리 및 아키텍처 (How It Works)

EchoTaste는 **물리적 믹싱 진단(Engine A)**과 **시간축 질감 동역학(Engine B)**을 직교 분리한 하이브리드 파이프라인을 사용합니다.

```text
Stereo Audio (FLAC/WAV/MP3 or 30s Preview)
   │
   ▼ [Stage 0] Leak-Proof Physical Normalization
     • Stereo 유지 로드 (44.1 kHz) · ITU-R BS.1770 (-14 LUFS) 음압 통일 · 16 kHz Zero-Phase LPF (코덱 편차 제거)
   │
   ├──▶ [Engine A] Explicit Psychoacoustic DSP (37개 물리 지표, 단위 보존)
   │      • 6대역 중심 로그 비율(CLR dB) EQ 밸런스 (지배 대역 왜곡 방지)
   │      • 대역별 Bounded Side Ratio & 에너지 가중 ICCC (스테레오 공간감)
   │      • Spectral Flatness · Spectral Entropy (음색·노이즈 밀도) · Harmonic Change Rate (화성 변화 속도)
   │      • Crest P95 / Peak-to-RMS (타격감) · ModDepth (잔향 여백)
   │      └─▶ 레퍼런스 25~75% 허용 대역(Corridor) 비교 → DAW 믹싱 처방 번역
   │
   └──▶ [Engine B] Asymmetric Multi-Timescale TD-RC (순수 시간 동역학 전담)
          • AC-Coupled(정적 EQ·스테레오 불변) 화성/타악(HPSS) 포락선 시계열 입력
          • 유기 반도체 트랩 동역학 영감 비대칭 누설 적분기 (Fast Trapping τ_up ≪ Slow Detrapping τ_down)
            - Fast Bank (5ms / 25ms): 순간 어택·트랜지언트
            - Mid Bank (30ms / 200ms): 리듬 바디·그루브
            - Slow Bank (150ms / 2.0s): 리버브 테일·지속 질감
          └─▶ 자동 합성 6종 믹싱 결함(Hard Negatives) + 대조군 기반 L2 선형 판별
              + 취향 타입별 대각 마할라노비스 근접도 (Leave-One-Track-Out 교차검증)
```

---

## 🛠️ 기술 스택 (Tech Stack)

| 영역 | 사용 기술 |
| :--- | :--- |
| **Language** | Python 3.10+ |
| **Audio & DSP** | `librosa`, `scipy`, `soundfile`, `pyloudnorm` |
| **Machine Learning** | `scikit-learn` (L2 Logistic Regression, K-Means, PCA, LOTO CV), `numpy` |
| **Web UI & Charts** | `Streamlit`, `Plotly`, `Matplotlib` |
| **Preview Metadata** | Deezer Public API (임시 메모리 분석 후 즉시 파기) |

---

## 🚀 설치 및 실행 방법 (Quick Start)

### 1) 로컬 PC에서 실행 (로컬 대용량 폴더 스캔 포함)
```bash
git clone https://github.com/echo-dynamics/echotaste.git
cd echotaste
pip install -r requirements.txt
streamlit run app.py
```

### 2) 무료 웹 호스팅 (Streamlit Community Cloud)
1. 이 레포지토리를 GitHub Public 저장소로 올립니다.
2. [share.streamlit.io](https://share.streamlit.io)에서 저장소를 연결하고 Main file을 `app.py`로 지정해 배포합니다.
3. 클라우드 환경이 자동 감지되어 방문자별 세션이 격리되며, 사이드바의 **프로필 JSON 백업/복원** 기능으로 로그인 없이 상태를 이어 쓸 수 있습니다.

---

## ⚖️ 저작권 및 면책 안내 (Disclaimer)

* 이 저장소에는 **오직 소스 코드만 포함**되어 있으며, 어떠한 저작권 음원 파일도 호스팅하거나 배포하지 않습니다.
* 온라인 미리듣기 기능은 Deezer 공개 미리듣기 스트림을 음향 특징 추출 목적의 임시 분석에만 사용하며 분석 직후 즉시 파기합니다. 커스텀 오디오 플레이어를 통해 UI 다운로드 및 우클릭 저장을 차단하고 공식 트랙 페이지 링크를 제공합니다.
* 본 프로젝트는 개인 연구, 교육 및 비상업적 오디오 신호처리 학습 목적으로 제작되었습니다.

## 📄 라이선스 (License)

This project is licensed under the [MIT License](LICENSE).
