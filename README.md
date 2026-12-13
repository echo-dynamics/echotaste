# 🎧 EchoTaste v4.4

**장르 태그 없이 순수 오디오 파형 물리만으로 분석하는 개인 사운드 취향 지도 · 숨은 명곡 발굴 · 자작곡 믹싱/편곡 코치**

[한국어](README.md) | [English](README_EN.md) | [日本語](README_JA.md) | [中文](README_ZH.md)

---

## ✨ v4.4 주요 업데이트
- **Decoupled Dual-Head Engine B (v4.4 핵심):** 기존 단일 분류기에서 합성 열화 샘플(85%)이 실제 취향 경계(15%)를 희석하던 문제를 해결했습니다. 비교군(👎)이 3곡 이상 쌓이면 **취향 전용 헤드**(발굴 우선 사용)와 **열화 감지 전용 헤드**(자작곡 믹싱 코치 우선 사용)를 독립 학습합니다. *(실제 트랙 단위 5-Fold Group CV 기준 취향 트랙 AUC **+7.5%p**, 열화 감지 AUC **+3.3%p** 동시 향상 · 기존 `v34_final` 캐시 100% 호환)*
- **비편향 자기상관 BPM · 자유박 판정 (v4.3):** 1.5초 하이패스 베이스라인 제거 + 비편향 자기상관 + `find_peaks` 봉우리 검증 + 2배수 옥타브 보정으로 느린 앰비언트 곡의 가짜 고BPM 오인식을 제거하고 무박 곡은 `자유박 (Free)`으로 표시합니다.
- **100% 무료 · 무키(Zero-Key) 씬 그래프 발굴:** Deezer + Apple iTunes 30초 음원 보강에 더해, API 키가 필요 없는 **ListenBrainz + MusicBrainz** 협업 씬 그래프 탐색과 4스레드 병렬 프리페치, `-16 LUFS` 자동 음량 평준화 재생을 지원합니다.
- **4번 탭 (`📚 내 찜·취향 목록`) & 원곡 YouTube 직행:** 찜한 곡·비교군·넘긴 곡 관리, 텍스트/TXT 플레이리스트 내보내기, 원클릭 YouTube 검색 링크를 제공합니다.

---

## 🧠 듀얼 엔진 아키텍처 (100% 순수 파형 채점)

외부 API(ListenBrainz · MusicBrainz · Deezer · iTunes)는 후보 밴드와 30초 미리듣기 음원 수집에만 사용되며, 최종 일치도와 순위는 **100% 오디오 파형 물리**로만 계산됩니다.

| 엔진 | 역할 | 세부 구성 |
| :--- | :--- | :--- |
| **Engine A (정적·구간 음향, 37지표)** | 톤·공간·질감·화성 밸런스 | 6대역(`20Hz–16kHz`) × 5지표(`CLR_dB`, `SideRatio`, `ICCC`, `Flatness`, `ModDepth_dB`) + 전역 7지표(`Percussive_Ratio`, `Crest_P95`, `Peak_to_RMS`, `Global_ModDepth`, `Spectral_Flux`, `Harmonic_Change_Rate`, `Spectral_Entropy`). 클러스터별 IQR 코리더(P25–P75) 거리 채점. |
| **Engine B (연속 비대칭 TD-RC, 288차원)** | 시간 동역학·어택·그루브·잔향 | 14채널 AC-coupled 포락선 입력(`dt ≈ 11.61 ms`) → 3개 물리 시정수 뱅크(`Fast 5–25ms`, `Mid 30–200ms`, `Slow 0.15–2s`, 뱅크당 24노드) → 8초 창 `[Q10, Q50, Q90, Std]` 풀링 → **v4.4 분리 듀얼 헤드 선형 리드아웃**. |

- **발굴 모드 (`score_candidate`):** `0.55 × Engine A + 0.45 × Engine B` (비교군 3곡↑ 시 취향 전용 헤드 비중 최대 85% 자동 램프업)
- **자작곡 코치 모드 (`diagnose_full_demo`):** `0.60 × Engine A + 0.40 × Engine B` (열화 감지 헤드 70% + 취향 헤드 30% + 믹싱 vs. 편곡 교차 처방 · 에너지 아크 · 저역 위상/모노 가드)

---

## 🚀 빠른 시작

### 1. 로컬 실행 (Windows / macOS / Linux)
```bash
git clone https://github.com/echo-dynamics/echotaste.git
cd echotaste
python -m venv .venv
# Windows: .venv\Scripts\activate  |  macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```
- 로컬 음원은 `references/`(취향 곡), `contrast/`(비교군), `demo/`(자작곡) 폴더에 넣거나 웹 UI에서 바로 검색·업로드할 수 있습니다.
- 클라우드 환경에서는 브라우저 주소창(`?p=...`) 자동 동기화로 F5 새로고침 복원 및 북마크를 지원하며, 장기 보관용 JSON 백업/복원도 제공합니다.

### 2. REAPER DAW 연동 (`EchoSketch for REAPER`)
`echosketch_cli.py`, `EchoSketch_Generate.lua`, `EchoSketch_Diagnose.lua`를 통해 EchoTaste 사운드 DNA 기반 4트랙 × 4Take MIDI 스케치 생성 및 1클릭 믹스 진단(타임라인 리전 자동 마킹 · AKG K702 저역 가드)을 REAPER 안에서 바로 실행할 수 있습니다.

---

## 📚 인용 (Citation)
연구나 워크플로우에서 EchoTaste를 활용하신 경우 `CITATION.cff`를 참고해 주세요.
