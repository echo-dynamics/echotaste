# 🎧 EchoTaste v4.5

**장르 태그 없이 순수 오디오 파형 물리만으로 분석하는 개인 사운드 취향 지도 · 숨은 명곡 발굴 · 자작곡 믹싱/편곡 코치**

[한국어](README.md) | [English](README_EN.md) | [日本語](README_JA.md) | [中文](README_ZH.md)

---

## ✨ v4.5 주요 업데이트
- **Orthogonal Late-Fusion + Soft OOD Gate (v4.5 핵심):** 정적 37지표 취향 헤드(`Engine A`, 약한 L2 정규화)와 288차원 시간 동역학 취향 헤드(`Engine B`, 강한 L2 정규화)를 각자 최적 정규화로 독립 학습해 후기 융합(`40:60`)하고, 기존 IQR 코리더를 `Soft OOD Gate (1.8σ)`로 전환했습니다. *(엄격한 중첩 5-Fold Track-Group CV 기준 실제 취향 트랙 AUC **54.4% → 70.5% (+16.1%p)**, Top-20 적중률 **60% → 80%** 달성 · 기존 `v34_final` 캐시 100% 호환)*
- **Decoupled Dual-Head 구조 (v4.4):** 비교군(👎)이 3곡 이상 쌓이면 발굴용 **취향 전용 헤드**(Ref vs. 실제 👎 비교군)와 자작곡 코치용 **열화 감지 전용 헤드**(Ref vs. 6종 합성 열화)를 완전 분리해 상호 간섭을 제거했습니다.
- **비편향 자기상관 BPM · 자유박 판정 (v4.3):** 1.5초 하이패스 베이스라인 제거 + 비편향 자기상관 + `find_peaks` 봉우리 검증 + 2배수 옥타브 보정으로 느린 앰비언트 곡의 가짜 고BPM 오인식을 제거하고 무박 곡은 `자유박 (Free)`으로 표시합니다.
- **100% 무료 · 무키(Zero-Key) 씬 그래프 발굴:** Deezer + Apple iTunes 30초 음원 보강에 더해, API 키가 필요 없는 **ListenBrainz + MusicBrainz** 협업 씬 그래프 탐색과 4스레드 병렬 프리페치, `-16 LUFS` 자동 음량 평준화 재생을 지원합니다.
- **4번 탭 (`📚 내 찜·취향 목록`) & 원곡 YouTube 직행:** 찜한 곡·비교군·넘긴 곡 관리, 텍스트/TXT 플레이리스트 내보내기, 원클릭 YouTube 검색 링크를 제공합니다.

---

## 🧠 듀얼 엔진 아키텍처 (100% 순수 파형 채점)

외부 API(ListenBrainz · MusicBrainz · Deezer · iTunes)는 후보 밴드와 30초 미리듣기 음원 수집에만 사용되며, 최종 일치도와 순위는 **100% 오디오 파형 물리**로만 계산됩니다.

| 엔진 | 역할 | 세부 구성 |
| :--- | :--- | :--- |
| **Engine A (정적·구간 음향, 37지표)** | 톤·공간·질감·화성 밸런스 + 취향 판별 | 6대역(`20Hz–16kHz`) × 5지표(`CLR_dB`, `SideRatio`, `ICCC`, `Flatness`, `ModDepth_dB`) + 전역 7지표(`Percussive_Ratio`, `Crest_P95`, `Peak_to_RMS`, `Global_ModDepth`, `Spectral_Flux`, `Harmonic_Change_Rate`, `Spectral_Entropy`). 발굴에서는 37차원 판별 헤드 + `Soft OOD Gate (1.8σ)`, 코치에서는 클러스터별 IQR 코리더(P25–P75) 채점. |
| **Engine B (연속 비대칭 TD-RC, 288차원)** | 시간 동역학·어택·그루브·잔향 | 14채널 AC-coupled 포락선 입력(`dt ≈ 11.61 ms`) → 3개 물리 시정수 뱅크(`Fast 5–25ms`, `Mid 30–200ms`, `Slow 0.15–2s`, 뱅크당 24노드) → 8초 창 `[Q10, Q50, Q90, Std]` 풀링 → **분리 듀얼 헤드 선형 리드아웃**. |

- **발굴 모드 (`score_candidate`):** 비교군 3곡↑ 시 `0.40 × Engine A 취향 헤드 + 0.60 × Engine B 취향 헤드(prox@1.60)` × `Soft OOD Gate (1.8σ)` (비교군 3곡 미만은 기존 IQR 코리더로 자동 동작)
- **자작곡 코치 모드 (`diagnose_full_demo`):** `0.60 × Engine A IQR 코리더 + 0.40 × Engine B 열화 감지 헤드` (믹싱 vs. 편곡 교차 처방 · 에너지 아크 · 저역 위상/모노 가드)

---

## 🚀 빠른 시작

### 로컬 실행 (Windows / macOS / Linux)
```bash
git clone https://github.com/echo-dynamics/echotaste.git
cd echotaste
python -m venv .venv
# Windows: .venv\Scripts\activate  |  macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```
- Windows에서는 `run_windows.bat`을 더블 클릭해 바로 실행할 수 있습니다.
- 로컬 음원은 `references/`(취향 곡), `contrast/`(비교군), `demo/`(자작곡) 폴더에 넣거나 웹 UI에서 바로 검색·업로드할 수 있습니다.
- 클라우드 환경에서는 브라우저 주소창(`?p=...`) 자동 동기화로 F5 새로고침 복원 및 북마크를 지원하며, 장기 보관용 JSON 백업/복원도 제공합니다.

---

## 📚 인용 (Citation)
연구나 워크플로우에서 EchoTaste를 활용하신 경우 `CITATION.cff`를 참고해 주세요.