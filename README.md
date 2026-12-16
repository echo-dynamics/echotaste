# 🎧 EchoTaste v4.7

**장르 태그 없이 순수 오디오 파형 물리만으로 분석하는 개인 사운드 취향 지도 · 숨은 명곡 발굴 · 자작곡 믹싱/편곡 코치**

[한국어](README.md) | [English](README_EN.md) | [日本語](README_JA.md) | [中文](README_ZH.md)

---

## ✨ v4.7 주요 업데이트
- **적응형 `Linear + WinRBF` 취향 헤드 (v4.7 핵심):** 아티스트 그룹 중첩 5-Fold CV 내부에서 선형(`LogisticRegression`)과 창 단위 비선형(`RBF-SVM`) 경계를 자동 비교합니다. 단일 무드 프로필에서는 안정적인 선형 헤드를 그대로 유지하고, 여러 장르가 섞인 복합 프로필에서 비선형 경계가 유의미한 이득(`+2.5%p↑`)을 보일 때만 `WinRBF` 또는 `50:50` 블렌드를 자동 활성화합니다. *(기존 `v34_final` 캐시 100% 호환 · 추가 의존성 0)*
- **아티스트 그룹 중첩(Nested) 5-Fold CV (v4.6–4.7):** 같은 아티스트·앨범의 곡을 동일 폴드로 묶고 내부 폴드에서만 하이퍼파라미터를 선택하도록 검증을 강화해, 앨범 마스터링 암기나 단일 루프 낙관 편향 없이 처음 보는 아티스트 기준의 정직한 구분 정확도를 산출합니다.
- **경량화 & 코치 열화 합성 개선 (v4.6):** 미사용 4번째 뱅크(`Beat(Gated)`) 연산을 제거해 TD-RC 계산 속도를 약 **25% 가속**하고, `Reverb_Wash` 열화 합성에 곡 파형 해시 기반 결정론적 IR 시드를 적용해 특정 리버브 암기를 차단했습니다.
- **Orthogonal Late-Fusion + Soft OOD Gate (v4.5):** 정적 37지표 취향 헤드(`Engine A`, 약한 L2)와 288차원 시간 동역학 취향 헤드(`Engine B`, 강한 L2)를 각자 최적 정규화로 독립 학습해 후기 융합(`40:60`)하고, IQR 코리더를 `Soft OOD Gate (1.8σ)`로 전환했습니다.
- **100% 무료 · 무키(Zero-Key) 씬 그래프 발굴 & 4번 탭 라이브러리:** Deezer + Apple iTunes 30초 음원 보강, **ListenBrainz + MusicBrainz** 협업 씬 그래프, 4스레드 병렬 프리페치, `-16 LUFS` 자동 음량 평준화 재생, 비편향 자기상관 BPM/`자유박 (Free)` 판정, 원클릭 YouTube 검색 링크를 지원합니다.

---

## 🧠 듀얼 엔진 아키텍처 (100% 순수 파형 채점)

외부 API(ListenBrainz · MusicBrainz · Deezer · iTunes)는 후보 밴드와 30초 미리듣기 음원 수집에만 사용되며, 최종 일치도와 순위는 **100% 오디오 파형 물리**로만 계산됩니다.

| 엔진 | 역할 | 세부 구성 |
| :--- | :--- | :--- |
| **Engine A (정적·구간 음향, 37지표)** | 톤·공간·질감·화성 밸런스 + 취향 판별 | 6대역(`20Hz–16kHz`) × 5지표(`CLR_dB`, `SideRatio`, `ICCC`, `Flatness`, `ModDepth_dB`) + 전역 7지표(`Percussive_Ratio`, `Crest_P95`, `Peak_to_RMS`, `Global_ModDepth`, `Spectral_Flux`, `Harmonic_Change_Rate`, `Spectral_Entropy`). 발굴에서는 37차원 적응형(`Linear`/`RBF`) 취향 헤드 + `Soft OOD Gate (1.8σ)`, 코치에서는 클러스터별 IQR 코리더(P25–P75) 채점. |
| **Engine B (연속 비대칭 TD-RC, 288차원)** | 시간 동역학·어택·그루브·잔향 | 14채널 AC-coupled 포락선 입력(`dt ≈ 11.61 ms`) → 3개 물리 시정수 뱅크(`Fast 5–25ms`, `Mid 30–200ms`, `Slow 0.15–2s`, 뱅크당 24노드) → 8초 창 `[Q10, Q50, Q90, Std]` 풀링 → **분리 듀얼 헤드(적응형 취향 헤드 + 6종 열화 감지 헤드)**. |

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
