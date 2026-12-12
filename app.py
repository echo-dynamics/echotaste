"""
EchoTaste v3.4 Final — Local & Cloud-Ready Web App (Streamlit)
Trilingual (한국어 / English / 日本語) GUI:
  - Custom JS Audio Player (Zero <audio> DOM element -> blocks right-click save & auto-pauses other tracks)
  - Real-Time Active Learning Re-Sorting + One-Click Undo on 👍 / 👎 / ✖
  - Auto-Filled Seed Artists from your Library + One-Click Starter Presets
  - Zero-Login Profile Backup / Restore (JSON without preview URLs) + Cloud Multi-User Isolation
"""

import csv
import io
import json
import random
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional, Set

import numpy as np
import streamlit as st
import streamlit.components.v1 as components

try:
    import plotly.graph_objects as go
    HAS_PLOTLY = True
except ImportError:
    HAS_PLOTLY = False
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

import echotaste_core as core

BASE_DIR = Path(__file__).resolve().parent
CACHE_DIR = BASE_DIR / "cache"
DEMO_DIR = BASE_DIR / "demo"
REPORTS_DIR = BASE_DIR / "reports"
IS_CLOUD = core.is_cloud_environment()

for _d in (BASE_DIR / "references", BASE_DIR / "contrast", DEMO_DIR, CACHE_DIR, REPORTS_DIR):
    _d.mkdir(parents=True, exist_ok=True)


# ==============================================================================
# Trilingual UI Copy + Rich Intuitive Tooltips (KO / EN / JA)
# ==============================================================================
I18N: Dict[str, Dict[str, str]] = {
    "ko": {
        "page_sub": "나만의 사운드 취향 지도 · 숨은 명곡 발굴 · 자작곡 믹싱 코치",
        "lib_status": "내 라이브러리 현황",
        "fav_songs": "취향 곡",
        "con_songs": "비교군",
        "vibe_types": "취향 타입",
        "model_fit": "구분 정확도",
        "help_fav": "내가 좋아하는 기준 곡 수입니다. 로컬 references/ 폴더와 앱에서 👍 누른 곡이 합쳐집니다. 10~25곡 정도면 아주 안정적인 취향 지도가 만들어집니다.",
        "help_con": "내 취향과 미묘하게 다르거나 덜 손이 가는 비교 곡 수입니다. 사운드 결은 비슷한데 덜 끌리는 곡을 10곡 이상 넣어주면 추천 경계면이 훨씬 날카로워집니다.",
        "help_vibes": "장르 태그 없이 순수 소리 특징(질감·공간·리듬·음색)만으로 내 취향 곡들을 자동 분류한 묶음 수입니다.",
        "help_fit": (
            "고정값이 아니라 곡을 추가(👍/👎)할 때마다 실시간으로 다시 계산됩니다! "
            "곡 1개씩 빼고 교차 검증(LOTO)했을 때, 내 취향 곡과 비교군·열화 사운드를 얼마나 잘 가르는지(0~100%) 보여줍니다. "
            "보통 75% 이상이면 안정적이며, 취향과 아주 비슷한 '미묘한 비교군(👎)'을 추가하면 시험이 어려워져 점수가 일시적으로 조금 내려갈 수 있지만 실제 추천은 더 정교해집니다."
        ),
        "refresh_btn": "🔄 폴더·취향 새로고침",
        "backup_header": "💾 프로필 백업 · 불러오기 (로그인 불필요)",
        "backup_desc": "로그인 없이 내 취향 목록을 JSON 파일로 저장해 두었다가, 다른 PC나 재접속 시 그대로 복원할 수 있어요.",
        "backup_dl": "⬇️ 현재 프로필 JSON 저장",
        "backup_ul": "⬆️ 백업 JSON 불러오기",
        "backup_replace": "기존 목록 덮어쓰기 (해제 시 합치기)",
        "backup_apply": "프로필 적용하기",
        "backup_ok": "프로필을 불러왔어요! ({n}곡 반영)",
        "backup_err": "올바른 EchoTaste 프로필 JSON 파일이 아니에요.",
        "cloud_badge": "☁️ 클라우드 세션 모드 (개인별 격리 · 저장하려면 위 JSON 백업을 이용하세요)",
        "sidebar_tip": (
            "💡 **Tip:** 로컬 음원이 없어도 **1번 탭에서 좋아하는 곡을 검색(30초 미리듣기)**하거나 "
            "스타터 프리셋으로 바로 체험할 수 있어요."
        ),
        "deezer_attr": "미리듣기 및 메타데이터 출처: Deezer Public API (임시 분석 후 즉시 파기)",
        "tab_dna": "🧬 내 사운드 취향",
        "tab_discover": "🧭 숨은 곡 발굴",
        "tab_coach": "🎚️ 자작곡 사운드 코치",
        "empty_title": "아직 등록된 취향 곡이 없어요!",
        "empty_desc": (
            "아래 **원클릭 스타터 프리셋**으로 바로 체험하거나, 검색창에서 좋아하는 노래 5~10곡을 찾아 **👍 내 취향**으로 추가해 보세요."
        ),
        "preset_header": "⚡ 10초 만에 바로 체험하기 (스타터 프리셋)",
        "preset_loaded": "프리셋 {n}곡을 추가했어요! 취향 지도를 생성합니다.",
        "add_online_header": "🔍 음원 파일 없이 곡 검색해서 취향 추가 (30초 미리듣기)",
        "search_placeholder": "예: Cocteau Twins, Slowdive, Radiohead, Grimes...",
        "search_btn": "검색",
        "btn_like": "👍 내 취향",
        "btn_contrast": "👎 스타일 아님",
        "btn_skip": "✖ 넘기기",
        "btn_undo": "↩️ 방금 작업 되돌리기",
        "undo_done": "방금 작업을 되돌렸어요!",
        "added_like": "취향에 추가했어요! 남은 후보 점수를 실시간으로 다시 정렬합니다.",
        "added_con": "비교군에 추가했어요! 남은 후보 점수를 실시간으로 다시 정렬합니다.",
        "skipped_msg": "이번 목록에서 넘겼어요.",
        "already_added": "이미 등록된 곡이에요.",
        "dna_section": "나의 평균 사운드 DNA",
        "axis_texture": "질감 밀도",
        "axis_texture_sub": "맑은 여백 ↔ 풍성한 노이즈벽",
        "help_texture": (
            "소리가 공간을 얼마나 촘촘하고 거칠게 채우는지 보여줍니다.\n\n"
            "• **낮음 (0~35):** 어쿠스틱 기타·피아노·미니멀 팝처럼 악기 사이 여백이 많고 깨끗한 질감\n"
            "• **중간 (40~65):** 일반적인 밴드·인디 록·일렉트로닉의 균형 잡힌 밀도\n"
            "• **높음 (70~100):** 슈게이즈 기타벽·퍼즈 디스토션·긴 잔향이 빈틈없이 겹쳐진 빽빽한 질감"
        ),
        "axis_space": "공간감",
        "axis_space_sub": "가까운 밀착 ↔ 몽환적 넓음",
        "help_space": (
            "이어폰/스피커에서 소리가 귀 가까이 중앙에 모이는지, 좌우로 넓게 퍼지는지 보여줍니다.\n\n"
            "• **낮음 (0~30):** 모노 성향, 로파이, 보컬·드럼이 바로 앞에서 직선적으로 들리는 드라이·밀착 믹스\n"
            "• **중간 (35~65):** 자연스러운 스테레오 배치와 적당한 리버브\n"
            "• **높음 (70~100):** 코러스·더블링·스테레오 리버브가 좌우 끝까지 감싸는 몽환적이고 광활한 공간감"
        ),
        "axis_rhythm": "리듬·타격감",
        "axis_rhythm_sub": "부유하는 흐름 ↔ 또렷한 펀치",
        "help_rhythm": (
            "박자의 규칙성, 드럼 비중, 순간 타격감(어택)의 세기를 종합한 지표입니다.\n\n"
            "• **낮음 (0~35):** 앰비언트·느린 발라드·변박처럼 박자가 흐르듯 부유하는 분위기\n"
            "• **중간 (40~65):** 자연스러운 밴드 그루브와 부드러운 리듬\n"
            "• **높음 (70~100):** IDM·신스팝·펑크처럼 킥·스네어 타격감이 쫀쫀하고 추진력이 강한 리듬"
        ),
        "axis_tone": "음색 밝기",
        "axis_tone_sub": "묵직·다크 ↔ 화사·에어리",
        "help_tone": (
            "저음(서브·베이스)과 고음(고중역·초고역 에어) 중 어느 쪽 에너지가 더 도드라지는지 보여줍니다.\n\n"
            "• **낮음 (0~35):** 베이스·중저역이 두텁고 고음이 부드럽게 눌린 묵직·다크·따뜻한 음색\n"
            "• **중간 (40~65):** 저역과 고역이 고르게 잡힌 중립 톤\n"
            "• **높음 (70~100):** 심벌·신스·보컬 숨소리·고역 기타 배음이 반짝이며 시원하게 열린 화사·에어리 톤"
        ),
        "vibe_section": "자동 분류된 나의 취향 타입",
        "tracks_unit": "곡",
        "rep_tracks": "대표곡",
        "map_section": "2D 사운드 취향 지도",
        "map_help_title": "❓ 이 지도의 가로·세로 축은 무슨 뜻인가요?",
        "map_help_intro": (
            "곡마다 측정한 37개 소리 특성(대역별 볼륨, 스테레오 넓이, 타격감, 잔향 밀도, 화성 변화 속도 등)을 "
            "**서로 차이가 가장 잘 드러나는 2개 축(PCA)**으로 압축해 평면에 펼쳐놓은 지도입니다. "
            "서로 **가까이 붙어 있는 곡일수록 실제 소리 결이 비슷**하며, 축의 의미는 내 라이브러리에 따라 자동으로 이름 붙습니다."
        ),
        "lib_manage": "등록된 취향·비교군 곡 목록 관리",
        "remove_btn": "삭제",
        "local_tag": "로컬",
        "online_tag": "30초 프리뷰",
        # Tab 2
        "disc_intro": "내 사운드 DNA를 기준으로 숨은 곡을 발굴합니다. 👍/👎를 누르면 목록에서 치워지고 **남은 후보들의 순위가 실시간으로 재정렬**됩니다.",
        "disc_need_ref": "먼저 **1번 탭(내 사운드 취향)**에서 좋아하는 곡을 3곡 이상 등록해 주세요.",
        "target_vibe": "집중할 취향 타입",
        "all_vibes": "전체 취향 통합",
        "disc_mode": "발굴 방식",
        "mode_online": "🌐 온라인 마이너 곡 우선 발굴 (30초 미리듣기)",
        "mode_local": "💾 내 컴퓨터 음악 폴더 고속 스캔 (3구간 30초)",
        "cloud_local_note": "클라우드 웹 환경에서는 내 컴퓨터 폴더에 직접 접근할 수 없어 **온라인 마이너 발굴 모드**만 사용할 수 있어요.",
        "online_sub": "탐색 전략",
        "online_artist": "비슷한 숨은 밴드 파고들기 (시드 아티스트별 균등 2단계 탐색)",
        "online_kw": "장르·분위기 키워드로 덜 알려진 곡 찾기",
        "seed_input": "기준 아티스트 (내 라이브러리에서 자동 추천 · 직접 수정 가능)",
        "kw_input": "장르·무드 키워드 (쉼표로 구분)",
        "max_fans": "유명 밴드 제외 기준 (팬 수 상한)",
        "help_max_fans": "Deezer 팔로워(팬) 수가 이 값보다 많은 유명 아티스트는 건너뛰고, 더 적은 언더그라운드·마이너 아티스트부터 먼저 발굴합니다. 낮출수록 더 깊고 생소한 곡이 나옵니다.",
        "scan_count": "분석할 최대 곡 수",
        "start_online": "🚀 마이너 곡 발굴 시작",
        "local_folder": "스캔할 로컬 음악 폴더 경로",
        "local_shuffle": "큰 폴더에서 무작위로 섞어서 뽑기",
        "start_local": "🚀 로컬 폴더 스캔 시작",
        "folder_not_found": "입력하신 폴더 경로를 찾을 수 없어요.",
        "no_new_files": "새로 스캔할 음원 파일이 없어요 (이미 등록되거나 넘긴 곡은 자동 제외됩니다).",
        "results_header": "남은 발굴 후보",
        "all_reviewed": "이번에 뽑힌 후보 곡을 모두 검토했어요! 위에서 다시 발굴을 눌러 새로운 곡을 찾아보세요.",
        "score_total": "취향 일치도",
        "score_balance": "사운드 밸런스",
        "score_flow": "흐름·질감",
        "open_link": "공식 페이지",
        "load_local_audio": "▶ 로컬 오디오 불러오기",
        "show_bottom3": "변별력 참고용: 가장 안 맞았던 하위 3곡 보기",
        "download_csv": "📥 남은 결과 CSV 다운로드",
        # Tab 3
        "coach_intro": "자작곡 데모나 테스트 음원을 올리면, 내 취향 타입을 기준으로 0초부터 끝까지 사운드를 진단하고 바로 써먹을 믹싱 팁을 알려드려요.",
        "coach_source": "진단할 음원 선택",
        "coach_upload": "파일 직접 올리기 (드래그 앤 드롭)",
        "coach_demo_folder": "demo/ 폴더에서 고르기",
        "upload_label": "WAV / FLAC / MP3 / M4A 파일 업로드",
        "demo_empty": "`demo/` 폴더에 음원이 없어요. 위에서 파일을 직접 올려보세요.",
        "coach_target": "비교 기준 취향 타입",
        "auto_match": "자동 매칭 (가장 가까운 내 취향 타입)",
        "analyze_btn": "🎚️ 사운드 정밀 진단 시작",
        "overall_match": "종합 사운드 일치도",
        "help_overall": "톤·공간 밸런스(60%)와 시간 흐름·질감(40%)을 합산한 점수입니다. 인트로/아웃트로의 조용한 페이드 구간은 제외하고 곡 본편만 공정하게 채점합니다.",
        "balance_score": "톤·공간 밸런스",
        "help_balance": "6개 주파수 대역 볼륨, 스테레오 넓이, 타격감, 잔향 여백, 화성 변화 속도가 목표 취향의 핵심 범위(25~75%) 안에 얼마나 잘 들어오는지 측정한 점수입니다.",
        "flow_score": "시간 흐름·질감",
        "help_flow": "다중 시정수 레저보아(5ms~2s)가 순간 어택, 리듬 그루브, 긴 리버브의 시간적 흐름을 내 취향 및 비교군과 대조해 채점한 점수입니다.",
        "matched_as": "비교 기준",
        "timeline_title": "구간별 사운드 일치도 타임라인 (0초 → 끝)",
        "timeline_caption": "흐린 회색 영역은 인트로/아웃트로 페이드 구간이라 평균 점수 집계에서 제외됩니다.",
        "weak_title": "곡에서 가장 아쉬운 구간 Top-3 (클릭해서 바로 듣기)",
        "jump_listen": "▶ 이 구간 바로 듣기",
        "eq_title": "6대역 사운드 밸런스 (기준 취향 범위 vs. 내 트랙)",
        "eq_caption": "진한 파란 띠가 내 취향의 핵심 범위(25~75%)입니다. 빨간 선이 파란 띠 밖으로 크게 벗어나면 위 믹싱 팁으로 다듬어 보세요.",
        "tips_title": "바로 적용해 볼 믹싱 코치 팁",
        "tips_good": "주요 사운드 지표들이 목표 취향 범위 안에 아주 안정적으로 들어와 있어요!",
        "tech_expander": "🔧 전문가용 상세 수치 보기 (대역별 이탈 강도 & 시정수 뱅크)",
        "bank_fast": "순간 타격·어택 (5–25ms)",
        "bank_mid": "리듬 바디·그루브 (30–200ms)",
        "bank_slow": "잔향·공간 지속감 (0.15–2s)",
    },
    "en": {
        "page_sub": "Personal Sound DNA Map · Obscure Track Discovery · Demo Mix Coach",
        "lib_status": "Your Library",
        "fav_songs": "Favorites",
        "con_songs": "Contrast",
        "vibe_types": "Vibe Types",
        "model_fit": "Separation",
        "help_fav": "Tracks defining your sound taste (local references/ folder + tracks you 👍 liked in-app). 10–25 tracks give a very solid taste map.",
        "help_con": "Tracks that don't quite click for you. Adding 10+ 'close-but-not-quite' tracks sharpens the taste boundary dramatically.",
        "help_vibes": "Number of distinct sound clusters automatically discovered from pure audio physics — no genre tags used.",
        "help_fit": (
            "Not a fixed number — it recalculates every time you add tracks (👍/👎)! "
            "It measures Leave-One-Track-Out accuracy (0–100%) separating your favorites from contrast tracks and synthetic mix defects. "
            "75%+ is healthy. Adding subtly different 'close call' 👎 tracks makes the test harder (so slight dips are normal), while making real recommendations much sharper."
        ),
        "refresh_btn": "🔄 Refresh Folders & Profile",
        "backup_header": "💾 Backup / Restore Profile (No Login)",
        "backup_desc": "Save your online likes & contrasts as a lightweight JSON file — no account needed. Upload it anytime to restore instantly.",
        "backup_dl": "⬇️ Download Profile JSON",
        "backup_ul": "⬆️ Upload Profile JSON",
        "backup_replace": "Replace current list (uncheck to merge)",
        "backup_apply": "Apply Profile",
        "backup_ok": "Profile loaded! ({n} tracks applied)",
        "backup_err": "That doesn't look like a valid EchoTaste profile JSON.",
        "cloud_badge": "☁️ Cloud Session Mode (Isolated per visitor — download JSON above to save your profile)",
        "sidebar_tip": (
            "💡 **Tip:** No local audio files? Search any song in **Tab 1** (30s previews) or click a Starter Preset to try immediately."
        ),
        "deezer_attr": "Previews & metadata via Deezer Public API (analyzed temporarily, never stored)",
        "tab_dna": "🧬 My Sound DNA",
        "tab_discover": "🧭 Discover Hidden Gems",
        "tab_coach": "🎚️ Demo Mix Coach",
        "empty_title": "No favorite tracks added yet!",
        "empty_desc": (
            "Try a **One-Click Starter Preset** below, or search 5–10 songs you love and click **👍 Like**."
        ),
        "preset_header": "⚡ Quick Try in 10 Seconds (Starter Presets)",
        "preset_loaded": "Added {n} preset tracks! Building your Sound DNA...",
        "add_online_header": "🔍 Build Taste Without Local Files (Search 30s Previews)",
        "search_placeholder": "e.g. Cocteau Twins, Slowdive, Radiohead, Grimes...",
        "search_btn": "Search",
        "btn_like": "👍 Like",
        "btn_contrast": "👎 Contrast",
        "btn_skip": "✖ Skip",
        "btn_undo": "↩️ Undo Last Action",
        "undo_done": "Undid your last action!",
        "added_like": "Added to favorites! Re-ranking remaining candidates in real time.",
        "added_con": "Added to contrast! Re-ranking remaining candidates in real time.",
        "skipped_msg": "Dismissed from this session.",
        "already_added": "Already in your library.",
        "dna_section": "Your Average Sound DNA",
        "axis_texture": "Texture Density",
        "axis_texture_sub": "Clean & Airy ↔ Lush Noise Wall",
        "help_texture": (
            "Measures how densely and grittily the sound fills the frequency canvas.\n\n"
            "• **Low (0–35):** Clean, spacious, acoustic or minimal arrangements with lots of breathing room\n"
            "• **Mid (40–65):** Balanced indie rock, synthpop, or electronic density\n"
            "• **High (70–100):** Thick shoegaze guitar walls, fuzz distortion, and saturated reverb wash"
        ),
        "axis_space": "Stereo Space",
        "axis_space_sub": "Close & Dry ↔ Dreamy Wide",
        "help_space": (
            "Measures how close/centered vs. wide/immersive the stereo image feels.\n\n"
            "• **Low (0–30):** Mono-leaning, lo-fi, or intimate upfront mixes sitting right in the center\n"
            "• **Mid (35–65):** Natural stereo spread with moderate room ambiance\n"
            "• **High (70–100):** Wide chorus, double-tracked guitars, and dreamy stereo reverb wrapping around your ears"
        ),
        "axis_rhythm": "Groove & Punch",
        "axis_rhythm_sub": "Floating Flow ↔ Crisp Punch",
        "help_rhythm": (
            "Combines beat regularity, drum presence, and transient attack strength.\n\n"
            "• **Low (0–35):** Ambient, beatless, or floating rubato textures with soft attacks\n"
            "• **Mid (40–65):** Relaxed live band groove or warm pulse\n"
            "• **High (70–100):** Tight IDM, synthpop, or punchy funk drums with crisp forward snap"
        ),
        "axis_tone": "Brightness",
        "axis_tone_sub": "Warm & Dark ↔ Bright & Airy",
        "help_tone": (
            "Shows the tilt between deep low-end weight and sparkling top-end brilliance.\n\n"
            "• **Low (0–35):** Warm, dark, bass-heavy tone with rolled-off highs\n"
            "• **Mid (40–65):** Evenly balanced lows and highs\n"
            "• **High (70–100):** Bright, airy shimmer with prominent cymbals, synths, and upper guitar harmonics"
        ),
        "vibe_section": "Your Auto-Detected Vibe Types",
        "tracks_unit": "tracks",
        "rep_tracks": "Examples",
        "map_section": "2D Sound Taste Map",
        "map_help_title": "❓ What do the horizontal & vertical axes mean?",
        "map_help_intro": (
            "This map compresses all 37 physical audio measurements (6-band levels, stereo width, punch, reverb density, harmonic motion) "
            "into the **2 directions (PCA)** that best separate your songs. **Closer dots sound more alike**, "
            "and each axis is automatically labeled from the sound trait it tracks most strongly in your library."
        ),
        "lib_manage": "Manage Favorite & Contrast Tracks",
        "remove_btn": "Remove",
        "local_tag": "Local",
        "online_tag": "30s Preview",
        # Tab 2
        "disc_intro": "Discover underground tracks online or forgotten gems in your local folders. Clicking 👍/👎 removes the track and **re-ranks the remaining queue in real time**.",
        "disc_need_ref": "Please add at least 3 favorite tracks in **Tab 1 (My Sound DNA)** first.",
        "target_vibe": "Target Vibe Type",
        "all_vibes": "All Vibe Types",
        "disc_mode": "Discovery Mode",
        "mode_online": "🌐 Online Obscure-First Discovery (30s Previews)",
        "mode_local": "💾 Local Folder Fast Scan (3-Point 30s)",
        "cloud_local_note": "Local folder scanning isn't available in cloud web mode. Use **Online Discovery** here, or run locally on your PC for FLAC folder scans.",
        "online_sub": "Search Strategy",
        "online_artist": "Dig for Underground Bands (Balanced 2-Hop Related Artists)",
        "online_kw": "Search Less-Known Tracks by Genre / Mood Keywords",
        "seed_input": "Seed Artists (auto-suggested from your library · editable)",
        "kw_input": "Genre / Mood Keywords (comma-separated)",
        "max_fans": "Mainstream Cutoff (Max Fans)",
        "help_max_fans": "Artists with more Deezer fans than this cap are skipped so you hear deeper underground bands first. Lower = more obscure.",
        "scan_count": "Max Tracks to Analyze",
        "start_online": "🚀 Start Obscure Discovery",
        "local_folder": "Local Music Folder Path to Scan",
        "local_shuffle": "Randomly sample across subfolders",
        "start_local": "🚀 Start Local Scan",
        "folder_not_found": "Could not find that folder path.",
        "no_new_files": "No new audio files found (already-added or skipped tracks are excluded).",
        "results_header": "Remaining Discovery Queue",
        "all_reviewed": "You've reviewed every track in this batch! Run Discovery again above to fetch fresh candidates.",
        "score_total": "Vibe Match",
        "score_balance": "Sound Balance",
        "score_flow": "Flow & Texture",
        "open_link": "Track Page",
        "load_local_audio": "▶ Load Local Audio",
        "show_bottom3": "Sanity Check: Lowest 3 Matches",
        "download_csv": "📥 Download Remaining CSV",
        # Tab 3
        "coach_intro": "Upload a demo or mix to get a second-by-second match timeline and practical DAW mixing tips tailored to your vibe.",
        "coach_source": "Choose Track Source",
        "coach_upload": "Upload File (Drag & Drop)",
        "coach_demo_folder": "Pick from demo/ Folder",
        "upload_label": "Upload WAV / FLAC / MP3 / M4A",
        "demo_empty": "No files in `demo/` yet. Use the file uploader above.",
        "coach_target": "Reference Vibe to Compare Against",
        "auto_match": "Auto-Match Closest Vibe Type",
        "analyze_btn": "🎚️ Analyze My Track",
        "overall_match": "Overall Vibe Match",
        "help_overall": "Combines Tone & Space Balance (60%) with Flow & Texture (40%) across the active body of your track (quiet intro/outro fades are excluded).",
        "balance_score": "Tone & Space Balance",
        "help_balance": "Measures how closely your 6-band EQ balance, stereo width, punch, harmonic motion, and dynamic breathing sit inside your target vibe's sweet spot (25–75%).",
        "flow_score": "Flow & Texture",
        "help_flow": "Multi-timescale reservoir (5ms–2s) score evaluating transient attack, groove body, and reverb sustain flow against your favorites and contrast set.",
        "matched_as": "Compared Against",
        "timeline_title": "Track Match Timeline (0s → End)",
        "timeline_caption": "Soft gray regions mark quiet intro/outro fades (excluded from overall averages).",
        "weak_title": "Top-3 Spots to Polish (Click to Jump & Listen)",
        "jump_listen": "▶ Jump Here",
        "eq_title": "6-Band Tonal Balance (Your Sweet Spot vs. Track)",
        "eq_caption": "The darker blue band is your target vibe's sweet spot (25–75%). Big departures in the red line map directly to the mixing tips above.",
        "tips_title": "Actionable Mixing Tips",
        "tips_good": "All major mix metrics sit cleanly inside your target sweet spot!",
        "tech_expander": "🔧 Technical Details (Deviations & TD-RC Timescale Banks)",
        "bank_fast": "Transient / Attack (5–25ms)",
        "bank_mid": "Body / Groove (30–200ms)",
        "bank_slow": "Reverb / Sustain (0.15–2s)",
    },
    "ja": {
        "page_sub": "自分だけの音の好みマップ · 隠れた名曲発掘 · 自作曲ミキシングコーチ",
        "lib_status": "ライブラリ状況",
        "fav_songs": "お気に入り",
        "con_songs": "比較用",
        "vibe_types": "好みタイプ",
        "model_fit": "判別スコア",
        "help_fav": "あなたの基準となるお気に入り曲数です（ローカル references/ とアプリ内で👍した曲の合計）。10〜25曲ほどあると安定した好みマップになります。",
        "help_con": "好みに少し合わない比較曲数です。音の雰囲気は近いのにピンと来ない曲を10曲以上入れると、好みの境界線がぐっと鋭くなります。",
        "help_vibes": "ジャンルタグを一切使わず、純粋な音の物理特徴（質感・空間・リズム・明るさ）だけで自動分類されたタイプ数です。",
        "help_fit": (
            "固定値ではなく、曲を追加（👍/👎）するたびに毎回リアルタイムで再計算されます！ "
            "1曲ずつ外して交差検証（LOTO）した際、お気に入り曲と比較曲・劣化音をどれだけ見分けられるか（0〜100%）を示します。"
            "75%以上なら良好で、好みに近い「微妙に合わない曲（👎）」を足すと難度が上がり一時的に少し下がることもありますが、実際のレコメンドはむしろ精度が上がります。"
        ),
        "refresh_btn": "🔄 フォルダ・好みを更新",
        "backup_header": "💾 プロフィール保存・復元（ログイン不要）",
        "backup_desc": "ログインなしで、お気に入り・比較用リストをJSONファイルとして保存できます。別のPCや次回アクセス時に読み込むだけで即復元できます。",
        "backup_dl": "⬇️ プロフィールJSONを保存",
        "backup_ul": "⬆️ 保存済みJSONを読み込む",
        "backup_replace": "現在のリストを上書き（外すと追加マージ）",
        "backup_apply": "プロフィールを適用",
        "backup_ok": "プロフィールを復元しました！（{n}曲を反映）",
        "backup_err": "有効なEchoTasteプロフィールJSONではありません。",
        "cloud_badge": "☁️ クラウドセッションモード（訪問者ごとに分離・保存は上のJSONバックアップを使用）",
        "sidebar_tip": (
            "💡 **ヒント:** ローカル音源がなくても、**タブ1の曲検索（30秒試聴）**やスタータープリセットですぐ試せます。"
        ),
        "deezer_attr": "試聴・メタデータ提供: Deezer Public API（一時解析後に即時破棄）",
        "tab_dna": "🧬 マイ好みDNA",
        "tab_discover": "🧭 隠れた名曲を発掘",
        "tab_coach": "🎚️ 自作曲コーチ",
        "empty_title": "まだお気に入り曲が登録されていません！",
        "empty_desc": (
            "下の**スタータープリセット**ですぐ試すか、検索欄から好きな曲を5〜10曲探して **👍 好み** に追加してみてください。"
        ),
        "preset_header": "⚡ 10秒ですぐ試す（スタータープリセット）",
        "preset_loaded": "プリセット{n}曲を追加しました！好みマップを作成します。",
        "add_online_header": "🔍 音源なしで曲検索して好みを登録（30秒試聴）",
        "search_placeholder": "例: Cocteau Twins, Slowdive, Radiohead, Grimes...",
        "search_btn": "検索",
        "btn_like": "👍 好み",
        "btn_contrast": "👎 違う",
        "btn_skip": "✖ スキップ",
        "btn_undo": "↩️ 直前の操作を戻す",
        "undo_done": "直前の操作を元に戻しました！",
        "added_like": "お気に入りに追加しました！残りの候補をリアルタイム再ランキングします。",
        "added_con": "比較用に追加しました！残りの候補をリアルタイム再ランキングします。",
        "skipped_msg": "今回のリストからスキップしました。",
        "already_added": "すでに登録されています。",
        "dna_section": "あなたの平均サウンドDNA",
        "axis_texture": "質感の密度",
        "axis_texture_sub": "クリアな余白 ↔ 音の壁",
        "help_texture": (
            "音が空間をどれだけ緻密・ザラつき感たっぷりに埋めているかを示します。\n\n"
            "• **低め (0〜35):** アコースティックやピアノのように楽器間の余白が広いクリアな質感\n"
            "• **中間 (40〜65):** バンドサウンドやインディー・電子音楽の標準的な密度\n"
            "• **高め (70〜100):** シューゲイザーの音の壁・ファズ歪み・深い残響が隙間なく重なる濃密な質感"
        ),
        "axis_space": "空間の広がり",
        "axis_space_sub": "近いドライ感 ↔ 浮遊ワイド",
        "help_space": (
            "音が中央に近くタイトに鳴るか、左右へ広く包み込むように広がるかを示します。\n\n"
            "• **低め (0〜30):** モノラル寄り・ローファイ・ボーカルやドラムが目の前で鳴るドライなミックス\n"
            "• **中間 (35〜65):** 自然なステレオ配置と適度な空気感\n"
            "• **高め (70〜100):** コーラス・ダブリング・深いステレオリバーブで浮遊感あふれる広い空間"
        ),
        "axis_rhythm": "リズム・アタック",
        "axis_rhythm_sub": "漂う流れ ↔ 輪郭あるパンチ",
        "help_rhythm": (
            "拍の規則性・打楽器の存在感・瞬間アタック（パンチ）の強さをまとめた指標です。\n\n"
            "• **低め (0〜35):** アンビエントや変拍子のように拍が柔らかく漂うサウンド\n"
            "• **中間 (40〜65):** 自然なバンドグルーヴや心地よい推進力\n"
            "• **高め (70〜100):** IDM・シンセポップ・ファンクのようにキックとスネアの輪郭が鋭いリズム"
        ),
        "axis_tone": "音色の明るさ",
        "axis_tone_sub": "ダーク・重厚 ↔ ブライト・華やか",
        "help_tone": (
            "低域（サブ・ベース）と高域（中高域・超高域の抜け）のどちらが際立つかを示します。\n\n"
            "• **低め (0〜35):** 低域がどっしりし高域が丸く落ち着いた、ウォームでダークな音色\n"
            "• **中間 (40〜65):** 低音から高音までフラットに整ったバランス\n"
            "• **高め (70〜100):** シンバルやシンセ、高域ギターの倍音が煌めく明るく華やかな音色"
        ),
        "vibe_section": "自動分類されたあなたの好みタイプ",
        "tracks_unit": "曲",
        "rep_tracks": "代表曲",
        "map_section": "2D サウンド好みマップ",
        "map_help_title": "❓ このマップの横軸・縦軸は何を表していますか？",
        "map_help_intro": (
            "各曲から抽出した37個の音の物理特徴（帯域バランス、ステレオ幅、アタック、残響密度、和声変化速度など）を、"
            "**曲同士の違いが最も大きく表れる2つの軸（PCA）**に圧縮した地図です。"
            "**近くに並んでいる曲ほど実際の音の感触が似ており**、軸の名前はあなたのライブラリに合わせて自動で付きます。"
        ),
        "lib_manage": "登録済みのお気に入り・比較曲リストを管理",
        "remove_btn": "削除",
        "local_tag": "ローカル",
        "online_tag": "30秒試聴",
        # Tab 2
        "disc_intro": "あなたのサウンドDNAをもとに隠れた名曲を発掘します。👍/👎を押すとリストから消え、**残りの候補がリアルタイムで再ランキング**されます。",
        "disc_need_ref": "先に **タブ1（マイ好みDNA）** でお気に入り曲を3曲以上登録してください。",
        "target_vibe": "狙う好みタイプ",
        "all_vibes": "すべての好みタイプ",
        "disc_mode": "発掘モード",
        "mode_online": "🌐 オンライン・マイナー優先発掘（30秒試聴）",
        "mode_local": "💾 ローカルフォルダ高速スキャン（3点×10秒）",
        "cloud_local_note": "クラウド版ではPC内のフォルダに直接アクセスできないため**オンライン発掘モード**のみ利用できます。",
        "online_sub": "探索方法",
        "online_artist": "似た隠れバンドを掘る（シード別均等・2段階探索）",
        "online_kw": "ジャンル・ムードキーワードで無名曲を探す",
        "seed_input": "シードアーティスト（ライブラリから自動提案・編集可）",
        "kw_input": "ジャンル・ムードのキーワード（カンマ区切り）",
        "max_fans": "有名バンド除外の上限ファン数",
        "help_max_fans": "Deezerファン数がこの値を超える有名バンドを除外し、より無名なアーティストから優先して発掘します。低くするほどディープな曲が出ます。",
        "scan_count": "解析する最大曲数",
        "start_online": "🚀 マイナー曲を発掘開始",
        "local_folder": "スキャンするローカル音楽フォルダのパス",
        "local_shuffle": "大きなフォルダからランダム抽出する",
        "start_local": "🚀 ローカルスキャン開始",
        "folder_not_found": "指定されたフォルダが見つかりませんでした。",
        "no_new_files": "新しくスキャンできる音源が見つかりません（登録済み・スキップ済みは自動除外）。",
        "results_header": "残りの発掘候補",
        "all_reviewed": "今回の候補曲をすべてチェックし終えました！上から再度発掘を実行してください。",
        "score_total": "好み一致度",
        "score_balance": "トーン・空間",
        "score_flow": "流れ・質感",
        "open_link": "公式ページ",
        "load_local_audio": "▶ ローカル音源を再生",
        "show_bottom3": "判別チェック用：最も合わなかった下位3曲を見る",
        "download_csv": "📥 残りの結果をCSVダウンロード",
        # Tab 3
        "coach_intro": "自作曲デモやテスト音源を入れると、好みタイプを基準に0秒から最後まで診断し、具体的なDAWミキシング助言を出します。",
        "coach_source": "診断する音源の選び方",
        "coach_upload": "ファイルをアップロード（ドラッグ＆ドロップ）",
        "coach_demo_folder": "demo/ フォルダから選ぶ",
        "upload_label": "WAV / FLAC / MP3 / M4A をアップロード",
        "demo_empty": "`demo/` フォルダに音源がありません。上のアップローダーを使ってください。",
        "coach_target": "比較する好みタイプ",
        "auto_match": "自動マッチ（最も近い好みタイプ）",
        "analyze_btn": "🎚️ サウンド詳細診断を開始",
        "overall_match": "総合マッチ度",
        "help_overall": "トーン・空間バランス（60%）と時間軸の流れ・質感（40%）を合算したスコアです。イントロ/アウトロの静かなフェードは除外して本編のみ採点します。",
        "balance_score": "トーン・空間バランス",
        "help_balance": "6帯域のEQバランス・ステレオ幅・アタック・和声変化・強弱の余白が、目標タイプのスイートスポット（25〜75%）にどれだけ収まっているかを示します。",
        "flow_score": "時間軸の流れ・質感",
        "help_flow": "多時定数レザバー（5ms〜2s）で瞬間アタック・グルーヴ・残響の流れを評価し、お気に入り曲と比較曲の境界線から採点します。",
        "matched_as": "比較基準",
        "timeline_title": "区間別マッチ度タイムライン（0秒 → 最後まで）",
        "timeline_caption": "薄いグレー部分はイントロ/アウトロのフェード区間のため平均スコアから除外しています。",
        "weak_title": "見直しポイント Top-3（押すとその秒数から試聴）",
        "jump_listen": "▶ ここから試聴",
        "eq_title": "6帯域トーンバランス（基準レンジ vs 自作曲）",
        "eq_caption": "濃い青帯が目標タイプのスイートスポット（25〜75%）です。赤い線が大きく外れている帯域が上のミキシング助言に対応しています。",
        "tips_title": "すぐ試せるミキシングのヒント",
        "tips_good": "主要なサウンド指標はすべて目標レンジ内にバランスよく収まっています！",
        "tech_expander": "🔧 詳細データを見る（帯域別の偏差・時定数バンク寄与）",
        "bank_fast": "瞬間アタック (5–25ms)",
        "bank_mid": "リズムボディ (30–200ms)",
        "bank_slow": "残響・サステイン (0.15–2s)",
    },
}


def t(key: str, lang: str) -> str:
    return I18N.get(lang, I18N["ko"]).get(key, I18N["en"].get(key, key))


# ==============================================================================
# Secure Custom JS Audio Player (Zero <audio> DOM -> Blocks Right-Click Save)
# + BroadcastChannel Auto-Pause (Playing one track pauses all others)
# ==============================================================================
def render_secure_audio_player(container, url: str, player_id: str) -> None:
    url_js = json.dumps(url)
    pid_js = json.dumps(player_id)
    html_code = f"""
    <!DOCTYPE html>
    <html>
    <head>
    <meta charset="utf-8">
    <style>
      * {{ box-sizing: border-box; user-select: none; -webkit-user-select: none; }}
      body {{
        margin: 0; padding: 2px 0; background: transparent;
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      }}
      .wrap {{
        display: flex; align-items: center; gap: 10px;
        height: 40px; padding: 0 12px; border-radius: 20px;
        background: rgba(128, 138, 156, 0.16);
        border: 1px solid rgba(128, 138, 156, 0.28);
      }}
      .btn {{
        width: 28px; height: 28px; border-radius: 50%; border: none;
        background: #2563eb; color: #ffffff; cursor: pointer;
        display: flex; align-items: center; justify-content: center;
        font-size: 12px; flex-shrink: 0; transition: background 0.15s;
      }}
      .btn:hover {{ background: #1d4ed8; }}
      .bar-wrap {{
        flex: 1; height: 6px; border-radius: 3px; cursor: pointer;
        background: rgba(128, 138, 156, 0.35); overflow: hidden;
      }}
      .bar-fill {{
        height: 100%; width: 0%; background: #3b82f6; border-radius: 3px;
        transition: width 0.08s linear;
      }}
      .tm {{
        font-size: 11px; color: #94a3b8; font-variant-numeric: tabular-nums;
        min-width: 68px; text-align: right; flex-shrink: 0;
      }}
    </style>
    </head>
    <body oncontextmenu="return false;">
      <div class="wrap" id="wrap">
        <button class="btn" id="playBtn" title="Play / Pause">▶</button>
        <div class="bar-wrap" id="barWrap"><div class="bar-fill" id="barFill"></div></div>
        <span class="tm" id="timeTxt">0:00 / 0:30</span>
      </div>
      <script>
        const url = {url_js};
        const pid = {pid_js};
        let audio = null;
        let ch = null;
        try {{ ch = new BroadcastChannel('echotaste_audio_sync'); }} catch (e) {{}}

        const btn = document.getElementById('playBtn');
        const barWrap = document.getElementById('barWrap');
        const barFill = document.getElementById('barFill');
        const timeTxt = document.getElementById('timeTxt');

        function fmt(s) {{
          if (!isFinite(s) || s < 0) return '0:00';
          const m = Math.floor(s / 60);
          const sec = Math.floor(s % 60);
          return m + ':' + (sec < 10 ? '0' : '') + sec;
        }}

        function ensureAudio() {{
          if (!audio) {{
            audio = new Audio(url);
            audio.preload = 'none';
            audio.addEventListener('timeupdate', () => {{
              const d = isFinite(audio.duration) ? audio.duration : 30;
              const pct = Math.min(100, (audio.currentTime / Math.max(d, 0.1)) * 100);
              barFill.style.width = pct + '%';
              timeTxt.textContent = fmt(audio.currentTime) + ' / ' + fmt(d);
            }});
            audio.addEventListener('ended', () => {{
              btn.textContent = '▶';
              barFill.style.width = '0%';
            }});
          }}
        }}

        if (ch) {{
          ch.onmessage = (ev) => {{
            if (ev.data && ev.data.playId && ev.data.playId !== pid && audio && !audio.paused) {{
              audio.pause();
              btn.textContent = '▶';
            }}
          }};
        }}

        btn.addEventListener('click', () => {{
          ensureAudio();
          if (audio.paused) {{
            if (ch) ch.postMessage({{ playId: pid }});
            audio.play().then(() => {{ btn.textContent = '⏸'; }}).catch(() => {{}});
          }} else {{
            audio.pause();
            btn.textContent = '▶';
          }}
        }});

        barWrap.addEventListener('click', (e) => {{
          ensureAudio();
          const rect = barWrap.getBoundingClientRect();
          const ratio = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
          const d = isFinite(audio.duration) ? audio.duration : 30;
          audio.currentTime = ratio * d;
        }});
      </script>
    </body>
    </html>
    """
    with container:
        components.html(html_code, height=46, scrolling=False)


# ==============================================================================
# Library State & Real-Time Re-Ranking Helpers
# ==============================================================================
def get_active_library() -> Dict[str, List[Dict]]:
    if IS_CLOUD:
        if "cloud_library" not in st.session_state:
            st.session_state["cloud_library"] = core.empty_library()
        return st.session_state["cloud_library"]
    return core.load_user_library(BASE_DIR)


def save_active_library(lib: Dict[str, List[Dict]]) -> None:
    if IS_CLOUD:
        st.session_state["cloud_library"] = lib
    else:
        core.save_user_library(BASE_DIR, lib)


def add_to_active_library(bucket: str, item: Dict) -> bool:
    lib = get_active_library()
    changed = core.add_item_to_library_dict(lib, bucket, item)
    save_active_library(lib)
    return changed


def remove_from_active_library(bucket: str, key_val: str) -> None:
    lib = get_active_library()
    core.remove_item_from_library_dict(lib, bucket, key_val)
    save_active_library(lib)


def get_or_load_engine(force_reload: bool = False) -> core.EchoTasteEngine:
    if force_reload or "engine" not in st.session_state:
        engine = core.EchoTasteEngine()
        prog_placeholder = st.empty()
        bar = prog_placeholder.progress(0.0, text="Loading your sound profile...")

        def _cb(frac: float, msg: str) -> None:
            bar.progress(min(1.0, max(0.0, frac)), text=f"Analyzing / Loading: {msg}")

        engine.fit_from_workspace(
            BASE_DIR,
            library_override=get_active_library(),
            include_local_folders=not IS_CLOUD,
            progress_cb=_cb,
        )
        prog_placeholder.empty()
        st.session_state["engine"] = engine
    return st.session_state["engine"]


def rescore_remaining_discovery(engine: core.EchoTasteEngine, target_arch_id: Optional[int], lang: str) -> None:
    """Instant real-time re-scoring of remaining discovery candidates from disk cache."""
    cur = st.session_state.get("disc_results", [])
    if not cur or not engine.is_fitted:
        return
    updated = []
    for r in cur:
        data = None
        if r["mode"] == "online":
            data, _, _ = core.load_or_compute_preview_track(r["id"], r.get("preview", ""), CACHE_DIR, engine.tdrc)
        else:
            fp = Path(r["path"])
            if fp.exists():
                try:
                    data, _ = core.load_or_compute_30s_local_3pt(fp, CACHE_DIR, engine.tdrc)
                except Exception:
                    data = None
        if data is not None:
            sc = engine.score_candidate(data, target_archetype_id=target_arch_id, lang=lang)
            updated.append({**r, **sc})
        else:
            updated.append(r)
    updated.sort(key=lambda x: x["total_score"], reverse=True)
    st.session_state["disc_results"] = updated


def dismiss_from_discovery(track_id: str) -> None:
    dismissed: Set[str] = st.session_state.setdefault("dismissed_ids", set())
    dismissed.add(str(track_id))
    cur = st.session_state.get("disc_results", [])
    st.session_state["disc_results"] = [r for r in cur if str(r.get("id", "")) != str(track_id)]


def push_undo_action(action: Dict) -> None:
    st.session_state["last_disc_action"] = action


def perform_undo(target_arch_id: Optional[int], lang: str) -> None:
    act = st.session_state.pop("last_disc_action", None)
    if not act:
        return
    tid = str(act["record"]["id"])
    st.session_state.setdefault("dismissed_ids", set()).discard(tid)
    if act["bucket"] is not None:
        remove_from_active_library(act["bucket"], act["key_val"])
    cur = st.session_state.get("disc_results", [])
    if not any(str(x.get("id", "")) == tid for x in cur):
        cur.insert(0, act["record"])
        st.session_state["disc_results"] = cur
    if act["bucket"] is not None:
        eng = get_or_load_engine(force_reload=True)
        rescore_remaining_discovery(eng, target_arch_id, lang)


# ==============================================================================
# Chart Builders
# ==============================================================================
PALETTE = ["#2563eb", "#9333ea", "#059669", "#ea580c"]


def _configure_cjk_matplotlib() -> None:
    plt.rcParams["font.sans-serif"] = [
        "Malgun Gothic", "Yu Gothic", "Meiryo", "AppleGothic",
        "Hiragino Sans", "Noto Sans CJK KR", "DejaVu Sans",
    ]
    plt.rcParams["axes.unicode_minus"] = False


def render_taste_map(engine: core.EchoTasteEngine, lang: str, overlay_demo: Optional[Dict] = None) -> None:
    if len(engine.ref_tracks) < 3:
        return

    x_title = engine.pca_axis_meta[0]["labels"][lang] if len(engine.pca_axis_meta) >= 1 else "Axis 1"
    y_title = engine.pca_axis_meta[1]["labels"][lang] if len(engine.pca_axis_meta) >= 2 else "Axis 2"

    if HAS_PLOTLY:
        fig = go.Figure()
        for arch in engine.archetypes:
            c = PALETTE[(arch["id"] - 1) % len(PALETTE)]
            idxs = arch["member_indices"]
            pts = engine.ref_track_pca_coords[idxs]
            names = [engine.ref_tracks[i]["name"] for i in idxs]
            hover = [
                f"<b>{engine.ref_tracks[i]['name']}</b><br>"
                f"Type {arch['id']}: {arch['names'][lang]}<br>"
                f"{t('axis_texture', lang)}: {engine.ref_tracks[i]['dna']['Texture']} | "
                f"{t('axis_space', lang)}: {engine.ref_tracks[i]['dna']['Space']}<br>"
                f"{t('axis_rhythm', lang)}: {engine.ref_tracks[i]['dna']['Rhythm']} | "
                f"{t('axis_tone', lang)}: {engine.ref_tracks[i]['dna']['Tone']}<br>"
                f"BPM: {engine.ref_tracks[i]['est_bpm']:.1f}"
                for i in idxs
            ]
            fig.add_trace(go.Scatter(
                x=pts[:, 0], y=pts[:, 1],
                mode="markers+text",
                text=[n[:18] for n in names],
                textposition="top center",
                textfont=dict(size=10),
                marker=dict(size=11, color=c, line=dict(width=1.2, color="white")),
                name=f"Type {arch['id']}: {arch['names'][lang]} ({arch['count']})",
                hovertext=hover,
                hoverinfo="text",
            ))

        if overlay_demo is not None:
            px, py = overlay_demo["pca_coord"]
            fig.add_trace(go.Scatter(
                x=[px], y=[py],
                mode="markers+text",
                text=[overlay_demo.get("title", "Demo")[:20]],
                textposition="bottom center",
                marker=dict(size=18, symbol="star", color="#dc2626", line=dict(width=1.2, color="#0f172a")),
                name="Target Track",
            ))

        fig.update_layout(
            height=470,
            margin=dict(l=20, r=20, t=24, b=20),
            xaxis_title=x_title,
            yaxis_title=y_title,
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
            template="plotly_white",
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        _configure_cjk_matplotlib()
        fig, ax = plt.subplots(figsize=(8.5, 4.8), dpi=120)
        for arch in engine.archetypes:
            c = PALETTE[(arch["id"] - 1) % len(PALETTE)]
            idxs = arch["member_indices"]
            pts = engine.ref_track_pca_coords[idxs]
            ax.scatter(pts[:, 0], pts[:, 1], s=70, color=c, label=f"Type {arch['id']}: {arch['names'][lang]}")
            for i in idxs:
                ax.annotate(engine.ref_tracks[i]["name"][:16], (engine.ref_track_pca_coords[i, 0], engine.ref_track_pca_coords[i, 1]), fontsize=8)
        ax.set_xlabel(x_title)
        ax.set_ylabel(y_title)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.25)
        st.pyplot(fig)
        plt.close(fig)


def render_timeline_chart(res: Dict, lang: str) -> None:
    times = np.array(res["times"])
    rms = np.array(res["rms"])
    active = np.array(res["active_mask"], dtype=bool)
    s_tot = np.array(res["scores_total"])
    s_a = np.array(res["scores_A"])
    s_b = np.array(res["scores_B"])
    rms_scaled = (rms / (np.max(rms) + core.EPS)) * 30.0
    time_labels = [core.fmt_mmss(float(x)) for x in times]

    if HAS_PLOTLY:
        fig = go.Figure()
        half_hop = 0.5 * core.HOP_SEC
        for tv, is_act in zip(times, active):
            if not is_act:
                fig.add_vrect(x0=max(0, float(tv) - half_hop), x1=float(tv) + half_hop, fillcolor="#cbd5e1", opacity=0.35, line_width=0)

        fig.add_trace(go.Scatter(
            x=times, y=rms_scaled, fill="tozeroy", mode="none",
            fillcolor="rgba(148,163,184,0.22)", name="Energy", hoverinfo="skip",
        ))
        fig.add_trace(go.Scatter(
            x=times, y=s_a, mode="lines", line=dict(color="#2563eb", dash="dash", width=1.6),
            name=t("balance_score", lang), customdata=time_labels,
            hovertemplate="%{customdata} | %{y:.1f}<extra></extra>",
        ))
        fig.add_trace(go.Scatter(
            x=times, y=s_b, mode="lines", line=dict(color="#9333ea", dash="dot", width=1.8),
            name=t("flow_score", lang), customdata=time_labels,
            hovertemplate="%{customdata} | %{y:.1f}<extra></extra>",
        ))
        fig.add_trace(go.Scatter(
            x=times, y=s_tot, mode="lines", line=dict(color="#0f172a", width=2.8),
            name=t("overall_match", lang), customdata=time_labels,
            hovertemplate="<b>%{customdata}</b> — %{y:.1f} / 100<extra></extra>",
        ))

        if res["weak_sections"]:
            wx = [w["time"] for w in res["weak_sections"]]
            wy = [w["score"] for w in res["weak_sections"]]
            wtxt = [f"{core.fmt_mmss(w['time'])} ({w['score']:.0f})" for w in res["weak_sections"]]
            whov = [f"<b>{core.fmt_mmss(w['time'])}</b> ({w['score']:.1f})<br>{w['top_issue_friendly']}" for w in res["weak_sections"]]
            fig.add_trace(go.Scatter(
                x=wx, y=wy, mode="markers+text", text=wtxt, textposition="bottom center",
                marker=dict(size=11, color="#dc2626", line=dict(width=1.2, color="white")),
                name="Focus Spots", hovertext=whov, hoverinfo="text",
            ))

        fig.update_layout(
            height=360,
            yaxis=dict(range=[0, 105], title="Match (0-100)"),
            xaxis=dict(title="Time (sec)"),
            margin=dict(l=20, r=20, t=20, b=20),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
            template="plotly_white",
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        _configure_cjk_matplotlib()
        fig, ax = plt.subplots(figsize=(10, 3.6), dpi=120)
        ax.fill_between(times, 0, rms_scaled, color="#cbd5e1", alpha=0.4)
        ax.plot(times, s_a, "--", color="#2563eb", label=t("balance_score", lang))
        ax.plot(times, s_b, ":", color="#9333ea", label=t("flow_score", lang))
        ax.plot(times, s_tot, "-", color="#0f172a", lw=2.2, label=t("overall_match", lang))
        ax.set_ylim(0, 105)
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=8)
        st.pyplot(fig)
        plt.close(fig)


def render_eq_corridor_chart(eq: Dict, lang: str) -> None:
    x = eq["band_labels"]
    if HAS_PLOTLY:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=x, y=eq["p90"], mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip"))
        fig.add_trace(go.Scatter(
            x=x, y=eq["p10"], mode="lines", line=dict(width=0), fill="tonexty",
            fillcolor="rgba(147,197,253,0.22)", name="10–90% Range", hoverinfo="skip",
        ))
        fig.add_trace(go.Scatter(x=x, y=eq["p75"], mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip"))
        fig.add_trace(go.Scatter(
            x=x, y=eq["p25"], mode="lines", line=dict(width=0), fill="tonexty",
            fillcolor="rgba(59,130,246,0.34)", name="Sweet Spot (25–75%)", hoverinfo="skip",
        ))
        fig.add_trace(go.Scatter(
            x=x, y=eq["med"], mode="lines", line=dict(color="#1d4ed8", dash="dash", width=1.6),
            name="Reference Center",
        ))
        fig.add_trace(go.Scatter(
            x=x, y=eq["demo"], mode="lines+markers", line=dict(color="#dc2626", width=2.8),
            marker=dict(size=8), name="Your Track",
        ))
        fig.update_layout(
            height=340,
            yaxis_title="Relative Balance (dB)",
            margin=dict(l=20, r=20, t=20, b=20),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
            template="plotly_white",
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        _configure_cjk_matplotlib()
        idx = np.arange(len(x))
        fig, ax = plt.subplots(figsize=(6.5, 3.6), dpi=120)
        ax.fill_between(idx, eq["p25"], eq["p75"], color="#3b82f6", alpha=0.35)
        ax.plot(idx, eq["med"], "--", color="#1d4ed8")
        ax.plot(idx, eq["demo"], "-o", color="#dc2626", lw=2.2)
        ax.set_xticks(idx)
        ax.set_xticklabels(eq["bands"])
        ax.grid(True, alpha=0.25)
        st.pyplot(fig)
        plt.close(fig)


# ==============================================================================
# Main Streamlit Application
# ==============================================================================
def main() -> None:
    st.set_page_config(page_title="EchoTaste", page_icon="🎧", layout="wide")

    with st.sidebar:
        st.title("🎧 EchoTaste")
        lang = st.selectbox(
            "Language / 언어 / 言語",
            options=["ko", "en", "ja"],
            format_func=lambda x: {"ko": "한국어", "en": "English", "ja": "日本語"}[x],
            index=0,
        )
        st.caption(t("page_sub", lang))
        if IS_CLOUD:
            st.caption(t("cloud_badge", lang))
        st.divider()

        if st.button(t("refresh_btn", lang), use_container_width=True):
            get_or_load_engine(force_reload=True)
            st.rerun()

    engine = get_or_load_engine(force_reload=False)

    with st.sidebar:
        st.subheader(t("lib_status", lang))
        c1, c2 = st.columns(2)
        c1.metric(t("fav_songs", lang), len(engine.ref_tracks), help=t("help_fav", lang))
        c2.metric(t("con_songs", lang), len(engine.contrast_tracks), help=t("help_con", lang))
        c3, c4 = st.columns(2)
        c3.metric(t("vibe_types", lang), len(engine.archetypes), help=t("help_vibes", lang))
        auc_txt = f"{engine.loto_auc * 100:.0f}%" if engine.loto_auc is not None else "—"
        c4.metric(t("model_fit", lang), auc_txt, help=t("help_fit", lang))

        st.divider()
        with st.expander(t("backup_header", lang), expanded=IS_CLOUD):
            st.caption(t("backup_desc", lang))
            cur_lib = get_active_library()
            export_str = core.export_profile_json(cur_lib, engine)
            st.download_button(
                t("backup_dl", lang),
                data=export_str.encode("utf-8"),
                file_name=f"echotaste_profile_{time.strftime('%Y%m%d')}.json",
                mime="application/json",
                use_container_width=True,
            )
            up_json = st.file_uploader(t("backup_ul", lang), type=["json"], key="profile_upload")
            replace_mode = st.checkbox(t("backup_replace", lang), value=False)
            if up_json is not None and st.button(t("backup_apply", lang), use_container_width=True):
                try:
                    merged, added_n = core.merge_imported_profile(
                        cur_lib, up_json.getvalue().decode("utf-8"), replace=replace_mode
                    )
                    save_active_library(merged)
                    st.toast(t("backup_ok", lang).format(n=added_n))
                    get_or_load_engine(force_reload=True)
                    st.rerun()
                except Exception:
                    st.error(t("backup_err", lang))

        st.divider()
        st.info(t("sidebar_tip", lang))
        st.caption(t("deezer_attr", lang))

    tab1, tab2, tab3 = st.tabs([
        t("tab_dna", lang),
        t("tab_discover", lang),
        t("tab_coach", lang),
    ])

    # ==========================================================================
    # TAB 1: My Sound DNA & Zero-Local-File Track Search + Starter Presets
    # ==========================================================================
    with tab1:
        # One-Click Starter Presets (expanded when library is empty)
        with st.expander(t("preset_header", lang), expanded=not engine.is_fitted):
            pcols = st.columns(len(core.STARTER_PRESETS))
            for pcol, (pkey, pmeta) in zip(pcols, core.STARTER_PRESETS.items()):
                if pcol.button(pmeta[lang], key=f"preset_{pkey}", use_container_width=True):
                    with st.spinner("Loading preset tracks..."):
                        tracks = core.fetch_starter_preset_tracks(pkey)
                        added_cnt = 0
                        for tr in tracks:
                            if add_to_active_library("online_refs", tr):
                                added_cnt += 1
                    st.toast(t("preset_loaded", lang).format(n=added_cnt))
                    get_or_load_engine(force_reload=True)
                    st.rerun()

        with st.expander(t("add_online_header", lang), expanded=not engine.is_fitted):
            scol1, scol2 = st.columns([4, 1])
            q = scol1.text_input("search_q", placeholder=t("search_placeholder", lang), label_visibility="collapsed")
            if scol2.button(t("search_btn", lang), use_container_width=True) and q.strip():
                with st.spinner("Searching..."):
                    st.session_state["online_search_results"] = core.search_deezer_tracks(q.strip(), limit=8)

            search_res = st.session_state.get("online_search_results", [])
            for item in search_res:
                r1, r2, r3, r4 = st.columns([2.8, 2.8, 1.2, 1.2])
                r1.markdown(f"**{item['artist']}** — {item['title']}")
                if item.get("preview"):
                    render_secure_audio_player(r2, item["preview"], f"search_{item['id']}")
                if r3.button(t("btn_like", lang), key=f"s_like_{item['id']}", use_container_width=True):
                    if add_to_active_library("online_refs", item):
                        st.session_state["online_search_results"] = [
                            x for x in search_res if x["id"] != item["id"]
                        ]
                        st.toast(t("added_like", lang))
                        get_or_load_engine(force_reload=True)
                        st.rerun()
                    else:
                        st.toast(t("already_added", lang))
                if r4.button(t("btn_contrast", lang), key=f"s_con_{item['id']}", use_container_width=True):
                    if add_to_active_library("online_contrast", item):
                        st.session_state["online_search_results"] = [
                            x for x in search_res if x["id"] != item["id"]
                        ]
                        st.toast(t("added_con", lang))
                        get_or_load_engine(force_reload=True)
                        st.rerun()
                    else:
                        st.toast(t("already_added", lang))

        if not engine.is_fitted:
            st.warning(f"### {t('empty_title', lang)}\n{t('empty_desc', lang)}")
        else:
            st.subheader(t("dna_section", lang))
            g = engine.global_dna
            d1, d2, d3, d4 = st.columns(4)
            d1.metric(t("axis_texture", lang), f"{g['Texture']:.1f} / 100", help=t("help_texture", lang))
            d1.caption(t("axis_texture_sub", lang))
            d2.metric(t("axis_space", lang), f"{g['Space']:.1f} / 100", help=t("help_space", lang))
            d2.caption(t("axis_space_sub", lang))
            d3.metric(t("axis_rhythm", lang), f"{g['Rhythm']:.1f} / 100", help=t("help_rhythm", lang))
            d3.caption(t("axis_rhythm_sub", lang))
            d4.metric(t("axis_tone", lang), f"{g['Tone']:.1f} / 100", help=t("help_tone", lang))
            d4.caption(t("axis_tone_sub", lang))

            st.divider()
            st.subheader(t("vibe_section", lang))
            cols = st.columns(len(engine.archetypes))
            for col, arch in zip(cols, engine.archetypes):
                ad = arch["dna"]
                with col.container(border=True):
                    st.markdown(f"#### Type {arch['id']} · {arch['names'][lang]}")
                    st.caption(f"**{arch['count']} {t('tracks_unit', lang)}** ({arch['share_pct']}%)")
                    st.progress(int(ad["Texture"]) / 100.0, text=f"{t('axis_texture', lang)}: {ad['Texture']:.0f}")
                    st.progress(int(ad["Space"]) / 100.0, text=f"{t('axis_space', lang)}: {ad['Space']:.0f}")
                    st.progress(int(ad["Rhythm"]) / 100.0, text=f"{t('axis_rhythm', lang)}: {ad['Rhythm']:.0f}")
                    st.progress(int(ad["Tone"]) / 100.0, text=f"{t('axis_tone', lang)}: {ad['Tone']:.0f}")
                    samples = ", ".join(arch["tracks"][:5])
                    if len(arch["tracks"]) > 5:
                        samples += f" (+{len(arch['tracks']) - 5})"
                    st.caption(f"**{t('rep_tracks', lang)}:** {samples}")

            st.divider()
            st.subheader(t("map_section", lang))
            with st.expander(t("map_help_title", lang)):
                st.markdown(t("map_help_intro", lang))
                for ax_m in engine.pca_axis_meta:
                    st.markdown(f"- {ax_m['details'][lang]}")
            render_taste_map(engine, lang)

            with st.expander(t("lib_manage", lang)):
                lib = get_active_library()
                mcol1, mcol2 = st.columns(2)
                with mcol1:
                    st.markdown(f"**👍 {t('fav_songs', lang)} ({len(engine.ref_tracks)})**")
                    for tr in engine.ref_tracks:
                        badge = t("online_tag", lang) if tr["source"] == "online" else t("local_tag", lang)
                        lc1, lc2 = st.columns([4, 1])
                        lc1.write(f"• {tr['name']}  `{badge}`")
                        is_json_managed = (
                            tr["source"] == "online"
                            or any(x.get("path") == tr["id"] for x in lib.get("local_refs", []))
                        )
                        if is_json_managed:
                            bucket = "online_refs" if tr["source"] == "online" else "local_refs"
                            if lc2.button(t("remove_btn", lang), key=f"rm_r_{tr['id']}"):
                                remove_from_active_library(bucket, tr["id"])
                                get_or_load_engine(force_reload=True)
                                st.rerun()
                with mcol2:
                    st.markdown(f"**👎 {t('con_songs', lang)} ({len(engine.contrast_tracks)})**")
                    for tr in engine.contrast_tracks:
                        badge = t("online_tag", lang) if tr["source"] == "online" else t("local_tag", lang)
                        lc1, lc2 = st.columns([4, 1])
                        lc1.write(f"• {tr['name']}  `{badge}`")
                        is_json_managed = (
                            tr["source"] == "online"
                            or any(x.get("path") == tr["id"] for x in lib.get("local_contrast", []))
                        )
                        if is_json_managed:
                            bucket = "online_contrast" if tr["source"] == "online" else "local_contrast"
                            if lc2.button(t("remove_btn", lang), key=f"rm_c_{tr['id']}"):
                                remove_from_active_library(bucket, tr["id"])
                                get_or_load_engine(force_reload=True)
                                st.rerun()

    # ==========================================================================
    # TAB 2: Discover Hidden Gems (Real-Time Re-Ranking + Undo + Secure Player)
    # ==========================================================================
    with tab2:
        st.caption(t("disc_intro", lang))
        if not engine.is_fitted:
            st.warning(t("disc_need_ref", lang))
        else:
            vibe_options = [None] + [a["id"] for a in engine.archetypes]
            vibe_fmt = lambda vid: (
                t("all_vibes", lang) if vid is None
                else f"Type {vid}: {next(a['names'][lang] for a in engine.archetypes if a['id'] == vid)}"
            )
            c_top1, c_top2 = st.columns([2, 2])
            target_arch_id = c_top1.selectbox(t("target_vibe", lang), options=vibe_options, format_func=vibe_fmt)

            if IS_CLOUD:
                disc_mode = "online"
                c_top2.info(t("cloud_local_note", lang))
            else:
                disc_mode = c_top2.radio(
                    t("disc_mode", lang),
                    options=["online", "local"],
                    format_func=lambda m: t("mode_online", lang) if m == "online" else t("mode_local", lang),
                    horizontal=True,
                )

            st.divider()
            dismissed_ids: Set[str] = st.session_state.setdefault("dismissed_ids", set())
            known_online_ids = {
                str(tr["id"]) for tr in engine.ref_tracks + engine.contrast_tracks if tr["source"] == "online"
            } | dismissed_ids

            if disc_mode == "online":
                sub_strategy = st.radio(
                    t("online_sub", lang),
                    options=["artists", "keywords"],
                    format_func=lambda s: t("online_artist", lang) if s == "artists" else t("online_kw", lang),
                    horizontal=True,
                )
                oc1, oc2, oc3 = st.columns([3, 1.5, 1.2])
                if sub_strategy == "artists":
                    default_seeds = engine.suggest_seed_artists(target_arch_id=target_arch_id, max_seeds=4)
                    seeds_raw = oc1.text_input(
                        t("seed_input", lang),
                        value=default_seeds,
                        key=f"seeds_input_{target_arch_id}_{len(engine.ref_tracks)}",
                    )
                    max_fans = oc2.slider(
                        t("max_fans", lang),
                        min_value=5000, max_value=250000, value=60000, step=5000,
                        help=t("help_max_fans", lang),
                    )
                else:
                    kw_raw = oc1.text_input(t("kw_input", lang), value="shoegaze, dream pop, ethereal wave")
                    max_fans = 80000
                max_n = oc3.slider(t("scan_count", lang), min_value=10, max_value=50, value=24, step=2)

                if st.button(t("start_online", lang), type="primary"):
                    exclude_set = {tr["name"].lower() for tr in engine.ref_tracks}
                    status_box = st.empty()
                    prog = st.progress(0.0)
                    if sub_strategy == "artists":
                        seeds = [s.strip() for s in seeds_raw.split(",") if s.strip()]
                        cands = core.gather_obscure_by_artists_balanced(
                            seeds, min_fans=200, max_fans=max_fans, max_candidates=max_n,
                            exclude_names=exclude_set, exclude_ids=known_online_ids,
                            status_cb=lambda m: status_box.info(m),
                        )
                    else:
                        kws = [k.strip() for k in kw_raw.split(",") if k.strip()]
                        status_box.info("Searching tracks...")
                        cands = core.gather_obscure_by_keywords(
                            kws, max_candidates=max_n, exclude_names=exclude_set, exclude_ids=known_online_ids
                        )

                    results = []
                    for i, c in enumerate(cands, 1):
                        prog.progress(i / max(len(cands), 1), text=f"({i}/{len(cands)}) {c['artist']} - {c['title']}")
                        data, _, _ = core.load_or_compute_preview_track(c["id"], c["preview"], CACHE_DIR, engine.tdrc)
                        if data is None:
                            continue
                        sc = engine.score_candidate(data, target_archetype_id=target_arch_id, lang=lang)
                        results.append({"mode": "online", **c, **sc})

                    status_box.empty()
                    prog.empty()
                    results.sort(key=lambda r: r["total_score"], reverse=True)
                    st.session_state["disc_results"] = results
                    st.session_state["disc_ran_once"] = True
            else:
                lc1, lc2, lc3 = st.columns([3.2, 1.2, 1.4])
                folder_raw = lc1.text_input(t("local_folder", lang), placeholder=r"D:\Music\Shoegaze&Dreampop")
                max_n_loc = lc2.number_input(t("scan_count", lang), min_value=5, max_value=500, value=40, step=5)
                do_shuffle = lc3.checkbox(t("local_shuffle", lang), value=True)

                if st.button(t("start_local", lang), type="primary"):
                    target_dir = Path(folder_raw.strip().strip('"').strip("'")).expanduser()
                    if not target_dir.exists() or not target_dir.is_dir():
                        st.error(t("folder_not_found", lang))
                    else:
                        known_stems = {tr["name"].lower() for tr in engine.ref_tracks + engine.contrast_tracks}
                        all_files = [
                            p for p in target_dir.rglob("*")
                            if p.is_file() and p.suffix.lower() in core.AUDIO_EXTS
                            and core.clean_track_title(p.stem).lower() not in known_stems
                            and str(p) not in dismissed_ids
                        ]
                        if not all_files:
                            st.warning(t("no_new_files", lang))
                        else:
                            if len(all_files) > int(max_n_loc):
                                if do_shuffle:
                                    random.shuffle(all_files)
                                else:
                                    all_files.sort()
                                scan_files = all_files[:int(max_n_loc)]
                            else:
                                all_files.sort()
                                scan_files = all_files

                            prog = st.progress(0.0)
                            results = []
                            for i, fp in enumerate(scan_files, 1):
                                prog.progress(i / len(scan_files), text=f"({i}/{len(scan_files)}) {fp.name}")
                                try:
                                    data, _ = core.load_or_compute_30s_local_3pt(fp, CACHE_DIR, engine.tdrc)
                                except Exception:
                                    continue
                                sc = engine.score_candidate(data, target_archetype_id=target_arch_id, lang=lang)
                                results.append({
                                    "mode": "local",
                                    "id": str(fp),
                                    "path": str(fp),
                                    "artist": fp.parent.name,
                                    "title": core.clean_track_title(fp.stem),
                                    "fans": -1,
                                    "preview": "",
                                    "link": str(fp),
                                    **sc,
                                })
                            prog.empty()
                            results.sort(key=lambda r: r["total_score"], reverse=True)
                            st.session_state["disc_results"] = results
                            st.session_state["disc_ran_once"] = True

            # Render Discovery Queue
            results = st.session_state.get("disc_results", [])
            if results:
                st.divider()
                top_n = min(15, len(results))
                rh1, rh_undo, rh2 = st.columns([2.6, 1.2, 1.2])
                rh1.subheader(f"✨ {t('results_header', lang)} ({len(results)})")

                if st.session_state.get("last_disc_action"):
                    if rh_undo.button(t("btn_undo", lang), use_container_width=True):
                        perform_undo(target_arch_id, lang)
                        st.toast(t("undo_done", lang))
                        st.rerun()

                buf = io.StringIO()
                writer = csv.DictWriter(buf, fieldnames=[
                    "rank", "total_score", "score_A", "score_B", "best_arch_id",
                    "artist", "title", "fans", "est_bpm", "diff_note", "link",
                ])
                writer.writeheader()
                for rk, r in enumerate(results, 1):
                    writer.writerow({
                        "rank": rk, "total_score": r["total_score"], "score_A": r["score_A"],
                        "score_B": r["score_B"], "best_arch_id": r["best_arch_id"],
                        "artist": r["artist"], "title": r["title"], "fans": r.get("fans", -1),
                        "est_bpm": r["est_bpm"], "diff_note": r["diff_note"], "link": r.get("link", ""),
                    })
                rh2.download_button(
                    t("download_csv", lang),
                    data=buf.getvalue().encode("utf-8-sig"),
                    file_name=f"echotaste_discover_{time.strftime('%Y%m%d_%H%M')}.csv",
                    mime="text/csv",
                    use_container_width=True,
                )

                for rank_i, r in enumerate(results[:top_n], 1):
                    with st.container(border=True):
                        col_info, col_play, col_fb = st.columns([3.0, 2.3, 1.8])
                        fan_badge = f" · 👥 {r['fans']:,}" if r.get("fans", -1) >= 0 else ""
                        col_info.markdown(
                            f"**#{rank_i} &nbsp; {r['artist']} — {r['title']}**  "
                            f"`{r['total_score']:.1f}%` &nbsp; *(Type {r['best_arch_id']} · {r['est_bpm']} BPM{fan_badge})*"
                        )
                        dna = r["dna"]
                        col_info.caption(
                            f"{t('score_balance', lang)}: **{r['score_A']:.0f}** | "
                            f"{t('score_flow', lang)}: **{r['score_B']:.0f}**  ·  "
                            f"{t('axis_texture', lang)} {dna['Texture']:.0f} / "
                            f"{t('axis_space', lang)} {dna['Space']:.0f} / "
                            f"{t('axis_rhythm', lang)} {dna['Rhythm']:.0f} / "
                            f"{t('axis_tone', lang)} {dna['Tone']:.0f}  ·  "
                            f"*{r['diff_note']}*"
                        )

                        if r["mode"] == "online":
                            if r.get("preview"):
                                render_secure_audio_player(col_play, r["preview"], f"disc_{r['id']}")
                            if r.get("link"):
                                col_play.markdown(f"[{t('open_link', lang)} ↗]({r['link']})")
                        else:
                            play_key = f"play_loc_{r['id']}"
                            if col_play.button(t("load_local_audio", lang), key=play_key, use_container_width=True):
                                st.session_state[f"loaded_{play_key}"] = True
                            if st.session_state.get(f"loaded_{play_key}"):
                                fp = Path(r["path"])
                                if fp.exists():
                                    col_play.audio(fp.read_bytes())

                        fb_item = (
                            {
                                "id": r["id"], "artist": r["artist"], "title": r["title"],
                                "preview": r.get("preview", ""), "link": r.get("link", ""),
                            }
                            if r["mode"] == "online"
                            else {"path": r["path"], "title": r["title"]}
                        )
                        b_like = "online_refs" if r["mode"] == "online" else "local_refs"
                        b_con = "online_contrast" if r["mode"] == "online" else "local_contrast"
                        key_val = r["id"] if r["mode"] == "online" else r["path"]

                        fb1, fb2 = col_fb.columns(2)
                        if fb1.button(t("btn_like", lang), key=f"d_like_{r['id']}", use_container_width=True):
                            add_to_active_library(b_like, fb_item)
                            push_undo_action({"record": r, "bucket": b_like, "key_val": key_val})
                            dismiss_from_discovery(r["id"])
                            eng = get_or_load_engine(force_reload=True)
                            rescore_remaining_discovery(eng, target_arch_id, lang)
                            st.toast(t("added_like", lang))
                            st.rerun()
                        if fb2.button(t("btn_contrast", lang), key=f"d_con_{r['id']}", use_container_width=True):
                            add_to_active_library(b_con, fb_item)
                            push_undo_action({"record": r, "bucket": b_con, "key_val": key_val})
                            dismiss_from_discovery(r["id"])
                            eng = get_or_load_engine(force_reload=True)
                            rescore_remaining_discovery(eng, target_arch_id, lang)
                            st.toast(t("added_con", lang))
                            st.rerun()
                        if col_fb.button(t("btn_skip", lang), key=f"d_skip_{r['id']}", use_container_width=True):
                            push_undo_action({"record": r, "bucket": None, "key_val": key_val})
                            dismiss_from_discovery(r["id"])
                            st.toast(t("skipped_msg", lang))
                            st.rerun()

                if len(results) >= 6:
                    with st.expander(t("show_bottom3", lang)):
                        for r in results[-3:]:
                            st.write(
                                f"• **{r['total_score']:.1f}%** ({t('score_balance', lang)} {r['score_A']:.0f} / "
                                f"{t('score_flow', lang)} {r['score_B']:.0f}) — "
                                f"{r['artist']} - {r['title']}  *({r['diff_note']})*"
                            )
            elif st.session_state.get("disc_ran_once"):
                st.success(t("all_reviewed", lang))
                if st.session_state.get("last_disc_action"):
                    if st.button(t("btn_undo", lang)):
                        perform_undo(target_arch_id, lang)
                        st.rerun()

    # ==========================================================================
    # TAB 3: Demo / Self-Composed Sound Coach
    # ==========================================================================
    with tab3:
        st.caption(t("coach_intro", lang))
        if not engine.is_fitted:
            st.warning(t("disc_need_ref", lang))
        else:
            if IS_CLOUD:
                src_mode = "upload"
            else:
                src_mode = st.radio(
                    t("coach_source", lang),
                    options=["upload", "folder"],
                    format_func=lambda s: t("coach_upload", lang) if s == "upload" else t("coach_demo_folder", lang),
                    horizontal=True,
                )

            selected_bytes: Optional[bytes] = None
            selected_name: str = ""
            selected_path: Optional[Path] = None

            if src_mode == "upload":
                up = st.file_uploader(t("upload_label", lang), type=["wav", "flac", "mp3", "m4a", "ogg"])
                if up is not None:
                    selected_bytes = up.getvalue()
                    selected_name = up.name
            else:
                demo_files = core.list_audio_files(DEMO_DIR)
                if not demo_files:
                    st.info(t("demo_empty", lang))
                else:
                    picked = st.selectbox("demo_pick", options=demo_files, format_func=lambda p: p.name, label_visibility="collapsed")
                    if picked is not None:
                        selected_path = picked
                        selected_name = picked.name
                        selected_bytes = picked.read_bytes()

            coach_vibe_opts = [None] + [a["id"] for a in engine.archetypes]
            coach_vibe_fmt = lambda vid: (
                t("auto_match", lang) if vid is None
                else f"Type {vid}: {next(a['names'][lang] for a in engine.archetypes if a['id'] == vid)}"
            )
            coach_target_id = st.selectbox(t("coach_target", lang), options=coach_vibe_opts, format_func=coach_vibe_fmt)

            if selected_bytes is not None and st.button(t("analyze_btn", lang), type="primary"):
                with st.spinner(f"Analyzing {selected_name}..."):
                    if selected_path is not None:
                        demo_data, _, _ = core.load_or_compute_local_track(
                            selected_path, "demo", CACHE_DIR, engine.tdrc, make_hard_negs=False
                        )
                    else:
                        suffix = Path(selected_name).suffix or ".wav"
                        with tempfile.TemporaryDirectory() as tmpdir:
                            tmp_p = Path(tmpdir) / f"upload{suffix}"
                            tmp_p.write_bytes(selected_bytes)
                            y_demo = core.load_audio_stereo(tmp_p, max_sec=None)
                            demo_data = core.analyze_track_windowed(y_demo, engine.tdrc, skip_quiet=False)

                    res = engine.diagnose_full_demo(demo_data, target_archetype_id=coach_target_id, lang=lang)
                    res["title"] = core.clean_track_title(Path(selected_name).stem)
                    st.session_state["coach_result"] = res
                    st.session_state["coach_audio_bytes"] = selected_bytes
                    st.session_state["coach_audio_name"] = selected_name
                    st.session_state["coach_jump_sec"] = 0

            res = st.session_state.get("coach_result")
            audio_bytes = st.session_state.get("coach_audio_bytes")
            if res is not None:
                st.divider()
                best_a = res["best_arch"]
                st.markdown(f"### 🎵 {res['title']}  &nbsp; `{t('matched_as', lang)}: Type {best_a['id']} ({best_a['names'][lang]})`")

                m1, m2, m3, m4 = st.columns(4)
                m1.metric(t("overall_match", lang), f"{res['overall_score']:.1f} / 100", help=t("help_overall", lang))
                m2.metric(t("balance_score", lang), f"{res['score_A']:.1f} / 100", help=t("help_balance", lang))
                m3.metric(t("flow_score", lang), f"{res['score_B']:.1f} / 100", help=t("help_flow", lang))
                m4.metric("BPM", f"{res['est_bpm']:.1f}")

                st.subheader(f"💡 {t('tips_title', lang)}")
                if res["mixing_tips"]:
                    for idx, tip in enumerate(res["mixing_tips"], 1):
                        st.info(f"**{idx}.** {tip}")
                else:
                    st.success(t("tips_good", lang))

                st.subheader(t("timeline_title", lang))
                st.caption(t("timeline_caption", lang))
                render_timeline_chart(res, lang)

                st.subheader(t("weak_title", lang))
                if audio_bytes is not None:
                    wcols = st.columns(max(1, len(res["weak_sections"])))
                    for i, (wc, w) in enumerate(zip(wcols, res["weak_sections"])):
                        with wc.container(border=True):
                            st.markdown(f"**⏱ {core.fmt_mmss(w['time'])}** &nbsp; `{w['score']:.0f} / 100`")
                            st.caption(w["top_issue_friendly"])
                            if st.button(f"{t('jump_listen', lang)} ({core.fmt_mmss(w['start_sec'])})", key=f"jump_{i}", use_container_width=True):
                                st.session_state["coach_jump_sec"] = int(w["start_sec"])

                    jump_sec = int(st.session_state.get("coach_jump_sec", 0))
                    st.audio(audio_bytes, start_time=jump_sec)

                st.divider()
                bcol1, bcol2 = st.columns([1.35, 1.0])
                with bcol1:
                    st.subheader(t("eq_title", lang))
                    st.caption(t("eq_caption", lang))
                    render_eq_corridor_chart(res["eq_data"], lang)
                with bcol2:
                    st.subheader("DNA vs. Target")
                    demo_dna = res["dna"]
                    ref_dna = best_a["dna"]
                    for ax_key, i18n_k, help_k in [
                        ("Texture", "axis_texture", "help_texture"),
                        ("Space", "axis_space", "help_space"),
                        ("Rhythm", "axis_rhythm", "help_rhythm"),
                        ("Tone", "axis_tone", "help_tone"),
                    ]:
                        delta = demo_dna[ax_key] - ref_dna[ax_key]
                        st.metric(
                            t(i18n_k, lang),
                            f"{demo_dna[ax_key]:.1f}",
                            delta=f"{delta:+.1f} vs Type {best_a['id']} ({ref_dna[ax_key]:.1f})",
                            help=t(help_k, lang),
                        )

                with st.expander(t("tech_expander", lang)):
                    tc1, tc2 = st.columns(2)
                    with tc1:
                        st.markdown("**Top-6 Deviations**")
                        for d in res["deviations"][:6]:
                            st.write(
                                f"• `{d['metric']}` ({d['label']}): **{d['demo_val']:.2f}** "
                                f"(Ref {d['ref_p25']:.2f} ~ {d['ref_p75']:.2f}, `{d['z_excess']:+.2f}σ`)"
                            )
                    with tc2:
                        st.markdown("**TD-RC Timescale Contributions**")
                        bank_labels = {
                            "Fast(5-25ms)": t("bank_fast", lang),
                            "Mid(30-200ms)": t("bank_mid", lang),
                            "Slow(0.15-2s)": t("bank_slow", lang),
                        }
                        for bk, val in sorted(res["bank_attr"].items(), key=lambda kv: kv[1]):
                            st.write(f"• {bank_labels.get(bk, bk)}: `{val:+.2f}`")


if __name__ == "__main__":
    main()