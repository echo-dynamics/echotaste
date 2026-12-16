"""
EchoTaste v4.7 — Local & Cloud-Ready Web App (Streamlit)
Multilingual (한국어 / English / 日本語 / 中文) GUI:
  - Zero Streamlit deprecation warnings (uses width="stretch" & st.iframe with version-safe fallback)
  - Globally distinct PCA 2D Taste Map axes (X and Y never repeat the same trait)
  - Enter-key submission on Search & Discovery inputs (st.form)
  - 5-10x faster 👍/👎 active learning (in-memory feature cache + 5-fold Group CV + fast_refit)
  - Persistent evaluated/skipped track deduplication (ID + normalized Artist/Title fingerprint)
  - Theme-adaptive Plotly charts & accurate directional UI copy
"""

import csv
import inspect
import io
import json
import os
import random
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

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
PREVIEW_TTL_SEC = 720  # Refresh Deezer signed 30s preview links after 12 min
FAN_STOPS: List[Optional[int]] = [0, 300, 1_000, 3_000, 10_000, 30_000, 100_000, 300_000, 1_000_000, None]
LISTENBRAINZ_STOPS: List[Optional[int]] = [0, 100, 500, 2_000, 10_000, 50_000, 200_000, None]

for _d in (BASE_DIR / "references", BASE_DIR / "contrast", DEMO_DIR, CACHE_DIR, REPORTS_DIR):
    _d.mkdir(parents=True, exist_ok=True)


# ==============================================================================
# Version-Safe Streamlit Compatibility Helpers (Zero Deprecation Warnings)
# ==============================================================================
def _pick_lang(d: Dict[str, str], lang: str) -> str:
    return d.get(lang, d.get("en", next(iter(d.values()), "")))


def _fmt_bpm(est_bpm: float, pulse_clarity: Optional[float], lang: str) -> str:
    if hasattr(core, "format_bpm_label"):
        return core.format_bpm_label(est_bpm, pulse_clarity, lang)
    return f"{float(est_bpm):.1f} BPM"


def _fmt_fan_stop(val: Optional[int], lang: str = "ko") -> str:
    if val is None:
        return {"ko": "∞ (무제한)", "en": "∞ (Any)", "ja": "∞ (上限なし)", "zh": "∞ (不限)"}.get(lang, "∞")
    if val == 0:
        return "0"
    if val >= 1_000_000:
        return f"{val // 1_000_000}M"
    if val >= 1_000:
        return f"{val // 1_000}K"
    return str(val)


def _get_default_lastfm_key() -> str:
    env_k = os.environ.get("LASTFM_API_KEY", "").strip()
    if env_k:
        return env_k
    try:
        if hasattr(st, "secrets") and "LASTFM_API_KEY" in st.secrets:
            return str(st.secrets["LASTFM_API_KEY"]).strip()
    except Exception:
        pass
    return ""


def _get_query_param(name: str) -> str:
    try:
        if hasattr(st, "query_params"):
            val = st.query_params.get(name, "")
            if isinstance(val, list):
                return str(val[0]) if val else ""
            return str(val or "")
    except Exception:
        pass
    return ""


def _set_query_param(name: str, value: str) -> None:
    try:
        if hasattr(st, "query_params"):
            cur = _get_query_param(name)
            if value:
                if cur != value:
                    st.query_params[name] = value
            else:
                if name in st.query_params:
                    del st.query_params[name]
    except Exception:
        pass


def _stretch_kw(fn: Any) -> Dict[str, Any]:
    """Use width='stretch' on Streamlit >=1.45+, fallback to use_container_width=True on older versions."""
    try:
        params = inspect.signature(fn).parameters
        if "width" in params:
            return {"width": "stretch"}
    except Exception:
        pass
    return {"use_container_width": True}


BTN_STRETCH = _stretch_kw(st.button)
DL_STRETCH = _stretch_kw(st.download_button)
SUBMIT_STRETCH = _stretch_kw(st.form_submit_button)
PLOTLY_STRETCH = _stretch_kw(st.plotly_chart)
HAS_ST_IFRAME = hasattr(st, "iframe")


# ==============================================================================
# Trilingual UI Copy + Rich Intuitive Tooltips (KO / EN / JA)
# ==============================================================================
I18N: Dict[str, Dict[str, str]] = {
    "ko": {
        "page_sub": "개인 사운드 취향 지도 · 숨은 명곡 발굴 · 자작곡 믹싱 코치",
        "lib_status": "내 라이브러리 현황",
        "fav_songs": "취향 곡",
        "con_songs": "비교군",
        "vibe_types": "취향 타입",
        "model_fit": "구분 정확도",
        "help_fav": "내가 좋아하는 기준 곡 수입니다. 로컬 references/ 폴더와 앱에서 👍 누른 곡이 합쳐집니다. 10~25곡 정도면 아주 안정적인 취향 지도가 만들어집니다.",
        "help_con": "내 취향과 미묘하게 다르거나 덜 손이 가는 비교 곡 수입니다. 사운드 결은 비슷한데 덜 끌리는 곡을 10곡 이상 넣어주면 추천 경계면이 훨씬 날카로워집니다.",
        "help_vibes": "장르 태그 없이 순수 소리 특징(질감·공간·리듬·음색·화성 움직임)만으로 내 취향 곡들을 자동 분류한 묶음 수입니다.",
        "help_fit": (
            "v4.7 적응형 Linear+RBF 직교 후기 융합 + 아티스트 그룹 중첩 5-Fold CV로 실시간 검증됩니다! "
            "비교군(👎)이 3곡 이상 쌓이면 **Engine A (37지표)**와 **Engine B (288차원 시간 동역학)**가 아티스트/앨범 누수 없이 독립 학습된 뒤 융합(40:60)되며, "
            "복합·다장르 취향에서는 비선형 RBF 경계가 자동 활성화됩니다. 자작곡 코치는 별도의 **열화 감지 헤드**와 코리더를 유지합니다."
        ),
        "dual_head_active": "🎯 융합 {fused} (A {a_auc} + B {b_auc}) · 🎛️ 열화 {defect}",
        "dual_head_warmup": "🎛️ 열화 헤드 {defect} (👎 3곡↑ 시 취향 전용 헤드 자동 활성)",
        "refresh_btn": "🔄 폴더·취향 전체 재계산",
        "backup_header": "💾 프로필 백업 · 불러오기",
        "backup_desc": "실수로 새로고침(F5)해도 주소창 링크로 자동 복원되며 북마크도 가능합니다. 장기 보관이나 150곡 이상일 때는 아래 JSON 백업을 함께 권장해요.",
        "backup_dl": "⬇️ 현재 프로필 JSON 저장",
        "backup_ul": "⬆️ 백업 JSON 불러오기",
        "backup_replace": "기존 목록 덮어쓰기 (해제 시 합치기)",
        "backup_apply": "프로필 적용하기",
        "backup_ok": "프로필을 불러왔어요! ({n}곡 반영)",
        "backup_err": "올바른 EchoTaste 프로필 JSON 파일이 아니에요.",
        "reset_confirm_chk": "⚠️ 현재 등록된 온라인 취향·비교군·넘긴 곡 목록을 모두 비웁니다 (cache/ 유지)",
        "reset_btn": "🗑️ 현재 프로필 초기화",
        "reset_ok": "프로필 목록을 깔끔하게 초기화했어요! (로컬 references/·contrast/ 폴더 파일은 그대로 유지됩니다)",
        "cloud_badge": "☁️ 클라우드 세션 모드 (주소창 자동 동기화로 F5 복원 · 북마크 가능)",
        "url_restored_ok": "🔄 주소창 링크에서 프로필 {n}곡을 자동 복원했어요!",
        "url_sync_trunc_note": "⚠️ 곡 수가 많아 주소창에는 최근 곡 위주로만 저장됩니다. 전체 보관에는 위 JSON 저장을 이용해 주세요.",
        "sidebar_tip": (
            "💡 **Tip:** 로컬 음원이 없어도 **1번 탭** 검색이나 스타터 프리셋으로 바로 시작할 수 있어요. "
            "로컬 실행 시 `references/` · `contrast/` 폴더의 파일도 자동 반영됩니다."
        ),
        "deezer_attr": "30s Previews via [Deezer](https://www.deezer.com) & [Apple iTunes](https://music.apple.com) · Free Scene Graph via [ListenBrainz](https://listenbrainz.org) & [MusicBrainz](https://musicbrainz.org)",
        "tab_dna": "🧬 내 사운드 취향",
        "tab_discover": "🧭 숨은 곡 발굴",
        "tab_coach": "🎚️ 자작곡 사운드 코치",
        "tab_library": "📚 내 찜·취향 목록",
        "empty_title": "아직 등록된 취향 곡이 없어요!",
        "empty_desc": (
            "아래 **원클릭 스타터 프리셋**으로 10초 만에 체험해 보거나, 아래 검색창에서 좋아하는 노래 5~10곡을 검색해 "
            "**👍 취향**으로 추가해 주세요. 로컬 실행 중이라면 `references/` 폴더에 음원을 넣고 왼쪽 새로고침을 눌러도 됩니다."
        ),
        "preset_header": "⚡ 처음이라면? 1클릭 취향 프리셋으로 바로 체험 (6곡)",
        "preset_shoegaze": "🌫️ 슈게이즈 · 드림팝",
        "preset_idm": "🎛️ IDM · 앰비언트",
        "preset_indie": "🎸 인디 · 아트록",
        "preset_done": "프리셋 {n}곡을 불러와 사운드 DNA를 생성했어요!",
        "add_online_header": "🔍 곡 제목 · 아티스트로 검색해서 취향 추가 (유튜브 URL X · 입력 후 Enter)",
        "search_placeholder": "아티스트 - 곡 제목 입력 (유튜브 링크 아님 · 예: Slowdive - Alison)",
        "yt_listen": "▶ YouTube ↗",
        "upload_ref_header": "📁 내 음원 파일 올려서 취향에 추가 (웹/로컬 공통 · 원본 즉시 삭제)",
        "upload_ref_desc": "WAV / FLAC / MP3 / M4A 파일을 올리면 음향 특징 수치만 추출한 뒤 원본 파일은 즉시 파기합니다. (웹 세션 메모리 내 임시 보관)",
        "upload_ref_role": "추가할 분류",
        "upload_ref_btn": "➕ 파일 분석 후 취향에 반영",
        "upload_ref_ok": "업로드 파일 {n}곡의 사운드 특징을 반영했어요! (원본 파일 즉시 삭제됨)",
        "upload_ref_err": "일부 오디오 파일을 읽지 못했어요. 파일 형식을 확인해 주세요.",
        "upload_tag": "업로드",
        "search_btn": "검색",
        "search_src_hybrid": "Deezer + iTunes",
        "search_src_deezer": "Deezer만",
        "search_src_itunes": "iTunes (30초 M4A)",
        "btn_like": "👍 취향",
        "btn_contrast": "👎 제외",
        "btn_skip": "✖ 넘기기",
        "btn_undo": "↩ 방금 작업 되돌리기",
        "badge_liked": "👍 등록됨",
        "badge_contrast": "👎 비교군",
        "undone_msg": "방금 작업을 되돌렸어요.",
        "added_like": "취향에 추가했어요! 남은 후보 점수를 실시간 재계산합니다.",
        "added_con": "비교군에 추가했어요! 남은 후보 점수를 실시간 재계산합니다.",
        "skipped_msg": "이번 목록에서 넘겼어요 (다시 검색해도 뜨지 않습니다).",
        "already_added": "이미 등록된 곡이에요.",
        "add_decode_fail": "⚠️ 이 곡의 30초 미리듣기 음원을 불러오거나 디코딩하지 못해 등록되지 않았어요. (iTunes M4A는 ffmpeg 필요 · Deezer 항목이나 다른 버전을 선택해 보세요)",
        "failed_tracks_warn": "⚠️ 불러오기·디코딩에 실패해 목록에 반영되지 않은 항목이 {n}곡 있어요 (유령 항목).",
        "failed_tracks_clean": "🧹 실패한 유령 항목 일괄 정리 ({n}곡)",
        "failed_tracks_cleaned_msg": "불러오기 실패 항목 {n}곡을 깔끔하게 정리했어요!",
        "dna_section": "나의 평균 사운드 DNA",
        "axis_texture": "질감 밀도",
        "axis_texture_sub": "맑은 여백 ↔ 노이즈벽",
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
        "map_show_labels": "🏷️ 지도에 곡명 라벨 표시 (끄면 마우스 올릴 때만 표시)",
        "map_help_intro": (
            "곡마다 측정한 37개 소리 특성(대역별 볼륨, 스테레오 넓이, 타격감, 잔향 밀도, 코드 변화 속도 등)을 "
            "**서로 차이가 가장 잘 드러나는 2개 축** (PCA)으로 압축해 평면에 펼쳐놓은 지도입니다. "
            "서로 **가까이 붙어 있는 곡일수록 실제 소리 결이 비슷**하며, 가로축과 세로축은 겹치지 않는 핵심 사운드 특성으로 자동 명명됩니다."
        ),
        "lib_manage": "등록된 취향·비교군·넘긴 곡 목록 관리",
        "remove_btn": "삭제",
        "clear_skipped_btn": "🔄 넘긴 곡 기록 비우기 ({n}곡)",
        "cleared_skipped_msg": "넘긴 곡 기록을 비웠어요. 이제 발굴에서 다시 나올 수 있습니다.",
        "local_tag": "로컬",
        "online_tag": "30초",
        # Tab 2
        "disc_intro": "내 사운드 DNA를 기준으로 숨은 곡이나 로컬 폴더 속 보물을 찾아냅니다. 이미 평가(👍/👎/✖)한 곡은 재검색해도 다시 뜨지 않으며, 버튼 클릭 시 남은 후보가 실시간 재정렬됩니다.",
        "disc_need_ref": "먼저 **1번 탭** (내 사운드 취향)에서 좋아하는 곡을 3곡 이상 등록하거나 프리셋을 불러와 주세요.",
        "target_vibe": "집중할 취향 타입",
        "all_vibes": "전체 취향 통합",
        "disc_mode": "발굴 방식",
        "mode_online": "🌐 온라인 마이너 곡 발굴",
        "mode_local": "💾 로컬 폴더 고속 스캔",
        "cloud_local_note": "클라우드 웹 환경에서는 내 PC 폴더에 직접 접근할 수 없어 **온라인 마이너 발굴 모드**만 활성화됩니다.",
        "online_sub": "탐색 전략",
        "online_artist": "비슷한 숨은 밴드 파고들기 (시드별 균등 2단계 탐색)",
        "online_kw": "장르·분위기 키워드로 덜 알려진 곡 찾기",
        "seed_input": "기준 아티스트 (쉼표 구분 · 입력 후 Enter로 바로 발굴)",
        "seed_placeholder": "예: Cocteau Twins, Slowdive, Radiohead",
        "kw_input": "장르·무드 키워드 (쉼표 구분 · Enter로 바로 발굴)",
        "max_fans": "유명 밴드 제외 기준 (팬 수)",
        "help_max_fans": "Deezer 팬 수가 이 값보다 많은 유명 아티스트는 건너뛰고, 더 적은 언더그라운드·마이너 아티스트부터 먼저 발굴합니다. 낮출수록 더 깊고 생소한 곡이 나옵니다.",
        "fan_range_label": "탐색 인지도 범위 (Deezer 팬 수)",
        "help_fan_range": (
            "왼쪽(최소)과 오른쪽(최대)을 조절해 원하는 인지도 구간의 아티스트만 탐색합니다.\n\n"
            "• **0 ~ 3K (초마이너):** 밴드캠프급 극소수 언더그라운드·컬트 밴드\n"
            "• **3K ~ 30K (마이너 핵심):** 처음 보는데 완성도 높은 숨은 실력파가 가장 많은 구간\n"
            "• **30K ~ 150K (인디 중견):** 장르 대표급·컬트 클래식 (예: Cocteau Twins 약 13만)\n"
            "• **150K ~ 1M (메이저 인디):** 유명 얼터너티브·거물 인디 (예: PJ Harvey 약 37만)\n"
            "• **1M ~ ∞ (레전드 포함):** 글로벌 명반까지 팬 수 제한 없이 사운드 결로만 탐색"
        ),
        "fan_scale_guide": "💡 기준: **0–3K** 초마이너 · **3K–30K** 마이너(추천) · **30K–150K** 인디 중견 · **150K–1M** 메이저 인디 · **1M+** 레전드",
        "per_artist_label": "아티스트당 최대 곡 수",
        "help_per_artist": "한 번의 발굴에서 같은 아티스트 곡을 몇 곡까지 가져올지 정합니다. 1곡이면 최대한 다양한 밴드를, 2곡이면 밴드당 대표 2곡씩 꼼꼼히 들어볼 수 있어요.",
        "disc_randomize": "🎲 범위 내 랜덤 탐색 (매번 새 밴드)",
        "help_disc_randomize": "켜면 선택한 팬 수 범위 안에서 연관 아티스트와 곡을 무작위로 섞어 뽑아, 다시 발굴해도 똑같은 밴드만 반복되지 않습니다. 끄면 팬 수가 가장 적은 순으로 고정 탐색합니다.",
        "disc_prefer_new": "🆕 처음 보는 아티스트 우선",
        "help_disc_prefer_new": "이미 취향·비교군·넘긴 곡에 한 번이라도 나왔던 아티스트는 뒤로 미루고, 완전히 처음 보는 밴드부터 먼저 보여줍니다.",
        "btn_shuffle_seeds": "🎲 시드 랜덤 교체",
        "help_shuffle_seeds": "내 취향 곡(또는 선택한 취향 타입) 안에서 다른 아티스트 4팀을 무작위로 뽑아 완전히 새로운 음악 골목으로 탐색합니다.",
        "seeds_shuffled_ok": "기준 아티스트를 새로 섞었어요!",
        "disc_source_label": "후보 수집 소스 (채점·순위는 100% 순수 오디오 파형 물리만 사용)",
        "src_deezer_itunes": "🌐 Deezer + iTunes 보강 (무료 · 키 불필요)",
        "src_listenbrainz_hybrid": "🧭 ListenBrainz + MusicBrainz 씬 그래프 + Deezer/iTunes 음원 (100% 무료 · 키 불필요)",
        "lb_range_label": "탐색 인지도 범위 (ListenBrainz 누적 청취자 수)",
        "help_lb_range": (
            "오픈소스 ListenBrainz 유저 수 기준입니다 (키 발급 불필요).\n\n"
            "• **0 ~ 500 (초마이너):** 극소수 언더그라운드·컬트 밴드\n"
            "• **500 ~ 10K (마이너 핵심):** 숨은 실력파가 가장 풍부한 구간\n"
            "• **10K ~ 50K (인디 중견):** 장르 대표·컬트 명반급\n"
            "• **50K ~ 200K (메이저 인디):** 유명 얼터너티브·거장\n"
            "• **200K ~ ∞ (레전드 포함):** 제한 없이 순수 오디오 파형으로만 탐색"
        ),
        "lb_scale_guide": "💡 ListenBrainz 기준: **0–500** 초마이너 · **500–10K** 마이너(추천) · **10K–50K** 인디 중견 · **50K–200K** 메이저 인디 · **200K+** 레전드",
        "prefetch_msg": "⚡ 30초 미리듣기 음원 {n}곡을 병렬로 받아오는 중...",
        "lib_manage_hint": "📚 등록한 취향 곡 · 비교군 · 넘긴 곡 전체 목록과 유튜브 링크는 상단 **4번 탭** (📚 내 찜·취향 목록)에서 한눈에 관리할 수 있어요.",
        "lib_tab_intro": "내가 👍 찜한 취향 곡, 👎 비교군, ✖ 넘긴 곡을 한눈에 보고 원곡을 유튜브에서 바로 열거나 플레이리스트 텍스트로 복사할 수 있어요.",
        "lib_empty": "아직 이 목록에 등록된 곡이 없어요.",
        "lib_copy_header": "📋 취향 곡 목록 텍스트 복사 / TXT 저장",
        "lib_dl_txt": "⬇️ 취향 목록 TXT 저장",
        "lib_tab_fav": "👍 취향 곡",
        "lib_tab_con": "👎 비교군",
        "lib_tab_skip": "✖ 넘긴 곡",
        "lib_restore_btn": "복원",
        "src_lastfm_hybrid": "🧭 Last.fm 씬 그래프 + Deezer/iTunes 음원 (무료 API 키)",
        "lastfm_key_label": "Last.fm API Key (세션 내 임시 사용 · 무료 발급)",
        "lastfm_key_placeholder": "여기에 Last.fm API Key 붙여넣기...",
        "lastfm_key_help": "무료 키 30초 발급: https://www.last.fm/api/account/create (Streamlit Secrets에 LASTFM_API_KEY를 등록하면 자동 입력됩니다)",
        "lastfm_key_needed": "Last.fm 씬 그래프를 쓰려면 무료 API 키를 입력해 주세요 ([여기서 30초 무료 발급](https://www.last.fm/api/account/create)). 키 없이 쓰려면 위에서 **Deezer + iTunes 보강**을 선택하세요.",
        "lastfm_key_loaded": "✅ 서버 설정(Secrets/환경변수)에서 Last.fm API 키가 자동 연동되었습니다.",
        "lastfm_api_err": "Last.fm API 키가 올바르지 않거나 호출 제한에 걸렸어요. 키를 확인해 주세요.",
        "audio_pref_label": "30초 음원 우선순위",
        "audio_pref_dz": "Deezer 우선 + iTunes 보강 (빠름)",
        "audio_pref_it": "iTunes 우선 + Deezer 보강 (만료 없음 · 일본/인디 강점)",
        "lastfm_range_label": "탐색 인지도 범위 (Last.fm 누적 청취자 수)",
        "help_lastfm_range": (
            "Last.fm 청취자 수는 Deezer 팬 수보다 보통 3~5배 큽니다.\n\n"
            "• **0 ~ 5K (초마이너):** 밴드캠프·로컬 언더그라운드\n"
            "• **5K ~ 100K (마이너 핵심):** 씬에서 숨겨진 실력파가 가장 많은 구간\n"
            "• **100K ~ 500K (인디 중견):** 장르 대표·컬트 클래식\n"
            "• **500K ~ 3M (메이저 인디):** 유명 얼터너티브·거장\n"
            "• **3M ~ ∞ (레전드 포함):** 제한 없이 순수 오디오 파형으로만 탐색"
        ),
        "lastfm_scale_guide": "💡 Last.fm 기준: **0–5K** 초마이너 · **5K–100K** 마이너(추천) · **100K–500K** 인디 중견 · **500K–3M** 메이저 인디 · **3M+** 레전드",
        "pure_waveform_note": "🎛️ **순수 파형 판별 원칙 유지:** ListenBrainz·MusicBrainz·Deezer·iTunes는 후보 밴드와 30초 음원 수집에만 쓰이며, 최종 일치도와 순위는 **100% 오디오 파형 물리** (Engine A & B)만으로 계산됩니다.",
        "scan_count": "분석할 최대 곡 수",
        "start_online": "🚀 마이너 곡 발굴 시작",
        "need_seed": "기준 아티스트나 키워드를 1개 이상 입력해 주세요.",
        "local_folder": "스캔할 로컬 음악 폴더 경로 (Enter로 바로 스캔)",
        "local_shuffle": "큰 폴더에서 무작위로 섞어 뽑기",
        "start_local": "🚀 로컬 폴더 스캔 시작",
        "folder_not_found": "입력하신 폴더 경로를 찾을 수 없어요.",
        "no_new_files": "새로 스캔할 음원 파일이 없어요 (이미 등록되거나 넘긴 곡은 자동 제외됩니다).",
        "no_new_online": "이미 평가한 곡을 제외하고 새로 찾은 후보가 없어요. 시드 아티스트를 바꾸거나 팬 수 상한을 조금 올려 보세요.",
        "results_header": "남은 발굴 후보",
        "all_reviewed": "이번에 뽑힌 후보 곡을 모두 검토했어요! 위에서 다시 발굴을 눌러 새로운 곡을 찾아보세요.",
        "score_balance": "밸런스",
        "score_flow": "흐름",
        "open_link": "공식 페이지 ↗",
        "load_local_audio": "▶ 로컬 오디오 불러오기",
        "show_bottom3": "변별력 참고용: 가장 안 맞았던 하위 3곡 보기",
        "download_csv": "📥 남은 결과 CSV 저장",
        "btn_refresh_previews": "🔄 미리듣기 갱신",
        "preview_expired_inline": "만료됨 · 위 갱신 클릭",
        "preview_stale_warn": "⏰ 미리듣기 링크 생성 후 12분 이상 지났어요. 재생이 안 되면 새로고침 대신 **🔄 미리듣기 갱신**을 눌러주세요 (목록·점수 유지).",
        "preview_refreshed_ok": "미리듣기 링크 {n}곡을 새로고침했어요!",
        "auto_level_toggle": "🔊 음량 자동 맞춤 (-16 LUFS 기준)",
        "auto_level_help": "음압이 큰 곡의 미리듣기 볼륨을 자동으로 낮춰 곡마다 소리가 툭 튀는 현상을 줄입니다. (브라우저 보안상 증폭 없이 감쇠만 적용)",
        # Tab 3
        "coach_intro": "자작곡 데모나 테스트 음원을 올리면 내 취향 타입을 기준으로 0초부터 끝까지 사운드를 진단하고 바로 써먹을 믹싱 팁을 알려드려요.",
        "coach_source": "진단할 음원 선택",
        "coach_upload": "파일 직접 올리기 (드래그 앤 드롭)",
        "coach_demo_folder": "demo/ 폴더에서 고르기",
        "upload_label": "WAV / FLAC / MP3 / M4A 파일 업로드",
        "demo_privacy_cloud": "🔒 **데모 보호 안내:** 업로드한 자작곡은 분석 직후 임시 파일에서 즉시 삭제되며, 서버 영구 저장·개발자 열람·AI 학습에 절대 사용되지 않습니다. 구간 점프 재생용 오디오는 방문자 개인 세션 메모리에만 잠시 머물다 새로고침·탭 종료 시 소멸됩니다. (100% 오프라인 처리를 원하면 GitHub에서 로컬 실행 가능)",
        "demo_privacy_local": "🔒 **100% 로컬 처리:** 모든 자작곡 오디오 분석은 내 컴퓨터 내부에서만 실행되며 외부 서버로 전송되지 않습니다.",
        "demo_empty": "`demo/` 폴더에 음원이 없어요. 위에서 '파일 직접 올리기'를 선택해 업로드해 보세요.",
        "coach_target": "비교 기준 취향 타입",
        "auto_match": "자동 매칭 (가장 가까운 내 취향 타입)",
        "analyze_btn": "🎚️ 사운드 정밀 진단 시작",
        "overall_match": "종합 사운드 일치도",
        "help_overall": "톤·공간 밸런스(60%)와 시간 흐름·질감(40%)을 합산한 점수입니다. 인트로/아웃트로의 조용한 페이드 구간은 제외하고 곡 본편만 공정하게 채점합니다.",
        "balance_score": "톤·공간 밸런스",
        "help_balance": "6개 주파수 대역 볼륨, 스테레오 넓이, 타격감, 잔향 여백, 코드 변화 속도가 목표 취향의 핵심 범위(25~75%) 안에 얼마나 잘 들어오는지 측정한 점수입니다.",
        "flow_score": "시간 흐름·질감",
        "help_flow": "다중 시정수 레저보아(5ms~2s)가 순간 어택, 리듬 그루브, 긴 리버브의 시간적 흐름을 내 취향 타입별 분포와 대조해 채점한 점수입니다.",
        "matched_as": "비교 기준",
        "timeline_title": "구간별 사운드 일치도 타임라인 (0초 → 끝)",
        "timeline_caption": "흐린 회색 영역은 인트로/아웃트로 페이드 구간이라 평균 점수 집계에서 제외됩니다.",
        "weak_title": "곡에서 가장 아쉬운 구간 Top-3 (클릭해서 바로 듣기)",
        "jump_listen": "▶ 여기부터 듣기",
        "eq_title": "6대역 사운드 밸런스 (기준 취향 범위 vs. 내 트랙)",
        "eq_caption": "진한 파란 띠가 내 취향의 핵심 범위(25~75%)입니다. 빨간 선이 파란 띠 밖으로 크게 벗어나면 위 믹싱 팁으로 다듬어 보세요.",
        "tips_title": "바로 적용해 볼 믹싱 · 편곡 코치 팁",
        "arc_header": "📈 편곡 전개 · 에너지 아크",
        "arc_flow": "구간 에너지 낙차 {db:.1f} dB · 초반 {e:.0f}% → 중반 {m:.0f}% → 후반 {l:.0f}%",
        "phase_header": "🔊 저역 위상 · 모노 호환성",
        "jump_phase": "▶ 위험 구간 바로 듣기",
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
        "help_fav": "Tracks defining your sound taste (local references/ folder + tracks you 👍 liked in-app). 10–25 tracks build a solid taste map.",
        "help_con": "Tracks that don't quite click for you. Adding 10+ 'close-but-not-quite' tracks sharpens your taste boundary dramatically.",
        "help_vibes": "Number of distinct sound clusters automatically discovered from pure audio physics — no genre tags used.",
        "help_fit": (
            "Evaluated live via Artist-Group Nested 5-Fold CV (v4.7 Adaptive Linear+RBF Late-Fusion)! "
            "With 3+ Contrast (👎) tracks, **Engine A (37 metrics)** and **Engine B (288-dim temporal dynamics)** train leak-free across unseen artists and fuse (40:60), "
            "automatically activating nonlinear RBF boundaries for multi-mood libraries. Demo Mix Coach retains its dedicated **Defect Head** and IQR corridors."
        ),
        "dual_head_active": "🎯 Fused {fused} (A {a_auc} + B {b_auc}) · 🎛️ Defect {defect}",
        "dual_head_warmup": "🎛️ Defect Head {defect} (3+ 👎 tracks activates Taste Head)",
        "refresh_btn": "🔄 Full Recalculate Profile",
        "backup_header": "💾 Backup / Restore Profile",
        "backup_desc": "Your profile auto-syncs to the browser URL so accidental F5 refreshes restore automatically (and you can bookmark the link). Use JSON backup for long-term archives or 150+ tracks.",
        "backup_dl": "⬇️ Download Profile JSON",
        "backup_ul": "⬆️ Upload Profile JSON",
        "backup_replace": "Replace current list (uncheck to merge)",
        "backup_apply": "Apply Profile",
        "backup_ok": "Profile loaded! ({n} tracks applied)",
        "backup_err": "That doesn't look like a valid EchoTaste profile JSON.",
        "reset_confirm_chk": "⚠️ Clear all saved favorites, contrast, and skipped tracks (keeps cache/)",
        "reset_btn": "🗑️ Reset Current Profile",
        "reset_ok": "Profile cleared cleanly! (Local references/ & contrast/ folder files remain untouched.)",
        "cloud_badge": "☁️ Cloud Session Mode (URL auto-sync protects F5 refresh · bookmarkable)",
        "url_restored_ok": "🔄 Auto-restored {n} tracks from your URL profile!",
        "url_sync_trunc_note": "⚠️ Your library is large, so only the newest tracks fit in the URL. Download a JSON backup above to keep everything.",
        "sidebar_tip": (
            "💡 **Tip:** No local files? Use **Tab 1** search or starter presets to start in seconds. "
            "Locally, files in `references/` & `contrast/` are included automatically."
        ),
        "deezer_attr": "30s Previews via [Deezer](https://www.deezer.com) & [Apple iTunes](https://music.apple.com) · Free Scene Graph via [ListenBrainz](https://listenbrainz.org) & [MusicBrainz](https://musicbrainz.org)",
        "tab_dna": "🧬 My Sound DNA",
        "tab_discover": "🧭 Discover Gems",
        "tab_coach": "🎚️ Demo Mix Coach",
        "tab_library": "📚 My Saved List",
        "empty_title": "No favorite tracks added yet!",
        "empty_desc": (
            "Try a **1-click starter preset** below to explore in 10 seconds, or search 5–10 songs you love "
            "below and click **👍 Like**. Locally, you can also drop FLAC/MP3 files into `references/` and click Refresh on the left."
        ),
        "preset_header": "⚡ New here? Load a 1-Click Starter Preset (6 tracks)",
        "preset_shoegaze": "🌫️ Shoegaze / Dream Pop",
        "preset_idm": "🎛️ IDM / Ambient",
        "preset_indie": "🎸 Indie / Art Rock",
        "preset_done": "Loaded {n} starter tracks and built your Sound DNA!",
        "add_online_header": "🔍 Search by Artist or Track Title (Not a YouTube URL · Press Enter)",
        "search_placeholder": "Artist - Track Title (not a URL · e.g. Slowdive - Alison)",
        "yt_listen": "▶ YouTube ↗",
        "upload_ref_header": "📁 Upload Your Own Audio Files to Taste Profile (Web & Local · Auto-Deleted)",
        "upload_ref_desc": "Upload WAV / FLAC / MP3 / M4A files — only acoustic feature vectors are extracted and original files are deleted immediately.",
        "upload_ref_role": "Add As",
        "upload_ref_btn": "➕ Analyze & Add to Profile",
        "upload_ref_ok": "Added {n} uploaded track(s) to your profile! (Original audio deleted immediately.)",
        "upload_ref_err": "Could not decode one or more audio files.",
        "upload_tag": "Upload",
        "search_btn": "Search",
        "search_src_hybrid": "Deezer + iTunes",
        "search_src_deezer": "Deezer Only",
        "search_src_itunes": "iTunes (30s M4A)",
        "btn_like": "👍 Like",
        "btn_contrast": "👎 Pass",
        "btn_skip": "✖ Skip",
        "btn_undo": "↩ Undo Last Action",
        "badge_liked": "👍 Saved",
        "badge_contrast": "👎 Contrast",
        "undone_msg": "Reverted your last action.",
        "added_like": "Added to favorites! Re-ranking remaining candidates live.",
        "added_con": "Added to contrast set! Re-ranking remaining candidates live.",
        "skipped_msg": "Skipped (won't reappear in future discovery runs).",
        "already_added": "Already in your library.",
        "add_decode_fail": "⚠️ Could not download or decode this 30s preview, so it was not added. (iTunes M4A requires ffmpeg — try a Deezer result or install ffmpeg/imageio-ffmpeg.)",
        "failed_tracks_warn": "⚠️ {n} saved track(s) failed to load/decode and are hidden from analysis (ghost entries).",
        "failed_tracks_clean": "🧹 Clean Up Failed Ghost Entries ({n})",
        "failed_tracks_cleaned_msg": "Removed {n} failed track(s) from your library!",
        "dna_section": "Your Average Sound DNA",
        "axis_texture": "Texture Density",
        "axis_texture_sub": "Clean & Airy ↔ Noise Wall",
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
        "map_show_labels": "🏷️ Show track labels on map (turn off for hover-only view)",
        "map_help_intro": (
            "This map compresses all 37 physical audio measurements (6-band levels, stereo width, punch, reverb density, harmonic motion) "
            "into the **2 directions** (PCA) that best separate your songs. **Closer dots sound more alike**, "
            "and the horizontal and vertical axes are automatically paired to two distinct sound traits in your library."
        ),
        "lib_manage": "Manage Favorite, Contrast & Skipped Tracks",
        "remove_btn": "Remove",
        "clear_skipped_btn": "🔄 Clear Skipped History ({n})",
        "cleared_skipped_msg": "Cleared skipped history — those tracks can appear in Discovery again.",
        "local_tag": "Local",
        "online_tag": "30s",
        # Tab 2
        "disc_intro": "Discover underground tracks online or forgotten gems locally. Already-evaluated (👍/👎/✖) tracks stay hidden on future searches, and remaining candidates re-rank live.",
        "disc_need_ref": "Please add at least 3 favorite tracks (or load a preset) in **Tab 1** (My Sound DNA) first.",
        "target_vibe": "Target Vibe Type",
        "all_vibes": "All Vibe Types",
        "disc_mode": "Discovery Mode",
        "mode_online": "🌐 Online Obscure-First",
        "mode_local": "💾 Local Folder Scan",
        "cloud_local_note": "Local folder scanning is disabled in Cloud Mode since browsers cannot access your hard drive. Use **Online Discovery** here.",
        "online_sub": "Search Strategy",
        "online_artist": "Dig for Underground Bands (Balanced 2-Hop Related Artists)",
        "online_kw": "Search Less-Known Tracks by Genre / Mood Keywords",
        "seed_input": "Seed Artists (comma-separated · press Enter to start)",
        "seed_placeholder": "e.g. Cocteau Twins, Slowdive, Radiohead",
        "kw_input": "Genre / Mood Keywords (comma-separated · press Enter)",
        "max_fans": "Mainstream Cutoff (Fans)",
        "help_max_fans": "Artists with more Deezer fans than this cap are skipped so deeper underground bands come first. Lower = more obscure.",
        "fan_range_label": "Popularity Range (Deezer Fans)",
        "help_fan_range": (
            "Drag both ends to target any obscurity-to-mainstream window:\n\n"
            "• **0–3K (Deep Underground):** Bandcamp-scale bedroom & cult acts\n"
            "• **3K–30K (Indie Gems):** Sweet spot for unknown yet high-craft bands\n"
            "• **30K–150K (Cult Classics):** Genre staples (e.g., Cocteau Twins ~130K)\n"
            "• **150K–1M (Major Indie):** Established alt greats (e.g., PJ Harvey ~370K)\n"
            "• **1M–∞ (All / Legends):** No upper cap — discover purely by sound physics"
        ),
        "fan_scale_guide": "💡 Guide: **0–3K** Underground · **3K–30K** Obscure Gems · **30K–150K** Mid Indie · **150K–1M** Major Indie · **1M+** Legends",
        "per_artist_label": "Max Tracks / Artist",
        "help_per_artist": "How many tracks to include from the same artist in one run. Set to 1 for maximum band variety, or 2 to sample a couple of tracks per artist.",
        "disc_randomize": "🎲 Randomize Within Range",
        "help_disc_randomize": "Shuffles 2-hop related branches, artists, and tracks inside your selected fan range so repeated runs keep surfacing fresh bands instead of repeating the exact same ones.",
        "disc_prefer_new": "🆕 Prioritize Unheard Artists",
        "help_disc_prefer_new": "Pushes artists already in your favorites, contrasts, or skipped history to the back so brand-new bands surface first.",
        "btn_shuffle_seeds": "🎲 Shuffle Seeds",
        "help_shuffle_seeds": "Pick a fresh random set of up to 4 seed artists from your favorites (or selected Vibe Type) to explore a new musical neighborhood.",
        "seeds_shuffled_ok": "Shuffled to fresh seed artists!",
        "disc_source_label": "Candidate Discovery Source (Scoring stays 100% pure audio waveform physics)",
        "src_deezer_itunes": "🌐 Deezer + iTunes Fallback (Free · No Key)",
        "src_listenbrainz_hybrid": "🧭 ListenBrainz + MusicBrainz Scene Graph + Deezer/iTunes Audio (100% Free · No Key)",
        "lb_range_label": "Popularity Range (ListenBrainz Listeners)",
        "help_lb_range": (
            "Based on open-source ListenBrainz listener counts (zero API key needed):\n\n"
            "• **0–500 (Deep Underground):** Cult & bedroom acts\n"
            "• **500–10K (Indie Gems):** Sweet spot for hidden high-craft bands\n"
            "• **10K–50K (Mid Indie):** Genre staples & cult classics\n"
            "• **50K–200K (Major Indie):** Established alt greats\n"
            "• **200K–∞ (All / Legends):** No upper cap — pure waveform discovery"
        ),
        "lb_scale_guide": "💡 ListenBrainz Guide: **0–500** Underground · **500–10K** Obscure Gems · **10K–50K** Mid Indie · **50K–200K** Major Indie · **200K+** Legends",
        "prefetch_msg": "⚡ Downloading {n} 30s audio previews in parallel...",
        "lib_manage_hint": "📚 View and manage all your saved Favorites, Contrast, and Skipped tracks (with YouTube links) in **Tab 4 (📚 My Saved List)**.",
        "lib_tab_intro": "Review all tracks you 👍 Liked, 👎 Passed, or ✖ Skipped — open full songs directly on YouTube or export as a text list.",
        "lib_empty": "No tracks in this list yet.",
        "lib_copy_header": "📋 Copy / Export Favorites as Text",
        "lib_dl_txt": "⬇️ Download Favorites TXT",
        "lib_tab_fav": "👍 Favorites",
        "lib_tab_con": "👎 Contrast",
        "lib_tab_skip": "✖ Skipped",
        "lib_restore_btn": "Restore",
        "src_lastfm_hybrid": "🧭 Last.fm Scene Graph + Deezer/iTunes Audio (Free API Key)",
        "lastfm_key_label": "Last.fm API Key (Session-only · Free)",
        "lastfm_key_placeholder": "Paste your Last.fm API Key here...",
        "lastfm_key_help": "Get a free key in 30s at https://www.last.fm/api/account/create (or set LASTFM_API_KEY in Streamlit Secrets).",
        "lastfm_key_needed": "Enter a free Last.fm API key to use the Last.fm scene graph ([get one free in 30s](https://www.last.fm/api/account/create)), or switch back to **Deezer + iTunes Fallback** above.",
        "lastfm_key_loaded": "✅ Last.fm API key loaded automatically from server Secrets / environment.",
        "lastfm_api_err": "Last.fm API key looks invalid or rate-limited. Please check your key.",
        "audio_pref_label": "30s Audio Priority",
        "audio_pref_dz": "Deezer first + iTunes fallback (Fast)",
        "audio_pref_it": "iTunes first + Deezer fallback (Non-expiring · Great JP/Indie)",
        "lastfm_range_label": "Popularity Range (Last.fm Listeners)",
        "help_lastfm_range": (
            "Last.fm listener counts are typically 3–5x larger than Deezer fan counts:\n\n"
            "• **0–5K (Deep Underground):** Bandcamp & local cult acts\n"
            "• **5K–100K (Indie Gems):** Sweet spot for unknown yet high-craft scenes\n"
            "• **100K–500K (Cult Classics):** Genre staples & beloved records\n"
            "• **500K–3M (Major Indie):** Established alt legends\n"
            "• **3M–∞ (All / Legends):** No upper cap — pure waveform discovery"
        ),
        "lastfm_scale_guide": "💡 Last.fm Guide: **0–5K** Underground · **5K–100K** Obscure Gems · **100K–500K** Mid Indie · **500K–3M** Major Indie · **3M+** Legends",
        "pure_waveform_note": "🎛️ **Pure Waveform Principle:** ListenBrainz, MusicBrainz, Deezer, and iTunes only gather candidate previews — final scores and rankings are **100% pure audio waveform physics (Engine A & B)**.",
        "scan_count": "Max Tracks",
        "start_online": "🚀 Start Obscure Discovery",
        "need_seed": "Please enter at least one seed artist or keyword.",
        "local_folder": "Local Music Folder Path to Scan (press Enter to start)",
        "local_shuffle": "Randomly sample subfolders",
        "start_local": "🚀 Start Local Scan",
        "folder_not_found": "Could not find that folder path.",
        "no_new_files": "No new audio files found (already-evaluated or skipped tracks are excluded).",
        "no_new_online": "No fresh tracks left after filtering already-evaluated songs. Try different seeds or raise the fan cap slightly.",
        "results_header": "Remaining Queue",
        "all_reviewed": "You've reviewed every track in this batch! Run Discovery again above for fresh candidates.",
        "score_balance": "Balance",
        "score_flow": "Flow",
        "open_link": "Official Page ↗",
        "load_local_audio": "▶ Load Local Audio",
        "show_bottom3": "Sanity Check: Lowest 3 Matches",
        "download_csv": "📥 Download CSV",
        "btn_refresh_previews": "🔄 Refresh Audio",
        "preview_expired_inline": "Expired · Click Refresh",
        "preview_stale_warn": "⏰ Preview links are over 12 minutes old. If playback stops, click **🔄 Refresh Audio** instead of refreshing the page (keeps your list & scores).",
        "preview_refreshed_ok": "Refreshed {n} preview links!",
        "auto_level_toggle": "🔊 Auto-Level Playback (-16 LUFS target)",
        "auto_level_help": "Automatically lowers playback volume on loud tracks so previews stay evenly matched. (Attenuation-only due to browser CORS.)",
        # Tab 3
        "coach_intro": "Upload a demo or mix to get a second-by-second match timeline and practical DAW mixing tips tailored to your vibe.",
        "coach_source": "Track Source",
        "coach_upload": "Upload File (Drag & Drop)",
        "coach_demo_folder": "Pick from demo/ Folder",
        "upload_label": "Upload WAV / FLAC / MP3 / M4A",
        "demo_privacy_cloud": "🔒 **Demo Privacy Notice:** Uploaded tracks are deleted from temporary storage immediately after analysis and are never saved on the server, viewed by the developer, or used for AI training. Playback audio stays only in your isolated session memory and disappears on refresh or tab close. (Run locally from GitHub for 100% offline processing.)",
        "demo_privacy_local": "🔒 **100% Local Processing:** All demo audio analysis runs strictly on your own computer and is never sent to any external server.",
        "demo_empty": "No files in `demo/` yet. Select 'Upload File' above to analyze a track.",
        "coach_target": "Reference Vibe to Compare Against",
        "auto_match": "Auto-Match Closest Vibe Type",
        "analyze_btn": "🎚️ Analyze My Track",
        "overall_match": "Overall Vibe Match",
        "help_overall": "Combines Tone & Space Balance (60%) with Flow & Texture (40%) across the active body of your track (quiet intro/outro fades are excluded).",
        "balance_score": "Tone & Space Balance",
        "help_balance": "Measures how closely your 6-band EQ, stereo width, punch, breathing, and harmonic motion sit inside your target vibe's sweet spot (25–75%).",
        "flow_score": "Flow & Texture",
        "help_flow": "Multi-timescale reservoir (5ms–2s) score evaluating transient attack, groove body, and reverb sustain against your target vibe cluster.",
        "matched_as": "Compared Against",
        "timeline_title": "Track Match Timeline (0s → End)",
        "timeline_caption": "Soft gray regions mark quiet intro/outro fades (excluded from overall averages).",
        "weak_title": "Top-3 Spots to Polish (Click to Jump & Listen)",
        "jump_listen": "▶ Jump Here",
        "eq_title": "6-Band Tonal Balance (Sweet Spot vs. Track)",
        "eq_caption": "The darker blue band is your target vibe's sweet spot (25–75%). Big departures in the red line map to the mixing tips above.",
        "tips_title": "Actionable Mix & Arrangement Tips",
        "arc_header": "📈 Arrangement Energy Arc",
        "arc_flow": "Dynamic lift {db:.1f} dB · Early {e:.0f}% → Mid {m:.0f}% → Late {l:.0f}%",
        "phase_header": "🔊 Low-End Phase & Mono Check",
        "jump_phase": "▶ Listen to Risky Spot",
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
        "help_vibes": "ジャンルタグを使わず、純粋な音の物理特徴（質感・空間・リズム・明るさ・和声の動き）だけで自動分類されたタイプ数です。",
        "help_fit": (
            "v4.7 適応型 Linear+RBF 後期融合＋アーティスト単位ネスト5-Fold CVでリアルタイム検証されます！ "
            "比較曲（👎）が3曲以上で **Engine A（37指標）**と **Engine B（288次元時間動態）**を未知アーティスト基準で学習・融合（40:60）し、"
            "多ジャンル混在ライブラリでは非線形RBF境界を自動で有効化します。自作曲コーチは専用の**劣化検知ヘッド**とコリドーを維持します。"
        ),
        "dual_head_active": "🎯 融合 {fused} (A {a_auc} + B {b_auc}) · 🎛️ 劣化 {defect}",
        "dual_head_warmup": "🎛️ 劣化ヘッド {defect}（👎 3曲以上で好み専用ヘッド自動有効）",
        "refresh_btn": "🔄 フォルダ・好みを全体再計算",
        "backup_header": "💾 プロフィール保存・復元",
        "backup_desc": "URLへ自動同期されるため誤ってリロード(F5)しても自動復元され、ブックマークも可能です。長期保存や150曲以上の場合はJSONバックアップも併用してください。",
        "backup_dl": "⬇️ プロフィールJSON保存",
        "backup_ul": "⬆️ 保存済みJSONを読込",
        "backup_replace": "現在のリストを上書き（外すと追加）",
        "backup_apply": "プロフィールを適用",
        "backup_ok": "プロフィールを復元しました！（{n}曲を反映）",
        "backup_err": "有効なEchoTasteプロフィールJSONではありません。",
        "reset_confirm_chk": "⚠️ 登録済みのお気に入り・比較曲・スキップ履歴をすべて空にします（cache/保持）",
        "reset_btn": "🗑️ 現在のプロフィールを初期化",
        "reset_ok": "プロフィールを初期化しました！（ローカルの references/・contrast/ フォルダの音源は削除されません）",
        "cloud_badge": "☁️ クラウドモード（URL自動同期でF5復元・ブックマーク対応）",
        "url_restored_ok": "🔄 URLからプロフィール（{n}曲）を自動復元しました！",
        "url_sync_trunc_note": "⚠️ 曲数が多いためURLには一部のみ保存されます。全件保存には上のJSON保存をご利用ください。",
        "sidebar_tip": (
            "💡 **ヒント:** ローカル音源がなくても **タブ1** の検索・プリセットですぐ試せます。"
            "ローカル実行時は `references/`・`contrast/` の曲も自動反映されます。"
        ),
        "deezer_attr": "30s Previews via [Deezer](https://www.deezer.com) & [Apple iTunes](https://music.apple.com) · Free Scene Graph via [ListenBrainz](https://listenbrainz.org) & [MusicBrainz](https://musicbrainz.org)",
        "tab_dna": "🧬 マイ好みDNA",
        "tab_discover": "🧭 隠れた名曲発掘",
        "tab_coach": "🎚️ 自作曲コーチ",
        "tab_library": "📚 マイ保存・好み一覧",
        "empty_title": "まだお気に入り曲が登録されていません！",
        "empty_desc": (
            "下の **1クリック・プリセット** で10秒体験するか、下の検索欄で好きな曲を5〜10曲探して **👍 好み** に追加してください。"
            "ローカル実行中なら `references/` に音源を入れて左の更新ボタンも使えます。"
        ),
        "preset_header": "⚡ 初めての方へ：1クリック・プリセットで即体験（6曲）",
        "preset_shoegaze": "🌫️ シューゲイズ・ドリームポップ",
        "preset_idm": "🎛️ IDM・アンビエント",
        "preset_indie": "🎸 インディー・アートロック",
        "preset_done": "プリセット{n}曲を読み込み、サウンドDNAを作成しました！",
        "add_online_header": "🔍 曲名・アーティスト名で検索して登録（YouTube URL不可・Enter）",
        "search_placeholder": "アーティスト名 - 曲名を入力（URL不可 · 例: Slowdive - Alison）",
        "yt_listen": "▶ YouTube ↗",
        "upload_ref_header": "📁 手持ちの音源ファイルをアップロードして好みに追加（原本即削除）",
        "upload_ref_desc": "WAV / FLAC / MP3 / M4Aを解析し、音の数値特徴のみをセッションに保持して原本ファイルは即削除します。",
        "upload_ref_role": "追加先",
        "upload_ref_btn": "➕ 解析して好みに反映",
        "upload_ref_ok": "アップロードした{n}曲の特徴を反映しました！（原本ファイルは即削除済）",
        "upload_ref_err": "一部の音声ファイルを読み込めませんでした。",
        "upload_tag": "アップロード",
        "search_btn": "検索",
        "search_src_hybrid": "Deezer + iTunes",
        "search_src_deezer": "Deezerのみ",
        "search_src_itunes": "iTunes (30秒 M4A)",
        "btn_like": "👍 好み",
        "btn_contrast": "👎 違う",
        "btn_skip": "✖ スキップ",
        "btn_undo": "↩ 直前の操作を戻す",
        "badge_liked": "👍 登録済",
        "badge_contrast": "👎 比較用",
        "undone_msg": "直前の操作を取り消しました。",
        "added_like": "お気に入りに追加しました！残りの候補スコアをリアルタイム更新します。",
        "added_con": "比較用に追加しました！残りの候補スコアをリアルタイム更新します。",
        "skipped_msg": "スキップしました（今後の発掘には再表示されません）。",
        "already_added": "すでに登録されています。",
        "add_decode_fail": "⚠️ この曲の30秒試聴音源を取得・デコードできなかったため登録しませんでした。（iTunes M4Aにはffmpegが必要・Deezer版をお試しください）",
        "failed_tracks_warn": "⚠️ 読込・デコードに失敗して分析に含まれていない曲が {n} 曲あります。",
        "failed_tracks_clean": "🧹 失敗項目をまとめて削除 ({n}曲)",
        "failed_tracks_cleaned_msg": "読込失敗項目 {n} 曲を削除しました！",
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
        "axis_tone_sub": "ダーク・重厚 ↔ ブライト",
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
        "map_show_labels": "🏷️ マップ上に曲名ラベルを表示（オフでホバー時のみ表示）",
        "map_help_intro": (
            "各曲から抽出した37個の音の物理特徴（帯域バランス、ステレオ幅、アタック、残響密度、和声の動きなど）を、"
            "**曲同士の違いが最も大きく表れる2つの軸**（PCA）に圧縮した地図です。"
            "**近くに並んでいる曲ほど実際の音の感触が似ており**、横軸と縦軸には重ならない別々の特徴名が自動で付きます。"
        ),
        "lib_manage": "登録済みのお気に入り・比較曲・スキップ履歴を管理",
        "remove_btn": "削除",
        "clear_skipped_btn": "🔄 スキップ履歴をリセット ({n}曲)",
        "cleared_skipped_msg": "スキップ履歴をリセットしました。",
        "local_tag": "ローカル",
        "online_tag": "30秒",
        # Tab 2
        "disc_intro": "サウンドDNAをもとに隠れた良曲やローカルの眠れる名曲を発掘します。評価済み（👍/👎/✖）の曲は再検索しても表示されず、残りの候補もリアルタイムで再ランキングされます。",
        "disc_need_ref": "先に **タブ1**（マイ好みDNA）でお気に入り曲を3曲以上登録するかプリセットを読み込んでください。",
        "target_vibe": "狙う好みタイプ",
        "all_vibes": "すべての好みタイプ",
        "disc_mode": "発掘モード",
        "mode_online": "🌐 オンライン・マイナー発掘",
        "mode_local": "💾 ローカルフォルダ高速スキャン",
        "cloud_local_note": "クラウド版ではPC内のフォルダにアクセスできないため**オンライン発掘モード**のみ利用可能です。",
        "online_sub": "探索方法",
        "online_artist": "似た隠れバンドを掘る（シード別均等・2段階探索）",
        "online_kw": "ジャンル・ムードキーワードで無名曲を探す",
        "seed_input": "シードアーティスト（カンマ区切り・Enter で即発掘）",
        "seed_placeholder": "例: Cocteau Twins, Slowdive, Radiohead",
        "kw_input": "ジャンル・ムードのキーワード（カンマ区切り・Enter）",
        "max_fans": "有名バンド除外の上限ファン数",
        "help_max_fans": "Deezerファン数がこの値を超える有名バンドを除外し、より無名なアーティストから優先して発掘します。低くするほどディープな曲が出ます。",
        "fan_range_label": "知名度の探索レンジ（Deezerファン数）",
        "help_fan_range": (
            "最小〜最大の両端を調整して、狙いたい知名度帯のアーティストを探索します。\n\n"
            "• **0〜3K（超マイナー）:** 極少数のアンダーグラウンド・カルトバンド\n"
            "• **3K〜30K（マイナー本命）:** 無名でも完成度の高い隠れ実力派が多い帯域\n"
            "• **30K〜150K（中堅インディー）:** ジャンル代表格・名盤系（例: Cocteau Twins 約13万）\n"
            "• **150K〜1M（メジャーインディー）:** 有名オルタナ・大御所インディー\n"
            "• **1M〜∞（上限なし）:** レジェンドまで問わず純粋な音の相性で発掘"
        ),
        "fan_scale_guide": "💡 目安: **0–3K** 超マイナー · **3K–30K** マイナー(推奨) · **30K–150K** 中堅インディー · **150K–1M** メジャー寄り · **1M+** レジェンド",
        "per_artist_label": "1アーティスト最大曲数",
        "help_per_artist": "1回の発掘で同じアーティストから最大何曲まで拾うか指定します。1曲にするとバンドの幅が最大化され、2曲にすると代表曲をじっくり聴き比べられます。",
        "disc_randomize": "🎲 レンジ内でランダム探索",
        "help_disc_randomize": "オンにすると選んだファン数レンジ内で関連ルートと曲を毎回シャッフルし、同じバンドばかり出るのを防ぎます。オフでファン数の少ない順に固定探索します。",
        "disc_prefer_new": "🆕 初見アーティストを優先",
        "help_disc_prefer_new": "お気に入り・比較用・スキップ履歴に一度でも出たアーティストは後回しにし、完全に初めて見るバンドを優先表示します。",
        "btn_shuffle_seeds": "🎲 シードをランダム変更",
        "help_shuffle_seeds": "お気に入り（または選択中タイプ）から別のアーティスト4組をランダムに選び、新しい音楽エリアを探索します。",
        "seeds_shuffled_ok": "シードアーティストをシャッフルしました！",
        "disc_source_label": "候補の取得ソース（採点・順位は100%純粋な音声波形物理のみ）",
        "src_deezer_itunes": "🌐 Deezer + iTunes補完（無料・キー不要）",
        "src_listenbrainz_hybrid": "🧭 ListenBrainz + MusicBrainz シーングラフ + Deezer/iTunes音源（完全無料・キー不要）",
        "lb_range_label": "知名度の探索レンジ（ListenBrainzリスナー数）",
        "help_lb_range": (
            "オープンソースListenBrainzのユーザー数基準です（APIキー不要）。\n\n"
            "• **0〜500（超マイナー）:** 極少数のアンダーグラウンド・カルト勢\n"
            "• **500〜10K（マイナー本命）:** 隠れ実力派が最も多い帯域\n"
            "• **10K〜50K（中堅インディー）:** ジャンル代表格・名盤系\n"
            "• **50K〜200K（メジャーインディー）:** 有名オルタナ・大御所\n"
            "• **200K〜∞（上限なし）:** 純粋な波形の相性のみで全帯域から発掘"
        ),
        "lb_scale_guide": "💡 ListenBrainz目安: **0–500** 超マイナー · **500–10K** マイナー(推奨) · **10K–50K** 中堅インディー · **50K–200K** メジャー寄り · **200K+** レジェンド",
        "prefetch_msg": "⚡ 30秒試聴音源（{n}曲）を並列ダウンロード中...",
        "lib_manage_hint": "📚 登録したお気に入り・比較用・スキップ一覧とYouTubeリンクは **タブ4（📚 マイ保存・好み一覧）** で見やすく管理できます。",
        "lib_tab_intro": "👍 お気に入り・👎 比較用・✖ スキップした曲を一覧で確認し、YouTubeで原曲を開いたりテキスト書き出しができます。",
        "lib_empty": "このリストにはまだ曲がありません。",
        "lib_copy_header": "📋 お気に入り一覧のテキストコピー / TXT保存",
        "lib_dl_txt": "⬇️ お気に入りTXT保存",
        "lib_tab_fav": "👍 お気に入り",
        "lib_tab_con": "👎 比較用",
        "lib_tab_skip": "✖ スキップ",
        "lib_restore_btn": "戻す",
        "src_lastfm_hybrid": "🧭 Last.fmシーングラフ + Deezer/iTunes音源（無料APIキー）",
        "lastfm_key_label": "Last.fm APIキー（セッション内のみ使用・無料）",
        "lastfm_key_placeholder": "Last.fm APIキーを貼り付け...",
        "lastfm_key_help": "無料キー取得(30秒): https://www.last.fm/api/account/create （Streamlit SecretsにLASTFM_API_KEY設定で自動連携）",
        "lastfm_key_needed": "Last.fmシーングラフを使うには無料APIキーを入力してください（[こちらで無料発行](https://www.last.fm/api/account/create)）。キー不要で使う場合は上の **Deezer + iTunes補完** を選んでください。",
        "lastfm_key_loaded": "✅ サーバー設定（Secrets/環境変数）からLast.fm APIキーを読み込みました。",
        "lastfm_api_err": "Last.fm APIキーが無効かレート制限に達しました。キーをご確認ください。",
        "audio_pref_label": "30秒音源の優先順",
        "audio_pref_dz": "Deezer優先 + iTunes補完（高速）",
        "audio_pref_it": "iTunes優先 + Deezer補完（期限切れなし・邦楽/インディー強い）",
        "lastfm_range_label": "知名度の探索レンジ（Last.fmリスナー数）",
        "help_lastfm_range": (
            "Last.fmのリスナー数はDeezerファン数の約3〜5倍が目安です。\n\n"
            "• **0〜5K（超マイナー）:** アンダーグラウンド・ローカル勢\n"
            "• **5K〜100K（マイナー本命）:** 隠れ実力派が最も充実した帯域\n"
            "• **100K〜500K（中堅インディー）:** ジャンル代表格・名盤系\n"
            "• **500K〜3M（メジャーインディー）:** 有名オルタナ・大御所\n"
            "• **3M〜∞（上限なし）:** 純粋な波形の相性のみで全帯域から発掘"
        ),
        "lastfm_scale_guide": "💡 Last.fm目安: **0–5K** 超マイナー · **5K–100K** マイナー(推奨) · **100K–500K** 中堅インディー · **500K–3M** メジャー寄り · **3M+** レジェンド",
        "pure_waveform_note": "🎛️ **純粋波形判定の原則:** ListenBrainz・MusicBrainz・Deezer・iTunesは候補と30秒音源の収集のみに使用し、最終スコアと順位は **100%音声波形の物理特徴（Engine A & B）** のみで計算します。",
        "scan_count": "解析する最大曲数",
        "start_online": "🚀 マイナー曲を発掘開始",
        "need_seed": "シードアーティストまたはキーワードを1つ以上入力してください。",
        "local_folder": "スキャンするローカル音楽フォルダのパス（Enter で即開始）",
        "local_shuffle": "大きなフォルダからランダム抽出",
        "start_local": "🚀 ローカルスキャン開始",
        "folder_not_found": "指定されたフォルダが見つかりませんでした。",
        "no_new_files": "新しくスキャンできる音源が見つかりません（評価済み・スキップ済みは自動除外）。",
        "no_new_online": "評価済みを除くと新しい候補が残っていません。シードを変えるかファン数上限を少し上げてみてください。",
        "results_header": "残りの発掘候補",
        "all_reviewed": "今回の候補曲をすべてチェックし終えました！上から再度発掘を実行してください。",
        "score_balance": "バランス",
        "score_flow": "流れ",
        "open_link": "公式ページ ↗",
        "load_local_audio": "▶ ローカル音源を再生",
        "show_bottom3": "判別チェック用：最も合わなかった下位3曲を見る",
        "download_csv": "📥 残りをCSV保存",
        "btn_refresh_previews": "🔄 試聴リンク更新",
        "preview_expired_inline": "期限切れ · 上で更新",
        "preview_stale_warn": "⏰ 試聴リンクの取得から12分以上経過しました。再生できない時はページ更新ではなく **🔄 試聴リンク更新** を押してください（一覧とスコアは維持されます）。",
        "preview_refreshed_ok": "試聴リンク（{n}曲）を更新しました！",
        "auto_level_toggle": "🔊 音量を自動揃え（-16 LUFS基準）",
        "auto_level_help": "音圧の高い曲の試聴音量を自動で下げ、曲ごとの音量差を抑えます。（ブラウザ仕様上、減衰のみ適用）",
        # Tab 3
        "coach_intro": "自作曲デモやテスト音源を入れると、好みタイプを基準に0秒から最後まで診断し、具体的なDAWミキシング助言を出します。",
        "coach_source": "診断する音源の選び方",
        "coach_upload": "ファイルをアップロード（ドラッグ＆ドロップ）",
        "coach_demo_folder": "demo/ フォルダから選ぶ",
        "upload_label": "WAV / FLAC / MP3 / M4A をアップロード",
        "demo_privacy_cloud": "🔒 **デモ音源の保護について:** アップロードした自作曲は解析直後に一時ファイルから即削除され、サーバーへの永続保存・開発者による閲覧・AI学習には一切使用されません。試聴用データも個人の一時セッションメモリのみに留まり、更新またはタブ終了時に消去されます。（完全オフライン処理はGitHubからローカル実行可能です）",
        "demo_privacy_local": "🔒 **100% ローカル処理:** 自作曲の音声解析はすべてご自身のPC内のみで実行され、外部サーバーへ送信されることはありません。",
        "demo_empty": "`demo/` フォルダに音源がありません。上で「ファイルをアップロード」を選んでみてください。",
        "coach_target": "比較する好みタイプ",
        "auto_match": "自動マッチ（最も近い好みタイプ）",
        "analyze_btn": "🎚️ サウンド詳細診断を開始",
        "overall_match": "総合マッチ度",
        "help_overall": "トーン・空間バランス（60%）と時間軸の流れ・質感（40%）を合算したスコアです。イントロ/アウトロの静かなフェードは除外して本編のみ採点します。",
        "balance_score": "トーン・空間バランス",
        "help_balance": "6帯域のEQバランス・ステレオ幅・アタック・強弱の余白・和声の動きが、目標タイプのスイートスポット（25〜75%）にどれだけ収まっているかを示します。",
        "flow_score": "時間軸の流れ・質感",
        "help_flow": "多時定数レザバー（5ms〜2s）で瞬間アタック・グルーヴ・残響の流れを評価し、目標タイプの分布と照合して採点します。",
        "matched_as": "比較基準",
        "timeline_title": "区間別マッチ度タイムライン（0秒 → 最後まで）",
        "timeline_caption": "薄いグレー部分はイントロ/アウトロのフェード区間のため平均スコアから除外しています。",
        "weak_title": "見直しポイント Top-3（押すとその秒数から試聴）",
        "jump_listen": "▶ ここから試聴",
        "eq_title": "6帯域トーンバランス（基準レンジ vs 自作曲）",
        "eq_caption": "濃い青帯が目標タイプのスイートスポット（25〜75%）です。赤い線が大きく外れている帯域が上のミキシング助言に対応しています。",
        "tips_title": "すぐ試せるミックス・編曲ヒント",
        "arc_header": "📈 編曲展開・エネルギー推移",
        "arc_flow": "強弱差 {db:.1f} dB · 序盤 {e:.0f}% → 中盤 {m:.0f}% → 終盤 {l:.0f}%",
        "phase_header": "🔊 低域位相・モノラル互換",
        "jump_phase": "▶ 要注意箇所を試聴",
        "tips_good": "主要なサウンド指標はすべて目標レンジ内にバランスよく収まっています！",
        "tech_expander": "🔧 詳細データを見る（帯域別の偏差・時定数バンク寄与）",
        "bank_fast": "瞬間アタック (5–25ms)",
        "bank_mid": "リズムボディ (30–200ms)",
        "bank_slow": "残響・サステイン (0.15–2s)",
    },
    "zh": {
        "page_sub": "个人声音偏好地图 · 小众佳作挖掘 · 原创 Demo 混音教练",
        "lib_status": "我的音乐库",
        "fav_songs": "偏好曲目",
        "con_songs": "对比排除",
        "vibe_types": "偏好类型",
        "model_fit": "区分准确度",
        "help_fav": "定义你听音偏好的基准曲目数（包含本地 references/ 文件夹与应用内点 👍 的曲目）。10–25 首歌即可绘出很稳定的偏好地图。",
        "help_con": "与你偏好微妙不同或不太想循环的对比曲目数。加入 10 首以上“听感接近但差点意思”的歌，能让推荐边界明显更锋利。",
        "help_vibes": "不使用任何流派标签，完全依据纯声音物理特征（质感、空间、节奏、音色、和声变化）自动聚类的风格分组数。",
        "help_fit": (
            "采用 v4.7 自适应 Linear+RBF 后期融合 + 按音乐人分组的嵌套 5-Fold CV 实时评估！ "
            "当对比排除（👎）满 3 首时，**Engine A（37 维）**与 **Engine B（288 维时间动态）**以杜绝同歌手泄露的方式独立训练并按 40:60 融合，"
            "在多风格混合曲库中自动启用非线性 RBF 边界。原创教练继续保留专属**劣化头**与 IQR 区间。"
        ),
        "dual_head_active": "🎯 融合 {fused} (A {a_auc} + B {b_auc}) · 🎛️ 劣化 {defect}",
        "dual_head_warmup": "🎛️ 劣化头 {defect}（👎 满 3 首自动启用偏好专用头）",
        "refresh_btn": "🔄 刷新文件夹与偏好模型",
        "backup_header": "💾 备份与恢复偏好配置",
        "backup_desc": "曲库会自动同步到浏览器地址栏，误按刷新(F5)也能自动恢复并可收藏书签。长期归档或超过 150 首时建议同时导出 JSON 备份。",
        "backup_dl": "⬇️ 导出当前配置 JSON",
        "backup_ul": "⬆️ 上传备份 JSON",
        "backup_replace": "覆盖当前列表（取消勾选则为合并）",
        "backup_apply": "应用配置",
        "backup_ok": "配置已加载！（已同步 {n} 首曲目）",
        "backup_err": "这不是有效的 EchoTaste 配置文件 JSON。",
        "reset_confirm_chk": "⚠️ 清空当前已保存的偏好、对比与跳过记录（保留 cache/ 缓存）",
        "reset_btn": "🗑️ 重置当前配置",
        "reset_ok": "当前配置已清空！（本地 references/ 与 contrast/ 文件夹内的音频文件不会被删除）",
        "cloud_badge": "☁️ 云端会话模式（地址栏自动同步防 F5 丢失 · 支持收藏链接）",
        "url_restored_ok": "🔄 已从地址栏链接自动恢复 {n} 首曲目！",
        "url_sync_trunc_note": "⚠️ 曲库较大，地址栏仅保存最近部分曲目；完整保存请点击上方导出 JSON。",
        "sidebar_tip": (
            "💡 **提示：** 没有本地音频也没关系，在 **标签 1** 直接搜歌或用一键预设就能立刻体验。 "
            "本地运行时，`references/` 与 `contrast/` 文件夹中的音频会自动同步。"
        ),
        "deezer_attr": "30s Previews via [Deezer](https://www.deezer.com) & [Apple iTunes](https://music.apple.com) · Free Scene Graph via [ListenBrainz](https://listenbrainz.org) & [MusicBrainz](https://musicbrainz.org)",
        "tab_dna": "🧬 我的声音 DNA",
        "tab_discover": "🧭 挖掘小众好歌",
        "tab_coach": "🎚️ 原创混音教练",
        "tab_library": "📚 我的收藏与偏好列表",
        "empty_title": "还没有添加任何偏好曲目！",
        "empty_desc": (
            "可以点击下方 **一键上手预设** 10 秒体验，或在下方搜索框搜 5–10 首你喜欢的歌并点 **👍 喜欢**。 "
            "如果在本地运行，也可以直接把 FLAC/MP3 放进 `references/` 文件夹后点击左侧刷新。"
        ),
        "preset_header": "⚡ 第一次来？一键加载预设快速体验（6 首）",
        "preset_shoegaze": "🌫️ 自赏 · 梦幻流行",
        "preset_idm": "🎛️ IDM · 氛围电子",
        "preset_indie": "🎸 独立 · 艺术摇滚",
        "preset_done": "已加载 {n} 首预设曲目并生成你的声音 DNA！",
        "add_online_header": "🔍 输入歌手或歌名搜索添加偏好（非 YouTube 链接 · 按 Enter 搜索）",
        "search_placeholder": "输入 歌手 - 歌名（不是链接 · 例：Slowdive - Alison）",
        "yt_listen": "▶ YouTube ↗",
        "upload_ref_header": "📁 上传自己的音频文件加入偏好（网页/本地通用 · 原文件即删）",
        "upload_ref_desc": "上传 WAV / FLAC / MP3 / M4A 文件后，仅提取声学特征数值存入当前会话，原音频文件会立即销毁。",
        "upload_ref_role": "加入分类",
        "upload_ref_btn": "➕ 分析并加入偏好",
        "upload_ref_ok": "已提取 {n} 首上传音频的特征并更新模型！（原音频已立即删除）",
        "upload_ref_err": "部分音频文件无法解码，请检查格式。",
        "upload_tag": "上传",
        "search_btn": "搜索",
        "search_src_hybrid": "Deezer + iTunes",
        "search_src_deezer": "仅 Deezer",
        "search_src_itunes": "iTunes (30秒 M4A)",
        "btn_like": "👍 喜欢",
        "btn_contrast": "👎 不合",
        "btn_skip": "✖ 跳过",
        "btn_undo": "↩ 撤销上一步",
        "badge_liked": "👍 已收藏",
        "badge_contrast": "👎 已排除",
        "undone_msg": "已撤销刚才的操作。",
        "added_like": "已加入偏好！正在实时重排剩余候选分数。",
        "added_con": "已加入对比排除！正在实时重排剩余候选分数。",
        "skipped_msg": "已跳过该曲目（之后挖掘不会重复出现）。",
        "already_added": "这首歌已经在你的库里啦。",
        "add_decode_fail": "⚠️ 无法下载或解码该曲的 30 秒试听音频，因此未加入曲库。（iTunes M4A 需要 ffmpeg，可改选 Deezer 结果或安装 ffmpeg/imageio-ffmpeg）",
        "failed_tracks_warn": "⚠️ 有 {n} 首已保存曲目因加载或解码失败而未计入列表。",
        "failed_tracks_clean": "🧹 一键清理失败条目 ({n} 首)",
        "failed_tracks_cleaned_msg": "已清理 {n} 首加载失败的曲目！",
        "dna_section": "我的平均声音 DNA",
        "axis_texture": "质感密度",
        "axis_texture_sub": "清透留白 ↔ 浓密音墙",
        "help_texture": (
            "衡量声音把频谱空间填得多满、颗粒感有多强。\n\n"
            "• **偏低 (0–35)：** 像原声吉他、钢琴或极简流行那样留白充足、听感清透\n"
            "• **中等 (40–65)：** 常规乐队、独立摇滚或电子乐的均衡密度\n"
            "• **偏高 (70–100)：** 像自赏吉他音墙、法兹失真或长混响那样层层叠满的浓密质感"
        ),
        "axis_space": "空间感",
        "axis_space_sub": "贴耳干爽 ↔ 宽广梦幻",
        "help_space": (
            "衡量声音在耳机/音箱中是聚拢在正中贴耳，还是向左右宽阔铺开。\n\n"
            "• **偏低 (0–30)：** 偏单声道、Lo-Fi，或人声与鼓组紧贴面前直给的干爽混音\n"
            "• **中等 (35–65)：** 自然的立体声声像分布与适度空间混响\n"
            "• **偏高 (70–100)：** 合唱、双轨叠加与宽广立体声混响包裹双耳的梦幻开阔空间"
        ),
        "axis_rhythm": "节奏与打击感",
        "axis_rhythm_sub": "漂浮流动 ↔ 清晰弹性",
        "help_rhythm": (
            "综合衡量节拍规律性、打击乐占比以及瞬态敲击（Attack）的力度。\n\n"
            "• **偏低 (0–35)：** 氛围音乐、慢板或自由拍那样弱化鼓点、漂浮流动的听感\n"
            "• **中等 (40–65)：** 自然松弛的乐队律动与柔和节奏\n"
            "• **偏高 (70–100)：** 像 IDM、合成器流行或放克那样底鼓军鼓利落、推进感强的节奏"
        ),
        "axis_tone": "音色明暗",
        "axis_tone_sub": "温润暗调 ↔ 明亮空气感",
        "help_tone": (
            "反映低频（超低/贝斯）与高频（中高频/空气感）哪一端能量更突出。\n\n"
            "• **偏低 (0–35)：** 低频厚实、高频柔和内敛的温润暗调听感\n"
            "• **中等 (40–65)：** 低频与高频均衡自然的中性音色\n"
            "• **偏高 (70–100)：** 镲片、合成器、气声与高频泛音闪耀通透的明亮空气感"
        ),
        "vibe_section": "自动划分的偏好类型",
        "tracks_unit": "首",
        "rep_tracks": "代表曲目",
        "map_section": "2D 声音偏好地图",
        "map_help_title": "❓ 这张地图的横轴和纵轴代表什么？",
        "map_show_labels": "🏷️ 在地图上显示曲名标签（关闭后仅在悬停时显示）",
        "map_help_intro": (
            "这张地图将每首歌测得的 37 项物理声音特征（各频段音量、声场宽度、打击感、混响密度、和声变化等），"
            "压缩成 **最能拉开曲目差异的 2 个方向**（PCA）并展平在平面上。"
            "**靠得越近的曲目实际听感越相似**，横轴与纵轴会自动匹配到你曲库中两个不重复的核心声音特征。"
        ),
        "lib_manage": "管理已添加的偏好、对比与跳过记录",
        "remove_btn": "删除",
        "clear_skipped_btn": "🔄 清空跳过记录 ({n} 首)",
        "cleared_skipped_msg": "已清空跳过记录，这些歌之后可再次出现在挖掘列表中。",
        "local_tag": "本地",
        "online_tag": "30秒",
        # Tab 2
        "disc_intro": "基于你的声音 DNA 挖掘网上的小众冷门佳作或本地硬盘里被遗忘的好歌。已评价（👍/👎/✖）的歌再次搜索不会重复出现，点击后剩余候选会实时重排。",
        "disc_need_ref": "请先在 **标签 1**（我的声音 DNA）添加至少 3 首喜欢的歌，或直接加载一键预设。",
        "target_vibe": "聚焦的偏好类型",
        "all_vibes": "全部偏好综合",
        "disc_mode": "挖掘方式",
        "mode_online": "🌐 在线小众优先挖掘",
        "mode_local": "💾 本地文件夹高速扫描",
        "cloud_local_note": "云端网页无法读取你的电脑硬盘，因此仅开启 **在线小众挖掘模式**；本地文件夹扫描在电脑本地运行时可用。",
        "online_sub": "探索策略",
        "online_artist": "深挖相似冷门乐队（按种子均衡两级关联探索）",
        "online_kw": "按流派/氛围关键词搜冷门曲目",
        "seed_input": "种子音乐人（逗号分隔 · 按 Enter 直接开始挖掘）",
        "seed_placeholder": "例：Cocteau Twins, Slowdive, Radiohead",
        "kw_input": "流派/氛围关键词（逗号分隔 · 按 Enter）",
        "max_fans": "主流乐队过滤上限（粉丝数）",
        "help_max_fans": "跳过 Deezer 粉丝数高于此上限的热门音乐人，优先从更冷门的地下/小众音乐人开始挖掘。调得越低越冷门。",
        "fan_range_label": "知名度探索范围（Deezer 粉丝数）",
        "help_fan_range": (
            "拖动左右两端，自由设定想挖掘的冷门到主流区间：\n\n"
            "• **0–3K（超小众）：** 极少数地下、卧室音乐与冷门邪典乐队\n"
            "• **3K–30K（小众核心）：** “第一次听却质感惊艳”的宝藏乐队最集中的区间\n"
            "• **30K–150K（独立中坚）：** 流派代表与经典乐队（如 Cocteau Twins 约 13 万）\n"
            "• **150K–1M（主流独立）：** 知名另类与大牌独立音乐人\n"
            "• **1M–∞（不设上限）：** 从超冷门到传奇名盘全部按声音契合度挖掘"
        ),
        "fan_scale_guide": "💡 参考：**0–3K** 超小众 · **3K–30K** 小众宝藏(推荐) · **30K–150K** 独立中坚 · **150K–1M** 主流独立 · **1M+** 传奇名盘",
        "per_artist_label": "每位音乐人最多曲数",
        "help_per_artist": "单次挖掘中同一位音乐人最多入选几首。选 1 首可最大化乐队多样性，选 2 首可顺便多听一首验证风格。",
        "disc_randomize": "🎲 范围内随机探索（每次新乐队）",
        "help_disc_randomize": "开启后会在所选粉丝区间内随机拓展关联分支并打乱曲目顺序，避免每次都重复刷到同一批乐队；关闭则按粉丝最少顺序固定扫描。",
        "disc_prefer_new": "🆕 优先从未听过的音乐人",
        "help_disc_prefer_new": "已在偏好、对比或跳过记录中出现过的音乐人会自动往后排，优先展示完全陌生的新乐队。",
        "btn_shuffle_seeds": "🎲 随机换一组种子",
        "help_shuffle_seeds": "从你的偏好曲库（或所选类型）中随机抽取另外 4 组音乐人作为种子，探索全新的音乐角落。",
        "seeds_shuffled_ok": "已切换为一组新的随机种子音乐人！",
        "disc_source_label": "候选采集来源（评分与排名仍 100% 仅依据音频波形物理）",
        "src_deezer_itunes": "🌐 Deezer + iTunes 补全（免费 · 免密钥）",
        "src_listenbrainz_hybrid": "🧭 ListenBrainz + MusicBrainz 场景图谱 + Deezer/iTunes 音频（100% 免费 · 免密钥）",
        "lb_range_label": "知名度探索范围（ListenBrainz 听众数）",
        "help_lb_range": (
            "基于开源 ListenBrainz 累计听众数（完全免费、无需密钥）：\n\n"
            "• **0–500（超小众）：** 极少数地下与邪典乐队\n"
            "• **500–10K（小众核心）：** 隐藏宝藏乐队最集中的区间\n"
            "• **10K–50K（独立中坚）：** 流派代表与经典乐队\n"
            "• **50K–200K（主流独立）：** 知名另类与大牌独立音乐人\n"
            "• **200K–∞（不设上限）：** 全量按纯音频波形匹配度挖掘"
        ),
        "lb_scale_guide": "💡 ListenBrainz 参考：**0–500** 超小众 · **500–10K** 小众宝藏(推荐) · **10K–50K** 独立中坚 · **50K–200K** 主流独立 · **200K+** 传奇名盘",
        "prefetch_msg": "⚡ 正在并行下载 {n} 首 30 秒试听音频...",
        "lib_manage_hint": "📚 您收藏的偏好曲目、对比排除与跳过记录（含 YouTube 原曲直达）已移至上方 **标签 4（📚 我的收藏与偏好列表）** 集中查看。",
        "lib_tab_intro": "集中管理您 👍 喜欢的偏好曲目、👎 对比排除与 ✖ 跳过记录，支持一键跳转 YouTube 听完整原曲或导出歌单文本。",
        "lib_empty": "该列表目前还没有曲目。",
        "lib_copy_header": "📋 复制偏好歌单文本 / 导出 TXT",
        "lib_dl_txt": "⬇️ 导出偏好 TXT",
        "lib_tab_fav": "👍 偏好曲目",
        "lib_tab_con": "👎 对比排除",
        "lib_tab_skip": "✖ 已跳过",
        "lib_restore_btn": "恢复",
        "src_lastfm_hybrid": "🧭 Last.fm 场景图谱 + Deezer/iTunes 音频（免费 API Key）",
        "lastfm_key_label": "Last.fm API Key（仅当前会话使用 · 免费申请）",
        "lastfm_key_placeholder": "在此粘贴 Last.fm API Key...",
        "lastfm_key_help": "30秒免费申请: https://www.last.fm/api/account/create （也可在 Streamlit Secrets 配置 LASTFM_API_KEY 自动读取）",
        "lastfm_key_needed": "使用 Last.fm 场景图谱需填入免费 API Key（[点此 30 秒免费申请](https://www.last.fm/api/account/create)），或切换到上方的 **Deezer + iTunes 补全** 免密钥使用。",
        "lastfm_key_loaded": "✅ 已从服务器 Secrets / 环境变量自动加载 Last.fm API Key。",
        "lastfm_api_err": "Last.fm API Key 无效或触发速率限制，请检查密钥。",
        "audio_pref_label": "30秒试听音源优先级",
        "audio_pref_dz": "Deezer 优先 + iTunes 补全（速度更快）",
        "audio_pref_it": "iTunes 优先 + Deezer 补全（链接不过期 · 日系/独立覆盖全）",
        "lastfm_range_label": "知名度探索范围（Last.fm 听众数）",
        "help_lastfm_range": (
            "Last.fm 听众数通常为 Deezer 粉丝数的 3–5 倍：\n\n"
            "• **0–5K（超小众）：** 极少数地下与卧室独立乐队\n"
            "• **5K–100K（小众核心）：** 隐藏宝藏乐队最集中的区间\n"
            "• **100K–500K（独立中坚）：** 流派代表与经典乐队\n"
            "• **500K–3M（主流独立）：** 知名另类与大牌音乐人\n"
            "• **3M–∞（不设上限）：** 全量按纯音频波形匹配度挖掘"
        ),
        "lastfm_scale_guide": "💡 Last.fm 参考：**0–5K** 超小众 · **5K–100K** 小众宝藏(推荐) · **100K–500K** 独立中坚 · **500K–3M** 主流独立 · **3M+** 传奇名盘",
        "pure_waveform_note": "🎛️ **纯波形判定原则不变：** ListenBrainz、MusicBrainz、Deezer 与 iTunes 仅用于收集 30 秒试听样本，最终匹配分与排序 **100% 由音频波形物理（Engine A & B）** 决定。",
        "scan_count": "最多分析曲数",
        "start_online": "🚀 开始挖掘小众曲目",
        "need_seed": "请至少输入 1 个种子音乐人或关键词。",
        "local_folder": "要扫描的本地音乐文件夹路径（按 Enter 直接开始）",
        "local_shuffle": "在大文件夹中随机抽样",
        "start_local": "🚀 开始本地扫描",
        "folder_not_found": "找不到输入的文件夹路径。",
        "no_new_files": "没有可新扫描的音频文件（已评价或跳过的曲目会自动排除）。",
        "no_new_online": "排除已评价曲目后没有剩余新候选。可以换几个种子音乐人或稍微调高粉丝上限。",
        "results_header": "剩余挖掘候选",
        "all_reviewed": "这一批候选曲目已全部听完！点击上方按钮再来一轮挖掘吧。",
        "score_balance": "频段空间",
        "score_flow": "质感动态",
        "open_link": "官方页面 ↗",
        "load_local_audio": "▶ 加载本地音频",
        "show_bottom3": "区分度参考：匹配度最低的 3 首歌",
        "download_csv": "📥 导出剩余 CSV",
        "btn_refresh_previews": "🔄 刷新试听链接",
        "preview_expired_inline": "链接过期 · 点上方刷新",
        "preview_stale_warn": "⏰ 试听链接已超过 12 分钟。如无法播放，请点击 **🔄 刷新试听链接** 而不是刷新网页（保留当前列表与分数）。",
        "preview_refreshed_ok": "已刷新 {n} 首曲目的试听链接！",
        "auto_level_toggle": "🔊 试听音量自动均衡（-16 LUFS 标准）",
        "auto_level_help": "自动压低响度偏高曲目的试听音量，减少切歌时忽大忽小的问题。（受浏览器跨域限制，仅做衰减均衡）",
        # Tab 3
        "coach_intro": "上传你的原创 Demo 或测试混音，系统会对照你的偏好类型从 0 秒到结尾逐段诊断，并给出可直接落地的 DAW 混音建议。",
        "coach_source": "选择要诊断的音频",
        "coach_upload": "直接上传文件（拖放上传）",
        "coach_demo_folder": "从 demo/ 文件夹选择",
        "upload_label": "上传 WAV / FLAC / MP3 / M4A 文件",
        "demo_privacy_cloud": "🔒 **原创 Demo 隐私保护说明：** 上传的音频在分析完成后会立即从临时目录删除，绝不会保存在服务器、被开发者查看或用于 AI 训练。用于跳段试听的音频仅暂存于您独立的会话内存中，刷新或关闭标签页即自动销毁。（如需 100% 离线处理，可从 GitHub 下载到本地运行）",
        "demo_privacy_local": "🔒 **100% 本地处理：** 所有原创音频分析均仅在您的电脑本地完成，绝不会上传至任何外部服务器。",
        "demo_empty": "`demo/` 文件夹里还没有音频。请在上方切换到“直接上传文件”。",
        "coach_target": "对照的偏好类型",
        "auto_match": "自动匹配（最接近的偏好类型）",
        "analyze_btn": "🎚️ 开始声音精细诊断",
        "overall_match": "综合声音匹配度",
        "help_overall": "综合了频段空间平衡（60%）与时间动态质感（40%），自动排除前奏/尾奏的安静淡入淡出段落，只对正片公平打分。",
        "balance_score": "频段与空间平衡",
        "help_balance": "衡量 6 频段音量、声场宽度、打击感、动态留白及和声变化是否落在目标偏好的核心区间（25–75%）内。",
        "flow_score": "时间动态与质感",
        "help_flow": "由多时间尺度储层（5ms–2s）评估瞬态起音、律动主体与长混响拖尾是否符合目标偏好分布。",
        "matched_as": "对照基准",
        "timeline_title": "分段匹配度时间轴（0 秒 → 结尾）",
        "timeline_caption": "浅灰区域为前奏/尾奏淡入淡出段落，不计入平均分。",
        "weak_title": "最值得打磨的 3 个段落（点击直接跳听）",
        "jump_listen": "▶ 跳到这里试听",
        "eq_title": "6 频段音色平衡（目标甜点区 vs. 你的曲目）",
        "eq_caption": "深蓝带为目标偏好的核心范围（25–75%）。红线大幅偏离蓝带的位置可参考上方混音建议微调。",
        "tips_title": "可直接上手的混音与编曲建议",
        "arc_header": "📈 编曲推进与能量曲线",
        "arc_flow": "能量起伏 {db:.1f} dB · 前段 {e:.0f}% → 中段 {m:.0f}% → 后段 {l:.0f}%",
        "phase_header": "🔊 低频相位与单声道检测",
        "jump_phase": "▶ 跳到风险段试听",
        "tips_good": "各项核心声音指标都稳稳落在目标偏好区间内，整体平衡很棒！",
        "tech_expander": "🔧 查看专业详细参数（各指标偏离度与时间尺度贡献）",
        "bank_fast": "瞬态起音与打击 (5–25ms)",
        "bank_mid": "节奏主体与律动 (30–200ms)",
        "bank_slow": "混响拖尾与空间延续 (0.15–2s)",
    },
}

def t(key: str, lang: str) -> str:
    return I18N.get(lang, I18N["ko"]).get(key, I18N["en"].get(key, key))


# ==============================================================================
# Custom JS Audio Player (Uses st.iframe on Modern Streamlit -> Zero Warnings)
# ==============================================================================
def render_custom_audio_player(
    container,
    url: str,
    player_id: str,
    expired_msg: str = "Expired · Refresh above",
    volume: float = 1.0,
    gain_db: float = 0.0,
) -> None:
    url_js = json.dumps(url)
    pid_js = json.dumps(str(player_id))
    exp_js = json.dumps(expired_msg)
    vol_val = float(np.clip(volume, 0.05, 1.0))
    vol_js = f"{vol_val:.3f}"
    lvl_badge_html = (
        f'<span class="lvl" title="Auto-Level {gain_db:+.1f} dB (vol {int(round(vol_val * 100))}%)">{gain_db:+.1f}dB</span>'
        if gain_db <= -0.5 else ""
    )

    player_html = f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; user-select: none; -webkit-user-select: none; }}
  html, body {{
    width: 100%; height: 44px; overflow: hidden;
    background: transparent; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  }}
  .pill {{
    display: flex; align-items: center; gap: 8px;
    width: 100%; height: 42px; padding: 0 10px;
    background: #1e293b; border: 1px solid #334155; border-radius: 999px;
    color: #f8fafc;
  }}
  button {{
    border: none; background: transparent; color: #f8fafc; cursor: pointer;
    display: flex; align-items: center; justify-content: center;
    width: 28px; height: 28px; border-radius: 50%; flex-shrink: 0;
    transition: background 0.15s ease;
  }}
  button:hover {{ background: rgba(255,255,255,0.12); }}
  .play-btn {{ background: #3b82f6; width: 28px; height: 28px; }}
  .play-btn:hover {{ background: #2563eb; }}
  .time {{
    font-size: 11px; font-variant-numeric: tabular-nums;
    color: #cbd5e1; white-space: nowrap; flex-shrink: 0; min-width: 68px; text-align: center;
  }}
  .time.expired {{
    color: #fbbf24; font-weight: 600; font-size: 10.5px;
  }}
  .lvl {{
    font-size: 10px; font-variant-numeric: tabular-nums;
    color: #93c5fd; background: rgba(59,130,246,0.18);
    border: 1px solid rgba(96,165,250,0.35);
    border-radius: 999px; padding: 1px 6px;
    white-space: nowrap; flex-shrink: 0;
  }}
  .seek {{
    flex: 1; min-width: 40px; height: 5px; -webkit-appearance: none; appearance: none;
    background: #475569; border-radius: 4px; outline: none; cursor: pointer;
  }}
  .seek::-webkit-slider-thumb {{
    -webkit-appearance: none; appearance: none;
    width: 12px; height: 12px; border-radius: 50%;
    background: #60a5fa; border: 2px solid #f8fafc; cursor: pointer;
  }}
  .seek::-moz-range-thumb {{
    width: 12px; height: 12px; border-radius: 50%;
    background: #60a5fa; border: 2px solid #f8fafc; cursor: pointer;
  }}
  svg {{ width: 14px; height: 14px; fill: currentColor; pointer-events: none; }}
</style>
</head>
<body oncontextmenu="return false;">
  <div class="pill" id="pill">
    <button class="play-btn" id="playBtn" title="Play / Pause" aria-label="Play">
      <svg id="playIcon" viewBox="0 0 24 24"><path d="M8 5v14l11-7z"/></svg>
    </button>
    <span class="time" id="timeLbl">0:00 / 0:30</span>
    <input class="seek" id="seekBar" type="range" min="0" max="100" value="0" step="0.2">
    {lvl_badge_html}
    <button id="muteBtn" title="Mute" aria-label="Mute">
      <svg id="volIcon" viewBox="0 0 24 24"><path d="M3 9v6h4l5 5V4L7 9H3zm13.5 3c0-1.77-1.02-3.29-2.5-4.03v8.05c1.48-.73 2.5-2.25 2.5-4.02z"/></svg>
    </button>
  </div>
<script>
  document.addEventListener("contextmenu", function(e) {{ e.preventDefault(); }});
  const SRC = {url_js};
  const PID = {pid_js};
  const EXPIRED_MSG = {exp_js};
  const BASE_VOL = {vol_js};
  const audio = new Audio();
  audio.preload = "none";
  audio.volume = BASE_VOL;
  let loaded = false;

  const playBtn = document.getElementById("playBtn");
  const playIcon = document.getElementById("playIcon");
  const seekBar = document.getElementById("seekBar");
  const timeLbl = document.getElementById("timeLbl");
  const muteBtn = document.getElementById("muteBtn");
  const volIcon = document.getElementById("volIcon");

  const PLAY_SVG = '<path d="M8 5v14l11-7z"/>';
  const PAUSE_SVG = '<path d="M6 19h4V5H6v14zm8-14v14h4V5h-4z"/>';
  const VOL_SVG = '<path d="M3 9v6h4l5 5V4L7 9H3zm13.5 3c0-1.77-1.02-3.29-2.5-4.03v8.05c1.48-.73 2.5-2.25 2.5-4.02z"/>';
  const MUTE_SVG = '<path d="M16.5 12c0-1.77-1.02-3.29-2.5-4.03v2.21l2.45 2.45c.03-.2.05-.41.05-.63zm2.5 0c0 .94-.2 1.82-.54 2.64l1.51 1.51C20.63 14.91 21 13.5 21 12c0-4.28-2.99-7.86-7-8.77v2.06c2.89.86 5 3.54 5 6.71zM4.27 3L3 4.27 7.73 9H3v6h4l5 5v-6.73l4.25 4.25c-.67.52-1.42.93-2.25 1.18v2.06c1.38-.31 2.63-.95 3.69-1.81L19.73 21 21 19.73l-9-9L4.27 3zM12 4L9.91 6.09 12 8.18V4z"/>';

  let bc = null;
  try {{
    bc = new BroadcastChannel("echotaste_audio_sync");
    bc.onmessage = function(ev) {{
      if (ev.data && ev.data.playingId && ev.data.playingId !== PID && !audio.paused) {{
        audio.pause();
        playIcon.innerHTML = PLAY_SVG;
      }}
    }};
  }} catch (e) {{}}

  function fmt(sec) {{
    if (!isFinite(sec) || sec < 0) return "0:00";
    const s = Math.floor(sec);
    const m = Math.floor(s / 60);
    const r = s % 60;
    return m + ":" + (r < 10 ? "0" + r : r);
  }}

  function markExpired() {{
    playIcon.innerHTML = PLAY_SVG;
    timeLbl.textContent = EXPIRED_MSG;
    timeLbl.classList.add("expired");
    loaded = false;
  }}

  audio.addEventListener("error", function() {{
    if (loaded) markExpired();
  }});

  audio.addEventListener("playing", function() {{
    timeLbl.classList.remove("expired");
    playIcon.innerHTML = PAUSE_SVG;
  }});

  playBtn.addEventListener("click", function() {{
    timeLbl.classList.remove("expired");
    if (!loaded) {{
      audio.src = SRC;
      loaded = true;
    }}
    if (audio.paused) {{
      audio.volume = BASE_VOL;
      if (bc) bc.postMessage({{ playingId: PID }});
      audio.play().then(function() {{
        playIcon.innerHTML = PAUSE_SVG;
      }}).catch(function(err) {{
        if (err && err.name === "AbortError") {{
          playIcon.innerHTML = PLAY_SVG;
        }} else {{
          markExpired();
        }}
      }});
    }} else {{
      audio.pause();
      playIcon.innerHTML = PLAY_SVG;
    }}
  }});

  muteBtn.addEventListener("click", function() {{
    audio.muted = !audio.muted;
    volIcon.innerHTML = audio.muted ? MUTE_SVG : VOL_SVG;
  }});

  audio.addEventListener("timeupdate", function() {{
    const dur = isFinite(audio.duration) && audio.duration > 0 ? audio.duration : 30;
    seekBar.value = Math.min(100, (audio.currentTime / dur) * 100);
    timeLbl.textContent = fmt(audio.currentTime) + " / " + fmt(dur);
  }});

  audio.addEventListener("ended", function() {{
    playIcon.innerHTML = PLAY_SVG;
    seekBar.value = 0;
  }});

  seekBar.addEventListener("input", function() {{
    const dur = isFinite(audio.duration) && audio.duration > 0 ? audio.duration : 30;
    if (loaded) audio.currentTime = (parseFloat(seekBar.value) / 100) * dur;
  }});
</script>
</body>
</html>"""

    with container:
        if HAS_ST_IFRAME:
            try:
                st.iframe(player_html, height=46)
                return
            except Exception:
                pass
        components.html(player_html, height=46, scrolling=False)


# ==============================================================================
# Cached Reservoir & Library State Abstraction
# ==============================================================================
@st.cache_resource
def get_shared_tdrc() -> core.DualClockTDRC:
    return core.DualClockTDRC(d_in=14, n_nodes=24)


def get_mem_cache() -> Dict:
    return st.session_state.setdefault("track_mem_cache", {})


def get_uploaded_tracks() -> Dict[str, List[Dict]]:
    return st.session_state.setdefault("uploaded_tracks", {"refs": [], "contrast": []})


def remove_uploaded_track(role: str, track_id: str) -> None:
    up = get_uploaded_tracks()
    up[role] = [x for x in up.get(role, []) if str(x.get("id", "")) != str(track_id)]


def get_active_library() -> Dict[str, List[Dict]]:
    if IS_CLOUD:
        if "cloud_library" not in st.session_state:
            st.session_state["cloud_library"] = core.empty_library()
        return st.session_state["cloud_library"]
    return core.load_user_library(BASE_DIR)


def _sync_library_to_url(lib: Dict[str, List[Dict]]) -> None:
    if not IS_CLOUD or not hasattr(core, "encode_library_to_url_param"):
        return
    token, truncated = core.encode_library_to_url_param(lib)
    st.session_state["url_sync_truncated"] = truncated
    _set_query_param("p", token)


def maybe_restore_library_from_url(lang: str) -> None:
    if not IS_CLOUD or st.session_state.get("url_sync_initialized"):
        return
    st.session_state["url_sync_initialized"] = True
    token = _get_query_param("p")
    if not token or not hasattr(core, "decode_url_param_to_ids"):
        return
    cur = get_active_library()
    if any(cur.get(k) for k in ("online_refs", "online_contrast", "dismissed")):
        return
    buckets = core.decode_url_param_to_ids(token)
    total_ids = len(buckets["online_refs"]) + len(buckets["online_contrast"]) + len(buckets["dismissed"])
    if total_ids == 0:
        return
    prog_box = st.empty()
    bar = prog_box.progress(0.0, text="Restoring profile from URL...")

    def _cb(frac: float, msg: str) -> None:
        bar.progress(min(1.0, max(0.0, frac)), text=f"Restoring: {msg}")

    restored_lib, active_n = core.resolve_online_ids_to_library(buckets, progress_cb=_cb)
    prog_box.empty()
    st.session_state["cloud_library"] = restored_lib
    if active_n > 0:
        st.toast(t("url_restored_ok", lang).format(n=active_n))


def save_active_library(lib: Dict[str, List[Dict]]) -> None:
    if IS_CLOUD:
        st.session_state["cloud_library"] = lib
        _sync_library_to_url(lib)
    else:
        core.save_user_library(BASE_DIR, lib)


def _auto_refresh_disc_if_stale(results: List[Dict]) -> None:
    if not results or not hasattr(core, "refresh_deezer_previews"):
        return
    if not any(r.get("mode") == "online" for r in results):
        return
    fetched_at = float(st.session_state.get("disc_fetched_at", 0.0))
    if fetched_at > 0 and (time.time() - fetched_at) >= PREVIEW_TTL_SEC:
        core.refresh_deezer_previews(results, max_items=15)
        st.session_state["disc_fetched_at"] = time.time()


def add_to_active_library(bucket: str, item: Dict) -> bool:
    lib = get_active_library()
    changed = core.add_item_to_library_dict(lib, bucket, item)
    save_active_library(lib)
    return changed


def remove_from_active_library(bucket: str, key_val: str) -> None:
    lib = get_active_library()
    core.remove_item_from_library_dict(lib, bucket, key_val)
    save_active_library(lib)


def get_or_load_engine(force_reload: bool = False, fast_refit: bool = False) -> core.EchoTasteEngine:
    if force_reload or "engine" not in st.session_state:
        prev_eng = st.session_state.get("engine")
        prev_c = getattr(prev_eng, "best_C", None) if (fast_refit and prev_eng is not None) else None
        prev_c_taste = getattr(prev_eng, "best_C_taste", None) if (fast_refit and prev_eng is not None) else None
        prev_c_a = getattr(prev_eng, "best_C_A", None) if (fast_refit and prev_eng is not None) else None
        prev_rbf_a = getattr(prev_eng, "best_rbf_A", None) if (fast_refit and prev_eng is not None) else None
        prev_rbf_b = getattr(prev_eng, "best_rbf_B", None) if (fast_refit and prev_eng is not None) else None
        prev_w_rbf_a = getattr(prev_eng, "taste_rbf_weight_A", None) if (fast_refit and prev_eng is not None) else None
        prev_w_rbf_b = getattr(prev_eng, "taste_rbf_weight_B", None) if (fast_refit and prev_eng is not None) else None

        engine = core.EchoTasteEngine(tdrc=get_shared_tdrc())
        prog_placeholder = st.empty()
        bar = prog_placeholder.progress(0.0, text="Updating your sound profile...")

        def _cb(frac: float, msg: str) -> None:
            bar.progress(min(1.0, max(0.0, frac)), text=f"Loading: {msg}")

        fit_params = inspect.signature(engine.fit_from_workspace).parameters
        fit_kwargs: Dict[str, Any] = {
            "library_override": get_active_library(),
            "include_local_folders": not IS_CLOUD,
            "progress_cb": _cb,
        }
        if "mem_cache" in fit_params:
            fit_kwargs["mem_cache"] = get_mem_cache()
        if "fast_refit" in fit_params:
            fit_kwargs["fast_refit"] = fast_refit
        if "prev_best_C" in fit_params:
            fit_kwargs["prev_best_C"] = prev_c
        if "prev_best_C_taste" in fit_params:
            fit_kwargs["prev_best_C_taste"] = prev_c_taste
        if "prev_best_C_A" in fit_params:
            fit_kwargs["prev_best_C_A"] = prev_c_a
        if "prev_rbf_A" in fit_params:
            fit_kwargs["prev_rbf_A"] = prev_rbf_a
        if "prev_rbf_B" in fit_params:
            fit_kwargs["prev_rbf_B"] = prev_rbf_b
        if "prev_w_rbf_A" in fit_params:
            fit_kwargs["prev_w_rbf_A"] = prev_w_rbf_a
        if "prev_w_rbf_B" in fit_params:
            fit_kwargs["prev_w_rbf_B"] = prev_w_rbf_b
        if "uploaded_tracks" in fit_params:
            fit_kwargs["uploaded_tracks"] = get_uploaded_tracks()
        engine.fit_from_workspace(BASE_DIR, **fit_kwargs)
        prog_placeholder.empty()
        st.session_state["engine"] = engine
    return st.session_state["engine"]


def push_undo_snapshot() -> None:
    st.session_state["undo_snapshot"] = {
        "library": core.clone_library(get_active_library()),
        "disc_results": [dict(x) for x in st.session_state.get("disc_results", [])],
    }


def apply_undo(lang: str) -> None:
    snap = st.session_state.pop("undo_snapshot", None)
    if snap is None:
        return
    save_active_library(snap["library"])
    st.session_state["disc_results"] = snap["disc_results"]
    get_or_load_engine(force_reload=True, fast_refit=True)
    st.toast(t("undone_msg", lang))


def remove_from_discovery_queue(track_id: str) -> None:
    cur = st.session_state.get("disc_results", [])
    st.session_state["disc_results"] = [r for r in cur if str(r.get("id", "")) != str(track_id)]


# ==============================================================================
# Chart Builders (Theme-Adaptive Plotly + Distinct PCA Axes + Crisp Dark/Light Contrast)
# ==============================================================================
PALETTE = ["#3b82f6", "#a855f7", "#10b981", "#f97316"]


def _configure_cjk_matplotlib() -> None:
    plt.rcParams["font.sans-serif"] = [
        "Malgun Gothic", "Microsoft YaHei", "PingFang SC", "Yu Gothic", "Meiryo",
        "AppleGothic", "Hiragino Sans", "Noto Sans CJK KR", "Noto Sans CJK SC", "DejaVu Sans",
    ]
    plt.rcParams["axes.unicode_minus"] = False


def render_taste_map(engine: core.EchoTasteEngine, lang: str, overlay_demo: Optional[Dict] = None, show_labels: bool = True) -> None:
    if len(engine.ref_tracks) < 3:
        return

    x_title = _pick_lang(engine.pca_axis_meta[0]["labels"], lang) if len(engine.pca_axis_meta) >= 1 else "Axis 1"
    y_title = _pick_lang(engine.pca_axis_meta[1]["labels"], lang) if len(engine.pca_axis_meta) >= 2 else "Axis 2"

    if HAS_PLOTLY:
        fig = go.Figure()
        for arch in engine.archetypes:
            c = PALETTE[(arch["id"] - 1) % len(PALETTE)]
            idxs = arch["member_indices"]
            pts = engine.ref_track_pca_coords[idxs]
            names = [engine.ref_tracks[i]["name"] for i in idxs]
            # Alternate text position to cut label collisions cleanly
            text_positions = ["top center" if k % 2 == 0 else "bottom center" for k in range(len(idxs))]
            hover = [
                f"<b>{engine.ref_tracks[i]['name']}</b><br>"
                f"Type {arch['id']}: {_pick_lang(arch['names'], lang)}<br>"
                f"{t('axis_texture', lang)}: {engine.ref_tracks[i]['dna']['Texture']} | "
                f"{t('axis_space', lang)}: {engine.ref_tracks[i]['dna']['Space']}<br>"
                f"{t('axis_rhythm', lang)}: {engine.ref_tracks[i]['dna']['Rhythm']} | "
                f"{t('axis_tone', lang)}: {engine.ref_tracks[i]['dna']['Tone']}<br>"
                f"Tempo: {_fmt_bpm(engine.ref_tracks[i]['est_bpm'], engine.ref_tracks[i].get('pulse_clarity'), lang)}"
                for i in idxs
            ]
            trace_kw: Dict[str, Any] = dict(
                x=pts[:, 0], y=pts[:, 1],
                mode="markers+text" if show_labels else "markers",
                marker=dict(size=11 if show_labels else 12, color=c, line=dict(width=1.2, color="white")),
                name=f"Type {arch['id']}: {_pick_lang(arch['names'], lang)} ({arch['count']})",
                hovertext=hover,
                hoverinfo="text",
            )
            if show_labels:
                trace_kw["text"] = [n[:16] for n in names]
                trace_kw["textposition"] = text_positions
                trace_kw["textfont"] = dict(size=10)
            fig.add_trace(go.Scatter(**trace_kw))

        if overlay_demo is not None:
            px, py = overlay_demo["pca_coord"]
            fig.add_trace(go.Scatter(
                x=[px], y=[py],
                mode="markers+text",
                text=[overlay_demo.get("title", "Demo")[:18]],
                textposition="bottom center",
                marker=dict(size=18, symbol="star", color="#ef4444", line=dict(width=1.2, color="white")),
                name="Target Track",
            ))

        fig.update_layout(
            height=500,
            margin=dict(l=24, r=24, t=56, b=24),
            xaxis=dict(title=dict(text=x_title, font=dict(size=12)), automargin=True),
            yaxis=dict(title=dict(text=y_title, font=dict(size=12)), automargin=True),
            legend=dict(orientation="h", yanchor="bottom", y=1.03, xanchor="left", x=0),
        )
        st.plotly_chart(fig, **PLOTLY_STRETCH)
    else:
        _configure_cjk_matplotlib()
        fig, ax = plt.subplots(figsize=(8.5, 4.8), dpi=120)
        for arch in engine.archetypes:
            c = PALETTE[(arch["id"] - 1) % len(PALETTE)]
            idxs = arch["member_indices"]
            pts = engine.ref_track_pca_coords[idxs]
            ax.scatter(pts[:, 0], pts[:, 1], s=70, color=c, label=f"Type {arch['id']}: {_pick_lang(arch['names'], lang)}")
            if show_labels:
                for i in idxs:
                    ax.annotate(engine.ref_tracks[i]["name"][:14], (engine.ref_track_pca_coords[i, 0], engine.ref_track_pca_coords[i, 1]), fontsize=8)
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
                fig.add_vrect(x0=max(0, float(tv) - half_hop), x1=float(tv) + half_hop, fillcolor="#94a3b8", opacity=0.25, line_width=0)

        fig.add_trace(go.Scatter(
            x=times, y=rms_scaled, fill="tozeroy", mode="none",
            fillcolor="rgba(148,163,184,0.22)", name="Energy", hoverinfo="skip",
        ))
        fig.add_trace(go.Scatter(
            x=times, y=s_a, mode="lines", line=dict(color="#3b82f6", dash="dash", width=1.7),
            name=t("balance_score", lang), customdata=time_labels,
            hovertemplate="%{customdata} | %{y:.1f}<extra></extra>",
        ))
        fig.add_trace(go.Scatter(
            x=times, y=s_b, mode="lines", line=dict(color="#c084fc", dash="dot", width=1.9),
            name=t("flow_score", lang), customdata=time_labels,
            hovertemplate="%{customdata} | %{y:.1f}<extra></extra>",
        ))
        # High-contrast amber/gold line visible on both Dark and Light backgrounds
        fig.add_trace(go.Scatter(
            x=times, y=s_tot, mode="lines", line=dict(color="#f59e0b", width=3.0),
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
                marker=dict(size=11, color="#ef4444", line=dict(width=1.2, color="white")),
                name="Focus Spots", hovertext=whov, hoverinfo="text",
            ))

        fig.update_layout(
            height=360,
            yaxis=dict(range=[0, 105], title="Match (0-100)", automargin=True),
            xaxis=dict(title="Time (sec)", automargin=True),
            margin=dict(l=20, r=20, t=44, b=20),
            legend=dict(orientation="h", yanchor="bottom", y=1.03, xanchor="left", x=0),
        )
        st.plotly_chart(fig, **PLOTLY_STRETCH)
    else:
        _configure_cjk_matplotlib()
        fig, ax = plt.subplots(figsize=(10, 3.6), dpi=120)
        ax.fill_between(times, 0, rms_scaled, color="#cbd5e1", alpha=0.4)
        ax.plot(times, s_a, "--", color="#2563eb", label=t("balance_score", lang))
        ax.plot(times, s_b, ":", color="#9333ea", label=t("flow_score", lang))
        ax.plot(times, s_tot, "-", color="#d97706", lw=2.2, label=t("overall_match", lang))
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
            fillcolor="rgba(147,197,253,0.20)", name="10–90% Range", hoverinfo="skip",
        ))
        fig.add_trace(go.Scatter(x=x, y=eq["p75"], mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip"))
        fig.add_trace(go.Scatter(
            x=x, y=eq["p25"], mode="lines", line=dict(width=0), fill="tonexty",
            fillcolor="rgba(59,130,246,0.34)", name="Sweet Spot (25–75%)", hoverinfo="skip",
        ))
        fig.add_trace(go.Scatter(
            x=x, y=eq["med"], mode="lines", line=dict(color="#60a5fa", dash="dash", width=1.8),
            name="Target Center",
        ))
        fig.add_trace(go.Scatter(
            x=x, y=eq["demo"], mode="lines+markers", line=dict(color="#ef4444", width=2.8),
            marker=dict(size=8), name="Your Track",
        ))
        fig.update_layout(
            height=350,
            xaxis=dict(automargin=True),
            yaxis=dict(title="Relative Level (dB)", automargin=True),
            margin=dict(l=20, r=20, t=44, b=20),
            legend=dict(orientation="h", yanchor="bottom", y=1.03, xanchor="left", x=0),
        )
        st.plotly_chart(fig, **PLOTLY_STRETCH)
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
            "Language / 언어 / 言語 / 语言",
            options=["ko", "en", "ja", "zh"],
            format_func=lambda x: {"ko": "한국어", "en": "English", "ja": "日本語", "zh": "中文 (简体)"}[x],
            index=0,
        )
        st.caption(t("page_sub", lang))
        if IS_CLOUD:
            st.caption(t("cloud_badge", lang))
        if getattr(core, "CORE_VERSION", "old") not in ("4.5", "4.6", "4.7"):
            st.warning("⚠️ `echotaste_core.py` is outdated. Please upload the matching v4.7 `echotaste_core.py` too.")
        st.divider()

        if st.button(t("refresh_btn", lang), **BTN_STRETCH):
            get_or_load_engine(force_reload=True, fast_refit=False)
            st.rerun()

    maybe_restore_library_from_url(lang)
    engine = get_or_load_engine(force_reload=False, fast_refit=False)

    with st.sidebar:
        st.subheader(t("lib_status", lang))
        c1, c2 = st.columns(2)
        c1.metric(t("fav_songs", lang), len(engine.ref_tracks), help=t("help_fav", lang))
        c2.metric(t("con_songs", lang), len(engine.contrast_tracks), help=t("help_con", lang))
        c3, c4 = st.columns(2)
        c3.metric(t("vibe_types", lang), len(engine.archetypes), help=t("help_vibes", lang))
        def_auc = getattr(engine, "defect_auc", engine.loto_auc)
        a_auc = getattr(engine, "A_taste_track_auc", None)
        b_auc = getattr(engine, "taste_track_auc", None)
        fused_auc = getattr(engine, "fused_taste_track_auc", None)
        primary_taste = fused_auc if fused_auc is not None else b_auc
        if getattr(engine, "has_taste_head", False) and primary_taste is not None:
            auc_txt = f"{primary_taste * 100:.0f}%"
        elif def_auc is not None:
            auc_txt = f"{def_auc * 100:.0f}%"
        else:
            auc_txt = "—"
        c4.metric(t("model_fit", lang), auc_txt, help=t("help_fit", lang))
        if engine.is_fitted:
            def_s = f"{def_auc * 100:.0f}%" if def_auc is not None else "—"
            if getattr(engine, "has_taste_head", False) and primary_taste is not None:
                a_s = f"{a_auc * 100:.0f}%" if a_auc is not None else "—"
                b_s = f"{b_auc * 100:.0f}%" if b_auc is not None else "—"
                h_mode = getattr(engine, "taste_head_mode", "linear")
                mode_tag = " · RBF" if h_mode == "rbf" else (" · Lin+RBF" if h_mode == "hybrid" else "")
                st.caption(
                    t("dual_head_active", lang).format(
                        fused=f"{primary_taste * 100:.0f}%", a_auc=a_s, b_auc=b_s, defect=def_s
                    ) + mode_tag
                )
            elif def_auc is not None:
                st.caption(t("dual_head_warmup", lang).format(defect=def_s))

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
                **DL_STRETCH,
            )
            up_json = st.file_uploader(t("backup_ul", lang), type=["json"], key="profile_upload")
            replace_mode = st.checkbox(t("backup_replace", lang), value=False)
            if up_json is not None and st.button(t("backup_apply", lang), **BTN_STRETCH):
                try:
                    merged, added_n = core.merge_imported_profile(
                        cur_lib, up_json.getvalue().decode("utf-8"), replace=replace_mode
                    )
                    save_active_library(merged)
                    st.toast(t("backup_ok", lang).format(n=added_n))
                    get_or_load_engine(force_reload=True, fast_refit=False)
                    st.rerun()
                except Exception:
                    st.error(t("backup_err", lang))
            if IS_CLOUD and st.session_state.get("url_sync_truncated"):
                st.caption(t("url_sync_trunc_note", lang))
            st.divider()
            confirm_reset = st.checkbox(t("reset_confirm_chk", lang), value=False, key="chk_confirm_reset_profile")
            if confirm_reset and st.button(t("reset_btn", lang), type="primary", key="btn_reset_profile", **BTN_STRETCH):
                save_active_library(core.empty_library())
                st.session_state["uploaded_tracks"] = {"refs": [], "contrast": []}
                st.session_state.pop("disc_results", None)
                st.session_state.pop("undo_snapshot", None)
                st.session_state.pop("online_search_results", None)
                st.toast(t("reset_ok", lang))
                get_or_load_engine(force_reload=True, fast_refit=False)
                st.rerun()

        st.divider()
        st.info(t("sidebar_tip", lang))
        st.caption(t("deezer_attr", lang))

    tab1, tab2, tab3, tab4 = st.tabs([
        t("tab_dna", lang),
        t("tab_discover", lang),
        t("tab_coach", lang),
        t("tab_library", lang),
    ])

    # ==========================================================================
    # TAB 1: My Sound DNA, Starter Presets & Enter-to-Search
    # ==========================================================================
    with tab1:
        # Show welcome guide ABOVE presets & search when empty so directional copy ("아래/below/下の") matches 100%
        if not engine.is_fitted:
            st.warning(f"### {t('empty_title', lang)}\n{t('empty_desc', lang)}")

        with st.expander(t("preset_header", lang), expanded=not engine.is_fitted):
            p1, p2, p3 = st.columns(3)
            preset_buttons = [
                (p1, "shoegaze", t("preset_shoegaze", lang)),
                (p2, "idm", t("preset_idm", lang)),
                (p3, "indie", t("preset_indie", lang)),
            ]
            for pcol, pkey, plbl in preset_buttons:
                if pcol.button(plbl, key=f"preset_{pkey}", **BTN_STRETCH):
                    with st.spinner("Loading starter tracks..."):
                        items = core.resolve_starter_preset(pkey)
                        added_cnt = 0
                        for it in items:
                            if add_to_active_library("online_refs", it):
                                added_cnt += 1
                    st.toast(t("preset_done", lang).format(n=added_cnt))
                    get_or_load_engine(force_reload=True, fast_refit=False)
                    st.rerun()

        with st.expander(t("add_online_header", lang), expanded=True):
            # st.form allows pressing Enter immediately inside text_input to search!
            with st.form("tab1_search_form", border=False):
                scol1, scol_src, scol2 = st.columns([3.3, 1.35, 0.95])
                q = scol1.text_input("search_q", placeholder=t("search_placeholder", lang), label_visibility="collapsed")
                search_src = scol_src.selectbox(
                    "search_src",
                    options=["hybrid", "deezer", "itunes"],
                    format_func=lambda s: {
                        "hybrid": t("search_src_hybrid", lang),
                        "deezer": t("search_src_deezer", lang),
                        "itunes": t("search_src_itunes", lang),
                    }[s],
                    label_visibility="collapsed",
                )
                submitted = scol2.form_submit_button(t("search_btn", lang), **SUBMIT_STRETCH)
            if submitted and q.strip():
                with st.spinner("Searching..."):
                    if hasattr(core, "search_online_tracks"):
                        st.session_state["online_search_results"] = core.search_online_tracks(
                            q.strip(), limit=10, source=search_src
                        )
                    else:
                        st.session_state["online_search_results"] = core.search_deezer_tracks(q.strip(), limit=8)
                    st.session_state["search_fetched_at"] = time.time()

            search_res = st.session_state.get("online_search_results", [])
            has_dz_search = any(str(x.get("id", "")).isdigit() for x in search_res)
            search_age = time.time() - float(st.session_state.get("search_fetched_at", time.time()))
            if has_dz_search and search_age >= PREVIEW_TTL_SEC and hasattr(core, "refresh_deezer_previews"):
                if st.button(t("btn_refresh_previews", lang), key="refresh_search_previews"):
                    with st.spinner("Refreshing preview links..."):
                        n_sr = core.refresh_deezer_previews(search_res, max_items=len(search_res))
                        st.session_state["search_fetched_at"] = time.time()
                    st.toast(t("preview_refreshed_ok", lang).format(n=n_sr))
                    st.rerun()

            ref_ids_now = {str(tr["id"]) for tr in engine.ref_tracks if tr["source"] == "online"}
            con_ids_now = {str(tr["id"]) for tr in engine.contrast_tracks if tr["source"] == "online"}

            for item in search_res:
                r1, r2, r3, r4 = st.columns([2.9, 2.5, 1.0, 1.0])
                status_tag = ""
                if item["id"] in ref_ids_now:
                    status_tag = f"  `{t('badge_liked', lang)}`"
                elif item["id"] in con_ids_now:
                    status_tag = f"  `{t('badge_contrast', lang)}`"
                prov_lbl = "iTunes" if core.is_itunes_track_id(item.get("id", "")) else "Deezer"
                yt_url = core.youtube_search_url(item.get("artist", ""), item.get("title", "")) if hasattr(core, "youtube_search_url") else ""
                yt_md = f" &nbsp; [{t('yt_listen', lang)}]({yt_url})" if yt_url else ""
                r1.markdown(f"**{item['artist']}** — {item['title']}  `{prov_lbl}`{status_tag}{yt_md}")
                if item.get("preview"):
                    render_custom_audio_player(
                        r2, item["preview"], f"search_{item['id']}",
                        expired_msg=t("preview_expired_inline", lang),
                    )
                if r3.button(t("btn_like", lang), key=f"s_like_{item['id']}", **BTN_STRETCH):
                    cur_lib_chk = get_active_library()
                    if any(str(x.get("id", "")) == str(item["id"]) for x in cur_lib_chk.get("online_refs", [])):
                        st.toast(t("already_added", lang))
                    else:
                        with st.spinner(f"Analyzing: {item['artist']} - {item['title']}..."):
                            d_chk, _, _ = core.load_or_compute_preview_track(
                                str(item["id"]), item.get("preview", ""), CACHE_DIR, engine.tdrc,
                                make_hard_negs=True, mem_cache=get_mem_cache(),
                            )
                        if d_chk is None:
                            st.toast(t("add_decode_fail", lang))
                        elif add_to_active_library("online_refs", item):
                            st.session_state["online_search_results"] = [x for x in search_res if x["id"] != item["id"]]
                            st.toast(t("added_like", lang))
                            get_or_load_engine(force_reload=True, fast_refit=True)
                            st.rerun()
                        else:
                            st.toast(t("already_added", lang))
                if r4.button(t("btn_contrast", lang), key=f"s_con_{item['id']}", **BTN_STRETCH):
                    cur_lib_chk = get_active_library()
                    if any(str(x.get("id", "")) == str(item["id"]) for x in cur_lib_chk.get("online_contrast", [])):
                        st.toast(t("already_added", lang))
                    else:
                        with st.spinner(f"Analyzing: {item['artist']} - {item['title']}..."):
                            d_chk, _, _ = core.load_or_compute_preview_track(
                                str(item["id"]), item.get("preview", ""), CACHE_DIR, engine.tdrc,
                                make_hard_negs=False, mem_cache=get_mem_cache(),
                            )
                        if d_chk is None:
                            st.toast(t("add_decode_fail", lang))
                        elif add_to_active_library("online_contrast", item):
                            st.session_state["online_search_results"] = [x for x in search_res if x["id"] != item["id"]]
                            st.toast(t("added_con", lang))
                            get_or_load_engine(force_reload=True, fast_refit=True)
                            st.rerun()
                        else:
                            st.toast(t("already_added", lang))

        with st.expander(t("upload_ref_header", lang), expanded=False):
            st.caption(t("upload_ref_desc", lang))
            up_files = st.file_uploader(
                t("upload_label", lang),
                type=["wav", "flac", "mp3", "m4a", "ogg"],
                accept_multiple_files=True,
                key="tab1_ref_uploader",
            )
            uc1, uc2 = st.columns([2.2, 1.5])
            up_role = uc1.radio(
                t("upload_ref_role", lang),
                options=["refs", "contrast"],
                format_func=lambda r: t("lib_tab_fav", lang) if r == "refs" else t("lib_tab_con", lang),
                horizontal=True,
                key="tab1_ref_upload_role",
            )
            if up_files and uc2.button(t("upload_ref_btn", lang), type="primary", key="tab1_ref_upload_btn", **BTN_STRETCH):
                up_store = get_uploaded_tracks()
                added_up = 0
                failed_up = 0
                prog_up = st.progress(0.0)
                for idx_u, uf in enumerate(up_files, 1):
                    prog_up.progress(idx_u / len(up_files), text=f"Analyzing: {uf.name}")
                    raw_b = uf.getvalue()
                    data_u, hn_u, art_u, tit_u = core.analyze_uploaded_bytes(
                        raw_b, uf.name, engine.tdrc, make_hard_negs=(up_role == "refs")
                    )
                    if data_u is None:
                        failed_up += 1
                        continue
                    uid = f"up_{int(time.time() * 1000)}_{idx_u}"
                    disp_name = f"{art_u} - {tit_u}" if art_u else tit_u
                    up_store[up_role].append({
                        "id": uid,
                        "name": disp_name,
                        "artist": art_u,
                        "title": tit_u,
                        "data": data_u,
                        "hard_neg_B": hn_u,
                    })
                    added_up += 1
                prog_up.empty()
                if failed_up > 0:
                    st.warning(t("upload_ref_err", lang))
                if added_up > 0:
                    st.toast(t("upload_ref_ok", lang).format(n=added_up))
                    get_or_load_engine(force_reload=True, fast_refit=False)
                    st.rerun()

        if engine.is_fitted:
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
            n_arch = len(engine.archetypes)
            cols_per_row = 2 if n_arch == 4 else max(1, n_arch)
            for row_start in range(0, n_arch, cols_per_row):
                row_items = engine.archetypes[row_start:row_start + cols_per_row]
                cols = st.columns(cols_per_row)
                for col, arch in zip(cols, row_items):
                    ad = arch["dna"]
                    with col.container(border=True):
                        st.markdown(f"#### Type {arch['id']} · {_pick_lang(arch['names'], lang)}")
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
                    st.markdown(f"- {_pick_lang(ax_m['details'], lang)}")
            toggle_fn = getattr(st, "toggle", st.checkbox)
            show_map_labels = toggle_fn(t("map_show_labels", lang), value=True, key="map_show_labels_toggle")
            render_taste_map(engine, lang, show_labels=show_map_labels)

            st.info(t("lib_manage_hint", lang))

    # ==========================================================================
    # TAB 2: Discover Hidden Gems (Enter-to-Run + Strict Dedup + Fast Live Re-Rank)
    # ==========================================================================
    with tab2:
        st.caption(t("disc_intro", lang))
        if not engine.is_fitted:
            st.warning(t("disc_need_ref", lang))
        else:
            vibe_options = [None] + [a["id"] for a in engine.archetypes]
            vibe_fmt = lambda vid: (
                t("all_vibes", lang) if vid is None
                else f"Type {vid}: {next(_pick_lang(a['names'], lang) for a in engine.archetypes if a['id'] == vid)}"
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
            active_lib_now = get_active_library()
            eval_ids, eval_fps = core.collect_evaluated_sets(active_lib_now, engine)
            seen_artists = (
                core.collect_seen_artists(active_lib_now, engine)
                if hasattr(core, "collect_seen_artists") else set()
            )

            if disc_mode == "online":
                disc_source = st.radio(
                    t("disc_source_label", lang),
                    options=["deezer_itunes", "listenbrainz_hybrid"],
                    format_func=lambda s: t("src_deezer_itunes", lang) if s == "deezer_itunes" else t("src_listenbrainz_hybrid", lang),
                    horizontal=True,
                )

                audio_pref = "deezer_itunes"
                if disc_source == "listenbrainz_hybrid":
                    audio_pref = st.selectbox(
                        t("audio_pref_label", lang),
                        options=["deezer_itunes", "itunes_deezer"],
                        format_func=lambda p: t("audio_pref_dz", lang) if p == "deezer_itunes" else t("audio_pref_it", lang),
                    )
                st.caption(t("pure_waveform_note", lang))

                st_c1, st_c2 = st.columns([3.4, 1.3])
                sub_strategy = st_c1.radio(
                    t("online_sub", lang),
                    options=["artists", "keywords"],
                    format_func=lambda s: t("online_artist", lang) if s == "artists" else t("online_kw", lang),
                    horizontal=True,
                )

                # Track seed scope so switching target_vibe or library size refreshes defaults,
                # while clicking 🎲 Shuffle Seeds swaps to fresh random artists cleanly.
                seed_scope = (target_arch_id, len(engine.ref_tracks))
                if st.session_state.get("disc_seed_scope") != seed_scope:
                    st.session_state["disc_seed_scope"] = seed_scope
                    st.session_state["disc_seed_list"] = engine.suggest_seed_artists(
                        target_archetype_id=target_arch_id, max_artists=4
                    )
                    st.session_state["disc_seed_ver"] = int(st.session_state.get("disc_seed_ver", 0)) + 1

                if sub_strategy == "artists":
                    if st_c2.button(
                        t("btn_shuffle_seeds", lang),
                        help=t("help_shuffle_seeds", lang),
                        key="btn_shuffle_seeds",
                        **BTN_STRETCH,
                    ):
                        prev_seeds = set(st.session_state.get("disc_seed_list", []))
                        suggest_params = inspect.signature(engine.suggest_seed_artists).parameters
                        if "randomize" in suggest_params:
                            fresh_seeds = engine.suggest_seed_artists(
                                target_archetype_id=target_arch_id,
                                max_artists=4,
                                randomize=True,
                                exclude_artists=prev_seeds,
                            )
                        else:
                            fresh_seeds = engine.suggest_seed_artists(
                                target_archetype_id=target_arch_id, max_artists=4
                            )
                        st.session_state["disc_seed_list"] = fresh_seeds
                        st.session_state["disc_seed_ver"] = int(st.session_state.get("disc_seed_ver", 0)) + 1
                        st.toast(t("seeds_shuffled_ok", lang))
                        st.rerun()

                with st.form("online_disc_form", border=False):
                    r1_c1, r1_c2 = st.columns([3.3, 1.3])
                    if sub_strategy == "artists":
                        default_seeds = ", ".join(st.session_state.get("disc_seed_list", []))
                        seed_ver = int(st.session_state.get("disc_seed_ver", 0))
                        seeds_raw = r1_c1.text_input(
                            t("seed_input", lang),
                            value=default_seeds,
                            placeholder=t("seed_placeholder", lang),
                            key=f"seed_input_{target_arch_id}_{len(engine.ref_tracks)}_{seed_ver}",
                        )
                    else:
                        kw_raw = r1_c1.text_input(t("kw_input", lang), value="shoegaze, dream pop, ethereal wave")

                    max_per_artist = r1_c2.slider(
                        t("per_artist_label", lang),
                        min_value=1, max_value=3, value=2, step=1,
                        help=t("help_per_artist", lang),
                    )

                    if disc_source == "listenbrainz_hybrid":
                        r2_c1, r2_c2 = st.columns([3.3, 1.3])
                        fan_range = r2_c1.select_slider(
                            t("lb_range_label", lang),
                            options=LISTENBRAINZ_STOPS,
                            value=(100, 50_000),
                            format_func=lambda v: _fmt_fan_stop(v, lang),
                            help=t("help_lb_range", lang),
                        )
                        max_n = r2_c2.slider(t("scan_count", lang), min_value=8, max_value=50, value=16, step=2)
                        st.caption(t("lb_scale_guide", lang))
                    elif sub_strategy == "artists":
                        r2_c1, r2_c2 = st.columns([3.3, 1.3])
                        fan_range = r2_c1.select_slider(
                            t("fan_range_label", lang),
                            options=FAN_STOPS,
                            value=(300, 100_000),
                            format_func=lambda v: _fmt_fan_stop(v, lang),
                            help=t("help_fan_range", lang),
                        )
                        max_n = r2_c2.slider(t("scan_count", lang), min_value=8, max_value=50, value=16, step=2)
                        st.caption(t("fan_scale_guide", lang))
                    else:
                        fan_range = (300, 100_000)
                        max_n = st.slider(t("scan_count", lang), min_value=8, max_value=50, value=16, step=2)

                    r3_c1, r3_c2, r3_c3 = st.columns([1.6, 1.6, 1.4])
                    randomize_opt = r3_c1.checkbox(
                        t("disc_randomize", lang), value=True, help=t("help_disc_randomize", lang)
                    )
                    prefer_new_opt = r3_c2.checkbox(
                        t("disc_prefer_new", lang), value=True, help=t("help_disc_prefer_new", lang)
                    )
                    run_online_btn = r3_c3.form_submit_button(
                        t("start_online", lang), type="primary", **SUBMIT_STRETCH
                    )

                if run_online_btn:
                    lfm_err = ""
                    if disc_source == "listenbrainz_hybrid":
                        min_l = int(fan_range[0]) if fan_range[0] is not None else 0
                        max_l = int(fan_range[1]) if fan_range[1] is not None else None
                        if sub_strategy == "artists":
                            seeds = [s.strip() for s in seeds_raw.split(",") if s.strip()]
                            if not seeds:
                                st.warning(t("need_seed", lang))
                                cands = []
                            else:
                                status_box = st.empty()
                                cands = core.gather_by_listenbrainz_similar(
                                    seeds,
                                    min_listeners=min_l,
                                    max_listeners=max_l,
                                    max_candidates=max_n,
                                    max_per_artist=max_per_artist,
                                    randomize=randomize_opt,
                                    prefer_new_artists=prefer_new_opt,
                                    prefer_audio=audio_pref,
                                    seen_artists=seen_artists,
                                    exclude_ids=eval_ids,
                                    exclude_fps=eval_fps,
                                    status_cb=lambda m: status_box.info(m),
                                )
                                status_box.empty()
                        else:
                            kws = [k.strip() for k in kw_raw.split(",") if k.strip()]
                            if not kws:
                                st.warning(t("need_seed", lang))
                                cands = []
                            else:
                                status_box = st.empty()
                                cands = core.gather_by_listenbrainz_tags(
                                    kws,
                                    min_listeners=min_l,
                                    max_listeners=max_l,
                                    max_candidates=max_n,
                                    max_per_artist=max_per_artist,
                                    randomize=randomize_opt,
                                    prefer_new_artists=prefer_new_opt,
                                    prefer_audio=audio_pref,
                                    seen_artists=seen_artists,
                                    exclude_ids=eval_ids,
                                    exclude_fps=eval_fps,
                                    status_cb=lambda m: status_box.info(m),
                                )
                                status_box.empty()
                    elif sub_strategy == "artists":
                        seeds = [s.strip() for s in seeds_raw.split(",") if s.strip()]
                        if not seeds:
                            st.warning(t("need_seed", lang))
                            cands = []
                        else:
                            min_f = int(fan_range[0]) if fan_range[0] is not None else 0
                            max_f = int(fan_range[1]) if fan_range[1] is not None else None
                            status_box = st.empty()
                            g_params = inspect.signature(core.gather_obscure_by_artists_balanced).parameters
                            g_kwargs: Dict[str, Any] = dict(
                                min_fans=min_f,
                                max_fans=max_f if max_f is not None else 100_000_000,
                                max_candidates=max_n,
                                exclude_ids=eval_ids,
                                exclude_fps=eval_fps,
                                status_cb=lambda m: status_box.info(m),
                            )
                            if "max_per_artist" in g_params:
                                g_kwargs["max_fans"] = max_f
                                g_kwargs["max_per_artist"] = max_per_artist
                                g_kwargs["randomize"] = randomize_opt
                                g_kwargs["prefer_new_artists"] = prefer_new_opt
                                g_kwargs["seen_artists"] = seen_artists
                            if "itunes_fallback" in g_params:
                                g_kwargs["itunes_fallback"] = True
                            cands = core.gather_obscure_by_artists_balanced(seeds, **g_kwargs)
                            status_box.empty()
                    else:
                        kws = [k.strip() for k in kw_raw.split(",") if k.strip()]
                        if not kws:
                            st.warning(t("need_seed", lang))
                            cands = []
                        else:
                            with st.spinner("Searching tracks..."):
                                kw_params = inspect.signature(core.gather_obscure_by_keywords).parameters
                                kw_kwargs: Dict[str, Any] = dict(
                                    max_candidates=max_n,
                                    exclude_ids=eval_ids,
                                    exclude_fps=eval_fps,
                                )
                                if "max_per_artist" in kw_params:
                                    kw_kwargs["max_per_artist"] = max_per_artist
                                    kw_kwargs["randomize"] = randomize_opt
                                    kw_kwargs["prefer_new_artists"] = prefer_new_opt
                                    kw_kwargs["seen_artists"] = seen_artists
                                if "include_itunes" in kw_params:
                                    kw_kwargs["include_itunes"] = True
                                cands = core.gather_obscure_by_keywords(kws, **kw_kwargs)

                    if not cands:
                        if not lfm_err and (
                            (sub_strategy == "artists" and seeds_raw.strip())
                            or (sub_strategy == "keywords" and kw_raw.strip())
                        ):
                            st.warning(t("no_new_online", lang))
                    else:
                        mcache = get_mem_cache()
                        prefetched: Dict[str, bytes] = {}
                        if hasattr(core, "prefetch_preview_bytes"):
                            with st.spinner(t("prefetch_msg", lang).format(n=len(cands))):
                                prefetched = core.prefetch_preview_bytes(
                                    cands, CACHE_DIR, mem_cache=mcache, max_workers=4
                                )
                        prog = st.progress(0.0)
                        results = []
                        lp_params = inspect.signature(core.load_or_compute_preview_track).parameters
                        for i, c in enumerate(cands, 1):
                            prog.progress(i / len(cands), text=f"({i}/{len(cands)}) {c['artist']} - {c['title']}")
                            lp_kw: Dict[str, Any] = {"mem_cache": mcache}
                            if "prefetched_bytes" in lp_params:
                                lp_kw["prefetched_bytes"] = prefetched.get(str(c["id"]))
                            data, _, _ = core.load_or_compute_preview_track(
                                c["id"], c["preview"], CACHE_DIR, engine.tdrc, **lp_kw
                            )
                            if data is None:
                                continue
                            sc = engine.score_candidate(data, target_archetype_id=target_arch_id, lang=lang)
                            results.append({"mode": "online", "score_delta": 0.0, **c, **sc})
                        prog.empty()
                        results.sort(key=lambda r: r["total_score"], reverse=True)
                        st.session_state["disc_results"] = results
                        st.session_state["disc_target_arch_id"] = target_arch_id
                        st.session_state["disc_ran_once"] = True
                        st.session_state["disc_fetched_at"] = time.time()
            else:
                with st.form("local_disc_form", border=False):
                    lc1, lc2, lc3 = st.columns([3.2, 1.2, 1.4])
                    folder_raw = lc1.text_input(t("local_folder", lang), placeholder=r"D:\Music\Shoegaze&Dreampop")
                    max_n_loc = lc2.number_input(t("scan_count", lang), min_value=5, max_value=500, value=40, step=5)
                    do_shuffle = lc3.checkbox(t("local_shuffle", lang), value=True)
                    run_local_btn = st.form_submit_button(t("start_local", lang), type="primary")

                if run_local_btn:
                    target_dir = Path(folder_raw.strip().strip('"').strip("'")).expanduser()
                    if not target_dir.exists() or not target_dir.is_dir():
                        st.error(t("folder_not_found", lang))
                    else:
                        all_files = []
                        for p in target_dir.rglob("*"):
                            if not (p.is_file() and p.suffix.lower() in core.AUDIO_EXTS):
                                continue
                            if str(p) in eval_ids:
                                continue
                            p_art = core.parse_artist_from_local_path(p)
                            p_title = core.clean_track_title(p.stem)
                            p_fp = core.track_fingerprint(p_art, p_title)
                            p_t_only = core.normalize_text_token(p_title)
                            if (p_fp and p_fp in eval_fps) or (p_t_only and p_t_only in eval_fps):
                                continue
                            all_files.append(p)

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
                            mcache = get_mem_cache()
                            for i, fp in enumerate(scan_files, 1):
                                prog.progress(i / len(scan_files), text=f"({i}/{len(scan_files)}) {fp.name}")
                                try:
                                    data, _ = core.load_or_compute_30s_local_3pt(fp, CACHE_DIR, engine.tdrc, mem_cache=mcache)
                                except Exception:
                                    continue
                                sc = engine.score_candidate(data, target_archetype_id=target_arch_id, lang=lang)
                                results.append({
                                    "mode": "local",
                                    "score_delta": 0.0,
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
                            st.session_state["disc_target_arch_id"] = target_arch_id
                            st.session_state["disc_ran_once"] = True

            # Render Discovery Queue (Fast Live Re-Ranking + Auto/Manual Preview Refresh + Undo)
            results = st.session_state.get("disc_results", [])
            has_undo = "undo_snapshot" in st.session_state
            if results or has_undo:
                st.divider()
                has_online_res = any(r.get("mode") == "online" for r in results)
                has_dz_res = any(r.get("mode") == "online" and str(r.get("id", "")).isdigit() for r in results)
                disc_age = time.time() - float(st.session_state.get("disc_fetched_at", time.time()))
                if has_dz_res and disc_age >= PREVIEW_TTL_SEC:
                    st.warning(t("preview_stale_warn", lang))

                if has_dz_res:
                    rh1, rh_ref, rh_undo, rh2 = st.columns([2.2, 1.25, 1.15, 1.15])
                else:
                    rh1, rh_undo, rh2 = st.columns([2.6, 1.3, 1.3])
                    rh_ref = None

                rh1.subheader(f"✨ {t('results_header', lang)} ({len(results)})")
                if rh_ref is not None and hasattr(core, "refresh_deezer_previews"):
                    if rh_ref.button(t("btn_refresh_previews", lang), key="refresh_disc_previews", **BTN_STRETCH):
                        with st.spinner("Refreshing preview links..."):
                            n_ref = core.refresh_deezer_previews(results, max_items=15)
                            st.session_state["disc_fetched_at"] = time.time()
                        st.toast(t("preview_refreshed_ok", lang).format(n=n_ref))
                        st.rerun()

                if has_undo and rh_undo.button(t("btn_undo", lang), **BTN_STRETCH):
                    apply_undo(lang)
                    st.rerun()

                if results:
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
                        **DL_STRETCH,
                    )

                    auto_level_on = False
                    if has_online_res:
                        al_toggle_fn = getattr(st, "toggle", st.checkbox)
                        auto_level_on = al_toggle_fn(
                            t("auto_level_toggle", lang),
                            value=True,
                            help=t("auto_level_help", lang),
                            key="disc_auto_level_toggle",
                        )

                    top_n = min(15, len(results))
                    active_target_id = st.session_state.get("disc_target_arch_id", target_arch_id)

                    for rank_i, r in enumerate(results[:top_n], 1):
                        with st.container(border=True):
                            col_info, col_play, col_fb = st.columns([3.0, 2.2, 1.9])
                            fan_ico = "👂" if r.get("fans_kind") == "listeners" else "👥"
                            fan_badge = f" · {fan_ico} {r['fans']:,}" if r.get("fans", -1) >= 0 else ""
                            if r.get("mode") == "online":
                                p_tag = "iTunes" if core.is_itunes_track_id(r.get("id", "")) else "Deezer"
                                g_src = r.get("graph_source", "")
                                if g_src == "listenbrainz":
                                    src_tag = f" · LB→{p_tag}"
                                elif g_src == "lastfm":
                                    src_tag = f" · Last.fm→{p_tag}"
                                else:
                                    src_tag = f" · {p_tag}"
                            else:
                                src_tag = ""
                            delta = float(r.get("score_delta", 0.0))
                            if delta >= 0.5:
                                delta_badge = f" &nbsp; :green[▲+{delta:.1f}]"
                            elif delta <= -0.5:
                                delta_badge = f" &nbsp; :red[▼{delta:.1f}]"
                            else:
                                delta_badge = ""

                            col_info.markdown(
                                f"**#{rank_i} &nbsp; {r['artist']} — {r['title']}**  "
                                f"`{r['total_score']:.1f}%`{delta_badge} &nbsp; "
                                f"*(Type {r['best_arch_id']} · {_fmt_bpm(r['est_bpm'], r.get('pulse_clarity'), lang)}{fan_badge}{src_tag})*"
                            )
                            dna = r["dna"]
                            col_info.caption(
                                f"{t('score_balance', lang)} **{r['score_A']:.0f}** | "
                                f"{t('score_flow', lang)} **{r['score_B']:.0f}** · "
                                f"{t('axis_texture', lang)} {dna['Texture']:.0f} / "
                                f"{t('axis_space', lang)} {dna['Space']:.0f} / "
                                f"{t('axis_rhythm', lang)} {dna['Rhythm']:.0f} / "
                                f"{t('axis_tone', lang)} {dna['Tone']:.0f} · "
                                f"*{r['diff_note']}*"
                            )

                            if r["mode"] == "online":
                                if r.get("preview"):
                                    if auto_level_on and hasattr(core, "compute_auto_volume"):
                                        p_vol, p_db = core.compute_auto_volume(r.get("orig_lufs"), target_lufs=-16.0)
                                    else:
                                        p_vol, p_db = 1.0, 0.0
                                    render_custom_audio_player(
                                        col_play, r["preview"], f"disc_{r['id']}",
                                        expired_msg=t("preview_expired_inline", lang),
                                        volume=p_vol,
                                        gain_db=p_db,
                                    )
                                yt_u = core.youtube_search_url(r.get("artist", ""), r.get("title", "")) if hasattr(core, "youtube_search_url") else ""
                                links_parts = []
                                if yt_u:
                                    links_parts.append(f"[{t('yt_listen', lang)}]({yt_u})")
                                if r.get("link"):
                                    links_parts.append(f"[{t('open_link', lang)}]({r['link']})")
                                if links_parts:
                                    col_play.markdown(" &nbsp;·&nbsp; ".join(links_parts))
                            else:
                                play_key = f"play_loc_{r['id']}"
                                if col_play.button(t("load_local_audio", lang), key=play_key, **BTN_STRETCH):
                                    st.session_state[f"loaded_{play_key}"] = True
                                if st.session_state.get(f"loaded_{play_key}"):
                                    fp = Path(r["path"])
                                    if fp.exists():
                                        col_play.audio(fp.read_bytes())
                                yt_u = core.youtube_search_url(r.get("artist", ""), r.get("title", "")) if hasattr(core, "youtube_search_url") else ""
                                if yt_u:
                                    col_play.markdown(f"[{t('yt_listen', lang)}]({yt_u})")

                            fb_item = (
                                {
                                    "id": r["id"], "artist": r["artist"], "title": r["title"],
                                    "preview": r.get("preview", ""), "link": r.get("link", ""),
                                }
                                if r["mode"] == "online"
                                else {"path": r["path"], "artist": r["artist"], "title": r["title"]}
                            )
                            b_like = "online_refs" if r["mode"] == "online" else "local_refs"
                            b_con = "online_contrast" if r["mode"] == "online" else "local_contrast"

                            fb1, fb2 = col_fb.columns(2)
                            if fb1.button(t("btn_like", lang), key=f"d_like_{r['id']}", **BTN_STRETCH):
                                push_undo_snapshot()
                                add_to_active_library(b_like, fb_item)
                                remove_from_discovery_queue(r["id"])
                                new_eng = get_or_load_engine(force_reload=True, fast_refit=True)
                                updated_res = new_eng.rescore_discovery_results(
                                    st.session_state.get("disc_results", []),
                                    CACHE_DIR, target_archetype_id=active_target_id, lang=lang,
                                    mem_cache=get_mem_cache(),
                                )
                                _auto_refresh_disc_if_stale(updated_res)
                                st.session_state["disc_results"] = updated_res
                                st.toast(t("added_like", lang))
                                st.rerun()
                            if fb2.button(t("btn_contrast", lang), key=f"d_con_{r['id']}", **BTN_STRETCH):
                                push_undo_snapshot()
                                add_to_active_library(b_con, fb_item)
                                remove_from_discovery_queue(r["id"])
                                new_eng = get_or_load_engine(force_reload=True, fast_refit=True)
                                updated_res = new_eng.rescore_discovery_results(
                                    st.session_state.get("disc_results", []),
                                    CACHE_DIR, target_archetype_id=active_target_id, lang=lang,
                                    mem_cache=get_mem_cache(),
                                )
                                _auto_refresh_disc_if_stale(updated_res)
                                st.session_state["disc_results"] = updated_res
                                st.toast(t("added_con", lang))
                                st.rerun()
                            if col_fb.button(t("btn_skip", lang), key=f"d_skip_{r['id']}", **BTN_STRETCH):
                                push_undo_snapshot()
                                add_to_active_library("dismissed", {
                                    "id": r["id"], "artist": r["artist"], "title": r["title"],
                                })
                                remove_from_discovery_queue(r["id"])
                                _auto_refresh_disc_if_stale(st.session_state.get("disc_results", []))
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

            st.caption(t("demo_privacy_cloud" if IS_CLOUD else "demo_privacy_local", lang))

            coach_vibe_opts = [None] + [a["id"] for a in engine.archetypes]
            coach_vibe_fmt = lambda vid: (
                t("auto_match", lang) if vid is None
                else f"Type {vid}: {next(_pick_lang(a['names'], lang) for a in engine.archetypes if a['id'] == vid)}"
            )
            coach_target_id = st.selectbox(t("coach_target", lang), options=coach_vibe_opts, format_func=coach_vibe_fmt)

            if selected_bytes is not None and st.button(t("analyze_btn", lang), type="primary"):
                with st.spinner(f"Analyzing {selected_name}..."):
                    if selected_path is not None:
                        demo_data, _, _ = core.load_or_compute_local_track(
                            selected_path, "demo", CACHE_DIR, engine.tdrc,
                            make_hard_negs=False, mem_cache=get_mem_cache(),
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
                    st.session_state["coach_demo_data"] = demo_data
                    st.session_state["coach_target_id"] = coach_target_id
                    st.session_state["coach_lang"] = lang
                    st.session_state["coach_result"] = res
                    st.session_state["coach_audio_bytes"] = selected_bytes
                    st.session_state["coach_audio_name"] = selected_name
                    st.session_state["coach_jump_sec"] = 0

            # Auto re-translate cached diagnosis instantly (<10ms) if user switches UI language
            if (
                st.session_state.get("coach_demo_data") is not None
                and st.session_state.get("coach_lang") != lang
                and engine.is_fitted
            ):
                prev_title = st.session_state.get("coach_result", {}).get("title", "Demo")
                re_res = engine.diagnose_full_demo(
                    st.session_state["coach_demo_data"],
                    target_archetype_id=st.session_state.get("coach_target_id"),
                    lang=lang,
                )
                re_res["title"] = prev_title
                st.session_state["coach_result"] = re_res
                st.session_state["coach_lang"] = lang

            res = st.session_state.get("coach_result")
            audio_bytes = st.session_state.get("coach_audio_bytes")
            if res is not None:
                st.divider()
                best_a = res["best_arch"]
                st.markdown(f"### 🎵 {res['title']}  &nbsp; `{t('matched_as', lang)}: Type {best_a['id']} ({_pick_lang(best_a['names'], lang)})`")

                m1, m2, m3, m4 = st.columns(4)
                m1.metric(t("overall_match", lang), f"{res['overall_score']:.1f} / 100", help=t("help_overall", lang))
                m2.metric(t("balance_score", lang), f"{res['score_A']:.1f} / 100", help=t("help_balance", lang))
                m3.metric(t("flow_score", lang), f"{res['score_B']:.1f} / 100", help=t("help_flow", lang))
                m4.metric("Tempo", _fmt_bpm(res['est_bpm'], res.get('pulse_clarity'), lang))

                # Stage 1: Mix vs. Arrangement Cross-Diagnosed Coaching Tips
                st.subheader(f"💡 {t('tips_title', lang)}")
                coach_tips = res.get("coach_tips")
                if coach_tips:
                    for idx, card in enumerate(coach_tips, 1):
                        msg = f"**{idx}.** `{card['badge']}` &nbsp; {card['text']}"
                        if card.get("category") == "phase":
                            st.warning(msg)
                        else:
                            st.info(msg)
                elif res.get("mixing_tips"):
                    for idx, tip in enumerate(res["mixing_tips"], 1):
                        st.info(f"**{idx}.** {tip}")
                else:
                    st.success(t("tips_good", lang))

                # Stage 1: Arrangement Energy Arc + Low-End Phase / Mono Guard
                arc = res.get("arrangement_arc")
                phase = res.get("low_end_phase")
                if arc or phase:
                    dc1, dc2 = st.columns(2)
                    if arc:
                        with dc1.container(border=True):
                            st.markdown(f"**{t('arc_header', lang)}**")
                            if arc["status"] == "healthy":
                                st.success(f"**{arc['title']}**\n\n{arc['summary']}")
                            elif arc["status"] in ("flat", "front_loaded"):
                                st.warning(f"**{arc['title']}**\n\n{arc['summary']}")
                            else:
                                st.info(f"**{arc['title']}**\n\n{arc['summary']}")
                            st.caption(
                                t("arc_flow", lang).format(
                                    db=arc["energy_contrast_db"],
                                    e=arc["early_pct"],
                                    m=arc["mid_pct"],
                                    l=arc["late_pct"],
                                )
                            )
                    if phase and phase.get("title"):
                        with dc2.container(border=True):
                            st.markdown(f"**{t('phase_header', lang)}**")
                            if phase["severity"] == "critical":
                                st.error(f"**{phase['title']}**\n\n{phase['message']}")
                            elif phase["severity"] == "warning":
                                st.warning(f"**{phase['title']}**\n\n{phase['message']}")
                            else:
                                st.success(f"**{phase['title']}**\n\n{phase['message']}")
                            if phase["severity"] in ("critical", "warning") and audio_bytes is not None:
                                if st.button(
                                    f"{t('jump_phase', lang)} ({core.fmt_mmss(phase['worst_start_sec'])})",
                                    key="jump_phase_btn",
                                    **BTN_STRETCH,
                                ):
                                    st.session_state["coach_jump_sec"] = int(phase["worst_start_sec"])

                st.subheader(t("timeline_title", lang))
                st.caption(t("timeline_caption", lang))
                render_timeline_chart(res, lang)

                st.subheader(t("weak_title", lang))
                if audio_bytes is not None:
                    wcols = st.columns(max(1, len(res["weak_sections"])))
                    for i, (wc, w) in enumerate(zip(wcols, res["weak_sections"])):
                        with wc.container(border=True):
                            end_s = w.get("end_sec", int(round(w["time"] + 4.0)))
                            st.markdown(
                                f"**⏱ {core.fmt_mmss(w['start_sec'])} – {core.fmt_mmss(end_s)}** "
                                f"&nbsp; `{w['score']:.0f} / 100`"
                            )
                            st.caption(f"**{w['top_issue_friendly']}**")
                            for st_tip in w.get("section_tips", []):
                                st.markdown(f"- `{st_tip['badge']}` {st_tip['text']}")
                            if st.button(f"{t('jump_listen', lang)} ({core.fmt_mmss(w['start_sec'])})", key=f"jump_{i}", **BTN_STRETCH):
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


    # ==========================================================================
    # TAB 4: Dedicated Saved & Taste Library (Favorites / Contrast / Skipped + YouTube)
    # ==========================================================================
    with tab4:
        st.caption(t("lib_tab_intro", lang))
        lib_now = get_active_library()
        n_fav = len(engine.ref_tracks)
        n_con = len(engine.contrast_tracks)
        n_skip = len(lib_now.get("dismissed", []))
        failed_list = list(getattr(engine, "failed_tracks", []))
        if failed_list:
            with st.expander(t("failed_tracks_warn", lang).format(n=len(failed_list)), expanded=True):
                if st.button(
                    t("failed_tracks_clean", lang).format(n=len(failed_list)),
                    key="t4_clean_failed_all",
                ):
                    for fl in failed_list:
                        core.remove_item_from_library_dict(lib_now, fl["bucket"], fl["id"])
                    save_active_library(lib_now)
                    st.toast(t("failed_tracks_cleaned_msg", lang).format(n=len(failed_list)))
                    get_or_load_engine(force_reload=True, fast_refit=True)
                    st.rerun()
                for fi, fl in enumerate(failed_list):
                    fc1, fc2 = st.columns([4.8, 1.0])
                    fc1.write(f"• {fl['name']}  `{fl['provider']}` (`{fl['bucket']}`)")
                    if fc2.button(t("remove_btn", lang), key=f"t4_rm_fail_{fl['id']}_{fi}", **BTN_STRETCH):
                        remove_from_active_library(fl["bucket"], fl["id"])
                        get_or_load_engine(force_reload=True, fast_refit=True)
                        st.rerun()

        # Map each ref track index -> Vibe Type ID for clear badges
        idx_to_arch: Dict[int, Dict] = {}
        for a in engine.archetypes:
            for mi in a["member_indices"]:
                idx_to_arch[mi] = a

        lt1, lt2, lt3 = st.tabs([
            f"{t('lib_tab_fav', lang)} ({n_fav})",
            f"{t('lib_tab_con', lang)} ({n_con})",
            f"{t('lib_tab_skip', lang)} ({n_skip})",
        ])

        with lt1:
            if not engine.ref_tracks:
                st.info(t("lib_empty", lang))
            else:
                txt_lines = [tr["name"] for tr in engine.ref_tracks]
                txt_payload = "\n".join(txt_lines)
                with st.expander(t("lib_copy_header", lang), expanded=False):
                    st.code(txt_payload, language="text")
                    st.download_button(
                        t("lib_dl_txt", lang),
                        data=txt_payload.encode("utf-8"),
                        file_name=f"echotaste_favorites_{time.strftime('%Y%m%d')}.txt",
                        mime="text/plain",
                    )

                for tr_i, tr in enumerate(engine.ref_tracks):
                    src = tr.get("source", "online")
                    if src == "upload":
                        badge = t("upload_tag", lang)
                    elif src == "local":
                        badge = t("local_tag", lang)
                    else:
                        badge = "iTunes" if core.is_itunes_track_id(tr.get("id", "")) else "Deezer"
                    arch_obj = idx_to_arch.get(tr_i)
                    type_badge = f" · `Type {arch_obj['id']}`" if arch_obj else ""
                    yt_u = core.youtube_search_url(tr.get("name", ""), "") if hasattr(core, "youtube_search_url") else ""

                    c_nm, c_yt, c_rm = st.columns([4.2, 1.3, 0.9])
                    c_nm.markdown(f"**{tr_i + 1}.** {tr['name']} &nbsp; `{badge}`{type_badge}")
                    link_items = []
                    if yt_u:
                        link_items.append(f"[{t('yt_listen', lang)}]({yt_u})")
                    if tr.get("link"):
                        link_items.append(f"[{t('open_link', lang)}]({tr['link']})")
                    if link_items:
                        c_yt.markdown(" · ".join(link_items))

                    is_removable = (
                        src in ("online", "upload")
                        or any(x.get("path") == tr["id"] for x in lib_now.get("local_refs", []))
                    )
                    if is_removable and c_rm.button(t("remove_btn", lang), key=f"t4_rm_r_{tr['id']}_{tr_i}", **BTN_STRETCH):
                        if src == "upload":
                            remove_uploaded_track("refs", tr["id"])
                        else:
                            bkt = "online_refs" if src == "online" else "local_refs"
                            remove_from_active_library(bkt, tr["id"])
                        get_or_load_engine(force_reload=True, fast_refit=True)
                        st.rerun()

        with lt2:
            if not engine.contrast_tracks:
                st.info(t("lib_empty", lang))
            else:
                for tr_i, tr in enumerate(engine.contrast_tracks):
                    src = tr.get("source", "online")
                    if src == "upload":
                        badge = t("upload_tag", lang)
                    elif src == "local":
                        badge = t("local_tag", lang)
                    else:
                        badge = "iTunes" if core.is_itunes_track_id(tr.get("id", "")) else "Deezer"
                    yt_u = core.youtube_search_url(tr.get("name", ""), "") if hasattr(core, "youtube_search_url") else ""

                    c_nm, c_yt, c_rm = st.columns([4.2, 1.3, 0.9])
                    c_nm.markdown(f"**{tr_i + 1}.** {tr['name']} &nbsp; `{badge}`")
                    link_items = []
                    if yt_u:
                        link_items.append(f"[{t('yt_listen', lang)}]({yt_u})")
                    if tr.get("link"):
                        link_items.append(f"[{t('open_link', lang)}]({tr['link']})")
                    if link_items:
                        c_yt.markdown(" · ".join(link_items))

                    is_removable = (
                        src in ("online", "upload")
                        or any(x.get("path") == tr["id"] for x in lib_now.get("local_contrast", []))
                    )
                    if is_removable and c_rm.button(t("remove_btn", lang), key=f"t4_rm_c_{tr['id']}_{tr_i}", **BTN_STRETCH):
                        if src == "upload":
                            remove_uploaded_track("contrast", tr["id"])
                        else:
                            bkt = "online_contrast" if src == "online" else "local_contrast"
                            remove_from_active_library(bkt, tr["id"])
                        get_or_load_engine(force_reload=True, fast_refit=True)
                        st.rerun()

        with lt3:
            skipped_list = lib_now.get("dismissed", [])
            if not skipped_list:
                st.info(t("lib_empty", lang))
            else:
                if st.button(t("clear_skipped_btn", lang).format(n=len(skipped_list)), key="t4_clear_skipped"):
                    lib_now["dismissed"] = []
                    save_active_library(lib_now)
                    st.toast(t("cleared_skipped_msg", lang))
                    st.rerun()
                st.divider()
                for sk_i, sk in enumerate(skipped_list):
                    art_s = sk.get("artist", "").strip()
                    tit_s = sk.get("title", "").strip()
                    disp = f"{art_s} — {tit_s}".strip(" —") or str(sk.get("id", ""))
                    yt_u = core.youtube_search_url(art_s, tit_s) if (art_s or tit_s) and hasattr(core, "youtube_search_url") else ""

                    c_nm, c_yt, c_rm = st.columns([4.2, 1.3, 0.9])
                    c_nm.write(f"• {disp}")
                    if yt_u:
                        c_yt.markdown(f"[{t('yt_listen', lang)}]({yt_u})")
                    if c_rm.button(t("lib_restore_btn", lang), key=f"t4_rs_sk_{sk.get('id', sk_i)}_{sk_i}", **BTN_STRETCH):
                        remove_from_active_library("dismissed", str(sk.get("id", "")))
                        st.rerun()


if __name__ == "__main__":
    main()
