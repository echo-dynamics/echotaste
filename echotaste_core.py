"""
EchoTaste v4.7 — Core Audio Physics, Adaptive Linear+RBF Orthogonal Late-Fusion (A37+B24), Artist-Group Nested CV & Free Multi-Source Engine (KO / EN / JA / ZH)
- Cache-compatible with v3.4 (v34_final / disc30_3pt_v34)
- Improvements in v3.5:
  1) Globally optimal distinct PCA axis pairing (X and Y axes NEVER duplicate the same DNA trait)
  2) Major speedup on 👍/👎 clicks:
     - In-memory feature cache (zero repeated disk .npz decompression)
     - 5-fold Group CV for N > 6 + cached best_C fast_refit mode (~5-10x faster feedback updates)
     - 10s excerpt for online 30s hard-negative synthesis (~40% faster 👍 processing)
  3) Persistent 'dismissed' history + normalized (artist, title) fingerprinting so
     already-evaluated/skipped songs NEVER reappear in Discovery (including across JSON backups)
"""

import base64
from concurrent.futures import ThreadPoolExecutor
import hashlib
import inspect
import json
import os
import random
import re
import shutil
import subprocess
import tempfile
import unicodedata
import time
import urllib.parse
import urllib.request
import warnings
import zlib
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

import librosa
import numpy as np
import soundfile as sf
from scipy import signal
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, silhouette_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

try:
    import pyloudnorm as pyln
    HAS_PYLN = True
except ImportError:
    HAS_PYLN = False

# ==============================================================================
# Constants (100% Cache-Compatible with v3.4)
# ==============================================================================
EPS = 1e-10
SR = 44100
N_FFT = 2048
HOP_LENGTH = 512
WIN_SEC = 8.0
HOP_SEC = 4.0
MAX_REF_SEC = 180.0
AUDIO_EXTS = {".flac", ".wav", ".mp3", ".m4a", ".ogg"}

CACHE_VERSION = "v34_final"
DISC_3PT_CACHE_VER = "disc30_3pt_v34"
DEEZER_BASE = "https://api.deezer.com"
ITUNES_BASE = "https://itunes.apple.com"
MUSICBRAINZ_BASE = "https://musicbrainz.org/ws/2"
LISTENBRAINZ_API_BASE = "https://api.listenbrainz.org/1"
LISTENBRAINZ_LABS_BASE = "https://labs.api.listenbrainz.org"
LASTFM_BASE = "https://ws.audioscrobbler.com/2.0/"
CORE_VERSION = "4.7"
USER_AGENT = "EchoTaste/4.7 (https://github.com/echo-dynamics/echotaste)"

BANDS = [
    ("Sub", 20, 80),
    ("Bass", 80, 250),
    ("LowMid", 250, 800),
    ("Mid", 800, 2500),
    ("HighMid", 2500, 6000),
    ("Air", 6000, 16000),
]

METRIC_FLOOR_SCALE = {
    "_CLR_dB": 1.5,
    "_SideRatio": 0.08,
    "_ICCC": 0.12,
    "_Flatness": 0.05,
    "_ModDepth_dB": 2.0,
    "Crest_P95_dB": 1.2,
    "Peak_to_RMS_dB": 1.2,
    "Global_ModDepth_dB": 1.5,
    "Percussive_Ratio": 0.06,
    "Spectral_Flux": 0.05,
    "Harmonic_Change_Rate": 0.03,
    "Spectral_Entropy": 0.06,
}

DEFECT_NAMES = [
    "Sub_Cut",
    "LowMid_Mud",
    "Transient_Squash",
    "Reverb_Wash",
    "Mono_Collapse",
    "High_Rolloff",
]

STARTER_PRESETS: Dict[str, List[Tuple[str, str]]] = {
    "shoegaze": [
        ("Cocteau Twins", "Cherry-Coloured Funk"),
        ("Slowdive", "Alison"),
        ("My Bloody Valentine", "When You Sleep"),
        ("Ride", "Vapour Trail"),
        ("Lush", "De-Luxe"),
        ("Beach House", "Space Song"),
    ],
    "idm": [
        ("Boards of Canada", "Roygbiv"),
        ("Aphex Twin", "Xtal"),
        ("Four Tet", "She Moves She"),
        ("Autechre", "Bike"),
        ("Radiohead", "Idioteque"),
        ("Tycho", "Awake"),
    ],
    "indie": [
        ("Radiohead", "Pyramid Song"),
        ("The Cure", "Pictures of You"),
        ("Unknown Mortal Orchestra", "Multi-Love"),
        ("CHVRCHES", "The Mother We Share"),
        ("Grimes", "Oblivion"),
        ("Tame Impala", "Let It Happen"),
    ],
}

JUNK_PATTERN = re.compile(
    r"\b(karaoke|tribute|lullaby|ringtone|8-bit|chiptune|sped up|slowed|reverb version|"
    r"backing track|instrumental version|made famous by|originally performed)\b",
    re.IGNORECASE,
)

TRACK_PREFIX_RE = re.compile(r"^\s*(?:\d{1,2}[-.]\d{1,2}|\d{1,3})\s*[-._)]\s*")
BRACKET_ARTIST_RE = re.compile(r"^\s*\[([^\]]+)\]\s*(.+)$")
YEAR_FOLDER_RE = re.compile(r"^(?:19|20)\d{2}\b")
VERSION_SUFFIX_RE = re.compile(
    r"\s*[\(\[（【](?:[^)\]）】]*(?:remaster|version|ver\.?|edit|mix|mono|stereo|live|demo|bonus|deluxe|acoustic|feat\.?|ft\.?|instrumental|off\s*vocal)[^)\]）】]*)[\)\]）】]",
    re.IGNORECASE,
)
NON_ALNUM_RE = re.compile(r"[^a-z0-9가-힣ㄱ-ㅎㅏ-ㅣぁ-んァ-ヶー々一-龯]+")


def is_cloud_environment() -> bool:
    if os.environ.get("ECHOTASTE_CLOUD_MODE", "").strip().lower() in ("1", "true", "yes"):
        return True
    return Path("/mount/src").exists()


def clean_track_title(raw_name: str) -> str:
    cleaned = TRACK_PREFIX_RE.sub("", raw_name).strip()
    return cleaned if cleaned else raw_name


def _strip_latin_accents(s: str) -> str:
    out = []
    for ch in s:
        if ord(ch) < 128:
            out.append(ch)
            continue
        if "LATIN" in unicodedata.name(ch, ""):
            for dc in unicodedata.normalize("NFD", ch):
                if unicodedata.category(dc) != "Mn":
                    out.append(dc)
        else:
            out.append(ch)
    return "".join(out)


def normalize_text_token(s: str) -> str:
    """
    Universal Unicode normalizer: supports Japanese (Hiragana/Katakana/Kanji/ー/々/half-width),
    Korean (Hangul + Jamo), Chinese (SC/TC), Cyrillic, Greek, Arabic, Thai, full-width ASCII,
    and accented Latin (Björk == Bjork) without corrupting CJK/Hangul characters.
    """
    if not s:
        return ""
    s = unicodedata.normalize("NFKC", s)
    s = VERSION_SUFFIX_RE.sub("", s).strip().casefold()
    s = _strip_latin_accents(s)
    return "".join(ch for ch in s if unicodedata.category(ch)[0] in ("L", "N"))


def detect_itunes_countries(query: str) -> List[str]:
    """Infer optimal Apple iTunes storefront(s) from query script for CJK / Korean / Japanese searches."""
    q = unicodedata.normalize("NFKC", query or "")
    has_kana = any("\u3040" <= c <= "\u30ff" for c in q)
    has_hangul = any(("\uac00" <= c <= "\ud7a3") or ("\u3130" <= c <= "\u318f") for c in q)
    has_han = any("\u4e00" <= c <= "\u9fff" for c in q)
    if has_kana:
        return ["JP", "US"]
    if has_hangul:
        return ["KR", "US"]
    if has_han:
        return ["JP", "TW", "US"]
    return ["US"]


def track_fingerprint(artist: str, title: str) -> str:
    """Normalized (artist, title) key that matches across Remaster/Single/Album duplicates."""
    a = normalize_text_token(artist)
    t = normalize_text_token(title)
    if not t:
        return ""
    return f"{a}::{t}" if a else t


def is_itunes_track_id(track_id: str) -> bool:
    s = str(track_id or "").strip()
    return s.startswith("it_") and s[3:].isdigit()


_EXTERNAL_PREVIEW_LOADER: Optional[Callable] = None


def register_external_loader(fn: Optional[Callable]) -> None:
    """Register an optional external track-feature loader callback for custom cached IDs."""
    global _EXTERNAL_PREVIEW_LOADER
    _EXTERNAL_PREVIEW_LOADER = fn


def is_external_track_id(track_id: str) -> bool:
    """True for non-Deezer/non-iTunes custom cached track IDs."""
    s = str(track_id or "").strip()
    return bool(s) and (not s.isdigit()) and (not is_itunes_track_id(s))

def youtube_search_url(artist: str, title: str = "") -> str:
    """Build a direct YouTube search URL for one-click full-song listening in a new tab."""
    q = f"{(artist or '').strip()} {(title or '').strip()}".strip()
    if not q:
        return "https://www.youtube.com"
    return "https://www.youtube.com/results?" + urllib.parse.urlencode({"search_query": q})



def parse_artist_from_local_path(path: Path) -> str:
    stem = path.stem.strip()
    m_br = BRACKET_ARTIST_RE.match(stem)
    if m_br:
        return m_br.group(1).strip()

    if " - " in stem:
        left = stem.split(" - ", 1)[0].strip()
        if left and not re.fullmatch(r"\d{1,3}", left) and not YEAR_FOLDER_RE.match(left):
            return left

    parent = path.parent.name.strip()
    if parent.lower() not in ("references", "contrast", "demo", "music", "albums", "singles & eps"):
        if not YEAR_FOLDER_RE.match(parent):
            return parent
        gp = path.parent.parent.name.strip()
        if gp.lower() not in ("references", "contrast", "demo", "music", "albums"):
            return gp
    return ""


def get_floor_scale(metric_name: str) -> float:
    if metric_name in METRIC_FLOOR_SCALE:
        return METRIC_FLOOR_SCALE[metric_name]
    for suffix, val in METRIC_FLOOR_SCALE.items():
        if metric_name.endswith(suffix):
            return val
    return 1.0


def make_logreg(c_val: float, class_weight: Optional[str] = "balanced") -> LogisticRegression:
    params = inspect.signature(LogisticRegression.__init__).parameters
    if "alpha" in params:
        return LogisticRegression(alpha=1.0 / max(c_val, 1e-6), class_weight=class_weight, max_iter=400)
    return LogisticRegression(C=c_val, class_weight=class_weight, max_iter=400)


def compute_track_balanced_weights(y_arr: np.ndarray, g_arr: np.ndarray) -> np.ndarray:
    """
    Track-Equal Sample Weighting (v4.5):
      1) Every track casts an equal total vote regardless of duration (30s preview vs 3-8 min full track).
      2) Positive (1) and Negative (0) classes carry identical total weight (50:50).
      3) Mean window weight is normalized to 1.0 so L2 regularization C stays on its standard scale.
    Always pair with `make_logreg(c_val, class_weight=None)` to avoid double class reweighting.
    """
    n = len(y_arr)
    if n == 0:
        return np.array([], dtype=np.float32)
    w = np.zeros(n, dtype=np.float64)
    for cls in (0, 1):
        cls_mask = (y_arr == cls)
        if not np.any(cls_mask):
            continue
        cls_gids = np.unique(g_arr[cls_mask])
        n_trks = len(cls_gids)
        for gid in cls_gids:
            gm = cls_mask & (g_arr == gid)
            cnt = int(np.sum(gm))
            if cnt > 0:
                w[gm] = 1.0 / (cnt * n_trks)
    total_w = float(np.sum(w))
    if total_w > 0.0:
        w *= (n / total_w)
    else:
        w[:] = 1.0
    return w.astype(np.float32)


def _subsample_track_windows(
    X: np.ndarray, y: np.ndarray, g: np.ndarray, max_per_track: int = 16
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Keep at most `max_per_track` evenly-spaced windows per track for RBF-SVM training.
    Keeps O(N^2) SVM fit under ~80 ms even on 100+ full-length tracks while staying length-balanced.
    """
    if len(y) == 0:
        return X, y, g
    keep_idx = []
    for gid in np.unique(g):
        idxs = np.where(g == gid)[0]
        if len(idxs) > max_per_track:
            pick = np.linspace(0, len(idxs) - 1, max_per_track, dtype=int)
            idxs = idxs[pick]
        keep_idx.append(idxs)
    sel = np.concatenate(keep_idx)
    return X[sel], y[sel], g[sel]


# ==============================================================================
# Trilingual Friendly Labels & Mixing Coach Translations (KO / EN / JA)
# ==============================================================================
BAND_LABELS = {
    "ko": {
        "Sub": "초저역 (20–80Hz)",
        "Bass": "베이스 (80–250Hz)",
        "LowMid": "중저역 (250–800Hz)",
        "Mid": "중역 (0.8–2.5kHz)",
        "HighMid": "고중역 (2.5–6kHz)",
        "Air": "초고역 (6–16kHz)",
    },
    "en": {
        "Sub": "Sub Bass (20–80Hz)",
        "Bass": "Bass (80–250Hz)",
        "LowMid": "Low-Mid (250–800Hz)",
        "Mid": "Midrange (0.8–2.5kHz)",
        "HighMid": "High-Mid (2.5–6kHz)",
        "Air": "Air / Top (6–16kHz)",
    },
    "ja": {
        "Sub": "超低域 (20–80Hz)",
        "Bass": "ベース域 (80–250Hz)",
        "LowMid": "中低域 (250–800Hz)",
        "Mid": "中音域 (0.8–2.5kHz)",
        "HighMid": "中高域 (2.5–6kHz)",
        "Air": "超高域 (6–16kHz)",
    },
    "zh": {
        "Sub": "超低频 (20–80Hz)",
        "Bass": "低频 (80–250Hz)",
        "LowMid": "中低频 (250–800Hz)",
        "Mid": "中频 (0.8–2.5kHz)",
        "HighMid": "中高频 (2.5–6kHz)",
        "Air": "超高频/空气感 (6–16kHz)",
    },
}

BAND_LABELS_MULTILINE = {
    "ko": {
        "Sub": "초저역<br>20–80Hz",
        "Bass": "베이스<br>80–250Hz",
        "LowMid": "중저역<br>250–800Hz",
        "Mid": "중역<br>0.8–2.5kHz",
        "HighMid": "고중역<br>2.5–6kHz",
        "Air": "초고역<br>6–16kHz",
    },
    "en": {
        "Sub": "Sub<br>20–80Hz",
        "Bass": "Bass<br>80–250Hz",
        "LowMid": "Low-Mid<br>250–800Hz",
        "Mid": "Mid<br>0.8–2.5kHz",
        "HighMid": "High-Mid<br>2.5–6kHz",
        "Air": "Air<br>6–16kHz",
    },
    "ja": {
        "Sub": "超低域<br>20–80Hz",
        "Bass": "ベース<br>80–250Hz",
        "LowMid": "中低域<br>250–800Hz",
        "Mid": "中音域<br>0.8–2.5kHz",
        "HighMid": "中高域<br>2.5–6kHz",
        "Air": "超高域<br>6–16kHz",
    },
    "zh": {
        "Sub": "超低频<br>20–80Hz",
        "Bass": "低频<br>80–250Hz",
        "LowMid": "中低频<br>250–800Hz",
        "Mid": "中频<br>0.8–2.5kHz",
        "HighMid": "中高频<br>2.5–6kHz",
        "Air": "超高频<br>6–16kHz",
    },
}

AXIS_NAMES = {
    "ko": {"Texture": "질감 밀도", "Space": "공간감", "Rhythm": "리듬·타격감", "Tone": "음색 밝기"},
    "en": {"Texture": "Texture", "Space": "Space", "Rhythm": "Rhythm", "Tone": "Tone"},
    "ja": {"Texture": "質感の密度", "Space": "空間の広がり", "Rhythm": "リズム感", "Tone": "音色の明るさ"},
    "zh": {"Texture": "质感密度", "Space": "空间感", "Rhythm": "节奏与打击感", "Tone": "音色明暗"},
}

AXIS_TRAITS = {
    "ko": {
        "Texture": ("풍성한 질감", "맑은 여백"),
        "Space": ("넓은 공간감", "가까운 밀착"),
        "Rhythm": ("또렷한 펀치", "부유하는 흐름"),
        "Tone": ("화사한 음색", "묵직한 다크"),
    },
    "en": {
        "Texture": ("Lush & Dense", "Clean & Airy"),
        "Space": ("Wide & Dreamy", "Close & Dry"),
        "Rhythm": ("Punchy Groove", "Floating Flow"),
        "Tone": ("Bright & Crisp", "Warm & Dark"),
    },
    "ja": {
        "Texture": ("厚みのある音の壁", "クリアな余白"),
        "Space": ("広がる浮遊空間", "近いドライ感"),
        "Rhythm": ("輪郭あるリズム", "漂うアンビエント"),
        "Tone": ("ブライト・華やか", "ウォーム・ダーク"),
    },
    "zh": {
        "Texture": ("浓密音墙", "清透留白"),
        "Space": ("宽广梦幻空间", "贴耳干爽"),
        "Rhythm": ("清晰律动", "漂浮流动"),
        "Tone": ("明亮空气感", "温润暗调"),
    },
}


def friendly_metric_name(metric: str, lang: str = "ko") -> str:
    lang = lang if lang in ("ko", "en", "ja", "zh") else "ko"
    b_map = BAND_LABELS[lang]

    if metric.endswith("_CLR_dB"):
        b = b_map.get(metric.split("_")[0], metric)
        return {"ko": f"{b} 볼륨", "en": f"{b} Level", "ja": f"{b} の音量", "zh": f"{b} 音量"}[lang]
    if metric.endswith("_SideRatio"):
        b = b_map.get(metric.split("_")[0], metric)
        return {"ko": f"{b} 좌우 넓이", "en": f"{b} Stereo Width", "ja": f"{b} のステレオ幅", "zh": f"{b} 声场宽度"}[lang]
    if metric.endswith("_ICCC"):
        b = b_map.get(metric.split("_")[0], metric)
        return {"ko": f"{b} 중앙 집중도", "en": f"{b} Center Focus", "ja": f"{b} の中央定位", "zh": f"{b} 居中聚拢度"}[lang]
    if metric.endswith("_Flatness"):
        b = b_map.get(metric.split("_")[0], metric)
        return {"ko": f"{b} 질감 거칠기", "en": f"{b} Grit / Texture", "ja": f"{b} のザラつき質感", "zh": f"{b} 颗粒与噪感"}[lang]
    if metric.endswith("_ModDepth_dB"):
        prefix = metric.split("_")[0]
        if prefix == "Global":
            return {
                "ko": "전체 소리 낙차(여백)", "en": "Overall Dynamic Breathing",
                "ja": "全体の強弱・余白", "zh": "整体强弱起伏（留白）",
            }[lang]
        b = b_map.get(prefix, prefix)
        return {"ko": f"{b} 강약 낙차", "en": f"{b} Dynamic Contrast", "ja": f"{b} の強弱差", "zh": f"{b} 动态落差"}[lang]

    specials = {
        "Percussive_Ratio": {
            "ko": "드럼·타악 비중", "en": "Drum / Percussion Presence",
            "ja": "ドラム・打楽器の比率", "zh": "鼓组与打击乐占比",
        },
        "Crest_P95_dB": {
            "ko": "순간 타격감(펀치)", "en": "Transient Punch",
            "ja": "瞬間アタック感", "zh": "瞬态打击感（弹性）",
        },
        "Peak_to_RMS_dB": {
            "ko": "다이내믹 여유(피크)", "en": "Peak Headroom / Punch",
            "ja": "ピークの余裕・抑揚", "zh": "峰值动态余量",
        },
        "Spectral_Flux": {
            "ko": "리듬·음색 변화 속도", "en": "Attack & Motion Energy",
            "ja": "アタック・変化の勢い", "zh": "节奏与音色变化速度",
        },
        "Harmonic_Change_Rate": {
            "ko": "코드·화성 변화 속도", "en": "Chord & Harmonic Motion",
            "ja": "コード・和声の動き", "zh": "和弦与和声变化速度",
        },
        "Spectral_Entropy": {
            "ko": "음색 레이어 복잡도", "en": "Timbral Layer Complexity",
            "ja": "音色レイヤーの複雑さ", "zh": "音色层次复杂度",
        },
    }
    if metric in specials:
        return specials[metric][lang]
    return metric


def friendly_diff_note(metric: str, z: float, lang: str = "ko") -> str:
    lang = lang if lang in ("ko", "en", "ja", "zh") else "ko"
    if abs(z) < 0.35:
        return {
            "ko": "취향 범위 안에 잘 맞음",
            "en": "Right in your sweet spot",
            "ja": "好みのレンジにぴったり",
            "zh": "正好落在偏好区间内",
        }[lang]

    label = friendly_metric_name(metric, lang)
    hi = z > 0
    if metric.endswith("_ICCC"):
        tag = {
            "ko": ("중앙으로 좁음" if hi else "좌우로 넓게 퍼짐"),
            "en": ("more centered" if hi else "wider spread"),
            "ja": ("中央寄り" if hi else "左右に広がり強め"),
            "zh": ("更偏居中收窄" if hi else "左右扩散更宽"),
        }[lang]
        b = BAND_LABELS[lang].get(metric.split("_")[0], metric)
        return f"{b} {tag}"

    dir_txt = {
        "ko": "다소 강함" if hi else "다소 약함",
        "en": "higher than usual" if hi else "softer than usual",
        "ja": "やや強め" if hi else "やや控えめ",
        "zh": "偏强" if hi else "偏弱",
    }[lang]
    return f"{label} {dir_txt}"


def translate_mixing_tip(dev: Dict, lang: str = "ko") -> Optional[str]:
    lang = lang if lang in ("ko", "en", "ja", "zh") else "ko"
    m = dev["metric"]
    z = dev["z_excess"]
    if abs(z) < 0.35:
        return None
    hi = z > 0

    band = m.split("_")[0]
    b_lbl = BAND_LABELS[lang].get(band, band)

    eq_tips = {
        ("Sub_CLR_dB", True): {
            "ko": "초저역(20–80Hz)이 조금 과해요. 베이스·마스터에 30–40Hz 로우컷을 걸고 50–70Hz를 2~3dB 낮춰 정리해 보세요.",
            "en": "Sub bass (20–80Hz) is running heavy. Try a gentle 30–40Hz high-pass on the bass/master and trim 50–70Hz by 2–3 dB.",
            "ja": "超低域(20–80Hz)がやや多めです。ベースやマスターに30–40Hzのローカットを入れ、50–70Hzを2〜3dB下げてみてください。",
            "zh": "超低频(20–80Hz)略显偏重。可以给贝斯或母带加一个 30–40Hz 高通滤波，并在 50–70Hz 衰减 2–3 dB。",
        },
        ("Sub_CLR_dB", False): {
            "ko": "초저역(20–80Hz) 무게감이 부족해요. 킥 서브 레이어를 더하거나 베이스 50–70Hz를 2~3dB 올려 바닥을 채워 보세요.",
            "en": "Sub bass (20–80Hz) feels light. Add a sub layer to the kick or boost 50–70Hz on the bass by 2–3 dB for weight.",
            "ja": "超低域(20–80Hz)の重みが控えめです。キックのサブ帯域を足すか、ベースの50–70Hzを2〜3dB持ち上げてみてください。",
            "zh": "超低频(20–80Hz)下潜略显不足。可以给底鼓叠加一层 Sub 低频，或在贝斯的 50–70Hz 提升 2–3 dB 增加厚重感。",
        },
        ("Bass_CLR_dB", True): {
            "ko": "베이스(80–250Hz)가 웅웅거려요. 100–180Hz를 다이내믹 EQ로 2~3dB 다듬고 킥과 베이스가 겹치지 않게 정리해 보세요.",
            "en": "Bass (80–250Hz) sounds a bit boomy. Tame 100–180Hz by 2–3 dB with dynamic EQ and check kick-bass separation.",
            "ja": "ベース域(80–250Hz)が少し膨らんでいます。100–180HzをダイナミックEQで2〜3dB抑え、キックとの被りを整理するとスッキリします。",
            "zh": "低频(80–250Hz)稍微有点轰头。建议用动态 EQ 在 100–180Hz 压低 2–3 dB，并梳理底鼓与贝斯的频段重叠。",
        },
        ("Bass_CLR_dB", False): {
            "ko": "베이스(80–250Hz)가 다소 얇아요. 100–160Hz를 2dB 보강하거나 따뜻한 새츄레이션으로 저역 배음을 살려 보세요.",
            "en": "Bass (80–250Hz) feels thin. Lift 100–160Hz by ~2 dB or add warm bass saturation to thicken the foundation.",
            "ja": "ベース域(80–250Hz)がやや細めです。100–160Hzを2dBほど補強するか、サチュレーションで低域の倍音を足してみてください。",
            "zh": "低频(80–250Hz)听起来稍显单薄。可以在 100–160Hz 轻提 2 dB，或加一点温暖的饱和染色来增加低频谐波。",
        },
        ("LowMid_CLR_dB", True): {
            "ko": "중저역(250–800Hz)이 살짝 먹먹해요. 기타·패드·리버브의 300–500Hz를 2~3dB 줄이고 리버브에 250Hz 로우컷을 걸어 보세요.",
            "en": "Low-mids (250–800Hz) sound a little muddy. Carve 2–3 dB around 300–500Hz on guitars/pads and high-pass your reverb at 250Hz.",
            "ja": "中低域(250–800Hz)が少しこもっています。ギター・パッド・リバーブの300–500Hzを2〜3dB削り、リバーブに250Hzのローカットを入れると抜けます。",
            "zh": "中低频(250–800Hz)略微发闷。可以在吉他、铺底和混响的 300–500Hz 削减 2–3 dB，并给混响加上 250Hz 高通。",
        },
        ("LowMid_CLR_dB", False): {
            "ko": "중저역(250–800Hz)의 따뜻한 몸통이 비어 있어요. 패드나 기타 바디(300–500Hz)를 1.5~2.5dB 채워주면 사운드가 풍성해져요.",
            "en": "Low-mid warmth (250–800Hz) is a bit scooped. Adding 1.5–2.5 dB around 300–500Hz on pads or guitars will give it body.",
            "ja": "中低域(250–800Hz)の温かみが控えめです。パッドやギターの300–500Hzを1.5〜2.5dB補うと厚みが出ます。",
            "zh": "中低频(250–800Hz)的温暖厚度偏少。在铺底或吉他主体 300–500Hz 补上 1.5–2.5 dB 会更饱满。",
        },
        ("Mid_CLR_dB", True): {
            "ko": "중역(0.8–2.5kHz)에 악기가 몰려 답답할 수 있어요. 1–2kHz 대역을 다이내믹 EQ로 2dB 정도 비워 보컬·기타 자리를 나눠 보세요.",
            "en": "Midrange (0.8–2.5kHz) is crowded. Gently dip 1–2kHz by ~2 dB on backing elements to let the lead breathe.",
            "ja": "中音域(0.8–2.5kHz)が混み合っています。伴奏側の1–2kHzを2dBほど抑えて、ボーカルや主役の居場所を作ってみてください。",
            "zh": "中频(0.8–2.5kHz)乐器堆叠较挤。可以在伴奏的 1–2kHz 用动态 EQ 轻让 2 dB，给主唱或主奏留出呼吸空间。",
        },
        ("Mid_CLR_dB", False): {
            "ko": "중역(0.8–2.5kHz) 중심 존재감이 살짝 뒤로 빠져 있어요. 보컬이나 리드 악기의 1–2kHz를 1.5~2dB 올려 보세요.",
            "en": "Midrange presence (0.8–2.5kHz) sits slightly back. Boost 1–2kHz by 1.5–2 dB on your lead vocal or main synth/guitar.",
            "ja": "中音域(0.8–2.5kHz)の存在感がやや奥まっています。ボーカルやリード楽器の1–2kHzを1.5〜2dB持ち上げてみてください。",
            "zh": "中频(0.8–2.5kHz)主体存在感稍靠后。可以把人声或主奏乐器的 1–2kHz 提亮 1.5–2 dB。",
        },
        ("HighMid_CLR_dB", True): {
            "ko": "고중역(2.5–6kHz)이 귀에 살짝 쏠 수 있어요. 디에서나 3–4.5kHz 다이내믹 EQ로 2~3dB 부드럽게 눌러 보세요.",
            "en": "High-mids (2.5–6kHz) can feel slightly harsh. Smooth out 3–4.5kHz by 2–3 dB with a de-esser or dynamic EQ.",
            "ja": "中高域(2.5–6kHz)が少し耳に刺さりやすい状態です。ディエッサーや3–4.5kHzのダイナミックEQで2〜3dB丸めてみてください。",
            "zh": "中高频(2.5–6kHz)略有点刺耳。建议用齿音消除器或在 3–4.5kHz 用动态 EQ 柔化 2–3 dB。",
        },
        ("HighMid_CLR_dB", False): {
            "ko": "고중역(2.5–6kHz) 윤곽선이 살짝 묻혀 있어요. 보컬이나 기타 어택(3–5kHz)을 1.5~2.5dB 살려주면 선명해져요.",
            "en": "High-mid definition (2.5–6kHz) is tucked in. Lifting 3–5kHz by 1.5–2.5 dB on vocals or guitars will add clarity.",
            "ja": "中高域(2.5–6kHz)の輪郭が控えめです。ボーカルやギターの3–5kHzを1.5〜2.5dB足すとくっきりします。",
            "zh": "中高频(2.5–6kHz)轮廓偏暗。可以在人声或吉他的 3–5kHz 提亮 1.5–2.5 dB 让线条更清晰。",
        },
        ("Air_CLR_dB", True): {
            "ko": "초고역(6–16kHz)이 다소 쨍해요. 8–12kHz 하이쉘프를 2dB 내리거나 테이프 새츄레이션으로 끝단을 부드럽게 다듬어 보세요.",
            "en": "Top-end air (6–16kHz) is a bit sharp. Pull down an 8–12kHz high shelf by ~2 dB or soften with subtle tape saturation.",
            "ja": "超高域(6–16kHz)が少し明るすぎます。8–12kHzのハイシェルフを2dB下げるか、テープサチュレーションで角を取ってみてください。",
            "zh": "超高频(6–16kHz)稍微过亮。可以把 8–12kHz 高架 EQ 压低 2 dB，或用磁带饱和柔化高频毛刺。",
        },
        ("Air_CLR_dB", False): {
            "ko": "초고역(6–16kHz) 개방감이 부족해 살짝 어두워요. 8–12kHz 에어 쉘프를 2~3dB 올리거나 심벌·리버브 쉬머를 열어 보세요.",
            "en": "Top-end air (6–16kHz) feels closed off. Try an 8–12kHz air shelf boost (+2–3 dB) or brighten your reverb shimmer.",
            "ja": "超高域(6–16kHz)の抜けが控えめです。8–12kHzのエアシェルフを2〜3dB上げるか、ハイハットやリバーブの煌めきを足してみてください。",
            "zh": "超高频(6–16kHz)通透感略欠。可以试试在 8–12kHz 提升 2–3 dB 空气感高架，或打开镲片与混响高频。",
        },
    }
    if (m, hi) in eq_tips:
        return eq_tips[(m, hi)][lang]

    if m.endswith("_ICCC") or m.endswith("_SideRatio"):
        too_wide = (m.endswith("_SideRatio") and hi) or (m.endswith("_ICCC") and not hi)
        if band in ("Sub", "Bass"):
            if too_wide:
                return {
                    "ko": f"{b_lbl} 저역이 좌우로 너무 퍼져 위상이 흐려질 수 있어요. 120–150Hz 이하는 M/S EQ로 중앙(모노)에 모아 보세요.",
                    "en": f"{b_lbl} is spreading too wide, which can weaken low-end focus. Try mono-ing Side frequencies below 120–150Hz.",
                    "ja": f"{b_lbl} が左右に広がりすぎています。120–150Hz以下のSide成分をカットして中央(モノラル)にまとめると芯が出ます。",
                    "zh": f"{b_lbl} 左右扩散过宽，容易导致低频发虚。建议用 M/S EQ 把 120–150Hz 以下的侧声道切掉，收拢到正中（单声道）。",
                }[lang]
            return {
                "ko": f"{b_lbl} 저역이 아주 단단하게 중앙에 모여 있어요. 원한다면 120Hz 위쪽 베이스에 미세한 코러스를 살짝 더해 보세요.",
                "en": f"{b_lbl} is tightly centered. If you want more lushness, add subtle stereo chorus only above 120Hz.",
                "ja": f"{b_lbl} がしっかり中央にまとまっています。広がりが欲しい場合は120Hz以上の帯域だけ軽くコーラスを足してみてください。",
                "zh": f"{b_lbl} 居中非常扎实。若想更丰满，可以只在 120Hz 以上给贝斯加一点轻微合唱效果。",
            }[lang]
        if too_wide:
            return {
                "ko": f"{b_lbl} 공간이 기준보다 넓게 퍼져 중심이 약해질 수 있어요. 이미저 폭을 15~20% 줄이고 리드 악기를 중앙에 잡아 보세요.",
                "en": f"{b_lbl} is wider than your reference vibe. Pull stereo width back by 15–20% and anchor your main element in the center.",
                "ja": f"{b_lbl} の広がりが強めで中心が薄くなりがちです。ステレオ幅を15〜20%狭め、主役を中央に据えてみてください。",
                "zh": f"{b_lbl} 声场比参考风格偏宽，中间可能略空。建议把立体声宽度收窄 15–20%，把主奏稳在正中。",
            }[lang]
        return {
            "ko": f"{b_lbl} 공간감이 다소 좁아요. 더블 트래킹·코러스·좌우 패닝이나 M/S EQ로 Side를 1.5~2.5dB 넓혀 보세요.",
            "en": f"{b_lbl} feels a bit narrow. Open up the space with double-tracking, chorus, wider panning, or +1.5–2.5 dB Side EQ.",
            "ja": f"{b_lbl} の空間がやや狭めです。ダブリングやコーラス、広めのパン振り、またはSideを1.5〜2.5dB持ち上げてみてください。",
            "zh": f"{b_lbl} 空间感偏窄。可以通过双轨叠加、合唱、拉开声像或把 Side 提升 1.5–2.5 dB 来打开宽度。",
        }[lang]

    if m.endswith("_ModDepth_dB") or m == "Global_ModDepth_dB":
        if hi:
            return {
                "ko": f"{b_lbl if band != 'Global' else '전체 사운드'}의 강약 낙차가 커서 소리가 조금 성기게 들려요. 버스 컴프레서(2:1, GR 2~3dB)나 패드·리버브로 빈틈을 이어 보세요.",
                "en": "Dynamic gaps are wide, making the mix feel a bit sparse. Try gentle bus glue compression (2:1, 2–3 dB GR) or a subtle pad/reverb bed.",
                "ja": "強弱の落差が大きく少し隙間が目立ちます。バスコンプ(2:1・GR 2〜3dB)で馴染ませるか、パッドやリバーブで空間を繋いでみてください。",
                "zh": "声音强弱起伏较大，听感略显稀疏。可以用总线压缩(2:1，压限 2–3 dB)粘合，或加一层柔和铺底/混响填补空隙。",
            }[lang]
        return {
            "ko": "잔향이나 압축이 꽉 차서 소리가 뭉개질 수 있어요. 리버브 Decay/Wet을 줄이거나 컴프레서 릴리즈를 짧게 풀어 숨구멍을 만들어 보세요.",
            "en": "Sustain or compression is very dense, which can blur detail. Shorten reverb decay/wet mix or ease up compression release to let it breathe.",
            "ja": "残響やコンプが詰まり気味で輪郭がぼやけやすいです。リバーブのDecay/Wetを下げるか、コンプのリリースを短くして余白を作ってみてください。",
            "zh": "残响或压缩过满，容易让轮廓发糊。可以调低混响 Decay/Wet 比例，或缩短压缩释放时间留出呼吸空间。",
        }[lang]

    if m in ("Crest_P95_dB", "Peak_to_RMS_dB"):
        if hi:
            return {
                "ko": "순간 피크가 뾰족하게 튀고 있어요. 드럼/마스터 버스에 소프트 클리퍼나 빠른 어택(5–10ms) 컴프레서로 2~3dB 다듬어 보세요.",
                "en": "Transient peaks are poking out sharply. Tame 2–3 dB on the drum or master bus with a soft clipper or fast-attack (5–10ms) compressor.",
                "ja": "瞬間的なピークが飛び出しています。ドラムやマスターにソフトクリッパー、または速めのアタック(5–10ms)のコンプで2〜3dB整えてみてください。",
                "zh": "瞬态峰值冒头较尖锐。建议在鼓组或总线上加软削波器(Soft Clipper)或快启动(5–10ms)压缩削平 2–3 dB。",
            }[lang]
        return {
            "ko": "타격감(펀치)이 다소 눌려 있어요. 드럼 버스 컴프레서 어택을 20–35ms로 늦추거나 Transient Shaper로 어택을 살려 보세요.",
            "en": "Punch feels a bit squashed. Slow down your drum bus compressor attack to 20–35ms or nudge attacks back with a transient shaper.",
            "ja": "アタック感(パンチ)が少し潰れ気味です。ドラムコンプのアタックを20–35msに遅らせるか、トランジェントシェイパーで輪郭を戻してみてください。",
            "zh": "打击感(Punch)被压得有点扁。可以把鼓组压缩启动时间放慢到 20–35ms，或用瞬态塑形器找回敲击轮廓。",
        }[lang]

    if m.endswith("_Flatness"):
        if hi:
            return {
                "ko": f"{b_lbl}에 노이즈·디스토션 밀도가 높아요. 퍼즈 게인이나 리버브 고역 거칠기를 살짝만 낮추면 더 깔끔해져요.",
                "en": f"{b_lbl} has heavy fuzz/noise density. Dialing back distortion gain or harsh upper harmonics slightly will improve clarity.",
                "ja": f"{b_lbl} の歪み・ノイズ密度が高めです。ファズのゲインや高域のザラつきを少し抑えると聴きやすくなります。",
                "zh": f"{b_lbl} 的失真与噪感密度偏高。稍微收一点法兹增益或柔化高频毛刺会让整体更耐听。",
            }[lang]
        return {
            "ko": f"{b_lbl} 질감이 기준보다 매끈해요. 아날로그 테이프/튜브 새츄레이션이나 은은한 질감 레이어를 얹어 보세요.",
            "en": f"{b_lbl} is smoother than your reference vibe. Adding light tape/tube saturation or subtle texture layers will give it character.",
            "ja": f"{b_lbl} の質感が基準より滑らかです。テープ/チューブ系サチュレーションや繊細なノイズレイヤーを足すと雰囲気が出ます。",
            "zh": f"{b_lbl} 质感比参考风格偏光滑。叠加轻度磁带/电子管饱和或细腻的环境噪层会更有氛围。",
        }[lang]

    if m in ("Percussive_Ratio", "Spectral_Flux"):
        if hi:
            return {
                "ko": "타악·리듬 어택 비중이 높아요. 드럼 버스 볼륨을 1.5~2dB 낮추거나 화성 패드·리버브로 부드럽게 감싸 보세요.",
                "en": "Percussive energy is quite forward. Lowering the drum bus by 1.5–2 dB or blending more harmonic pad will smooth the vibe.",
                "ja": "打楽器・アタックの主張が強めです。ドラムバスを1.5〜2dB下げるか、パッドやリバーブで柔らかく包んでみてください。",
                "zh": "打击乐和瞬态占比偏高。可以把鼓组总线压低 1.5–2 dB，或用和声铺底与混响柔和包裹。",
            }[lang]
        return {
            "ko": "리듬 어택과 추진력이 다소 약해요. 킥·스네어·하이햇의 존재감을 살짝 올리면 곡 흐름이 살아나요.",
            "en": "Rhythmic push feels slightly soft. Bringing up kick/snare/hat definition will give the track more forward motion.",
            "ja": "リズムの推進力がやや控えめです。キック・スネア・ハイハットの存在感を少し上げるとノリが出ます。",
            "zh": "节奏推进感略弱。稍微提升底鼓、军鼓和踩镲的清晰度会让律动更活络。",
        }[lang]

    if m == "Harmonic_Change_Rate":
        if hi:
            return {
                "ko": "코드·화성 변화가 기준보다 잦아 다소 바쁘게 들릴 수 있어요. 패드나 지속음(드론) 레이어로 화성 전환을 부드럽게 이어 보세요.",
                "en": "Harmonic changes happen faster than your reference vibe. A sustained pad or reverb wash can glue chord transitions together.",
                "ja": "コード・和声の切り替わりが基準より速めです。持続パッドやリバーブを重ねると展開が滑らかに馴染みます。",
                "zh": "和弦与和声切换比参考风格更频繁。叠加一层持续音铺底或混响，可以让和声过渡更顺滑自然。",
            }[lang]
        return {
            "ko": "코드 진행이나 화성 변화가 단조롭게 머물러 있어요. 브릿지·코러스에 서브 코드 변화나 신스·기타 보이싱 레이어를 더해 보세요.",
            "en": "Harmonic movement stays quite static compared to your reference. Try adding subtle chord voicings or counter-melody layers.",
            "ja": "和声の動きがやや単調に留まっています。サビや展開部にコードのボイシング変化や裏メロのレイヤーを足してみてください。",
            "zh": "和声进行偏静态单一。可以在桥段或副歌加入和弦转位变化、吉他织体或副旋律层次。",
        }[lang]

    if m == "Spectral_Entropy":
        if hi:
            return {
                "ko": "여러 주파수에 악기·노이즈 레이어가 매우 빼곡해요. 불필요한 더블링이나 겹치는 패드 대역을 EQ로 정리하면 선명해져요.",
                "en": "The spectrum is very dense with overlapping layers. Carving space in competing pads or noise layers will restore focus.",
                "ja": "広い帯域に音色レイヤーが密集しています。重なり合うパッドやノイズ帯域をEQで整理すると輪郭が出ます。",
                "zh": "多个频段的音色和噪层非常密集。用 EQ 清理彼此打架的铺底或多余叠轨会让画面更清晰。",
            }[lang]
        return {
            "ko": "음색 레이어가 기준보다 단순·미니멀해요. 배음이 풍부한 코러스 기타·아날로그 신스 패드·은은한 공간 레이어를 보태 보세요.",
            "en": "Timbral layering is sparser than your reference vibe. Blending a warm harmonic pad, chorus guitar, or subtle analog saturation can enrich it.",
            "ja": "音色のレイヤーが基準よりシンプルです。倍音豊かなシンセパッドやコーラスギター、繊細な空間レイヤーを重ねてみてください。",
            "zh": "音色层次比参考风格偏简洁。可以叠加泛音丰富的合成器铺底、合唱吉他或轻薄的空间氛围层。",
        }[lang]

    return None


# ==============================================================================
# Stage 1 Deep Coach Helpers:
#   - Mix vs. Arrangement Cross-Diagnosis (EQ Cut vs. Missing Layer)
#   - Arrangement Energy Arc & Build-up Analysis
#   - Low-End Phase / Mono Compatibility Guard
# ==============================================================================
COACH_BADGES = {
    "ko": {"mix": "🎛️ 믹싱", "arrangement": "🎹 편곡·레이어", "phase": "⚠️ 위상·모노"},
    "en": {"mix": "🎛️ Mixing", "arrangement": "🎹 Arrangement", "phase": "⚠️ Phase & Mono"},
    "ja": {"mix": "🎛️ ミックス", "arrangement": "🎹 編曲・レイヤー", "phase": "⚠️ 位相・モノ"},
    "zh": {"mix": "🎛️ 混音", "arrangement": "🎹 编曲与织体", "phase": "⚠️ 相位与单声道"},
}


def classify_and_format_tip(
    dev: Dict, exc_map: Dict[str, float], lang: str = "ko"
) -> Optional[Dict[str, str]]:
    """
    Cross-diagnose whether a spectral/dynamic deviation is primarily a Mixing (EQ/Comp) issue
    or an Arrangement/Layering gap by cross-checking Spectral_Entropy, SideRatio, Percussive_Ratio,
    and Harmonic_Change_Rate.
    """
    lang = lang if lang in ("ko", "en", "ja", "zh") else "ko"
    m = dev["metric"]
    z = float(dev["z_excess"])
    if abs(z) < 0.35:
        return None

    hi = z > 0
    band = m.split("_")[0]
    ent_z = float(exc_map.get("Spectral_Entropy", 0.0))
    perc_z = float(exc_map.get("Percussive_Ratio", 0.0))
    hcdf_z = float(exc_map.get("Harmonic_Change_Rate", 0.0))
    side_z = float(exc_map.get(f"{band}_SideRatio", 0.0))

    # 1) Low-end phase / mono risk
    if band in ("Sub", "Bass") and (
        (m.endswith("_ICCC") and not hi) or (m.endswith("_SideRatio") and hi)
    ):
        txt = translate_mixing_tip(dev, lang)
        if not txt:
            return None
        return {
            "category": "phase",
            "badge": COACH_BADGES[lang]["phase"],
            "text": txt,
            "metric": m,
        }

    # 2) Mix vs. Arrangement cross-check on band deficits
    if m.endswith("_CLR_dB") and not hi:
        # Sub / Bass deficit
        if band in ("Sub", "Bass"):
            if ent_z < -0.35 or perc_z < -0.35:
                txt = {
                    "ko": "저역(20–250Hz) 에너지와 레이어 밀도가 함께 비어 있어요. EQ 부스트만으로는 한계가 있으니 베이스 라인이나 킥 서브 레이어 자체를 보태 곡 바닥을 채워 보세요.",
                    "en": "Low-end (20–250Hz) level and layer density are both sparse. Instead of heavy EQ boosting alone, add a dedicated sub-bass line or kick sub layer to anchor the track.",
                    "ja": "低域(20–250Hz)の音量とレイヤー密度がどちらも薄めです。EQブーストだけに頼らず、ベースラインやキックのサブ層そのものを足して土台を固めてみてください。",
                    "zh": "低频(20–250Hz)能量与层次密度同时偏空。单靠 EQ 硬提效果有限，建议直接补一层低音贝斯线或底鼓 Sub 层来托住底部。",
                }[lang]
                return {"category": "arrangement", "badge": COACH_BADGES[lang]["arrangement"], "text": txt, "metric": m}
            txt = {
                "ko": "악기 밀도는 충분하지만 저역(20–250Hz) 볼륨이 기준보다 빠져 있어요. 베이스·킥의 로우컷이 너무 높지 않은지 확인하고 60–150Hz를 2~3dB 살려 보세요.",
                "en": "Layer density is already solid, so this looks like a mix balance issue. Check that your high-pass filters aren't cutting too high and lift 60–150Hz on kick/bass by 2–3 dB.",
                "ja": "楽器の密度は十分なのでミックスバランスの影響が大きそうです。ベースやキックのローカットが高すぎないか確認し、60–150Hzを2〜3dB持ち上げてみてください。",
                "zh": "编曲层次已经足够，更像是混音平衡问题。检查贝斯和底鼓的高通滤波是否切得太高，并在 60–150Hz 适度回补 2–3 dB。",
            }[lang]
            return {"category": "mix", "badge": COACH_BADGES[lang]["mix"], "text": txt, "metric": m}

        # LowMid / Mid deficit
        if band in ("LowMid", "Mid"):
            if ent_z < -0.35 or side_z < -0.45:
                txt = {
                    "ko": "중저역~중역(250Hz–2.5kHz) 볼륨과 음색 밀도가 같이 얇아요. EQ보다 따뜻한 신스 패드·리듬 기타 코드·코러스 레이어를 한 겹 더 얹는 편곡 보강이 훨씬 효과적이에요.",
                    "en": "Low-mid/midrange (250Hz–2.5kHz) is both quiet and spectrally sparse. Adding a warm synth pad, rhythm guitar chord layer, or doubled harmony will fill it out far better than EQ alone.",
                    "ja": "中低域〜中音域(250Hz–2.5kHz)の音量と密度がともに薄めです。EQだけで補うより、温かいシンセパッドやリズムギターのコード層を1枚重ねる編曲が効果的です。",
                    "zh": "中低频到中频(250Hz–2.5kHz)音量和频谱密度同时偏薄。相比直接拉 EQ，补一层温暖的合成器铺底、节奏吉他和弦或和声叠轨会饱满得多。",
                }[lang]
                return {"category": "arrangement", "badge": COACH_BADGES[lang]["arrangement"], "text": txt, "metric": m}
            txt = {
                "ko": "음색 레이어는 이미 충분히 채워져 있는데 중저역~중역(250Hz–2.5kHz)만 움푹 빠져 있어요. 과도한 EQ 컷이나 V자 믹싱을 조금 풀어 300Hz–1.5kHz 몸통을 1.5~2.5dB 되살려 보세요.",
                "en": "Your arrangement already has dense layers, yet the 250Hz–2.5kHz body is scooped out. Ease back on aggressive EQ cuts and restore 1.5–2.5 dB around 300Hz–1.5kHz.",
                "ja": "音色レイヤーは十分に入っていますが、250Hz–2.5kHz帯だけが凹んでいます。過度なEQカットを少し緩め、300Hz–1.5kHzの芯を1.5〜2.5dB戻してみてください。",
                "zh": "编曲织体本身已经挺满，只是 250Hz–2.5kHz 被挖空了。建议放宽过度的 EQ 削减，在 300Hz–1.5kHz 回补 1.5–2.5 dB 恢复厚度。",
            }[lang]
            return {"category": "mix", "badge": COACH_BADGES[lang]["mix"], "text": txt, "metric": m}

        # HighMid deficit
        if band == "HighMid" and (ent_z < -0.35 or hcdf_z < -0.35):
            txt = {
                "ko": "고중역(2.5–6kHz) 중심 존재감과 화성 움직임이 함께 얌전해요. 보컬·리드 신스·아르페지오 같은 전면 포커스 레이어를 더하면 곡의 윤곽이 훨씬 선명해져요.",
                "en": "High-mid (2.5–6kHz) presence and harmonic motion are both subdued. Adding a foreground focus layer (lead synth, vocal double, or upper arpeggio) will sharpen the song's focus.",
                "ja": "中高域(2.5–6kHz)の存在感と和声の動きが控えめです。ボーカル・リードシンセ・高音アルペジオなど前面の主役レイヤーを足すと輪郭が際立ちます。",
                "zh": "中高频(2.5–6kHz)存在感与和声动态都偏内敛。叠加一条主奏合成器、人声或高音琶音等前景层次，能让整首歌更有焦点。",
            }[lang]
            return {"category": "arrangement", "badge": COACH_BADGES[lang]["arrangement"], "text": txt, "metric": m}

    # 3) Standard arrangement metrics vs mixing metrics
    txt = translate_mixing_tip(dev, lang)
    if not txt:
        return None
    cat = "arrangement" if m in ("Harmonic_Change_Rate", "Spectral_Entropy", "Percussive_Ratio") else "mix"
    return {
        "category": cat,
        "badge": COACH_BADGES[lang][cat],
        "text": txt,
        "metric": m,
    }


def analyze_arrangement_arc(
    A_demo: np.ndarray,
    rms: np.ndarray,
    active_mask: np.ndarray,
    duration: float,
    metric_names: List[str],
    lang: str = "ko",
) -> Dict:
    """Evaluate song-wide arrangement progression (energy lift, early saturation, section contrast)."""
    lang = lang if lang in ("ko", "en", "ja", "zh") else "ko"
    act_rms = rms[active_mask]
    act_A = A_demo[active_mask]
    n_act = len(act_rms)

    rms_db = 20.0 * np.log10(act_rms + EPS)
    energy_contrast_db = float(np.percentile(rms_db, 90) - np.percentile(rms_db, 10)) if n_act >= 2 else 0.0

    ent_std = 0.0
    early_ent = late_ent = 0.0
    if "Spectral_Entropy" in metric_names and n_act >= 2:
        ei = metric_names.index("Spectral_Entropy")
        act_ent = act_A[:, ei]
        ent_std = float(np.std(act_ent))
    else:
        act_ent = np.zeros(n_act, dtype=np.float32)

    peak_rms = float(np.max(act_rms) + EPS)
    if n_act >= 6:
        t1 = max(1, n_act // 3)
        t2 = max(t1 + 1, (2 * n_act) // 3)
        early_pct = round(100.0 * float(np.mean(act_rms[:t1])) / peak_rms, 1)
        mid_pct = round(100.0 * float(np.mean(act_rms[t1:t2])) / peak_rms, 1)
        late_pct = round(100.0 * float(np.mean(act_rms[t2:])) / peak_rms, 1)
        early_ent = float(np.mean(act_ent[:t1]))
        late_ent = float(np.mean(act_ent[t1:]))
    else:
        mean_pct = round(100.0 * float(np.mean(act_rms)) / peak_rms, 1) if n_act else 0.0
        early_pct = mid_pct = late_pct = mean_pct

    if duration < 40.0 or n_act < 6:
        status = "short"
        title = {
            "ko": "짧은 클립 · 전개 분석 제한",
            "en": "Short Clip · Limited Arc View",
            "ja": "短いクリップ・展開分析は参考値",
            "zh": "片段较短 · 仅作参考",
        }[lang]
        summary = {
            "ko": f"곡 길이가 짧아 전체 편곡 기승전결 평가는 제한적입니다. (구간 에너지 낙차 {energy_contrast_db:.1f} dB)",
            "en": f"Track is under 40s, so full-song arrangement arc evaluation is limited. (Energy contrast: {energy_contrast_db:.1f} dB)",
            "ja": f"40秒未満のため曲全体の展開評価は参考値です。（区間エネルギー差 {energy_contrast_db:.1f} dB）",
            "zh": f"音频短于 40 秒，暂无法完整评估全曲起承转合。（当前能量起伏 {energy_contrast_db:.1f} dB）",
        }[lang]
    elif energy_contrast_db < 3.5 and ent_std < 0.035:
        status = "flat"
        title = {
            "ko": "전개 낙차가 평탄함 (빌드업 여지)",
            "en": "Flat Energy Arc (Build-Up Opportunity)",
            "ja": "展開の起伏が平坦（ビルドアップ余地あり）",
            "zh": "能量起伏偏平（可加强副歌张力）",
        }[lang]
        summary = {
            "ko": f"본편 에너지 낙차가 {energy_contrast_db:.1f} dB로 일정해 벌스→후렴에서 터지는 맛이 약할 수 있어요. 벌스에서 악기 1~2개를 덜어내거나 후렴 직전에 필터·리버브 오토메이션으로 낙차를 만들어 보세요.",
            "en": f"Active energy contrast is only {energy_contrast_db:.1f} dB with steady layer density, so chorus lifts may feel muted. Try stripping 1–2 elements in the verse or adding a filter/reverb swell before the hook.",
            "ja": f"本編のエネルギー差が {energy_contrast_db:.1f} dB と平坦で、Aメロ→サビの爆発力が控えめになりがちです。Aメロで楽器を1〜2本抜くか、サビ前にフィルター・リバーブで溜めを作ってみてください。",
            "zh": f"正片能量起伏仅 {energy_contrast_db:.1f} dB 且织体变化很小，主歌到副歌的爆发对比可能偏弱。试试在主歌拿掉 1–2 件乐器，或在进副歌前加滤波/混响铺垫拉开落差。",
        }[lang]
    elif early_pct >= 92.0 and early_pct >= late_pct + 4.0 and early_ent >= late_ent - 0.005:
        status = "front_loaded"
        title = {
            "ko": "초반 레이어 포화 (후반 빌드업 여유 부족)",
            "en": "Front-Loaded Layers (Less Late Headroom)",
            "ja": "序盤からレイヤー飽和（後半の伸び代少なめ）",
            "zh": "前段织体偏满（后半段推进空间偏小）",
        }[lang]
        summary = {
            "ko": f"초반부({early_pct:.0f}%)부터 이미 최대치에 가까운 에너지·레이어가 쏟아져 후반부({late_pct:.0f}%)에 힘이 빠질 수 있어요. 초반 패드나 하이햇을 한 단계 아껴두었다가 후반 클라이맥스에 열어 보세요.",
            "en": f"The opening third ({early_pct:.0f}% energy) already hits near-peak density while the final third sits at {late_pct:.0f}%. Holding back a pad, cymbal, or guitar layer for the final chorus can create a stronger climax.",
            "ja": f"序盤（{early_pct:.0f}%）から最大級の密度で鳴っており、後半（{late_pct:.0f}%）にかけて勢いが落ち着きがちです。序盤のパッドやハイハットを少し抑え、終盤のクライマックスで開くと劇的になります。",
            "zh": f"前三分之一（能量 {early_pct:.0f}%）就已经接近满配，导致后段（{late_pct:.0f}%）略显乏力。可以把部分铺底、镲片或吉他叠轨留到最后一段副歌再打开。",
        }[lang]
    elif energy_contrast_db > 13.5:
        status = "fragmented"
        title = {
            "ko": "구간 간 에너지 낙차가 매우 큼",
            "en": "Wide Dynamic Drops Between Sections",
            "ja": "セクション間の音量落差が非常に大きい",
            "zh": "段落间能量落差极大",
        }[lang]
        summary = {
            "ko": f"본편 에너지 낙차가 {energy_contrast_db:.1f} dB로 매우 큽니다. 의도한 포스트락식 극적 대비라면 좋지만, 전환이 뚝 끊긴다면 리버브 테일·앰비언트 패드로 연결부를 이어 보세요.",
            "en": f"Active energy contrast is very wide ({energy_contrast_db:.1f} dB). Great if intentional post-rock contrast, otherwise bridge abrupt drops with reverb tails or sustained pads.",
            "ja": f"本編のエネルギー差が {energy_contrast_db:.1f} dB と非常に大きめです。ポストロック的な劇的対比なら魅力ですが、繋がりが途切れる場合はリバーブ残響やパッドで橋渡ししてみてください。",
            "zh": f"正片能量起伏高达 {energy_contrast_db:.1f} dB。如果是刻意设计的后摇式极致对比很棒；若衔接略显生硬，可用混响拖尾或持续铺底顺滑过渡。",
        }[lang]
    else:
        status = "healthy"
        title = {
            "ko": "편곡 전개 · 에너지 아크 안정적",
            "en": "Healthy Arrangement & Energy Arc",
            "ja": "編曲展開・エネルギー推移が良好",
            "zh": "编曲推进与能量曲线均衡",
        }[lang]
        summary = {
            "ko": f"본편 에너지 낙차 {energy_contrast_db:.1f} dB (초반 {early_pct:.0f}% → 중반 {mid_pct:.0f}% → 후반 {late_pct:.0f}%)로 구간 대비와 빌드업 흐름이 자연스럽게 잡혀 있어요.",
            "en": f"Solid {energy_contrast_db:.1f} dB dynamic contrast across sections (Early {early_pct:.0f}% → Mid {mid_pct:.0f}% → Late {late_pct:.0f}%) with natural build-up.",
            "ja": f"本編エネルギー差 {energy_contrast_db:.1f} dB（序盤 {early_pct:.0f}% → 中盤 {mid_pct:.0f}% → 終盤 {late_pct:.0f}%）で、セクション間の抑揚が自然に作れています。",
            "zh": f"正片能量起伏 {energy_contrast_db:.1f} dB（前段 {early_pct:.0f}% → 中段 {mid_pct:.0f}% → 后段 {late_pct:.0f}%），段落对比与递进非常自然。",
        }[lang]

    return {
        "status": status,
        "title": title,
        "summary": summary,
        "energy_contrast_db": round(energy_contrast_db, 1),
        "early_pct": early_pct,
        "mid_pct": mid_pct,
        "late_pct": late_pct,
        "ent_std": round(ent_std, 3),
    }


def analyze_low_end_phase(
    A_demo: np.ndarray,
    times: np.ndarray,
    active_mask: np.ndarray,
    metric_names: List[str],
    lang: str = "ko",
) -> Dict:
    """Scan all active windows for Sub/Bass stereo phase cancellation & mono collapse risk."""
    lang = lang if lang in ("ko", "en", "ja", "zh") else "ko"
    sub_i = metric_names.index("Sub_ICCC") if "Sub_ICCC" in metric_names else -1
    bass_i = metric_names.index("Bass_ICCC") if "Bass_ICCC" in metric_names else -1
    if sub_i < 0 or bass_i < 0:
        return {"severity": "good", "min_iccc": 1.0, "worst_time": 0.0, "worst_start_sec": 0, "title": "", "message": ""}

    act_idx = np.where(active_mask)[0]
    if len(act_idx) == 0:
        act_idx = np.arange(len(times))

    sub_vals = A_demo[act_idx, sub_i]
    bass_vals = A_demo[act_idx, bass_i]
    low_min = np.minimum(sub_vals, bass_vals)

    w_pos = int(np.argmin(low_min))
    w_idx = int(act_idx[w_pos])
    min_iccc = float(low_min[w_pos])
    worst_time = float(times[w_idx])
    worst_start_sec = max(0, int(round(worst_time - 4.0)))
    worst_band = "Sub" if float(sub_vals[w_pos]) <= float(bass_vals[w_pos]) else "Bass"
    b_lbl = BAND_LABELS[lang][worst_band]
    n_risk = int(np.sum(low_min < 0.15))

    if min_iccc < 0.0:
        severity = "critical"
        title = {
            "ko": f"저역 역위상(모노 상쇄) 위험 감지 ({fmt_mmss(worst_time)})",
            "en": f"Low-End Phase Cancellation Risk ({fmt_mmss(worst_time)})",
            "ja": f"低域の逆位相（モノラル打消し）リスク検出 ({fmt_mmss(worst_time)})",
            "zh": f"检测到低频反相（单声道抵消）风险 ({fmt_mmss(worst_time)})",
        }[lang]
        message = {
            "ko": f"{fmt_mmss(worst_time)} 부근에서 {b_lbl} 위상 상관도가 {min_iccc:+.2f}까지 떨어졌습니다 (위험 구간 {n_risk}곳). 클럽·폰 스피커 같은 모노 환경에서 저음이 푹 꺼질 수 있으니 120–150Hz 이하는 M/S EQ로 모노 정렬하세요.",
            "en": f"Around {fmt_mmss(worst_time)}, {b_lbl} correlation drops to {min_iccc:+.2f} ({n_risk} risky windows). Bass may vanish on mono speakers/phones — mono-sum frequencies below 120–150Hz.",
            "ja": f"{fmt_mmss(worst_time)} 付近で {b_lbl} の位相相関が {min_iccc:+.2f} まで低下しています（要注意 {n_risk}区間）。スマホやクラブのモノラル再生で低音が消える恐れがあるため、120–150Hz以下をモノラル化してください。",
            "zh": f"在 {fmt_mmss(worst_time)} 附近，{b_lbl} 相位相关性降至 {min_iccc:+.2f}（共 {n_risk} 处风险段）。在手机或俱乐部单声道回放时低频可能明显抵消，建议用 M/S EQ 将 120–150Hz 以下收为单声道。",
        }[lang]
    elif min_iccc < 0.20:
        severity = "warning"
        title = {
            "ko": f"저역 스테레오 폭이 다소 넓음 ({fmt_mmss(worst_time)})",
            "en": f"Wide Low-End Stereo Image ({fmt_mmss(worst_time)})",
            "ja": f"低域のステレオ幅がやや広め ({fmt_mmss(worst_time)})",
            "zh": f"低频立体声宽度偏宽 ({fmt_mmss(worst_time)})",
        }[lang]
        message = {
            "ko": f"{fmt_mmss(worst_time)} 부근 {b_lbl} 위상 상관도가 {min_iccc:+.2f}로 낮아 저역 펀치가 흐려질 수 있어요. 베이스·리버브의 120Hz 이하 Side 성분을 살짝 정리해 보세요.",
            "en": f"Near {fmt_mmss(worst_time)}, {b_lbl} correlation dips to {min_iccc:+.2f}, which can soften low-end punch. Try trimming Side energy below 120Hz on bass or reverb.",
            "ja": f"{fmt_mmss(worst_time)} 付近の {b_lbl} 位相相関が {min_iccc:+.2f} と低めで、低音の芯がぼやけやすいです。ベースやリバーブの120Hz以下のSide成分を軽く抑えてみてください。",
            "zh": f"{fmt_mmss(worst_time)} 附近 {b_lbl} 相位相关性降至 {min_iccc:+.2f}，可能削弱低频凝聚力。建议适当削减贝斯或混响 120Hz 以下的侧声道成分。",
        }[lang]
    else:
        severity = "good"
        title = {
            "ko": "저역 위상 · 모노 호환성 양호",
            "en": "Clean Low-End Phase & Mono Compatibility",
            "ja": "低域の位相・モノラル互換性は良好",
            "zh": "低频相位与单声道兼容性良好",
        }[lang]
        message = {
            "ko": f"전 구간 초저역·베이스 최소 위상 상관도가 {min_iccc:+.2f}로 안정적입니다. 모노 스피커에서도 저음이 단단하게 유지됩니다.",
            "en": f"Minimum Sub/Bass phase correlation stays healthy at {min_iccc:+.2f} across the track — low-end translates cleanly to mono playback.",
            "ja": f"全区間で超低域・ベースの最小位相相関は {min_iccc:+.2f} と安定しており、モノラル再生でも低音がしっかり残ります。",
            "zh": f"全曲超低频与低频最小相位相关性保持在 {min_iccc:+.2f}，在单声道音箱或手机外放上也能保持扎实低频。",
        }[lang]

    return {
        "severity": severity,
        "min_iccc": round(min_iccc, 2),
        "worst_time": worst_time,
        "worst_start_sec": worst_start_sec,
        "worst_band": worst_band,
        "problem_count": n_risk,
        "title": title,
        "message": message,
    }


# ==============================================================================
# Stage 0: Leak-Proof Stereo Audio Loading & Normalization
# ==============================================================================
def measure_loudness_lufs(y: np.ndarray, sr: int = SR) -> float:
    """Measure integrated loudness (LUFS) before normalization for Auto-Level playback."""
    if HAS_PYLN:
        try:
            meter = pyln.Meter(sr)
            loudness = float(meter.integrated_loudness(y.T))
            if np.isfinite(loudness) and loudness > -70.0:
                return float(np.clip(loudness, -60.0, 0.0))
        except Exception:
            pass
    rms = float(np.sqrt(np.mean(y ** 2) + EPS))
    est = float(20.0 * np.log10(rms + EPS) - 0.691)
    return float(np.clip(est, -60.0, 0.0))


def compute_auto_volume(
    orig_lufs: Optional[float], target_lufs: float = -16.0
) -> Tuple[float, float]:
    """
    Compute HTML5 audio.volume (0.15..1.0) and applied attenuation (dB) to level loud tracks
    down to target_lufs without boosting (CORS-safe attenuation-only ReplayGain).
    """
    if orig_lufs is None or not np.isfinite(float(orig_lufs)):
        return 1.0, 0.0
    diff_db = float(target_lufs) - float(orig_lufs)
    if diff_db >= 0.0:
        return 1.0, 0.0
    vol = float(np.clip(10.0 ** (diff_db / 20.0), 0.15, 1.0))
    applied_db = round(float(20.0 * np.log10(vol)), 1)
    return round(vol, 3), applied_db


def normalize_loudness(y: np.ndarray, sr: int = SR, target_lufs: float = -14.0) -> np.ndarray:
    if HAS_PYLN:
        try:
            meter = pyln.Meter(sr)
            loudness = meter.integrated_loudness(y.T)
            if np.isfinite(loudness) and loudness > -70.0:
                with warnings.catch_warnings():
                    warnings.filterwarnings("ignore", message="Possible clipped samples", category=UserWarning)
                    y = pyln.normalize.loudness(y.T, loudness, target_lufs).T
        except Exception:
            pass
    else:
        rms = np.sqrt(np.mean(y ** 2) + EPS)
        target_rms = 10.0 ** (target_lufs / 20.0)
        y = y * (target_rms / rms)

    peak = np.max(np.abs(y))
    if peak > 0.95:
        y = y * (0.95 / peak)
    return y.astype(np.float32)


def apply_16khz_lpf(y: np.ndarray, sr: int = SR) -> np.ndarray:
    sos = signal.butter(6, 16000.0, btype="low", fs=sr, output="sos")
    return signal.sosfiltfilt(sos, y, axis=1).astype(np.float32)


def _find_ffmpeg_exe() -> Optional[str]:
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg  # type: ignore
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def _decode_via_ffmpeg_to_stereo(path: Path, sr: int = SR) -> np.ndarray:
    exe = _find_ffmpeg_exe()
    if not exe:
        raise RuntimeError("ffmpeg not available for decoding this audio format (.m4a/AAC)")
    with tempfile.TemporaryDirectory() as td:
        wav_p = Path(td) / "decoded.wav"
        cmd = [
            exe, "-y", "-hide_banner", "-loglevel", "error",
            "-i", str(path), "-ar", str(sr), "-ac", "2", "-f", "wav", str(wav_p),
        ]
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=25)
        if proc.returncode != 0 or not wav_p.exists() or wav_p.stat().st_size < 1000:
            raise RuntimeError(f"ffmpeg decode failed ({proc.returncode})")
        y_sf, _ = sf.read(str(wav_p), dtype="float32", always_2d=True)
        return y_sf.T


def load_audio_stereo(
    path: Path, max_sec: Optional[float] = None, return_lufs: bool = False
):
    y = None
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            y, _ = librosa.load(str(path), sr=SR, mono=False)
    except Exception:
        y = _decode_via_ffmpeg_to_stereo(path, sr=SR)
    if y.ndim == 1:
        y = np.vstack([y, y])
    elif y.shape[0] > 2:
        y = y[:2]

    mid = 0.5 * (y[0] + y[1])
    _, idx = librosa.effects.trim(mid, top_db=42)
    if idx[1] - idx[0] > SR * 2:
        y = y[:, idx[0]:idx[1]]

    if max_sec is not None:
        max_samples = int(max_sec * SR)
        if y.shape[1] > max_samples:
            start = (y.shape[1] - max_samples) // 2
            y = y[:, start:start + max_samples]

    orig_lufs = measure_loudness_lufs(y, SR)
    y = apply_16khz_lpf(y, SR)
    y_norm = normalize_loudness(y, SR)
    if return_lufs:
        return y_norm, orig_lufs
    return y_norm


def load_30s_3point_stereo(
    path: Path, seg_sec: float = 10.0, return_lufs: bool = False
):
    try:
        info = sf.info(str(path))
        dur = float(info.duration)
    except Exception:
        return load_audio_stereo(path, max_sec=30.0, return_lufs=return_lufs)

    if dur <= seg_sec * 3.0 + 4.0:
        return load_audio_stereo(path, max_sec=30.0, return_lufs=return_lufs)

    chunks = []
    fade_n = int(0.05 * SR)
    for frac in (0.25, 0.50, 0.75):
        offset = max(0.0, min(dur - seg_sec - 0.5, dur * frac - 0.5 * seg_sec))
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                seg, _ = librosa.load(str(path), sr=SR, mono=False, offset=offset, duration=seg_sec)
        except Exception:
            return load_audio_stereo(path, max_sec=30.0, return_lufs=return_lufs)
        if seg.size == 0:
            continue
        if seg.ndim == 1:
            seg = np.vstack([seg, seg])
        elif seg.shape[0] > 2:
            seg = seg[:2]
        chunks.append(seg.astype(np.float32))

    if not chunks:
        return load_audio_stereo(path, max_sec=30.0, return_lufs=return_lufs)

    y = chunks[0]
    for nxt in chunks[1:]:
        f = min(fade_n, y.shape[1] // 4, nxt.shape[1] // 4)
        if f > 8:
            w = np.linspace(0.0, 1.0, f, dtype=np.float32)[None, :]
            blend = y[:, -f:] * (1.0 - w) + nxt[:, :f] * w
            y = np.hstack([y[:, :-f], blend, nxt[:, f:]])
        else:
            y = np.hstack([y, nxt])

    orig_lufs = measure_loudness_lufs(y, SR)
    y = apply_16khz_lpf(y, SR)
    y_norm = normalize_loudness(y, SR)
    if return_lufs:
        return y_norm, orig_lufs
    return y_norm


def extract_energetic_excerpt(y: np.ndarray, sec: float = 12.0, sr: int = SR) -> np.ndarray:
    n_target = int(sec * sr)
    if y.shape[1] <= n_target:
        return y.copy()
    step = int(2.0 * sr)
    best_start, best_rms = 0, -1.0
    for s in range(0, y.shape[1] - n_target + 1, step):
        seg = y[:, s:s + n_target]
        rms = float(np.sqrt(np.mean(seg ** 2)))
        if rms > best_rms:
            best_rms = rms
            best_start = s
    return y[:, best_start:best_start + n_target].copy()


def perturb_audio(y: np.ndarray, defect: str, sr: int = SR) -> np.ndarray:
    y_out = y.copy()
    if defect == "Sub_Cut":
        sos = signal.butter(4, 80.0, btype="low", fs=sr, output="sos")
        y_out = y_out - 0.55 * signal.sosfiltfilt(sos, y_out, axis=1)
    elif defect == "LowMid_Mud":
        sos = signal.butter(4, [250.0, 650.0], btype="band", fs=sr, output="sos")
        y_out = y_out + 1.1 * signal.sosfiltfilt(sos, y_out, axis=1)
    elif defect == "Transient_Squash":
        gain = 4.5
        y_out = np.tanh(gain * y_out) / np.tanh(gain)
    elif defect == "Reverb_Wash":
        # Track-specific deterministic seed prevents Defect Head from memorizing a single fixed IR
        stride = max(1, y.shape[1] // 64)
        sig_bytes = np.round(y[:, ::stride], 4).astype(np.float32).tobytes()
        rev_seed = int.from_bytes(hashlib.sha1(sig_bytes).digest()[:4], "little")
        rng = np.random.default_rng(rev_seed)
        ir_len = int(2.5 * sr)
        t_ir = np.arange(ir_len) / sr
        env = np.exp(-6.91 * t_ir / 2.5)
        sos_rev = signal.butter(2, 3500.0, btype="low", fs=sr, output="sos")
        wet = np.zeros_like(y_out)
        for ch in range(2):
            ir = signal.sosfilt(sos_rev, rng.standard_normal(ir_len)) * env
            ir /= (np.sqrt(np.sum(ir ** 2)) + EPS)
            wet[ch] = signal.fftconvolve(y_out[ch], ir, mode="full")[:y_out.shape[1]]
        y_out = 0.55 * y_out + 0.55 * wet
    elif defect == "Mono_Collapse":
        mono = 0.5 * (y_out[0] + y_out[1])
        y_out = np.vstack([mono, mono])
    elif defect == "High_Rolloff":
        sos = signal.butter(4, 5000.0, btype="low", fs=sr, output="sos")
        y_out = signal.sosfiltfilt(sos, y_out, axis=1)

    y_out = apply_16khz_lpf(y_out, sr)
    return normalize_loudness(y_out, sr)


# ==============================================================================
# Engine B: Continuous Dual-Clock Asymmetric TD-RC
# ==============================================================================
class AsymmetricTDRCBank:
    def __init__(self, d_in: int, n_nodes: int = 24, spectral_radius: float = 0.85, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.n_nodes = n_nodes
        self.W_in = (rng.standard_normal((n_nodes, d_in)) * (0.6 / np.sqrt(d_in))).astype(np.float32)

        W = rng.standard_normal((n_nodes, n_nodes)).astype(np.float32)
        W *= (rng.random((n_nodes, n_nodes)) < 0.30)
        eigvals = np.linalg.eigvals(W)
        max_eig = float(np.max(np.abs(eigvals)) + EPS)
        self.W_res = (W * (spectral_radius / max_eig)).astype(np.float32)

    def run_states(self, U: np.ndarray, dt: float, tau_up: float, tau_down: float) -> np.ndarray:
        T = U.shape[0]
        a_up = np.float32(1.0 - np.exp(-dt / max(tau_up, 1e-4)))
        a_down = np.float32(1.0 - np.exp(-dt / max(tau_down, 1e-4)))

        pre_in = U @ self.W_in.T
        W_res_T = self.W_res.T
        states = np.empty((T, self.n_nodes), dtype=np.float32)
        x = np.zeros(self.n_nodes, dtype=np.float32)

        for t in range(T):
            drive = np.tanh(pre_in[t] + x @ W_res_T)
            alpha = np.where(drive >= x, a_up, a_down)
            x = x + alpha * (drive - x)
            states[t] = x
        return states


class DualClockTDRC:
    ALL_BANKS = ["Fast(5-25ms)", "Mid(30-200ms)", "Slow(0.15-2s)", "Beat(Gated)"]
    PHYS_BANKS = ["Fast(5-25ms)", "Mid(30-200ms)", "Slow(0.15-2s)"]

    def __init__(self, d_in: int = 14, n_nodes: int = 24):
        self.n_nodes = n_nodes
        self.fast_bank = AsymmetricTDRCBank(d_in, n_nodes, seed=101)
        self.mid_bank = AsymmetricTDRCBank(d_in, n_nodes, seed=202)
        self.slow_bank = AsymmetricTDRCBank(d_in, n_nodes, seed=303)
        self.beat_bank = AsymmetricTDRCBank(d_in, n_nodes, seed=404)

    def run_continuous(
        self, U: np.ndarray, dt: float, pulse_clarity: float, t_beat_sec: float
    ) -> Dict[str, np.ndarray]:
        s_fast = self.fast_bank.run_states(U, dt, tau_up=0.005, tau_down=0.025)
        s_mid = self.mid_bank.run_states(U, dt, tau_up=0.030, tau_down=0.200)
        s_slow = self.slow_bank.run_states(U, dt, tau_up=0.150, tau_down=2.000)

        # v4.6 Fast Path: Engine B slices only the 3 physical banks (phys_dim=288).
        # Zero-filling the unused 4th slot keeps exact (T, 384) v34_final cache compatibility while cutting TD-RC compute ~25%.
        s_beat = np.zeros_like(s_fast)

        return {
            "Fast(5-25ms)": s_fast,
            "Mid(30-200ms)": s_mid,
            "Slow(0.15-2s)": s_slow,
            "Beat(Gated)": s_beat,
        }


# ==============================================================================
# Windowed Feature Extraction (37 Psychoacoustic Metrics + Continuous TD-RC)
# ==============================================================================
def _ac_log_envelope(power_series: np.ndarray) -> np.ndarray:
    med = float(np.median(power_series))
    if med < 1e-12:
        return np.zeros_like(power_series, dtype=np.float32)
    rel_db = 10.0 * np.log10((power_series + 1e-3 * med) / med)
    return np.clip(rel_db, -24.0, 24.0).astype(np.float32) / 12.0


def estimate_pulse_clarity_and_beat(onset_env: np.ndarray, dt: float) -> Tuple[float, float]:
    """
    Robust tempo & pulse clarity estimator (50-175 BPM):
    - High-pass baseline removal (~1.5s) prevents slow ambient swells from creating a false lag=0 tail.
    - Unbiased autocorrelation (divided by N - lag) eliminates short-lag / fast-BPM bias.
    - Genuine local peak detection (scipy.signal.find_peaks) returns pulse_clarity=0 on beatless tracks.
    - Perceptual log-normal tempo prior (110 BPM) + octave disambiguation avoids 2x double-time traps
      on slow songs with 8th-note hi-hats or arpeggios, while preserving genuine fast tracks.
    - Parabolic sub-frame interpolation for accurate BPM precision.
    """
    n = len(onset_env)
    if n < int(3.0 / dt):
        return 0.0, 0.6

    o = np.asarray(onset_env, dtype=np.float64)
    win_hp = max(5, int(round(1.5 / dt)) | 1)
    if n > win_hp:
        kernel = np.ones(win_hp, dtype=np.float64) / win_hp
        o = o - np.convolve(o, kernel, mode="same")
    else:
        o = o - np.mean(o)

    o_std = float(np.std(o))
    if o_std < 1e-8:
        return 0.0, 0.6
    o = o / o_std

    n_fft_ac = 1 << int(np.ceil(np.log2(2 * n)))
    F = np.fft.rfft(o, n=n_fft_ac)
    ac_raw = np.fft.irfft(F * np.conj(F), n=n_fft_ac)[:n]

    max_lag_all = min(n // 2, int(round(2.6 / dt)))
    if max_lag_all < int(round(0.4 / dt)):
        return 0.0, 0.6

    denom = np.arange(n, n - max_lag_all, -1, dtype=np.float64)
    ac = ac_raw[:max_lag_all] / (denom + EPS)
    ac = ac / (ac[0] + EPS)
    ac_sm = np.convolve(ac, np.array([0.25, 0.5, 0.25]), mode="same")

    # Search range: 50 BPM (1.200s) to 175 BPM (0.343s)
    lag_min = max(2, int(round(60.0 / 175.0 / dt)))
    lag_max = min(max_lag_all - 2, int(round(60.0 / 50.0 / dt)))
    if lag_max <= lag_min + 2:
        return 0.0, 0.6

    sub = ac_sm[lag_min:lag_max + 1]
    peaks_rel, _ = signal.find_peaks(
        sub, height=0.05, prominence=0.03, distance=max(2, int(round(0.06 / dt)))
    )
    if len(peaks_rel) == 0:
        return 0.0, 0.6

    best_score = -1e9
    best_lag = lag_min + int(peaks_rel[0])
    for pr in peaks_rel:
        lag = lag_min + int(pr)
        val = float(ac_sm[lag])
        bpm_c = 60.0 / (lag * dt)
        prior = float(np.exp(-0.5 * (np.log2(bpm_c / 110.0) / 0.65) ** 2))
        score = val * (0.80 + 0.20 * prior)
        if score > best_score:
            best_score = score
            best_lag = lag

    chosen_bpm = 60.0 / (best_lag * dt)
    if chosen_bpm > 125.0:
        half_lag = 2 * best_lag
        if half_lag <= lag_max:
            win_lo = max(lag_min, half_lag - 3)
            win_hi = min(lag_max + 1, half_lag + 4)
            loc_idx = win_lo + int(np.argmax(ac_sm[win_lo:win_hi]))
            ratio_thresh = 0.92 if chosen_bpm >= 158.0 else 1.01
            if ac_sm[loc_idx] >= ratio_thresh * ac_sm[best_lag] and ac_sm[loc_idx] >= 0.08:
                best_lag = loc_idx

    if 1 <= best_lag < max_lag_all - 1:
        y_m, y_0, y_p = ac_sm[best_lag - 1], ac_sm[best_lag], ac_sm[best_lag + 1]
        denom_p = y_m - 2.0 * y_0 + y_p
        delta = 0.5 * (y_m - y_p) / denom_p if abs(denom_p) > 1e-12 else 0.0
        delta = float(np.clip(delta, -0.5, 0.5))
    else:
        delta = 0.0

    t_beat = float((best_lag + delta) * dt)
    pulse_clarity = float(np.clip(ac_sm[best_lag], 0.0, 1.0))
    return pulse_clarity, t_beat


def pool_reservoir_window(state_slice: np.ndarray) -> np.ndarray:
    q10 = np.percentile(state_slice, 10, axis=0)
    q50 = np.percentile(state_slice, 50, axis=0)
    q90 = np.percentile(state_slice, 90, axis=0)
    std = np.std(state_slice, axis=0)
    return np.concatenate([q10, q50, q90, std]).astype(np.float32)


def analyze_track_windowed(
    y: np.ndarray,
    tdrc: DualClockTDRC,
    sr: int = SR,
    win_sec: float = WIN_SEC,
    hop_sec: float = HOP_SEC,
    skip_quiet: bool = True,
) -> Dict[str, np.ndarray]:
    L, R = y[0], y[1]
    M = (L + R) / np.sqrt(2.0)
    S = (L - R) / np.sqrt(2.0)

    Z_L = librosa.stft(L, n_fft=N_FFT, hop_length=HOP_LENGTH)
    Z_R = librosa.stft(R, n_fft=N_FFT, hop_length=HOP_LENGTH)
    Z_M = librosa.stft(M, n_fft=N_FFT, hop_length=HOP_LENGTH)
    Z_S = librosa.stft(S, n_fft=N_FFT, hop_length=HOP_LENGTH)

    mag_M = np.abs(Z_M)
    P_M = mag_M ** 2
    P_S = np.abs(Z_S) ** 2
    freqs = librosa.fft_frequencies(sr=sr, n_fft=N_FFT)

    S_harm, S_perc = librosa.decompose.hpss(mag_M, kernel_size=17, margin=2.0)
    P_harm, P_perc = S_harm ** 2, S_perc ** 2

    M_padded = np.pad(M, (N_FFT // 2, N_FFT // 2))
    frames = librosa.util.frame(M_padded, frame_length=N_FFT, hop_length=HOP_LENGTH)
    T = min(Z_M.shape[1], frames.shape[1])
    frames = frames[:, :T]
    P_M, P_S, P_harm, P_perc = P_M[:, :T], P_S[:, :T], P_harm[:, :T], P_perc[:, :T]
    Z_L, Z_R, mag_M, S_perc = Z_L[:, :T], Z_R[:, :T], mag_M[:, :T], S_perc[:, :T]

    rms_f = np.sqrt(np.mean(frames ** 2, axis=0) + EPS)
    peak_f = np.max(np.abs(frames), axis=0) + EPS
    crest_frames = 20.0 * np.log10(peak_f / rms_f)

    log_mag = np.log1p(10.0 * mag_M / (np.mean(mag_M) + EPS))
    flux_frames = np.zeros(T, dtype=np.float32)
    flux_frames[1:] = np.mean(np.maximum(0.0, np.diff(log_mag, axis=1)), axis=0)

    chroma = librosa.feature.chroma_stft(S=P_harm + EPS, sr=sr, n_fft=N_FFT)
    chroma_norm = chroma / (np.sum(chroma, axis=0, keepdims=True) + EPS)
    if T >= 5:
        kernel = np.ones(5, dtype=np.float32) / 5.0
        chroma_smooth = np.apply_along_axis(lambda r: np.convolve(r, kernel, mode="same"), 1, chroma_norm)
    else:
        chroma_smooth = chroma_norm
    hcdf_frames = np.zeros(T, dtype=np.float32)
    if T > 1:
        hcdf_frames[1:] = np.linalg.norm(np.diff(chroma_smooth, axis=1), axis=0)

    valid_bins = (freqs >= 20.0) & (freqs <= 16000.0)
    P_sub = P_M[valid_bins] + EPS
    p_dist = P_sub / np.sum(P_sub, axis=0, keepdims=True)
    entropy_frames = (-np.sum(p_dist * np.log(p_dist), axis=0) / np.log(max(2, P_sub.shape[0]))).astype(np.float32)

    perc_onset = np.mean(np.maximum(0.0, np.diff(np.log1p(10.0 * S_perc / (np.mean(S_perc) + EPS)), axis=1)), axis=0)
    flux_tail = flux_frames[1:] if len(flux_frames) > 1 else flux_frames
    n_on = min(len(perc_onset), len(flux_tail))
    if n_on > 0:
        p_glob = float(np.sum(P_perc) / (np.sum(P_harm) + np.sum(P_perc) + EPS))
        w_perc = float(np.clip(p_glob / 0.20, 0.25, 0.75))
        onset_blend = w_perc * perc_onset[:n_on] + (1.0 - w_perc) * flux_tail[:n_on]
    else:
        onset_blend = perc_onset
    dt = HOP_LENGTH / sr
    pulse_clarity, t_beat = estimate_pulse_clarity_and_beat(onset_blend, dt)

    band_cache = []
    ts_harm_ac, ts_perc_ac = [], []
    for name, f_lo, f_hi in BANDS:
        idx = (freqs >= f_lo) & (freqs < f_hi)
        b_P_M = np.sum(P_M[idx], axis=0)
        b_P_S = np.sum(P_S[idx], axis=0)
        b_P_H = np.sum(P_harm[idx], axis=0)
        b_P_P = np.sum(P_perc[idx], axis=0)
        b_cross = np.real(np.sum(Z_L[idx] * np.conj(Z_R[idx]), axis=0))
        b_le = np.sum(np.abs(Z_L[idx]) ** 2, axis=0)
        b_re = np.sum(np.abs(Z_R[idx]) ** 2, axis=0)
        sub_P = P_M[idx] + EPS
        b_flat_f = np.exp(np.mean(np.log(sub_P), axis=0)) / np.mean(sub_P, axis=0)

        band_cache.append((name, b_P_M, b_P_S, b_cross, b_le, b_re, b_flat_f))
        ts_harm_ac.append(_ac_log_envelope(b_P_H))
        ts_perc_ac.append(_ac_log_envelope(b_P_P))

    ts_flux = np.clip(flux_frames * 2.0, 0.0, 3.0)
    ts_crest = np.clip((crest_frames - 6.0) / 10.0, -1.0, 2.0)
    U = np.vstack(ts_harm_ac + ts_perc_ac + [ts_flux, ts_crest]).T.astype(np.float32)
    rc_states = tdrc.run_continuous(U, dt, pulse_clarity, t_beat)

    win_f = max(10, int(round(win_sec / dt)))
    hop_f = max(5, int(round(hop_sec / dt)))
    if T <= win_f:
        win_starts = [0]
        win_f = T
    else:
        win_starts = list(range(0, T - win_f + 1, hop_f))
        if T - win_starts[-1] > win_f // 2:
            win_starts.append(T - win_f)

    track_med_rms = float(np.median(rms_f))
    metric_names = []
    for name, *_ in BANDS:
        metric_names.extend([
            f"{name}_CLR_dB", f"{name}_SideRatio", f"{name}_ICCC",
            f"{name}_Flatness", f"{name}_ModDepth_dB",
        ])
    metric_names.extend([
        "Percussive_Ratio", "Crest_P95_dB", "Peak_to_RMS_dB",
        "Global_ModDepth_dB", "Spectral_Flux",
        "Harmonic_Change_Rate", "Spectral_Entropy",
    ])

    win_A_rows, win_B_rows, win_times, win_rms_vals, win_rms_p10 = [], [], [], [], []
    for s in win_starts:
        e = s + win_f
        w_rms = rms_f[s:e]
        mean_w_rms = float(np.mean(w_rms))
        p10_w_rms = float(np.percentile(w_rms, 10))
        if skip_quiet and len(win_starts) > 1 and (
            mean_w_rms < 0.15 * track_med_rms or p10_w_rms < 0.05 * track_med_rms
        ):
            continue

        samp_s = min(len(M) - 1, s * HOP_LENGTH)
        samp_e = min(len(M), e * HOP_LENGTH)
        M_seg = M[samp_s:samp_e]
        w_crest = crest_frames[s:e]
        act = w_rms > (0.05 * np.max(w_rms) + EPS)

        raw_db, w_metrics = {}, {}
        for name, b_P_M, b_P_S, b_cross, b_le, b_re, b_flat_f in band_cache:
            pm, ps = b_P_M[s:e], b_P_S[s:e]
            mean_M, mean_S = float(np.mean(pm)), float(np.mean(ps))
            raw_db[name] = float(10.0 * np.log10(mean_M + EPS))
            w_metrics[f"{name}_SideRatio"] = float(mean_S / (mean_M + mean_S + EPS))
            w_metrics[f"{name}_ICCC"] = float(
                np.sum(b_cross[s:e]) / (np.sqrt(np.sum(b_le[s:e]) * np.sum(b_re[s:e])) + EPS)
            )
            w_metrics[f"{name}_Flatness"] = float(np.sum(b_flat_f[s:e] * pm) / (np.sum(pm) + EPS))
            b_db = 10.0 * np.log10(pm + 1e-4 * (mean_M + EPS))
            act_b = b_db[act] if np.any(act) else b_db
            w_metrics[f"{name}_ModDepth_dB"] = float(np.percentile(act_b, 90) - np.percentile(act_b, 10))

        mean_log_db = float(np.mean(list(raw_db.values())))
        for name, val_db in raw_db.items():
            w_metrics[f"{name}_CLR_dB"] = val_db - mean_log_db

        sum_h = float(np.sum(P_harm[:, s:e]))
        sum_p = float(np.sum(P_perc[:, s:e]))
        w_metrics["Percussive_Ratio"] = sum_p / (sum_h + sum_p + EPS)
        w_metrics["Crest_P95_dB"] = float(np.percentile(w_crest[act], 95)) if np.any(act) else 0.0
        seg_rms = float(np.sqrt(np.mean(M_seg ** 2) + EPS))
        w_metrics["Peak_to_RMS_dB"] = float(20.0 * np.log10((np.percentile(np.abs(M_seg), 99.9) + EPS) / seg_rms))
        rms_db = 20.0 * np.log10(w_rms + EPS)
        act_rms = rms_db[act] if np.any(act) else rms_db
        w_metrics["Global_ModDepth_dB"] = float(np.percentile(act_rms, 90) - np.percentile(act_rms, 10))
        w_metrics["Spectral_Flux"] = float(np.mean(flux_frames[s:e]))
        w_metrics["Harmonic_Change_Rate"] = float(np.mean(hcdf_frames[s:e]))
        w_rms_sq = w_rms ** 2
        w_metrics["Spectral_Entropy"] = float(np.sum(entropy_frames[s:e] * w_rms_sq) / (np.sum(w_rms_sq) + EPS))

        win_A_rows.append([w_metrics[k] for k in metric_names])
        b_vecs = [pool_reservoir_window(rc_states[bk][s:e]) for bk in DualClockTDRC.ALL_BANKS]
        win_B_rows.append(np.concatenate(b_vecs))
        win_times.append(0.5 * (s + e) * dt)
        win_rms_vals.append(mean_w_rms)
        win_rms_p10.append(p10_w_rms)

    if not win_A_rows:
        return analyze_track_windowed(y, tdrc, sr, win_sec, hop_sec, skip_quiet=False)

    return {
        "A": np.asarray(win_A_rows, dtype=np.float32),
        "B": np.asarray(win_B_rows, dtype=np.float32),
        "times": np.asarray(win_times, dtype=np.float32),
        "rms": np.asarray(win_rms_vals, dtype=np.float32),
        "rms_p10": np.asarray(win_rms_p10, dtype=np.float32),
        "metric_names": np.asarray(metric_names),
        "pulse_clarity": np.asarray([pulse_clarity], dtype=np.float32),
        "est_bpm": np.asarray([60.0 / t_beat], dtype=np.float32),
        "duration": np.asarray([y.shape[1] / sr], dtype=np.float32),
    }


# ==============================================================================
# Two-Tier Caching (In-Memory RAM Cache + Compressed Disk Cache)
# ==============================================================================
def get_cache_key(path: Path, role: str) -> str:
    st = path.stat()
    raw = f"{CACHE_VERSION}|{role}|{path.resolve()}|{st.st_size}|{st.st_mtime_ns}"
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16]


def load_or_compute_local_track(
    path: Path,
    role: str,
    cache_dir: Path,
    tdrc: DualClockTDRC,
    make_hard_negs: bool = False,
    mem_cache: Optional[Dict] = None,
) -> Tuple[Dict[str, np.ndarray], Optional[np.ndarray], bool]:
    key = get_cache_key(path, role)
    mem_key = f"loc_{role}_{key}_{int(make_hard_negs)}"
    if mem_cache is not None and mem_key in mem_cache:
        d_m, hn_m = mem_cache[mem_key]
        return d_m, hn_m, True

    cache_file = cache_dir / f"{role}_{key}.npz"
    if cache_file.exists():
        z = np.load(cache_file, allow_pickle=False)
        data = {k: z[k] for k in z.files if k != "hard_neg_B"}
        hn = z["hard_neg_B"] if "hard_neg_B" in z.files else None
        if (not make_hard_negs) or (hn is not None):
            if mem_cache is not None:
                mem_cache[mem_key] = (data, hn)
            return data, hn, True

    max_sec = MAX_REF_SEC if role in ("ref", "contrast") else None
    y, orig_lufs = load_audio_stereo(path, max_sec=max_sec, return_lufs=True)
    skip_q = role in ("ref", "contrast")
    data = analyze_track_windowed(y, tdrc, skip_quiet=skip_q)
    data["orig_lufs"] = np.asarray([orig_lufs], dtype=np.float32)

    hn_B = None
    if make_hard_negs:
        excerpt = extract_energetic_excerpt(y, sec=12.0)
        hn_rows = []
        for defect in DEFECT_NAMES:
            y_def = perturb_audio(excerpt, defect)
            res = analyze_track_windowed(y_def, tdrc, skip_quiet=False)
            hn_rows.append(res["B"])
        hn_B = np.vstack(hn_rows).astype(np.float32)

    save_dict = dict(data)
    if hn_B is not None:
        save_dict["hard_neg_B"] = hn_B
    np.savez_compressed(cache_file, **save_dict)
    if mem_cache is not None:
        mem_cache[mem_key] = (data, hn_B)
    return data, hn_B, False


def _local_3pt_cache_file(path: Path, cache_dir: Path) -> Path:
    st = path.stat()
    raw = f"{DISC_3PT_CACHE_VER}|{path.resolve()}|{st.st_size}|{st.st_mtime_ns}"
    key = hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16]
    return cache_dir / f"disc30_3pt_{key}.npz"


def load_or_compute_30s_local_3pt(
    path: Path, cache_dir: Path, tdrc: DualClockTDRC, mem_cache: Optional[Dict] = None
) -> Tuple[Dict[str, np.ndarray], bool]:
    cache_file = _local_3pt_cache_file(path, cache_dir)
    mem_key = f"3pt_{cache_file.stem}"
    if mem_cache is not None and mem_key in mem_cache:
        return mem_cache[mem_key], True

    if cache_file.exists():
        z = np.load(cache_file, allow_pickle=False)
        data = {k: z[k] for k in z.files}
        if mem_cache is not None:
            mem_cache[mem_key] = data
        return data, True

    y, orig_lufs = load_30s_3point_stereo(path, seg_sec=10.0, return_lufs=True)
    data = analyze_track_windowed(y, tdrc, skip_quiet=True)
    data["orig_lufs"] = np.asarray([orig_lufs], dtype=np.float32)
    np.savez_compressed(cache_file, **data)
    if mem_cache is not None:
        mem_cache[mem_key] = data
    return data, False


def analyze_uploaded_bytes(
    raw_bytes: bytes,
    filename: str,
    tdrc: DualClockTDRC,
    make_hard_negs: bool = True,
) -> Tuple[Optional[Dict[str, np.ndarray]], Optional[np.ndarray], str, str]:
    """
    Analyze an uploaded user audio file in a temporary directory that is deleted immediately
    after extracting numerical features. Returns (data, hard_neg_B, parsed_artist, clean_title).
    """
    suffix = Path(filename).suffix.lower() or ".wav"
    if suffix not in AUDIO_EXTS:
        suffix = ".wav"
    stem = Path(filename).stem.strip()
    parsed_artist = ""
    title_raw = stem
    if " - " in stem:
        left, right = stem.split(" - ", 1)
        left_s = left.strip()
        right_s = right.strip()
        if left_s and right_s and not left_s.isdigit():
            parsed_artist = left_s
            title_raw = right_s
    clean_title = clean_track_title(title_raw)

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_p = Path(tmpdir) / f"upload{suffix}"
        tmp_p.write_bytes(raw_bytes)
        try:
            y, orig_lufs = load_audio_stereo(tmp_p, max_sec=MAX_REF_SEC, return_lufs=True)
            data = analyze_track_windowed(y, tdrc, skip_quiet=True)
            data["orig_lufs"] = np.asarray([orig_lufs], dtype=np.float32)
            hn_B = None
            if make_hard_negs:
                excerpt = extract_energetic_excerpt(y, sec=10.0)
                hn_rows = []
                for defect in DEFECT_NAMES:
                    y_def = perturb_audio(excerpt, defect)
                    res = analyze_track_windowed(y_def, tdrc, skip_quiet=False)
                    hn_rows.append(res["B"])
                hn_B = np.vstack(hn_rows).astype(np.float32)
            return data, hn_B, parsed_artist, clean_title
        except Exception:
            return None, None, parsed_artist, clean_title


def prefetch_preview_bytes(
    candidates: List[Dict],
    cache_dir: Path,
    mem_cache: Optional[Dict] = None,
    max_workers: int = 4,
) -> Dict[str, bytes]:
    """
    Concurrently download uncached 30s preview audio bytes across worker threads
    to cut online discovery wait times roughly in half.
    """
    to_fetch: List[Tuple[str, str]] = []
    seen_ids: Set[str] = set()
    for c in candidates:
        tid = str(c.get("id", "")).strip()
        url = str(c.get("preview", "")).strip()
        if not tid or not url or tid in seen_ids:
            continue
        seen_ids.add(tid)
        if mem_cache is not None and (f"dz_{tid}_0" in mem_cache or f"dz_{tid}_1" in mem_cache):
            continue
        if (cache_dir / f"disc30_dz34_{tid}.npz").exists() or (cache_dir / f"disc30_ref34_{tid}.npz").exists():
            continue
        to_fetch.append((tid, url))

    if not to_fetch:
        return {}

    def _dl_one(pair: Tuple[str, str]) -> Tuple[str, bytes]:
        tid, url = pair
        return tid, _fetch_preview_bytes(url)

    out: Dict[str, bytes] = {}
    with ThreadPoolExecutor(max_workers=max(1, min(6, int(max_workers)))) as pool:
        for tid, raw in pool.map(_dl_one, to_fetch):
            if len(raw) >= 15_000:
                out[tid] = raw
    return out


def load_or_compute_preview_track(
    track_id: str,
    preview_url: str,
    cache_dir: Path,
    tdrc: DualClockTDRC,
    make_hard_negs: bool = False,
    mem_cache: Optional[Dict] = None,
    prefetched_bytes: Optional[bytes] = None,
) -> Tuple[Optional[Dict[str, np.ndarray]], Optional[np.ndarray], bool]:
    mem_key = f"dz_{track_id}_{int(make_hard_negs)}"
    if mem_cache is not None and mem_key in mem_cache:
        d_m, hn_m = mem_cache[mem_key]
        return d_m, hn_m, True

    suffix = "ref34" if make_hard_negs else "dz34"
    cache_file = cache_dir / f"disc30_{suffix}_{track_id}.npz"
    fallback_file = cache_dir / f"disc30_dz34_{track_id}.npz"

    if cache_file.exists():
        z = np.load(cache_file, allow_pickle=False)
        data = {k: z[k] for k in z.files if k != "hard_neg_B"}
        hn = z["hard_neg_B"] if "hard_neg_B" in z.files else None
        if (not make_hard_negs) or (hn is not None):
            if mem_cache is not None:
                mem_cache[mem_key] = (data, hn)
            return data, hn, True

    if (not make_hard_negs) and fallback_file.exists():
        z = np.load(fallback_file, allow_pickle=False)
        data = {k: z[k] for k in z.files if k != "hard_neg_B"}
        if mem_cache is not None:
            mem_cache[mem_key] = (data, None)
        return data, None, True

    url_to_try = preview_url
    if prefetched_bytes is not None and len(prefetched_bytes) >= 15_000:
        audio_bytes = prefetched_bytes
    else:
        audio_bytes = _fetch_preview_bytes(url_to_try) if url_to_try else b""
    if is_external_track_id(track_id):
        if _EXTERNAL_PREVIEW_LOADER is not None and preview_url:
            try:
                d_ext, hn_ext = _EXTERNAL_PREVIEW_LOADER(
                    preview_url,
                    track_id=str(track_id),
                    cache_dir=cache_dir,
                    tdrc=tdrc,
                    make_hard_negs=make_hard_negs,
                    mem_cache=mem_cache,
                )
                if d_ext is not None:
                    return d_ext, hn_ext, False
            except Exception:
                pass
        return None, None, False

    if len(audio_bytes) < 15_000:
        if is_itunes_track_id(track_id):
            fresh_it = fetch_itunes_track_meta(str(track_id))
            fresh_url = fresh_it.get("preview", "") if fresh_it else ""
            if fresh_url and fresh_url != url_to_try:
                url_to_try = fresh_url
                audio_bytes = _fetch_preview_bytes(fresh_url)
        elif str(track_id).isdigit():
            fresh = deezer_get_json(f"/track/{track_id}")
            fresh_url = fresh.get("preview", "")
            if fresh_url and fresh_url != url_to_try:
                url_to_try = fresh_url
                audio_bytes = _fetch_preview_bytes(fresh_url)

    if len(audio_bytes) < 15_000:
        return None, None, False

    url_low = (url_to_try or "").lower()
    ext = ".m4a" if (is_itunes_track_id(track_id) or ".m4a" in url_low or "mzstatic" in url_low) else ".mp3"

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_audio = Path(tmpdir) / f"preview{ext}"
        tmp_audio.write_bytes(audio_bytes)
        try:
            y, orig_lufs = load_audio_stereo(tmp_audio, max_sec=30.0, return_lufs=True)
            data = analyze_track_windowed(y, tdrc, skip_quiet=True)
            data["orig_lufs"] = np.asarray([orig_lufs], dtype=np.float32)
            hn_B = None
            if make_hard_negs:
                # 10s excerpt keeps full 6-defect temporal diversity while cutting 👍 wait ~40%
                excerpt = extract_energetic_excerpt(y, sec=10.0)
                hn_rows = []
                for defect in DEFECT_NAMES:
                    y_def = perturb_audio(excerpt, defect)
                    res = analyze_track_windowed(y_def, tdrc, skip_quiet=False)
                    hn_rows.append(res["B"])
                hn_B = np.vstack(hn_rows).astype(np.float32)
        except Exception:
            return None, None, False

    save_dict = dict(data)
    if hn_B is not None:
        save_dict["hard_neg_B"] = hn_B
    np.savez_compressed(cache_file, **save_dict)
    if mem_cache is not None:
        mem_cache[mem_key] = (data, hn_B)
    return data, hn_B, False


def _fetch_preview_bytes(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            return resp.read()
    except Exception:
        return b""


# ==============================================================================
# Persistent User Library (Includes 'dismissed' History so Evaluated Tracks Stay Hidden)
# ==============================================================================
def empty_library() -> Dict[str, List[Dict]]:
    return {
        "online_refs": [],
        "online_contrast": [],
        "local_refs": [],
        "local_contrast": [],
        "dismissed": [],
    }


def clone_library(lib: Dict[str, List[Dict]]) -> Dict[str, List[Dict]]:
    out = empty_library()
    for k in out:
        out[k] = [dict(x) for x in lib.get(k, [])]
    return out


def load_user_library(base_dir: Path) -> Dict[str, List[Dict]]:
    lib_path = base_dir / "user_library.json"
    default = empty_library()
    if not lib_path.exists():
        return default
    try:
        raw = json.loads(lib_path.read_text(encoding="utf-8"))
        for k in default:
            raw.setdefault(k, [])
        return raw
    except Exception:
        return default


def save_user_library(base_dir: Path, lib: Dict[str, List[Dict]]) -> None:
    lib_path = base_dir / "user_library.json"
    lib_path.write_text(json.dumps(lib, ensure_ascii=False, indent=2), encoding="utf-8")


def add_item_to_library_dict(lib: Dict[str, List[Dict]], bucket: str, item: Dict) -> bool:
    lib.setdefault(bucket, [])
    if bucket == "dismissed":
        val = str(item.get("id") or item.get("path") or "")
        fp = track_fingerprint(item.get("artist", ""), item.get("title", ""))
        if not val and not fp:
            return False
        for existing in lib["dismissed"]:
            ex_id = str(existing.get("id") or existing.get("path") or "")
            ex_fp = track_fingerprint(existing.get("artist", ""), existing.get("title", ""))
            if (val and ex_id == val) or (fp and ex_fp == fp):
                return False
        lib["dismissed"].append({
            "id": val,
            "artist": item.get("artist", ""),
            "title": item.get("title", ""),
        })
        return True

    key_field = "id" if bucket.startswith("online_") else "path"
    val = str(item.get(key_field, ""))
    if not val:
        return False

    opposite = {
        "online_refs": "online_contrast",
        "online_contrast": "online_refs",
        "local_refs": "local_contrast",
        "local_contrast": "local_refs",
    }.get(bucket)
    if opposite:
        lib.setdefault(opposite, [])
        lib[opposite] = [x for x in lib[opposite] if str(x.get(key_field, "")) != val]

    # Also remove from dismissed if user explicitly adds it later
    lib.setdefault("dismissed", [])
    lib["dismissed"] = [x for x in lib["dismissed"] if str(x.get("id", "")) != val]

    if any(str(x.get(key_field, "")) == val for x in lib[bucket]):
        return False

    lib[bucket].append(item)
    return True


def remove_item_from_library_dict(lib: Dict[str, List[Dict]], bucket: str, key_val: str) -> None:
    key_field = "id" if bucket.startswith("online_") or bucket == "dismissed" else "path"
    lib[bucket] = [x for x in lib.get(bucket, []) if str(x.get(key_field, "")) != str(key_val)]


def collect_evaluated_sets(
    lib: Dict[str, List[Dict]], engine: Optional["EchoTasteEngine"] = None
) -> Tuple[Set[str], Set[str]]:
    """
    Return (evaluated_ids, evaluated_fingerprints) across ALL favorites, contrasts, and dismissed tracks.
    Used to strictly prevent already-evaluated songs from reappearing in Discovery.
    """
    ids: Set[str] = set()
    fps: Set[str] = set()

    for bucket in ("online_refs", "online_contrast", "dismissed"):
        for x in lib.get(bucket, []):
            if x.get("id"):
                ids.add(str(x["id"]))
            fp = track_fingerprint(x.get("artist", ""), x.get("title", ""))
            if fp:
                fps.add(fp)

    for bucket in ("local_refs", "local_contrast"):
        for x in lib.get(bucket, []):
            if x.get("path"):
                ids.add(str(x["path"]))
            fp = track_fingerprint(x.get("artist", ""), x.get("title", ""))
            if fp:
                fps.add(fp)

    if engine is not None:
        for tr in engine.ref_tracks + engine.contrast_tracks:
            if tr.get("id"):
                ids.add(str(tr["id"]))
            name = tr.get("name", "")
            art = tr.get("artist", "")
            if " - " in name and not art:
                parts = name.split(" - ", 1)
                art, title = parts[0], parts[1]
            else:
                title = name[len(art):].lstrip(" -") if art and name.startswith(art) else name
            fp = track_fingerprint(art, title)
            if fp:
                fps.add(fp)
            t_only = normalize_text_token(title)
            if t_only and not art:
                fps.add(t_only)

    return ids, fps


def collect_seen_artists(
    lib: Dict[str, List[Dict]], engine: Optional["EchoTasteEngine"] = None
) -> Set[str]:
    """
    Return normalized artist tokens already present in favorites, contrasts, or dismissed history.
    Used by Discovery to prioritize fresh, unheard artists before revisiting familiar ones.
    """
    seen: Set[str] = set()
    for bucket in ("online_refs", "online_contrast", "dismissed", "local_refs", "local_contrast"):
        for x in lib.get(bucket, []):
            tok = normalize_text_token(x.get("artist", ""))
            if tok:
                seen.add(tok)
    if engine is not None:
        for tr in engine.ref_tracks + engine.contrast_tracks:
            art = tr.get("artist", "").strip()
            if not art and " - " in tr.get("name", ""):
                art = tr["name"].split(" - ", 1)[0].strip()
            tok = normalize_text_token(art)
            if tok:
                seen.add(tok)
    return seen


def export_profile_json(lib: Dict[str, List[Dict]], engine: Optional["EchoTasteEngine"] = None) -> str:
    def _clean_online(items: List[Dict]) -> List[Dict]:
        return [
            {
                "id": str(x.get("id", "")),
                "artist": x.get("artist", ""),
                "title": x.get("title", ""),
                "link": x.get("link", ""),
            }
            for x in items if x.get("id")
        ]

    payload = {
        "echotaste_profile_version": "4.7",
        "exported_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "online_refs": _clean_online(lib.get("online_refs", [])),
        "online_contrast": _clean_online(lib.get("online_contrast", [])),
        "local_refs": lib.get("local_refs", []),
        "local_contrast": lib.get("local_contrast", []),
        "dismissed": lib.get("dismissed", []),
    }
    if engine is not None and engine.is_fitted:
        payload["summary"] = {
            "global_dna": engine.global_dna,
            "n_refs": len(engine.ref_tracks),
            "n_contrast": len(engine.contrast_tracks),
        }
    return json.dumps(payload, ensure_ascii=False, indent=2)


def merge_imported_profile(
    current_lib: Dict[str, List[Dict]], json_text: str, replace: bool = False
) -> Tuple[Dict[str, List[Dict]], int]:
    raw = json.loads(json_text)
    if not isinstance(raw, dict):
        raise ValueError("Invalid JSON structure")
    if not any(k in raw for k in ("online_refs", "online_contrast", "local_refs", "local_contrast", "dismissed")):
        raise ValueError("Missing EchoTaste profile buckets")

    target = empty_library() if replace else clone_library(current_lib)
    added = 0
    for bucket in ("online_refs", "online_contrast", "local_refs", "local_contrast", "dismissed"):
        for item in raw.get(bucket, []):
            if isinstance(item, dict) and add_item_to_library_dict(target, bucket, item):
                if bucket != "dismissed":
                    added += 1
    return target, added


# ==============================================================================
# Compact URL Query-Param Sync (Prevents F5 Data Loss in Cloud Mode)
# ==============================================================================
_B36_ALPHABET = "0123456789abcdefghijklmnopqrstuvwxyz"


def _int_to_b36(n: int) -> str:
    if n <= 0:
        return "0"
    chars = []
    while n:
        n, rem = divmod(n, 36)
        chars.append(_B36_ALPHABET[rem])
    return "".join(reversed(chars))


def _b36_to_int(s: str) -> int:
    return int(s, 36)


def _extract_syncable_ids(items: List[Dict]) -> List[str]:
    out: List[str] = []
    seen: Set[str] = set()
    for x in items:
        tid = str(x.get("id", "")).strip()
        if (tid.isdigit() or is_itunes_track_id(tid)) and tid not in seen:
            seen.add(tid)
            out.append(tid)
    return out


def _encode_sync_token_id(tid: str) -> str:
    if is_itunes_track_id(tid):
        return "_" + _int_to_b36(int(tid[3:]))
    return _int_to_b36(int(tid))


def _pack_id_buckets(r_ids: List[str], c_ids: List[str], d_ids: List[str]) -> str:
    has_it = any(is_itunes_track_id(i) for i in (r_ids + c_ids + d_ids))
    r_b36 = ",".join(_encode_sync_token_id(i) for i in r_ids)
    c_b36 = ",".join(_encode_sync_token_id(i) for i in c_ids)
    d_b36 = ",".join(_encode_sync_token_id(i) for i in d_ids)
    raw = f"{r_b36}|{c_b36}|{d_b36}".encode("ascii")
    comp = zlib.compress(raw, level=9)
    ver = "2." if has_it else "1."
    return ver + base64.urlsafe_b64encode(comp).decode("ascii").rstrip("=")


def encode_library_to_url_param(
    lib: Dict[str, List[Dict]], max_chars: int = 1800
) -> Tuple[str, bool]:
    """
    Encode online_refs, online_contrast, and dismissed Deezer/iTunes track IDs into a
    compact URL-safe token. Prioritizes refs & contrasts if truncation is needed.
    Returns (token, was_truncated).
    """
    r_ids = _extract_syncable_ids(lib.get("online_refs", []))
    c_ids = _extract_syncable_ids(lib.get("online_contrast", []))
    d_ids = _extract_syncable_ids(lib.get("dismissed", []))
    if not (r_ids or c_ids or d_ids):
        return "", False

    tok = _pack_id_buckets(r_ids, c_ids, d_ids)
    if len(tok) <= max_chars:
        return tok, False

    truncated = True
    while d_ids and len(tok) > max_chars:
        drop_n = max(1, len(d_ids) // 3)
        d_ids = d_ids[drop_n:]
        tok = _pack_id_buckets(r_ids, c_ids, d_ids)

    while c_ids and len(tok) > max_chars:
        drop_n = max(1, len(c_ids) // 4)
        c_ids = c_ids[drop_n:]
        tok = _pack_id_buckets(r_ids, c_ids, d_ids)

    while r_ids and len(tok) > max_chars:
        drop_n = max(1, len(r_ids) // 4)
        r_ids = r_ids[drop_n:]
        tok = _pack_id_buckets(r_ids, c_ids, d_ids)

    return tok, truncated


def decode_url_param_to_ids(token: str) -> Dict[str, List[str]]:
    """Safely decode a compact URL token (v1 Deezer-only or v2 Deezer+iTunes) back into track ID lists."""
    empty = {"online_refs": [], "online_contrast": [], "dismissed": []}
    if not token or not isinstance(token, str):
        return empty
    tok = token.strip()
    if not (tok.startswith("1.") or tok.startswith("2.")):
        return empty
    b64 = tok[2:]
    try:
        pad = "=" * ((4 - len(b64) % 4) % 4)
        raw = zlib.decompress(base64.urlsafe_b64decode(b64 + pad)).decode("ascii")
        parts = raw.split("|")
        if len(parts) != 3:
            return empty
        out = {}
        for key, part in zip(("online_refs", "online_contrast", "dismissed"), parts):
            ids: List[str] = []
            seen: Set[str] = set()
            for piece in part.split(","):
                piece = piece.strip()
                if not piece:
                    continue
                if piece.startswith("_"):
                    dec = f"it_{_b36_to_int(piece[1:])}"
                else:
                    dec = str(_b36_to_int(piece))
                if dec not in seen:
                    seen.add(dec)
                    ids.append(dec)
            out[key] = ids
        return out
    except Exception:
        return empty


# ==============================================================================
# Smooth Sigmoid 4-Axis Sonic DNA
# ==============================================================================
def _sigmoid_score(val: float, center: float, scale: float) -> float:
    z = np.clip((val - center) / max(scale, EPS), -6.0, 6.0)
    s = 1.0 / (1.0 + np.exp(-z))
    return float(2.0 + 96.0 * s)


def compute_4axis_dna(track_med_A: np.ndarray, metric_names: List[str], pulse_clarity: float) -> Dict[str, float]:
    m = {name: float(track_med_A[i]) for i, name in enumerate(metric_names)}

    flat_hi = 0.5 * (m["HighMid_Flatness"] + m["Air_Flatness"])
    mod_mid = 0.5 * (m["Mid_ModDepth_dB"] + m["Global_ModDepth_dB"])
    tex_s1 = _sigmoid_score(flat_hi, center=0.17, scale=0.075)
    tex_s2 = 100.0 - _sigmoid_score(mod_mid, center=8.2, scale=2.6)
    if "Spectral_Entropy" in m:
        tex_s3 = _sigmoid_score(m["Spectral_Entropy"], center=0.58, scale=0.12)
        texture = 0.45 * tex_s1 + 0.35 * tex_s2 + 0.20 * tex_s3
    else:
        texture = 0.55 * tex_s1 + 0.45 * tex_s2

    side_avg = float(np.mean([m[f"{b}_SideRatio"] for b in ("LowMid", "Mid", "HighMid", "Air")]))
    iccc_avg = float(np.mean([m[f"{b}_ICCC"] for b in ("Mid", "HighMid", "Air")]))
    sp_s1 = _sigmoid_score(side_avg, center=0.20, scale=0.085)
    sp_s2 = 100.0 - _sigmoid_score(iccc_avg, center=0.48, scale=0.20)
    space = 0.55 * sp_s1 + 0.45 * sp_s2

    rh_s1 = _sigmoid_score(pulse_clarity, center=0.40, scale=0.16)
    rh_s2 = _sigmoid_score(m["Percussive_Ratio"], center=0.21, scale=0.095)
    rh_s3 = _sigmoid_score(m["Crest_P95_dB"], center=11.0, scale=1.8)
    rhythm = 0.45 * rh_s1 + 0.30 * rh_s2 + 0.25 * rh_s3

    tilt = 0.5 * (m["HighMid_CLR_dB"] + m["Air_CLR_dB"]) - 0.5 * (m["Sub_CLR_dB"] + m["Bass_CLR_dB"])
    tone = _sigmoid_score(tilt, center=-9.0, scale=3.6)

    return {
        "Texture": round(texture, 1),
        "Space": round(space, 1),
        "Rhythm": round(rhythm, 1),
        "Tone": round(tone, 1),
    }


def name_archetype_multilang(dna: Dict[str, float], global_dna: Dict[str, float]) -> Dict[str, str]:
    out = {}
    for lang in ("ko", "en", "ja", "zh"):
        ranked = []
        for ax, (hi_lbl, lo_lbl) in AXIS_TRAITS[lang].items():
            abs_dev = dna[ax] - 50.0
            rel_dev = dna[ax] - global_dna[ax]
            salience = 0.65 * abs(abs_dev) + 0.55 * abs(rel_dev)
            is_hi = (0.60 * abs_dev + 0.40 * rel_dev) >= 0.0
            ranked.append((salience, hi_lbl if is_hi else lo_lbl))
        ranked.sort(reverse=True)
        sep = " · " if lang in ("ko", "ja", "zh") else " / "
        out[lang] = f"{ranked[0][1]}{sep}{ranked[1][1]}"
    return out


# ==============================================================================
# Unified EchoTaste v3.5 Engine
# ==============================================================================
class EchoTasteEngine:
    def __init__(self, tdrc: Optional[DualClockTDRC] = None):
        self.tdrc = tdrc or DualClockTDRC(d_in=14, n_nodes=24)
        self.phys_dim = 3 * 4 * self.tdrc.n_nodes

        self.metric_names: List[str] = []
        self.ref_tracks: List[Dict] = []
        self.contrast_tracks: List[Dict] = []
        self.failed_tracks: List[Dict] = []
        self.global_dna: Dict[str, float] = {}
        self.archetypes: List[Dict] = []

        self.track_scaler = StandardScaler()
        self.track_pca: Optional[PCA] = None
        self.pca_signs: np.ndarray = np.array([1.0, 1.0], dtype=np.float32)
        self.ref_track_pca_coords: np.ndarray = np.array([])
        self.pca_axis_meta: List[Dict] = []
        self.global_corridor: Dict[str, np.ndarray] = {}

        # Orthogonal Late-Fusion Adaptive Linear+RBF Architecture (v4.7):
        #   - Engine A Taste Head (37-dim): always fits Linear (for X-Ray interpretability) + adaptive WinRBF
        #   - Engine B Defect Head (288-dim): Ref vs 6 synthetic audio defects -> Demo Mix Coach
        #   - Engine B Taste Head (288-dim): Linear + adaptive WinRBF selected via Artist-Group Nested 5-Fold CV
        #   - IQR Corridors serve as Vibe Type matcher, Mix Coach reference, and Soft OOD Gate (rms_exc > 1.8σ)
        self.scaler_A_taste = StandardScaler()
        self.clf_A_taste: Optional[LogisticRegression] = None
        self.clf_A_taste_rbf: Optional[SVC] = None
        self.best_C_A: float = 2.0
        self.best_rbf_A: Tuple[float, Any] = (1.5, "scale")
        self.taste_rbf_weight_A: float = 0.0
        self.has_A_taste_head: bool = False
        self.A_taste_track_auc: Optional[float] = None
        self.fused_taste_track_auc: Optional[float] = None

        self.scaler_B = StandardScaler()
        self.clf_B: Optional[LogisticRegression] = None
        self.best_C: float = 0.2
        self.scaler_B_taste = StandardScaler()
        self.clf_B_taste: Optional[LogisticRegression] = None
        self.clf_B_taste_rbf: Optional[SVC] = None
        self.best_C_taste: float = 0.005
        self.best_rbf_B: Tuple[float, Any] = (1.5, "scale")
        self.taste_rbf_weight_B: float = 0.0
        self.taste_head_mode: str = "linear"  # linear | hybrid | rbf
        self.has_taste_head: bool = False
        self.ref_B_mean: np.ndarray = np.array([])
        self.ref_B_dist_med: float = 1.0
        self.loto_auc: Optional[float] = None
        self.defect_auc: Optional[float] = None
        self.taste_win_auc: Optional[float] = None
        self.taste_track_auc: Optional[float] = None
        self.oof_track_scores: List[Dict] = []
        self.cv_mode: str = "artist_nested"
        self.is_fitted: bool = False

    def _compute_corridor(self, A_mat: np.ndarray) -> Dict[str, np.ndarray]:
        p10 = np.percentile(A_mat, 10, axis=0)
        p25 = np.percentile(A_mat, 25, axis=0)
        med = np.percentile(A_mat, 50, axis=0)
        p75 = np.percentile(A_mat, 75, axis=0)
        p90 = np.percentile(A_mat, 90, axis=0)
        floors = np.array([get_floor_scale(m) for m in self.metric_names], dtype=np.float32)
        scale = np.maximum((p75 - p25) * 0.7413, floors)
        return {"p10": p10, "p25": p25, "med": med, "p75": p75, "p90": p90, "scale": scale}

    def _corridor_excess(self, A_mat: np.ndarray, cor: Dict[str, np.ndarray]) -> np.ndarray:
        above = np.maximum(0.0, A_mat - cor["p75"])
        below = np.minimum(0.0, A_mat - cor["p25"])
        return (above + below) / cor["scale"]

    def _soft_clip_z(self, Z: np.ndarray, limit: float = 3.5) -> np.ndarray:
        return limit * np.tanh(Z / limit)

    def active_body_mask(self, data: Dict[str, np.ndarray]) -> np.ndarray:
        rms = data["rms"]
        n = len(rms)
        if n <= 3:
            return np.ones(n, dtype=bool)

        med_rms = float(np.median(rms))
        mask = rms >= (0.30 * med_rms)

        if "rms_p10" in data and len(data["rms_p10"]) == n:
            rms_p10 = data["rms_p10"]
            mask = mask & (rms_p10 >= (0.08 * med_rms))
        else:
            if rms[0] < 0.68 * rms[1]:
                mask[0] = False
            if rms[-1] < 0.72 * rms[-2]:
                mask[-1] = False

        if n >= 5 and mask[-1] and "Global_ModDepth_dB" in self.metric_names:
            gi = self.metric_names.index("Global_ModDepth_dB")
            body_mod = float(np.median(data["A"][1:-1, gi]))
            if data["A"][-1, gi] > body_mod + 8.0 and rms[-1] < 0.85 * med_rms:
                mask[-1] = False

        if np.sum(mask) < max(3, n // 4):
            return np.ones(n, dtype=bool)
        return mask

    def fit_from_workspace(
        self,
        base_dir: Path,
        library_override: Optional[Dict[str, List[Dict]]] = None,
        include_local_folders: bool = True,
        mem_cache: Optional[Dict] = None,
        fast_refit: bool = False,
        prev_best_C: Optional[float] = None,
        prev_best_C_taste: Optional[float] = None,
        prev_best_C_A: Optional[float] = None,
        prev_rbf_A: Optional[Tuple[float, Any]] = None,
        prev_rbf_B: Optional[Tuple[float, Any]] = None,
        prev_w_rbf_A: Optional[float] = None,
        prev_w_rbf_B: Optional[float] = None,
        uploaded_tracks: Optional[Dict[str, List[Dict]]] = None,
        progress_cb: Optional[Callable[[float, str], None]] = None,
    ) -> Tuple[int, int]:
        ref_dir = base_dir / "references"
        con_dir = base_dir / "contrast"
        cache_dir = base_dir / "cache"
        for d in (ref_dir, con_dir, cache_dir):
            d.mkdir(parents=True, exist_ok=True)

        lib = library_override if library_override is not None else load_user_library(base_dir)

        local_ref_paths: List[Path] = list_audio_files(ref_dir) if include_local_folders else []
        for item in lib.get("local_refs", []):
            p = Path(item.get("path", ""))
            if p.exists() and p not in local_ref_paths:
                local_ref_paths.append(p)

        local_con_paths: List[Path] = list_audio_files(con_dir) if include_local_folders else []
        for item in lib.get("local_contrast", []):
            p = Path(item.get("path", ""))
            if p.exists() and p not in local_con_paths:
                local_con_paths.append(p)

        online_refs = lib.get("online_refs", [])
        online_cons = lib.get("online_contrast", [])
        up_refs = (uploaded_tracks or {}).get("refs", [])
        up_cons = (uploaded_tracks or {}).get("contrast", [])

        total_items = (
            len(local_ref_paths) + len(online_refs) + len(up_refs)
            + len(local_con_paths) + len(online_cons) + len(up_cons)
        )
        if len(local_ref_paths) + len(online_refs) + len(up_refs) == 0:
            self.is_fitted = False
            self.ref_tracks = []
            self.contrast_tracks = []
            self.failed_tracks = []
            self.oof_track_scores = []
            self.archetypes = []
            return 0, 0

        self.ref_tracks = []
        self.contrast_tracks = []
        self.failed_tracks = []
        self.oof_track_scores = []
        gid_to_meta: Dict[int, Dict[str, Any]] = {}
        ref_A_list, ref_B_list, ref_groups = [], [], []
        neg_B_list, neg_groups = [], []       # Synthetic 6-defect Hard Negatives (for Defect Head)
        con_A_list, con_B_list, con_groups = [], [], []  # Real user Contrast tracks (for A & B Taste Heads)

        step = 0
        group_id = 0

        for p in local_ref_paths:
            step += 1
            group_id += 1
            if progress_cb:
                progress_cb(step / max(total_items, 1), f"{p.name}")
            try:
                data, hn_B, _ = load_or_compute_local_track(
                    p, "ref", cache_dir, self.tdrc, make_hard_negs=True, mem_cache=mem_cache
                )
            except Exception:
                continue
            self._append_ref(
                display_name=clean_track_title(p.stem),
                raw_name=p.name,
                artist=parse_artist_from_local_path(p),
                source="local",
                ref_id=str(p),
                data=data,
                hn_B=hn_B,
                group_id=group_id,
                ref_A_list=ref_A_list,
                ref_B_list=ref_B_list,
                ref_groups=ref_groups,
                neg_B_list=neg_B_list,
                neg_groups=neg_groups,
            )
            gid_to_meta[group_id] = {
                "id": str(p), "name": clean_track_title(p.stem), "artist": parse_artist_from_local_path(p),
                "role": "ref", "source": "local", "bucket": "local_refs", "is_fulltrack": True,
            }

        for item in online_refs:
            step += 1
            group_id += 1
            artist_nm = item.get("artist", "").strip()
            title_nm = item.get("title", "").strip()
            label = f"{artist_nm} - {title_nm}".strip(" -")
            if progress_cb:
                progress_cb(step / max(total_items, 1), label)
            _url_ref = item.get("preview", "") or (item.get("link", "") if is_external_track_id(str(item["id"])) else "")
            data, hn_B, _ = load_or_compute_preview_track(
                str(item["id"]), _url_ref, cache_dir, self.tdrc,
                make_hard_negs=True, mem_cache=mem_cache,
            )
            if data is None:
                self.failed_tracks.append({
                    "id": str(item["id"]),
                    "name": label or str(item["id"]),
                    "bucket": "online_refs",
                    "provider": ("External" if is_external_track_id(str(item["id"])) else ("iTunes" if is_itunes_track_id(str(item["id"])) else "Deezer")),
                })
                continue
            self._append_ref(
                display_name=label,
                raw_name=label,
                artist=artist_nm,
                source="online",
                ref_id=str(item["id"]),
                data=data,
                hn_B=hn_B,
                group_id=group_id,
                ref_A_list=ref_A_list,
                ref_B_list=ref_B_list,
                ref_groups=ref_groups,
                neg_B_list=neg_B_list,
                neg_groups=neg_groups,
                preview=item.get("preview", ""),
                link=item.get("link", ""),
            )
            _is_ft_r = bool((("is_fulltrack" in data) and int(data["is_fulltrack"][0]) == 1) or (("duration" in data) and float(data["duration"][0]) > 40.0))
            gid_to_meta[group_id] = {
                "id": str(item["id"]), "name": label, "artist": artist_nm,
                "role": "ref", "source": "online", "bucket": "online_refs", "is_fulltrack": _is_ft_r,
            }

        for item in up_refs:
            step += 1
            group_id += 1
            data = item.get("data")
            if data is None:
                continue
            label = item.get("name", "Uploaded Track")
            if progress_cb:
                progress_cb(step / max(total_items, 1), f"[Upload] {label}")
            self._append_ref(
                display_name=label,
                raw_name=label,
                artist=item.get("artist", ""),
                source="upload",
                ref_id=str(item.get("id", f"up_{group_id}")),
                data=data,
                hn_B=item.get("hard_neg_B"),
                group_id=group_id,
                ref_A_list=ref_A_list,
                ref_B_list=ref_B_list,
                ref_groups=ref_groups,
                neg_B_list=neg_B_list,
                neg_groups=neg_groups,
            )
            gid_to_meta[group_id] = {
                "id": str(item.get("id", f"up_{group_id}")), "name": label, "artist": item.get("artist", ""),
                "role": "ref", "source": "upload", "bucket": "upload_refs", "is_fulltrack": True,
            }

        c_gid = 10000
        for p in local_con_paths:
            step += 1
            c_gid += 1
            if progress_cb:
                progress_cb(step / max(total_items, 1), f"[Contrast] {p.name}")
            try:
                data, _, _ = load_or_compute_local_track(
                    p, "contrast", cache_dir, self.tdrc, make_hard_negs=False, mem_cache=mem_cache
                )
            except Exception:
                continue
            B_phys = data["B"][:, :self.phys_dim]
            con_A_list.append(data["A"])
            con_B_list.append(B_phys)
            con_groups.append(np.full(len(B_phys), c_gid, dtype=int))
            self.contrast_tracks.append({
                "name": clean_track_title(p.stem),
                "artist": parse_artist_from_local_path(p),
                "source": "local",
                "id": str(p),
            })
            gid_to_meta[c_gid] = {
                "id": str(p), "name": clean_track_title(p.stem), "artist": parse_artist_from_local_path(p),
                "role": "contrast", "source": "local", "bucket": "local_contrast", "is_fulltrack": True,
            }

        for item in online_cons:
            step += 1
            c_gid += 1
            artist_nm = item.get("artist", "").strip()
            title_nm = item.get("title", "").strip()
            label = f"{artist_nm} - {title_nm}".strip(" -")
            if progress_cb:
                progress_cb(step / max(total_items, 1), f"[Contrast] {label}")
            _url_con = item.get("preview", "") or (item.get("link", "") if is_external_track_id(str(item["id"])) else "")
            data, _, _ = load_or_compute_preview_track(
                str(item["id"]), _url_con, cache_dir, self.tdrc,
                make_hard_negs=False, mem_cache=mem_cache,
            )
            if data is None:
                self.failed_tracks.append({
                    "id": str(item["id"]),
                    "name": label or str(item["id"]),
                    "bucket": "online_contrast",
                    "provider": ("External" if is_external_track_id(str(item["id"])) else ("iTunes" if is_itunes_track_id(str(item["id"])) else "Deezer")),
                })
                continue
            B_phys = data["B"][:, :self.phys_dim]
            con_A_list.append(data["A"])
            con_B_list.append(B_phys)
            con_groups.append(np.full(len(B_phys), c_gid, dtype=int))
            self.contrast_tracks.append({
                "name": label,
                "artist": artist_nm,
                "source": "online",
                "id": str(item["id"]),
                "preview": item.get("preview", ""),
                "link": item.get("link", ""),
            })
            _is_ft_c = bool((("is_fulltrack" in data) and int(data["is_fulltrack"][0]) == 1) or (("duration" in data) and float(data["duration"][0]) > 40.0))
            gid_to_meta[c_gid] = {
                "id": str(item["id"]), "name": label, "artist": artist_nm,
                "role": "contrast", "source": "online", "bucket": "online_contrast", "is_fulltrack": _is_ft_c,
            }

        for item in up_cons:
            step += 1
            c_gid += 1
            data = item.get("data")
            if data is None:
                continue
            label = item.get("name", "Uploaded Contrast")
            if progress_cb:
                progress_cb(step / max(total_items, 1), f"[Upload Contrast] {label}")
            B_phys = data["B"][:, :self.phys_dim]
            con_A_list.append(data["A"])
            con_B_list.append(B_phys)
            con_groups.append(np.full(len(B_phys), c_gid, dtype=int))
            self.contrast_tracks.append({
                "name": label,
                "artist": item.get("artist", ""),
                "source": "upload",
                "id": str(item.get("id", f"upc_{c_gid}")),
            })
            gid_to_meta[c_gid] = {
                "id": str(item.get("id", f"upc_{c_gid}")), "name": label, "artist": item.get("artist", ""),
                "role": "contrast", "source": "upload", "bucket": "upload_contrast", "is_fulltrack": True,
            }

        if not self.ref_tracks:
            self.is_fitted = False
            return 0, 0

        all_ref_A = np.vstack(ref_A_list)
        self.global_corridor = self._compute_corridor(all_ref_A)
        self.global_dna = {
            ax: round(float(np.mean([tr["dna"][ax] for tr in self.ref_tracks])), 1)
            for ax in ("Texture", "Space", "Rhythm", "Tone")
        }

        self._build_archetypes()

        # Fit Engine B (v4.4 Decoupled Dual-Head):
        #   Head 1 (Defect Head): Ref vs 6-defect Hard Negatives -> clean mix-defect sensitivity (+3.3%p)
        #   Head 2 (Taste Head):  Ref vs Real Contrast tracks    -> pure taste boundary without 85% dilution (+7.5%p)
        X_pos = np.vstack(ref_B_list)
        g_pos = np.concatenate(ref_groups)
        unique_ref_gids = sorted(set(int(g) for g in g_pos))

        # --- Head 1: Defect Head (fallback to real contrasts only if no synthetic hard negatives exist) ---
        def_neg_list = neg_B_list if neg_B_list else con_B_list
        def_neg_groups = neg_groups if neg_B_list else con_groups
        X_def_neg = np.vstack(def_neg_list)
        X_def_all = np.vstack([X_pos, X_def_neg])
        y_def_all = np.concatenate([np.ones(len(X_pos), dtype=int), np.zeros(len(X_def_neg), dtype=int)])
        g_def_all = np.concatenate(ref_groups + def_neg_groups)

        best_C = float(prev_best_C) if (fast_refit and prev_best_C is not None) else 0.2
        self.defect_auc = None

        if len(unique_ref_gids) >= 3:
            n_folds = min(5, len(unique_ref_gids))
            folds: List[Set[int]] = [set() for _ in range(n_folds)]
            for idx_g, g_id in enumerate(unique_ref_gids):
                folds[idx_g % n_folds].add(g_id)
            if not neg_B_list and con_groups:
                for idx_c, g_id in enumerate(sorted(set(int(g) for g in np.concatenate(con_groups)))):
                    folds[idx_c % n_folds].add(g_id)

            c_grid = [best_C] if (fast_refit and prev_best_C is not None) else [0.02, 0.1, 0.5, 2.0]
            best_auc = -1.0
            for c_val in c_grid:
                oof_probs = np.zeros(len(y_def_all), dtype=np.float32)
                oof_mask = np.zeros(len(y_def_all), dtype=bool)
                for fold_gids in folds:
                    val_idx = np.isin(g_def_all, list(fold_gids))
                    tr_idx = ~val_idx
                    if not np.any(val_idx) or len(set(y_def_all[tr_idx])) < 2:
                        continue
                    sw_tr = compute_track_balanced_weights(y_def_all[tr_idx], g_def_all[tr_idx])
                    sc = StandardScaler()
                    sc.fit(X_def_all[tr_idx], sample_weight=sw_tr)
                    X_tr = self._soft_clip_z(sc.transform(X_def_all[tr_idx]))
                    X_va = self._soft_clip_z(sc.transform(X_def_all[val_idx]))
                    clf = make_logreg(c_val, class_weight=None)
                    clf.fit(X_tr, y_def_all[tr_idx], sample_weight=sw_tr)
                    oof_probs[val_idx] = clf.predict_proba(X_va)[:, 1]
                    oof_mask[val_idx] = True
                if np.any(oof_mask) and len(set(y_def_all[oof_mask])) >= 2:
                    auc = float(roc_auc_score(y_def_all[oof_mask], oof_probs[oof_mask]))
                    if auc > best_auc:
                        best_auc = auc
                        best_C = c_val
            if best_auc >= 0.0:
                self.defect_auc = best_auc

        self.best_C = best_C
        sw_def_all = compute_track_balanced_weights(y_def_all, g_def_all)
        self.scaler_B.fit(X_def_all, sample_weight=sw_def_all)
        X_def_scaled = self._soft_clip_z(self.scaler_B.transform(X_def_all))
        self.clf_B = make_logreg(best_C, class_weight=None)
        self.clf_B.fit(X_def_scaled, y_def_all, sample_weight=sw_def_all)

        # --- Head 2 (v4.7 Adaptive Linear+RBF Orthogonal Late-Fusion via Artist-Group Nested 5-Fold CV) ---
        self.has_A_taste_head = False
        self.clf_A_taste = None
        self.clf_A_taste_rbf = None
        self.taste_rbf_weight_A = 0.0
        self.A_taste_track_auc = None
        self.has_taste_head = False
        self.clf_B_taste = None
        self.clf_B_taste_rbf = None
        self.taste_rbf_weight_B = 0.0
        self.taste_head_mode = "linear"
        self.taste_win_auc = None
        self.taste_track_auc = None
        self.fused_taste_track_auc = None

        unique_con_gids = sorted(set(int(g) for g in np.concatenate(con_groups))) if con_groups else []
        if len(unique_con_gids) >= 3 and len(unique_ref_gids) >= 2:
            X_A_pos = all_ref_A
            X_A_con = np.vstack(con_A_list)
            X_A_taste_all = np.vstack([X_A_pos, X_A_con])

            X_B_con = np.vstack(con_B_list)
            X_taste_all = np.vstack([X_pos, X_B_con])
            y_taste_all = np.concatenate([np.ones(len(X_pos), dtype=int), np.zeros(len(X_B_con), dtype=int)])
            g_taste_all = np.concatenate(ref_groups + con_groups)

            # v4.6/v4.7 Artist-Group Stratified Folds: keep all tracks by the same artist in the same fold
            # so OOF AUC measures true unseen-artist taste generalization instead of album mastering fingerprints.
            def _artist_key_for_gid(g_id: int) -> str:
                art_raw = str(gid_to_meta.get(g_id, {}).get("artist", "") or "").strip()
                tok = normalize_text_token(art_raw)
                if not tok or tok in ("unknown", "variousartists", "va", "none", "references", "contrast"):
                    return f"__trk_{g_id}"
                return tok

            artist_to_gids: Dict[str, List[int]] = {}
            for g_id in unique_ref_gids + unique_con_gids:
                ak = _artist_key_for_gid(g_id)
                artist_to_gids.setdefault(ak, []).append(g_id)

            ref_gid_set = set(unique_ref_gids)
            con_gid_set = set(unique_con_gids)
            ref_artists = sorted(
                {ak for ak, gl in artist_to_gids.items() if any(g in ref_gid_set for g in gl)},
                key=lambda ak: (-len(artist_to_gids[ak]), ak),
            )
            con_only_artists = sorted(
                {ak for ak, gl in artist_to_gids.items() if not any(g in ref_gid_set for g in gl)},
                key=lambda ak: (-len(artist_to_gids[ak]), ak),
            )

            n_ref_art_groups = len(ref_artists)
            n_con_art_groups = len({ak for ak, gl in artist_to_gids.items() if any(g in con_gid_set for g in gl)})
            use_artist_grouping = (n_ref_art_groups >= 2 and n_con_art_groups >= 2)
            self.cv_mode = "artist_nested" if use_artist_grouping else "track_nested"

            folds_t: List[Set[int]] = []
            if use_artist_grouping:
                n_folds_t = min(5, n_ref_art_groups, n_con_art_groups)
                folds_t = [set() for _ in range(n_folds_t)]
                fold_ref_cnt = [0] * n_folds_t
                fold_con_cnt = [0] * n_folds_t
                for ak in ref_artists:
                    g_list = artist_to_gids[ak]
                    target_f = int(np.argmin(fold_ref_cnt))
                    folds_t[target_f].update(g_list)
                    fold_ref_cnt[target_f] += sum(1 for g in g_list if g in ref_gid_set)
                    fold_con_cnt[target_f] += sum(1 for g in g_list if g in con_gid_set)
                for ak in con_only_artists:
                    g_list = artist_to_gids[ak]
                    target_f = int(np.argmin(fold_con_cnt))
                    folds_t[target_f].update(g_list)
                    fold_con_cnt[target_f] += len(g_list)
            else:
                n_folds_t = min(5, len(unique_ref_gids), len(unique_con_gids))
                if n_folds_t >= 2:
                    folds_t = [set() for _ in range(n_folds_t)]
                    for idx_g, g_id in enumerate(unique_ref_gids):
                        folds_t[idx_g % n_folds_t].add(g_id)
                    for idx_c, g_id in enumerate(unique_con_gids):
                        folds_t[idx_c % n_folds_t].add(g_id)

            def _track_auc_from_oof(oof_p: np.ndarray, oof_m: np.ndarray) -> Optional[float]:
                if not np.any(oof_m) or len(set(y_taste_all[oof_m])) < 2:
                    return None
                cur_y, cur_p = [], []
                for g_id in sorted(set(int(x) for x in g_taste_all[oof_m])):
                    gm = oof_m & (g_taste_all == g_id)
                    cur_y.append(int(y_taste_all[gm][0]))
                    cur_p.append(float(np.mean(oof_p[gm])))
                if len(set(cur_y)) < 2:
                    return None
                return float(roc_auc_score(cur_y, cur_p))

            def _eval_fixed_model_on_folds(
                X_mat: np.ndarray,
                kind: str,
                hp: Any,
                fold_list: List[Set[int]],
                subset_mask: Optional[np.ndarray] = None,
            ) -> Tuple[np.ndarray, np.ndarray, Optional[float]]:
                oof_p = np.zeros(len(y_taste_all), dtype=np.float32)
                oof_m = np.zeros(len(y_taste_all), dtype=bool)
                base_mask = subset_mask if subset_mask is not None else np.ones(len(y_taste_all), dtype=bool)
                for fold_gids in fold_list:
                    val_idx = base_mask & np.isin(g_taste_all, list(fold_gids))
                    tr_idx = base_mask & (~val_idx)
                    if not np.any(val_idx) or len(set(y_taste_all[tr_idx])) < 2:
                        continue
                    sw_tr = compute_track_balanced_weights(y_taste_all[tr_idx], g_taste_all[tr_idx])
                    sc = StandardScaler()
                    sc.fit(X_mat[tr_idx], sample_weight=sw_tr)
                    X_tr = self._soft_clip_z(sc.transform(X_mat[tr_idx]))
                    X_va = self._soft_clip_z(sc.transform(X_mat[val_idx]))
                    if kind == "rbf":
                        Xr_tr, yr_tr, gr_tr = _subsample_track_windows(
                            X_tr, y_taste_all[tr_idx], g_taste_all[tr_idx], max_per_track=16
                        )
                        sw_r = compute_track_balanced_weights(yr_tr, gr_tr)
                        c_r, gm_r = hp
                        clf_r = SVC(C=float(c_r), kernel="rbf", gamma=gm_r, class_weight=None, cache_size=200)
                        clf_r.fit(Xr_tr, yr_tr, sample_weight=sw_r)
                        logits_va = clf_r.decision_function(X_va)
                        oof_p[val_idx] = 1.0 / (1.0 + np.exp(-np.clip(logits_va, -30.0, 30.0)))
                    else:
                        clf_t = make_logreg(float(hp), class_weight=None)
                        clf_t.fit(X_tr, y_taste_all[tr_idx], sample_weight=sw_tr)
                        logits_va = clf_t.decision_function(X_va)
                        oof_p[val_idx] = 1.0 / (1.0 + np.exp(-np.clip(logits_va / 2.2, -30.0, 30.0)))
                    oof_m[val_idx] = True
                return oof_p, oof_m, _track_auc_from_oof(oof_p, oof_m)

            # Adaptive Linear + WinRBF Nested CV (requires >= +2.5pp inner gain to switch from Linear to RBF/Hybrid)
            RBF_GRID: List[Tuple[float, Any]] = [
                (0.5, "scale"),
                (1.5, "scale"),
                (1.5, 0.015),
                (3.0, "scale"),
            ]
            RBF_PARSIMONY_MARGIN = 0.025
            allow_rbf_cv = (len(unique_ref_gids) >= 5 and len(unique_con_gids) >= 5 and len(folds_t) >= 3)

            def _cv_fit_adaptive_taste_head(
                X_mat: np.ndarray,
                c_grid_local: List[float],
                default_c: float,
                cached_rbf: Optional[Tuple[float, Any]] = None,
                cached_w_rbf: Optional[float] = None,
            ) -> Tuple[float, Tuple[float, Any], float, Optional[float], Optional[float], Dict[int, float], Dict[int, int]]:
                chosen_c = default_c
                chosen_rbf: Tuple[float, Any] = cached_rbf if cached_rbf is not None else (1.5, "scale")
                chosen_w_rbf: float = float(cached_w_rbf) if (fast_refit and cached_w_rbf is not None) else 0.0
                best_trk_p: Dict[int, float] = {}
                best_trk_y: Dict[int, int] = {}
                if not folds_t:
                    return chosen_c, chosen_rbf, chosen_w_rbf, None, None, best_trk_p, best_trk_y

                # Fast path during interactive 👍/👎 clicks (fast_refit=True) OR very small datasets (< 3 outer folds)
                if len(c_grid_local) == 1 or len(folds_t) < 3:
                    best_auc = -1.0
                    best_p_arr = np.zeros(len(y_taste_all), dtype=np.float32)
                    best_m_arr = np.zeros(len(y_taste_all), dtype=bool)
                    for c_val in c_grid_local:
                        oof_p, oof_m, trk_auc = _eval_fixed_model_on_folds(X_mat, "logreg", c_val, folds_t)
                        if trk_auc is not None and trk_auc > best_auc:
                            best_auc = trk_auc
                            chosen_c = c_val
                            best_p_arr = oof_p
                            best_m_arr = oof_m
                    if chosen_w_rbf > 0.0 and allow_rbf_cv:
                        rbf_p, rbf_m, _ = _eval_fixed_model_on_folds(X_mat, "rbf", chosen_rbf, folds_t)
                        both_m = best_m_arr & rbf_m
                        if np.any(both_m):
                            best_p_arr = (1.0 - chosen_w_rbf) * best_p_arr + chosen_w_rbf * rbf_p
                            best_m_arr = both_m
                            best_auc = _track_auc_from_oof(best_p_arr, best_m_arr) or best_auc
                    if not np.any(best_m_arr) or len(set(y_taste_all[best_m_arr])) < 2:
                        return chosen_c, chosen_rbf, chosen_w_rbf, None, None, best_trk_p, best_trk_y
                    win_auc = float(roc_auc_score(y_taste_all[best_m_arr], best_p_arr[best_m_arr]))
                    for g_id in sorted(set(int(x) for x in g_taste_all[best_m_arr])):
                        gm = best_m_arr & (g_taste_all == g_id)
                        best_trk_y[g_id] = int(y_taste_all[gm][0])
                        best_trk_p[g_id] = float(np.mean(best_p_arr[gm]))
                    return chosen_c, chosen_rbf, chosen_w_rbf, win_auc, (best_auc if best_auc >= 0.0 else None), best_trk_p, best_trk_y

                # True Leak-Free Nested Artist-Group 5-Fold CV (v4.7):
                # Select C, RBF (C, gamma), and adaptive blend weight w_rbf STRICTLY inside inner folds!
                nested_oof_p = np.zeros(len(y_taste_all), dtype=np.float32)
                nested_oof_m = np.zeros(len(y_taste_all), dtype=bool)
                selected_cs: List[float] = []
                selected_rbfs: List[Tuple[float, Any]] = []
                selected_ws: List[float] = []

                for outer_i, outer_gids in enumerate(folds_t):
                    val_idx = np.isin(g_taste_all, list(outer_gids))
                    tr_idx = ~val_idx
                    if not np.any(val_idx) or len(set(y_taste_all[tr_idx])) < 2:
                        continue
                    inner_folds = [f for j, f in enumerate(folds_t) if j != outer_i]

                    # 1) Tune Linear C on inner folds
                    inner_best_c = default_c
                    inner_best_lin_auc = -1.0
                    in_lin_p = np.zeros(len(y_taste_all), dtype=np.float32)
                    in_lin_m = np.zeros(len(y_taste_all), dtype=bool)
                    for c_val in c_grid_local:
                        ip, im, iauc = _eval_fixed_model_on_folds(X_mat, "logreg", c_val, inner_folds, subset_mask=tr_idx)
                        if iauc is not None and iauc > inner_best_lin_auc:
                            inner_best_lin_auc = iauc
                            inner_best_c = c_val
                            in_lin_p, in_lin_m = ip, im
                    selected_cs.append(inner_best_c)

                    # 2) Tune WinRBF on inner folds & decide adaptive weight w_rbf in {0.0, 0.5, 1.0}
                    fold_w_rbf = 0.0
                    inner_best_rbf = chosen_rbf
                    if allow_rbf_cv:
                        inner_best_rbf_auc = -1.0
                        in_rbf_p = np.zeros(len(y_taste_all), dtype=np.float32)
                        in_rbf_m = np.zeros(len(y_taste_all), dtype=bool)
                        for r_hp in RBF_GRID:
                            rp, rm, rauc = _eval_fixed_model_on_folds(X_mat, "rbf", r_hp, inner_folds, subset_mask=tr_idx)
                            if rauc is not None and rauc > inner_best_rbf_auc:
                                inner_best_rbf_auc = rauc
                                inner_best_rbf = r_hp
                                in_rbf_p, in_rbf_m = rp, rm
                        selected_rbfs.append(inner_best_rbf)

                        both_in = in_lin_m & in_rbf_m
                        if np.any(both_in) and inner_best_lin_auc >= 0.0:
                            blend_auc = _track_auc_from_oof(0.5 * in_lin_p + 0.5 * in_rbf_p, both_in) or -1.0
                            best_nonlin_w, best_nonlin_auc = (
                                (1.0, inner_best_rbf_auc) if inner_best_rbf_auc >= blend_auc else (0.5, blend_auc)
                            )
                            if best_nonlin_auc >= inner_best_lin_auc + RBF_PARSIMONY_MARGIN:
                                fold_w_rbf = best_nonlin_w
                    selected_ws.append(fold_w_rbf)

                    # 3) Fit selected model(s) on tr_idx and evaluate on held-out outer artist fold
                    sw_tr = compute_track_balanced_weights(y_taste_all[tr_idx], g_taste_all[tr_idx])
                    sc = StandardScaler()
                    sc.fit(X_mat[tr_idx], sample_weight=sw_tr)
                    X_tr = self._soft_clip_z(sc.transform(X_mat[tr_idx]))
                    X_va = self._soft_clip_z(sc.transform(X_mat[val_idx]))

                    clf_t = make_logreg(inner_best_c, class_weight=None)
                    clf_t.fit(X_tr, y_taste_all[tr_idx], sample_weight=sw_tr)
                    p_lin_va = 1.0 / (1.0 + np.exp(-np.clip(clf_t.decision_function(X_va) / 2.2, -30.0, 30.0)))

                    if fold_w_rbf > 0.0:
                        Xr_tr, yr_tr, gr_tr = _subsample_track_windows(
                            X_tr, y_taste_all[tr_idx], g_taste_all[tr_idx], max_per_track=16
                        )
                        sw_r = compute_track_balanced_weights(yr_tr, gr_tr)
                        c_r, gm_r = inner_best_rbf
                        clf_r = SVC(C=float(c_r), kernel="rbf", gamma=gm_r, class_weight=None, cache_size=200)
                        clf_r.fit(Xr_tr, yr_tr, sample_weight=sw_r)
                        p_rbf_va = 1.0 / (1.0 + np.exp(-np.clip(clf_r.decision_function(X_va), -30.0, 30.0)))
                        nested_oof_p[val_idx] = (1.0 - fold_w_rbf) * p_lin_va + fold_w_rbf * p_rbf_va
                    else:
                        nested_oof_p[val_idx] = p_lin_va
                    nested_oof_m[val_idx] = True

                if selected_cs:
                    s_sorted = sorted(selected_cs)
                    chosen_c = float(s_sorted[len(s_sorted) // 2])
                if selected_rbfs:
                    # Pick most frequent inner-selected RBF hyperparameter pair
                    chosen_rbf = max(set(selected_rbfs), key=selected_rbfs.count)
                if selected_ws:
                    # Adopt RBF/Hybrid for production only if the majority of outer folds benefited
                    mean_w = float(np.mean(selected_ws))
                    if mean_w >= 0.70:
                        chosen_w_rbf = 1.0
                    elif mean_w >= 0.30:
                        chosen_w_rbf = 0.5
                    else:
                        chosen_w_rbf = 0.0

                if not np.any(nested_oof_m) or len(set(y_taste_all[nested_oof_m])) < 2:
                    return chosen_c, chosen_rbf, chosen_w_rbf, None, None, best_trk_p, best_trk_y

                win_auc = float(roc_auc_score(y_taste_all[nested_oof_m], nested_oof_p[nested_oof_m]))
                for g_id in sorted(set(int(x) for x in g_taste_all[nested_oof_m])):
                    gm = nested_oof_m & (g_taste_all == g_id)
                    best_trk_y[g_id] = int(y_taste_all[gm][0])
                    best_trk_p[g_id] = float(np.mean(nested_oof_p[gm]))
                y_vals = [best_trk_y[g] for g in best_trk_y]
                p_vals = [best_trk_p[g] for g in best_trk_y]
                trk_auc = float(roc_auc_score(y_vals, p_vals)) if len(set(y_vals)) >= 2 else None
                return chosen_c, chosen_rbf, chosen_w_rbf, win_auc, trk_auc, best_trk_p, best_trk_y

            sw_taste_all = compute_track_balanced_weights(y_taste_all, g_taste_all)

            # 2a) Engine A Discriminative Taste Head (37-dim, Linear always fitted for X-Ray + adaptive WinRBF)
            best_C_A = float(prev_best_C_A) if (fast_refit and prev_best_C_A is not None) else 2.0
            c_grid_A = [best_C_A] if (fast_refit and prev_best_C_A is not None) else [0.05, 0.2, 1.0, 2.0, 5.0]
            best_C_A, best_rbf_A, w_rbf_A, _, a_trk_auc, trk_p_A, trk_y_A = _cv_fit_adaptive_taste_head(
                X_A_taste_all, c_grid_A, best_C_A, cached_rbf=prev_rbf_A, cached_w_rbf=prev_w_rbf_A
            )
            self.best_C_A = best_C_A
            self.best_rbf_A = best_rbf_A
            self.taste_rbf_weight_A = w_rbf_A
            self.A_taste_track_auc = a_trk_auc
            self.scaler_A_taste.fit(X_A_taste_all, sample_weight=sw_taste_all)
            X_A_scaled = self._soft_clip_z(self.scaler_A_taste.transform(X_A_taste_all))
            self.clf_A_taste = make_logreg(best_C_A, class_weight=None)
            self.clf_A_taste.fit(X_A_scaled, y_taste_all, sample_weight=sw_taste_all)
            if w_rbf_A > 0.0:
                Xa_r, ya_r, ga_r = _subsample_track_windows(X_A_scaled, y_taste_all, g_taste_all, max_per_track=16)
                sw_ar = compute_track_balanced_weights(ya_r, ga_r)
                self.clf_A_taste_rbf = SVC(C=float(best_rbf_A[0]), kernel="rbf", gamma=best_rbf_A[1], class_weight=None, cache_size=200)
                self.clf_A_taste_rbf.fit(Xa_r, ya_r, sample_weight=sw_ar)
            self.has_A_taste_head = True

            # 2b) Engine B Discriminative Taste Head (288-dim, Linear + adaptive WinRBF)
            best_C_t = float(prev_best_C_taste) if (fast_refit and prev_best_C_taste is not None) else 0.005
            c_grid_t = [best_C_t] if (fast_refit and prev_best_C_taste is not None) else [0.005, 0.02, 0.1, 0.5, 2.0]
            best_C_t, best_rbf_B, w_rbf_B, b_win_auc, b_trk_auc, trk_p_B, trk_y_B = _cv_fit_adaptive_taste_head(
                X_taste_all, c_grid_t, best_C_t, cached_rbf=prev_rbf_B, cached_w_rbf=prev_w_rbf_B
            )
            self.best_C_taste = best_C_t
            self.best_rbf_B = best_rbf_B
            self.taste_rbf_weight_B = w_rbf_B
            self.taste_win_auc = b_win_auc
            self.taste_track_auc = b_trk_auc
            self.scaler_B_taste.fit(X_taste_all, sample_weight=sw_taste_all)
            X_taste_scaled = self._soft_clip_z(self.scaler_B_taste.transform(X_taste_all))
            self.clf_B_taste = make_logreg(best_C_t, class_weight=None)
            self.clf_B_taste.fit(X_taste_scaled, y_taste_all, sample_weight=sw_taste_all)
            if w_rbf_B > 0.0:
                Xb_r, yb_r, gb_r = _subsample_track_windows(X_taste_scaled, y_taste_all, g_taste_all, max_per_track=16)
                sw_br = compute_track_balanced_weights(yb_r, gb_r)
                self.clf_B_taste_rbf = SVC(C=float(best_rbf_B[0]), kernel="rbf", gamma=best_rbf_B[1], class_weight=None, cache_size=200)
                self.clf_B_taste_rbf.fit(Xb_r, yb_r, sample_weight=sw_br)
            self.has_taste_head = True

            if w_rbf_A == 0.0 and w_rbf_B == 0.0:
                self.taste_head_mode = "linear"
            elif w_rbf_A >= 0.99 and w_rbf_B >= 0.99:
                self.taste_head_mode = "rbf"
            else:
                self.taste_head_mode = "hybrid"

            # 2c) Leak-Free Fused Orthogonal Late-Fusion Track AUC (0.40*A37 + 0.60*B24) + OOF X-Ray table
            shared_gids = sorted(set(trk_p_A.keys()) & set(trk_p_B.keys()))
            if shared_gids:
                fy = [trk_y_B[g] for g in shared_gids]
                fp = [0.40 * trk_p_A[g] + 0.60 * trk_p_B[g] for g in shared_gids]
                if len(set(fy)) >= 2:
                    self.fused_taste_track_auc = float(roc_auc_score(fy, fp))
                oof_rows = []
                for g_id in shared_gids:
                    meta_g = gid_to_meta.get(g_id, {"id": str(g_id), "name": str(g_id), "role": "ref" if trk_y_B[g_id] == 1 else "contrast", "source": "unknown", "bucket": ""})
                    p_a_g = float(trk_p_A[g_id])
                    p_b_g = float(trk_p_B[g_id])
                    oof_rows.append({
                        **meta_g,
                        "oof_A": round(p_a_g * 100.0, 1),
                        "oof_B": round(p_b_g * 100.0, 1),
                        "oof_fused": round((0.40 * p_a_g + 0.60 * p_b_g) * 100.0, 1),
                    })
                self.oof_track_scores = oof_rows

        # Keep loto_auc backward-compatible (Defect Head CV AUC, fallback to Fused/Taste Track AUC)
        self.loto_auc = (
            self.defect_auc if self.defect_auc is not None
            else (self.fused_taste_track_auc if self.fused_taste_track_auc is not None else self.taste_track_auc)
        )

        X_pos_scaled = self._soft_clip_z(self.scaler_B.transform(X_pos))
        self.ref_B_mean = np.mean(X_pos_scaled, axis=0)
        pos_dists = np.sqrt(np.mean((X_pos_scaled - self.ref_B_mean) ** 2, axis=1))
        self.ref_B_dist_med = float(np.median(pos_dists) + EPS)

        for arch in self.archetypes:
            B_mem = np.vstack([self.ref_tracks[i]["B_phys"] for i in arch["member_indices"]])
            B_mem_sc = self._soft_clip_z(self.scaler_B.transform(B_mem))
            a_center = np.mean(B_mem_sc, axis=0)
            a_std = np.maximum(np.std(B_mem_sc, axis=0), 0.65).astype(np.float32)
            a_dists = np.sqrt(np.mean(((B_mem_sc - a_center) / a_std) ** 2, axis=1))
            raw_med = float(np.median(a_dists) + EPS)
            w_local = min(1.0, len(arch["member_indices"]) / 4.0)
            arch["B_center_sc"] = a_center.astype(np.float32)
            arch["B_std_sc"] = a_std
            arch["B_dist_med"] = float(w_local * raw_med + (1.0 - w_local) * max(self.ref_B_dist_med, 0.8))

        self.is_fitted = True
        return len(self.ref_tracks), len(self.contrast_tracks)

    def _append_ref(
        self, display_name, raw_name, artist, source, ref_id, data, hn_B, group_id,
        ref_A_list, ref_B_list, ref_groups, neg_B_list, neg_groups,
        preview="", link=""
    ) -> None:
        if not self.metric_names:
            self.metric_names = [str(m) for m in data["metric_names"]]

        A_w = data["A"]
        B_phys = data["B"][:, :self.phys_dim]
        med_A = np.median(A_w, axis=0)
        pc = float(data["pulse_clarity"][0])
        dna = compute_4axis_dna(med_A, self.metric_names, pc)

        self.ref_tracks.append({
            "name": display_name,
            "raw_name": raw_name,
            "artist": artist,
            "source": source,
            "id": ref_id,
            "preview": preview,
            "link": link,
            "A": A_w,
            "B_phys": B_phys,
            "med_A": med_A,
            "pulse_clarity": pc,
            "est_bpm": float(data["est_bpm"][0]),
            "dna": dna,
        })
        ref_A_list.append(A_w)
        ref_B_list.append(B_phys)
        ref_groups.append(np.full(len(B_phys), group_id, dtype=int))
        if hn_B is not None:
            hn_phys = hn_B[:, :self.phys_dim]
            neg_B_list.append(hn_phys)
            neg_groups.append(np.full(len(hn_phys), group_id, dtype=int))

    def suggest_seed_artists(
        self,
        target_archetype_id: Optional[int] = None,
        max_artists: int = 4,
        randomize: bool = False,
        exclude_artists: Optional[Set[str]] = None,
    ) -> List[str]:
        if not self.ref_tracks:
            return []
        if target_archetype_id is not None:
            matched = [a for a in self.archetypes if a["id"] == target_archetype_id]
            idxs = matched[0]["member_indices"] if matched else list(range(len(self.ref_tracks)))
        else:
            idxs = list(range(len(self.ref_tracks)))

        counts: Dict[str, int] = {}
        display_case: Dict[str, str] = {}
        for i in idxs:
            art = self.ref_tracks[i].get("artist", "").strip()
            if not art:
                continue
            k = art.lower()
            counts[k] = counts.get(k, 0) + 1
            display_case.setdefault(k, art)

        if not counts:
            return []

        if randomize:
            excl_norm = {a.strip().lower() for a in (exclude_artists or set()) if a.strip()}
            all_keys = list(counts.keys())
            fresh = [k for k in all_keys if k not in excl_norm]
            rest = [k for k in all_keys if k in excl_norm]
            random.shuffle(fresh)
            random.shuffle(rest)
            picked = (fresh + rest)[:max_artists]
            return [display_case[k] for k in picked]

        ranked = sorted(counts.items(), key=lambda kv: kv[1], reverse=True)
        return [display_case[k] for k, _ in ranked[:max_artists]]

    def _interpret_pca_axes(self, coords: np.ndarray, explained_ratios: np.ndarray) -> Tuple[np.ndarray, List[Dict]]:
        """
        Globally optimal distinct assignment of the 4 DNA axes to (PC1, PC2) so X and Y
        NEVER display the same axis label, and positive direction always matches the higher trait.
        """
        axes_keys = ["Texture", "Space", "Rhythm", "Tone"]
        dna_arr = np.array([[tr["dna"][k] for k in axes_keys] for tr in self.ref_tracks], dtype=np.float32)

        # Compute full 2 x 4 correlation matrix
        corr_mat = np.zeros((2, 4), dtype=np.float32)
        for dim_i in range(2):
            v = coords[:, dim_i]
            v_std = float(np.std(v))
            for k_i in range(4):
                d_col = dna_arr[:, k_i]
                d_std = float(np.std(d_col))
                if v_std > 1e-6 and d_std > 1e-6:
                    r = float(np.corrcoef(v, d_col)[0, 1])
                    corr_mat[dim_i, k_i] = r if np.isfinite(r) else 0.0

        # Find globally best DISTINCT pair (i != j) maximizing |r(PC1, i)| + |r(PC2, j)|
        best_pair = (0, 1)
        best_sum = -1.0
        for i in range(4):
            for j in range(4):
                if i == j:
                    continue
                score = abs(float(corr_mat[0, i])) + abs(float(corr_mat[1, j]))
                if score > best_sum:
                    best_sum = score
                    best_pair = (i, j)

        signs = np.ones(2, dtype=np.float32)
        meta_list: List[Dict] = []

        for dim_i in range(2):
            ax_idx = best_pair[dim_i]
            primary_ax = axes_keys[ax_idx]
            primary_r = float(corr_mat[dim_i, ax_idx])

            if primary_r < 0:
                signs[dim_i] = -1.0
                row_corrs = {axes_keys[k]: float(-corr_mat[dim_i, k]) for k in range(4)}
            else:
                row_corrs = {axes_keys[k]: float(corr_mat[dim_i, k]) for k in range(4)}

            var_pct = int(round(float(explained_ratios[dim_i]) * 100.0))
            others = sorted(
                [(k, val) for k, val in row_corrs.items() if k != primary_ax],
                key=lambda kv: abs(kv[1]),
                reverse=True,
            )
            secondary = [kv for kv in others if abs(kv[1]) >= 0.35]

            labels = {}
            detail_lines = {}
            for lang in ("ko", "en", "ja", "zh"):
                hi_lbl, lo_lbl = AXIS_TRAITS[lang][primary_ax]
                ax_nm = AXIS_NAMES[lang][primary_ax]
                labels[lang] = f"← {lo_lbl} · {ax_nm} ({var_pct}%) · {hi_lbl} →"
                dim_name = {
                    "ko": "가로축" if dim_i == 0 else "세로축",
                    "en": "Horizontal Axis" if dim_i == 0 else "Vertical Axis",
                    "ja": "横軸" if dim_i == 0 else "縦軸",
                    "zh": "横轴" if dim_i == 0 else "纵轴",
                }[lang]

                if secondary:
                    sec_ax, sec_r = secondary[0]
                    sec_hi, sec_lo = AXIS_TRAITS[lang][sec_ax]
                    sec_dir = sec_hi if sec_r > 0 else sec_lo
                    if lang == "ko":
                        detail_lines[lang] = f"{dim_name} ({var_pct}%): 주로 **{ax_nm}** ({lo_lbl} ↔ {hi_lbl})을 보여주며, 양의 방향일수록 **{sec_dir}** 성향도 함께 강해집니다."
                    elif lang == "en":
                        detail_lines[lang] = f"{dim_name} ({var_pct}% variance): Mainly tracks **{ax_nm}** ({lo_lbl} ↔ {hi_lbl}), also leaning toward **{sec_dir}** on the high end."
                    elif lang == "ja":
                        detail_lines[lang] = f"{dim_name} ({var_pct}%): 主に **{ax_nm}**（{lo_lbl} ↔ {hi_lbl}）を表し、プラス方向ほど **{sec_dir}** の傾向も強まります。"
                    else:
                        detail_lines[lang] = f"{dim_name} ({var_pct}%): 主要体现 **{ax_nm}**（{lo_lbl} ↔ {hi_lbl}），越往正方向 **{sec_dir}** 的倾向也越明显。"
                else:
                    if lang == "ko":
                        detail_lines[lang] = f"{dim_name} ({var_pct}%): 주로 **{ax_nm}** ({lo_lbl} ↔ {hi_lbl}) 차이를 가장 크게 보여줍니다."
                    elif lang == "en":
                        detail_lines[lang] = f"{dim_name} ({var_pct}% variance): Primarily captures differences in **{ax_nm}** ({lo_lbl} ↔ {hi_lbl})."
                    elif lang == "ja":
                        detail_lines[lang] = f"{dim_name} ({var_pct}%): 主に **{ax_nm}**（{lo_lbl} ↔ {hi_lbl}）の違いを最も大きく表しています。"
                    else:
                        detail_lines[lang] = f"{dim_name} ({var_pct}%): 主要体现曲目之间在 **{ax_nm}**（{lo_lbl} ↔ {hi_lbl}）上的差异。"

            meta_list.append({
                "dim": dim_i + 1,
                "var_pct": var_pct,
                "primary_axis": primary_ax,
                "corrs": {k: round(val, 2) for k, val in row_corrs.items()},
                "labels": labels,
                "details": detail_lines,
            })

        return signs, meta_list

    def _build_archetypes(self) -> None:
        N = len(self.ref_tracks)
        track_mat = np.vstack([
            np.append(tr["med_A"], tr["pulse_clarity"]) for tr in self.ref_tracks
        ]).astype(np.float32)
        Z_tracks = self.track_scaler.fit_transform(track_mat)

        if N >= 3:
            self.track_pca = PCA(n_components=2, random_state=42)
            raw_coords = self.track_pca.fit_transform(Z_tracks)
            self.pca_signs, self.pca_axis_meta = self._interpret_pca_axes(
                raw_coords, self.track_pca.explained_variance_ratio_
            )
            self.ref_track_pca_coords = raw_coords * self.pca_signs[None, :]
        else:
            self.track_pca = None
            self.pca_signs = np.array([1.0, 1.0], dtype=np.float32)
            self.pca_axis_meta = []
            self.ref_track_pca_coords = np.zeros((N, 2), dtype=np.float32)

        best_labels = np.zeros(N, dtype=int)
        if N >= 6:
            max_k = min(4, N // 2)
            best_sil = -1.0
            dna_mat = np.array([
                [tr["dna"]["Texture"], tr["dna"]["Space"], tr["dna"]["Rhythm"], tr["dna"]["Tone"]]
                for tr in self.ref_tracks
            ], dtype=np.float32) / 25.0
            dna_mat[:, 1] *= 0.80
            cluster_feat = np.hstack([dna_mat * 1.35, Z_tracks * 0.45])

            for k in range(2, max_k + 1):
                km = KMeans(n_clusters=k, n_init=20, random_state=42)
                labels = km.fit_predict(cluster_feat)
                counts = np.bincount(labels)
                if np.min(counts) < 2:
                    continue
                sil = float(silhouette_score(cluster_feat, labels))
                if sil > best_sil:
                    best_sil = sil
                    best_labels = labels

        unique_ids = sorted(set(best_labels), key=lambda cid: int(np.sum(best_labels == cid)), reverse=True)
        self.archetypes = []
        for new_idx, cid in enumerate(unique_ids, 1):
            idxs = [i for i, lbl in enumerate(best_labels) if lbl == cid]
            members = [self.ref_tracks[i] for i in idxs]
            A_stack = np.vstack([m["A"] for m in members])
            cor = self._compute_corridor(A_stack)
            if len(members) < 3:
                for key in ("p10", "p25", "med", "p75", "p90", "scale"):
                    cor[key] = 0.7 * cor[key] + 0.3 * self.global_corridor[key]

            arch_dna = {
                ax: round(float(np.mean([m["dna"][ax] for m in members])), 1)
                for ax in ("Texture", "Space", "Rhythm", "Tone")
            }
            names = name_archetype_multilang(arch_dna, self.global_dna)
            B_stack = np.vstack([m["B_phys"] for m in members])

            self.archetypes.append({
                "id": new_idx,
                "names": names,
                "count": len(members),
                "share_pct": round(100.0 * len(members) / N, 1),
                "tracks": [m["name"] for m in members],
                "member_indices": idxs,
                "dna": arch_dna,
                "corridor": cor,
                "B_mean_raw": np.mean(B_stack, axis=0),
            })

    def _predict_A_taste_prob(self, A_mat: np.ndarray) -> np.ndarray:
        A_sc = self._soft_clip_z(self.scaler_A_taste.transform(A_mat))
        logits_lin = self.clf_A_taste.decision_function(A_sc)
        p_lin = 1.0 / (1.0 + np.exp(-np.clip(logits_lin / 2.2, -30.0, 30.0)))
        w_r = float(getattr(self, "taste_rbf_weight_A", 0.0))
        if w_r > 0.0 and self.clf_A_taste_rbf is not None:
            logits_r = self.clf_A_taste_rbf.decision_function(A_sc)
            p_rbf = 1.0 / (1.0 + np.exp(-np.clip(logits_r, -30.0, 30.0)))
            return (1.0 - w_r) * p_lin + w_r * p_rbf
        return p_lin

    def _predict_B_taste_prob(self, B_phys: np.ndarray) -> np.ndarray:
        B_t_sc = self._soft_clip_z(self.scaler_B_taste.transform(B_phys))
        logits_lin = self.clf_B_taste.decision_function(B_t_sc)
        p_lin = 1.0 / (1.0 + np.exp(-np.clip(logits_lin / 2.2, -30.0, 30.0)))
        w_r = float(getattr(self, "taste_rbf_weight_B", 0.0))
        if w_r > 0.0 and self.clf_B_taste_rbf is not None:
            logits_r = self.clf_B_taste_rbf.decision_function(B_t_sc)
            p_rbf = 1.0 / (1.0 + np.exp(-np.clip(logits_r, -30.0, 30.0)))
            return (1.0 - w_r) * p_lin + w_r * p_rbf
        return p_lin

    def _engine_b_window_scores(
        self, B_phys: np.ndarray, arch: Dict, mode: str = "discovery"
    ) -> Tuple[np.ndarray, np.ndarray]:
        B_scaled = self._soft_clip_z(self.scaler_B.transform(B_phys))
        logits_def = self.clf_B.decision_function(B_scaled)
        prob_def = 1.0 / (1.0 + np.exp(-logits_def / 2.2))

        if self.has_taste_head and self.clf_B_taste is not None:
            prob_taste = self._predict_B_taste_prob(B_phys)
            # Smoothly ramp Taste Head authority as real Contrast tracks grow (3 -> 8+ tracks)
            n_con = len(self.contrast_tracks)
            conf = float(np.clip((n_con - 1) / 7.0, 0.35, 1.0))
            if mode == "coach":
                w_taste = 0.30 * conf
            else:
                w_taste = 0.90 * conf
            disc_prob = w_taste * prob_taste + (1.0 - w_taste) * prob_def
        else:
            disc_prob = prob_def

        a_center = arch.get("B_center_sc", self.ref_B_mean)
        a_std = arch.get("B_std_sc", np.ones_like(a_center))
        a_med = arch.get("B_dist_med", self.ref_B_dist_med)

        dists = np.sqrt(np.mean(((B_scaled - a_center) / a_std) ** 2, axis=1))
        prox_thresh = 1.60 if mode == "discovery" else 1.10
        prox_factor = np.exp(-0.20 * np.maximum(0.0, (dists / a_med) - prox_thresh) ** 2)
        return (100.0 * disc_prob * prox_factor), B_scaled

    def score_candidate(
        self,
        data: Dict[str, np.ndarray],
        target_archetype_id: Optional[int] = None,
        lang: str = "ko",
    ) -> Dict:
        A_w = data["A"]
        B_phys = data["B"][:, :self.phys_dim]
        active = self.active_body_mask(data)

        A_act = A_w[active]
        B_act = B_phys[active]
        med_A = np.median(A_act, axis=0)
        pc = float(data["pulse_clarity"][0])
        dna = compute_4axis_dna(med_A, self.metric_names, pc)

        candidates = (
            [a for a in self.archetypes if a["id"] == target_archetype_id]
            if target_archetype_id is not None else self.archetypes
        )
        if not candidates:
            candidates = self.archetypes

        best_score_A_cor = -1.0
        best_rms_exc = 99.0
        best_arch = candidates[0]
        arch_breakdown = {}
        for arch in self.archetypes:
            exc = self._corridor_excess(A_act, arch["corridor"])
            rms_exc = np.sqrt(np.mean(exc ** 2, axis=1))
            sc_a = float(np.mean(100.0 * np.exp(-0.35 * (rms_exc ** 2))))
            mean_rms = float(np.mean(rms_exc))
            arch_breakdown[arch["id"]] = round(sc_a, 1)
            if arch in candidates:
                if sc_a > best_score_A_cor:
                    best_score_A_cor = sc_a
                    best_arch = arch
                if mean_rms < best_rms_exc:
                    best_rms_exc = mean_rms

        scores_B_w, _ = self._engine_b_window_scores(B_act, best_arch, mode="discovery")
        score_B_raw = float(np.mean(scores_B_w))

        # v4.5 Discovery Scoring: Orthogonal Late-Fusion (A37 + B24) * Soft OOD Gate (rms_exc > 1.8σ)
        if self.has_A_taste_head and self.clf_A_taste is not None and self.has_taste_head:
            n_con = len(self.contrast_tracks)
            conf = float(np.clip((n_con - 1) / 7.0, 0.35, 1.0))
            ood_gate = float(np.exp(-0.25 * max(0.0, best_rms_exc - 1.80) ** 2))

            prob_A = float(np.mean(self._predict_A_taste_prob(A_act)))
            score_A_disc = 100.0 * prob_A * ood_gate

            best_score_A = (1.0 - conf) * best_score_A_cor + conf * score_A_disc
            score_B = score_B_raw * ((1.0 - conf) + conf * ood_gate)
            w_A = 0.55 - 0.15 * conf  # Smoothly shifts 0.55/0.45 -> 0.40/0.60 as contrasts grow
            w_B = 1.0 - w_A
            total_score = w_A * best_score_A + w_B * score_B
        else:
            best_score_A = best_score_A_cor
            score_B = score_B_raw
            total_score = 0.55 * best_score_A + 0.45 * score_B

        med_exc = self._corridor_excess(med_A[None, :], best_arch["corridor"])[0]
        worst_i = int(np.argmax(np.abs(med_exc)))
        worst_m = self.metric_names[worst_i]
        worst_z = float(med_exc[worst_i])

        orig_lufs: Optional[float] = None
        if "orig_lufs" in data and len(data["orig_lufs"]) > 0:
            v_lufs = float(data["orig_lufs"][0])
            if np.isfinite(v_lufs):
                orig_lufs = round(v_lufs, 1)

        return {
            "total_score": round(total_score, 1),
            "score_A": round(best_score_A, 1),
            "score_B": round(score_B, 1),
            "best_arch_id": best_arch["id"],
            "best_arch_name": best_arch["names"].get(lang, best_arch["names"]["en"]),
            "arch_breakdown": arch_breakdown,
            "dna": dna,
            "est_bpm": round(float(data["est_bpm"][0]), 1),
            "pulse_clarity": round(pc, 2),
            "orig_lufs": orig_lufs,
            "diff_note": friendly_diff_note(worst_m, worst_z, lang),
            "diff_metric": worst_m,
            "diff_z": round(worst_z, 2),
        }

    def rescore_discovery_results(
        self,
        results: List[Dict],
        cache_dir: Path,
        target_archetype_id: Optional[int] = None,
        lang: str = "ko",
        mem_cache: Optional[Dict] = None,
    ) -> List[Dict]:
        if not self.is_fitted or not results:
            return results

        updated = []
        for r in results:
            prev_score = float(r.get("total_score", 0.0))
            data = None
            if r.get("mode") == "online":
                mk0 = f"dz_{r['id']}_0"
                mk1 = f"dz_{r['id']}_1"
                if mem_cache is not None and mk0 in mem_cache:
                    data = mem_cache[mk0][0]
                elif mem_cache is not None and mk1 in mem_cache:
                    data = mem_cache[mk1][0]
                else:
                    c1 = cache_dir / f"disc30_dz34_{r['id']}.npz"
                    c2 = cache_dir / f"disc30_ref34_{r['id']}.npz"
                    cf = c1 if c1.exists() else (c2 if c2.exists() else None)
                    if cf is not None:
                        z = np.load(cf, allow_pickle=False)
                        data = {k: z[k] for k in z.files if k != "hard_neg_B"}
            elif r.get("mode") == "local" and r.get("path"):
                fp = Path(r["path"])
                if fp.exists():
                    cf = _local_3pt_cache_file(fp, cache_dir)
                    mk = f"3pt_{cf.stem}"
                    if mem_cache is not None and mk in mem_cache:
                        data = mem_cache[mk]
                    elif cf.exists():
                        z = np.load(cf, allow_pickle=False)
                        data = {k: z[k] for k in z.files}

            if data is not None and data["A"].shape[1] == len(self.metric_names):
                sc = self.score_candidate(data, target_archetype_id=target_archetype_id, lang=lang)
                new_r = {**r, **sc}
                new_r["score_delta"] = round(float(sc["total_score"]) - prev_score, 1)
                updated.append(new_r)
            else:
                updated.append(r)

        updated.sort(key=lambda x: x["total_score"], reverse=True)
        return updated

    def diagnose_full_demo(
        self,
        data: Dict[str, np.ndarray],
        target_archetype_id: Optional[int] = None,
        lang: str = "ko",
    ) -> Dict:
        A_demo = data["A"]
        B_phys = data["B"][:, :self.phys_dim]
        times = data["times"]
        rms = data["rms"]
        active_mask = self.active_body_mask(data)

        demo_med_A = np.median(A_demo[active_mask], axis=0)
        demo_pc = float(data["pulse_clarity"][0])
        demo_dna = compute_4axis_dna(demo_med_A, self.metric_names, demo_pc)

        if self.track_pca is not None:
            z_demo_tr = self.track_scaler.transform(np.append(demo_med_A, demo_pc)[None, :])
            pca_coord = (self.track_pca.transform(z_demo_tr)[0] * self.pca_signs).tolist()
        else:
            pca_coord = [0.0, 0.0]

        arch_scores = []
        for arch in self.archetypes:
            exc_a = self._corridor_excess(A_demo[active_mask], arch["corridor"])
            rms_exc = np.sqrt(np.mean(exc_a ** 2, axis=1))
            sc_a = float(np.mean(100.0 * np.exp(-0.35 * (rms_exc ** 2))))
            arch_scores.append((sc_a, arch))
        arch_scores.sort(key=lambda x: x[0], reverse=True)

        if target_archetype_id is not None:
            matched = [a for _, a in arch_scores if a["id"] == target_archetype_id]
            best_arch = matched[0] if matched else arch_scores[0][1]
        else:
            best_arch = arch_scores[0][1]

        target_cor = best_arch["corridor"]
        excess_all = self._corridor_excess(A_demo, target_cor)
        rms_exc_all = np.sqrt(np.mean(excess_all ** 2, axis=1))
        scores_A = 100.0 * np.exp(-0.35 * (rms_exc_all ** 2))

        scores_B, B_scaled = self._engine_b_window_scores(B_phys, best_arch, mode="coach")
        scores_total = 0.60 * scores_A + 0.40 * scores_B

        med_excess = self._corridor_excess(demo_med_A[None, :], target_cor)[0]
        dev_list = []
        for idx, m_name in enumerate(self.metric_names):
            dev_list.append({
                "metric": m_name,
                "label": friendly_metric_name(m_name, lang),
                "z_excess": float(med_excess[idx]),
                "abs_excess": float(abs(med_excess[idx])),
                "demo_val": float(demo_med_A[idx]),
                "ref_p25": float(target_cor["p25"][idx]),
                "ref_p75": float(target_cor["p75"][idx]),
            })
        dev_list.sort(key=lambda d: d["abs_excess"], reverse=True)

        w_B = self.clf_B.coef_[0]
        demo_B_mean = np.mean(B_scaled[active_mask], axis=0)
        arch_B_center = best_arch.get("B_center_sc", self.ref_B_mean)
        diff_B = demo_B_mean - arch_B_center
        per_bank_dim = 4 * self.tdrc.n_nodes
        bank_attr = {}
        for b_idx, b_name in enumerate(DualClockTDRC.PHYS_BANKS):
            sl = slice(b_idx * per_bank_dim, (b_idx + 1) * per_bank_dim)
            bank_attr[b_name] = float(np.dot(w_B[sl], diff_B[sl]))

        # Stage 1: Track-wide Mix vs. Arrangement cross-diagnosed coaching cards
        med_exc_map = {m_name: float(med_excess[i]) for i, m_name in enumerate(self.metric_names)}
        coach_tips: List[Dict[str, str]] = []
        seen_tip_texts: Set[str] = set()
        for d in dev_list[:8]:
            card = classify_and_format_tip(d, med_exc_map, lang)
            if card and card["text"] not in seen_tip_texts:
                seen_tip_texts.add(card["text"])
                coach_tips.append(card)
            if len(coach_tips) >= 4:
                break
        tips = [c["text"] for c in coach_tips]

        # Stage 1: Per-section weakest spots + targeted section prescriptions
        active_indices = np.where(active_mask)[0]
        sorted_act = active_indices[np.argsort(scores_total[active_indices])]
        weak_sections = []
        for idx in sorted_act:
            t_c = float(times[idx])
            if all(abs(t_c - w["time"]) >= 12.0 for w in weak_sections):
                w_exc = excess_all[idx]
                w_exc_map = {m_name: float(w_exc[j]) for j, m_name in enumerate(self.metric_names)}
                w_order = np.argsort(np.abs(w_exc))[::-1]
                worst_i = int(w_order[0])
                w_m = self.metric_names[worst_i]
                w_z = float(w_exc[worst_i])

                sec_tips: List[Dict[str, str]] = []
                sec_seen: Set[str] = set()
                for wi in w_order[:5]:
                    m_i = self.metric_names[int(wi)]
                    z_i = float(w_exc[int(wi)])
                    if abs(z_i) < 0.45:
                        break
                    scard = classify_and_format_tip({"metric": m_i, "z_excess": z_i}, w_exc_map, lang)
                    if scard and scard["text"] not in sec_seen:
                        sec_seen.add(scard["text"])
                        sec_tips.append(scard)
                    if len(sec_tips) >= 2:
                        break

                weak_sections.append({
                    "time": t_c,
                    "start_sec": max(0, int(round(t_c - 4.0))),
                    "end_sec": min(int(round(float(data["duration"][0]))), int(round(t_c + 4.0))),
                    "score": float(scores_total[idx]),
                    "score_A": float(scores_A[idx]),
                    "score_B": float(scores_B[idx]),
                    "top_issue_raw": w_m,
                    "top_issue_friendly": friendly_diff_note(w_m, w_z, lang),
                    "issue_z": w_z,
                    "section_tips": sec_tips,
                })
            if len(weak_sections) >= 3:
                break

        # Stage 1: Arrangement Energy Arc & Low-End Phase / Mono Guard
        arrangement_arc = analyze_arrangement_arc(
            A_demo, rms, active_mask, float(data["duration"][0]), self.metric_names, lang
        )
        low_end_phase = analyze_low_end_phase(
            A_demo, times, active_mask, self.metric_names, lang
        )

        band_names = [b[0] for b in BANDS]
        clr_idx = [self.metric_names.index(f"{b}_CLR_dB") for b in band_names]
        eq_data = {
            "bands": band_names,
            "band_labels": [BAND_LABELS_MULTILINE[lang][b] for b in band_names],
            "p10": target_cor["p10"][clr_idx].tolist(),
            "p25": target_cor["p25"][clr_idx].tolist(),
            "med": target_cor["med"][clr_idx].tolist(),
            "p75": target_cor["p75"][clr_idx].tolist(),
            "p90": target_cor["p90"][clr_idx].tolist(),
            "demo": demo_med_A[clr_idx].tolist(),
        }

        return {
            "overall_score": round(float(np.mean(scores_total[active_mask])), 1),
            "score_A": round(float(np.mean(scores_A[active_mask])), 1),
            "score_B": round(float(np.mean(scores_B[active_mask])), 1),
            "duration": float(data["duration"][0]),
            "est_bpm": round(float(data["est_bpm"][0]), 1),
            "pulse_clarity": round(demo_pc, 2),
            "dna": demo_dna,
            "pca_coord": pca_coord,
            "best_arch": best_arch,
            "arch_scores": [(round(sc, 1), a) for sc, a in arch_scores],
            "times": times.tolist(),
            "rms": rms.tolist(),
            "active_mask": active_mask.tolist(),
            "scores_total": scores_total.tolist(),
            "scores_A": scores_A.tolist(),
            "scores_B": scores_B.tolist(),
            "deviations": dev_list,
            "bank_attr": bank_attr,
            "weak_sections": weak_sections,
            "mixing_tips": tips,
            "coach_tips": coach_tips,
            "arrangement_arc": arrangement_arc,
            "low_end_phase": low_end_phase,
            "eq_data": eq_data,
        }


# ==============================================================================
# Deezer Public API Helpers (Strict Evaluated-Track Deduplication)
# ==============================================================================
def deezer_get_json(endpoint: str, params: Optional[Dict] = None) -> Dict:
    url = f"{DEEZER_BASE}{endpoint}"
    if params:
        url += "?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    for attempt in range(2):
        try:
            with urllib.request.urlopen(req, timeout=12) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
            if "error" in payload:
                if payload["error"].get("code") == 4 and attempt == 0:
                    time.sleep(1.5)
                    continue
                return {}
            return payload
        except Exception:
            if attempt == 0:
                time.sleep(0.7)
    return {}


def is_junk_track(title: str, artist: str) -> bool:
    return bool(JUNK_PATTERN.search(f"{title} {artist}"))


def _split_artist_title_query(query: str) -> Optional[Tuple[str, str]]:
    """Detect explicit 'Artist - Title' (or '—', ' / ') queries for exact structured search."""
    q = unicodedata.normalize("NFKC", query or "").strip()
    for sep in (" - ", " — ", " – ", " / "):
        if sep in q:
            left, right = q.split(sep, 1)
            a, t = left.strip(), right.strip()
            if a and t:
                return a, t
    return None


def _search_relevance_score(item: Dict, query: str, split_pair: Optional[Tuple[str, str]]) -> float:
    """Rank search results ONLY for finding the exact song a user typed (never used in sonic scoring)."""
    art_n = normalize_text_token(item.get("artist", ""))
    tit_n = normalize_text_token(item.get("title", ""))
    combined = f"{art_n} {tit_n}"
    score = 0.0
    if split_pair is not None:
        qa = normalize_text_token(split_pair[0])
        qt = normalize_text_token(split_pair[1])
        if qa and qa == art_n:
            score += 4.0
        elif qa and (qa in art_n or art_n in qa):
            score += 2.0
        if qt and qt == tit_n:
            score += 4.0
        elif qt and (qt in tit_n or tit_n in qt):
            score += 2.0
    else:
        q_norm = normalize_text_token(query)
        if q_norm and (q_norm == tit_n or q_norm == art_n or q_norm == f"{art_n}{tit_n}"):
            score += 5.0
        tokens = [normalize_text_token(tok) for tok in re.split(r"[\s\-–—/]+", query) if normalize_text_token(tok)]
        if tokens:
            hits = sum(1 for tok in tokens if tok in combined)
            score += 3.0 * (hits / len(tokens))
    return score


def search_deezer_tracks(query: str, limit: int = 10) -> List[Dict]:
    split_pair = _split_artist_title_query(query)
    raw_tracks: List[Dict] = []
    if split_pair is not None:
        qa, qt = split_pair
        res_exact = deezer_get_json("/search/track", {"q": f'artist:"{qa}" track:"{qt}"', "limit": limit})
        raw_tracks.extend(res_exact.get("data", []))
        if len(raw_tracks) < limit:
            res_broad = deezer_get_json("/search/track", {"q": f"{qa} {qt}", "limit": limit})
            raw_tracks.extend(res_broad.get("data", []))
    else:
        res = deezer_get_json("/search/track", {"q": query, "limit": limit})
        raw_tracks.extend(res.get("data", []))

    items = []
    seen_fps: Set[str] = set()
    for tr in raw_tracks:
        if not tr.get("preview"):
            continue
        title = tr.get("title", "")
        artist = tr.get("artist", {}).get("name", "")
        if is_junk_track(title, artist):
            continue
        fp = track_fingerprint(artist, title)
        if fp and fp in seen_fps:
            continue
        if fp:
            seen_fps.add(fp)
        items.append({
            "id": str(tr["id"]),
            "provider": "deezer",
            "artist": artist,
            "title": title,
            "album": tr.get("album", {}).get("title", ""),
            "cover": tr.get("album", {}).get("cover_small", ""),
            "preview": tr["preview"],
            "link": tr.get("link", ""),
        })
        if len(items) >= limit:
            break
    return items


def fetch_deezer_track_meta(track_id: str) -> Optional[Dict]:
    """Fetch fresh metadata + non-expired 30s preview URL for a single Deezer track ID."""
    tid = str(track_id).strip()
    if not tid.isdigit():
        return None
    tr = deezer_get_json(f"/track/{tid}")
    if not tr or not tr.get("id"):
        return None
    return {
        "id": str(tr["id"]),
        "provider": "deezer",
        "artist": tr.get("artist", {}).get("name", ""),
        "title": tr.get("title", ""),
        "album": tr.get("album", {}).get("title", ""),
        "cover": tr.get("album", {}).get("cover_small", ""),
        "preview": tr.get("preview", ""),
        "link": tr.get("link", ""),
    }


def refresh_deezer_previews(items: List[Dict], max_items: int = 20) -> int:
    """
    Refresh expired Deezer 30s preview MP3 URLs in place for up to `max_items` tracks
    without altering scores, rankings, or user library state.
    """
    targets = [
        it for it in items[:max_items]
        if str(it.get("id", "")).isdigit() and it.get("mode", "online") == "online"
    ]
    if not targets:
        return 0

    def _fetch_one(it: Dict) -> Tuple[Dict, Optional[Dict]]:
        return it, fetch_deezer_track_meta(str(it["id"]))

    updated = 0
    with ThreadPoolExecutor(max_workers=3) as pool:
        for it, fresh in pool.map(_fetch_one, targets):
            if fresh and fresh.get("preview"):
                it["preview"] = fresh["preview"]
                if not it.get("link") and fresh.get("link"):
                    it["link"] = fresh["link"]
                if not it.get("artist") and fresh.get("artist"):
                    it["artist"] = fresh["artist"]
                if not it.get("title") and fresh.get("title"):
                    it["title"] = fresh["title"]
                updated += 1
    return updated


def resolve_online_ids_to_library(
    id_buckets: Dict[str, List[str]],
    progress_cb: Optional[Callable[[float, str], None]] = None,
) -> Tuple[Dict[str, List[Dict]], int]:
    """
    Restore a Cloud library dictionary from URL-decoded Deezer & iTunes track IDs.
    Deezer IDs resolve in parallel; iTunes IDs resolve in batched /lookup calls; dismissed IDs restore instantly.
    """
    lib = empty_library()
    dz_tasks: List[Tuple[str, str]] = []
    it_tasks: List[Tuple[str, str]] = []
    for bkt in ("online_refs", "online_contrast"):
        for tid in id_buckets.get(bkt, []):
            s_tid = str(tid)
            if is_itunes_track_id(s_tid):
                it_tasks.append((bkt, s_tid))
            elif s_tid.isdigit():
                dz_tasks.append((bkt, s_tid))

    total = len(dz_tasks) + len(it_tasks)
    done_cnt = 0
    restored_active = 0

    if it_tasks:
        it_map = fetch_itunes_tracks_batch([tid for _, tid in it_tasks])
        for bkt, tid in it_tasks:
            done_cnt += 1
            meta = it_map.get(tid)
            if meta is not None:
                if add_item_to_library_dict(lib, bkt, meta):
                    restored_active += 1
            if progress_cb and total > 0:
                lbl = f"{meta['artist']} - {meta['title']}" if meta else tid
                progress_cb(done_cnt / total, lbl)

    if dz_tasks:
        def _resolve_one(pair: Tuple[str, str]) -> Tuple[str, str, Optional[Dict]]:
            bkt, tid = pair
            return bkt, tid, fetch_deezer_track_meta(tid)

        with ThreadPoolExecutor(max_workers=3) as pool:
            for bkt, tid, meta in pool.map(_resolve_one, dz_tasks):
                done_cnt += 1
                if meta is not None:
                    if add_item_to_library_dict(lib, bkt, meta):
                        restored_active += 1
                if progress_cb and total > 0:
                    lbl = f"{meta['artist']} - {meta['title']}" if meta else tid
                    progress_cb(done_cnt / total, lbl)

    for tid in id_buckets.get("dismissed", []):
        add_item_to_library_dict(lib, "dismissed", {"id": str(tid), "artist": "", "title": ""})

    return lib, restored_active


def resolve_starter_preset(preset_key: str) -> List[Dict]:
    pairs = STARTER_PRESETS.get(preset_key, [])
    found = []
    seen: Set[str] = set()
    for artist, title in pairs:
        hits = search_deezer_tracks(f'artist:"{artist}" track:"{title}"', limit=3)
        if not hits:
            hits = search_deezer_tracks(f"{artist} {title}", limit=3)
        if hits and hits[0]["id"] not in seen:
            seen.add(hits[0]["id"])
            found.append(hits[0])
        time.sleep(0.10)
    return found



# ==============================================================================
# Multi-Source Discovery: Apple iTunes (Zero-Key 30s M4A) & Last.fm (Scene Graph)
# NOTE: External metadata/graphs ONLY gather candidate audio previews.
#       All scoring & ranking remains 100% pure audio waveform physics (Engine A & B).
# ==============================================================================
def itunes_get_json(endpoint: str, params: Optional[Dict] = None) -> Dict:
    url = f"{ITUNES_BASE}{endpoint}"
    if params:
        url += "?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    for attempt in range(2):
        try:
            with urllib.request.urlopen(req, timeout=12) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception:
            if attempt == 0:
                time.sleep(0.8)
    return {}


def _parse_itunes_track_item(tr: Dict) -> Optional[Dict]:
    if tr.get("wrapperType") not in ("track", None):
        return None
    if tr.get("kind") and tr.get("kind") != "song":
        return None
    preview = tr.get("previewUrl", "")
    tid = tr.get("trackId")
    if not preview or not tid:
        return None
    title = tr.get("trackName", "")
    artist = tr.get("artistName", "")
    if is_junk_track(title, artist):
        return None
    return {
        "id": f"it_{tid}",
        "provider": "itunes",
        "artist": artist,
        "title": title,
        "album": tr.get("collectionName", ""),
        "cover": tr.get("artworkUrl60", ""),
        "preview": preview,
        "link": tr.get("trackViewUrl", ""),
    }


def search_itunes_tracks(query: str, limit: int = 10, country: str = "auto") -> List[Dict]:
    countries = detect_itunes_countries(query) if (not country or country == "auto") else [country]
    items: List[Dict] = []
    seen_ids: Set[str] = set()
    seen_fps: Set[str] = set()
    for ctry in countries:
        res = itunes_get_json(
            "/search",
            {"term": query, "media": "music", "entity": "song", "limit": min(50, max(1, limit)), "country": ctry},
        )
        for tr in res.get("results", []):
            parsed = _parse_itunes_track_item(tr)
            if not parsed or parsed["id"] in seen_ids:
                continue
            fp = track_fingerprint(parsed["artist"], parsed["title"])
            if fp and fp in seen_fps:
                continue
            seen_ids.add(parsed["id"])
            if fp:
                seen_fps.add(fp)
            items.append(parsed)
            if len(items) >= limit:
                return items
    return items


def fetch_itunes_tracks_batch(track_ids: List[str]) -> Dict[str, Dict]:
    """Batch-resolve up to 40 iTunes IDs per /lookup call, with JP/KR storefront fallback for regional tracks."""
    raw_nums = [str(tid)[3:] for tid in track_ids if is_itunes_track_id(tid)]
    out: Dict[str, Dict] = {}

    def _lookup_chunk(nums: List[str], ctry: Optional[str] = None) -> None:
        for start in range(0, len(nums), 40):
            chunk = nums[start:start + 40]
            if not chunk:
                continue
            params = {"id": ",".join(chunk), "entity": "song"}
            if ctry:
                params["country"] = ctry
            res = itunes_get_json("/lookup", params)
            for tr in res.get("results", []):
                parsed = _parse_itunes_track_item(tr)
                if parsed and parsed["id"] not in out:
                    out[parsed["id"]] = parsed
            if start + 40 < len(nums):
                time.sleep(0.25)

    _lookup_chunk(raw_nums, ctry=None)
    for fb_ctry in ("JP", "KR"):
        missing = [n for n in raw_nums if f"it_{n}" not in out]
        if not missing:
            break
        _lookup_chunk(missing, ctry=fb_ctry)
    return out


def fetch_itunes_track_meta(track_id: str) -> Optional[Dict]:
    if not is_itunes_track_id(track_id):
        return None
    return fetch_itunes_tracks_batch([track_id]).get(str(track_id))


def search_online_tracks(query: str, limit: int = 10, source: str = "hybrid") -> List[Dict]:
    """
    Search tracks across Deezer, Apple iTunes (non-expiring 30s M4A), or Hybrid (both merged).
    Deduplicates by normalized (artist, title) fingerprint so missing Deezer songs surface from iTunes.
    """
    if source == "deezer":
        return search_deezer_tracks(query, limit=limit)
    if source == "itunes":
        return search_itunes_tracks(query, limit=limit)

    dz_items: List[Dict] = []
    it_items: List[Dict] = []
    with ThreadPoolExecutor(max_workers=2) as pool:
        f_dz = pool.submit(search_deezer_tracks, query, limit)
        f_it = pool.submit(search_itunes_tracks, query, limit)
        try:
            dz_items = f_dz.result()
        except Exception:
            dz_items = []
        try:
            it_items = f_it.result()
        except Exception:
            it_items = []

    merged: List[Dict] = []
    seen_fps: Set[str] = set()
    # Interleave Deezer & iTunes so both catalogs surface cleanly in the top results
    max_len = max(len(dz_items), len(it_items))
    for i in range(max_len):
        for bucket in (dz_items, it_items):
            if i >= len(bucket):
                continue
            item = bucket[i]
            fp = track_fingerprint(item.get("artist", ""), item.get("title", ""))
            if fp and fp in seen_fps:
                continue
            if fp:
                seen_fps.add(fp)
            merged.append(item)
            if len(merged) >= limit * 2:
                break
        if len(merged) >= limit * 2:
            break

    split_pair = _split_artist_title_query(query)
    merged.sort(key=lambda it: _search_relevance_score(it, query, split_pair), reverse=True)
    return merged[:limit]


def _artists_match_strict(target_artist: str, cand_artist: str) -> bool:
    t_norm = normalize_text_token(target_artist)
    c_norm = normalize_text_token(cand_artist)
    if not t_norm or not c_norm:
        return False
    return t_norm == c_norm


def resolve_artist_tracks_itunes(artist_name: str, limit: int = 8) -> List[Dict]:
    """Fetch 30s M4A previews for an exact artist match from Apple iTunes (auto JP/KR/US storefront)."""
    ctry = detect_itunes_countries(artist_name)[0]
    res = itunes_get_json(
        "/search",
        {"term": artist_name, "media": "music", "entity": "song", "attribute": "artistTerm", "limit": 20, "country": ctry},
    )
    items: List[Dict] = []
    seen_fps: Set[str] = set()
    for tr in res.get("results", []):
        parsed = _parse_itunes_track_item(tr)
        if not parsed:
            continue
        if not _artists_match_strict(artist_name, parsed["artist"]):
            continue
        fp = track_fingerprint(parsed["artist"], parsed["title"])
        if fp and fp in seen_fps:
            continue
        if fp:
            seen_fps.add(fp)
        items.append(parsed)
        if len(items) >= limit:
            break
    return items


def resolve_artist_tracks_deezer(artist_name: str, limit: int = 12) -> Tuple[List[Dict], int]:
    """Resolve an artist name on Deezer and return (tracks, nb_fan)."""
    res = deezer_get_json("/search/artist", {"q": artist_name, "limit": 5})
    matched = None
    for a in res.get("data", []):
        if _artists_match_strict(artist_name, a.get("name", "")):
            matched = a
            break
    if matched is None:
        return [], -1
    aid = int(matched["id"])
    aname = matched.get("name", artist_name)
    fans = int(matched.get("nb_fan", -1))
    top_res = deezer_get_json(f"/artist/{aid}/top", {"limit": limit})
    tracks: List[Dict] = []
    for tr in top_res.get("data", []):
        if not tr.get("preview") or is_junk_track(tr.get("title", ""), aname):
            continue
        tracks.append({
            "id": str(tr["id"]),
            "provider": "deezer",
            "artist": aname,
            "title": tr.get("title", "Unknown"),
            "album": tr.get("album", {}).get("title", ""),
            "cover": tr.get("album", {}).get("cover_small", ""),
            "fans": fans,
            "rank": int(tr.get("rank", 0)),
            "preview": tr["preview"],
            "link": tr.get("link", ""),
        })
    return tracks, fans


def lastfm_get_json(method: str, api_key: str, params: Optional[Dict] = None) -> Dict:
    q = {"method": method, "api_key": api_key.strip(), "format": "json"}
    if params:
        q.update(params)
    url = f"{LASTFM_BASE}?{urllib.parse.urlencode(q)}"
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    for attempt in range(2):
        try:
            with urllib.request.urlopen(req, timeout=12) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception:
            if attempt == 0:
                time.sleep(0.6)
    return {}


def _as_list(val) -> List:
    if isinstance(val, list):
        return val
    if isinstance(val, dict):
        return [val]
    return []


def _fetch_lastfm_listeners(artist_name: str, api_key: str) -> int:
    res = lastfm_get_json("artist.getInfo", api_key, {"artist": artist_name, "autocorrect": 1})
    try:
        return int(res.get("artist", {}).get("stats", {}).get("listeners", -1))
    except Exception:
        return -1


def _resolve_lastfm_candidates_audio(
    selected_artists: List[Tuple[str, int]],
    max_candidates: int,
    max_per_artist: int,
    randomize: bool,
    prefer_audio: str,
    exclude_ids: Set[str],
    exclude_fps: Set[str],
    status_cb: Optional[Callable[[str], None]] = None,
    graph_source: str = "lastfm",
) -> List[Dict]:
    candidates: List[Dict] = []
    seen_tids: Set[str] = set(exclude_ids)
    seen_fps: Set[str] = set(exclude_fps)
    per_art_cap = max(1, min(3, int(max_per_artist)))

    for aname, listeners in selected_artists:
        if len(candidates) >= max_candidates:
            break
        if status_cb:
            status_cb(f"Resolving audio: {aname}...")

        tracks: List[Dict] = []
        audio_src = ""
        if prefer_audio == "itunes_deezer":
            tracks = resolve_artist_tracks_itunes(aname, limit=10)
            audio_src = "itunes"
            if not tracks:
                tracks, _ = resolve_artist_tracks_deezer(aname, limit=12)
                audio_src = "deezer"
            time.sleep(0.22)  # Polite pacing for Apple iTunes rate limit
        else:
            tracks, _ = resolve_artist_tracks_deezer(aname, limit=12)
            audio_src = "deezer"
            if not tracks:
                tracks = resolve_artist_tracks_itunes(aname, limit=10)
                audio_src = "itunes"
                time.sleep(0.22)
            else:
                time.sleep(0.09)

        if not tracks:
            continue
        if randomize:
            random.shuffle(tracks)

        added_for_artist = 0
        for tr in tracks:
            tid = str(tr["id"])
            title = tr.get("title", "Unknown")
            art_disp = tr.get("artist", aname)
            fp = track_fingerprint(art_disp, title)
            t_only = normalize_text_token(title)
            if tid in seen_tids or (fp and fp in seen_fps) or (t_only and t_only in seen_fps):
                continue
            seen_tids.add(tid)
            if fp:
                seen_fps.add(fp)
            candidates.append({
                "id": tid,
                "provider": audio_src,
                "graph_source": graph_source,
                "artist": art_disp,
                "title": title,
                "album": tr.get("album", ""),
                "cover": tr.get("cover", ""),
                "fans": listeners,
                "fans_kind": "listeners",
                "rank": int(tr.get("rank", 0)),
                "preview": tr["preview"],
                "link": tr.get("link", ""),
            })
            added_for_artist += 1
            if added_for_artist >= per_art_cap or len(candidates) >= max_candidates:
                break

    return candidates


def gather_by_lastfm_similar(
    seed_artists: List[str],
    api_key: str,
    min_listeners: int = 500,
    max_listeners: Optional[int] = 300000,
    max_candidates: int = 24,
    max_per_artist: int = 2,
    randomize: bool = True,
    prefer_new_artists: bool = True,
    prefer_audio: str = "deezer_itunes",
    seen_artists: Optional[Set[str]] = None,
    exclude_ids: Optional[Set[str]] = None,
    exclude_fps: Optional[Set[str]] = None,
    status_cb: Optional[Callable[[str], None]] = None,
) -> Tuple[List[Dict], str]:
    """
    Use Last.fm's dense 2-hop artist.getSimilar graph + listener range ONLY to gather
    candidate bands, then resolve 30s audio via Deezer/iTunes for 100% pure waveform scoring.
    """
    key = (api_key or "").strip()
    if not key:
        return [], "missing_key"

    skip_ids = set(exclude_ids or set())
    skip_fps = set(exclude_fps or set())
    seen_art_norm = {normalize_text_token(a) for a in (seen_artists or set()) if normalize_text_token(a)}
    min_l = max(0, int(min_listeners))
    max_l = int(max_listeners) if max_listeners is not None else None
    if max_l is not None and max_l < min_l:
        min_l, max_l = max_l, min_l

    seed_norm: Set[str] = {normalize_text_token(s) for s in seed_artists if normalize_text_token(s)}
    discovered: Dict[str, str] = {}  # norm_name -> display_name

    for name in seed_artists:
        if status_cb:
            status_cb(f"Last.fm graph: {name}...")
        res1 = lastfm_get_json("artist.getSimilar", key, {"artist": name, "limit": 35, "autocorrect": 1})
        if "error" in res1:
            code = int(res1.get("error", 0))
            if code in (10, 26, 29):
                return [], f"api_error:{res1.get('message', 'Invalid Last.fm API key')}"
            continue
        hop1_raw = _as_list(res1.get("similarartists", {}).get("artist", []))
        hop1_names: List[str] = []
        for a in hop1_raw:
            anm = str(a.get("name", "")).strip()
            kn = normalize_text_token(anm)
            if not kn or kn in seed_norm or is_junk_track("", anm):
                continue
            discovered.setdefault(kn, anm)
            hop1_names.append(anm)
        time.sleep(0.15)

        if hop1_names:
            if randomize:
                random.shuffle(hop1_names)
            for h1 in hop1_names[:4]:
                res2 = lastfm_get_json("artist.getSimilar", key, {"artist": h1, "limit": 20, "autocorrect": 1})
                for a in _as_list(res2.get("similarartists", {}).get("artist", [])):
                    anm = str(a.get("name", "")).strip()
                    kn = normalize_text_token(anm)
                    if kn and kn not in seed_norm and not is_junk_track("", anm):
                        discovered.setdefault(kn, anm)
                time.sleep(0.12)

    if not discovered:
        return [], ""

    pool_names = list(discovered.values())
    if prefer_new_artists and seen_art_norm:
        unseen = [n for n in pool_names if normalize_text_token(n) not in seen_art_norm]
        seen_part = [n for n in pool_names if normalize_text_token(n) in seen_art_norm]
        if randomize:
            random.shuffle(unseen)
            random.shuffle(seen_part)
        pool_names = unseen + seen_part
    elif randomize:
        random.shuffle(pool_names)

    # Query Last.fm listener counts on a bounded shortlist so API latency stays low (~2-4s)
    shortlist = pool_names[:min(len(pool_names), max(max_candidates * 2, 34))]
    if status_cb:
        status_cb(f"Checking Last.fm listener range ({len(shortlist)} artists)...")

    info_pairs: List[Tuple[str, int]] = []
    with ThreadPoolExecutor(max_workers=3) as pool:
        for anm, lst in zip(shortlist, pool.map(lambda n: _fetch_lastfm_listeners(n, key), shortlist)):
            info_pairs.append((anm, lst))

    def _in_range(val: int, lo: int, hi: Optional[int]) -> bool:
        if val < 0:
            return lo == 0
        return val >= lo and (hi is None or val <= hi)

    selected = [(n, lst) for n, lst in info_pairs if _in_range(lst, min_l, max_l)]
    if len(selected) < 4:
        relax_lo = max(0, min_l // 4)
        relax_hi = (max_l * 4 if max_l is not None else None)
        selected = [(n, lst) for n, lst in info_pairs if _in_range(lst, relax_lo, relax_hi)]
    if len(selected) < 3:
        selected = info_pairs

    if not randomize:
        selected.sort(key=lambda x: x[1] if x[1] >= 0 else 10**9)

    cands = _resolve_lastfm_candidates_audio(
        selected, max_candidates=max_candidates, max_per_artist=max_per_artist,
        randomize=randomize, prefer_audio=prefer_audio,
        exclude_ids=skip_ids, exclude_fps=skip_fps, status_cb=status_cb,
    )
    return cands, ""


def gather_by_lastfm_tags(
    tags: List[str],
    api_key: str,
    min_listeners: int = 500,
    max_listeners: Optional[int] = 300000,
    max_candidates: int = 24,
    max_per_artist: int = 2,
    randomize: bool = True,
    prefer_new_artists: bool = True,
    prefer_audio: str = "deezer_itunes",
    seen_artists: Optional[Set[str]] = None,
    exclude_ids: Optional[Set[str]] = None,
    exclude_fps: Optional[Set[str]] = None,
    status_cb: Optional[Callable[[str], None]] = None,
) -> Tuple[List[Dict], str]:
    """
    Use Last.fm tag.getTopArtists (including deeper pages 2-6 for underground scenes)
    to gather candidate artists, then resolve 30s audio via Deezer/iTunes.
    """
    key = (api_key or "").strip()
    if not key:
        return [], "missing_key"

    skip_ids = set(exclude_ids or set())
    skip_fps = set(exclude_fps or set())
    seen_art_norm = {normalize_text_token(a) for a in (seen_artists or set()) if normalize_text_token(a)}
    min_l = max(0, int(min_listeners))
    max_l = int(max_listeners) if max_listeners is not None else None
    if max_l is not None and max_l < min_l:
        min_l, max_l = max_l, min_l

    discovered: Dict[str, str] = {}
    for tg in tags:
        if status_cb:
            status_cb(f"Last.fm tag: {tg}...")
        pages = sorted(random.sample([1, 2, 3, 4, 5, 6], k=2)) if randomize else [1, 2]
        for pg in pages:
            res = lastfm_get_json("tag.getTopArtists", key, {"tag": tg, "limit": 35, "page": pg})
            if "error" in res:
                code = int(res.get("error", 0))
                if code in (10, 26, 29):
                    return [], f"api_error:{res.get('message', 'Invalid Last.fm API key')}"
                continue
            for a in _as_list(res.get("topartists", {}).get("artist", [])):
                anm = str(a.get("name", "")).strip()
                kn = normalize_text_token(anm)
                if kn and not is_junk_track("", anm):
                    discovered.setdefault(kn, anm)
            time.sleep(0.14)

    if not discovered:
        return [], ""

    pool_names = list(discovered.values())
    if prefer_new_artists and seen_art_norm:
        unseen = [n for n in pool_names if normalize_text_token(n) not in seen_art_norm]
        seen_part = [n for n in pool_names if normalize_text_token(n) in seen_art_norm]
        if randomize:
            random.shuffle(unseen)
            random.shuffle(seen_part)
        pool_names = unseen + seen_part
    elif randomize:
        random.shuffle(pool_names)

    shortlist = pool_names[:min(len(pool_names), max(max_candidates * 2, 34))]
    info_pairs: List[Tuple[str, int]] = []
    with ThreadPoolExecutor(max_workers=3) as pool:
        for anm, lst in zip(shortlist, pool.map(lambda n: _fetch_lastfm_listeners(n, key), shortlist)):
            info_pairs.append((anm, lst))

    def _in_range(val: int, lo: int, hi: Optional[int]) -> bool:
        if val < 0:
            return lo == 0
        return val >= lo and (hi is None or val <= hi)

    selected = [(n, lst) for n, lst in info_pairs if _in_range(lst, min_l, max_l)]
    if len(selected) < 4:
        selected = info_pairs

    cands = _resolve_lastfm_candidates_audio(
        selected, max_candidates=max_candidates, max_per_artist=max_per_artist,
        randomize=randomize, prefer_audio=prefer_audio,
        exclude_ids=skip_ids, exclude_fps=skip_fps, status_cb=status_cb,
    )
    return cands, ""



# ==============================================================================
# Free Zero-Key Scene Graph: ListenBrainz + MusicBrainz (Open-Source Alternative)
# NOTE: Used ONLY to discover candidate artist names & listener counts.
#       Final match scores & rankings remain 100% pure audio waveform physics.
# ==============================================================================
LB_SIMILAR_ALGO = "session_based_days_7500_session_300_contribution_5_threshold_10_limit_100_filter_True_skip_30"


def musicbrainz_get_json(endpoint: str, params: Optional[Dict] = None) -> Dict:
    q = dict(params or {})
    q["fmt"] = "json"
    url = f"{MUSICBRAINZ_BASE}{endpoint}?{urllib.parse.urlencode(q)}"
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
    for attempt in range(2):
        try:
            with urllib.request.urlopen(req, timeout=12) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception:
            if attempt == 0:
                time.sleep(1.0)
    return {}


def listenbrainz_post_json(url: str, payload) -> Any:
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={"User-Agent": USER_AGENT, "Content-Type": "application/json", "Accept": "application/json"},
        method="POST",
    )
    for attempt in range(2):
        try:
            with urllib.request.urlopen(req, timeout=14) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception:
            if attempt == 0:
                time.sleep(0.8)
    return []


def resolve_musicbrainz_artist(artist_name: str) -> Optional[Dict]:
    """Look up an artist's MusicBrainz MBID and top genre/scene tags (free, no key)."""
    res = musicbrainz_get_json("/artist", {"query": f'artist:"{artist_name}"', "limit": 5})
    artists = res.get("artists", [])
    if not artists:
        res = musicbrainz_get_json("/artist", {"query": artist_name, "limit": 5})
        artists = res.get("artists", [])
    if not artists:
        return None
    chosen = artists[0]
    for a in artists:
        if _artists_match_strict(artist_name, a.get("name", "")):
            chosen = a
            break
    tags = [
        str(tg.get("name", "")).strip()
        for tg in sorted(chosen.get("tags", []), key=lambda x: int(x.get("count", 0)), reverse=True)
        if str(tg.get("name", "")).strip()
    ]
    return {"mbid": str(chosen.get("id", "")), "name": str(chosen.get("name", artist_name)), "tags": tags[:4]}


def fetch_listenbrainz_similar_artists(mbid: str, limit: int = 40) -> List[Dict]:
    """Query ListenBrainz Labs collaborative scene-graph for similar artist MBIDs & names (free, no key)."""
    if not mbid:
        return []
    url = f"{LISTENBRAINZ_LABS_BASE}/similar-artists/json"
    res = listenbrainz_post_json(url, [{"artist_mbids": [mbid], "algorithm": LB_SIMILAR_ALGO}])
    if not isinstance(res, list):
        return []
    out: List[Dict] = []
    seen: Set[str] = set()
    for row in res:
        if not isinstance(row, dict):
            continue
        rmbid = str(row.get("artist_mbid", "")).strip()
        rname = str(row.get("name", "")).strip()
        if not rname or rmbid == mbid or rmbid in seen or is_junk_track("", rname):
            continue
        seen.add(rmbid or rname.lower())
        out.append({"mbid": rmbid, "name": rname, "score": float(row.get("score", 0.0) or 0.0)})
        if len(out) >= limit:
            break
    return out


def fetch_listenbrainz_popularity_batch(mbids: List[str]) -> Dict[str, int]:
    """Batch-fetch ListenBrainz total listener counts (total_user_count) for up to 100 artist MBIDs."""
    valid = [m for m in dict.fromkeys(mbids) if m]
    if not valid:
        return {}
    url = f"{LISTENBRAINZ_API_BASE}/popularity/artist"
    out: Dict[str, int] = {}
    for start in range(0, len(valid), 50):
        chunk = valid[start:start + 50]
        res = listenbrainz_post_json(url, {"artist_mbids": chunk})
        if isinstance(res, list):
            for row in res:
                if isinstance(row, dict) and row.get("artist_mbid"):
                    cnt = row.get("total_user_count")
                    if cnt is not None:
                        out[str(row["artist_mbid"])] = int(cnt)
    return out


def gather_by_listenbrainz_similar(
    seed_artists: List[str],
    min_listeners: int = 100,
    max_listeners: Optional[int] = 50000,
    max_candidates: int = 16,
    max_per_artist: int = 2,
    randomize: bool = True,
    prefer_new_artists: bool = True,
    prefer_audio: str = "deezer_itunes",
    seen_artists: Optional[Set[str]] = None,
    exclude_ids: Optional[Set[str]] = None,
    exclude_fps: Optional[Set[str]] = None,
    status_cb: Optional[Callable[[str], None]] = None,
) -> List[Dict]:
    """
    100% Free, Zero-Key ListenBrainz + MusicBrainz 2-hop similar artist graph + listener filtering,
    with Deezer/iTunes 30s audio resolution for pure waveform scoring.
    """
    skip_ids = set(exclude_ids or set())
    skip_fps = set(exclude_fps or set())
    seen_art_norm = {normalize_text_token(a) for a in (seen_artists or set()) if normalize_text_token(a)}
    min_l = max(0, int(min_listeners))
    max_l = int(max_listeners) if max_listeners is not None else None
    if max_l is not None and max_l < min_l:
        min_l, max_l = max_l, min_l

    seed_norm: Set[str] = {normalize_text_token(s) for s in seed_artists if normalize_text_token(s)}
    discovered: Dict[str, Dict] = {}  # norm_name -> {"name": ..., "mbid": ...}

    for name in seed_artists:
        if status_cb:
            status_cb(f"ListenBrainz / MusicBrainz: {name}...")
        seed_info = resolve_musicbrainz_artist(name)
        time.sleep(0.55)  # Polite MusicBrainz pacing
        if not seed_info or not seed_info.get("mbid"):
            continue
        seed_mbid = seed_info["mbid"]
        hop1 = fetch_listenbrainz_similar_artists(seed_mbid, limit=35)
        for a in hop1:
            kn = normalize_text_token(a["name"])
            if kn and kn not in seed_norm:
                discovered.setdefault(kn, {"name": a["name"], "mbid": a["mbid"]})

        # 2-hop expansion via 3 random/top hop-1 neighbors for deeper underground reach
        if hop1:
            h1_pool = list(hop1)
            if randomize:
                random.shuffle(h1_pool)
            for h1 in h1_pool[:3]:
                if not h1.get("mbid"):
                    continue
                hop2 = fetch_listenbrainz_similar_artists(h1["mbid"], limit=20)
                for a in hop2:
                    kn = normalize_text_token(a["name"])
                    if kn and kn not in seed_norm:
                        discovered.setdefault(kn, {"name": a["name"], "mbid": a["mbid"]})
                time.sleep(0.15)
        elif seed_info.get("tags"):
            # Graceful fallback to MusicBrainz tag neighbors if Labs similar-artists has no entry
            top_tag = seed_info["tags"][0]
            offset = random.choice([0, 25, 50, 75]) if randomize else 0
            tb = musicbrainz_get_json("/artist", {"query": f'tag:"{top_tag}"', "limit": 30, "offset": offset})
            for a in tb.get("artists", []):
                anm = str(a.get("name", "")).strip()
                kn = normalize_text_token(anm)
                if kn and kn not in seed_norm and not is_junk_track("", anm):
                    discovered.setdefault(kn, {"name": anm, "mbid": str(a.get("id", ""))})
            time.sleep(0.55)

    if not discovered:
        return []

    pool_items = list(discovered.values())
    if prefer_new_artists and seen_art_norm:
        unseen = [x for x in pool_items if normalize_text_token(x["name"]) not in seen_art_norm]
        seen_part = [x for x in pool_items if normalize_text_token(x["name"]) in seen_art_norm]
        if randomize:
            random.shuffle(unseen)
            random.shuffle(seen_part)
        pool_items = unseen + seen_part
    elif randomize:
        random.shuffle(pool_items)

    shortlist = pool_items[:min(len(pool_items), max(max_candidates * 3, 45))]
    if status_cb:
        status_cb(f"Checking ListenBrainz listener counts ({len(shortlist)} artists)...")
    pop_map = fetch_listenbrainz_popularity_batch([x["mbid"] for x in shortlist if x.get("mbid")])

    info_pairs: List[Tuple[str, int]] = [
        (x["name"], int(pop_map.get(x["mbid"], -1))) for x in shortlist
    ]

    def _in_range(val: int, lo: int, hi: Optional[int]) -> bool:
        if val < 0:
            return lo == 0
        return val >= lo and (hi is None or val <= hi)

    selected = [(n, lst) for n, lst in info_pairs if _in_range(lst, min_l, max_l)]
    if len(selected) < 4:
        relax_lo = max(0, min_l // 4)
        relax_hi = (max_l * 4 if max_l is not None else None)
        selected = [(n, lst) for n, lst in info_pairs if _in_range(lst, relax_lo, relax_hi)]
    if len(selected) < 3:
        selected = info_pairs

    if not randomize:
        selected.sort(key=lambda x: x[1] if x[1] >= 0 else 10**9)

    return _resolve_lastfm_candidates_audio(
        selected,
        max_candidates=max_candidates,
        max_per_artist=max_per_artist,
        randomize=randomize,
        prefer_audio=prefer_audio,
        exclude_ids=skip_ids,
        exclude_fps=skip_fps,
        status_cb=status_cb,
        graph_source="listenbrainz",
    )


def gather_by_listenbrainz_tags(
    tags: List[str],
    min_listeners: int = 100,
    max_listeners: Optional[int] = 50000,
    max_candidates: int = 16,
    max_per_artist: int = 2,
    randomize: bool = True,
    prefer_new_artists: bool = True,
    prefer_audio: str = "deezer_itunes",
    seen_artists: Optional[Set[str]] = None,
    exclude_ids: Optional[Set[str]] = None,
    exclude_fps: Optional[Set[str]] = None,
    status_cb: Optional[Callable[[str], None]] = None,
) -> List[Dict]:
    """
    100% Free, Zero-Key MusicBrainz tag artist discovery + ListenBrainz listener range,
    with Deezer/iTunes 30s audio resolution for pure waveform scoring.
    """
    skip_ids = set(exclude_ids or set())
    skip_fps = set(exclude_fps or set())
    seen_art_norm = {normalize_text_token(a) for a in (seen_artists or set()) if normalize_text_token(a)}
    min_l = max(0, int(min_listeners))
    max_l = int(max_listeners) if max_listeners is not None else None
    if max_l is not None and max_l < min_l:
        min_l, max_l = max_l, min_l

    discovered: Dict[str, Dict] = {}
    for tg in tags:
        if status_cb:
            status_cb(f"MusicBrainz tag: {tg}...")
        offsets = sorted(random.sample([0, 30, 60, 100, 150], k=2)) if randomize else [0, 30]
        for off in offsets:
            res = musicbrainz_get_json("/artist", {"query": f'tag:"{tg}"', "limit": 35, "offset": off})
            for a in res.get("artists", []):
                anm = str(a.get("name", "")).strip()
                kn = normalize_text_token(anm)
                if kn and not is_junk_track("", anm):
                    discovered.setdefault(kn, {"name": anm, "mbid": str(a.get("id", ""))})
            time.sleep(0.55)

    if not discovered:
        return []

    pool_items = list(discovered.values())
    if prefer_new_artists and seen_art_norm:
        unseen = [x for x in pool_items if normalize_text_token(x["name"]) not in seen_art_norm]
        seen_part = [x for x in pool_items if normalize_text_token(x["name"]) in seen_art_norm]
        if randomize:
            random.shuffle(unseen)
            random.shuffle(seen_part)
        pool_items = unseen + seen_part
    elif randomize:
        random.shuffle(pool_items)

    shortlist = pool_items[:min(len(pool_items), max(max_candidates * 3, 45))]
    pop_map = fetch_listenbrainz_popularity_batch([x["mbid"] for x in shortlist if x.get("mbid")])
    info_pairs: List[Tuple[str, int]] = [
        (x["name"], int(pop_map.get(x["mbid"], -1))) for x in shortlist
    ]

    def _in_range(val: int, lo: int, hi: Optional[int]) -> bool:
        if val < 0:
            return lo == 0
        return val >= lo and (hi is None or val <= hi)

    selected = [(n, lst) for n, lst in info_pairs if _in_range(lst, min_l, max_l)]
    if len(selected) < 4:
        selected = info_pairs

    return _resolve_lastfm_candidates_audio(
        selected,
        max_candidates=max_candidates,
        max_per_artist=max_per_artist,
        randomize=randomize,
        prefer_audio=prefer_audio,
        exclude_ids=skip_ids,
        exclude_fps=skip_fps,
        status_cb=status_cb,
        graph_source="listenbrainz",
    )


def gather_obscure_by_artists_balanced(
    seed_artists: List[str],
    min_fans: int = 300,
    max_fans: Optional[int] = 100000,
    max_candidates: int = 24,
    max_per_artist: int = 2,
    randomize: bool = True,
    prefer_new_artists: bool = True,
    seen_artists: Optional[Set[str]] = None,
    exclude_ids: Optional[Set[str]] = None,
    exclude_fps: Optional[Set[str]] = None,
    itunes_fallback: bool = True,
    status_cb: Optional[Callable[[str], None]] = None,
) -> List[Dict]:
    skip_ids = set(exclude_ids or set())
    skip_fps = set(exclude_fps or set())
    seen_art_norm = {normalize_text_token(a) for a in (seen_artists or set()) if normalize_text_token(a)}
    per_art_cap = max(1, min(3, int(max_per_artist)))
    min_f = max(0, int(min_fans))
    max_f = int(max_fans) if max_fans is not None else None
    if max_f is not None and max_f < min_f:
        min_f, max_f = max_f, min_f

    seed_ids: Set[int] = set()
    seed_names_lower: Set[str] = set()
    per_seed_pools: Dict[str, List[Dict]] = {}

    def _in_range(fans_val: int, lo: int, hi: Optional[int]) -> bool:
        return fans_val >= lo and (hi is None or fans_val <= hi)

    for name in seed_artists:
        if status_cb:
            status_cb(f"Searching seed: {name}...")
        res = deezer_get_json("/search/artist", {"q": name, "limit": 3})
        items = res.get("data", [])
        if not items:
            continue
        art = items[0]
        aid = int(art["id"])
        seed_ids.add(aid)
        seed_names_lower.add(art["name"].lower())
        time.sleep(0.12)

        hop1: Dict[int, Dict] = {}
        rel = deezer_get_json(f"/artist/{aid}/related", {"limit": 25})
        for r in rel.get("data", []):
            rid = int(r["id"])
            if rid not in seed_ids:
                hop1[rid] = r
        time.sleep(0.12)

        discovered = dict(hop1)
        hop1_list = list(hop1.values())
        if randomize:
            # Prefer expanding through hop-1 artists closer to the requested fan range, but randomized each run
            near_lo = max(0, min_f // 3)
            near_hi = (max(max_f * 3, 100000) if max_f is not None else None)
            near_h1 = [a for a in hop1_list if _in_range(int(a.get("nb_fan", 0)), near_lo, near_hi)]
            far_h1 = [a for a in hop1_list if a not in near_h1]
            random.shuffle(near_h1)
            random.shuffle(far_h1)
            expand_h1 = (near_h1 + far_h1)[:6]
        else:
            hop1_list.sort(key=lambda x: int(x.get("nb_fan", 0)))
            expand_h1 = hop1_list[:5]

        for h1 in expand_h1:
            rel2 = deezer_get_json(f"/artist/{h1['id']}/related", {"limit": 15})
            for r in rel2.get("data", []):
                rid = int(r["id"])
                if rid not in seed_ids and rid not in discovered:
                    discovered[rid] = r
            time.sleep(0.09)

        base_valid = [
            a for a in discovered.values()
            if a.get("name", "").lower() not in seed_names_lower
            and not is_junk_track("", a.get("name", ""))
        ]

        # Strict fan range filter with graceful staged relaxation only if pool is too sparse
        pool = [a for a in base_valid if _in_range(int(a.get("nb_fan", 0)), min_f, max_f)]
        if len(pool) < 4:
            relax_lo = max(0, min_f // 4)
            relax_hi = (max_f * 4 if max_f is not None else None)
            pool = [a for a in base_valid if _in_range(int(a.get("nb_fan", 0)), relax_lo, relax_hi)]
        if len(pool) < 3:
            pool = [a for a in base_valid if int(a.get("nb_fan", 0)) >= 50]

        if prefer_new_artists and seen_art_norm:
            unseen = [a for a in pool if normalize_text_token(a.get("name", "")) not in seen_art_norm]
            seen_part = [a for a in pool if normalize_text_token(a.get("name", "")) in seen_art_norm]
            if randomize:
                random.shuffle(unseen)
                random.shuffle(seen_part)
            else:
                unseen.sort(key=lambda x: int(x.get("nb_fan", 0)))
                seen_part.sort(key=lambda x: int(x.get("nb_fan", 0)))
            pool = unseen + seen_part
        else:
            if randomize:
                random.shuffle(pool)
            else:
                pool.sort(key=lambda x: int(x.get("nb_fan", 0)))

        per_seed_pools[art["name"]] = pool

    selected_artists: List[Dict] = []
    seen_aids: Set[int] = set()
    seed_keys = list(per_seed_pools.keys())
    if randomize:
        random.shuffle(seed_keys)
    cursors = {k: 0 for k in seed_keys}
    artist_cap = max(max_candidates * 2, 40)

    while seed_keys and len(selected_artists) < artist_cap:
        progressed = False
        for k in list(seed_keys):
            plist = per_seed_pools[k]
            while cursors[k] < len(plist):
                cand = plist[cursors[k]]
                cursors[k] += 1
                cid = int(cand["id"])
                if cid not in seen_aids:
                    seen_aids.add(cid)
                    selected_artists.append(cand)
                    progressed = True
                    break
            if cursors[k] >= len(plist):
                seed_keys.remove(k)
            if len(selected_artists) >= artist_cap:
                break
        if not progressed:
            break

    candidates: List[Dict] = []
    seen_tids: Set[str] = set(skip_ids)
    seen_fps: Set[str] = set(skip_fps)
    for art in selected_artists:
        if len(candidates) >= max_candidates:
            break
        aid = int(art["id"])
        aname = art.get("name", "Unknown")
        fans = int(art.get("nb_fan", 0))
        top_res = deezer_get_json(f"/artist/{aid}/top", {"limit": 15})
        tracks = [
            t for t in top_res.get("data", [])
            if t.get("preview") and not is_junk_track(t.get("title", ""), aname)
        ]
        if randomize:
            random.shuffle(tracks)
        else:
            tracks.sort(key=lambda t: int(t.get("rank", 0)))

        added_for_artist = 0
        for tr in tracks:
            tid = str(tr["id"])
            title = tr.get("title", "Unknown")
            fp = track_fingerprint(aname, title)
            t_only = normalize_text_token(title)
            if tid in seen_tids or (fp and fp in seen_fps) or (t_only and t_only in seen_fps):
                continue
            seen_tids.add(tid)
            if fp:
                seen_fps.add(fp)
            candidates.append({
                "id": tid,
                "provider": "deezer",
                "graph_source": "deezer",
                "artist": aname,
                "title": title,
                "album": tr.get("album", {}).get("title", ""),
                "cover": tr.get("album", {}).get("cover_small", ""),
                "fans": fans,
                "fans_kind": "fans",
                "rank": int(tr.get("rank", 0)),
                "preview": tr["preview"],
                "link": tr.get("link", ""),
            })
            added_for_artist += 1
            if added_for_artist >= per_art_cap or len(candidates) >= max_candidates:
                break

        # Automatic iTunes 30s M4A fallback when Deezer lacks playable previews for this band
        if added_for_artist == 0 and itunes_fallback and len(candidates) < max_candidates:
            it_tracks = resolve_artist_tracks_itunes(aname, limit=8)
            if randomize:
                random.shuffle(it_tracks)
            for itr in it_tracks:
                tid = str(itr["id"])
                title = itr.get("title", "Unknown")
                fp = track_fingerprint(itr.get("artist", aname), title)
                t_only = normalize_text_token(title)
                if tid in seen_tids or (fp and fp in seen_fps) or (t_only and t_only in seen_fps):
                    continue
                seen_tids.add(tid)
                if fp:
                    seen_fps.add(fp)
                candidates.append({
                    "id": tid,
                    "provider": "itunes",
                    "graph_source": "deezer",
                    "artist": itr.get("artist", aname),
                    "title": title,
                    "album": itr.get("album", ""),
                    "cover": itr.get("cover", ""),
                    "fans": fans,
                    "fans_kind": "fans",
                    "rank": 0,
                    "preview": itr["preview"],
                    "link": itr.get("link", ""),
                })
                added_for_artist += 1
                if added_for_artist >= per_art_cap or len(candidates) >= max_candidates:
                    break
            time.sleep(0.18)
        else:
            time.sleep(0.09)

    return candidates


def gather_obscure_by_keywords(
    keywords: List[str],
    max_candidates: int = 24,
    max_per_artist: int = 2,
    randomize: bool = True,
    prefer_new_artists: bool = True,
    include_itunes: bool = True,
    seen_artists: Optional[Set[str]] = None,
    exclude_ids: Optional[Set[str]] = None,
    exclude_fps: Optional[Set[str]] = None,
) -> List[Dict]:
    skip_ids = set(exclude_ids or set())
    skip_fps = set(exclude_fps or set())
    seen_art_norm = {normalize_text_token(a) for a in (seen_artists or set()) if normalize_text_token(a)}
    per_art_cap = max(1, min(3, int(max_per_artist)))
    pool: Dict[str, Dict] = {}
    seen_fps: Set[str] = set(skip_fps)

    for kw in keywords:
        if randomize:
            deep_offsets = random.sample([50, 100, 150, 200], k=2)
            offsets = [0] + sorted(deep_offsets)
        else:
            offsets = [0, 50, 100]
        for index in offsets:
            res = deezer_get_json("/search/track", {"q": kw, "limit": 50, "index": index})
            for tr in res.get("data", []):
                tid = str(tr["id"])
                preview = tr.get("preview", "")
                title = tr.get("title", "")
                artist = tr.get("artist", {}).get("name", "")
                if not preview or tid in pool or tid in skip_ids or is_junk_track(title, artist):
                    continue
                fp = track_fingerprint(artist, title)
                t_only = normalize_text_token(title)
                if (fp and fp in seen_fps) or (t_only and t_only in seen_fps):
                    continue
                if fp:
                    seen_fps.add(fp)
                pool[tid] = {
                    "id": tid,
                    "provider": "deezer",
                    "graph_source": "deezer",
                    "artist": artist,
                    "title": title,
                    "album": tr.get("album", {}).get("title", ""),
                    "cover": tr.get("album", {}).get("cover_small", ""),
                    "fans": -1,
                    "rank": int(tr.get("rank", 0)),
                    "preview": preview,
                    "link": tr.get("link", ""),
                }
            time.sleep(0.11)
        if include_itunes:
            for itr in search_itunes_tracks(kw, limit=25):
                tid = str(itr["id"])
                if tid in pool or tid in skip_ids:
                    continue
                fp = track_fingerprint(itr["artist"], itr["title"])
                t_only = normalize_text_token(itr["title"])
                if (fp and fp in seen_fps) or (t_only and t_only in seen_fps):
                    continue
                if fp:
                    seen_fps.add(fp)
                pool[tid] = {
                    **itr,
                    "graph_source": "itunes",
                    "fans": -1,
                    "rank": 0,
                }
            time.sleep(0.15)

    items = list(pool.values())
    if prefer_new_artists and seen_art_norm:
        unseen = [x for x in items if normalize_text_token(x["artist"]) not in seen_art_norm]
        seen_part = [x for x in items if normalize_text_token(x["artist"]) in seen_art_norm]
        if randomize:
            random.shuffle(unseen)
            random.shuffle(seen_part)
        else:
            unseen.sort(key=lambda x: x["rank"])
            seen_part.sort(key=lambda x: x["rank"])
        items = unseen + seen_part
    else:
        if randomize:
            random.shuffle(items)
        else:
            items.sort(key=lambda x: x["rank"])

    filtered = []
    artist_counts: Dict[str, int] = {}
    for it in items:
        ak = it["artist"].lower()
        if artist_counts.get(ak, 0) >= per_art_cap:
            continue
        artist_counts[ak] = artist_counts.get(ak, 0) + 1
        filtered.append(it)
        if len(filtered) >= max_candidates:
            break
    return filtered


def list_audio_files(folder: Path) -> List[Path]:
    if not folder.exists():
        return []
    return sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in AUDIO_EXTS)


def fmt_mmss(sec: float) -> str:
    m, s = divmod(max(0, int(round(sec))), 60)
    return f"{m}:{s:02d}"
def format_bpm_label(est_bpm: float, pulse_clarity: Optional[float] = None, lang: str = "ko") -> str:
    """Format tempo cleanly: mark beatless/ambient tracks as Free/Rubato instead of misleading numbers."""
    lang = lang if lang in ("ko", "en", "ja", "zh") else "ko"
    if pulse_clarity is not None and np.isfinite(float(pulse_clarity)):
        pc = float(pulse_clarity)
        if pc < 0.14:
            return {"ko": "자유박 (Free)", "en": "Free / Rubato", "ja": "自由拍 (Free)", "zh": "自由拍 (Free)"}[lang]
        if pc < 0.24:
            return f"~{round(float(est_bpm))} BPM"
    return f"{float(est_bpm):.1f} BPM"
