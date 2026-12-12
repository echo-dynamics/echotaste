"""
EchoTaste v3.4 Final — Core Audio & Taste DNA Engine
Upgrades in v3.4 Final:
  1) Accuracy: Added Harmonic Change Rate (HCDF via Chroma) & Spectral Entropy to Engine A
  2) Accuracy: Per-Archetype Diagonal Mahalanobis proximity in Engine B (reduces multi-genre interference)
  3) Privacy & Legal: Exported profile JSON strips temporary preview URLs (stores ID/metadata only)
  4) UX Helpers: Automatic seed artist extraction from user library + Starter Presets
"""

import hashlib
import inspect
import json
import os
import re
import tempfile
import time
import urllib.parse
import urllib.request
import warnings
from pathlib import Path
from typing import Callable, Dict, List, Optional, Set, Tuple

import librosa
import numpy as np
import soundfile as sf
from scipy import signal
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, silhouette_score
from sklearn.preprocessing import StandardScaler

try:
    import pyloudnorm as pyln
    HAS_PYLN = True
except ImportError:
    HAS_PYLN = False

# ==============================================================================
# Constants
# ==============================================================================
EPS = 1e-10
SR = 44100
N_FFT = 2048
HOP_LENGTH = 512
WIN_SEC = 8.0
HOP_SEC = 4.0
MAX_REF_SEC = 180.0
AUDIO_EXTS = {".flac", ".wav", ".mp3", ".m4a", ".ogg"}

CACHE_VERSION = "v3_final_r1"
DISC_3PT_CACHE_VER = "disc30_3pt_final_r1"
DEEZER_BASE = "https://api.deezer.com"
USER_AGENT = "EchoTaste-App/3.4"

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
    "Harmonic_Change_Rate": 0.04,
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

JUNK_PATTERN = re.compile(
    r"\b(karaoke|tribute|lullaby|ringtone|8-bit|chiptune|sped up|slowed|reverb version|"
    r"backing track|instrumental version|made famous by|originally performed)\b",
    re.IGNORECASE,
)

TRACK_PREFIX_RE = re.compile(r"^\s*(?:\d{1,2}[-.]\d{1,2}|\d{1,3})\s*[-._)]\s*")

# One-click starter presets for new visitors (zero local files needed)
STARTER_PRESETS = {
    "shoegaze": {
        "ko": "🌫️ 슈게이즈 · 드림팝 (6곡)",
        "en": "🌫️ Shoegaze & Dream Pop (6 tracks)",
        "ja": "🌫️ シューゲイザー・ドリームポップ (6曲)",
        "queries": [
            "Cocteau Twins Cherry-Coloured Funk",
            "Slowdive Souvlaki Space Station",
            "Ride Vapour Trail",
            "Chapterhouse Mesmerise",
            "My Bloody Valentine When You Sleep",
            "Lush Sweetness and Light",
        ],
    },
    "idm": {
        "ko": "⚡ IDM · 앰비언트 일렉트로닉 (6곡)",
        "en": "⚡ IDM & Ambient Electronic (6 tracks)",
        "ja": "⚡ IDM・アンビエント電子音楽 (6曲)",
        "queries": [
            "Radiohead Idioteque",
            "Boards of Canada Roygbiv",
            "Aphex Twin Xtal",
            "Four Tet She Moves She",
            "Autechre Bike",
            "Jon Hopkins Open Eye Signal",
        ],
    },
    "indie": {
        "ko": "🎸 인디 · 얼터너티브 록 (6곡)",
        "en": "🎸 Indie & Alternative Rock (6 tracks)",
        "ja": "🎸 インディー・オルタナティブ (6曲)",
        "queries": [
            "Radiohead Pyramid Song",
            "The Cure Pictures Of You",
            "Unknown Mortal Orchestra Multi-Love",
            "CHVRCHES The Mother We Share",
            "Grimes Oblivion",
            "Beach House Space Song",
        ],
    },
}


def is_cloud_environment() -> bool:
    if os.environ.get("ECHOTASTE_CLOUD_MODE", "").strip().lower() in ("1", "true", "yes"):
        return True
    return Path("/mount/src").exists()


def clean_track_title(raw_name: str) -> str:
    cleaned = TRACK_PREFIX_RE.sub("", raw_name).strip()
    return cleaned if cleaned else raw_name


def get_floor_scale(metric_name: str) -> float:
    if metric_name in METRIC_FLOOR_SCALE:
        return METRIC_FLOOR_SCALE[metric_name]
    for suffix, val in METRIC_FLOOR_SCALE.items():
        if metric_name.endswith(suffix):
            return val
    return 1.0


def make_logreg(c_val: float) -> LogisticRegression:
    params = inspect.signature(LogisticRegression.__init__).parameters
    if "alpha" in params:
        return LogisticRegression(alpha=1.0 / max(c_val, 1e-6), class_weight="balanced", max_iter=500)
    return LogisticRegression(C=c_val, class_weight="balanced", max_iter=500)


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
        "Air": "Air / Brilliance (6–16kHz)",
    },
    "ja": {
        "Sub": "超低域 (20–80Hz)",
        "Bass": "ベース域 (80–250Hz)",
        "LowMid": "中低域 (250–800Hz)",
        "Mid": "中音域 (0.8–2.5kHz)",
        "HighMid": "中高域 (2.5–6kHz)",
        "Air": "超高域 (6–16kHz)",
    },
}

AXIS_NAMES = {
    "ko": {"Texture": "질감 밀도", "Space": "공간감", "Rhythm": "리듬·타격감", "Tone": "음색 밝기"},
    "en": {"Texture": "Texture Density", "Space": "Stereo Space", "Rhythm": "Groove & Punch", "Tone": "Brightness"},
    "ja": {"Texture": "質感の密度", "Space": "空間の広がり", "Rhythm": "リズム・アタック", "Tone": "音色の明るさ"},
}

AXIS_TRAITS = {
    "ko": {
        "Texture": ("풍성한 질감", "맑은 여백"),
        "Space": ("넓은 공간감", "가까운 밀착감"),
        "Rhythm": ("또렷한 리듬감", "부유하는 흐름"),
        "Tone": ("화사한 음색", "묵직한 다크톤"),
    },
    "en": {
        "Texture": ("Lush & Dense", "Clean & Airy"),
        "Space": ("Wide & Dreamy", "Close & Intimate"),
        "Rhythm": ("Punchy Groove", "Floating Flow"),
        "Tone": ("Bright & Crisp", "Warm & Dark"),
    },
    "ja": {
        "Texture": ("厚みのある音の壁", "クリアな余白"),
        "Space": ("広がる浮遊空間", "近いドライ感"),
        "Rhythm": ("輪郭あるリズム", "漂うアンビエント"),
        "Tone": ("ブライト・華やか", "ウォーム・ダーク"),
    },
}


def friendly_metric_name(metric: str, lang: str = "ko") -> str:
    lang = lang if lang in ("ko", "en", "ja") else "ko"
    b_map = BAND_LABELS[lang]

    if metric.endswith("_CLR_dB"):
        b = b_map.get(metric.split("_")[0], metric)
        return {"ko": f"{b} 볼륨", "en": f"{b} Level", "ja": f"{b} の音量"}[lang]
    if metric.endswith("_SideRatio"):
        b = b_map.get(metric.split("_")[0], metric)
        return {"ko": f"{b} 좌우 넓이", "en": f"{b} Stereo Width", "ja": f"{b} のステレオ幅"}[lang]
    if metric.endswith("_ICCC"):
        b = b_map.get(metric.split("_")[0], metric)
        return {"ko": f"{b} 중앙 집중도", "en": f"{b} Center Focus", "ja": f"{b} の中央定位"}[lang]
    if metric.endswith("_Flatness"):
        b = b_map.get(metric.split("_")[0], metric)
        return {"ko": f"{b} 질감 거칠기", "en": f"{b} Grit / Noise Texture", "ja": f"{b} のザラつき質感"}[lang]
    if metric.endswith("_ModDepth_dB"):
        prefix = metric.split("_")[0]
        if prefix == "Global":
            return {"ko": "전체 소리 낙차(여백)", "en": "Overall Dynamic Breathing", "ja": "全体の強弱・余白"}[lang]
        b = b_map.get(prefix, prefix)
        return {"ko": f"{b} 강약 낙차", "en": f"{b} Dynamic Contrast", "ja": f"{b} の強弱差"}[lang]

    specials = {
        "Percussive_Ratio": {
            "ko": "드럼·타악 비중", "en": "Drum / Percussion Presence", "ja": "ドラム・打楽器の比率",
        },
        "Crest_P95_dB": {
            "ko": "순간 타격감(펀치)", "en": "Transient Punch", "ja": "瞬間アタック感",
        },
        "Peak_to_RMS_dB": {
            "ko": "다이내믹 여유(피크)", "en": "Peak Headroom / Punch", "ja": "ピークの余裕・抑揚",
        },
        "Spectral_Flux": {
            "ko": "리듬·음색 변화 속도", "en": "Attack & Motion Energy", "ja": "アタック・変化の勢い",
        },
        "Harmonic_Change_Rate": {
            "ko": "화성·코드 전개 속도", "en": "Harmonic / Chord Motion", "ja": "コード・和声の変化速度",
        },
        "Spectral_Entropy": {
            "ko": "음색 복잡도(배음 밀도)", "en": "Timbral Complexity", "ja": "音色の複雑さ・倍音密度",
        },
    }
    if metric in specials:
        return specials[metric][lang]
    return metric


def friendly_diff_note(metric: str, z: float, lang: str = "ko") -> str:
    lang = lang if lang in ("ko", "en", "ja") else "ko"
    if abs(z) < 0.35:
        return {
            "ko": "취향 범위 안에 잘 맞음",
            "en": "Right in your sweet spot",
            "ja": "好みのレンジにぴったり",
        }[lang]

    label = friendly_metric_name(metric, lang)
    hi = z > 0
    if metric.endswith("_ICCC"):
        tag = {
            "ko": ("중앙으로 좁음" if hi else "좌우로 넓게 퍼짐"),
            "en": ("more centered" if hi else "wider spread"),
            "ja": ("中央寄り" if hi else "左右に広がり強め"),
        }[lang]
        b = BAND_LABELS[lang].get(metric.split("_")[0], metric)
        return f"{b} {tag}"

    dir_txt = {
        "ko": "다소 강함" if hi else "다소 약함",
        "en": "higher than usual" if hi else "softer than usual",
        "ja": "やや強め" if hi else "やや控えめ",
    }[lang]
    return f"{label} {dir_txt}"


def translate_mixing_tip(dev: Dict, lang: str = "ko") -> Optional[str]:
    lang = lang if lang in ("ko", "en", "ja") else "ko"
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
        },
        ("Sub_CLR_dB", False): {
            "ko": "초저역(20–80Hz) 무게감이 부족해요. 킥 서브 레이어를 더하거나 베이스 50–70Hz를 2~3dB 올려 바닥을 채워 보세요.",
            "en": "Sub bass (20–80Hz) feels light. Add a sub layer to the kick or boost 50–70Hz on the bass by 2–3 dB for weight.",
            "ja": "超低域(20–80Hz)の重みが控えめです。キックのサブ帯域を足すか、ベースの50–70Hzを2〜3dB持ち上げてみてください。",
        },
        ("Bass_CLR_dB", True): {
            "ko": "베이스(80–250Hz)가 웅웅거려요. 100–180Hz를 다이내믹 EQ로 2~3dB 다듬고 킥과 베이스가 겹치지 않게 정리해 보세요.",
            "en": "Bass (80–250Hz) sounds a bit boomy. Tame 100–180Hz by 2–3 dB with dynamic EQ and check kick-bass separation.",
            "ja": "ベース域(80–250Hz)が少し膨らんでいます。100–180HzをダイナミックEQで2〜3dB抑え、キックとの被りを整理するとスッキリします。",
        },
        ("Bass_CLR_dB", False): {
            "ko": "베이스(80–250Hz)가 다소 얇아요. 100–160Hz를 2dB 보강하거나 따뜻한 새츄레이션으로 저역 배음을 살려 보세요.",
            "en": "Bass (80–250Hz) feels thin. Lift 100–160Hz by ~2 dB or add warm bass saturation to thicken the foundation.",
            "ja": "ベース域(80–250Hz)がやや細めです。100–160Hzを2dBほど補強するか、サチュレーションで低域の倍音を足してみてください。",
        },
        ("LowMid_CLR_dB", True): {
            "ko": "중저역(250–800Hz)이 살짝 먹먹해요. 기타·패드·리버브의 300–500Hz를 2~3dB 줄이고 리버브에 250Hz 로우컷을 걸어 보세요.",
            "en": "Low-mids (250–800Hz) sound a little muddy. Carve 2–3 dB around 300–500Hz on guitars/pads and high-pass your reverb at 250Hz.",
            "ja": "中低域(250–800Hz)が少しこもっています。ギター・パッド・リバーブの300–500Hzを2〜3dB削り、リバーブに250Hzのローカットを入れると抜けます。",
        },
        ("LowMid_CLR_dB", False): {
            "ko": "중저역(250–800Hz)의 따뜻한 몸통이 비어 있어요. 패드나 기타 바디(300–500Hz)를 1.5~2.5dB 채워주면 사운드가 풍성해져요.",
            "en": "Low-mid warmth (250–800Hz) is a bit scooped. Adding 1.5–2.5 dB around 300–500Hz on pads or guitars will give it body.",
            "ja": "中低域(250–800Hz)の温かみが控えめです。パッドやギターの300–500Hzを1.5〜2.5dB補うと厚みが出ます。",
        },
        ("Mid_CLR_dB", True): {
            "ko": "중역(0.8–2.5kHz)에 악기가 몰려 답답할 수 있어요. 1–2kHz 대역을 다이내믹 EQ로 2dB 정도 비워 보컬·기타 자리를 나눠 보세요.",
            "en": "Midrange (0.8–2.5kHz) is crowded. Gently dip 1–2kHz by ~2 dB on backing elements to let the lead breathe.",
            "ja": "中音域(0.8–2.5kHz)が混み合っています。伴奏側の1–2kHzを2dBほど抑えて、ボーカルや主役の居場所を作ってみてください。",
        },
        ("Mid_CLR_dB", False): {
            "ko": "중역(0.8–2.5kHz) 중심 존재감이 살짝 뒤로 빠져 있어요. 보컬이나 리드 악기의 1–2kHz를 1.5~2dB 올려 보세요.",
            "en": "Midrange presence (0.8–2.5kHz) sits slightly back. Boost 1–2kHz by 1.5–2 dB on your lead vocal or main synth/guitar.",
            "ja": "中音域(0.8–2.5kHz)の存在感がやや奥まっています。ボーカルやリード楽器の1–2kHzを1.5〜2dB持ち上げてみてください。",
        },
        ("HighMid_CLR_dB", True): {
            "ko": "고중역(2.5–6kHz)이 귀에 살짝 쏠 수 있어요. 디에서나 3–4.5kHz 다이내믹 EQ로 2~3dB 부드럽게 눌러 보세요.",
            "en": "High-mids (2.5–6kHz) can feel slightly harsh. Smooth out 3–4.5kHz by 2–3 dB with a de-esser or dynamic EQ.",
            "ja": "中高域(2.5–6kHz)が少し耳に刺さりやすい状態です。ディエッサーや3–4.5kHzのダイナミックEQで2〜3dB丸めてみてください。",
        },
        ("HighMid_CLR_dB", False): {
            "ko": "고중역(2.5–6kHz) 윤곽선이 살짝 묻혀 있어요. 보컬이나 기타 어택(3–5kHz)을 1.5~2.5dB 살려주면 선명해져요.",
            "en": "High-mid definition (2.5–6kHz) is tucked in. Lifting 3–5kHz by 1.5–2.5 dB on vocals or guitars will add clarity.",
            "ja": "中高域(2.5–6kHz)の輪郭が控えめです。ボーカルやギターの3–5kHzを1.5〜2.5dB足すとくっきりします。",
        },
        ("Air_CLR_dB", True): {
            "ko": "초고역(6–16kHz)이 다소 쨍해요. 8–12kHz 하이쉘프를 2dB 내리거나 테이프 새츄레이션으로 끝단을 부드럽게 다듬어 보세요.",
            "en": "Top-end air (6–16kHz) is a bit sharp. Pull down an 8–12kHz high shelf by ~2 dB or soften with subtle tape saturation.",
            "ja": "超高域(6–16kHz)が少し明るすぎます。8–12kHzのハイシェルフを2dB下げるか、テープサチュレーションで角を取ってみてください。",
        },
        ("Air_CLR_dB", False): {
            "ko": "초고역(6–16kHz) 개방감이 부족해 살짝 어두워요. 8–12kHz 에어 쉘프를 2~3dB 올리거나 심벌·리버브 쉬머를 열어 보세요.",
            "en": "Top-end air (6–16kHz) feels closed off. Try an 8–12kHz air shelf boost (+2–3 dB) or brighten your reverb shimmer.",
            "ja": "超高域(6–16kHz)の抜けが控えめです。8–12kHzのエアシェルフを2〜3dB上げるか、ハイハットやリバーブの煌めきを足してみてください。",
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
                }[lang]
            return {
                "ko": f"{b_lbl} 저역이 아주 단단하게 중앙에 모여 있어요. 원한다면 120Hz 위쪽 베이스에 미세한 코러스를 살짝 더해 보세요.",
                "en": f"{b_lbl} is tightly centered. If you want more lushness, add subtle stereo chorus only above 120Hz.",
                "ja": f"{b_lbl} がしっかり中央にまとまっています。広がりが欲しい場合は120Hz以上の帯域だけ軽くコーラスを足してみてください。",
            }[lang]
        if too_wide:
            return {
                "ko": f"{b_lbl} 공간이 기준보다 넓게 퍼져 중심이 약해질 수 있어요. 이미저 폭을 15~20% 줄이고 리드 악기를 중앙에 잡아 보세요.",
                "en": f"{b_lbl} is wider than your reference vibe. Pull stereo width back by 15–20% and anchor your main element in the center.",
                "ja": f"{b_lbl} の広がりが強めで中心が薄くなりがちです。ステレオ幅を15〜20%狭め、主役を中央に据えてみてください。",
            }[lang]
        return {
            "ko": f"{b_lbl} 공간감이 다소 좁아요. 더블 트래킹·코러스·좌우 패닝이나 M/S EQ로 Side를 1.5~2.5dB 넓혀 보세요.",
            "en": f"{b_lbl} feels a bit narrow. Open up the space with double-tracking, chorus, wider panning, or +1.5–2.5 dB Side EQ.",
            "ja": f"{b_lbl} の空間がやや狭めです。ダブリングやコーラス、広めのパン振り、またはSideを1.5〜2.5dB持ち上げてみてください。",
        }[lang]

    if m.endswith("_ModDepth_dB") or m == "Global_ModDepth_dB":
        if hi:
            return {
                "ko": f"{b_lbl if band != 'Global' else '전체 사운드'}의 강약 낙차가 커서 소리가 조금 성기게 들려요. 버스 컴프레서(2:1, GR 2~3dB)나 패드·리버브로 빈틈을 이어 보세요.",
                "en": "Dynamic gaps are wide, making the mix feel a bit sparse. Try gentle bus glue compression (2:1, 2–3 dB GR) or a subtle pad/reverb bed.",
                "ja": "強弱の落差が大きく少し隙間が目立ちます。バスコンプ(2:1・GR 2〜3dB)で馴染ませるか、パッドやリバーブで空間を繋いでみてください。",
            }[lang]
        return {
            "ko": "잔향이나 압축이 꽉 차서 소리가 뭉개질 수 있어요. 리버브 Decay/Wet을 줄이거나 컴프레서 릴리즈를 짧게 풀어 숨구멍을 만들어 보세요.",
            "en": "Sustain or compression is very dense, which can blur detail. Shorten reverb decay/wet mix or ease up compression release to let it breathe.",
            "ja": "残響やコンプが詰まり気味で輪郭がぼやけやすいです。リバーブのDecay/Wetを下げるか、コンプのリリースを短くして余白を作ってみてください。",
        }[lang]

    if m in ("Crest_P95_dB", "Peak_to_RMS_dB"):
        if hi:
            return {
                "ko": "순간 피크가 뾰족하게 튀고 있어요. 드럼/마스터 버스에 소프트 클리퍼나 빠른 어택(5–10ms) 컴프레서로 2~3dB 다듬어 보세요.",
                "en": "Transient peaks are poking out sharply. Tame 2–3 dB on the drum or master bus with a soft clipper or fast-attack (5–10ms) compressor.",
                "ja": "瞬間的なピークが飛び出しています。ドラムやマスターにソフトクリッパー、または速めのアタック(5–10ms)のコンプで2〜3dB整えてみてください。",
            }[lang]
        return {
            "ko": "타격감(펀치)이 다소 눌려 있어요. 드럼 버스 컴프레서 어택을 20–35ms로 늦추거나 Transient Shaper로 어택을 살려 보세요.",
            "en": "Punch feels a bit squashed. Slow down your drum bus compressor attack to 20–35ms or nudge attacks back with a transient shaper.",
            "ja": "アタック感(パンチ)が少し潰れ気味です。ドラムコンプのアタックを20–35msに遅らせるか、トランジェントシェイパーで輪郭を戻してみてください。",
        }[lang]

    if m.endswith("_Flatness") or m == "Spectral_Entropy":
        if hi:
            return {
                "ko": "배음·노이즈 복잡도가 기준보다 높아요. 디스토션/퍼즈 게인이나 겹치는 패드 레이어를 조금 정리하면 중심이 또렷해져요.",
                "en": "Harmonic/noise complexity is higher than your reference vibe. Easing back fuzz gain or overlapping layers will sharpen focus.",
                "ja": "倍音・ノイズの情報量がやや過密です。歪みのゲインや重なるパッド層を少し整理すると輪郭がはっきりします。",
            }[lang]
        return {
            "ko": "음색 질감이 기준보다 깔끔하고 단순해요. 아날로그 테이프/튜브 새츄레이션이나 은은한 질감 레이어를 얹어 보세요.",
            "en": "Timbral texture is cleaner than your reference vibe. Adding light tape/tube saturation or subtle texture layers will add character.",
            "ja": "音色の質感が基準よりシンプルです。テープ/チューブ系サチュレーションや繊細な質感レイヤーを足すと雰囲気が出ます。",
        }[lang]

    if m == "Harmonic_Change_Rate":
        if hi:
            return {
                "ko": "코드·화성 변화가 기준보다 빠르게 움직여요. 몽환적인 지속감을 원한다면 패드나 리버브로 코드 전환을 부드럽게 이어 보세요.",
                "en": "Harmonic/chord motion is faster than your target vibe. Blending a sustained pad or reverb tail can smooth transitions.",
                "ja": "コード・和声の動きが基準より速めです。浮遊感を出したい場合はパッドやリバーブで響きを繋いでみてください。",
            }[lang]
        return {
            "ko": "화성 진행이 꽤 정적이에요. 신스 아르페지오, 코드 보이싱 변화, 필터 오토메이션으로 움직임을 조금 더해 보세요.",
            "en": "Harmonic motion is quite static. Adding subtle chord voicings, arpeggios, or filter movement can keep listeners engaged.",
            "ja": "和声の変化がかなり静的です。コードボイシングの変化やアルペジオ、フィルターの動きを少し足すと展開が生まれます。",
        }[lang]

    if m in ("Percussive_Ratio", "Spectral_Flux"):
        if hi:
            return {
                "ko": "타악·리듬 어택 비중이 높아요. 드럼 버스 볼륨을 1.5~2dB 낮추거나 화성 패드·리버브로 부드럽게 감싸 보세요.",
                "en": "Percussive energy is quite forward. Lowering the drum bus by 1.5–2 dB or blending more harmonic pad will smooth the vibe.",
                "ja": "打楽器・アタックの主張が強めです。ドラムバスを1.5〜2dB下げるか、パッドやリバーブで柔らかく包んでみてください。",
            }[lang]
        return {
            "ko": "리듬 어택과 추진력이 다소 약해요. 킥·스네어·하이햇의 존재감을 살짝 올리면 곡 흐름이 살아나요.",
            "en": "Rhythmic push feels slightly soft. Bringing up kick/snare/hat definition will give the track more forward motion.",
            "ja": "リズムの推進力がやや控えめです。キック・スネア・ハイハットの存在感を少し上げるとノリが出ます。",
        }[lang]

    return None


# ==============================================================================
# Stage 0: Leak-Proof Stereo Audio Loading & Normalization
# ==============================================================================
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


def load_audio_stereo(path: Path, max_sec: Optional[float] = None) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        y, _ = librosa.load(str(path), sr=SR, mono=False)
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

    y = apply_16khz_lpf(y, SR)
    return normalize_loudness(y, SR)


def load_30s_3point_stereo(path: Path, seg_sec: float = 10.0) -> np.ndarray:
    try:
        info = sf.info(str(path))
        dur = float(info.duration)
    except Exception:
        return load_audio_stereo(path, max_sec=30.0)

    if dur <= seg_sec * 3.0 + 4.0:
        return load_audio_stereo(path, max_sec=30.0)

    chunks = []
    fade_n = int(0.05 * SR)
    for frac in (0.25, 0.50, 0.75):
        offset = max(0.0, min(dur - seg_sec - 0.5, dur * frac - 0.5 * seg_sec))
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                seg, _ = librosa.load(str(path), sr=SR, mono=False, offset=offset, duration=seg_sec)
        except Exception:
            return load_audio_stereo(path, max_sec=30.0)
        if seg.size == 0:
            continue
        if seg.ndim == 1:
            seg = np.vstack([seg, seg])
        elif seg.shape[0] > 2:
            seg = seg[:2]
        chunks.append(seg.astype(np.float32))

    if not chunks:
        return load_audio_stereo(path, max_sec=30.0)

    y = chunks[0]
    for nxt in chunks[1:]:
        f = min(fade_n, y.shape[1] // 4, nxt.shape[1] // 4)
        if f > 8:
            w = np.linspace(0.0, 1.0, f, dtype=np.float32)[None, :]
            blend = y[:, -f:] * (1.0 - w) + nxt[:, :f] * w
            y = np.hstack([y[:, :-f], blend, nxt[:, f:]])
        else:
            y = np.hstack([y, nxt])

    y = apply_16khz_lpf(y, SR)
    return normalize_loudness(y, SR)


def extract_energetic_excerpt(y: np.ndarray, sec: float = 16.0, sr: int = SR) -> np.ndarray:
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
        rng = np.random.default_rng(777)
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

        gate = float(np.clip((pulse_clarity - 0.25) / 0.35, 0.0, 1.0))
        if gate > 0.01:
            s_beat = gate * self.beat_bank.run_states(U, dt, tau_up=0.125 * t_beat_sec, tau_down=1.0 * t_beat_sec)
        else:
            s_beat = np.zeros_like(s_fast)

        return {
            "Fast(5-25ms)": s_fast,
            "Mid(30-200ms)": s_mid,
            "Slow(0.15-2s)": s_slow,
            "Beat(Gated)": s_beat,
        }


# ==============================================================================
# Windowed Feature Extraction (Includes Harmonic Change Rate & Spectral Entropy)
# ==============================================================================
def _ac_log_envelope(power_series: np.ndarray) -> np.ndarray:
    med = float(np.median(power_series))
    if med < 1e-12:
        return np.zeros_like(power_series, dtype=np.float32)
    rel_db = 10.0 * np.log10((power_series + 1e-3 * med) / med)
    return np.clip(rel_db, -24.0, 24.0).astype(np.float32) / 12.0


def estimate_pulse_clarity_and_beat(onset_env: np.ndarray, dt: float) -> Tuple[float, float]:
    if len(onset_env) < int(2.5 / dt):
        return 0.0, 0.5
    o = onset_env - np.mean(onset_env)
    n_fft_ac = 1 << int(np.ceil(np.log2(2 * len(o))))
    F = np.fft.rfft(o, n=n_fft_ac)
    ac = np.fft.irfft(F * np.conj(F), n=n_fft_ac)[:len(o)]
    ac = ac / (ac[0] + EPS)

    lag_min = max(1, int(0.333 / dt))
    lag_max = min(len(ac) - 1, int(1.000 / dt))
    if lag_max <= lag_min:
        return 0.0, 0.5
    sub = ac[lag_min:lag_max]
    best_idx = int(np.argmax(sub))
    return float(np.clip(sub[best_idx], 0.0, 1.0)), float((lag_min + best_idx) * dt)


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

    # Harmonic Change Rate (HCDF via fast STFT Chroma on Harmonic component)
    chroma = librosa.feature.chroma_stft(S=P_harm, sr=sr, n_fft=N_FFT)
    chroma_norm = chroma / (np.sum(chroma, axis=0, keepdims=True) + EPS)
    # Smooth slightly (~0.35s) so vibrato doesn't inflate chord-change rate
    k_smooth = 15
    if T > k_smooth:
        kernel = np.ones(k_smooth, dtype=np.float32) / k_smooth
        chroma_sm = np.apply_along_axis(lambda r: np.convolve(r, kernel, mode="same"), 1, chroma_norm)
    else:
        chroma_sm = chroma_norm
    hcdf_frames = np.zeros(T, dtype=np.float32)
    hcdf_frames[1:] = np.sqrt(np.sum(np.diff(chroma_sm, axis=1) ** 2, axis=0))

    # Normalized Spectral Entropy (20 Hz - 16 kHz)
    valid_f = (freqs >= 20.0) & (freqs <= 16000.0)
    P_valid = P_M[valid_f] + EPS
    P_prob = P_valid / np.sum(P_valid, axis=0, keepdims=True)
    entropy_frames = (-np.sum(P_prob * np.log(P_prob), axis=0) / np.log(P_valid.shape[0])).astype(np.float32)

    rms_f = np.sqrt(np.mean(frames ** 2, axis=0) + EPS)
    peak_f = np.max(np.abs(frames), axis=0) + EPS
    crest_frames = 20.0 * np.log10(peak_f / rms_f)

    log_mag = np.log1p(10.0 * mag_M / (np.mean(mag_M) + EPS))
    flux_frames = np.zeros(T, dtype=np.float32)
    flux_frames[1:] = np.mean(np.maximum(0.0, np.diff(log_mag, axis=1)), axis=0)

    perc_onset = np.mean(np.maximum(0.0, np.diff(np.log1p(10.0 * S_perc / (np.mean(S_perc) + EPS)), axis=1)), axis=0)
    dt = HOP_LENGTH / sr
    pulse_clarity, t_beat = estimate_pulse_clarity_and_beat(perc_onset, dt)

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
        w_metrics["Harmonic_Change_Rate"] = float(np.mean(hcdf_frames[s:e]) * 10.0)
        w_metrics["Spectral_Entropy"] = float(np.mean(entropy_frames[s:e]))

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
# Disk Caching & User Library Persistence
# ==============================================================================
def get_cache_key(path: Path, role: str) -> str:
    st = path.stat()
    raw = f"{CACHE_VERSION}|{role}|{path.resolve()}|{st.st_size}|{st.st_mtime_ns}"
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16]


def load_or_compute_local_track(
    path: Path, role: str, cache_dir: Path, tdrc: DualClockTDRC, make_hard_negs: bool = False
) -> Tuple[Dict[str, np.ndarray], Optional[np.ndarray], bool]:
    key = get_cache_key(path, role)
    cache_file = cache_dir / f"{role}_{key}.npz"

    if cache_file.exists():
        z = np.load(cache_file, allow_pickle=False)
        data = {k: z[k] for k in z.files if k != "hard_neg_B"}
        hn = z["hard_neg_B"] if "hard_neg_B" in z.files else None
        if (not make_hard_negs) or (hn is not None):
            return data, hn, True

    max_sec = MAX_REF_SEC if role in ("ref", "contrast") else None
    y = load_audio_stereo(path, max_sec=max_sec)
    skip_q = role in ("ref", "contrast")
    data = analyze_track_windowed(y, tdrc, skip_quiet=skip_q)

    hn_B = None
    if make_hard_negs:
        excerpt = extract_energetic_excerpt(y, sec=16.0)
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
    return data, hn_B, False


def load_or_compute_30s_local_3pt(
    path: Path, cache_dir: Path, tdrc: DualClockTDRC
) -> Tuple[Dict[str, np.ndarray], bool]:
    st = path.stat()
    raw = f"{DISC_3PT_CACHE_VER}|{path.resolve()}|{st.st_size}|{st.st_mtime_ns}"
    key = hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16]
    cache_file = cache_dir / f"disc30_3pt_{key}.npz"

    if cache_file.exists():
        z = np.load(cache_file, allow_pickle=False)
        return {k: z[k] for k in z.files}, True

    y = load_30s_3point_stereo(path, seg_sec=10.0)
    data = analyze_track_windowed(y, tdrc, skip_quiet=True)
    np.savez_compressed(cache_file, **data)
    return data, False


def load_or_compute_preview_track(
    track_id: str,
    preview_url: str,
    cache_dir: Path,
    tdrc: DualClockTDRC,
    make_hard_negs: bool = False,
) -> Tuple[Optional[Dict[str, np.ndarray]], Optional[np.ndarray], bool]:
    suffix = "ref_f" if make_hard_negs else "dz_f"
    cache_file = cache_dir / f"disc30_{suffix}_{track_id}.npz"
    fallback_file = cache_dir / f"disc30_dz_f_{track_id}.npz"

    if cache_file.exists():
        z = np.load(cache_file, allow_pickle=False)
        data = {k: z[k] for k in z.files if k != "hard_neg_B"}
        hn = z["hard_neg_B"] if "hard_neg_B" in z.files else None
        if (not make_hard_negs) or (hn is not None):
            return data, hn, True

    if (not make_hard_negs) and fallback_file.exists():
        z = np.load(fallback_file, allow_pickle=False)
        return {k: z[k] for k in z.files if k != "hard_neg_B"}, None, True

    url_to_try = preview_url
    mp3_bytes = _fetch_preview_bytes(url_to_try) if url_to_try else b""
    if len(mp3_bytes) < 15_000 and track_id.isdigit():
        fresh = deezer_get_json(f"/track/{track_id}")
        fresh_url = fresh.get("preview", "")
        if fresh_url and fresh_url != url_to_try:
            mp3_bytes = _fetch_preview_bytes(fresh_url)

    if len(mp3_bytes) < 15_000:
        return None, None, False

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_mp3 = Path(tmpdir) / "preview.mp3"
        tmp_mp3.write_bytes(mp3_bytes)
        try:
            y = load_audio_stereo(tmp_mp3, max_sec=30.0)
            data = analyze_track_windowed(y, tdrc, skip_quiet=True)
            hn_B = None
            if make_hard_negs:
                excerpt = extract_energetic_excerpt(y, sec=16.0)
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
    return data, hn_B, False


def _fetch_preview_bytes(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            return resp.read()
    except Exception:
        return b""


def empty_library() -> Dict[str, List[Dict]]:
    return {"online_refs": [], "online_contrast": [], "local_refs": [], "local_contrast": []}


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
        lib[opposite] = [x for x in lib[opposite] if str(x.get(key_field, "")) != val]

    if any(str(x.get(key_field, "")) == val for x in lib[bucket]):
        return False

    lib[bucket].append(item)
    return True


def remove_item_from_library_dict(lib: Dict[str, List[Dict]], bucket: str, key_val: str) -> None:
    key_field = "id" if bucket.startswith("online_") else "path"
    lib[bucket] = [x for x in lib[bucket] if str(x.get(key_field, "")) != str(key_val)]


def export_profile_json(lib: Dict[str, List[Dict]], engine: Optional["EchoTasteEngine"] = None) -> str:
    """Export portable profile JSON WITHOUT temporary preview stream URLs (clean & copyright-safe)."""
    def _strip_preview(items: List[Dict]) -> List[Dict]:
        return [
            {k: v for k, v in it.items() if k != "preview"}
            for it in items
        ]

    payload = {
        "echotaste_profile_version": "3.4",
        "exported_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "online_refs": _strip_preview(lib.get("online_refs", [])),
        "online_contrast": _strip_preview(lib.get("online_contrast", [])),
        "local_refs": lib.get("local_refs", []),
        "local_contrast": lib.get("local_contrast", []),
    }
    if engine is not None and engine.is_fitted:
        payload["summary"] = {
            "global_dna": engine.global_dna,
            "n_refs": len(engine.ref_tracks),
            "n_contrast": len(engine.contrast_tracks),
        }
    return json.dumps(payload, ensure_ascii=False, indent=2)


def merge_imported_profile(current_lib: Dict[str, List[Dict]], json_text: str, replace: bool = False) -> Tuple[Dict[str, List[Dict]], int]:
    raw = json.loads(json_text)
    target = empty_library() if replace else {k: list(v) for k, v in current_lib.items()}
    added = 0
    for bucket in ("online_refs", "online_contrast", "local_refs", "local_contrast"):
        for item in raw.get(bucket, []):
            if isinstance(item, dict) and add_item_to_library_dict(target, bucket, item):
                added += 1
    return target, added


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
    for lang in ("ko", "en", "ja"):
        ranked = []
        for ax, (hi_lbl, lo_lbl) in AXIS_TRAITS[lang].items():
            abs_dev = dna[ax] - 50.0
            rel_dev = dna[ax] - global_dna[ax]
            salience = 0.65 * abs(abs_dev) + 0.55 * abs(rel_dev)
            is_hi = (0.60 * abs_dev + 0.40 * rel_dev) >= 0.0
            ranked.append((salience, hi_lbl if is_hi else lo_lbl))
        ranked.sort(reverse=True)
        sep = " · " if lang in ("ko", "ja") else " / "
        out[lang] = f"{ranked[0][1]}{sep}{ranked[1][1]}"
    return out


# ==============================================================================
# Unified EchoTaste v3.4 Final Engine
# ==============================================================================
class EchoTasteEngine:
    def __init__(self, tdrc: Optional[DualClockTDRC] = None):
        self.tdrc = tdrc or DualClockTDRC(d_in=14, n_nodes=24)
        self.phys_dim = 3 * 4 * self.tdrc.n_nodes

        self.metric_names: List[str] = []
        self.ref_tracks: List[Dict] = []
        self.contrast_tracks: List[Dict] = []
        self.global_dna: Dict[str, float] = {}
        self.archetypes: List[Dict] = []

        self.track_scaler = StandardScaler()
        self.track_pca: Optional[PCA] = None
        self.pca_signs: np.ndarray = np.array([1.0, 1.0], dtype=np.float32)
        self.ref_track_pca_coords: np.ndarray = np.array([])
        self.pca_axis_meta: List[Dict] = []
        self.global_corridor: Dict[str, np.ndarray] = {}

        self.scaler_B = StandardScaler()
        self.clf_B: Optional[LogisticRegression] = None
        self.ref_B_mean: np.ndarray = np.array([])
        self.ref_B_dist_med: float = 1.0
        self.loto_auc: Optional[float] = None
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

        total_items = len(local_ref_paths) + len(online_refs) + len(local_con_paths) + len(online_cons)
        if len(local_ref_paths) + len(online_refs) == 0:
            self.is_fitted = False
            self.ref_tracks = []
            self.contrast_tracks = []
            self.archetypes = []
            return 0, 0

        self.ref_tracks = []
        self.contrast_tracks = []
        ref_A_list, ref_B_list, ref_groups = [], [], []
        neg_B_list, neg_groups = [], []

        step = 0
        group_id = 0

        for p in local_ref_paths:
            step += 1
            group_id += 1
            if progress_cb:
                progress_cb(step / max(total_items, 1), f"{p.name}")
            try:
                data, hn_B, _ = load_or_compute_local_track(p, "ref", cache_dir, self.tdrc, make_hard_negs=True)
            except Exception:
                continue
            self._append_ref(
                display_name=clean_track_title(p.stem), raw_name=p.name, artist_hint="",
                source="local", ref_id=str(p), data=data, hn_B=hn_B, group_id=group_id,
                ref_A_list=ref_A_list, ref_B_list=ref_B_list, ref_groups=ref_groups,
                neg_B_list=neg_B_list, neg_groups=neg_groups,
            )

        for item in online_refs:
            step += 1
            group_id += 1
            artist = item.get("artist", "").strip()
            title = item.get("title", "").strip()
            label = f"{artist} - {title}".strip(" -")
            if progress_cb:
                progress_cb(step / max(total_items, 1), label)
            data, hn_B, _ = load_or_compute_preview_track(
                str(item["id"]), item.get("preview", ""), cache_dir, self.tdrc, make_hard_negs=True
            )
            if data is None:
                continue
            self._append_ref(
                display_name=label, raw_name=label, artist_hint=artist,
                source="online", ref_id=str(item["id"]), data=data, hn_B=hn_B, group_id=group_id,
                ref_A_list=ref_A_list, ref_B_list=ref_B_list, ref_groups=ref_groups,
                neg_B_list=neg_B_list, neg_groups=neg_groups,
                preview=item.get("preview", ""), link=item.get("link", ""),
            )

        c_gid = 10000
        for p in local_con_paths:
            step += 1
            c_gid += 1
            if progress_cb:
                progress_cb(step / max(total_items, 1), f"[Contrast] {p.name}")
            try:
                data, _, _ = load_or_compute_local_track(p, "contrast", cache_dir, self.tdrc, make_hard_negs=False)
            except Exception:
                continue
            B_phys = data["B"][:, :self.phys_dim]
            neg_B_list.append(B_phys)
            neg_groups.append(np.full(len(B_phys), c_gid, dtype=int))
            self.contrast_tracks.append({
                "name": clean_track_title(p.stem), "source": "local", "id": str(p)
            })

        for item in online_cons:
            step += 1
            c_gid += 1
            label = f"{item.get('artist', '')} - {item.get('title', '')}".strip(" -")
            if progress_cb:
                progress_cb(step / max(total_items, 1), f"[Contrast] {label}")
            data, _, _ = load_or_compute_preview_track(
                str(item["id"]), item.get("preview", ""), cache_dir, self.tdrc, make_hard_negs=False
            )
            if data is None:
                continue
            B_phys = data["B"][:, :self.phys_dim]
            neg_B_list.append(B_phys)
            neg_groups.append(np.full(len(B_phys), c_gid, dtype=int))
            self.contrast_tracks.append({
                "name": label, "source": "online", "id": str(item["id"]), "preview": item.get("preview", "")
            })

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

        X_pos = np.vstack(ref_B_list)
        X_neg = np.vstack(neg_B_list)
        X_all = np.vstack([X_pos, X_neg])
        y_all = np.concatenate([np.ones(len(X_pos), dtype=int), np.zeros(len(X_neg), dtype=int)])
        groups = np.concatenate(ref_groups + neg_groups)

        best_C = 0.2
        self.loto_auc = None
        unique_ref_gids = sorted(set(int(g) for g in np.concatenate(ref_groups)))
        if len(unique_ref_gids) >= 3:
            best_auc = -1.0
            for c_val in [0.02, 0.1, 0.5, 2.0]:
                oof_probs = np.zeros(len(y_all), dtype=np.float32)
                oof_mask = np.zeros(len(y_all), dtype=bool)
                for g_id in unique_ref_gids:
                    val_idx = (groups == g_id)
                    tr_idx = ~val_idx
                    sc = StandardScaler()
                    X_tr = self._soft_clip_z(sc.fit_transform(X_all[tr_idx]))
                    X_va = self._soft_clip_z(sc.transform(X_all[val_idx]))
                    clf = make_logreg(c_val)
                    clf.fit(X_tr, y_all[tr_idx])
                    oof_probs[val_idx] = clf.predict_proba(X_va)[:, 1]
                    oof_mask[val_idx] = True
                auc = float(roc_auc_score(y_all[oof_mask], oof_probs[oof_mask]))
                if auc > best_auc:
                    best_auc = auc
                    best_C = c_val
            self.loto_auc = best_auc

        X_scaled = self._soft_clip_z(self.scaler_B.fit_transform(X_all))
        self.clf_B = make_logreg(best_C)
        self.clf_B.fit(X_scaled, y_all)

        X_pos_scaled = self._soft_clip_z(self.scaler_B.transform(X_pos))
        self.ref_B_mean = np.mean(X_pos_scaled, axis=0)
        pos_dists = np.sqrt(np.mean((X_pos_scaled - self.ref_B_mean) ** 2, axis=1))
        self.ref_B_dist_med = float(np.median(pos_dists) + EPS)

        # Precompute per-archetype diagonal Mahalanobis center & std in standardized Engine B space
        for arch in self.archetypes:
            B_stack = np.vstack([self.ref_tracks[i]["B_phys"] for i in arch["member_indices"]])
            B_sc = self._soft_clip_z(self.scaler_B.transform(B_stack))
            mu = np.mean(B_sc, axis=0)
            sd = np.maximum(np.std(B_sc, axis=0), 0.65)
            arch["B_center_sc"] = mu
            arch["B_std_sc"] = sd
            d_arch = np.sqrt(np.mean(((B_sc - mu) / sd) ** 2, axis=1))
            arch["B_dist_med"] = float(np.median(d_arch) + EPS)

        self.is_fitted = True
        return len(self.ref_tracks), len(self.contrast_tracks)

    def _append_ref(
        self, display_name, raw_name, artist_hint, source, ref_id, data, hn_B, group_id,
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
            "artist_hint": artist_hint,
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

    def _interpret_pca_axes(self, coords: np.ndarray, explained_ratios: np.ndarray) -> Tuple[np.ndarray, List[Dict]]:
        axes_keys = ["Texture", "Space", "Rhythm", "Tone"]
        dna_arr = np.array([[tr["dna"][k] for k in axes_keys] for tr in self.ref_tracks], dtype=np.float32)

        signs = np.ones(2, dtype=np.float32)
        meta_list: List[Dict] = []
        used_primary: Set[str] = set()

        for dim_i in range(2):
            v = coords[:, dim_i]
            v_std = float(np.std(v))
            corrs: Dict[str, float] = {}
            for k_i, k_name in enumerate(axes_keys):
                d_col = dna_arr[:, k_i]
                d_std = float(np.std(d_col))
                r = float(np.corrcoef(v, d_col)[0, 1]) if (v_std > 1e-6 and d_std > 1e-6) else 0.0
                corrs[k_name] = r if np.isfinite(r) else 0.0

            ranked = sorted(corrs.items(), key=lambda kv: abs(kv[1]), reverse=True)
            primary_ax, primary_r = ranked[0]
            if primary_ax in used_primary and len(ranked) > 1 and abs(ranked[1][1]) >= 0.72 * abs(primary_r):
                primary_ax, primary_r = ranked[1]
            used_primary.add(primary_ax)

            if primary_r < 0:
                signs[dim_i] = -1.0
                corrs = {k: -val for k, val in corrs.items()}
                ranked = sorted(corrs.items(), key=lambda kv: abs(kv[1]), reverse=True)

            var_pct = int(round(float(explained_ratios[dim_i]) * 100.0))
            secondary = [kv for kv in ranked if kv[0] != primary_ax and abs(kv[1]) >= 0.35]

            labels = {}
            detail_lines = {}
            for lang in ("ko", "en", "ja"):
                hi_lbl, lo_lbl = AXIS_TRAITS[lang][primary_ax]
                ax_nm = AXIS_NAMES[lang][primary_ax]
                labels[lang] = f"← {lo_lbl}  ·  {ax_nm} ({var_pct}%)  ·  {hi_lbl} →"

                if secondary:
                    sec_ax, sec_r = secondary[0]
                    sec_hi, sec_lo = AXIS_TRAITS[lang][sec_ax]
                    sec_dir = sec_hi if sec_r > 0 else sec_lo
                    if lang == "ko":
                        detail_lines[lang] = f"주성분 {dim_i+1} ({var_pct}%): 주로 **{ax_nm}**({lo_lbl} ↔ {hi_lbl})을 반영하며, 양의 방향일수록 **{sec_dir}** 성향도 함께 강해집니다."
                    elif lang == "en":
                        detail_lines[lang] = f"Axis {dim_i+1} ({var_pct}% variance): Mainly tracks **{ax_nm}** ({lo_lbl} ↔ {hi_lbl}), also leaning toward **{sec_dir}** on the high end."
                    else:
                        detail_lines[lang] = f"軸 {dim_i+1} ({var_pct}%): 主に**{ax_nm}**（{lo_lbl} ↔ {hi_lbl}）を表し、プラス方向ほど**{sec_dir}**の傾向も強まります。"
                else:
                    if lang == "ko":
                        detail_lines[lang] = f"주성분 {dim_i+1} ({var_pct}%): 주로 **{ax_nm}**({lo_lbl} ↔ {hi_lbl}) 차이를 가장 크게 보여줍니다."
                    elif lang == "en":
                        detail_lines[lang] = f"Axis {dim_i+1} ({var_pct}% variance): Primarily captures differences in **{ax_nm}** ({lo_lbl} ↔ {hi_lbl})."
                    else:
                        detail_lines[lang] = f"軸 {dim_i+1} ({var_pct}%): 主に**{ax_nm}**（{lo_lbl} ↔ {hi_lbl}）の違いを最も大きく表しています。"

            meta_list.append({
                "dim": dim_i + 1,
                "var_pct": var_pct,
                "primary_axis": primary_ax,
                "corrs": {k: round(val, 2) for k, val in corrs.items()},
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

    def suggest_seed_artists(self, target_arch_id: Optional[int] = None, max_seeds: int = 4) -> str:
        """Auto-extract seed artists from the user's library (for the chosen Vibe Type or overall)."""
        if target_arch_id is not None:
            matched = [a for a in self.archetypes if a["id"] == target_arch_id]
            idxs = matched[0]["member_indices"] if matched else list(range(len(self.ref_tracks)))
        else:
            idxs = list(range(len(self.ref_tracks)))

        seeds: List[str] = []
        seen: Set[str] = set()
        for i in idxs:
            tr = self.ref_tracks[i]
            cand = tr.get("artist_hint", "").strip()
            if not cand and " - " in tr["name"]:
                left = tr["name"].split(" - ", 1)[0].strip()
                if len(left) >= 2 and not left.isdigit():
                    cand = left
            if cand and cand.lower() not in seen:
                seen.add(cand.lower())
                seeds.append(cand)
            if len(seeds) >= max_seeds:
                break

        if not seeds:
            return "Cocteau Twins, Slowdive, Chapterhouse, Radiohead"
        return ", ".join(seeds)

    def _engine_b_window_scores(self, B_phys: np.ndarray, arch: Dict) -> Tuple[np.ndarray, np.ndarray]:
        B_scaled = self._soft_clip_z(self.scaler_B.transform(B_phys))
        logits = self.clf_B.decision_function(B_scaled)
        disc_prob = 1.0 / (1.0 + np.exp(-logits / 2.2))

        mu = arch.get("B_center_sc", self.ref_B_mean)
        sd = arch.get("B_std_sc", np.ones_like(mu))
        dist_med = arch.get("B_dist_med", self.ref_B_dist_med)

        # Per-Archetype Diagonal Mahalanobis proximity
        dists = np.sqrt(np.mean(((B_scaled - mu) / sd) ** 2, axis=1))
        prox_factor = np.exp(-0.20 * np.maximum(0.0, (dists / dist_med) - 1.12) ** 2)
        return 100.0 * disc_prob * prox_factor, B_scaled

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

        best_score_A = -1.0
        best_arch = candidates[0]
        arch_breakdown = {}
        for arch in self.archetypes:
            exc = self._corridor_excess(A_act, arch["corridor"])
            rms_exc = np.sqrt(np.mean(exc ** 2, axis=1))
            sc_a = float(np.mean(100.0 * np.exp(-0.35 * (rms_exc ** 2))))
            arch_breakdown[arch["id"]] = round(sc_a, 1)
            if arch in candidates and sc_a > best_score_A:
                best_score_A = sc_a
                best_arch = arch

        scores_B_w, _ = self._engine_b_window_scores(B_act, best_arch)
        score_B = float(np.mean(scores_B_w))
        total_score = 0.55 * best_score_A + 0.45 * score_B

        med_exc = self._corridor_excess(med_A[None, :], best_arch["corridor"])[0]
        worst_i = int(np.argmax(np.abs(med_exc)))
        worst_m = self.metric_names[worst_i]
        worst_z = float(med_exc[worst_i])

        return {
            "total_score": round(total_score, 1),
            "score_A": round(best_score_A, 1),
            "score_B": round(score_B, 1),
            "best_arch_id": best_arch["id"],
            "best_arch_name": best_arch["names"].get(lang, best_arch["names"]["en"]),
            "arch_breakdown": arch_breakdown,
            "dna": dna,
            "est_bpm": round(float(data["est_bpm"][0]), 1),
            "diff_note": friendly_diff_note(worst_m, worst_z, lang),
            "diff_metric": worst_m,
            "diff_z": round(worst_z, 2),
        }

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

        scores_B, B_scaled = self._engine_b_window_scores(B_phys, best_arch)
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

        active_indices = np.where(active_mask)[0]
        sorted_act = active_indices[np.argsort(scores_total[active_indices])]
        weak_sections = []
        for idx in sorted_act:
            t_c = float(times[idx])
            if all(abs(t_c - w["time"]) >= 12.0 for w in weak_sections):
                w_exc = excess_all[idx]
                worst_i = int(np.argmax(np.abs(w_exc)))
                w_m = self.metric_names[worst_i]
                w_z = float(w_exc[worst_i])
                weak_sections.append({
                    "time": t_c,
                    "start_sec": max(0, int(round(t_c - 4.0))),
                    "score": float(scores_total[idx]),
                    "score_A": float(scores_A[idx]),
                    "score_B": float(scores_B[idx]),
                    "top_issue_raw": w_m,
                    "top_issue_friendly": friendly_diff_note(w_m, w_z, lang),
                    "issue_z": w_z,
                })
            if len(weak_sections) >= 3:
                break

        tips = []
        for d in dev_list[:7]:
            tip = translate_mixing_tip(d, lang)
            if tip and tip not in tips:
                tips.append(tip)
            if len(tips) >= 4:
                break

        band_names = [b[0] for b in BANDS]
        clr_idx = [self.metric_names.index(f"{b}_CLR_dB") for b in band_names]
        eq_data = {
            "bands": band_names,
            "band_labels": [BAND_LABELS[lang][b] for b in band_names],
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
            "eq_data": eq_data,
        }


# ==============================================================================
# Deezer Public API Helpers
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


def search_deezer_tracks(query: str, limit: int = 10) -> List[Dict]:
    res = deezer_get_json("/search/track", {"q": query, "limit": limit})
    items = []
    for tr in res.get("data", []):
        if not tr.get("preview"):
            continue
        title = tr.get("title", "")
        artist = tr.get("artist", {}).get("name", "")
        if is_junk_track(title, artist):
            continue
        items.append({
            "id": str(tr["id"]),
            "artist": artist,
            "title": title,
            "album": tr.get("album", {}).get("title", ""),
            "cover": tr.get("album", {}).get("cover_small", ""),
            "preview": tr["preview"],
            "link": tr.get("link", ""),
        })
    return items


def fetch_starter_preset_tracks(preset_key: str) -> List[Dict]:
    preset = STARTER_PRESETS.get(preset_key)
    if not preset:
        return []
    out = []
    for q in preset["queries"]:
        hits = search_deezer_tracks(q, limit=2)
        if hits:
            out.append(hits[0])
        time.sleep(0.10)
    return out


def gather_obscure_by_artists_balanced(
    seed_artists: List[str],
    min_fans: int = 250,
    max_fans: int = 80000,
    max_candidates: int = 30,
    exclude_names: Optional[Set[str]] = None,
    exclude_ids: Optional[Set[str]] = None,
    status_cb: Optional[Callable[[str], None]] = None,
) -> List[Dict]:
    exclude_lower = {s.lower() for s in (exclude_names or set())}
    skip_ids = set(exclude_ids or set())
    seed_ids: Set[int] = set()
    per_seed_pools: Dict[str, List[Dict]] = {}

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
        exclude_lower.add(art["name"].lower())
        time.sleep(0.12)

        hop1: Dict[int, Dict] = {}
        rel = deezer_get_json(f"/artist/{aid}/related", {"limit": 18})
        for r in rel.get("data", []):
            rid = int(r["id"])
            if rid not in seed_ids:
                hop1[rid] = r
        time.sleep(0.12)

        discovered = dict(hop1)
        hop1_sorted = sorted(hop1.values(), key=lambda x: int(x.get("nb_fan", 0)))
        for h1 in hop1_sorted[:5]:
            rel2 = deezer_get_json(f"/artist/{h1['id']}/related", {"limit": 12})
            for r in rel2.get("data", []):
                rid = int(r["id"])
                if rid not in seed_ids and rid not in discovered:
                    discovered[rid] = r
            time.sleep(0.10)

        pool = [
            a for a in discovered.values()
            if a.get("name", "").lower() not in exclude_lower
            and not is_junk_track("", a.get("name", ""))
            and min_fans <= int(a.get("nb_fan", 0)) <= max_fans
        ]
        if len(pool) < 4:
            pool = [
                a for a in discovered.values()
                if a.get("name", "").lower() not in exclude_lower
                and not is_junk_track("", a.get("name", ""))
                and int(a.get("nb_fan", 0)) >= 50
            ]
        pool.sort(key=lambda x: int(x.get("nb_fan", 0)))
        per_seed_pools[art["name"]] = pool

    selected_artists: List[Dict] = []
    seen_aids: Set[int] = set()
    seed_keys = list(per_seed_pools.keys())
    cursors = {k: 0 for k in seed_keys}
    artist_cap = max(max_candidates, 20)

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
    for art in selected_artists:
        if len(candidates) >= max_candidates:
            break
        aid = int(art["id"])
        fans = int(art.get("nb_fan", 0))
        top_res = deezer_get_json(f"/artist/{aid}/top", {"limit": 8})
        tracks = [
            t for t in top_res.get("data", [])
            if t.get("preview") and not is_junk_track(t.get("title", ""), art.get("name", ""))
        ]
        if not tracks:
            continue
        tracks.sort(key=lambda t: int(t.get("rank", 0)))
        picks = [tracks[0]]
        if len(tracks) >= 3 and len(candidates) + 1 < max_candidates and len(selected_artists) < max_candidates:
            picks.append(tracks[len(tracks) // 2])

        for tr in picks:
            tid = str(tr["id"])
            if tid in seen_tids:
                continue
            seen_tids.add(tid)
            candidates.append({
                "id": tid,
                "artist": art.get("name", "Unknown"),
                "title": tr.get("title", "Unknown"),
                "album": tr.get("album", {}).get("title", ""),
                "cover": tr.get("album", {}).get("cover_small", ""),
                "fans": fans,
                "rank": int(tr.get("rank", 0)),
                "preview": tr["preview"],
                "link": tr.get("link", ""),
            })
            if len(candidates) >= max_candidates:
                break
        time.sleep(0.10)

    return candidates


def gather_obscure_by_keywords(
    keywords: List[str],
    max_candidates: int = 30,
    exclude_names: Optional[Set[str]] = None,
    exclude_ids: Optional[Set[str]] = None,
) -> List[Dict]:
    exclude_lower = {s.lower() for s in (exclude_names or set())}
    skip_ids = set(exclude_ids or set())
    pool: Dict[str, Dict] = {}

    for kw in keywords:
        for index in (0, 50):
            res = deezer_get_json("/search/track", {"q": kw, "limit": 50, "index": index})
            for tr in res.get("data", []):
                tid = str(tr["id"])
                preview = tr.get("preview", "")
                title = tr.get("title", "")
                artist = tr.get("artist", {}).get("name", "")
                if not preview or tid in pool or tid in skip_ids:
                    continue
                if artist.lower() in exclude_lower or is_junk_track(title, artist):
                    continue
                pool[tid] = {
                    "id": tid,
                    "artist": artist,
                    "title": title,
                    "album": tr.get("album", {}).get("title", ""),
                    "cover": tr.get("album", {}).get("cover_small", ""),
                    "fans": -1,
                    "rank": int(tr.get("rank", 0)),
                    "preview": preview,
                    "link": tr.get("link", ""),
                }
            time.sleep(0.12)

    items = sorted(pool.values(), key=lambda x: x["rank"])
    filtered = []
    artist_counts: Dict[str, int] = {}
    for it in items:
        ak = it["artist"].lower()
        if artist_counts.get(ak, 0) >= 2:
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