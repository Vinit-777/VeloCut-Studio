"""ClipPulse Hybrid AI Engine: Neural Silero VAD ONNX, LightGBM Virality Ranker,
CUDA Whisper (RTX GPU), and Multi-Cloud LLM Router (Groq LPU + Google Gemini).
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

try:
    import joblib
except Exception:
    joblib = None

try:
    import onnxruntime as ort
except Exception:
    ort = None

try:
    from groq import Groq
except Exception:
    Groq = None

try:
    from google import genai as google_genai
    from google.genai import types as genai_types
except Exception:
    google_genai = None
    genai_types = None


# Canonical ordered feature list shared cleanly between training and inference
FEATURE_NAMES: List[str] = [
    "duration_s",
    "rel_start",
    "rel_center",
    "dist_from_intro",
    "rms_mean",
    "rms_peak",
    "rms_std",
    "energy_contrast",
    "hook_open_energy",
    "energy_slope",
    "vocal_presence",
    "speech_density_vad",
    "wpm",
    "question_rate",
    "hook_lexicon_score",
    "sentence_boundary_fit",
]

Z_NORM_COLS: List[str] = [
    "rms_mean",
    "rms_peak",
    "rms_std",
    "vocal_presence",
    "speech_density_vad",
    "wpm",
    "question_rate",
    "hook_lexicon_score",
]

RANKER_FEATURES: List[str] = [f"{c}_z" for c in Z_NORM_COLS] + [
    "rms_shift_abs",
    "energy_contrast",
    "hook_open_energy",
    "energy_slope",
    "sentence_boundary_fit",
    "duration_s",
    "rel_center",
]

HOOK_TRIGGER_WORDS = {
    "why", "how", "what", "secret", "truth", "mistake", "never", "always", "crazy",
    "insane", "unbelievable", "shocking", "literally", "stop", "wait", "watch", "actually",
    "worst", "best", "first", "finally", "revealed", "hack", "trick", "billion", "million",
    "warning", "problem", "solution", "biggest", "fastest", "clutch", "bro", "guys",
    "kya", "kaise", "kyu", "kyunki", "bhai", "sach", "dekho", "matlab", "arrey", "yaar",
}

_MODEL_LOCK = threading.Lock()
_CACHED_RANKER: Optional[Dict[str, Any]] = None
_CACHED_VAD_SESSION: Optional[Any] = None
_CACHED_WHISPER_MODEL: Optional[Any] = None
_CACHED_WHISPER_TAG: str = ""
_CUDA_DLL_INIT = False


def ensure_cuda_dll_paths() -> bool:
    """Adds Python wheel CUDA/cuDNN DLL folders cleanly on Windows before CTranslate2 loads."""
    global _CUDA_DLL_INIT
    if _CUDA_DLL_INIT:
        return True
    _CUDA_DLL_INIT = True
    try:
        import sys
        base = Path(sys.prefix) / "Lib" / "site-packages" / "nvidia"
        if not base.exists():
            return False
        dirs = [str(p.resolve()) for p in base.glob("*/bin") if p.is_dir()]
        for d in dirs:
            if hasattr(os, "add_dll_directory"):
                os.add_dll_directory(d)
        if dirs:
            os.environ["PATH"] = os.pathsep.join(dirs + [os.environ.get("PATH", "")])
        return bool(dirs)
    except Exception:
        return False


def check_cuda_whisper_available() -> Tuple[bool, str]:
    """Probes whether CTranslate2 / faster-whisper can run on local NVIDIA CUDA GPU."""
    try:
        ensure_cuda_dll_paths()
        import ctranslate2
        n_dev = ctranslate2.get_cuda_device_count()
        if n_dev > 0:
            return True, f"CUDA GPU ({n_dev} device)"
    except Exception:
        pass
    try:
        import faster_whisper  # noqa: F401
        return False, "CPU faster-whisper"
    except Exception:
        return False, "Unavailable"


def detect_hybrid_capabilities(assets_dir: str = "assets") -> Dict[str, Any]:
    """Reports real runtime hardware & model readiness for UI diagnostics and auto-routing."""
    cuda_ok, whisper_dev = check_cuda_whisper_available()
    vad_path = Path(assets_dir) / "silero_vad.onnx"
    ranker_path = Path(assets_dir) / "clippulse_ranker.pkl"
    bench_path = Path(assets_dir) / "model_benchmark.json"

    groq_key = os.getenv("GROQ_API_KEY", "").strip()
    gemini_key = os.getenv("GEMINI_API_KEY", "").strip()

    bench = None
    if bench_path.exists():
        try:
            bench = json.loads(bench_path.read_text(encoding="utf-8"))
        except Exception:
            bench = None

    return {
        "cuda_whisper_ok": cuda_ok,
        "whisper_device_label": whisper_dev,
        "silero_vad_ok": bool(ort is not None and vad_path.exists()),
        "ml_ranker_ok": bool(joblib is not None and ranker_path.exists()),
        "groq_ok": bool(groq_key.startswith("gsk_") and len(groq_key) > 20),
        "gemini_ok": bool(google_genai is not None and len(gemini_key) > 16),
        "benchmark": bench,
    }


def _load_ranker(assets_dir: str = "assets") -> Optional[Dict[str, Any]]:
    global _CACHED_RANKER
    if _CACHED_RANKER is not None:
        return _CACHED_RANKER
    p = Path(assets_dir) / "clippulse_ranker.pkl"
    if not p.exists() or joblib is None:
        return None
    with _MODEL_LOCK:
        if _CACHED_RANKER is not None:
            return _CACHED_RANKER
        try:
            obj = joblib.load(p)
            if isinstance(obj, dict) and "model" in obj:
                _CACHED_RANKER = obj
                return obj
        except Exception:
            return None
    return None


def _get_silero_vad_session(assets_dir: str = "assets") -> Optional[Any]:
    global _CACHED_VAD_SESSION
    if _CACHED_VAD_SESSION is not None:
        return _CACHED_VAD_SESSION
    if ort is None:
        return None
    vad_path = Path(assets_dir) / "silero_vad.onnx"
    if not vad_path.exists():
        return None
    with _MODEL_LOCK:
        if _CACHED_VAD_SESSION is not None:
            return _CACHED_VAD_SESSION
        try:
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 2
            opts.inter_op_num_threads = 1
            _CACHED_VAD_SESSION = ort.InferenceSession(
                str(vad_path),
                sess_options=opts,
                providers=["CPUExecutionProvider"],
            )
            return _CACHED_VAD_SESSION
        except Exception:
            return None


def decode_audio_pcm_16k(media_path: str, max_seconds: Optional[int] = None) -> np.ndarray:
    """Decodes any video/audio file directly to 16 kHz mono float32 waveform in memory."""
    cmd = ["ffmpeg", "-v", "error", "-i", media_path]
    if max_seconds:
        cmd.extend(["-t", str(int(max_seconds))])
    cmd.extend(["-vn", "-ac", "1", "-ar", "16000", "-f", "f32le", "-"])
    raw = subprocess.check_output(cmd, stderr=subprocess.DEVNULL, timeout=45)
    if not raw:
        return np.zeros(0, dtype=np.float32)
    return np.frombuffer(raw, dtype=np.float32).copy()


def analyze_silero_vad(
    media_or_audio_path: str,
    samples_16k: Optional[np.ndarray] = None,
    assets_dir: str = "assets",
) -> Dict[str, Any]:
    """
    Runs Silero VAD v5 ONNX (pure onnxruntime, no PyTorch required) at 16 kHz.
    Returns per-second speech probabilities [0..1] and clean pause boundaries.
    """
    sess = _get_silero_vad_session(assets_dir=assets_dir)
    if samples_16k is None:
        samples_16k = decode_audio_pcm_16k(media_or_audio_path)

    sr = 16000
    n_samples = int(samples_16k.shape[0])
    total_secs = max(1, int(np.ceil(n_samples / float(sr))))

    if sess is None or n_samples < 512:
        return {
            "vad_per_sec": [0.75] * total_secs,
            "speech_ratio": 0.75,
            "pause_times": [],
            "engine": "unavailable",
        }

    window_size = 512
    context_size = 64
    state = np.zeros((2, 1, 128), dtype=np.float32)
    sr_arr = np.array(16000, dtype=np.int64)
    context = np.zeros((1, context_size), dtype=np.float32)

    probs: List[float] = []
    frame_times: List[float] = []

    for offset in range(0, n_samples, window_size):
        chunk = samples_16k[offset : offset + window_size]
        if chunk.shape[0] < window_size:
            chunk = np.pad(chunk, (0, window_size - chunk.shape[0]))
        inp = np.concatenate([context, chunk.reshape(1, -1)], axis=1).astype(np.float32)
        context = inp[:, -context_size:]
        out, state = sess.run(None, {"input": inp, "state": state, "sr": sr_arr})
        probs.append(float(out[0][0]))
        frame_times.append((offset + window_size * 0.5) / float(sr))

    probs_arr = np.array(probs, dtype=np.float32)
    per_sec = np.zeros(total_secs, dtype=np.float32)
    frames_per_sec = sr / float(window_size)
    for sec in range(total_secs):
        i0 = int(sec * frames_per_sec)
        i1 = max(i0 + 1, min(len(probs_arr), int((sec + 1) * frames_per_sec)))
        per_sec[sec] = float(np.mean(probs_arr[i0:i1]))

    # Identify clean non-speech pause midpoints (>= 0.30s below threshold)
    pause_times: List[float] = []
    in_silence = False
    sil_start = 0.0
    dt_step = window_size / float(sr)
    for p, t in zip(probs, frame_times):
        if p < 0.35:
            if not in_silence:
                in_silence = True
                sil_start = t
        else:
            if in_silence:
                if (t - sil_start) >= 0.28:
                    pause_times.append(round((sil_start + t) * 0.5, 2))
                in_silence = False
    if in_silence and frame_times and (frame_times[-1] - sil_start) >= 0.28:
        pause_times.append(round(sil_start + dt_step, 2))

    return {
        "vad_per_sec": [round(float(v), 3) for v in per_sec],
        "speech_ratio": round(float(np.mean(probs_arr >= 0.45)), 3),
        "pause_times": pause_times,
        "engine": "Silero VAD v5 ONNX",
    }


def compute_vocal_presence_per_sec(samples_16k: np.ndarray) -> List[float]:
    """
    Computes per-second 1-4 kHz vocal presence / excitement energy ratio from 16 kHz PCM.
    Distinguishes animated laughter, emphasis, and sharp speech from dull background hum.
    """
    sr = 16000
    n_samples = int(samples_16k.shape[0])
    if n_samples < sr:
        return [0.35]
    n_secs = max(1, n_samples // sr)
    trimmed = samples_16k[: n_secs * sr].reshape(n_secs, sr)
    spec = np.abs(np.fft.rfft(trimmed, axis=1)) ** 2
    freqs = np.fft.rfftfreq(sr, d=1.0 / sr)
    pres_mask = (freqs >= 900.0) & (freqs <= 4200.0)
    tot_power = np.sum(spec[:, 1:], axis=1) + 1e-9
    pres_power = np.sum(spec[:, pres_mask], axis=1)
    ratios = np.clip(pres_power / tot_power, 0.0, 1.0)
    return [round(float(v), 4) for v in ratios]


def extract_window_features(
    start_s: float,
    end_s: float,
    total_dur_s: float,
    energy_curve: Optional[List[float]] = None,
    words: Optional[List[Dict[str, Any]]] = None,
    text: str = "",
    vad_per_sec: Optional[List[float]] = None,
    pause_times: Optional[List[float]] = None,
    presence_per_sec: Optional[List[float]] = None,
) -> Dict[str, float]:
    """
    Shared deterministic 16-feature vector extracted identically during both
    model training and live inference across YouTube streams & local files.
    """
    dur = max(1.0, float(end_s) - float(start_s))
    tot = max(dur, float(total_dur_s or dur))

    rel_start = max(0.0, min(1.0, float(start_s) / tot))
    rel_center = max(0.0, min(1.0, ((float(start_s) + float(end_s)) * 0.5) / tot))
    dist_from_intro = min(1.0, max(0.0, float(start_s)) / 30.0)

    # Energy curve statistics normalized to [0..1] (exact 1s indexing when 1Hz curve covers window)
    if energy_curve and len(energy_curve) > 1:
        ec = np.array(energy_curve, dtype=np.float32)
        if np.max(ec) > 1.5:
            ec = ec / 100.0
        ec = np.clip(ec, 0.0, 1.0)
        n_ec = len(ec)
        video_med = float(np.median(ec))

        if n_ec >= int(end_s) - 2:
            s_idx = max(0, min(n_ec - 1, int(start_s)))
            e_idx = max(s_idx + 1, min(n_ec, int(np.ceil(end_s))))
        else:
            s_idx = max(0, min(n_ec - 1, int(round((start_s / tot) * n_ec))))
            e_idx = max(s_idx + 1, min(n_ec, int(round((end_s / tot) * n_ec))))

        win_ec = ec[s_idx:e_idx]
        rms_mean = float(np.mean(win_ec))
        rms_peak = float(np.percentile(win_ec, 95))
        rms_std = float(np.std(win_ec))
        energy_contrast = float(rms_mean - video_med)

        hook_bins = max(1, min(len(win_ec), int(round(len(win_ec) * min(0.25, 3.5 / dur)))))
        hook_open_energy = float(np.mean(win_ec[:hook_bins]) - rms_mean)
        if len(win_ec) >= 2:
            mid = len(win_ec) // 2
            energy_slope = float(np.mean(win_ec[mid:]) - np.mean(win_ec[:mid]))
        else:
            energy_slope = 0.0
    else:
        rms_mean = 0.55
        rms_peak = 0.75
        rms_std = 0.12
        energy_contrast = 0.05
        hook_open_energy = 0.02
        energy_slope = 0.02

    # 1-4 kHz spectral vocal presence energy
    if presence_per_sec and len(presence_per_sec) > 0:
        ps_i = max(0, min(len(presence_per_sec) - 1, int(start_s)))
        pe_i = max(ps_i + 1, min(len(presence_per_sec), int(np.ceil(end_s))))
        vocal_presence = float(np.mean(presence_per_sec[ps_i:pe_i]))
    else:
        vocal_presence = 0.35

    # Silero VAD speech density or active spoken ratio
    if vad_per_sec and len(vad_per_sec) > 0:
        s_i = max(0, min(len(vad_per_sec) - 1, int(start_s)))
        e_i = max(s_i + 1, min(len(vad_per_sec), int(np.ceil(end_s))))
        speech_density_vad = float(np.mean(vad_per_sec[s_i:e_i]))
    elif words:
        spoken_s = sum(max(0.05, float(w.get("end", 0)) - float(w.get("start", 0))) for w in words)
        speech_density_vad = float(np.clip(spoken_s / dur, 0.0, 1.0))
    else:
        speech_density_vad = 0.72

    # Transcript linguistic hook & cadence cues
    if not text and words:
        text = " ".join(str(w.get("word", "")).strip() for w in words)
    clean_text = text.strip()
    tokens = re.findall(r"[A-Za-z0-9\u0900-\u097F']+", clean_text.lower())
    word_count = len(words) if words else len(tokens)
    wpm = float(np.clip((word_count / dur) * 60.0, 0.0, 260.0)) if word_count > 0 else 135.0

    q_marks = clean_text.count("?") + sum(1 for t in tokens if t in ("why", "how", "what", "kya", "kaise", "kyu"))
    question_rate = float(np.clip((q_marks / dur) * 60.0, 0.0, 20.0)) if clean_text else 1.0

    hook_hits = sum(1 for t in tokens if t in HOOK_TRIGGER_WORDS) + clean_text.count("!")
    hook_lexicon_score = float(np.clip(hook_hits / max(8.0, float(max(1, len(tokens))) * 0.14), 0.0, 1.0)) if tokens else 0.35

    boundary_fit = 0.65
    if pause_times:
        near_start = any(abs(p - start_s) <= 0.85 for p in pause_times)
        near_end = any(abs(p - end_s) <= 0.85 for p in pause_times)
        boundary_fit = 0.5 + (0.25 if near_start else 0.0) + (0.25 if near_end else 0.0)
    elif clean_text and clean_text[-1] in ".?!।":
        boundary_fit = 0.92

    return {
        "duration_s": round(dur, 3),
        "rel_start": round(rel_start, 4),
        "rel_center": round(rel_center, 4),
        "dist_from_intro": round(dist_from_intro, 4),
        "rms_mean": round(rms_mean, 4),
        "rms_peak": round(rms_peak, 4),
        "rms_std": round(rms_std, 4),
        "energy_contrast": round(energy_contrast, 4),
        "hook_open_energy": round(hook_open_energy, 4),
        "energy_slope": round(energy_slope, 4),
        "vocal_presence": round(vocal_presence, 4),
        "speech_density_vad": round(speech_density_vad, 4),
        "wpm": round(wpm, 2),
        "question_rate": round(question_rate, 3),
        "hook_lexicon_score": round(hook_lexicon_score, 4),
        "sentence_boundary_fit": round(boundary_fit, 4),
    }


def build_within_video_matrix(feat_dicts: List[Dict[str, float]]) -> np.ndarray:
    """
    Converts a list of candidate feature dicts from ONE video into the exact
    z-normalized feature matrix expected by ClipPulse's LightGBM Ranker.
    Eliminates cross-video volume/speaking-speed bias.
    """
    n = len(feat_dicts)
    if n == 0:
        return np.zeros((0, len(RANKER_FEATURES)), dtype=np.float32)

    cols: List[np.ndarray] = []
    for c in Z_NORM_COLS:
        vals = np.array([float(fd.get(c, 0.0)) for fd in feat_dicts], dtype=np.float32)
        if n > 1:
            std = float(np.std(vals))
            vals = (vals - float(np.mean(vals))) / (std if std > 1e-5 else 1.0)
        else:
            vals = np.zeros_like(vals)
        cols.append(vals)

    # Captures vocal shift intensity in either direction (loud hype OR quiet dramatic whisper)
    cols.append(np.abs(cols[0]))
    for c in ("energy_contrast", "hook_open_energy", "energy_slope", "sentence_boundary_fit", "duration_s", "rel_center"):
        cols.append(np.array([float(fd.get(c, 0.0)) for fd in feat_dicts], dtype=np.float32))

    return np.nan_to_num(np.column_stack(cols), nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def _explain_feature_dict(feat_dict: Dict[str, float]) -> str:
    reasons = []
    if feat_dict["energy_contrast"] >= 0.06:
        reasons.append("Strong peak above video median")
    if feat_dict["hook_lexicon_score"] >= 0.35 or feat_dict["question_rate"] >= 1.8:
        reasons.append("High-curiosity opening hook")
    if feat_dict["speech_density_vad"] >= 0.68:
        reasons.append("Tight spoken density (low dead air)")
    if feat_dict["energy_slope"] > 0.02:
        reasons.append("Rising climax payoff")
    return " · ".join(reasons[:2]) if reasons else "Balanced multimodal highlight profile"


def score_window_with_ml(
    feat_dict: Dict[str, float],
    assets_dir: str = "assets",
) -> Tuple[float, str]:
    """Scores a single candidate clip window cleanly (handles both batch-z and raw artifacts)."""
    bundle = _load_ranker(assets_dir=assets_dir)
    if bundle is not None:
        try:
            f_names = bundle.get("feature_names", FEATURE_NAMES)
            if f_names == RANKER_FEATURES:
                # Approximate within-video z-contrast cleanly when scoring a single isolated window
                single_map = {
                    "rms_mean_z": float(np.clip(feat_dict.get("energy_contrast", 0.0) * 6.0, -2.5, 2.5)),
                    "rms_peak_z": float(np.clip((feat_dict.get("rms_peak", 0.7) - 0.65) * 4.0, -2.5, 2.5)),
                    "rms_std_z": float(np.clip((feat_dict.get("rms_std", 0.15) - 0.14) * 8.0, -2.0, 2.0)),
                    "vocal_presence_z": float(np.clip((feat_dict.get("vocal_presence", 0.2) - 0.15) * 8.0, -2.0, 2.0)),
                    "speech_density_vad_z": float(np.clip((feat_dict.get("speech_density_vad", 0.72) - 0.70) * 4.0, -2.0, 2.0)),
                    "wpm_z": float(np.clip((feat_dict.get("wpm", 140.0) - 140.0) / 40.0, -2.0, 2.0)),
                    "question_rate_z": float(np.clip((feat_dict.get("question_rate", 1.0) - 1.0) * 0.5, -1.5, 2.5)),
                    "hook_lexicon_score_z": float(np.clip((feat_dict.get("hook_lexicon_score", 0.35) - 0.35) * 3.0, -1.5, 2.5)),
                    "rms_shift_abs": float(np.clip(abs(feat_dict.get("energy_contrast", 0.0) * 6.0), 0.0, 2.5)),
                    **feat_dict,
                }
                row = np.array([[float(single_map.get(k, 0.0)) for k in f_names]], dtype=np.float32)
            else:
                row = np.array([[float(feat_dict.get(k, 0.0)) for k in f_names]], dtype=np.float32)
            prob = float(bundle["model"].predict_proba(row)[0, 1])
            score = round(float(np.clip(55.0 + prob * 44.0, 52.0, 99.0)), 1)
            return score, _explain_feature_dict(feat_dict)
        except Exception:
            pass

    raw = (
        0.35 * feat_dict["rms_mean"]
        + 0.25 * max(0.0, feat_dict["energy_contrast"] + 0.3)
        + 0.20 * feat_dict["speech_density_vad"]
        + 0.20 * feat_dict["hook_lexicon_score"]
    )
    return round(float(np.clip(58.0 + raw * 38.0, 55.0, 96.0)), 1), "Heuristic fallback score"


def propose_ml_candidate_windows(
    duration: float,
    energy_curve: List[float],
    segments: Optional[List[Dict[str, Any]]] = None,
    vad_per_sec: Optional[List[float]] = None,
    pause_times: Optional[List[float]] = None,
    presence_per_sec: Optional[List[float]] = None,
    min_dur: int = 25,
    max_dur: int = 50,
    top_k: int = 8,
    min_start_sec: float = 0.0,
    assets_dir: str = "assets",
) -> List[Dict[str, Any]]:
    """
    Ultra-fast (<0.05s) within-video batch-normalized LightGBM sliding window ranker.
    Generates non-overlapping top candidate arcs snapped cleanly to Silero VAD / caption pauses.
    """
    tot = max(10.0, float(duration))
    target_dur = float(min(tot, max(min_dur, round((min_dur + max_dur) * 0.5))))
    if tot <= min_dur + 4:
        starts = [0.0]
    else:
        step = max(3.0, round(target_dur * 0.22, 1))
        s = max(12.0 if (tot > 90.0 and min_start_sec <= 0.0) else 0.0, float(min_start_sec))
        starts = []
        while s + min(min_dur, tot * 0.6) <= tot:
            starts.append(s)
            s += step
        if not starts:
            starts = [0.0]

    candidates: List[Dict[str, Any]] = []
    segs = segments or []

    for s in starts:
        e = min(tot, s + target_dur)
        if pause_times and e < tot - 1.5:
            near_p = [p for p in pause_times if (s + max(14.0, min_dur - 6.0)) <= p <= min(tot, s + max_dur + 5.5)]
            if near_p:
                e = float(min(near_p, key=lambda p: abs(p - e)))

        win_segs = [sg for sg in segs if sg.get("end", 0) >= s and sg.get("start", 0) <= e]
        win_txt = " ".join(str(sg.get("text", "")).strip() for sg in win_segs)
        feats = extract_window_features(
            start_s=s,
            end_s=e,
            total_dur_s=tot,
            energy_curve=energy_curve,
            text=win_txt,
            vad_per_sec=vad_per_sec,
            pause_times=pause_times,
            presence_per_sec=presence_per_sec,
        )
        candidates.append({
            "start": round(s, 2),
            "end": round(e, 2),
            "duration": round(e - s, 2),
            "features": feats,
            "text": win_txt,
        })

    # Batch score using true within-video Z-normalized matrix when model uses RANKER_FEATURES
    bundle = _load_ranker(assets_dir=assets_dir)
    if bundle is not None and bundle.get("feature_names") == RANKER_FEATURES and candidates:
        try:
            X_batch = build_within_video_matrix([c["features"] for c in candidates])
            probs = bundle["model"].predict_proba(X_batch)[:, 1]
            for c, prob in zip(candidates, probs):
                c["ml_score"] = round(float(np.clip(55.0 + float(prob) * 44.0, 52.0, 99.0)), 1)
                c["ml_reason"] = _explain_feature_dict(c["features"])
        except Exception:
            for c in candidates:
                c["ml_score"], c["ml_reason"] = score_window_with_ml(c["features"], assets_dir=assets_dir)
    else:
        for c in candidates:
            c["ml_score"], c["ml_reason"] = score_window_with_ml(c["features"], assets_dir=assets_dir)

    candidates.sort(key=lambda x: x["ml_score"], reverse=True)
    picked: List[Dict[str, Any]] = []
    min_gap = max(8.0, target_dur * 0.65)
    for c in candidates:
        c_mid = (c["start"] + c["end"]) * 0.5
        if any(abs(c_mid - (p["start"] + p["end"]) * 0.5) < min_gap for p in picked):
            continue
        picked.append(c)
        if len(picked) >= top_k:
            break
    return picked


def _get_local_whisper_model(model_size: str = "base") -> Tuple[Optional[Any], str]:
    global _CACHED_WHISPER_MODEL, _CACHED_WHISPER_TAG
    tag = f"{model_size}"
    if _CACHED_WHISPER_MODEL is not None and _CACHED_WHISPER_TAG == tag:
        return _CACHED_WHISPER_MODEL, "cuda"
    try:
        ensure_cuda_dll_paths()
        from faster_whisper import WhisperModel
        cuda_ok, _ = check_cuda_whisper_available()
        device = "cuda" if cuda_ok else "cpu"
        compute_type = "float16" if device == "cuda" else "int8"
        with _MODEL_LOCK:
            if _CACHED_WHISPER_MODEL is None or _CACHED_WHISPER_TAG != tag:
                _CACHED_WHISPER_MODEL = WhisperModel(model_size, device=device, compute_type=compute_type)
                _CACHED_WHISPER_TAG = tag
        return _CACHED_WHISPER_MODEL, device
    except Exception:
        return None, "unavailable"


def sanitize_word_timestamps(
    words: List[Dict[str, Any]],
    max_word_dur: float = 1.25,
) -> List[Dict[str, Any]]:
    """
    Clean Whisper/LLM word timestamps in spoken order:
    - removes empty tokens,
    - enforces strict monotonic non-overlapping [start, end] intervals,
    - caps hallucinated multi-second Whisper tail stretches so captions never freeze or lag.
    """
    cleaned: List[Dict[str, Any]] = []
    prev_start = 0.0
    prev_end = 0.0

    for w in words or []:
        tok = str(w.get("word", "")).strip()
        if not tok:
            continue
        raw_s = max(0.0, float(w.get("start", prev_end)))
        raw_e = float(w.get("end", raw_s + 0.25))

        # Preserve natural spoken order; trim slight overlaps cleanly instead of dragging backward
        if raw_s < prev_start:
            s = prev_end
        elif raw_s < prev_end:
            if (prev_end - raw_s) <= 0.28 and cleaned and (raw_s - cleaned[-1]["start"]) >= 0.05:
                cleaned[-1]["end"] = round(raw_s, 3)
                prev_end = cleaned[-1]["end"]
                s = raw_s
            else:
                s = prev_end
        else:
            s = raw_s

        natural_cap = min(max_word_dur, max(0.42, 0.13 * len(tok) + 0.18))
        raw_dur = raw_e - s
        if raw_dur > max_word_dur:
            e = s + natural_cap
        elif raw_dur < 0.05:
            e = s + 0.05
        else:
            e = raw_e

        cleaned.append({
            "word": tok,
            "start": round(s, 3),
            "end": round(e, 3),
        })
        prev_start = s
        prev_end = e

    return cleaned


def transcribe_local_whisper(
    media_or_audio_path: str,
    model_size: str = "base",
    language: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Runs local CUDA/CPU faster-whisper directly from decoded float32 PCM waveform
    (bypasses PyAV container issues cleanly and uses RTX GPU if available).
    """
    model, device = _get_local_whisper_model(model_size=model_size)
    if model is None:
        raise RuntimeError("Local faster-whisper model could not initialize.")

    samples = decode_audio_pcm_16k(media_or_audio_path)
    if samples.size < 400:
        return {"language": "en", "text": "", "words": [], "segments": [], "engine": f"faster-whisper ({device})"}

    segs_gen, info = model.transcribe(
        samples,
        language=language,
        word_timestamps=True,
        vad_filter=False,
        beam_size=1,
    )

    words: List[Dict[str, Any]] = []
    segments: List[Dict[str, Any]] = []
    texts: List[str] = []

    for seg in segs_gen:
        st_txt = str(seg.text or "").strip()
        if st_txt:
            texts.append(st_txt)
            segments.append({
                "start": round(float(seg.start), 2),
                "end": round(float(seg.end), 2),
                "text": st_txt,
            })
        if seg.words:
            for w in seg.words:
                tok = str(w.word or "").strip()
                if tok:
                    words.append({
                        "word": tok,
                        "start": round(float(w.start), 3),
                        "end": round(float(w.end), 3),
                    })

    words = sanitize_word_timestamps(words)
    return {
        "language": getattr(info, "language", "en"),
        "text": " ".join(texts),
        "words": words,
        "segments": segments,
        "engine": f"faster-whisper {model_size} ({device.upper()})",
    }


def call_hybrid_llm(
    prompt: str,
    system_prompt: str = "",
    json_mode: bool = True,
    temperature: float = 0.25,
    fast: bool = True,
    max_tokens: int = 1200,
    prefer_provider: str = "groq",
) -> Tuple[Optional[str], str]:
    """
    Multi-cloud LLM router: tries Groq LPU first (openai/gpt-oss-20b / 120b)
    with seamless Google Gemini (gemini-2.5-flash) fallback when GEMINI_API_KEY is present.
    Returns (response_text_or_none, provider_label).
    """
    groq_key = os.getenv("GROQ_API_KEY", "").strip()
    gemini_key = os.getenv("GEMINI_API_KEY", "").strip()

    providers = ["gemini", "groq"] if (prefer_provider == "gemini" and gemini_key) else ["groq", "gemini"]

    for prov in providers:
        if prov == "groq" and groq_key and Groq is not None:
            client = Groq(api_key=groq_key, timeout=28.0, max_retries=1)
            models = [("openai/gpt-oss-20b", "low"), ("openai/gpt-oss-120b", "low")] if fast else [("openai/gpt-oss-120b", "medium"), ("openai/gpt-oss-20b", "low")]
            msgs = []
            if system_prompt:
                msgs.append({"role": "system", "content": system_prompt})
            msgs.append({"role": "user", "content": prompt})
            for model_id, effort in models:
                try:
                    # Reasoning models (gpt-oss-20b/120b) consume reasoning tokens inside max_tokens
                    effective_max = max(280, max_tokens) if "gpt-oss" in model_id else max_tokens
                    kwargs: Dict[str, Any] = {
                        "model": model_id,
                        "messages": msgs,
                        "temperature": temperature,
                        "max_tokens": effective_max,
                        "reasoning_effort": effort,
                    }
                    if json_mode:
                        kwargs["response_format"] = {"type": "json_object"}
                    comp = client.chat.completions.create(**kwargs)
                    txt = (comp.choices[0].message.content or "").strip()
                    if txt:
                        return txt, f"Groq ({model_id.split('/')[-1]})"
                except Exception:
                    continue

        if prov == "gemini" and gemini_key and google_genai is not None:
            try:
                g_client = google_genai.Client(api_key=gemini_key)
                cfg_kwargs: Dict[str, Any] = {
                    "temperature": temperature,
                    "max_output_tokens": max_tokens,
                }
                if system_prompt:
                    cfg_kwargs["system_instruction"] = system_prompt
                if json_mode:
                    cfg_kwargs["response_mime_type"] = "application/json"
                resp = g_client.models.generate_content(
                    model="gemini-2.5-flash",
                    contents=prompt,
                    config=genai_types.GenerateContentConfig(**cfg_kwargs),
                )
                txt = (getattr(resp, "text", None) or "").strip()
                if txt:
                    return txt, "Google Gemini 2.5 Flash"
            except Exception:
                continue

    return None, "Offline ML Engine"
