import copy
import glob
import hashlib
import importlib.util
import io
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import streamlit as st

st.set_page_config(
    page_title="ClipPulse — AI Video Clipper & Short-Form Editor",
    page_icon=":material/movie_edit:",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _safe_load_dotenv(env_path: str = ".env") -> None:
    try:
        from dotenv import load_dotenv
        load_dotenv()
        return
    except ImportError:
        pass
    p = Path(env_path)
    if not p.exists():
        return
    try:
        for line in p.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k = k.strip()
            v = v.strip().strip('"').strip("'")
            if k and k not in os.environ:
                os.environ[k] = v
    except Exception:
        pass


_safe_load_dotenv()

_REQUIRED_PKGS = [
    ("dotenv", "python-dotenv"),
    ("numpy", "numpy"),
    ("plotly", "plotly"),
    ("groq", "groq"),
    ("cv2", "opencv-python"),
    ("mediapipe", "mediapipe"),
    ("lightgbm", "lightgbm"),
    ("onnxruntime", "onnxruntime"),
]
_MISSING_PKGS = [pkg for mod, pkg in _REQUIRED_PKGS if importlib.util.find_spec(mod) is None]
if _MISSING_PKGS:
    st.error(
        f"**Wrong Python environment detected:** ClipPulse is running inside `{sys.executable}` where packages `{', '.join(_MISSING_PKGS)}` are not installed.\n\n"
        "Please launch using the project virtual environment:\n"
        "```powershell\n"
        ".\\.venv\\Scripts\\streamlit.exe run app.py\n"
        "```\n"
        "Or double-click / run `.\\start_clippulse.bat` in `d:\\ClipPulse`.",
        title="Virtual environment (.venv) required",
        icon=":material/terminal:",
    )
    st.stop()

import numpy as np
import plotly.graph_objects as go

from yt_auth import (
    is_valid_cookie_file,
    resolve_cookies_path,
    save_and_sanitize_cookies,
    test_youtube_access,
)

try:
    if "GROQ_API_KEY" in st.secrets:
        os.environ["GROQ_API_KEY"] = st.secrets["GROQ_API_KEY"]
    if "GEMINI_API_KEY" in st.secrets:
        os.environ["GEMINI_API_KEY"] = st.secrets["GEMINI_API_KEY"]
    if "YOUTUBE_COOKIES" in st.secrets:
        save_and_sanitize_cookies(st.secrets["YOUTUBE_COOKIES"], Path("cookies.txt"))
except Exception:
    pass

for _dir in ("temp", "outputs", "assets", "assets/fonts", "assets/emojis", "assets/emojis_3d"):
    Path(_dir).mkdir(parents=True, exist_ok=True)

from audio_ai import analyze_video
from hybrid_ai import detect_hybrid_capabilities
from marketing_ai import (
    extract_thumbnail_frame,
    generate_social_suite,
    generate_viral_thumbnail,
    get_recommended_frame_timestamps,
)
from video_studio import STYLE_PRESETS, check_nvenc_available, render_viral_reel


# =============================================================================
# BACKGROUND PRE-RENDER POOL
# =============================================================================
class BackgroundPreRenderer:
    """Thread-safe pool for pre-rendering subsequent clips silently in the background."""

    def __init__(self):
        self._lock = threading.Lock()
        self._jobs: Dict[str, Dict[str, Any]] = {}
        self._active_run_id: str = "init"
        self._active_workers: set = set()

    def set_active_run(self, run_id: str) -> None:
        with self._lock:
            self._active_run_id = str(run_id)

    def make_key(self, run_id: str, source: str, clip: Dict[str, Any], cfg: Dict[str, Any]) -> str:
        payload = json.dumps(
            {
                "run_id": run_id,
                "src": source,
                "rank": clip["rank"],
                "cfg": {k: v for k, v in cfg.items() if k not in ("http_headers", "direct_mp4")},
            },
            sort_keys=True,
        )
        return hashlib.md5(payload.encode("utf-8")).hexdigest()[:16]

    def get_job(self, key: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            job = self._jobs.get(key)
            return dict(job) if job else None

    def start_sequence(
        self,
        run_id: str,
        source: str,
        clips: List[Dict[str, Any]],
        start_idx: int,
        cfg: Dict[str, Any],
    ) -> None:
        """Silently render remaining clips (2, 3, ...) one-by-one in the background."""
        with self._lock:
            self._active_run_id = str(run_id)
            worker_tag = f"{run_id}_{start_idx}"
            if worker_tag in self._active_workers:
                return
            pending = []
            for c in clips[start_idx:]:
                k = self.make_key(run_id, source, c, cfg)
                ex = self._jobs.get(k)
                if not (ex and ex["status"] in ("running", "done")):
                    pending.append((k, copy.deepcopy(c)))
                    self._jobs[k] = {"status": "queued", "result": None, "error": None}
            if not pending:
                return
            self._active_workers.add(worker_tag)

        cfg_copy = copy.deepcopy(cfg)

        def _seq_worker() -> None:
            try:
                for k, clip_copy in pending:
                    with self._lock:
                        if self._active_run_id != str(run_id):
                            break
                        ex = self._jobs.get(k)
                        if ex and ex["status"] == "done":
                            continue
                        self._jobs[k] = {"status": "running", "result": None, "error": None}

                    out_file = f"outputs/clippulse_bg_r{clip_copy['rank']}_{int(time.time() * 1000)}.mp4"
                    try:
                        info = render_viral_reel(
                            source=source,
                            clip_data=clip_copy,
                            output_path=out_file,
                            framing_mode=cfg_copy["framing_mode"],
                            video_type=cfg_copy["video_type"],
                            caption_lang=cfg_copy["caption_lang"],
                            style_name=cfg_copy["style_name"],
                            transition_style=cfg_copy["transition_style"],
                            fast_stream_mode=cfg_copy["fast_heatmap_mode"],
                            show_captions=cfg_copy["show_captions"],
                            show_emojis=cfg_copy["show_emojis"],
                            show_hook_banner=cfg_copy["show_hook_banner"],
                            show_progress_bar=cfg_copy["show_progress_bar"],
                            smooth_outro=cfg_copy["smooth_outro"],
                            dynamic_zoom=cfg_copy["dynamic_zoom"],
                            color_punch=cfg_copy["color_punch"],
                            audio_polish=cfg_copy["audio_polish"],
                            outro_text=cfg_copy["outro_text"],
                            bg_music_path=cfg_copy["bg_music_path"],
                            direct_mp4=cfg_copy.get("direct_mp4"),
                            http_headers=cfg_copy.get("http_headers"),
                            video_title=cfg_copy.get("video_title", ""),
                            engine_mode=cfg_copy.get("engine_mode", "auto"),
                        )
                        with self._lock:
                            self._jobs[k] = {
                                "status": "done",
                                "result": info,
                                "words": clip_copy.get("words", []),
                                "updated_meta": info.get("updated_meta", {}),
                                "error": None,
                            }
                    except Exception as exc:
                        with self._lock:
                            self._jobs[k] = {"status": "error", "result": None, "error": str(exc)}
            finally:
                with self._lock:
                    self._active_workers.discard(worker_tag)

        threading.Thread(target=_seq_worker, daemon=True).start()


@st.cache_resource(max_entries=1)
def get_prerender_pool() -> BackgroundPreRenderer:
    return BackgroundPreRenderer()


@st.cache_resource(max_entries=1)
def _cached_nvenc_check() -> bool:
    return check_nvenc_available()


@st.cache_resource(max_entries=1)
def _cached_hybrid_probe() -> Dict[str, Any]:
    return detect_hybrid_capabilities()


pool = get_prerender_pool()
nvenc_ok = _cached_nvenc_check()
hybrid_hw = _cached_hybrid_probe()


# =============================================================================
# SESSION STATE INITIALIZATION & CLEANUP HELPERS
# =============================================================================
def _init_session_state() -> None:
    defaults: Dict[str, Any] = {
        "analysis": None,
        "active_source": None,
        "rendered_reels": {},
        "shown_count": 1,
        "run_id": "init",
        "generation_timings": None,
        "sb_caption_template_select": "Pulse Hormozi",
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


_init_session_state()


def _cleanup_old_outputs(max_age_hours: float = 2.0) -> None:
    cutoff = time.time() - (max_age_hours * 3600.0)
    for mp4 in Path("outputs").glob("clippulse_*.mp4"):
        try:
            if mp4.stat().st_mtime < cutoff:
                mp4.unlink()
        except OSError:
            pass


def _clear_previous_clips() -> None:
    new_run_id = f"run_{int(time.time() * 1000)}"
    st.session_state.analysis = None
    st.session_state.active_source = None
    st.session_state.rendered_reels = {}
    st.session_state.shown_count = 1
    st.session_state.run_id = new_run_id
    st.session_state.generation_timings = None
    pool.set_active_run(new_run_id)


def _select_caption_preset(preset_name: str) -> None:
    st.session_state["sb_caption_template_select"] = preset_name


# =============================================================================
# FORMATTING, TIME PARSING & SUBTITLE HELPERS
# =============================================================================
def _fmt_ts(sec: float) -> str:
    sec = max(0, int(round(sec)))
    m, s = divmod(sec, 60)
    h, m = divmod(m, 60)
    return f"{h:02d}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def _words_to_srt(words: List[Dict[str, Any]], words_per_line: int = 4) -> str:
    """Exports synchronized words into standard SubRip (.SRT) format."""

    def fmt_t(s: float) -> str:
        s = max(0.0, float(s))
        hrs = int(s // 3600)
        mins = int((s % 3600) // 60)
        secs = int(s % 60)
        ms = int(round((s - int(s)) * 1000))
        return f"{hrs:02d}:{mins:02d}:{secs:02d},{ms:03d}"

    entries: List[str] = []
    chunk: List[Dict[str, Any]] = []
    idx = 1
    for w in words:
        chunk.append(w)
        txt = str(w.get("word", "")).strip()
        if len(chunk) >= words_per_line or (txt and txt[-1] in ".?!।"):
            t_s = fmt_t(float(chunk[0]["start"]))
            t_e = fmt_t(float(chunk[-1]["end"]))
            line_txt = " ".join(str(c["word"]).strip() for c in chunk)
            entries.append(f"{idx}\n{t_s} --> {t_e}\n{line_txt}\n")
            idx += 1
            chunk = []
    if chunk:
        t_s = fmt_t(float(chunk[0]["start"]))
        t_e = fmt_t(float(chunk[-1]["end"]))
        line_txt = " ".join(str(c["word"]).strip() for c in chunk)
        entries.append(f"{idx}\n{t_s} --> {t_e}\n{line_txt}\n")
    return "\n".join(entries)


def _probe_duration_seconds(path: str) -> float:
    try:
        out = subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                path,
            ],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=15,
        ).strip()
        return max(0.0, float(out))
    except Exception:
        return 0.0


def _fast_audio_energy_curve(source: str, max_seconds: int = 360) -> Tuple[List[float], float]:
    is_url = str(source).startswith(("http://", "https://"))
    total_dur = 0.0 if is_url else _probe_duration_seconds(source)
    curve: List[float] = []

    if not is_url and Path(source).exists():
        try:
            sr = 4000
            proc = subprocess.run(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-i",
                    source,
                    "-t",
                    str(max_seconds),
                    "-vn",
                    "-ac",
                    "1",
                    "-ar",
                    str(sr),
                    "-f",
                    "s16le",
                    "-",
                ],
                capture_output=True,
                timeout=25,
            )
            if proc.returncode == 0 and len(proc.stdout) >= sr * 2:
                samples = np.frombuffer(proc.stdout, dtype=np.int16).astype(np.float32)
                n_sec = len(samples) // sr
                if n_sec > 0:
                    chunks = samples[: n_sec * sr].reshape(n_sec, sr)
                    rms = np.sqrt(np.mean(chunks ** 2, axis=1))
                    hi = float(np.percentile(rms, 98)) or 1.0
                    lo = float(np.percentile(rms, 5))
                    span = max(hi - lo, 1e-3)
                    norm = np.clip((rms - lo) / span, 0.0, 1.0)
                    curve = [round(float(18.0 + v * 80.0), 1) for v in norm]
                    if total_dur < 1.0:
                        total_dur = float(n_sec)
        except Exception:
            pass

    if total_dur < 2.0:
        total_dur = float(len(curve)) if curve else 45.0
    if not curve:
        curve = [65.0] * max(5, int(round(total_dur)))
    return curve, round(total_dur, 2)


def _ensure_fallback_clips(
    result: Dict[str, Any],
    source: str,
    min_dur: int,
    max_dur: int,
    num_clips: int = 3,
    skip_llm_title: bool = False,
) -> Dict[str, Any]:
    if result.get("clips"):
        return result

    audio_info = result.get("audio_info") or {}
    energy_curve = list(result.get("energy_curve") or [])
    total_dur = float(audio_info.get("duration") or 0.0)
    if total_dur < 2.0 and energy_curve:
        total_dur = float(len(energy_curve))
    if total_dur < 2.0 and not str(source).startswith(("http://", "https://")):
        total_dur = _probe_duration_seconds(source)
    if total_dur < 2.0:
        total_dur = float(min_dur)

    if not energy_curve:
        energy_curve = [65.0] * max(5, int(round(total_dur)))
        result["energy_curve"] = energy_curve

    clips: List[Dict[str, Any]] = []
    if total_dur <= min_dur + 2:
        clip_end = round(total_dur, 2)
        clips.append(
            {
                "rank": 1,
                "start": 0.0,
                "end": clip_end,
                "duration": clip_end,
                "virality_score": 91.0,
                "hook_score": 93.0,
                "coherence_score": 90.0,
                "audio_energy_score": 90.0,
                "hook_title": "TOP HIGHLIGHT MOMENT",
                "category": "Audio Peak",
                "opening_hook": "High-energy opening segment.",
                "ending_payoff": "Complete closing remark.",
                "reason": "Selected from the strongest audio energy window of the video.",
                "social_caption": "Top highlight moment! #shorts #reels #clips",
                "words": [],
                "needs_word_sync": True,
                "needs_title_from_clip": not skip_llm_title,
            }
        )
    else:
        target_dur = int(min(max_dur, max(min_dur, round((min_dur + max_dur) / 2.0))))
        target_dur = min(target_dur, max(5, int(total_dur)))
        max_start = max(0, int(total_dur) - target_dur)
        n_energy = len(energy_curve)

        scored = []
        for s in range(0, max_start + 1):
            e_idx = min(n_energy, s + target_dur)
            s_idx = min(n_energy - 1, s)
            window = energy_curve[s_idx:e_idx] if e_idx > s_idx else [50.0]
            avg_e = sum(window) / max(1, len(window))
            scored.append((avg_e, s))
        scored.sort(key=lambda x: x[0], reverse=True)

        chosen: List[int] = []
        min_gap = max(5, int(target_dur * 0.75))
        for _, s in scored:
            if all(abs(s - prev) >= min_gap for prev in chosen):
                chosen.append(s)
                if len(chosen) >= num_clips:
                    break
        if not chosen:
            chosen = [0]

        for idx, s in enumerate(chosen, start=1):
            e = min(round(total_dur, 2), float(s + target_dur))
            clips.append(
                {
                    "rank": idx,
                    "start": float(s),
                    "end": e,
                    "duration": round(e - float(s), 2),
                    "virality_score": max(80.0, 95.0 - (idx - 1) * 3.0),
                    "hook_score": max(82.0, 96.0 - (idx - 1) * 3.0),
                    "coherence_score": 90.0,
                    "audio_energy_score": max(75.0, 93.0 - (idx - 1) * 4.0),
                    "hook_title": f"HIGHLIGHT CLIP #{idx}",
                    "category": "Audio Energy Peak",
                    "opening_hook": "Strong spoken energy segment.",
                    "ending_payoff": "Clean closing statement.",
                    "reason": "Extracted from a peak audio energy window (offline RMS scoring fallback).",
                    "social_caption": "Top highlight from the video #shorts #reels #video",
                    "words": [],
                    "needs_word_sync": True,
                    "needs_title_from_clip": not skip_llm_title,
                }
            )

    result["clips"] = clips
    return result


def _parse_time_str_to_seconds(time_str: str) -> float:
    if not time_str or not str(time_str).strip():
        return 0.0
    s = str(time_str).strip().lower()
    if ":" in s:
        parts = s.split(":")
        try:
            if len(parts) == 3:
                return float(parts[0]) * 3600.0 + float(parts[1]) * 60.0 + float(parts[2])
            if len(parts) == 2:
                return float(parts[0]) * 60.0 + float(parts[1])
        except ValueError:
            pass
    match = re.search(r"[?&]t=([0-9hms]+)", s)
    if match:
        s = match.group(1)
    if s.endswith("s") and s[:-1].isdigit():
        return float(s[:-1])
    if s.isdigit():
        return float(s)
    h_m = re.search(r"(\d+)h", s)
    m_m = re.search(r"(\d+)m", s)
    s_m = re.search(r"(\d+)s", s)
    tot = 0.0
    if h_m:
        tot += float(h_m.group(1)) * 3600.0
    if m_m:
        tot += float(m_m.group(1)) * 60.0
    if s_m:
        tot += float(s_m.group(1))
    return tot


def _cache_path_for(
    source: str,
    video_type: str,
    clip_goal: str,
    fast_heatmap: bool,
    min_dur: int,
    max_dur: int,
    num_clips: int,
    start_offset: float = 0.0,
    engine_mode: str = "auto",
) -> Path:
    key_str = f"clippulse_v6|{source}|{video_type}|{clip_goal}|{fast_heatmap}|{min_dur}|{max_dur}|{num_clips}|{int(start_offset)}|{engine_mode}"
    digest = hashlib.md5(key_str.encode("utf-8")).hexdigest()[:12]
    return Path("temp") / f"analysis_cache_{digest}.json"


def _build_timeline_chart(energy_curve: List[float], clips: List[Dict[str, Any]], shown_count: int) -> go.Figure:
    x_sec = list(range(len(energy_curve)))
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=x_sec,
            y=energy_curve,
            mode="lines",
            line=dict(color="#2563EB", width=2.4),
            fill="tozeroy",
            fillcolor="rgba(37, 99, 235, 0.14)",
            hovertemplate="Time: %{x}s<br>Engagement score: %{y:.0f}/100<extra></extra>",
        )
    )
    for idx, c in enumerate(clips):
        is_shown = idx < shown_count
        fig.add_vrect(
            x0=c["start"],
            x1=c["end"],
            fillcolor="rgba(37, 99, 235, 0.16)" if is_shown else "rgba(148, 163, 184, 0.12)",
            line_width=1.8 if is_shown else 0.9,
            line_color="#2563EB" if is_shown else "#94A3B8",
            line_dash="solid" if is_shown else "dot",
            annotation_text=f"Clip #{c['rank']}",
            annotation_position="top left",
            annotation_font=dict(color="#0F172A" if is_shown else "#64748B", size=11),
        )
    fig.update_layout(
        height=230,
        margin=dict(l=8, r=8, t=26, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#FFFFFF",
        xaxis=dict(title="Timeline (seconds)", gridcolor="#E2E8F0", color="#475569"),
        yaxis=dict(title="Score", range=[0, 110], gridcolor="#E2E8F0", color="#475569"),
        showlegend=False,
    )
    return fig


def _render_clip_with_live_timing(
    source: str,
    clip: Dict[str, Any],
    cfg: Dict[str, Any],
    pbar=None,
    status_box=None,
    overall_start_ts: Optional[float] = None,
) -> Dict[str, Any]:
    """Renders a clip while keeping the UI progress bar, elapsed clock, and clip duration synced."""
    rank = clip["rank"]
    prev_info = st.session_state.rendered_reels.get(rank)
    if prev_info and prev_info.get("output_path"):
        try:
            old_p = Path(prev_info["output_path"])
            if old_p.exists():
                old_p.unlink()
        except OSError:
            pass

    out_file = f"outputs/clippulse_r{rank}_{int(time.time() * 1000)}.mp4"
    t0 = overall_start_ts or time.time()
    local_pbar = pbar or st.progress(0.05, text="Starting render...")

    def _pcb(frac: float, label: str) -> None:
        elapsed = time.time() - t0
        # Map render progress cleanly into 0.35 -> 1.00 when shared with Phase 1, or 0.0 -> 1.00 standalone
        mapped = (0.35 + 0.65 * frac) if pbar is not None else frac
        mapped = max(0.02, min(1.0, mapped))
        msg = f"{label} ({elapsed:.1f}s elapsed)"
        local_pbar.progress(mapped, text=msg)
        if status_box is not None:
            status_box.update(label=msg)

    info = render_viral_reel(
        source=source,
        clip_data=clip,
        output_path=out_file,
        framing_mode=cfg["framing_mode"],
        video_type=cfg["video_type"],
        caption_lang=cfg["caption_lang"],
        style_name=cfg["style_name"],
        transition_style=cfg["transition_style"],
        fast_stream_mode=cfg["fast_heatmap_mode"],
        show_captions=cfg["show_captions"],
        show_emojis=cfg["show_emojis"],
        show_hook_banner=cfg["show_hook_banner"],
        show_progress_bar=cfg["show_progress_bar"],
        smooth_outro=cfg["smooth_outro"],
        dynamic_zoom=cfg["dynamic_zoom"],
        color_punch=cfg["color_punch"],
        audio_polish=cfg["audio_polish"],
        outro_text=cfg["outro_text"],
        bg_music_path=cfg["bg_music_path"],
        direct_mp4=cfg.get("direct_mp4"),
        http_headers=cfg.get("http_headers"),
        video_title=cfg.get("video_title", ""),
        progress_cb=_pcb,
        engine_mode=cfg.get("engine_mode", "auto"),
    )
    if pbar is None:
        local_pbar.empty()

    # Sync exact snapped end & duration back to clip metadata so cards match actual playable length
    upd = info.get("updated_meta") or {}
    for k_m in ("hook_title", "reason", "social_caption"):
        if upd.get(k_m):
            clip[k_m] = upd[k_m]
    if info.get("snapped_end"):
        clip["end"] = float(info["snapped_end"])
    if info.get("snapped_duration_s"):
        clip["duration"] = float(info["snapped_duration_s"])

    st.session_state.rendered_reels[rank] = info
    return info


def _kickoff_next_background_clip(
    run_id: str,
    source: str,
    clips: List[Dict[str, Any]],
    shown_count: int,
    cfg: Dict[str, Any],
) -> None:
    if source and clips and shown_count < len(clips):
        pool.start_sequence(run_id, source, clips, start_idx=shown_count, cfg=cfg)


# =============================================================================
# SIDEBAR — CLEAN GLOBAL SETTINGS ONLY
# =============================================================================
with st.sidebar:
    st.markdown("### :material/movie_edit: ClipPulse settings")
    st.caption("B.Tech IT Project · GLBITM")

    style_list = [k for k in STYLE_PRESETS.keys() if k != "Opus Hormozi"]
    if "Pulse Hormozi" in style_list:
        style_list.remove("Pulse Hormozi")
        style_list.insert(0, "Pulse Hormozi")

    style_descriptions = {
        "Pulse Hormozi": "Montserrat ExtraBold · tilted high-contrast green/yellow",
        "Beast Mode": "Bangers Comic · bold yellow & orange pop",
        "Neon Cyber": "Anton Display · glowing cyan & pink",
        "Minimal Glass": "Poppins ExtraBold · subtle frosted dark pill",
        "Submagic Pill": "Montserrat ExtraBold · active yellow rounded badge",
        "Editorial Gold": "Playfair Display Italic · clean serif gold accent",
    }

    style_name = st.selectbox(
        "Caption preset",
        style_list,
        key="sb_caption_template_select",
        help="Typography and highlight animation style burned onto generated shorts.",
    )
    st.caption(style_descriptions.get(style_name, ""))

    dur_range = st.slider(
        "Target clip duration (seconds)",
        min_value=15,
        max_value=90,
        value=(30, 50),
        key="sb_dur_range",
    )
    min_dur, max_dur = dur_range

    max_clips = st.segmented_control(
        "Clips to generate",
        options=[1, 2, 3, 5],
        default=3,
        key="sb_num_clips",
    )
    if max_clips is None:
        max_clips = 3

    engine_map = {
        "Auto Hybrid (GPU + Cloud)": "auto",
        "Local GPU + ML (Fast Offline)": "local_gpu",
        "Cloud Fast API (Groq / Gemini)": "cloud",
    }
    engine_label = st.selectbox(
        "AI processing engine",
        list(engine_map.keys()),
        index=0,
        key="sb_engine_mode",
        help="Auto Hybrid combines local trained ML + Silero VAD + RTX GPU with Groq/Gemini fallback.",
    )
    engine_mode = engine_map[engine_label]

    effects_exp = st.expander("Clip effects & audio", expanded=False, icon=":material/tune:")
    with effects_exp:
        trans_map = {
            "Smooth cuts & subtle camera": "smooth_subtle",
            "Blur whip transition": "blur_whip",
            "Flash cut & zoom": "flash_zoom",
            "Cross-dissolve": "cross_dissolve",
            "Static camera (no zoom)": "still_static",
        }
        trans_label = st.selectbox("Camera motion", list(trans_map.keys()), index=0, key="sb_transition")
        transition_style = trans_map[trans_label]

        c_a, c_b = st.columns(2)
        with c_a:
            show_captions = st.checkbox("Captions", value=True, key="sb_captions")
            show_hook_banner = st.checkbox("Hook title card", value=True, key="sb_hook")
            smooth_outro = st.checkbox("Smooth ending", value=True, key="sb_outro")
            color_punch = st.checkbox("Color boost", value=True, key="sb_color")
        with c_b:
            show_emojis = st.checkbox("3D emojis", value=True, key="sb_emojis")
            show_progress_bar = st.checkbox("Progress bar", value=True, key="sb_progbar")
            dynamic_zoom = st.checkbox("Subtle zoom", value=(transition_style != "still_static"), key="sb_zoom")
            audio_polish = st.checkbox("Audio (-14 LUFS)", value=True, key="sb_audio")

        outro_text = st.text_input("Ending CTA label", value="WATCH FULL VIDEO", max_chars=24, key="sb_outro_txt")
        bg_music_file = st.file_uploader("Background music (MP3 / WAV)", type=["mp3", "wav"], key="sb_bgm")
        bg_music_path: Optional[str] = None
        if bg_music_file is not None:
            bg_save = Path("temp") / f"bgm_{bg_music_file.name}"
            if not bg_save.exists() or bg_save.stat().st_size != bg_music_file.size:
                bg_save.write_bytes(bg_music_file.getbuffer())
            bg_music_path = str(bg_save)

    groq_cur = os.environ.get("GROQ_API_KEY", "").strip()
    gemini_cur = os.environ.get("GEMINI_API_KEY", "").strip()
    is_groq_ready = groq_cur.startswith("gsk_") and len(groq_cur) > 20
    is_gemini_ready = len(gemini_cur) > 16
    cookies_cand = resolve_cookies_path()
    has_cookies = cookies_cand is not None and cookies_cand.exists() and is_valid_cookie_file(cookies_cand)

    with st.container(horizontal=True):
        st.badge("Groq OK" if is_groq_ready else "Groq needed", color="green" if is_groq_ready else "orange")
        if is_gemini_ready:
            st.badge("Gemini OK", color="green")
        st.badge("YT cookies" if has_cookies else "Direct YT", color="blue" if has_cookies else "gray")

    auth_exp = st.expander("API keys & YouTube cookies", expanded=False, icon=":material/key:")
    with auth_exp:
        entered_groq = st.text_input(
            "Groq API key",
            value=groq_cur,
            type="password",
            placeholder="gsk_...",
            help="Primary cloud Whisper-v3-Turbo & LLM key from console.groq.com.",
            key="groq_key_input",
        )
        if entered_groq.strip() and entered_groq.strip() != groq_cur:
            os.environ["GROQ_API_KEY"] = entered_groq.strip()
            st.rerun()

        entered_gemini = st.text_input(
            "Gemini API key (optional fallback)",
            value=gemini_cur,
            type="password",
            placeholder="AIza...",
            help="Optional Google AI Studio key used automatically as LLM fallback if Groq rate-limits.",
            key="gemini_key_input",
        )
        if entered_gemini.strip() and entered_gemini.strip() != gemini_cur:
            os.environ["GEMINI_API_KEY"] = entered_gemini.strip()
            st.rerun()

        uploaded_cookie = st.file_uploader("Upload cookies.txt (Netscape)", type=["txt"], key="cookie_uploader")
        if uploaded_cookie is not None:
            raw_text = uploaded_cookie.getvalue().decode("utf-8", errors="ignore")
            saved = save_and_sanitize_cookies(raw_text, Path("cookies.txt"))
            if saved:
                st.success("Cookies activated.")
            else:
                st.error("Invalid Netscape cookie file.")
            st.rerun()

        pasted_cookies = st.text_area("Or paste Netscape cookie text", placeholder="# Netscape HTTP Cookie File...", height=70, key="paste_cookie_box")
        with st.container(horizontal=True):
            if st.button("Save cookies", width="stretch", key="btn_apply_cookie"):
                saved = save_and_sanitize_cookies(pasted_cookies, Path("cookies.txt"))
                if saved:
                    st.success("Saved cookies.txt.")
                    st.rerun()
                else:
                    st.error("Could not parse cookie content.")
            if st.button("Test link", width="stretch", key="btn_test_yt"):
                ok, detail = test_youtube_access()
                if ok:
                    st.success(f"Connected: {detail[:32]}")
                else:
                    st.error(f"Blocked: {detail[:80]}")


# =============================================================================
# SCOPED VISUAL POLISH + COOL HERO HEADER BANNER
# =============================================================================
st.html(
    """
    <style>
      .st-key-studio_input_card {
        background: #FFFFFF;
        border-radius: 18px !important;
        border: 1px solid #D8E6FB !important;
        box-shadow: 0 14px 36px -16px rgba(37, 99, 235, 0.16);
      }
      .st-key-btn_yt button,
      .st-key-btn_demo_sample button,
      .st-key-btn_upload button {
        background: linear-gradient(135deg, #2563EB 0%, #0EA5E9 100%) !important;
        border: none !important;
        color: #FFFFFF !important;
        font-weight: 600 !important;
        box-shadow: 0 8px 20px -6px rgba(37, 99, 235, 0.45) !important;
        transition: transform 0.16s ease, box-shadow 0.16s ease !important;
      }
      .st-key-btn_yt button:hover,
      .st-key-btn_demo_sample button:hover,
      .st-key-btn_upload button:hover {
        transform: translateY(-1px) !important;
        box-shadow: 0 12px 24px -6px rgba(14, 165, 233, 0.55) !important;
      }
      .cp-hero {
        background: linear-gradient(135deg, #FFFFFF 0%, #EFF6FF 45%, #ECFEFF 100%);
        border: 1px solid #CBE0FD;
        border-radius: 18px;
        padding: 18px 24px;
        margin-bottom: 14px;
        box-shadow: 0 12px 32px -16px rgba(37, 99, 235, 0.18);
        display: flex;
        flex-wrap: wrap;
        justify-content: space-between;
        align-items: center;
        gap: 14px;
      }
      .cp-hero-eyebrow {
        display: inline-block;
        font-size: 11px;
        font-weight: 700;
        letter-spacing: 0.08em;
        color: #0284C7;
        background: #E0F2FE;
        border: 1px solid #BAE6FD;
        padding: 3px 10px;
        border-radius: 999px;
        margin-bottom: 6px;
      }
      .cp-hero-title {
        margin: 0;
        font-size: 30px;
        font-weight: 800;
        line-height: 1.15;
        color: #0F172A;
      }
      .cp-hero-accent {
        background: linear-gradient(135deg, #2563EB 0%, #06B6D4 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
      }
      .cp-hero-sub {
        margin: 5px 0 0 0;
        font-size: 13.5px;
        color: #475569;
      }
      .cp-pills {
        display: flex;
        flex-wrap: wrap;
        gap: 8px;
        align-items: center;
      }
      .cp-pill {
        font-size: 12px;
        font-weight: 600;
        padding: 6px 12px;
        border-radius: 999px;
        border: 1px solid transparent;
        white-space: nowrap;
      }
      .cp-pill-green { background: #ECFDF5; color: #047857; border-color: #A7F3D0; }
      .cp-pill-blue  { background: #EFF6FF; color: #1D4ED8; border-color: #BFDBFE; }
      .cp-pill-cyan  { background: #ECFEFF; color: #0E7490; border-color: #A5F3FC; }
      .cp-mini-stage {
        border-radius: 12px;
        padding: 14px 12px;
        text-align: center;
        margin-bottom: 10px;
        font-weight: 800;
        letter-spacing: 0.02em;
      }
    </style>
    """
)

gpu_pill_cls = "cp-pill cp-pill-green" if nvenc_ok else "cp-pill cp-pill-blue"
gpu_pill_txt = "⚡ NVIDIA NVENC GPU Ready" if nvenc_ok else "☁️ Cloud x264 Encoder"
ml_pill_txt = "🧠 LightGBM + Silero VAD" if hybrid_hw.get("ml_ranker_ok") else "🧠 Hybrid AI Ranker"
asr_pill_txt = "🎙️ Groq + Whisper Ready" if (is_groq_ready or is_gemini_ready) else "🎙️ Local Whisper Ready"

st.html(
    f"""
    <div class="cp-hero">
      <div>
        <span class="cp-hero-eyebrow">HYBRID AI SHORT-FORM STUDIO · B.TECH IT (GLBITM)</span>
        <h1 class="cp-hero-title"><span class="cp-hero-accent">ClipPulse</span> Studio</h1>
        <p class="cp-hero-sub">Turn long YouTube videos, podcasts, lectures &amp; streams into synced 9:16 viral shorts with smart climax endings.</p>
      </div>
      <div class="cp-pills">
        <span class="{gpu_pill_cls}">{gpu_pill_txt}</span>
        <span class="cp-pill cp-pill-blue">{ml_pill_txt}</span>
        <span class="cp-pill cp-pill-cyan">{asr_pill_txt}</span>
      </div>
    </div>
    """
)

tab_studio, tab_styles, tab_overview = st.tabs(
    [
        ":material/bolt: Generate clips",
        ":material/subtitles: Caption styles",
        ":material/school: Project overview",
    ],
    on_change="rerun",
)


# =============================================================================
# TAB 1: GENERATE CLIPS (CORE WORKSPACE)
# =============================================================================
if tab_studio.open:
    with tab_studio:
        source_to_run: Optional[str] = None
        trigger_analysis = False

        with st.container(border=True, key="studio_input_card"):
            src_mode = st.segmented_control(
                "Choose video source",
                options=["YouTube link", "Upload local file", "Built-in demo"],
                default="YouTube link",
                key="main_source_mode",
            )
            if src_mode is None:
                src_mode = "YouTube link"

            if src_mode == "YouTube link":
                c_url, c_off, c_btn = st.columns([3.2, 1.5, 1.3], vertical_alignment="bottom")
                with c_url:
                    yt_url = st.text_input(
                        "YouTube video, movie, or livestream URL",
                        placeholder="https://www.youtube.com/watch?v=... or ?t=...",
                        key="yt_url_input",
                        on_change=_clear_previous_clips,
                    )
                with c_off:
                    stream_offset_str = st.text_input(
                        "Start time (optional)",
                        placeholder="00:00:00 or 1h30m",
                        key="stream_offset_input",
                        help="Skip stream/movie intros by starting from a specific timestamp.",
                    )
                with c_btn:
                    if st.button("Generate shorts", type="primary", icon=":material/bolt:", width="stretch", key="btn_yt"):
                        if not yt_url.strip().startswith(("http://", "https://")):
                            _clear_previous_clips()
                            st.error("Enter a valid YouTube link starting with https://", icon=":material/error:")
                        else:
                            source_to_run = yt_url.strip()
                            trigger_analysis = True

            elif src_mode == "Upload local file":
                c_up, c_go = st.columns([3.6, 1.4], vertical_alignment="bottom")
                with c_up:
                    uploaded_vid = st.file_uploader(
                        "Upload MP4, MKV, or MOV file",
                        type=["mp4", "mkv", "mov"],
                        on_change=_clear_previous_clips,
                        key="local_vid_uploader",
                    )
                with c_go:
                    if st.button(
                        "Process upload",
                        type="primary",
                        icon=":material/play_arrow:",
                        width="stretch",
                        disabled=(uploaded_vid is None),
                        key="btn_upload",
                    ):
                        if uploaded_vid is not None:
                            Path("temp").mkdir(parents=True, exist_ok=True)
                            save_path = Path("temp") / f"upload_{uploaded_vid.name}"
                            if not save_path.exists() or save_path.stat().st_size != uploaded_vid.size:
                                save_path.write_bytes(uploaded_vid.getbuffer())
                            source_to_run = str(save_path.resolve())
                            trigger_analysis = True

            else:
                sample_path = Path("assets/sample.mp4")
                sample_exists = sample_path.exists() and sample_path.stat().st_size > 100_000
                c_demo_info, c_demo_btn = st.columns([3.6, 1.4], vertical_alignment="center")
                with c_demo_info:
                    if sample_exists:
                        st.markdown(
                            "**Built-in test sample ready** (`assets/sample.mp4` · 75s 720p). "
                            "Great for offline viva demos without waiting on YouTube networks."
                        )
                    else:
                        st.warning("No built-in sample file found in `assets/sample.mp4`.")
                with c_demo_btn:
                    if st.button(
                        "Run demo sample",
                        type="primary",
                        icon=":material/smart_display:",
                        width="stretch",
                        disabled=not sample_exists,
                        key="btn_demo_sample",
                    ):
                        source_to_run = str(sample_path.resolve())
                        trigger_analysis = True

            # Single unambiguous configuration row (no duplicate sidebar layout override)
            col_layout, col_goal, col_lang = st.columns(3)
            video_type_map = {
                "Gameplay split (Top facecam + screen)": ("gaming", "gameplay_split"),
                "Blur fill (Keep full 16:9 frame sharp)": ("full_video", "blurred_fill"),
                "Uncropped studio (Full screen + bars)": ("full_video", "full_uncropped"),
                "Auto speaker tracking (9:16 crop)": ("informational", "full_fill"),
                "Screen + corner cam split": ("gaming", "streamer_split"),
                "Podcast split (2 speakers top/bottom)": ("podcast", "podcast_auto"),
            }
            clip_goal_map = {
                "Best hook & complete story": "viral_hook",
                "High-energy / funny reactions": "funny_hype",
                "Key educational explanation": "educational",
                "Motivational takeaway": "motivational",
            }
            caption_lang_map = {
                "Hinglish (Hindi + English)": "hinglish",
                "English (auto-translated)": "english",
                "Original spoken script": "native",
            }

            with col_layout:
                chosen_vtype_label = st.selectbox(
                    "Video layout mode",
                    list(video_type_map.keys()),
                    index=0,
                    key="main_layout_mode",
                )
                video_type, framing_mode = video_type_map[chosen_vtype_label]
            with col_goal:
                chosen_goal_label = st.selectbox(
                    "Highlight focus",
                    list(clip_goal_map.keys()),
                    index=0,
                    key="main_highlight_goal",
                )
                clip_goal = clip_goal_map[chosen_goal_label]
            with col_lang:
                chosen_lang_label = st.selectbox(
                    "Subtitle language",
                    list(caption_lang_map.keys()),
                    index=0,
                    key="main_caption_lang",
                )
                caption_lang = caption_lang_map[chosen_lang_label]

            fast_heatmap_mode = st.toggle(
                "Fast replay heatmap mode (jump directly to YouTube's most-replayed spikes — recommended for long movies & streams)",
                value=True,
                key="main_fast_heatmap",
            )

        render_cfg = {
            "framing_mode": framing_mode,
            "video_type": video_type,
            "caption_lang": caption_lang,
            "style_name": style_name,
            "transition_style": transition_style,
            "fast_heatmap_mode": fast_heatmap_mode,
            "show_captions": show_captions,
            "show_emojis": show_emojis,
            "show_hook_banner": show_hook_banner,
            "show_progress_bar": show_progress_bar,
            "smooth_outro": smooth_outro,
            "dynamic_zoom": dynamic_zoom,
            "color_punch": color_punch,
            "audio_polish": audio_polish,
            "outro_text": outro_text.strip() or "WATCH FULL VIDEO",
            "bg_music_path": bg_music_path,
            "engine_mode": engine_mode,
        }

        # Execute full Phase 1 + Phase 2 with live updating progress & real elapsed clock
        if trigger_analysis and source_to_run:
            _cleanup_old_outputs(max_age_hours=2.0)
            _clear_previous_clips()
            start_ts = time.time()

            status_box = st.status("Starting ClipPulse pipeline...", expanded=True)
            prog_bar = st.progress(0.02, text="Initializing (0.0s elapsed)")

            with status_box:
                raw_offset = st.session_state.get("stream_offset_input", "")
                active_offset = _parse_time_str_to_seconds(raw_offset) if raw_offset else _parse_time_str_to_seconds(source_to_run)
                cache_file = _cache_path_for(
                    source_to_run,
                    video_type,
                    clip_goal,
                    fast_heatmap_mode,
                    min_dur,
                    max_dur,
                    int(max_clips),
                    start_offset=active_offset,
                    engine_mode=engine_mode,
                )
                loaded_from_cache = False
                if cache_file.exists() and (time.time() - cache_file.stat().st_mtime) < 3600:
                    try:
                        cached = json.loads(cache_file.read_text(encoding="utf-8"))
                        if isinstance(cached, dict) and cached.get("clips"):
                            cached["timings"] = {**(cached.get("timings") or {}), "phase1_total_s": round(time.time() - start_ts, 2)}
                            st.session_state.analysis = cached
                            st.session_state.active_source = source_to_run
                            loaded_from_cache = True
                            st.write("Loaded cached highlight analysis.")
                            prog_bar.progress(0.32, text=f"Analysis ready from cache ({time.time() - start_ts:.1f}s elapsed)")
                    except Exception:
                        loaded_from_cache = False

                if not loaded_from_cache:
                    def _p1_status(msg: str) -> None:
                        st.write(msg)

                    def _p1_prog(frac: float, msg: str) -> None:
                        elapsed = time.time() - start_ts
                        mapped = max(0.03, min(0.34, 0.03 + 0.31 * frac))
                        prog_bar.progress(mapped, text=f"Step 1/4: {msg} ({elapsed:.1f}s elapsed)")
                        status_box.update(label=f"Analyzing video... ({elapsed:.1f}s elapsed)")

                    try:
                        result = analyze_video(
                            source=source_to_run,
                            video_type=video_type,
                            clip_goal=clip_goal,
                            fast_heatmap_mode=fast_heatmap_mode,
                            num_clips=int(max_clips),
                            min_dur=min_dur,
                            max_dur=max_dur,
                            status_cb=_p1_status,
                            progress_cb=_p1_prog,
                            start_offset=active_offset,
                            engine_mode=engine_mode,
                        )
                        result = _ensure_fallback_clips(result, source_to_run, min_dur, max_dur, num_clips=int(max_clips))
                        st.session_state.analysis = result
                        st.session_state.active_source = source_to_run
                        if result.get("clips"):
                            try:
                                cache_file.write_text(json.dumps(result), encoding="utf-8")
                            except Exception:
                                pass
                    except Exception as exc:
                        err_lower = str(exc).lower()
                        is_yt_bot_err = any(
                            tok in err_lower
                            for tok in (
                                "sign in to confirm",
                                "confirm you're not a bot",
                                "http error 429",
                                "403",
                                "forbidden",
                                "error code: 152",
                                "requested format is not available",
                                "video is unavailable",
                                "unable to download api page",
                            )
                        )
                        is_local = not str(source_to_run).startswith(("http://", "https://"))
                        is_ai_or_offline_err = is_local or any(
                            tok in err_lower
                            for tok in (
                                "groq",
                                "connection",
                                "timeout",
                                "json_validate_failed",
                                "highlight scoring",
                                "rate_limit",
                                "api key",
                                "getaddrinfo",
                            )
                        )
                        if is_yt_bot_err and not is_local:
                            status_box.update(label="YouTube verification needed", state="error")
                            st.error(
                                "YouTube blocked automated access on this IP. Open **API key & YouTube cookies** in the sidebar to upload `cookies.txt`.",
                                title="YouTube authentication required",
                                icon=":material/lock:",
                            )
                        elif is_ai_or_offline_err and is_local:
                            st.write("Groq API unavailable offline — using local FFmpeg RMS audio peak finder...")
                            prog_bar.progress(0.25, text=f"Offline RMS audio scan ({time.time() - start_ts:.1f}s elapsed)")
                            energy_curve, probed_dur = _fast_audio_energy_curve(source_to_run)
                            fallback_res = {
                                "audio_info": {
                                    "source": source_to_run,
                                    "title": Path(source_to_run).stem,
                                    "duration": probed_dur,
                                },
                                "energy_curve": energy_curve,
                                "clips": [],
                                "discovery_mode": "Offline Audio RMS Peak Finder",
                                "timings": {"phase1_total_s": round(time.time() - start_ts, 2)},
                            }
                            result = _ensure_fallback_clips(
                                fallback_res,
                                source_to_run,
                                min_dur,
                                max_dur,
                                num_clips=int(max_clips),
                                skip_llm_title=True,
                            )
                            st.session_state.analysis = result
                            st.session_state.active_source = source_to_run
                        else:
                            status_box.update(label="Could not process video", state="error")
                            st.error(f"Processing failed: {exc}", title="Video error", icon=":material/error:")

                # Phase 2: Render Clip #1 cleanly
                if st.session_state.analysis and st.session_state.analysis.get("clips"):
                    a_info = st.session_state.analysis["audio_info"]
                    render_cfg["direct_mp4"] = a_info.get("direct_mp4")
                    render_cfg["http_headers"] = a_info.get("http_headers")
                    render_cfg["video_title"] = a_info.get("title", "")

                    try:
                        info = _render_clip_with_live_timing(
                            st.session_state.active_source,
                            st.session_state.analysis["clips"][0],
                            render_cfg,
                            pbar=prog_bar,
                            status_box=status_box,
                            overall_start_ts=start_ts,
                        )
                        total_elapsed = round(time.time() - start_ts, 2)
                        p1_t = st.session_state.analysis.get("timings") or {}
                        p2_t = info.get("timings") or {}
                        p2_sync_cv = float(
                            p2_t.get(
                                "parallel_sync_cv_s",
                                max(float(p2_t.get("word_sync_s", 0.0)), float(p2_t.get("face_track_s", 0.0))),
                            )
                        )
                        st.session_state.generation_timings = {
                            "total_s": total_elapsed,
                            "analysis_s": round(float(p1_t.get("phase1_total_s", 0.0)), 2),
                            "slice_s": round(p2_sync_cv, 2),
                            "render_s": round(
                                float(p2_t.get("clip_fetch_s", 0.0))
                                + float(p2_t.get("overlay_prep_s", 0.0))
                                + float(p2_t.get("render_s", 0.0)),
                                2,
                            ),
                            "encoder": info.get("encoder", ""),
                            "discovery": st.session_state.analysis.get("discovery_mode", "AI Pipeline"),
                        }
                        prog_bar.progress(1.0, text=f"Done! First clip ready in {total_elapsed:.1f}s")
                        status_box.update(label=f"First clip generated in {total_elapsed:.1f}s", state="complete", expanded=False)
                        _kickoff_next_background_clip(
                            st.session_state.run_id,
                            st.session_state.active_source,
                            st.session_state.analysis["clips"],
                            shown_count=1,
                            cfg=render_cfg,
                        )
                    except Exception as exc:
                        status_box.update(label="Clip rendering failed", state="error")
                        st.error(f"Render error: {exc}", title="Rendering error", icon=":material/error:")

        # Results Workspace (or engaging cool quick-start guide when empty)
        analysis = st.session_state.analysis
        active_source = st.session_state.active_source

        if not (analysis and analysis.get("clips")):
            st.space("small")
            st.markdown("##### :material/auto_awesome: How ClipPulse creates viral shorts")
            with st.grid(3, gap="medium"):
                intro_steps = [
                    (
                        ":material/link: 1. Paste link or try demo",
                        "#EFF6FF",
                        "#2563EB",
                        "Drop any YouTube video, podcast, lecture, or livestream link (with optional Start time), upload an MP4/MKV file, or click Built-in demo above.",
                    ),
                    (
                        ":material/psychology: 2. Hybrid AI finds the climax",
                        "#ECFEFF",
                        "#0891B2",
                        "Silero VAD + our trained LightGBM ranker + Story AI select complete self-contained moments ending cleanly on punchlines and verdicts.",
                    ),
                    (
                        ":material/rocket_launch: 3. GPU renders & queues clips",
                        "#F5F3FF",
                        "#4F46E5",
                        "Tracks active speakers across 6 vertical layouts, burns synced Hinglish/English captions with 3D emojis, and pre-renders Clip #2 & #3 silently.",
                    ),
                ]
                for step_title, tint_bg, tint_fg, step_desc in intro_steps:
                    with st.container(border=True, height="stretch"):
                        st.markdown(f"**{step_title}**")
                        st.caption(step_desc)

            st.space("small")
            st.markdown("##### :material/dashboard_customize: Smart layouts & creator tools included")
            with st.grid(3, gap="medium"):
                showcase_items = [
                    ("Auto speaker crop (9:16)", "blue", ":material/center_focus_strong:", "Tracks speakers via MediaPipe BlazeFace + lip motion so subjects stay centered."),
                    ("Gameplay & webcam split", "violet", ":material/splitscreen:", "Auto-locates corner facecams above full-screen gameplay or coding demos."),
                    ("Zero-lag climax endings", "green", ":material/cut:", "VAD-chunked Whisper + semantic end-snapping finishes full sentences cleanly."),
                    ("Instant heatmap replay", "orange", ":material/whatshot:", "Toggle Fast replay heatmap mode to jump straight to peak rewatched moments."),
                    ("Synced English & Hinglish", "blue", ":material/closed_caption:", "Parallel batch translation preserves exact lip sync with zero raw Hindi tail leaks."),
                    ("AI covers & social tags", "violet", ":material/photo_library:", "Export 9:16 & 16:9 thumbnails plus YouTube, Instagram, TikTok & LinkedIn copy."),
                ]
                for sc_title, sc_col, sc_ico, sc_desc in showcase_items:
                    with st.container(border=True, height="stretch"):
                        st.badge(sc_title, icon=sc_ico, color=sc_col)
                        st.caption(sc_desc)

        if analysis and analysis.get("clips"):
            clips = analysis["clips"]
            audio_info = analysis["audio_info"]
            shown_count = min(st.session_state.shown_count, len(clips))

            render_cfg["direct_mp4"] = audio_info.get("direct_mp4")
            render_cfg["http_headers"] = audio_info.get("http_headers")
            render_cfg["video_title"] = audio_info.get("title", "")
            _kickoff_next_background_clip(st.session_state.run_id, active_source, clips, shown_count, render_cfg)

            t_summary = st.session_state.generation_timings
            if t_summary:
                m_cols = st.columns(4)
                m_cols[0].metric("Total first clip time", f"{t_summary['total_s']}s", border=True, height="stretch")
                m_cols[1].metric("Highlight & VAD scan", f"{t_summary['analysis_s']}s", border=True, height="stretch")
                m_cols[2].metric("Parallel speech & CV", f"{t_summary['slice_s']}s", border=True, height="stretch")
                m_cols[3].metric("Slice & 9:16 render", f"{t_summary['render_s']}s", border=True, height="stretch")
                st.caption(f":material/bolt: Engine: {t_summary['encoder']} · :material/psychology: Discovery: {t_summary['discovery']}")

            st.subheader(f"Generated clips ({shown_count} of {len(clips)})", icon=":material/video_library:")

            if analysis.get("energy_curve"):
                curve_exp = st.expander(
                    "Audience engagement curve & chosen highlights",
                    expanded=False,
                    on_change="rerun",
                    icon=":material/analytics:",
                    key=f"curve_exp_{st.session_state.run_id}",
                )
                if curve_exp.open:
                    with curve_exp:
                        st.plotly_chart(
                            _build_timeline_chart(analysis["energy_curve"], clips, shown_count),
                            width="stretch",
                            alt="Audience engagement curve with highlighted clip intervals",
                        )

            for clip in clips[:shown_count]:
                rank = clip["rank"]
                run_id_cur = st.session_state.run_id
                rendered = st.session_state.rendered_reels.get(rank)
                bg_job = None
                if not rendered:
                    bg_key = pool.make_key(run_id_cur, active_source, clip, render_cfg)
                    bg_job = pool.get_job(bg_key)
                    if bg_job and bg_job.get("status") == "done" and bg_job.get("result"):
                        rendered = bg_job["result"]
                        st.session_state.rendered_reels[rank] = rendered
                        if bg_job.get("words"):
                            clip["words"] = bg_job["words"]
                        upd_bg = bg_job.get("updated_meta") or {}
                        for k_m in ("hook_title", "reason", "social_caption"):
                            if upd_bg.get(k_m):
                                clip[k_m] = upd_bg[k_m]
                        if rendered.get("snapped_end"):
                            clip["end"] = float(rendered["snapped_end"])
                        if rendered.get("snapped_duration_s"):
                            clip["duration"] = float(rendered["snapped_duration_s"])

                words = clip.get("words", [])
                with st.container(border=True):
                    left_col, right_col = st.columns([1.3, 1.0], gap="large")

                    with left_col:
                        with st.container(horizontal=True, vertical_alignment="center"):
                            st.markdown(f"### Clip #{rank}")
                            st.badge(f"{_fmt_ts(clip['start'])} – {_fmt_ts(clip['end'])} ({int(round(clip['duration']))}s)", color="blue")
                            st.badge(f"Score: {clip.get('virality_score', 90)}/100", icon=":material/trending_up:", color="green")
                            if clip.get("vad_speech_pct") is not None:
                                st.badge(f"VAD speech: {clip['vad_speech_pct']}%", color="violet")

                        sc1, sc2, sc3, sc4 = st.columns(4)
                        sc1.metric("Hook", f"{int(round(clip.get('hook_score', 90)))}%", border=True)
                        sc2.metric("Story flow", f"{int(round(clip.get('coherence_score', 90)))}%", border=True)
                        sc3.metric("Audio peak", f"{int(round(clip.get('audio_energy_score', 88)))}%", border=True)
                        sc4.metric("LightGBM ML", f"{int(round(clip.get('ml_score', clip.get('virality_score', 86))))}%", border=True)

                        edited_title = st.text_input(
                            "Opening card headline",
                            value=clip["hook_title"],
                            key=f"title_edit_{run_id_cur}_{rank}",
                        )
                        clip["hook_title"] = edited_title

                        if clip.get("reason"):
                            st.caption(clip["reason"])

                        if clip.get("social_caption"):
                            st.caption("Suggested post caption:")
                            st.code(clip["social_caption"], language=None)

                        tr_exp = st.expander(
                            "Spoken transcript",
                            expanded=False,
                            on_change="rerun",
                            icon=":material/subtitles:",
                            key=f"tr_exp_{run_id_cur}_{rank}",
                        )
                        if tr_exp.open:
                            with tr_exp:
                                preview_txt = " ".join(w["word"] for w in words)
                                st.write(preview_txt or "Transcript words will appear after rendering completes.")

                        if st.button(
                            "Apply changes & re-render",
                            icon=":material/refresh:",
                            width="stretch",
                            key=f"rerender_btn_{run_id_cur}_{rank}",
                        ):
                            try:
                                _render_clip_with_live_timing(active_source, clip, render_cfg)
                                st.rerun()
                            except Exception as exc:
                                st.error(f"Could not re-render clip: {exc}")

                    with right_col:
                        if rendered and Path(rendered["output_path"]).exists():
                            video_bytes = Path(rendered["output_path"]).read_bytes()
                            st.video(video_bytes)

                            dl_c1, dl_c2 = st.columns(2)
                            slug = re.sub(r"[^A-Za-z0-9_-]", "", clip["hook_title"][:20].replace(" ", "_")) or f"clip_{rank}"
                            with dl_c1:
                                st.download_button(
                                    label="Download MP4",
                                    data=video_bytes,
                                    file_name=f"ClipPulse_{rank}_{slug}.mp4",
                                    mime="video/mp4",
                                    icon=":material/download:",
                                    width="stretch",
                                    type="primary",
                                    key=f"dl_btn_{run_id_cur}_{rank}",
                                )
                            with dl_c2:
                                st.download_button(
                                    label="Export .SRT",
                                    data=_words_to_srt(words),
                                    file_name=f"ClipPulse_{rank}.srt",
                                    mime="text/plain",
                                    icon=":material/closed_caption:",
                                    width="stretch",
                                    key=f"srt_btn_{run_id_cur}_{rank}",
                                )
                        elif bg_job and bg_job.get("status") == "error":
                            st.error(f"Background render failed: {bg_job.get('error')}", icon=":material/error:")
                        else:
                            @st.fragment(run_every=1.5)
                            def _wait_bg_clip(r_rank: int = rank, j_key: str = pool.make_key(run_id_cur, active_source, clip, render_cfg)) -> None:
                                st_now = pool.get_job(j_key)
                                if st_now and st_now.get("status") == "done" and st_now.get("result"):
                                    st.rerun(scope="app")
                                elif st_now and st_now.get("status") == "error":
                                    st.rerun(scope="app")
                                else:
                                    st.info(
                                        f"Finishing Clip #{r_rank} in the background — video will appear automatically when ready...",
                                        icon=":material/schedule:",
                                    )

                            _wait_bg_clip()

                    # On-demand Creator Toolkit (executes ONLY when expanded)
                    tk_exp = st.expander(
                        "Thumbnail maker & social captions",
                        expanded=False,
                        on_change="rerun",
                        icon=":material/design_services:",
                        key=f"tk_exp_{run_id_cur}_{rank}",
                    )
                    if tk_exp.open:
                        with tk_exp:
                            tk_thumb, tk_copy = st.tabs(
                                ["Thumbnail generator", "Social titles & hashtags"],
                                on_change="rerun",
                                key=f"tk_tabs_{run_id_cur}_{rank}",
                            )

                            if tk_thumb.open:
                                with tk_thumb:
                                    tc1, tc2 = st.columns(2)
                                    with tc1:
                                        th_style = st.selectbox(
                                            "Thumbnail style",
                                            [
                                                "Hormozi Impact (Yellow/Green Pop)",
                                                "Neon Cyber (Cyan/Pink Glow)",
                                                "Beast Mode (Comic Yellow/Red)",
                                                "Clean Editorial (Luxury Glow)",
                                                "Cinematic Drama (High-Contrast Red)",
                                            ],
                                            key=f"th_style_{run_id_cur}_{rank}",
                                        )
                                        th_headline = st.text_input("Cover headline", value=clip["hook_title"][:45], key=f"th_head_{run_id_cur}_{rank}")
                                    with tc2:
                                        th_ratio = st.segmented_control(
                                            "Aspect ratio",
                                            ["9:16 Vertical", "16:9 Landscape"],
                                            default="9:16 Vertical",
                                            key=f"th_ratio_{run_id_cur}_{rank}",
                                        )
                                        if th_ratio is None:
                                            th_ratio = "9:16 Vertical"
                                        th_badge = st.text_input("Top badge", value="MUST WATCH 🔥", key=f"th_badge_{run_id_cur}_{rank}")

                                    clip_dur = max(2.0, float(clip["end"] - clip["start"]))
                                    ts_options = get_recommended_frame_timestamps(clip_dur)
                                    ts_labels = [opt[0] for opt in ts_options]
                                    chosen_ts_label = st.selectbox("Source frame moment", ts_labels, index=min(1, len(ts_labels) - 1), key=f"th_ts_sel_{run_id_cur}_{rank}")
                                    chosen_ts = next(opt[1] for opt in ts_options if opt[0] == chosen_ts_label)

                                    th_state_key = f"thumb_{run_id_cur}_{rank}"
                                    rendered_out = rendered["output_path"] if (rendered and Path(rendered["output_path"]).exists()) else None
                                    can_extract_local = bool(active_source and not str(active_source).startswith(("http://", "https://")) and Path(active_source).exists())

                                    if st.button("Generate cover thumbnail", key=f"btn_gen_th_{run_id_cur}_{rank}", type="primary", width="stretch"):
                                        style_key_map = {
                                            "Hormozi Impact (Yellow/Green Pop)": "hormozi",
                                            "Neon Cyber (Cyan/Pink Glow)": "neon",
                                            "Beast Mode (Comic Yellow/Red)": "beast",
                                            "Clean Editorial (Luxury Glow)": "luxury",
                                            "Cinematic Drama (High-Contrast Red)": "drama",
                                        }
                                        ratio_key = "9:16" if "9:16" in th_ratio else "16:9"
                                        frame_img = None
                                        if rendered_out:
                                            frame_img = extract_thumbnail_frame(rendered_out, chosen_ts)
                                        elif can_extract_local:
                                            frame_img = extract_thumbnail_frame(active_source, float(clip["start"]) + chosen_ts)

                                        if frame_img is not None:
                                            th_result = generate_viral_thumbnail(
                                                base_image=frame_img,
                                                headline=th_headline,
                                                style_preset=style_key_map.get(th_style, "hormozi"),
                                                aspect_ratio=ratio_key,
                                                badge_label=th_badge,
                                                position="bottom",
                                            )
                                            buf = io.BytesIO()
                                            th_result.save(buf, format="JPEG", quality=95)
                                            st.session_state[th_state_key] = buf.getvalue()
                                        else:
                                            st.warning("Render the clip first or use a local video file to extract a cover frame.")

                                    if th_state_key in st.session_state and st.session_state[th_state_key]:
                                        th_bytes = st.session_state[th_state_key]
                                        st.image(th_bytes, caption=f"Cover thumbnail ({th_ratio})", alt=f"Generated {th_ratio} cover thumbnail for Clip #{rank}", width=320)
                                        slug = re.sub(r"[^A-Za-z0-9_-]", "", clip["hook_title"][:20].replace(" ", "_")) or f"clip_{rank}"
                                        st.download_button(
                                            label="Download JPG cover",
                                            data=th_bytes,
                                            file_name=f"ClipPulse_Thumb_r{rank}_{slug}.jpg",
                                            mime="image/jpeg",
                                            width="stretch",
                                            key=f"dl_th_{run_id_cur}_{rank}",
                                        )

                            if tk_copy.open:
                                with tk_copy:
                                    cap_state_key = f"caps_{run_id_cur}_{rank}"
                                    if st.button("Generate titles & hashtags", key=f"btn_regen_caps_{run_id_cur}_{rank}", type="primary", width="stretch") or (cap_state_key not in st.session_state):
                                        with st.spinner("Drafting platform titles and hashtags..."):
                                            clip_transcript = " ".join(str(w.get("word", "")).strip() for w in words)
                                            video_title_val = (
                                                (st.session_state.analysis.get("audio_info", {}).get("title", "") or st.session_state.analysis.get("title", ""))
                                                if st.session_state.analysis
                                                else ""
                                            ) or clip["hook_title"]
                                            st.session_state[cap_state_key] = generate_social_suite(
                                                transcript_text=clip_transcript,
                                                hook_title=clip["hook_title"],
                                                video_title=video_title_val,
                                            )

                                    if cap_state_key in st.session_state:
                                        cdata = st.session_state[cap_state_key]
                                        st.caption(f"Source: {cdata.get('source', 'ClipPulse Engine')}")
                                        p_yt, p_ig, p_tt, p_li = st.tabs(
                                            ["YouTube Shorts", "Instagram Reels", "TikTok", "LinkedIn"],
                                            key=f"soc_tabs_{run_id_cur}_{rank}",
                                        )
                                        with p_yt:
                                            yt = cdata.get("youtube", {})
                                            st.code(yt.get("title", ""), language=None)
                                            st.text_area("YouTube description", yt.get("description", ""), height=110, key=f"yt_desc_{run_id_cur}_{rank}")
                                            st.code(yt.get("tags", ""), language=None)
                                        with p_ig:
                                            ig = cdata.get("instagram", {})
                                            st.code(ig.get("hook", ""), language=None)
                                            st.text_area("Instagram caption", ig.get("caption", ""), height=130, key=f"ig_cap_{run_id_cur}_{rank}")
                                        with p_tt:
                                            tt = cdata.get("tiktok", {})
                                            st.text_area("TikTok caption", tt.get("caption", ""), height=100, key=f"tt_cap_{run_id_cur}_{rank}")
                                        with p_li:
                                            li = cdata.get("linkedin", {})
                                            st.text_area("LinkedIn post", li.get("post", ""), height=130, key=f"li_post_{run_id_cur}_{rank}")

            if shown_count < len(clips):
                next_clip = clips[shown_count]
                next_key = pool.make_key(st.session_state.run_id, active_source, next_clip, render_cfg)
                next_btn_key = f"reveal_next_{st.session_state.run_id}_{shown_count}"

                @st.fragment(run_every=1.8)
                def _render_next_clip_bar(
                    n_clip: Dict[str, Any] = next_clip,
                    n_key: str = next_key,
                    btn_key: str = next_btn_key,
                    n_num: int = shown_count + 1,
                ) -> None:
                    bg_job = pool.get_job(n_key)
                    is_ready = bool(bg_job and bg_job.get("status") == "done")
                    has_err = bool(bg_job and bg_job.get("status") == "error")
                    with st.container(border=True):
                        nc1, nc2 = st.columns([3.0, 1.3], vertical_alignment="center")
                        with nc1:
                            st.markdown(f"**Clip #{n_num} queued silently:** {n_clip['hook_title']} ({_fmt_ts(n_clip['start'])} – {_fmt_ts(n_clip['end'])})")
                            if is_ready:
                                st.badge("Ready in background — loads instantly", color="green", icon=":material/check_circle:")
                            elif has_err:
                                st.caption(f"Background status: {bg_job.get('error')}")
                            else:
                                st.caption("Rendering silently in background while you review above...")
                        with nc2:
                            if st.button(
                                "Next clip",
                                type="primary" if is_ready else "secondary",
                                icon=":material/skip_next:",
                                width="stretch",
                                key=btn_key,
                            ):
                                st.session_state.shown_count += 1
                                st.rerun()

                _render_next_clip_bar()


# =============================================================================
# TAB 2: CAPTION STYLES GALLERY
# =============================================================================
if tab_styles.open:
    with tab_styles:
        st.subheader("Kinetic subtitle presets", icon=":material/subtitles:")
        st.caption("Choose any preset below or from the sidebar. Fonts are automatically embedded when rendering.")

        cards_info = [
            (
                "Pulse Hormozi",
                "Montserrat ExtraBold",
                "High-contrast green and yellow active word cycling with slight energetic tilt.",
                "green",
                "linear-gradient(135deg,#0F172A,#1E293B)",
                "<span style='color:#FFFFFF;'>WATCH </span><span style='color:#39FF14;'>THIS </span><span style='color:#FFE600;'>NOW!</span>",
            ),
            (
                "Beast Mode",
                "Bangers Comic",
                "Bold comic-book uppercase typography paired with punchy yellow/orange accents.",
                "orange",
                "linear-gradient(135deg,#1E1B4B,#312E81)",
                "<span style='color:#FDE047;'>CRAZY </span><span style='color:#FB923C;'>MOMENT 🔥</span>",
            ),
            (
                "Neon Cyber",
                "Anton Display",
                "Sharp electric cyan glow designed for gaming streams, tech demos, and explainers.",
                "blue",
                "linear-gradient(135deg,#082F49,#0F172A)",
                "<span style='color:#22D3EE;'>NEXT-GEN </span><span style='color:#F472B6;'>AI CLIP</span>",
            ),
            (
                "Submagic Pill",
                "Montserrat ExtraBold",
                "Highlighted rounded yellow pill following the currently spoken word.",
                "yellow",
                "linear-gradient(135deg,#18181B,#27272A)",
                "<span style='color:#F8FAFC;'>WAIT </span><span style='background:#FACC15;color:#111827;padding:2px 8px;border-radius:6px;'>FOR IT</span>",
            ),
            (
                "Editorial Gold",
                "Playfair Display Italic",
                "Refined serif lettering with warm gold active word emphasis for talks & podcasts.",
                "violet",
                "linear-gradient(135deg,#1C1917,#292524)",
                "<span style='color:#FAFAF9;font-style:italic;'>The real </span><span style='color:#FBBF24;font-style:italic;'>turning point</span>",
            ),
            (
                "Minimal Glass",
                "Poppins ExtraBold",
                "Subtle dark frosted container keeping attention cleanly on lecture slides or scenes.",
                "gray",
                "linear-gradient(135deg,#334155,#1E293B)",
                "<span style='background:rgba(255,255,255,0.14);color:#F8FAFC;padding:4px 10px;border-radius:8px;'>Key takeaway</span>",
            ),
        ]

        with st.grid(3, gap="medium"):
            for cname, font_lbl, desc, badge_col, prev_bg, prev_html in cards_info:
                with st.container(border=True, height="stretch"):
                    st.html(f'<div class="cp-mini-stage" style="background:{prev_bg};font-size:16px;">{prev_html}</div>')
                    with st.container(horizontal=True, vertical_alignment="center"):
                        st.markdown(f"**{cname}**")
                        if cname == style_name:
                            st.badge("Active", color="green")
                    st.badge(font_lbl, color=badge_col)
                    st.write(desc)
                    st.space("stretch")
                    st.button(
                        "Selected" if cname == style_name else "Use preset",
                        key=f"pick_style_{cname}",
                        width="stretch",
                        disabled=(cname == style_name),
                        on_click=_select_caption_preset,
                        args=(cname,),
                    )


# =============================================================================
# TAB 3: PROJECT OVERVIEW (HYBRID ARCHITECTURE & ML BENCHMARKS)
# =============================================================================
if tab_overview.open:
    with tab_overview:
        st.subheader("Hybrid AI architecture & technical benchmarks", icon=":material/architecture:")
        st.write(
            "ClipPulse combines lightweight local neural & gradient-boosted ML models "
            "(Silero VAD v5 ONNX, MediaPipe BlazeFace + lip-motion active speaker tracking, "
            "LightGBM Virality Ranker, CUDA faster-whisper) with cloud LPU LLMs (Groq + Google Gemini fallback)."
        )

        st.markdown("#### Four-stage hybrid processing pipeline")
        with st.grid(4, gap="medium"):
            stages = [
                (":material/cloud_download: 1. Selective fetch & VAD", "Streams target slices via HTTP Range / FFmpeg seeks and profiles speech activity locally with Silero VAD v5 ONNX + 1-4 kHz presence."),
                (":material/psychology: 2. Trained ML + LLM AI", "Pre-scores arcs in <0.05s via our trained 16-feature LightGBM Hybrid Ranker, refined by Groq / Gemini story-arc & climax guards."),
                (":material/face: 3. Parallel CV & sync", "Runs speech sync concurrently with BlazeFace corner webcam scanning & mouth-motion speaker tracking for 6 vertical layouts."),
                (":material/rocket_launch: 4. Hardware encode", "Translates Hindi speech cleanly into Hinglish or English, composites kinetic captions, and encodes MP4 via NVIDIA NVENC GPU."),
            ]
            for s_tit, s_desc in stages:
                with st.container(border=True, height="stretch"):
                    st.markdown(f"**{s_tit}**")
                    st.caption(s_desc)

        bench_data = hybrid_hw.get("benchmark")
        if bench_data:
            st.markdown("#### Sweet-spot dataset & 5-fold validation benchmark")
            ds_info = bench_data.get("dataset_summary", {})
            b1, b2, b3, b4 = st.columns(4)
            b1.metric("Labeled windows", str(ds_info.get("total_windows", 0)), border=True, height="stretch")
            b2.metric("YouTube videos", str(ds_info.get("unique_videos", 0)), border=True, height="stretch")
            b3.metric("Model size", f"{ds_info.get('model_artifact_kb', 0)} KB", border=True, height="stretch")
            b4.metric("Validation split", "5-Fold GroupKFold", delta="Zero video leakage", border=True, height="stretch")

            rows_tbl = bench_data.get("benchmarks") or []
            if rows_tbl:
                formatted_rows = [
                    {
                        "Model": r["model"],
                        "ROC-AUC": round(float(r["roc_auc"]), 4),
                        "F1-Score": round(float(r["f1_score"]), 4),
                        "Precision@3": round(float(r["precision_at_3"]), 4),
                        "NDCG@3": round(float(r["ndcg_at_3"]), 4),
                        "Latency (ms/vid)": round(float(r["infer_ms_per_video"]), 3),
                    }
                    for r in rows_tbl
                ]
                st.dataframe(formatted_rows, width="stretch", hide_index=True)

            top_feats = bench_data.get("top_features") or []
            if top_feats:
                st.caption(
                    "Top learned signals: "
                    + " · ".join(f"{tf['feature']} ({tf['importance_pct']}%)" for tf in top_feats[:5])
                )

        st.markdown("#### Live hybrid runtime diagnostics")
        d1, d2, d3, d4 = st.columns(4)
        d1.metric("Video encoder", "NVENC GPU" if nvenc_ok else "CPU libx264", border=True)
        d2.metric("Local Whisper", hybrid_hw.get("whisper_device_label", "Unavailable"), border=True)
        d3.metric(
            "Silero VAD & ML",
            "Loaded" if (hybrid_hw.get("silero_vad_ok") and hybrid_hw.get("ml_ranker_ok")) else "Fallback",
            border=True,
        )
        llm_lbl = "Groq + Gemini" if (is_groq_ready and is_gemini_ready) else ("Groq Ready" if is_groq_ready else ("Gemini Ready" if is_gemini_ready else "Offline ML"))
        d4.metric("Cloud LLM + YT", f"{llm_lbl} · {'Cookies' if has_cookies else 'Direct'}", border=True)
