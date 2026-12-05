import os
import re
import sys
import json
import time
import uuid
import html
import urllib.request
import subprocess
from pathlib import Path
from typing import Dict, List, Any, Callable, Optional, Tuple

import numpy as np
from groq import Groq

try:
    from dotenv import load_dotenv
except ImportError:
    def load_dotenv(*_args: Any, **_kwargs: Any) -> bool:  # type: ignore
        return False

from hybrid_ai import (
    analyze_silero_vad,
    call_hybrid_llm,
    compute_vocal_presence_per_sec,
    decode_audio_pcm_16k,
    extract_window_features,
    propose_ml_candidate_windows,
    sanitize_word_timestamps,
    score_window_with_ml,
    transcribe_local_whisper,
)

load_dotenv()


def run_with_tree_timeout(cmd: List[str], timeout_s: int = 45) -> Tuple[int, str, str]:
    """Run subprocess safely and kill entire child process tree on timeout (Windows-safe)."""
    popen_kw: Dict[str, Any] = {
        "stdin": subprocess.DEVNULL,
        "stdout": subprocess.PIPE,
        "stderr": subprocess.PIPE,
        "text": True,
    }
    if os.name == "nt":
        popen_kw["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x00000200)
    proc = subprocess.Popen(cmd, **popen_kw)
    try:
        out, err = proc.communicate(timeout=timeout_s)
        return proc.returncode, out or "", err or ""
    except subprocess.TimeoutExpired:
        if os.name == "nt":
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                stdin=subprocess.DEVNULL,
                capture_output=True,
            )
        else:
            proc.kill()
        try:
            proc.communicate(timeout=3)
        except Exception:
            pass
        return 124, "", f"Command timed out after {timeout_s}s"


def ytdlp_base_cmd() -> List[str]:
    """Always auto-use cookies.txt if present (keeps YouTube bot-bypass working!)."""
    try:
        from yt_auth import ytdlp_base_cmd as _auth_cmd
        return _auth_cmd()
    except Exception:
        cmd = [
            sys.executable, "-m", "yt_dlp",
            "--force-ipv4", "--socket-timeout", "30", "--retries", "5",
            "--sleep-requests", "0.4",
            "--user-agent", "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
        ]
        for cand in (Path("cookies.txt"), Path("assets/cookies.txt")):
            if cand.exists() and cand.stat().st_size > 100:
                cmd += ["--cookies", str(cand.resolve())]
                break
        return cmd


HOOK_KEYWORDS = {
    "secret", "mistake", "never", "actually", "truth", "problem", "why",
    "reason", "shocking", "crazy", "million", "billion", "future", "danger",
    "warning", "stop", "best", "worst", "biggest", "nobody", "how", "real",
    "important", "money", "india", "world", "ai", "brain", "science", "fact",
    "attack", "plan", "story", "history", "shock", "war", "killed", "died",
    "ban", "banned", "exposed", "scam", "arrested", "mystery",
}

HANGING_END_WORDS = {
    "aur", "ki", "ke", "ka", "ko", "se", "me", "mein", "par", "pe", "jo", "jab",
    "lekin", "magar", "kyunki", "isliye", "toh", "to", "hi", "bhi", "ya", "taki",
    "jaise", "jisme", "jiski", "jiska", "jisse", "iske", "uske", "apne", "wala", "wali",
    "chahe", "agar", "yadi", "jabki", "parantu", "matlab", "yaani", "yani",
    "and", "but", "or", "so", "because", "that", "which", "who", "where", "when",
    "if", "the", "a", "an", "of", "in", "on", "at", "with", "for", "from", "by",
    "is", "are", "was", "were", "will", "would", "can", "could", "should", "into",
    "और", "कि", "के", "का", "को", "से", "में", "पर", "जो", "जब", "लेकिन", "मगर",
    "क्योंकि", "इसलिए", "तो", "ही", "भी", "या", "ताकि", "जैसे", "जिसमें", "जिसकी",
    "जिससे", "चाहे", "अगर", "यदि", "जबकि", "परंतु", "मतलब", "यानि",
}

_DEV_VOWELS = {
    "अ": "a", "आ": "aa", "इ": "i", "ई": "ee", "उ": "u", "ऊ": "oo", "ऋ": "ri",
    "ए": "e", "ऐ": "ai", "ओ": "o", "औ": "au", "अं": "an", "अः": "ah",
}
_DEV_MATRAS = {
    "ा": "a", "ि": "i", "ी": "ee", "ु": "u", "ू": "oo", "ृ": "ri",
    "े": "e", "ै": "ai", "ो": "o", "ौ": "au", "ं": "n", "ँ": "n", "ः": "h", "्": "",
}
_DEV_CONS = {
    "क": "k", "ख": "kh", "ग": "g", "घ": "gh", "ङ": "ng",
    "च": "ch", "छ": "chh", "ज": "j", "झ": "jh", "ञ": "ny",
    "ट": "t", "ठ": "th", "ड": "d", "ढ": "dh", "ण": "n",
    "त": "t", "थ": "th", "द": "d", "ध": "dh", "न": "n",
    "प": "p", "फ": "ph", "ब": "b", "भ": "bh", "म": "m",
    "य": "y", "र": "r", "ल": "l", "व": "v", "श": "sh", "ष": "sh",
    "स": "s", "ह": "h", "ळ": "l", "क्ष": "ksh", "त्र": "tr", "ज्ञ": "gy",
    "क़": "q", "ख़": "kh", "ग़": "gh", "ज़": "z", "ड़": "r", "ढ़": "rh", "फ़": "f",
}
_DEV_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")


def _has_non_latin(text: str) -> bool:
    return any(ord(ch) > 255 for ch in text)


def _clean_token(tok: str) -> str:
    return re.sub(r"[^\w\u0900-\u097F]", "", tok.lower()).strip()


def _devanagari_to_hinglish_fallback(word: str) -> str:
    word = word.translate(_DEV_DIGITS)
    if not _has_non_latin(word):
        return word
    out = []
    i = 0
    n = len(word)
    while i < n:
        ch = word[i]
        if ch == "़":
            i += 1
            continue
        if ch in _DEV_VOWELS:
            out.append(_DEV_VOWELS[ch])
        elif ch in _DEV_CONS:
            base = _DEV_CONS[ch]
            nxt = word[i + 1] if i + 1 < n else ""
            if nxt == "़" and (ch + nxt) in _DEV_CONS:
                base = _DEV_CONS[ch + nxt]
                i += 1
                nxt = word[i + 1] if i + 1 < n else ""
            if nxt in _DEV_MATRAS:
                out.append(base + _DEV_MATRAS[nxt])
                i += 1
            elif i + 1 < n and word[i + 1] in _DEV_CONS:
                out.append(base + "a")
            else:
                out.append(base)
        elif ch in _DEV_MATRAS:
            out.append(_DEV_MATRAS[ch])
        elif ord(ch) <= 127:
            out.append(ch)
        i += 1
    return "".join(out).strip() or word


def _get(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _is_url(source: str) -> bool:
    return source.strip().lower().startswith(("http://", "https://"))


def _get_media_duration(media_path: str) -> float:
    cmd = [
        "ffprobe", "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        media_path,
    ]
    return float(subprocess.check_output(cmd, text=True).strip())


def _parse_url_timestamp(url: str) -> float:
    """
    Parses start timestamp from YouTube URLs such as ?t=11100, &t=3h5m12s, ?t=180s.
    Returns offset in seconds (float).
    """
    if not url:
        return 0.0
    match = re.search(r'[?&]t=([0-9hms]+)', str(url))
    if not match:
        return 0.0
    raw = match.group(1).lower().strip()
    if raw.endswith('s') and raw[:-1].isdigit():
        return float(raw[:-1])
    if raw.isdigit():
        return float(raw)
    h_m = re.search(r'(\d+)h', raw)
    m_m = re.search(r'(\d+)m', raw)
    s_m = re.search(r'(\d+)s', raw)
    total_sec = 0.0
    if h_m:
        total_sec += float(h_m.group(1)) * 3600.0
    if m_m:
        total_sec += float(m_m.group(1)) * 60.0
    if s_m:
        total_sec += float(s_m.group(1))
    return total_sec


# =============================================================================
# 1. FAST YOUTUBE METADATA + HEATMAP + HD STREAM URLS (~2-3 SECONDS!)
# =============================================================================
def _parse_vtt_ts(ts: str) -> float:
    parts = ts.strip().replace(",", ".").split(":")
    if len(parts) == 3:
        return int(parts[0]) * 3600 + int(parts[1]) * 60 + float(parts[2])
    if len(parts) == 2:
        return int(parts[0]) * 60 + float(parts[1])
    return 0.0


def _parse_json3_bytes(raw_bytes: bytes) -> List[Dict[str, Any]]:
    data = json.loads(raw_bytes.decode("utf-8", errors="ignore"))
    raw_items: List[Tuple[float, float, str]] = []
    for ev in data.get("events", []):
        segs = ev.get("segs")
        if not segs:
            continue
        text = "".join(str(s.get("utf8", "")) for s in segs)
        text = re.sub(r"\s+", " ", html.unescape(text)).strip()
        if not text or text in ("[Music]", "[Applause]", "[Laughter]"):
            continue
        start = float(ev.get("tStartMs", 0)) / 1000.0
        dur = float(ev.get("dDurationMs", 2500)) / 1000.0
        raw_items.append((start, start + max(0.5, dur), text))

    merged: List[Dict[str, Any]] = []
    for st, en, txt in raw_items:
        if (
            merged
            and (en - merged[-1]["start"] <= 6.5)
            and (st - merged[-1]["end"] <= 1.1)
            and (len(merged[-1]["text"]) + len(txt) < 150)
        ):
            merged[-1]["end"] = round(max(merged[-1]["end"], en), 2)
            merged[-1]["text"] = f"{merged[-1]['text']} {txt}".strip()
        else:
            merged.append({"start": round(st, 2), "end": round(en, 2), "text": txt})
    return merged


def _parse_vtt_bytes(raw_bytes: bytes) -> List[Dict[str, Any]]:
    raw = raw_bytes.decode("utf-8", errors="ignore")
    blocks = re.split(r"\r?\n\r?\n", raw)
    raw_items: List[Tuple[float, float, str]] = []
    last_text = ""

    for blk in blocks:
        lines = [ln.strip() for ln in blk.splitlines() if ln.strip()]
        ts_line = next((ln for ln in lines if "-->" in ln), None)
        if not ts_line:
            continue
        m = re.search(r"([\d:\.]+)\s*-->\s*([\d:\.]+)", ts_line)
        if not m:
            continue
        st, en = _parse_vtt_ts(m.group(1)), _parse_vtt_ts(m.group(2))
        idx_ts = lines.index(ts_line)
        txt = " ".join(lines[idx_ts + 1 :])
        txt = re.sub(r"<[^>]+>", "", txt)
        txt = re.sub(r"\s+", " ", html.unescape(txt)).strip()
        if not txt or txt == last_text:
            continue
        if last_text and txt.startswith(last_text):
            txt = txt[len(last_text) :].strip()
        if not txt:
            continue
        last_text = txt
        raw_items.append((st, max(st + 0.5, en), txt))

    merged: List[Dict[str, Any]] = []
    for st, en, txt in raw_items:
        if (
            merged
            and (en - merged[-1]["start"] <= 6.5)
            and (st - merged[-1]["end"] <= 1.1)
            and (len(merged[-1]["text"]) + len(txt) < 150)
        ):
            merged[-1]["end"] = round(max(merged[-1]["end"], en), 2)
            merged[-1]["text"] = f"{merged[-1]['text']} {txt}".strip()
        else:
            merged.append({"start": round(st, 2), "end": round(en, 2), "text": txt})
    return merged


def _pick_best_subtitle_entry(info_dict: Dict[str, Any]) -> Optional[Tuple[str, str]]:
    for bucket_name in ("subtitles", "automatic_captions"):
        bucket = info_dict.get(bucket_name) or {}
        if not isinstance(bucket, dict) or not bucket:
            continue

        def _lang_rank(lang_code: str) -> Tuple[int, int]:
            lc = lang_code.lower()
            if lc in ("en", "en-orig", "en-in", "en-us", "en-gb"):
                return (0, len(lc))
            if lc.startswith("en"):
                return (1, len(lc))
            if lc in ("hi", "hi-orig", "hi-in"):
                return (2, len(lc))
            if lc.startswith("hi"):
                return (3, len(lc))
            return (4, len(lc))

        for lang in sorted(bucket.keys(), key=_lang_rank):
            entries = bucket.get(lang) or []
            for preferred_ext in ("json3", "vtt"):
                for ent in entries:
                    if ent.get("ext") == preferred_ext and ent.get("url"):
                        return (ent["url"], preferred_ext)
    return None


def _build_heatmap_or_pace_curve(
    duration: float,
    heatmap: Optional[List[Dict[str, Any]]],
    segments: List[Dict[str, Any]],
) -> List[float]:
    num_secs = max(1, int(np.ceil(duration)))
    curve = np.zeros(num_secs, dtype=np.float64)

    if heatmap and len(heatmap) >= 5:
        for h_item in heatmap:
            s_i = max(0, int(float(h_item.get("start_time", 0))))
            e_i = min(num_secs, max(s_i + 1, int(np.ceil(float(h_item.get("end_time", s_i + 1))))))
            val = float(h_item.get("value", 0.0)) * 100.0
            curve[s_i:e_i] = np.maximum(curve[s_i:e_i], val)
        if np.max(curve) > 0:
            return [round(float(v), 1) for v in np.clip(curve, 0.0, 100.0)]

    for seg in segments:
        s_i = max(0, int(seg["start"]))
        e_i = min(num_secs, max(s_i + 1, int(np.ceil(seg["end"]))))
        dur_s = max(0.5, seg["end"] - seg["start"])
        words = seg["text"].split()
        wps = len(words) / dur_s
        punct_bonus = 1.25 if ("?" in seg["text"] or "!" in seg["text"]) else 1.0
        kw_hits = sum(1 for w in words if re.sub(r"[^a-z]", "", w.lower()) in HOOK_KEYWORDS)
        val = (wps * 24.0 + kw_hits * 7.5) * punct_bonus
        curve[s_i:e_i] = np.maximum(curve[s_i:e_i], val)

    if num_secs > 5:
        curve = np.convolve(curve, np.ones(5) / 5.0, mode="same")
    ref = float(np.percentile(curve, 96)) if np.max(curve) > 0 else 1.0
    if ref <= 1e-6:
        ref = 1.0
    return [round(float(v), 1) for v in np.clip((curve / ref) * 100.0, 0.0, 100.0)]


def _fetch_youtube_fast_metadata(
    url: str,
    prefer_720p: bool = False,
    skip_subtitles: bool = False,
) -> Optional[Dict[str, Any]]:
    """
    Single ~2.5s yt-dlp metadata call returning duration, title, Most-Replayed Heatmap,
    HD stream URLs, and optional direct captions (skips slow huge subtitle downloads if requested).
    """
    cmd = [
        *ytdlp_base_cmd(),
        "--dump-single-json",
        "--no-playlist",
        "--skip-download",
        "--no-warnings",
        url,
    ]
    rc, out, _ = run_with_tree_timeout(cmd, timeout_s=35)
    if rc != 0 or not out.strip():
        return None

    try:
        info = json.loads(out)
    except json.JSONDecodeError:
        return None

    duration = float(info.get("duration") or 0.0)
    title = str(info.get("title") or "").strip()
    heatmap = info.get("heatmap") or []
    is_live = bool(info.get("is_live", False))
    was_live = bool(info.get("was_live", False))

    http_headers = info.get("http_headers") or {}
    formats = info.get("formats") or []

    # True HD streams (720p-1080p, NEVER 360p format 18!)
    hd_videos = [
        f for f in formats
        if f.get("url")
        and f.get("vcodec") not in (None, "none")
        and (f.get("height") or 0) >= 720
        and (f.get("height") or 0) <= 1080
        and f.get("protocol") in ("https", "http")
    ]
    if prefer_720p:
        # 720p H.264 is 2.5x faster to download on 3-hour streams & still sharper than 720px wide output!
        hd_videos.sort(
            key=lambda f: (
                1 if 700 <= (f.get("height") or 0) <= 760 else 0,
                1 if str(f.get("vcodec", "")).startswith("avc") else 0,
                f.get("tbr") or 0,
            ),
            reverse=True,
        )
    else:
        hd_videos.sort(
            key=lambda f: (
                1 if (f.get("height") or 0) >= 1000 else 0,
                1 if str(f.get("vcodec", "")).startswith("avc") else 0,
                f.get("height") or 0,
                f.get("tbr") or 0,
            ),
            reverse=True,
        )

    audios = [
        f for f in formats
        if f.get("url")
        and f.get("acodec") not in (None, "none")
        and f.get("vcodec") in (None, "none")
        and f.get("protocol") in ("https", "http")
    ]
    audios.sort(
        key=lambda f: (1 if f.get("ext") == "m4a" else 0, f.get("abr") or f.get("tbr") or 0),
        reverse=True,
    )

    direct_audio_url = audios[0]["url"] if audios else None
    if not direct_audio_url:
        prog = [
            f for f in formats
            if f.get("url") and f.get("acodec") not in (None, "none") and f.get("protocol") in ("https", "http")
        ]
        if prog:
            direct_audio_url = prog[0]["url"]

    direct_hd = None
    if hd_videos and direct_audio_url:
        direct_hd = {
            "v": hd_videos[0]["url"],
            "a": direct_audio_url,
            "height": int(hd_videos[0].get("height") or 720),
        }

    segments: List[Dict[str, Any]] = []
    # In Fast Heatmap Mode on videos with a real heatmap, skip downloading giant 4-hour subtitle files!
    should_pull_subs = (not skip_subtitles) or (len(heatmap) < 5)
    if should_pull_subs:
        sub_pick = _pick_best_subtitle_entry(info)
        if sub_pick:
            sub_url, sub_ext = sub_pick
            try:
                req = urllib.request.Request(
                    sub_url,
                    headers={"User-Agent": http_headers.get("User-Agent", "Mozilla/5.0")},
                )
                with urllib.request.urlopen(req, timeout=25.0) as resp:
                    raw_bytes = resp.read()
                segments = _parse_json3_bytes(raw_bytes) if sub_ext == "json3" else _parse_vtt_bytes(raw_bytes)
            except Exception:
                segments = []

    if duration <= 0.0 and segments:
        duration = float(segments[-1]["end"])
    if duration <= 0.0 and heatmap:
        duration = float(heatmap[-1].get("end_time", 60.0))

    return {
        "duration": round(duration, 2),
        "title": title,
        "heatmap": heatmap,
        "is_live": is_live,
        "was_live": was_live,
        "segments": segments,
        "direct_mp4": direct_hd,
        "direct_audio": direct_audio_url,
        "http_headers": http_headers,
    }


def _extract_heatmap_peak_clips(
    heatmap: List[Dict[str, Any]],
    duration: float,
    video_type: str,
    video_title: str = "",
    num_clips: int = 5,
    min_dur: int = 30,
    max_dur: int = 48,
    min_start_sec: float = 0.0,
) -> List[Dict[str, Any]]:
    """
    INSTANT (~0.01s) Most-Watched Peak Extractor for Livestreams, Ended Streams & Long Videos!
    Picks the top non-overlapping peaks directly from YouTube's viewer Most-Replayed Heatmap
    without downloading or scanning the entire stream.
    """
    if not heatmap:
        return []

    target_dur = round((min_dur + max_dur) / 2.0, 1)
    min_spacing = max(target_dur + 18.0, 65.0)

    filtered_heatmap = (
        [h for h in heatmap if float(h.get("start_time", 0.0)) >= max(0.0, min_start_sec - 5.0)]
        if min_start_sec > 0.0
        else heatmap
    )
    candidate_pool = filtered_heatmap if len(filtered_heatmap) >= num_clips else heatmap

    # Rank all candidate heatmap buckets by viewer replay intensity (highest first)
    ranked = sorted(
        candidate_pool,
        key=lambda h: float(h.get("value", 0.0)),
        reverse=True,
    )

    picked: List[Dict[str, Any]] = []
    for item in ranked:
        if len(picked) >= num_clips:
            break
        p_start = float(item.get("start_time", 0.0))
        p_end = float(item.get("end_time", p_start + 15.0))
        p_val = float(item.get("value", 0.5))
        p_mid = (p_start + p_end) / 2.0

        # Skip tiny opening intro noise (first 10s) on long streams unless needed
        if duration > 300 and p_start < 12.0 and p_val < 0.95:
            continue

        # Ensure clips are cleanly spaced apart across the stream
        if any(abs(p_mid - prev["_mid"]) < min_spacing for prev in picked):
            continue

        # Start ~5.3s BEFORE the replay spike so viewers catch the buildup + peak reaction!
        clip_start = max(0.0, round(p_start - 5.3, 2))
        clip_end = min(duration, round(clip_start + target_dur + 0.45, 2))
        if clip_end - clip_start < 12.0:
            clip_start = max(0.0, round(clip_end - target_dur, 2))

        heat_score = round(min(100.0, max(60.0, p_val * 100.0)), 1)
        virality = round(min(99.0, 74.0 + p_val * 24.0), 1)
        feats_hm = extract_window_features(start_s=clip_start, end_s=clip_end, total_dur_s=max(duration, clip_end), text=video_title)
        ml_sc, ml_why = score_window_with_ml(feats_hm)

        picked.append({
            "_mid": p_mid,
            "start": clip_start,
            "end": clip_end,
            "duration": round(clip_end - clip_start, 2),
            "hook_title": "MOST REPLAYED MOMENT",
            "category": "🔥 Most-Watched Peak",
            "opening_hook": f"Top viewer-replayed moment ({int(heat_score)}% peak replay intensity on stream heatmap).",
            "ending_payoff": "Auto-snapped cleanly to the end of the spoken sentence.",
            "reason": f"Detected directly from YouTube's Most-Replayed Heatmap peak ({int(heat_score)}/100 viewer replay surge).",
            "social_caption": f"Most replayed moment from the stream 🔥🤯 #viral #reels #shorts #stream",
            "virality_score": round(0.75 * virality + 0.25 * ml_sc, 1),
            "ml_score": ml_sc,
            "ml_reason": ml_why,
            "vad_speech_pct": int(round(feats_hm["speech_density_vad"] * 100)),
            "hook_score": round(min(98.0, 78.0 + p_val * 20.0), 1),
            "coherence_score": 88.0,
            "audio_energy_score": heat_score,
            "video_type": video_type,
            "needs_word_sync": True,
            "needs_title_from_clip": True,  # Will auto-generate real Hook Title after 1.5s clip Whisper sync!
            "words": [],
        })

    for idx, c in enumerate(picked, 1):
        c.pop("_mid", None)
        c["rank"] = idx
    return picked


def generate_clip_metadata_from_words(
    words: List[Dict[str, Any]],
    video_title: str = "",
) -> Dict[str, str]:
    """
    0.4s fast LLM call (Groq primary + Gemini fallback) on JUST the clip transcript
    to generate a punchy Hook Title, Reason, and Social Caption!
    """
    text = " ".join(str(w.get("word", "")).strip() for w in words).strip()
    if not text:
        return {}

    prompt = f"""Video Title: {video_title}
Clip Spoken Transcript: {text[:900]}

Generate viral metadata for this exact Instagram Reel / TikTok clip. Return ONLY valid JSON:
{{
  "hook_title": "3 TO 5 WORDS ALL CAPS ENGLISH HOOK",
  "reason": "One concise sentence explaining what happens in this viral moment.",
  "social_caption": "Punchy 1-line Instagram/TikTok caption with 4 viral hashtags"
}}"""
    raw, _ = call_hybrid_llm(prompt=prompt, json_mode=True, temperature=0.3, fast=True, max_tokens=320)
    if raw:
        try:
            parsed = json.loads(raw)
            return {
                "hook_title": str(parsed.get("hook_title", "MOST REPLAYED MOMENT")).strip().upper()[:46],
                "reason": str(parsed.get("reason", "")).strip(),
                "social_caption": str(parsed.get("social_caption", "")).strip(),
            }
        except Exception:
            pass
    return {}


# =============================================================================
# 2. AUDIO EXTRACTION, WHISPER SYNC & CLEAN SENTENCE-END SNAPPING
# =============================================================================
def extract_compressed_audio(
    source: str,
    temp_dir: str = "temp",
    max_scan_seconds: Optional[float] = None,
    job_id: Optional[str] = None,
    start_offset: float = 0.0,
    direct_audio_url: Optional[str] = None,
    http_headers: Optional[Dict[str, str]] = None,
    **kwargs: Any,
) -> Dict[str, Any]:
    import glob as _glob
    Path(temp_dir).mkdir(parents=True, exist_ok=True)
    job_id = job_id or uuid.uuid4().hex[:8]
    mp3_path = str(Path(temp_dir) / f"{job_id}_16k.mp3")

    if start_offset <= 0.0 and _is_url(source):
        start_offset = _parse_url_timestamp(source)

    def _cleanup_raw() -> None:
        for old_f in _glob.glob(str(Path(temp_dir) / f"{job_id}_raw.*")):
            try:
                Path(old_f).unlink()
            except OSError:
                pass

    if _is_url(source):
        cap_s = int(max_scan_seconds or 180)
        start_s = int(max(0.0, start_offset))
        end_s = start_s + cap_s
        raw_tmpl = str(Path(temp_dir) / f"{job_id}_raw.%(ext)s")
        matches: List[str] = []
        last_err = ""
        ua = (http_headers or {}).get(
            "User-Agent",
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
        )

        # Tier 0: Ultra-fast HTTP Range download on direct CDN audio URL (~0.9s vs >55s stall)
        if direct_audio_url and (start_s + cap_s) <= 320:
            try:
                byte_budget = max(2_800_000, min(8_500_000, int((start_s + cap_s + 20) * 24_000)))
                hdrs = {"User-Agent": ua, "Range": f"bytes=0-{byte_budget}"}
                if http_headers and http_headers.get("Referer"):
                    hdrs["Referer"] = http_headers["Referer"]
                req = urllib.request.Request(direct_audio_url, headers=hdrs)
                raw_bin = str(Path(temp_dir) / f"{job_id}_raw.bin")
                with urllib.request.urlopen(req, timeout=16.0) as resp:
                    if getattr(resp, "status", 200) in (200, 206):
                        with open(raw_bin, "wb") as out_f:
                            out_f.write(resp.read())
                if Path(raw_bin).exists() and Path(raw_bin).stat().st_size > 20_000:
                    raw_dur = _get_media_duration(raw_bin)
                    if raw_dur >= min(15.0, float(cap_s) * 0.35) and (start_s == 0 or raw_dur > start_s + 10.0):
                        matches = [raw_bin]
            except Exception as exc:
                last_err = str(exc)

        source_type = "youtube_range" if matches else "youtube_window"

        # Tier 1: Direct FFmpeg seek on known direct CDN audio URL (skips yt-dlp re-extraction)
        if not matches and direct_audio_url:
            _cleanup_raw()
            direct_raw = str(Path(temp_dir) / f"{job_id}_raw.m4a")
            ff_direct = [
                "ffmpeg", "-y", "-v", "error",
                "-user_agent", ua,
                "-ss", f"{start_s:.1f}",
                "-i", direct_audio_url,
                "-t", f"{cap_s:.1f}",
                "-vn", "-c:a", "copy",
                direct_raw,
            ]
            f_rc, _, f_err = run_with_tree_timeout(ff_direct, timeout_s=18)
            if f_rc == 0 and Path(direct_raw).exists() and Path(direct_raw).stat().st_size > 2000:
                matches = [direct_raw]
                source_type = "youtube_window"
            elif f_err:
                last_err = f_err

        # Tier 2: Compact audio section download (safe process-tree timeout, never throws)
        # Note: mid-video seeks (start_s > 60) seek much faster on HLS/progressive b/best than DASH 140/249.
        if not matches:
            fmt_order = ("b/best", "249/140/ba/b") if start_s > 60 else ("249/140/ba/b", "b/best")
            for fmt_expr in fmt_order:
                _cleanup_raw()
                cmd_sec = [
                    *ytdlp_base_cmd(),
                    "--download-sections", f"*{start_s}-{end_s}",
                    "-f", fmt_expr,
                    "--no-playlist", "--no-warnings",
                    "-o", raw_tmpl,
                    source,
                ]
                rc_s, _, err_s = run_with_tree_timeout(cmd_sec, timeout_s=45)
                if err_s:
                    last_err = err_s
                matches = [m for m in _glob.glob(str(Path(temp_dir) / f"{job_id}_raw.*")) if Path(m).stat().st_size > 2000]
                if rc_s == 0 and matches:
                    source_type = "youtube_window"
                    break

        # Tier 3: Fresh direct stream URL lookup + FFmpeg slice
        if not matches:
            _cleanup_raw()
            g_cmd = [*ytdlp_base_cmd(), "--no-playlist", "-g", "-f", "249/140/ba/b", source]
            g_rc, g_out, g_err = run_with_tree_timeout(g_cmd, timeout_s=22)
            if g_rc == 0 and g_out.strip():
                stream_u = g_out.strip().splitlines()[0].strip()
                direct_raw = str(Path(temp_dir) / f"{job_id}_raw.m4a")
                ff_g = [
                    "ffmpeg", "-y", "-v", "error",
                    "-user_agent", ua,
                    "-ss", f"{start_s:.1f}",
                    "-i", stream_u,
                    "-t", f"{cap_s:.1f}",
                    "-vn", "-c:a", "copy",
                    direct_raw,
                ]
                f_rc, _, f_err = run_with_tree_timeout(ff_g, timeout_s=28)
                if f_rc == 0 and Path(direct_raw).exists() and Path(direct_raw).stat().st_size > 2000:
                    matches = [direct_raw]
                    source_type = "youtube_window"
                elif f_err:
                    last_err = f_err
            elif g_err:
                last_err = g_err

        if not matches:
            raise RuntimeError(f"yt-dlp audio fetch failed: {last_err or 'Could not download audio stream'}")
        input_media = matches[0]
    else:
        if not Path(source).exists():
            raise FileNotFoundError(f"Local file not found: {source}")
        input_media = source
        source_type = "local"

    ff_cmd = ["ffmpeg", "-y", "-v", "error"]
    if start_offset > 0.0 and source_type in ("local", "youtube_range"):
        ff_cmd += ["-ss", f"{start_offset:.1f}"]
    ff_cmd += ["-i", input_media]
    if max_scan_seconds:
        ff_cmd += ["-t", f"{max_scan_seconds:.1f}"]
    ff_cmd += ["-vn", "-ac", "1", "-ar", "16000", "-b:a", "32k", mp3_path]
    ff_rc, _, _ = run_with_tree_timeout(ff_cmd, timeout_s=45)
    if ff_rc != 0 or not Path(mp3_path).exists() or Path(mp3_path).stat().st_size < 1000:
        dur_raw = _get_media_duration(input_media) or (max_scan_seconds or 30.0)
        dur = min(dur_raw, max_scan_seconds or 180.0)
        subprocess.run(
            [
                "ffmpeg", "-y", "-v", "error",
                "-f", "lavfi", "-i", "anullsrc=r=16000:cl=mono",
                "-t", f"{dur:.2f}",
                "-ac", "1", "-ar", "16000", "-b:a", "32k",
                mp3_path,
            ],
            check=True,
        )

    size_mb = Path(mp3_path).stat().st_size / (1024 * 1024)
    if source_type != "local" and Path(input_media).exists():
        try:
            Path(input_media).unlink()
        except OSError:
            pass

    duration = _get_media_duration(mp3_path)
    return {
        "job_id": job_id,
        "source": source,
        "source_type": source_type,
        "title": Path(source).stem if source_type == "local" else "",
        "mp3_path": mp3_path,
        "size_mb": round(size_mb, 2),
        "duration": round(duration, 2),
        "start_offset": start_offset,
    }



def compute_audio_energy(mp3_path: str) -> List[float]:
    sr = 16000
    cmd = [
        "ffmpeg", "-v", "error",
        "-i", mp3_path,
        "-f", "s16le", "-ac", "1", "-ar", str(sr), "-",
    ]
    raw_bytes = subprocess.check_output(cmd)
    samples = np.frombuffer(raw_bytes, dtype=np.int16).astype(np.float64)
    if samples.size == 0:
        return [0.0]

    num_secs = max(1, int(np.ceil(samples.size / sr)))
    rms_values = [
        float(np.sqrt(np.mean(samples[s * sr : (s + 1) * sr] ** 2)))
        for s in range(num_secs)
    ]
    arr = np.array(rms_values, dtype=np.float64)
    ref = float(np.percentile(arr, 95)) if np.max(arr) > 0 else 1.0
    if ref <= 1e-6:
        ref = 1.0
    return [round(float(v), 1) for v in np.clip((arr / ref) * 100.0, 0.0, 100.0)]


def transcribe_audio(mp3_path: str, engine_mode: str = "auto") -> Dict[str, Any]:
    api_key = os.getenv("GROQ_API_KEY", "").strip()

    # Local RTX CUDA faster-whisper direct route or seamless fallback
    if engine_mode == "local_gpu":
        try:
            res_loc = transcribe_local_whisper(mp3_path, model_size="base")
            if res_loc.get("segments") or res_loc.get("words"):
                return res_loc
        except Exception:
            if not api_key:
                raise

    if not api_key:
        return transcribe_local_whisper(mp3_path, model_size="base")

    try:
        client = Groq(api_key=api_key, timeout=35.0, max_retries=1)
        with open(mp3_path, "rb") as audio_file:
            resp = client.audio.transcriptions.create(
                file=(Path(mp3_path).name, audio_file.read()),
                model="whisper-large-v3-turbo",
                response_format="verbose_json",
                timestamp_granularities=["word", "segment"],
                temperature=0.0,
            )

        raw_words = _get(resp, "words", []) or []
        raw_segments = _get(resp, "segments", []) or []

        words = [
            {
                "word": str(_get(w, "word", "")).strip(),
                "start": round(float(_get(w, "start", 0.0)), 3),
                "end": round(float(_get(w, "end", 0.0)), 3),
            }
            for w in raw_words
            if str(_get(w, "word", "")).strip()
        ]

        segments = [
            {
                "start": round(float(_get(s, "start", 0.0)), 2),
                "end": round(float(_get(s, "end", 0.0)), 2),
                "text": str(_get(s, "text", "")).strip(),
            }
            for s in raw_segments
            if str(_get(s, "text", "")).strip()
        ]

        if not words and segments:
            for seg in segments:
                tokens = seg["text"].split()
                if not tokens:
                    continue
                step = max(0.05, (seg["end"] - seg["start"]) / len(tokens))
                for i, tok in enumerate(tokens):
                    words.append({
                        "word": tok,
                        "start": round(seg["start"] + i * step, 3),
                        "end": round(seg["start"] + (i + 1) * step, 3),
                    })

        words = sanitize_word_timestamps(words)
        return {
            "language": _get(resp, "language", "en"),
            "text": _get(resp, "text", ""),
            "words": words,
            "segments": segments,
            "engine": "Groq whisper-large-v3-turbo",
        }
    except Exception:
        # Seamless Hybrid Fallback to local CUDA faster-whisper!
        return transcribe_local_whisper(mp3_path, model_size="base")


def _snap_end_in_gap(
    best_end: float,
    words: List[Dict[str, Any]],
    max_file_dur: float,
) -> float:
    """Place clip cutoff smoothly in the silence gap after best_end without leaking the next sentence."""
    nxt_starts = [float(w["start"]) for w in words if float(w["start"]) >= best_end - 0.02]
    if nxt_starts:
        nxt_s = min(nxt_starts)
        gap = max(0.0, nxt_s - best_end)
        if gap >= 0.35:
            pad = min(0.36, gap * 0.45)
        elif gap >= 0.14:
            pad = max(0.06, gap * 0.45)
        else:
            pad = max(0.03, gap * 0.4)
        return round(min(max_file_dur, best_end + pad), 2)
    return round(min(max_file_dur, best_end + 0.34), 2)


def _find_clean_sentence_end(
    segments: List[Dict[str, Any]],
    words: List[Dict[str, Any]],
    target_dur: float,
    max_file_dur: float,
    allow_llm_end: bool = True,
    hook_context: str = "",
    payoff_hint: str = "",
) -> float:
    low_bound = max(14.0, target_dur - 7.5)
    high_bound = min(max_file_dur, target_dur + 6.3)

    punct_candidates: List[float] = []
    for seg in segments:
        s_end = float(seg["end"])
        txt = seg["text"].strip()
        if low_bound <= s_end <= high_bound and txt:
            last_word = _clean_token(txt.split()[-1])
            if txt[-1] in ".?!।…" and last_word not in HANGING_END_WORDS:
                punct_candidates.append(s_end)

    for i, w in enumerate(words):
        w_end = float(w["end"])
        if low_bound <= w_end <= high_bound:
            tok = w["word"].strip()
            clean = _clean_token(tok)
            if tok and tok[-1] in ".?!।…" and clean not in HANGING_END_WORDS:
                punct_candidates.append(w_end)

    # Immediate zero-latency exit ONLY if a single clear terminal sentence+pause already sits right at target_dur
    if punct_candidates:
        best_p = min(punct_candidates, key=lambda t: abs(t - target_dur))
        if (abs(best_p - target_dur) <= 1.2 and len(punct_candidates) == 1) or not allow_llm_end:
            return _snap_end_in_gap(best_p, words, max_file_dur)

    # Zero-extra-wall-time (~0.3s parallel) semantic climax snap with full opening hook context
    if allow_llm_end and len(words) >= 8:
        trail_start = max(10.0, low_bound - 2.0)
        cand_items: List[Tuple[int, Dict[str, Any]]] = [
            (idx, w) for idx, w in enumerate(words)
            if trail_start <= float(w["end"]) <= high_bound - 0.15
        ]
        if len(cand_items) >= 5:
            opening_words_txt = " ".join(str(w.get("word", "")) for w in words[:26]).strip()
            ctx_line = f"OPENING SPEECH: {opening_words_txt}\n" if opening_words_txt else ""
            if hook_context:
                ctx_line += f"CLIP HOOK IDEA: {hook_context}\n"
            if payoff_hint:
                ctx_line += f"EXPECTED PAYOFF: {payoff_hint}\n"

            parts: List[str] = []
            for pos, (idx, w) in enumerate(cand_items):
                parts.append(f"[{idx}]{w['word']}({float(w['end']):.1f}s)")
                if idx + 1 < len(words):
                    gap_s = float(words[idx + 1]["start"]) - float(w["end"])
                    if gap_s >= 0.22:
                        parts.append(f"[PAUSE {gap_s:.2f}s]")
            annotated_tail = " ".join(parts)
            prompt = (
                f"{ctx_line}"
                f"Trailing speech below has timestamps & pauses (preferred end ~{target_dur:.1f}s, allowed {low_bound:.1f}s to {high_bound - 0.15:.1f}s).\n"
                "Pick the SINGLE word index [ID] that gives the SHORTEST-OR-LONGEST BEST ENDING where the opening setup reaches an UNDENIABLE payoff, verdict, or complete dramatic punchline.\n"
                "CRITICAL RULES:\n"
                "- Extend forward (+1 to +6s past preferred end) if the real punchline/result happens slightly later in TRAILING SPEECH!\n"
                "- NEVER cut early in the middle of an explanation/list before the conclusion, verdict, or impact sentence finishes.\n"
                "- NEVER stop on a hanging clause ('when/if/because/so/but/that/which/जब/लेकिन/अगर/चाहे/कि/और/तो').\n"
                'Return strictly JSON: {"end_id": <int>}\n\n'
                f"TRAILING SPEECH:\n{annotated_tail}"
            )
            raw_end_json, _ = call_hybrid_llm(
                prompt=prompt,
                system_prompt="Return ONLY valid JSON: {\"end_id\": <int>} picking the cleanest, highest-climax complete ending.",
                json_mode=True,
                temperature=0.05,
                fast=True,
                max_tokens=360,
            )
            if raw_end_json:
                try:
                    parsed = json.loads(raw_end_json)
                except Exception:
                    m_j = re.search(r"\{.*\}", raw_end_json, re.DOTALL)
                    parsed = json.loads(m_j.group(0)) if m_j else {}
                pick_id = parsed.get("end_id")
                if isinstance(pick_id, (int, float)):
                    pi = int(pick_id)
                    valid_ids = {idx for idx, _ in cand_items}
                    if pi in valid_ids:
                        tok_pick = _clean_token(words[pi]["word"])
                        # Guard if LLM picked one word short of a hanging ending
                        while pi + 1 < len(words) and tok_pick in HANGING_END_WORDS and float(words[pi + 1]["end"]) <= high_bound:
                            pi += 1
                            tok_pick = _clean_token(words[pi]["word"])
                        return _snap_end_in_gap(float(words[pi]["end"]), words, max_file_dur)

    if punct_candidates:
        best_p = min(punct_candidates, key=lambda t: abs(t - target_dur))
        return _snap_end_in_gap(best_p, words, max_file_dur)

    # Strong pause snap (gap >= 0.28s first, then softer clause gap >= 0.16s)
    strong_pauses: List[float] = []
    soft_pauses: List[float] = []
    for i, w in enumerate(words):
        w_end = float(w["end"])
        if not (low_bound <= w_end <= high_bound):
            continue
        clean = _clean_token(w["word"])
        if clean in HANGING_END_WORDS:
            continue
        gap = (words[i + 1]["start"] - w_end) if (i + 1 < len(words)) else 0.60
        if gap >= 0.28:
            strong_pauses.append(w_end)
        elif gap >= 0.16:
            soft_pauses.append(w_end)

    chosen_pool = strong_pauses or soft_pauses
    if chosen_pool:
        best = min(chosen_pool, key=lambda t: abs(t - target_dur))
        return _snap_end_in_gap(best, words, max_file_dur)

    return round(min(max_file_dur, target_dur), 2)


def convert_words_language(
    words: List[Dict[str, Any]],
    caption_lang: str = "hinglish",
) -> List[Dict[str, Any]]:
    import concurrent.futures

    words = sanitize_word_timestamps(words)
    if not words or caption_lang == "native":
        return words

    if caption_lang == "hinglish":
        non_latin_count = sum(1 for w in words if _has_non_latin(w.get("word", "")))
        if non_latin_count == 0:
            return words

        chunk_size = 24
        batches = [words[i : i + chunk_size] for i in range(0, len(words), chunk_size)]

        def _conv_hinglish_batch(chunk: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
            input_dict = {str(i): str(w["word"]).strip() for i, w in enumerate(chunk)}
            prompt = (
                "Convert this numbered JSON dictionary of spoken Hindi/Devanagari words into natural "
                "Indian Hinglish (clean Latin letters A-Z ONLY — zero Devanagari characters!) for Reels captions.\n"
                "Rules:\n"
                f"1. Return JSON with EXACT keys '0' through '{len(chunk) - 1}'.\n"
                "2. Keep all English words in standard English spelling.\n"
                "3. Transliterate every Hindi/Devanagari word cleanly into everyday Latin Hinglish ('yeh', 'hai', 'toh', 'matlab').\n\n"
                f"INPUT:\n{json.dumps(input_dict, ensure_ascii=False)}"
            )
            converted_map: Dict[str, str] = {}
            raw_out, _ = call_hybrid_llm(prompt=prompt, json_mode=True, temperature=0.1, fast=True, max_tokens=900)
            if raw_out:
                try:
                    parsed = json.loads(raw_out)
                    if isinstance(parsed, dict):
                        converted_map = {str(k): str(v).strip() for k, v in parsed.items()}
                except Exception:
                    converted_map = {}

            out_chunk: List[Dict[str, Any]] = []
            for i, w in enumerate(chunk):
                hw = converted_map.get(str(i), "").strip()
                if not hw or _has_non_latin(hw):
                    hw = _devanagari_to_hinglish_fallback(w["word"])
                out_chunk.append({"word": hw, "start": w["start"], "end": w["end"]})
            return out_chunk

        with concurrent.futures.ThreadPoolExecutor(max_workers=min(3, len(batches))) as pool:
            res_batches = list(pool.map(_conv_hinglish_batch, batches))
        return sanitize_word_timestamps([w for b in res_batches for w in b])

    if caption_lang == "english":
        phrases: List[List[Dict[str, Any]]] = []
        curr_phrase: List[Dict[str, Any]] = []

        for i, w in enumerate(words):
            curr_phrase.append(w)
            txt = str(w.get("word", "")).strip()
            has_punct = bool(txt and txt[-1] in ".?!।,;:")
            is_gap = (i + 1 < len(words) and (words[i + 1]["start"] - w["end"]) >= 0.22)
            span_s = float(w["end"]) - float(curr_phrase[0]["start"])
            is_long = len(curr_phrase) >= 5 or span_s >= 2.0
            if has_punct or is_gap or is_long or (i + 1 == len(words)):
                phrases.append(curr_phrase)
                curr_phrase = []

        # Batch into groups of 8 phrases in parallel so trailing keys NEVER drop or stay in Hindi!
        p_batch_size = 8
        p_batches = [phrases[b : b + p_batch_size] for b in range(0, len(phrases), p_batch_size)]

        def _translate_phrase_batch(p_list: List[List[Dict[str, Any]]]) -> Dict[int, str]:
            in_map = {str(i): " ".join(str(sw["word"]).strip() for sw in p) for i, p in enumerate(p_list)}
            prompt = (
                "Translate EVERY numbered phrase below into concise, idiomatic 100% ENGLISH (Latin alphabet ONLY — NEVER leave Hindi/Devanagari script!).\n"
                f"Return a JSON object containing ALL keys '0' through '{len(p_list) - 1}':\n"
                f"INPUT:\n{json.dumps(in_map, ensure_ascii=False)}"
            )
            raw_t, _ = call_hybrid_llm(prompt=prompt, json_mode=True, temperature=0.15, fast=True, max_tokens=950)
            out_m: Dict[int, str] = {}
            if raw_t:
                try:
                    parsed = json.loads(raw_t)
                    if isinstance(parsed, dict):
                        for k_str, val in parsed.items():
                            if str(k_str).isdigit():
                                out_m[int(k_str)] = str(val).strip()
                except Exception:
                    pass

            # Targeted second pass ONLY if any phrase was skipped or leaked non-Latin Hindi script
            bad_idxs = [i for i in range(len(p_list)) if not out_m.get(i) or _has_non_latin(out_m[i])]
            if bad_idxs:
                fix_map = {str(i): in_map[str(i)] for i in bad_idxs}
                fix_prompt = (
                    "Translate EVERY phrase below completely into natural ENGLISH (strictly ASCII/Latin words, zero Hindi characters):\n"
                    f"INPUT:\n{json.dumps(fix_map, ensure_ascii=False)}"
                )
                raw_fix, _ = call_hybrid_llm(prompt=fix_prompt, json_mode=True, temperature=0.1, fast=False, max_tokens=700)
                if raw_fix:
                    try:
                        parsed_fix = json.loads(raw_fix)
                        if isinstance(parsed_fix, dict):
                            for k_str, val in parsed_fix.items():
                                if str(k_str).isdigit() and str(val).strip() and not _has_non_latin(str(val)):
                                    out_m[int(k_str)] = str(val).strip()
                    except Exception:
                        pass
            return out_m

        with concurrent.futures.ThreadPoolExecutor(max_workers=min(3, len(p_batches))) as pool:
            translated_batches = list(pool.map(_translate_phrase_batch, p_batches))

        en_words: List[Dict[str, Any]] = []
        for b_idx, p_list in enumerate(p_batches):
            t_dict = translated_batches[b_idx]
            for k, p in enumerate(p_list):
                en_sentence = str(t_dict.get(k, "")).strip()
                if not en_sentence or _has_non_latin(en_sentence):
                    # Last-resort Latin safety: never leak raw Devanagari script when English was selected
                    tokens = [_devanagari_to_hinglish_fallback(w["word"]) for w in p]
                else:
                    tokens = en_sentence.split()

                src_spans = [(float(sw["start"]), max(float(sw["start"]) + 0.06, float(sw["end"]))) for sw in p]
                src_durs = [e - s for s, e in src_spans]
                tot_active = max(0.12, sum(src_durs))

                def _active_t(frac: float) -> float:
                    target_a = max(0.0, min(tot_active, frac * tot_active))
                    acc = 0.0
                    for (ss, ee), dd in zip(src_spans, src_durs):
                        if acc + dd >= target_a - 1e-6:
                            return ss + (target_a - acc)
                        acc += dd
                    return src_spans[-1][1]

                n_tok = max(1, len(tokens))
                for j, tok in enumerate(tokens):
                    ts = _active_t(j / n_tok)
                    te = max(ts + 0.06, _active_t((j + 1) / n_tok))
                    en_words.append({
                        "word": tok,
                        "start": round(ts, 3),
                        "end": round(te, 3),
                    })
        if en_words:
            return sanitize_word_timestamps(en_words)

    return [
        {"word": _devanagari_to_hinglish_fallback(w["word"]), "start": w["start"], "end": w["end"]}
        for w in words
    ]


def _transcribe_vad_chunked(
    mp3_path: str,
    file_dur: float,
    temp_dir: str,
    engine_mode: str = "auto",
    max_chunk_s: float = 22.0,
    pause_times: Optional[List[float]] = None,
) -> Dict[str, Any]:
    """
    Split >22s audio at Silero VAD silence boundaries into parallel <=max_chunk_s chunks.
    Eliminates Whisper's 25-30s context degradation and trailing word-drop stalls.
    """
    import concurrent.futures

    if file_dur <= max_chunk_s:
        return transcribe_audio(mp3_path, engine_mode=engine_mode)

    local_pauses: List[float] = [float(p) for p in (pause_times or [])]
    if not local_pauses:
        try:
            pcm = decode_audio_pcm_16k(mp3_path)
            vad_info = analyze_silero_vad(mp3_path, samples_16k=pcm)
            local_pauses = [float(p) for p in (vad_info.get("pause_times") or [])]
        except Exception:
            local_pauses = []

    step_ideal = max(14.0, max_chunk_s - 4.0)
    cuts: List[float] = [0.0]
    cur = 0.0
    while (file_dur - cur) > max_chunk_s:
        target = cur + step_ideal
        cands = [p for p in local_pauses if (cur + 11.0) <= p <= min(file_dur - 5.0, cur + max_chunk_s)]
        nxt = min(cands, key=lambda p: abs(p - target)) if cands else min(file_dur, cur + step_ideal)
        if nxt <= cur + 4.0:
            break
        cuts.append(round(nxt, 3))
        cur = nxt
    cuts.append(round(file_dur, 3))

    if len(cuts) <= 2:
        return transcribe_audio(mp3_path, engine_mode=engine_mode)

    chunk_files: List[Tuple[float, str]] = []
    uid = uuid.uuid4().hex[:6]
    try:
        for idx in range(len(cuts) - 1):
            cs, ce = cuts[idx], cuts[idx + 1]
            cpath = str(Path(temp_dir) / f"chk_{uid}_{idx}.mp3")
            subprocess.run(
                [
                    "ffmpeg", "-y", "-v", "error",
                    "-ss", f"{cs:.3f}", "-i", mp3_path,
                    "-t", f"{max(0.5, ce - cs):.3f}",
                    "-c:a", "copy", cpath,
                ],
                stdin=subprocess.DEVNULL,
                check=True,
            )
            chunk_files.append((cs, cpath))

        def _do_chunk(item: Tuple[float, str]) -> Tuple[float, Dict[str, Any]]:
            cs, cp = item
            return cs, transcribe_audio(cp, engine_mode=engine_mode)

        with concurrent.futures.ThreadPoolExecutor(max_workers=min(3, len(chunk_files))) as pool:
            chunk_results = list(pool.map(_do_chunk, chunk_files))

        merged_words: List[Dict[str, Any]] = []
        merged_segs: List[Dict[str, Any]] = []
        texts: List[str] = []
        eng_name = ""
        lang = "en"
        for cs, cres in chunk_results:
            eng_name = eng_name or str(cres.get("engine", ""))
            lang = str(cres.get("language", lang))
            if cres.get("text"):
                texts.append(str(cres["text"]).strip())
            for sg in cres.get("segments", []):
                merged_segs.append({
                    "start": round(float(sg["start"]) + cs, 2),
                    "end": round(float(sg["end"]) + cs, 2),
                    "text": sg["text"],
                })
            for w in cres.get("words", []):
                merged_words.append({
                    "word": w["word"],
                    "start": round(float(w["start"]) + cs, 3),
                    "end": round(float(w["end"]) + cs, 3),
                })

        return {
            "language": lang,
            "text": " ".join(texts),
            "words": sanitize_word_timestamps(merged_words),
            "segments": merged_segs,
            "engine": eng_name or "VAD-Chunked Hybrid ASR",
        }
    finally:
        for _, cp in chunk_files:
            try:
                Path(cp).unlink(missing_ok=True)
            except OSError:
                pass


def transcribe_and_snap_clip(
    video_clip_path: str,
    target_dur: float,
    caption_lang: str = "hinglish",
    temp_dir: str = "temp",
    engine_mode: str = "auto",
    hook_context: str = "",
    payoff_hint: str = "",
) -> Dict[str, Any]:
    Path(temp_dir).mkdir(parents=True, exist_ok=True)
    tmp_mp3 = str(Path(temp_dir) / f"clip_sync_{uuid.uuid4().hex[:8]}.mp3")
    try:
        subprocess.run(
            [
                "ffmpeg", "-y", "-v", "error",
                "-i", video_clip_path,
                "-vn", "-ac", "1", "-ar", "16000", "-b:a", "32k",
                tmp_mp3,
            ],
            stdin=subprocess.DEVNULL,
            check=True,
        )
        file_dur = _get_media_duration(tmp_mp3)
        res = _transcribe_vad_chunked(tmp_mp3, file_dur, temp_dir=temp_dir, engine_mode=engine_mode)
        raw_words = sanitize_word_timestamps(res.get("words", []))
        raw_segs = res.get("segments", [])

        clean_end = _find_clean_sentence_end(
            raw_segs,
            raw_words,
            target_dur,
            file_dur,
            allow_llm_end=(engine_mode != "local_gpu"),
            hook_context=hook_context,
            payoff_hint=payoff_hint,
        )
        snapped_words = [w for w in raw_words if w["start"] < clean_end - 0.10 and w["end"] <= clean_end + 0.04]
        final_words = convert_words_language(snapped_words, caption_lang=caption_lang)
        return {"words": final_words, "clean_end": clean_end, "asr_engine": res.get("engine", "")}
    finally:
        try:
            if Path(tmp_mp3).exists():
                Path(tmp_mp3).unlink()
        except OSError:
            pass


def transcribe_clip_words(
    video_clip_path: str,
    caption_lang: str = "hinglish",
    temp_dir: str = "temp",
) -> List[Dict[str, Any]]:
    dur = _get_media_duration(video_clip_path)
    return transcribe_and_snap_clip(video_clip_path, dur, caption_lang=caption_lang, temp_dir=temp_dir)["words"]


# =============================================================================
# 3. STORY-ARC VIRAL DIRECTOR (GPT-OSS-120B + SEGMENT-ID ANCHORING)
# =============================================================================
def _energy_stats(energy_curve: List[float], start: float, end: float) -> float:
    if not energy_curve:
        return 50.0
    s_idx = max(0, int(start))
    e_idx = min(len(energy_curve), max(s_idx + 1, int(np.ceil(end))))
    window = energy_curve[s_idx:e_idx]
    if not window:
        return 50.0
    score = 0.6 * float(np.mean(window)) + 0.4 * float(np.max(window))
    return round(min(100.0, max(0.0, score)), 1)


def _build_story_safe_transcript(
    segments: List[Dict[str, Any]],
    energy_curve: List[float],
    max_chars: int = 18500,
) -> str:
    lines = []
    for idx, seg in enumerate(segments):
        e_score = int(round(_energy_stats(energy_curve, seg["start"], seg["end"])))
        lines.append((
            idx,
            seg["start"],
            e_score,
            f"[#{idx} | {seg['start']:.1f}s-{seg['end']:.1f}s | E:{e_score}] {seg['text']}",
        ))

    full_text = "\n".join(item[3] for item in lines)
    if len(full_text) <= max_chars:
        return full_text

    total_dur = segments[-1]["end"] if segments else 1.0
    windows = []
    w_start = 0.0
    while w_start < total_dur:
        w_end = w_start + 180.0
        w_items = [x for x in lines if w_start <= x[1] < w_end]
        if len(w_items) >= 4:
            score = float(np.mean([x[2] for x in w_items])) + 0.45 * float(np.max([x[2] for x in w_items]))
            windows.append((w_start, score, w_items))
        w_start += 150.0

    windows.sort(key=lambda t: t[1], reverse=True)
    chosen = []
    used_ids = set()
    char_count = 0

    for ws, sc, w_items in windows:
        if any(abs(ws - prev_ws) < 120.0 for prev_ws, _ in chosen):
            continue
        fresh = [x for x in w_items if x[0] not in used_ids]
        block = "\n".join(x[3] for x in fresh)
        if char_count + len(block) > max_chars and chosen:
            break
        chosen.append((ws, block))
        used_ids.update(x[0] for x in fresh)
        char_count += len(block)

    chosen.sort(key=lambda t: t[0])
    return "\n--- [NEXT VIDEO SECTION] ---\n".join(b for _, b in chosen)


def _extend_past_hanging_ending(
    segments: List[Dict[str, Any]],
    start_id: int,
    end_id: int,
    max_dur: int,
) -> int:
    start_t = segments[start_id]["start"]
    while end_id + 1 < len(segments):
        txt = segments[end_id]["text"].strip()
        if not txt:
            break
        last_tok = _clean_token(txt.split()[-1])
        next_dur = segments[end_id + 1]["end"] - start_t
        if (last_tok in HANGING_END_WORDS or len(txt.split()) < 3) and next_dur <= max_dur + 12:
            end_id += 1
        else:
            break
    return end_id


def _split_long_segments_into_clauses(
    segments: List[Dict[str, Any]],
    words: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """
    Break giant 15-40s ASR blocks into clean 2-6s clauses using word punctuation/pauses
    so Phase-1 LLM sees true sentence/climax boundaries instead of mid-sentence blobs.
    """
    if not segments or not words:
        return segments

    refined: List[Dict[str, Any]] = []
    w_idx = 0
    n_w = len(words)

    for seg in segments:
        s_st = float(seg.get("start", 0.0))
        s_en = float(seg.get("end", s_st))
        if (s_en - s_st) <= 7.0:
            refined.append(seg)
            continue

        while w_idx < n_w and float(words[w_idx]["end"]) < s_st - 0.1:
            w_idx += 1
        j = w_idx
        seg_words: List[Dict[str, Any]] = []
        while j < n_w and float(words[j]["start"]) <= s_en + 0.1:
            seg_words.append(words[j])
            j += 1

        if len(seg_words) < 6:
            refined.append(seg)
            continue

        cur: List[Dict[str, Any]] = []
        for idx, sw in enumerate(seg_words):
            cur.append(sw)
            tok = str(sw["word"]).strip()
            clean = _clean_token(tok)
            gap = (float(seg_words[idx + 1]["start"]) - float(sw["end"])) if idx + 1 < len(seg_words) else 0.5
            span = float(sw["end"]) - float(cur[0]["start"])
            has_term = bool(tok and tok[-1] in ".?!।…")
            should_split = (
                has_term
                or (gap >= 0.26 and span >= 2.2 and clean not in HANGING_END_WORDS)
                or (span >= 5.5 and gap >= 0.14 and clean not in HANGING_END_WORDS)
                or (span >= 6.8 and clean not in HANGING_END_WORDS)
            )
            if should_split or (idx + 1 == len(seg_words)):
                txt = " ".join(str(x["word"]).strip() for x in cur).strip()
                if txt:
                    refined.append({
                        "start": round(float(cur[0]["start"]), 2),
                        "end": round(float(cur[-1]["end"]), 2),
                        "text": txt,
                    })
                cur = []

    return refined or segments


def find_viral_highlights(
    transcript: Dict[str, Any],
    energy_curve: List[float],
    duration: float,
    video_type: str = "informational",
    clip_goal: str = "viral_hook",
    custom_prompt: str = "",
    video_title: str = "",
    num_clips: int = 5,
    min_dur: int = 35,
    max_dur: int = 58,
    needs_word_sync: bool = False,
    fast_llm: bool = False,
    engine_mode: str = "auto",
    vad_per_sec: Optional[List[float]] = None,
    pause_times: Optional[List[float]] = None,
    presence_per_sec: Optional[List[float]] = None,
) -> List[Dict[str, Any]]:
    words = transcript.get("words") or []
    segments = _split_long_segments_into_clauses(transcript.get("segments") or [], words)

    if duration < min_dur + 5:
        min_dur = max(12, int(duration * 0.45))
        max_dur = max(min_dur + 5, int(duration))

    raw_json = None
    llm_provider = "Offline ML Engine"

    if engine_mode != "local_gpu" and segments:
        annotated = _build_story_safe_transcript(segments, energy_curve)
        title_hint = f"VIDEO TITLE: {video_title}\n" if video_title else ""

        goal_hints = {
            "viral_hook": "Prioritize shocking reveals, dramatic turning points, bold mysteries, and irresistible curiosity cliffhangers.",
            "educational": "Prioritize complete mind-blowing facts, counter-intuitive explanations, and crystal-clear lessons with a strong conclusion.",
            "funny_hype": "Prioritize funniest reactions, peak banter, unexpected punchlines, and chaotic hype moments.",
            "motivational": "Prioritize powerful life realizations, intense emotional highs, and memorable takeaways.",
        }
        goal_instruction = goal_hints.get(clip_goal, goal_hints["viral_hook"])

        system_prompt = (
            "You are an elite viral Instagram Reels / TikTok / YouTube Shorts director. "
            "Every clip MUST deliver a COMPLETE narrative arc with an undeniable ending climax: "
            "(1) Scroll-stopping Hook -> (2) Rising tension / explanation -> (3) Satisfying Climax, Punchline, Answer, or Verdict right at the end. "
            "You may flexibly adjust clip duration around the target range so it NEVER cuts mid-sentence or before the payoff. Return ONLY valid JSON."
        )

        flex_min = max(18, min_dur - 6)
        flex_max = min(75, max_dur + 12)
        user_prompt = f"""{title_hint}VIDEO TYPE: {video_type}
TARGET CLIP STYLE: {goal_instruction}
TOTAL LENGTH: {duration:.1f}s

Read the numbered transcript segments ([#ID | start-end | E:score]) carefully and select the TOP {num_clips} non-overlapping viral clips.

STRICT QUALITY RULES:
1. SELF-CONTAINED MINI-STORY RULE: A first-time viewer MUST understand `[start_id]` immediately with zero missing context, and `[end_id]` MUST deliver an undeniable climax, punchline, answer, or takeaway (NOT a trailing process explanation).
2. Pick exact integer "start_id" and "end_id" from [#ID] tags (~{min_dur}-{max_dur}s preferred, flexibly {flex_min}-{flex_max}s if needed to finish the climax cleanly!).
3. Prefer complete arcs strictly inside `[0..{max(15.0, duration - 3.0):.0f}s]` rather than clips touching the final edge unless the whole video ends there.
4. "ending_quote": quote the EXACT final 4-6 words spoken at `end_id` so the ending climax is verified directly from text.
5. "hook_title" MUST be punchy ENGLISH, 3 to 5 words MAX, ALL CAPS.
6. Write "social_caption": a punchy 1-line Instagram/TikTok caption with 4 viral hashtags.

Return strictly this JSON:
{{
  "clips": [
    {{
      "start_id": 42,
      "end_id": 51,
      "hook_title": "HOW ONE MOMENT CHANGED EVERYTHING",
      "category": "Shocking Story / Reaction / Fact / Insight",
      "opening_hook": "What grabs attention in the first 3 seconds.",
      "ending_quote": "exact last words spoken at end_id",
      "ending_payoff": "The twist, punchline, or cliffhanger that completes the clip.",
      "reason": "One concise sentence explaining why viewers will watch till the end.",
      "social_caption": "You won't believe how this ended 🤯🔥 #viral #reels #shorts #trending",
      "hook_score": 94,
      "coherence_score": 92
    }}
  ]
}}

NUMBERED TRANSCRIPT:
{annotated}
"""
        raw_json, llm_provider = call_hybrid_llm(
            prompt=user_prompt,
            system_prompt=system_prompt,
            json_mode=True,
            temperature=0.25,
            fast=fast_llm,
            max_tokens=1500,
        )

    words = transcript.get("words", [])
    results = []

    if raw_json:
        try:
            parsed = json.loads(raw_json)
        except json.JSONDecodeError:
            match = re.search(r"\{.*\}", raw_json, re.DOTALL)
            parsed = json.loads(match.group(0)) if match else {"clips": []}
        raw_clips = parsed.get("clips", [])
    else:
        raw_clips = []

    # Fallback / Local Hybrid ML Ranker path when LLM is skipped or offline
    if not raw_clips:
        ml_cands = propose_ml_candidate_windows(
            duration=duration,
            energy_curve=energy_curve,
            segments=segments,
            vad_per_sec=vad_per_sec,
            pause_times=pause_times,
            presence_per_sec=presence_per_sec,
            min_dur=min_dur,
            max_dur=max_dur,
            top_k=num_clips,
        )
        for rank_i, cand in enumerate(ml_cands, 1):
            s_t, e_t = cand["start"], cand["end"]
            feats = cand["features"]
            clip_words = []
            if not needs_word_sync and words:
                clip_words = [
                    {
                        "word": w["word"],
                        "start": round(max(0.0, w["start"] - s_t), 3),
                        "end": round(max(0.05, w["end"] - s_t), 3),
                    }
                    for w in words
                    if w["end"] > s_t and w["start"] < e_t
                ]
            a_score = _energy_stats(energy_curve, s_t, e_t)
            results.append({
                "rank": rank_i,
                "start": s_t,
                "end": e_t,
                "duration": round(e_t - s_t, 2),
                "hook_title": f"HIGHLIGHT CLIP #{rank_i}",
                "category": "LightGBM Hybrid Peak",
                "opening_hook": cand["ml_reason"],
                "ending_payoff": "Aligned cleanly to Silero VAD speech pause boundary.",
                "reason": f"Selected by LightGBM Hybrid Ranker: {cand['ml_reason']}.",
                "social_caption": "Top moment selected by ClipPulse Hybrid AI! #shorts #reels #clips",
                "virality_score": cand["ml_score"],
                "ml_score": cand["ml_score"],
                "ml_reason": cand["ml_reason"],
                "vad_speech_pct": int(round(feats["speech_density_vad"] * 100)),
                "hook_score": round(min(98.0, max(72.0, cand["ml_score"] + 1.5)), 1),
                "coherence_score": round(min(96.0, 82.0 + feats["sentence_boundary_fit"] * 12.0), 1),
                "audio_energy_score": a_score,
                "llm_provider": llm_provider,
                "video_type": video_type,
                "needs_word_sync": needs_word_sync or (len(clip_words) == 0),
                "needs_title_from_clip": True,
                "words": clip_words,
            })
        return results

    for c in raw_clips:
        s_id = c.get("start_id")
        e_id = c.get("end_id")
        if isinstance(s_id, (int, float)) and isinstance(e_id, (int, float)) and segments:
            s_i = max(0, min(len(segments) - 1, int(s_id)))
            e_i = max(s_i, min(len(segments) - 1, int(e_id)))
            e_i = _extend_past_hanging_ending(segments, s_i, e_i, max_dur=max_dur)
            raw_start = float(segments[s_i]["start"])
            raw_end = float(segments[e_i]["end"])
            while (raw_end - raw_start) < min_dur and e_i + 1 < len(segments):
                e_i += 1
                raw_end = float(segments[e_i]["end"])
            while (raw_end - raw_start) < max(18, min_dur - 4) and s_i > 0:
                s_i -= 1
                raw_start = float(segments[s_i]["start"])
            e_i = _extend_past_hanging_ending(segments, s_i, e_i, max_dur=max_dur + 8)
            raw_end = float(segments[e_i]["end"])
            while (raw_end - raw_start) > max_dur + 20 and e_i > s_i:
                e_i -= 1
                raw_end = float(segments[e_i]["end"])
            start = max(0.0, round(raw_start - 0.28, 2))
            end = min(duration, round(raw_end + 0.45, 2))
        else:
            raw_s = max(0.0, float(c.get("start", 0.0)))
            raw_e = min(duration, float(c.get("end", raw_s + min_dur)))
            if raw_e - raw_s < min_dur:
                raw_e = min(duration, raw_s + min_dur)
            if raw_e - raw_s > max_dur + 15:
                raw_e = min(duration, raw_s + max_dur)
            start = max(0.0, round(raw_s - 0.28, 2))
            end = min(duration, round(raw_e + 0.45, 2))

        hook_score = float(np.clip(float(c.get("hook_score", 82)), 0, 100))
        coherence_score = float(np.clip(float(c.get("coherence_score", 82)), 0, 100))
        audio_score = _energy_stats(energy_curve, start, end)

        clip_words = []
        if not needs_word_sync and words:
            clip_words = [
                {
                    "word": w["word"],
                    "start": round(max(0.0, w["start"] - start), 3),
                    "end": round(max(0.05, w["end"] - start), 3),
                }
                for w in words
                if w["end"] > start and w["start"] < end
            ]

        seg_txt = " ".join(
            str(sg.get("text", "")).strip()
            for sg in segments
            if sg.get("end", 0) >= start and sg.get("start", 0) <= end
        )
        feats = extract_window_features(
            start_s=start,
            end_s=end,
            total_dur_s=duration,
            energy_curve=energy_curve,
            words=clip_words,
            text=seg_txt,
            vad_per_sec=vad_per_sec,
            pause_times=pause_times,
            presence_per_sec=presence_per_sec,
        )
        ml_sc, ml_why = score_window_with_ml(feats)
        story_score = 0.45 * hook_score + 0.35 * coherence_score + 0.20 * audio_score
        virality_score = round(0.70 * story_score + 0.30 * ml_sc, 1)

        results.append({
            "start": round(start, 2),
            "end": round(end, 2),
            "duration": round(end - start, 2),
            "hook_title": str(c.get("hook_title", "VIRAL MOMENT")).strip()[:46],
            "category": str(c.get("category", "Highlight")).strip(),
            "opening_hook": str(c.get("opening_hook", "")).strip(),
            "ending_payoff": str(c.get("ending_payoff", "")).strip(),
            "reason": str(c.get("reason", "")).strip(),
            "social_caption": str(c.get("social_caption", "")).strip(),
            "virality_score": virality_score,
            "ml_score": ml_sc,
            "ml_reason": ml_why,
            "vad_speech_pct": int(round(feats["speech_density_vad"] * 100)),
            "hook_score": round(hook_score, 1),
            "coherence_score": round(coherence_score, 1),
            "audio_energy_score": audio_score,
            "llm_provider": llm_provider,
            "video_type": video_type,
            "needs_word_sync": needs_word_sync or (len(clip_words) == 0),
            "needs_title_from_clip": False,
            "words": clip_words,
        })

    results.sort(key=lambda x: x["virality_score"], reverse=True)
    for idx, clip in enumerate(results, 1):
        clip["rank"] = idx
    return results


def analyze_video(
    source: str,
    video_type: str = "full_video",
    clip_goal: str = "viral_hook",
    fast_heatmap_mode: bool = False,
    custom_prompt: str = "",
    num_clips: int = 5,
    min_dur: int = 35,
    max_dur: int = 55,
    temp_dir: str = "temp",
    status_cb: Optional[Callable[[str], None]] = None,
    progress_cb: Optional[Callable[[float, str], None]] = None,
    start_offset: float = 0.0,
    engine_mode: str = "auto",
    **kwargs: Any,
) -> Dict[str, Any]:
    """
    Two high-speed Phase 1 pathways:
    1. FAST HEATMAP MODE (Best for Livestreams / Ended Streams / Long VODs):
       Pulls YouTube's Most-Replayed Heatmap in ~2.5s and instantly jumps to the top
       most-watched peaks (ZERO full-stream scan!).
    2. STORY-ARC MODE (Default for Explainers / Podcasts):
       Pulls YouTube captions + heatmap in ~3s and runs 120B Story-Arc Director.
    """
    def log(msg: str, frac: Optional[float] = None):
        if status_cb:
            status_cb(msg)
        if progress_cb and frac is not None:
            progress_cb(max(0.0, min(1.0, frac)), msg)

    timings: Dict[str, float] = {}
    t_total = time.perf_counter()

    yt_meta = None
    if start_offset <= 0.0 and _is_url(source):
        start_offset = _parse_url_timestamp(source)

    if _is_url(source):
        log(
            "Fetching YouTube replay heatmap and HD metadata...",
            0.15,
        ) if fast_heatmap_mode else log(
            "Fetching YouTube captions, heatmap, and stream metadata...",
            0.15,
        )
        t0 = time.perf_counter()
        yt_meta = _fetch_youtube_fast_metadata(
            source,
            prefer_720p=True,
            skip_subtitles=fast_heatmap_mode,
        )
        timings["meta_subs_s"] = round(time.perf_counter() - t0, 2)

    # FAST PATH: Instant YouTube Heatmap Peak Extraction (finishes Phase 1 in ~2.5-3.5s!)
    if fast_heatmap_mode and yt_meta and len(yt_meta.get("heatmap", [])) >= 5:
        log("Viewer replay heatmap found — jumping straight to top peaks...", 0.70)
        duration = yt_meta["duration"]
        energy_curve = _build_heatmap_or_pace_curve(duration, yt_meta["heatmap"], [])
        clips = _extract_heatmap_peak_clips(
            heatmap=yt_meta["heatmap"],
            duration=duration,
            video_type=video_type,
            video_title=yt_meta["title"],
            num_clips=num_clips,
            min_dur=min_dur,
            max_dur=max_dur,
            min_start_sec=start_offset,
        )
        timings["scoring_s"] = 0.02
        timings["phase1_total_s"] = round(time.perf_counter() - t_total, 2)
        log("Top replay moments selected.", 1.0)
        return {
            "audio_info": {
                "job_id": uuid.uuid4().hex[:8],
                "source": source,
                "source_type": "youtube_heatmap_instant",
                "title": yt_meta["title"],
                "direct_mp4": yt_meta["direct_mp4"],
                "http_headers": yt_meta["http_headers"],
                "mp3_path": None,
                "size_mb": 0.02,
                "duration": duration,
            },
            "energy_curve": energy_curve,
            "transcript": {"language": "auto", "text": "", "words": [], "segments": []},
            "video_type": video_type,
            "clip_goal": clip_goal,
            "discovery_mode": "Instant Most-Replayed Heatmap",
            "clips": clips,
            "timings": timings,
        }

    vad_per_sec: Optional[List[float]] = None
    pause_times: Optional[List[float]] = None
    presence_sec: Optional[List[float]] = None
    window_shift_s: float = 0.0

    # FAST CAPTION PATH (if YouTube captions exist)
    if yt_meta and len(yt_meta.get("segments", [])) >= 4:
        log("Captions loaded — computing audience pace curve...", 0.45)
        duration = yt_meta["duration"]
        energy_curve = _build_heatmap_or_pace_curve(duration, yt_meta["heatmap"], yt_meta["segments"])
        audio_info = {
            "job_id": uuid.uuid4().hex[:8],
            "source": source,
            "source_type": "youtube_fast_subs",
            "title": yt_meta["title"],
            "direct_mp4": yt_meta["direct_mp4"],
            "http_headers": yt_meta["http_headers"],
            "mp3_path": None,
            "size_mb": 0.05,
            "duration": duration,
        }
        transcript = {
            "language": "auto",
            "text": " ".join(s["text"] for s in yt_meta["segments"]),
            "words": [],
            "segments": yt_meta["segments"],
        }
        needs_word_sync = True
    else:
        # Local file OR stream with neither heatmap nor subtitles yet
        if start_offset <= 0.0 and _is_url(source):
            start_offset = _parse_url_timestamp(source)

        scan_cap = 90 if (fast_heatmap_mode and _is_url(source)) else (240 if _is_url(source) else None)
        log("Extracting 16 kHz mono audio & Silero VAD profile...", 0.25)
        t0 = time.perf_counter()
        prefetched_audio_url = (
            (yt_meta.get("direct_audio") or (yt_meta.get("direct_mp4") or {}).get("a"))
            if yt_meta else None
        )
        audio_info = extract_compressed_audio(
            source,
            temp_dir=temp_dir,
            max_scan_seconds=scan_cap,
            start_offset=start_offset,
            direct_audio_url=prefetched_audio_url,
            http_headers=yt_meta.get("http_headers") if yt_meta else None,
        )
        if yt_meta:
            audio_info["direct_mp4"] = yt_meta.get("direct_mp4")
            audio_info["http_headers"] = yt_meta.get("http_headers", {})
            audio_info["title"] = yt_meta.get("title", "")
        timings["audio_extract_s"] = round(time.perf_counter() - t0, 2)

        log("Running Silero VAD ONNX & 1-4 kHz acoustic excitement scan...", 0.40)
        t0 = time.perf_counter()
        energy_curve = compute_audio_energy(audio_info["mp3_path"])
        try:
            pcm_16k = decode_audio_pcm_16k(audio_info["mp3_path"])
            vad_res = analyze_silero_vad(audio_info["mp3_path"], samples_16k=pcm_16k)
            vad_per_sec = vad_res["vad_per_sec"]
            pause_times = vad_res["pause_times"]
            presence_sec = compute_vocal_presence_per_sec(pcm_16k)
        except Exception:
            vad_per_sec, pause_times, presence_sec = None, None, None
        timings["audio_energy_s"] = round(time.perf_counter() - t0, 2)
        window_shift_s = float(audio_info.get("start_offset", 0.0) or 0.0)

        # Ultra-fast Local LightGBM + Silero VAD shortcut for long local files or local_gpu mode!
        if engine_mode == "local_gpu" or (fast_heatmap_mode and float(audio_info["duration"]) > 110.0):
            log("Scoring windows locally with Silero VAD + LightGBM Hybrid Ranker...", 0.72)
            transcript = {"language": "auto", "text": "", "words": [], "segments": []}
            timings["transcribe_s"] = 0.0
            needs_word_sync = True
        else:
            log("Transcribing speech (VAD-chunked Groq / CUDA Whisper)...", 0.55)
            t0 = time.perf_counter()
            transcript = _transcribe_vad_chunked(
                audio_info["mp3_path"],
                float(audio_info["duration"]),
                temp_dir=temp_dir,
                engine_mode=engine_mode,
                max_chunk_s=26.0,
                pause_times=pause_times,
            )
            timings["transcribe_s"] = round(time.perf_counter() - t0, 2)
            needs_word_sync = False

    log(f"Selecting top {num_clips} viral arcs (Hybrid LightGBM + LLM)...", 0.78)
    t0 = time.perf_counter()
    # Keep scoring duration matched to the actual analyzed span (not full 1hr+ video when scanning a window)
    if audio_info.get("source_type") in ("youtube_fast_subs", "youtube_heatmap_instant"):
        dur_target = yt_meta["duration"] if (yt_meta and yt_meta.get("duration", 0) > 0) else audio_info["duration"]
    else:
        dur_target = float(audio_info["duration"])
    clips = find_viral_highlights(
        transcript=transcript,
        energy_curve=energy_curve,
        duration=dur_target,
        video_type=video_type,
        clip_goal=clip_goal,
        custom_prompt=custom_prompt,
        video_title=audio_info.get("title", ""),
        num_clips=num_clips,
        min_dur=min_dur,
        max_dur=max_dur,
        needs_word_sync=needs_word_sync,
        fast_llm=fast_heatmap_mode,
        engine_mode=engine_mode,
        vad_per_sec=vad_per_sec,
        pause_times=pause_times,
        presence_per_sec=presence_sec,
    )
    if window_shift_s > 0.0:
        for seg in transcript.get("segments", []):
            seg["start"] = round(float(seg["start"]) + window_shift_s, 2)
            seg["end"] = round(float(seg["end"]) + window_shift_s, 2)
            for w in seg.get("words", []):
                w["start"] = round(float(w["start"]) + window_shift_s, 2)
                w["end"] = round(float(w["end"]) + window_shift_s, 2)
        for c in clips:
            c["start"] = round(float(c["start"]) + window_shift_s, 2)
            c["end"] = round(float(c["end"]) + window_shift_s, 2)
    timings["scoring_s"] = round(time.perf_counter() - t0, 2)
    timings["phase1_total_s"] = round(time.perf_counter() - t_total, 2)
    log("Highlight discovery complete.", 1.0)

    disc_label = (
        "Local GPU LightGBM + Silero VAD"
        if engine_mode == "local_gpu"
        else ("Hybrid LightGBM + Story AI" if fast_heatmap_mode else "120B Story-Arc + LightGBM Hybrid")
    )

    return {
        "audio_info": audio_info,
        "energy_curve": energy_curve,
        "transcript": transcript,
        "video_type": video_type,
        "clip_goal": clip_goal,
        "discovery_mode": disc_label,
        "clips": clips,
        "timings": timings,
    }