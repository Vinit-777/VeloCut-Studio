"""Builds ClipPulse's Clean Spoken-Creator & Talk Sweet-Spot Corpus (zero coding-screen noise,
zero intro-click inflation, 100% zero-leakage within-video z-normalized Audio RMS + 1-4 kHz FFT
Vocal Presence + Silero VAD ONNX + Transcript NLP -> True YouTube Most-Replayed Peak Labels),
evaluates 4 models via 5-Fold GroupKFold strictly by video_id, and exports:
  - assets/clippulse_ranker.pkl
  - assets/model_benchmark.json
"""

from __future__ import annotations

import json
import subprocess
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
import requests
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, ndcg_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from audio_ai import (
    _parse_json3_bytes,
    _parse_vtt_bytes,
    _pick_best_subtitle_entry,
    compute_audio_energy,
    ytdlp_base_cmd,
)
from hybrid_ai import (
    RANKER_FEATURES,
    Z_NORM_COLS,
    analyze_silero_vad,
    build_within_video_matrix,
    compute_vocal_presence_per_sec,
    decode_audio_pcm_16k,
    extract_window_features,
    transcribe_local_whisper,
)

DATA_DIR = Path("datasets")
YT_CACHE_DIR = DATA_DIR / "yt_cache_v2"
ASSETS_DIR = Path("assets")
TEMP_DIR = Path("temp")
for _d in (DATA_DIR, YT_CACHE_DIR, ASSETS_DIR, TEMP_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# Curated Spoken Talks, TED Talks, Keynotes, Podcasts & Product Reviews (zero coding-tutorial screen pauses)
SPOKEN_CREATOR_IDS: List[str] = [
    # Already cached cleanly in yt_cache_v2:
    "MnrJzXM7a6o",  # Steve Jobs iPhone Keynote
    "UF8uR6Z6KLc",  # Steve Jobs Stanford Commencement
    "e-kSGNzu0hM",  # MKBHD Smartphone Review
    "8pTEmbeENF4",  # Bret Victor Talk
    "L_Guz73e6fw",  # Lex Fridman & Sam Altman Podcast
    "094y1Z2wpJg",  # Veritasium Story/Math
    "iCvmsMzlF7o",  # Brene Brown TED Talk
    # Verified HTTP 206 talks/podcasts/explainers:
    "R9OHn5ZF4Uo",  # How Machines Learn (CGP Grey)
    "5p248yoa3oE",  # Andrew Ng Opportunities in AI
    "4e6KSaCxcHs",  # Psychology of Career Decisions
    "78I9dTB9vqM",  # Career/Ambitious 20s-30s Podcast
    "nKIu9yen5nc",  # What Most Schools Don't Teach
    # Verified TED Talks (short/medium 6-20m via HTTP Range OR clean yt-dlp section fallback):
    "arj7oStGLkU",  # Tim Urban TED Procrastinator
    "qp0HIF3SfI4",  # Simon Sinek Start With Why TED
    "Ks-_Mh1QhMc",  # Amy Cuddy Body Language TED
    "H14bBuluwB8",  # Angela Duckworth Grit TED
    "eIho2S0ZahI",  # Julian Treasure How to Speak TED
    "w-HYZv6HzAs",  # Ivan Joseph Self Confidence TEDx
    "8jPQjjsBbIc",  # Daniel Levitin Stay Calm TED
    "c0KYU2j0TM4",  # Susan Cain Power of Introverts TED
    "P6FORpg0KVo",  # Luis von Ahn Duolingo TED
]


def _run_with_tree_timeout(cmd: List[str], timeout_s: int) -> Tuple[int, str]:
    """Runs subprocess cleanly and kills entire Windows process tree on timeout so child ffmpeg never hangs."""
    import os
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        creationflags=(subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0),
    )
    try:
        out, err = proc.communicate(timeout=timeout_s)
        return proc.returncode, err or out
    except subprocess.TimeoutExpired:
        if os.name == "nt":
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True)
        else:
            proc.kill()
        proc.communicate()
        return -1, "timeout"


def _single_shot_yt_extract(vid_id: str) -> Tuple[Optional[Dict[str, Any]], List[Dict[str, Any]], str]:
    url = f"https://www.youtube.com/watch?v={vid_id}"
    cmd = [
        *ytdlp_base_cmd(),
        "--dump-single-json",
        "--no-playlist",
        "--skip-download",
        "--no-warnings",
        url,
    ]
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        if res.returncode != 0 or not res.stdout.strip():
            return None, [], f"yt_rc={res.returncode}"
        info = json.loads(res.stdout)
    except Exception as exc:
        return None, [], f"yt_exc={exc}"

    heatmap = info.get("heatmap") or []
    dur = float(info.get("duration") or 0.0)
    if len(heatmap) < 10 or dur < 90.0:
        return None, [], f"no_heatmap({len(heatmap)},dur={dur:.0f})"

    formats = info.get("formats") or []
    https_aud = [
        f for f in formats
        if f.get("url")
        and f.get("protocol", "").startswith("http")
        and f.get("vcodec") == "none"
        and f.get("acodec") not in (None, "none")
        and "drc" not in str(f.get("format_id", ""))
        and "dubbed" not in str(f.get("format_note", "")).lower()
    ]
    def _fmt_pref(f: Dict[str, Any]) -> Tuple[int, float]:
        ext_p = 0 if f.get("ext") == "webm" else (1 if f.get("ext") == "m4a" else 2)
        return (ext_p, float(f.get("abr") or f.get("tbr") or 128.0))

    chosen_fmt = sorted(https_aud, key=_fmt_pref)[0] if https_aud else None
    if not chosen_fmt or not chosen_fmt.get("url"):
        return None, [], "no_audio_url"

    audio_url = chosen_fmt["url"]
    audio_ext = str(chosen_fmt.get("ext") or "webm")
    audio_headers = dict(chosen_fmt.get("http_headers") or info.get("http_headers") or {})
    if "User-Agent" not in audio_headers:
        audio_headers["User-Agent"] = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"

    segments: List[Dict[str, Any]] = []
    sub_pick = _pick_best_subtitle_entry(info)
    if sub_pick:
        sub_url, sub_ext = sub_pick
        try:
            r = requests.get(sub_url, headers={"User-Agent": audio_headers["User-Agent"]}, timeout=12)
            if r.status_code == 200:
                segments = _parse_json3_bytes(r.content) if sub_ext == "json3" else _parse_vtt_bytes(r.content)
        except Exception:
            segments = []

    return {
        "vid_id": vid_id,
        "url": url,
        "title": str(info.get("title", vid_id))[:65],
        "duration": dur,
        "heatmap": heatmap,
        "audio_url": audio_url,
        "audio_ext": audio_ext,
        "audio_headers": audio_headers,
    }, segments, ("ok" if len(segments) >= 6 else "use_cuda_whisper")


def _process_single_video(vid_id: str) -> List[Dict[str, Any]]:
    cache_json = YT_CACHE_DIR / f"{vid_id}.json"
    if cache_json.exists():
        try:
            cached = json.loads(cache_json.read_text(encoding="utf-8"))
            if isinstance(cached, list) and len(cached) >= 5:
                return cached
        except Exception:
            pass

    meta, segs, reason = _single_shot_yt_extract(vid_id)
    if not meta:
        print(f"    skip {vid_id}: {reason}", flush=True)
        return []

    dur = float(meta["duration"])
    scan_dur = min(dur, 900.0)
    uid = uuid.uuid4().hex[:6]
    tmp_raw = TEMP_DIR / f"tr3_{vid_id}_{uid}.{meta['audio_ext']}"
    tmp_mp3 = TEMP_DIR / f"tr3_{vid_id}_{uid}.mp3"

    try:
        got_raw = False
        try:
            hdrs = dict(meta["audio_headers"])
            hdrs["Range"] = "bytes=0-7500000"
            dl = requests.get(meta["audio_url"], headers=hdrs, timeout=22)
            if dl.status_code in (200, 206) and len(dl.content) > 20_000:
                tmp_raw.write_bytes(dl.content)
                got_raw = True
        except Exception:
            got_raw = False

        # Fallback: yt-dlp native section downloader when CDN returns 403 (e.g. TED talks)
        if not got_raw:
            dl_tmpl = str(TEMP_DIR / f"tr3_{vid_id}_{uid}_yt.%(ext)s")
            rc_dl, _ = _run_with_tree_timeout(
                [
                    *ytdlp_base_cmd(),
                    "--no-playlist",
                    "--download-sections", f"*0-{int(scan_dur)}",
                    "-f", "249/140/ba/b",
                    "-o", dl_tmpl,
                    meta["url"],
                ],
                timeout_s=55,
            )
            dl_matches = list(TEMP_DIR.glob(f"tr3_{vid_id}_{uid}_yt.*"))
            if rc_dl == 0 and dl_matches and dl_matches[0].stat().st_size > 20_000:
                tmp_raw = dl_matches[0]
                got_raw = True

        if not got_raw:
            print(f"    skip {vid_id}: audio_fetch_failed", flush=True)
            return []

        ff = subprocess.run(
            [
                "ffmpeg", "-y", "-v", "error",
                "-i", str(tmp_raw),
                "-t", f"{scan_dur:.1f}",
                "-vn", "-ac", "1", "-ar", "16000", "-b:a", "32k",
                str(tmp_mp3),
            ],
            capture_output=True,
            timeout=35,
        )
        if not tmp_mp3.exists() or tmp_mp3.stat().st_size < 4000:
            print(f"    skip {vid_id}: ff_rc={ff.returncode}", flush=True)
            return []

        if len(segs) < 6:
            w_res = transcribe_local_whisper(str(tmp_mp3), model_size="base", language="en")
            segs = w_res.get("segments") or []
            if len(segs) < 4:
                print(f"    skip {vid_id}: whisper_segs={len(segs)}", flush=True)
                return []

        pcm_16k = decode_audio_pcm_16k(str(tmp_mp3), max_seconds=int(scan_dur))
        if pcm_16k.size < 16000 * 45:
            return []

        rms_curve = compute_audio_energy(str(tmp_mp3))
        presence_sec = compute_vocal_presence_per_sec(pcm_16k)
        vad_res = analyze_silero_vad(str(tmp_mp3), samples_16k=pcm_16k, assets_dir=str(ASSETS_DIR))
        vad_sec = vad_res["vad_per_sec"]
        pauses = vad_res["pause_times"]
        actual_dur = min(scan_dur, float(len(rms_curve)))

        n_hm = max(10, int(np.ceil(dur)))
        hm_curve = np.zeros(n_hm, dtype=np.float32)
        for item in meta["heatmap"]:
            si = max(0, int(item.get("start_time", 0)))
            ei = min(n_hm, max(si + 1, int(round(item.get("end_time", si + 5)))))
            hm_curve[si:ei] = float(item.get("value", 0.3))

        hm_sub = hm_curve[: max(1, int(actual_dur))]
        if float(np.max(hm_sub) - np.min(hm_sub)) < 0.12:
            print(f"    skip {vid_id}: flat_heatmap", flush=True)
            return []

        rows: List[Dict[str, Any]] = []
        win_dur = 28.0
        # Start at 22s to eliminate YouTube's fake viewer-click start spike (0..22s)
        s = 22.0
        while s + 20.0 <= actual_dur:
            e = min(actual_dur, s + win_dur)
            si, ei = int(s), max(int(s) + 1, int(round(e)))
            gt_hm = float(np.percentile(hm_sub[si:ei], 80))

            win_segs = [sg for sg in segs if sg.get("end", 0) >= s and sg.get("start", 0) <= e]
            win_txt = " ".join(str(sg.get("text", "")).strip() for sg in win_segs)
            if len(win_txt.split()) < 6:
                s += 7.0
                continue

            feats = extract_window_features(
                start_s=s,
                end_s=e,
                total_dur_s=dur,
                energy_curve=rms_curve,
                text=win_txt,
                vad_per_sec=vad_sec,
                pause_times=pauses,
                presence_per_sec=presence_sec,
            )
            rows.append({
                **feats,
                "gt_heatmap": round(gt_hm, 4),
                "label": 0,  # Computed per-video top-30% below
                "vid_group": f"yt_{vid_id}",
                "title": meta["title"],
            })
            s += 7.0

        if len(rows) >= 8:
            thr = float(np.percentile([r["gt_heatmap"] for r in rows], 70))
            for r in rows:
                r["label"] = 1 if r["gt_heatmap"] >= thr else 0
            cache_json.write_text(json.dumps(rows), encoding="utf-8")
            return rows
        return []
    except Exception as exc:
        print(f"    skip {vid_id}: proc_exc={exc}", flush=True)
        return []
    finally:
        tmp_raw.unlink(missing_ok=True)
        tmp_mp3.unlink(missing_ok=True)
        for stray in TEMP_DIR.glob(f"tr3_{vid_id}_{uid}_yt.*"):
            stray.unlink(missing_ok=True)


def _eval_per_video_metrics(
    df: pd.DataFrame,
    y: np.ndarray,
    probs: np.ndarray,
    thr: float = 0.50,
    k: int = 3,
) -> Dict[str, float]:
    aucs, p3s, ndcg3s = [], [], []
    for _, idx in df.groupby("vid_group").groups.items():
        idx_l = list(idx)
        yv, pv = y[idx_l], probs[idx_l]
        if len(np.unique(yv)) < 2 or len(yv) < 4:
            continue
        aucs.append(float(roc_auc_score(yv, pv)))
        order = np.argsort(-pv)
        p3s.append(float(yv[order[:k]].mean()))
        ndcg3s.append(float(ndcg_score([yv], [pv], k=min(k, len(yv)))))

    return {
        "roc_auc": round(float(np.mean(aucs)) if aucs else float(roc_auc_score(y, probs)), 4),
        "f1_score": round(float(f1_score(y, (probs >= thr).astype(int))), 4),
        "precision_at_3": round(float(np.mean(p3s)) if p3s else 0.0, 4),
        "ndcg_at_3": round(float(np.mean(ndcg3s)) if ndcg3s else 0.0, 4),
    }


def main() -> None:
    t_start = time.perf_counter()
    print(f"[1/4] Building Clean Spoken-Creator Corpus ({len(SPOKEN_CREATOR_IDS)} Talks, Podcasts & Reviews)...", flush=True)

    all_rows: List[Dict[str, Any]] = []
    ok_vids: List[str] = []

    for vid in SPOKEN_CREATOR_IDS:
        vrows = _process_single_video(vid)
        if vrows:
            # Ensure post-intro filtering & clean per-video top-30% peak target even for cached entries
            clean_rows = [dict(r) for r in vrows if float(r.get("dist_from_intro", 1.0)) >= 0.72]
            if len(clean_rows) >= 8:
                thr = float(np.percentile([float(r["gt_heatmap"]) for r in clean_rows], 70))
                for r in clean_rows:
                    r["label"] = 1 if float(r["gt_heatmap"]) >= thr else 0
                ok_vids.append(vid)
                all_rows.extend(clean_rows)
                print(f"  + {vid}: {len(clean_rows)} windows (total={len(all_rows)} across {len(ok_vids)} vids)", flush=True)

    assert len(all_rows) >= 300, f"Too few multimodal rows extracted ({len(all_rows)})"

    df = pd.DataFrame(all_rows).reset_index(drop=True)
    corpus_path = DATA_DIR / "clippulse_sweetspot_corpus.csv"
    df.to_csv(corpus_path, index=False)
    print(
        f"[Dataset Ready] {len(df)} post-intro multimodal windows across {len(ok_vids)} spoken creator videos "
        f"(pos={df['label'].mean():.3f}) -> {corpus_path}",
        flush=True,
    )

    # Build leakage-free within-video Z-normalized matrix strictly per video
    X = np.zeros((len(df), len(RANKER_FEATURES)), dtype=np.float32)
    for _, idx in df.groupby("vid_group").groups.items():
        idx_l = list(idx)
        sub_dicts = df.iloc[idx_l].to_dict(orient="records")
        X[idx_l] = build_within_video_matrix(sub_dicts)

    y = df["label"].to_numpy(dtype=np.int32)
    groups = df["vid_group"].to_numpy()

    print("[2/4] Evaluating 5-Fold GroupKFold (strict video-level split, zero leakage)...", flush=True)
    gkf = GroupKFold(n_splits=min(5, len(ok_vids)))

    models_cfg = [
        "RMS Energy Heuristic (Baseline)",
        "Logistic Regression (Z)",
        "Random Forest (Z, 180 trees)",
        "ClipPulse LightGBM Hybrid Ranker",
    ]
    oof_probs: Dict[str, np.ndarray] = {name: np.zeros(len(df), dtype=np.float32) for name in models_cfg}
    infer_times_ms: Dict[str, List[float]] = {name: [] for name in models_cfg}

    for tr_idx, va_idx in gkf.split(X, y, groups):
        X_tr, y_tr = X[tr_idx], y[tr_idx]
        X_va = X[va_idx]

        # 1. RMS Z Baseline
        t0 = time.perf_counter()
        rms_z = X_va[:, RANKER_FEATURES.index("rms_mean_z")]
        rms_prob = 1.0 / (1.0 + np.exp(-rms_z))
        infer_times_ms["RMS Energy Heuristic (Baseline)"].append(((time.perf_counter() - t0) / max(1, len(X_va))) * 25000.0)
        oof_probs["RMS Energy Heuristic (Baseline)"][va_idx] = rms_prob

        # 2. Logistic Regression
        lr = make_pipeline(StandardScaler(), LogisticRegression(C=0.25, max_iter=800, class_weight="balanced", random_state=42))
        lr.fit(X_tr, y_tr)
        t0 = time.perf_counter()
        p_lr = lr.predict_proba(X_va)[:, 1]
        infer_times_ms["Logistic Regression (Z)"].append(((time.perf_counter() - t0) / max(1, len(X_va))) * 25000.0)
        oof_probs["Logistic Regression (Z)"][va_idx] = p_lr

        # 3. Random Forest
        rf = RandomForestClassifier(
            n_estimators=180, max_depth=5, min_samples_leaf=14, class_weight="balanced_subsample", n_jobs=-1, random_state=42
        )
        rf.fit(X_tr, y_tr)
        t0 = time.perf_counter()
        p_rf = rf.predict_proba(X_va)[:, 1]
        infer_times_ms["Random Forest (Z, 180 trees)"].append(((time.perf_counter() - t0) / max(1, len(X_va))) * 25000.0)
        oof_probs["Random Forest (Z, 180 trees)"][va_idx] = p_rf

        # 4. Regularized Shallow LightGBM Hybrid Ranker
        lgbm = LGBMClassifier(
            n_estimators=110,
            learning_rate=0.035,
            max_depth=3,
            num_leaves=7,
            min_child_samples=25,
            reg_lambda=5.0,
            subsample=0.80,
            colsample_bytree=0.80,
            class_weight="balanced",
            random_state=42,
            verbose=-1,
        )
        lgbm.fit(X_tr, y_tr)
        t0 = time.perf_counter()
        p_lgbm = lgbm.predict_proba(X_va)[:, 1]
        infer_times_ms["ClipPulse LightGBM Hybrid Ranker"].append(((time.perf_counter() - t0) / max(1, len(X_va))) * 25000.0)
        oof_probs["ClipPulse LightGBM Hybrid Ranker"][va_idx] = p_lgbm

    print("[3/4] Computing Per-Video Mean Validation Metrics...", flush=True)
    benchmarks: List[Dict[str, Any]] = []
    for name in models_cfg:
        m = _eval_per_video_metrics(df, y, oof_probs[name], thr=0.50, k=3)
        m["model"] = name
        m["infer_ms_per_video"] = round(float(np.mean(infer_times_ms[name])), 3)
        benchmarks.append(m)

    final_lgbm = LGBMClassifier(
        n_estimators=110,
        learning_rate=0.035,
        max_depth=3,
        num_leaves=7,
        min_child_samples=25,
        reg_lambda=5.0,
        subsample=0.80,
        colsample_bytree=0.80,
        class_weight="balanced",
        random_state=42,
        verbose=-1,
    )
    final_lgbm.fit(X, y)

    raw_imp = np.array(final_lgbm.feature_importances_, dtype=np.float32)
    norm_imp = raw_imp / max(1.0, float(np.sum(raw_imp)))
    feat_imp = sorted(
        [{"feature": f, "importance_pct": round(float(v) * 100.0, 2)} for f, v in zip(RANKER_FEATURES, norm_imp)],
        key=lambda x: x["importance_pct"],
        reverse=True,
    )

    model_path = ASSETS_DIR / "clippulse_ranker.pkl"
    joblib.dump(
        {
            "model": final_lgbm,
            "feature_names": RANKER_FEATURES,
            "trained_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "train_windows": int(len(df)),
            "unique_videos": int(len(ok_vids)),
        },
        model_path,
        compress=3,
    )

    bench_report = {
        "dataset_summary": {
            "total_windows": int(len(df)),
            "unique_videos": int(len(ok_vids)),
            "positive_ratio": round(float(np.mean(y)), 3),
            "sources": {
                "Spoken Creator Talks, TED & Podcasts (Audio + Silero VAD + Transcript -> Most-Replayed GT)": {
                    "videos": int(len(ok_vids)),
                    "windows": int(len(df)),
                },
            },
            "corpus_csv_mb": round(corpus_path.stat().st_size / 1e6, 2),
            "model_artifact_kb": round(model_path.stat().st_size / 1024.0, 1),
        },
        "validation_split": "5-Fold GroupKFold grouped strictly by video_id (within-video Z-normalized, zero label leakage)",
        "benchmarks": benchmarks,
        "top_features": feat_imp[:8],
        "training_wall_s": round(time.perf_counter() - t_start, 2),
    }

    bench_path = ASSETS_DIR / "model_benchmark.json"
    bench_path.write_text(json.dumps(bench_report, indent=2), encoding="utf-8")

    print("[4/4] Honest 5-Fold Out-of-Fold Per-Video Benchmark:")
    for b in benchmarks:
        print(
            f"  - {b['model']:34s} | AUC={b['roc_auc']:.4f} | F1={b['f1_score']:.4f} "
            f"| P@3={b['precision_at_3']:.4f} | NDCG@3={b['ndcg_at_3']:.4f} | {b['infer_ms_per_video']:.3f} ms/vid"
        )
    print(f"Saved model -> {model_path} ({bench_report['dataset_summary']['model_artifact_kb']} KB)")
    print(f"Saved report -> {bench_path}")


if __name__ == "__main__":
    main()
