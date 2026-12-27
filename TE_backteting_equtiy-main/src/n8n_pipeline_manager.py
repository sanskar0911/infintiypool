"""
n8n_pipeline_manager.py

Dedicated orchestration module for the QUANTLAB n8n Cloud & Local Automation Pipeline:
  1. Pipeline State & Live UI Telemetry (_PIPELINE_STATE, _get_pipeline_status_payload)
  2. Async Stage Queue (_enqueue_pipeline_stage) so n8n HTTP nodes never time out
  3. GitHub FIFO Push Worker (_ensure_github_worker, _push_batch_to_github_unlocked)
     - Merges new 10-day OHLCV batches with existing GitHub full history (merge_github_batch.py)
       before pushing so full history is never overwritten.
     - Updates data/processed/yahoo_india/ immediately after Batch 1+ pushes to GitHub.
  4. Dataset ZIP Builder (_build_dataset_zip_bytes) & Background Runner (_run_pipeline_background)
"""
from __future__ import annotations

import base64
import io
import json
import math
import os
import queue
import threading
import time
import urllib.request
import zipfile
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def sanitize_json_obj(obj: Any) -> Any:
    """Recursively replaces NaN, Inf, -Inf with None/null for valid RFC 8259 JSON."""
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            return None
        return obj
    if isinstance(obj, dict):
        return {k: sanitize_json_obj(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [sanitize_json_obj(v) for v in obj]
    if isinstance(obj, tuple):
        return [sanitize_json_obj(v) for v in obj]
    return obj


_PIPELINE_LOCK = threading.Lock()
_GITHUB_PUSH_LOCK = threading.Lock()
_PIPELINE_STOP_EVENT = threading.Event()
_PIPELINE_STATE_FILE = os.path.join(BASE_DIR, "data2", "fundamentals", "pipeline_status.json")
_PIPELINE_STATE: Dict[str, Any] = {
    "running": False,
    "source": "idle",
    "stage": "idle",
    "batch_no": 0,
    "total_batches": 0,
    "batch_pct": 0.0,
    "started_at": None,
    "finished_at": None,
    "last_message": "Ready",
    "last_error": None,
    "last_stats": {},
    "recent_batches": [],
    "terminal_logs": [],
    "last_github_sync": None,
}


def _push_batch_to_github(repo_rel_paths: List[str], commit_msg: str) -> Dict[str, Any]:
    """Push updated dataset files to GitHub (REST API via GITHUB_TOKEN, or git CLI locally)."""
    with _GITHUB_PUSH_LOCK:
        return _push_batch_to_github_unlocked(repo_rel_paths, commit_msg)


def _push_batch_to_github_unlocked(repo_rel_paths: List[str], commit_msg: str) -> Dict[str, Any]:
    import subprocess
    token = os.environ.get("GITHUB_TOKEN", "").strip()
    repo_slug = os.environ.get("GITHUB_REPO", "sanskar0911/infintiypool").strip()
    branch = os.environ.get("GITHUB_BRANCH", "main").strip()
    repo_root = os.path.dirname(BASE_DIR)

    if token:
        pushed = 0
        errors = []
        for rel_p in repo_rel_paths:
            rel_norm = rel_p.replace("\\", "/")
            sub_rel = rel_norm[len("TE_backteting_equtiy-main/"):] if rel_norm.startswith("TE_backteting_equtiy-main/") else rel_norm
            abs_p = os.path.join(BASE_DIR, sub_rel.replace("/", os.sep))
            if not os.path.isfile(abs_p):
                abs_p = os.path.join(repo_root, rel_norm.replace("/", os.sep))
            if not os.path.isfile(abs_p):
                continue
            try:
                api_url = f"https://api.github.com/repos/{repo_slug}/contents/{rel_norm}"
                sha = None
                meta = None
                try:
                    get_req = urllib.request.Request(
                        f"{api_url}?ref={branch}",
                        headers={"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json", "User-Agent": "QUANTLAB-Sync"},
                    )
                    with urllib.request.urlopen(get_req, timeout=12) as r:
                        meta = json.loads(r.read().decode("utf-8"))
                        sha = meta.get("sha")
                except Exception:
                    sha = None
                    meta = None

                raw_bytes = None
                is_ohlcv_csv = (
                    rel_norm.endswith(".csv")
                    and "data/raw/yahoo_india/" in rel_norm
                    and not rel_norm.endswith("_universe_catalog.csv")
                )
                if is_ohlcv_csv and meta:
                    try:
                        import io
                        import pandas as pd
                        from merge_github_batch import merge_ohlcv_dataframes

                        gh_bytes = None
                        if meta.get("content"):
                            gh_bytes = base64.b64decode(meta["content"])
                        elif meta.get("download_url"):
                            dl_req = urllib.request.Request(
                                meta["download_url"],
                                headers={"Authorization": f"Bearer {token}", "User-Agent": "QUANTLAB-Sync"},
                            )
                            with urllib.request.urlopen(dl_req, timeout=20) as dr:
                                gh_bytes = dr.read()
                        if gh_bytes:
                            gh_df = pd.read_csv(io.BytesIO(gh_bytes))
                            local_df = pd.read_csv(abs_p)
                            merged_df = merge_ohlcv_dataframes(gh_df, local_df)
                            if not merged_df.empty:
                                merged_csv = merged_df.to_csv(index=True)
                                raw_bytes = merged_csv.encode("utf-8")
                                with open(abs_p, "wb") as mfh:
                                    mfh.write(raw_bytes)
                    except Exception as merge_ex:
                        errors.append(f"{rel_norm} merge_warn: {merge_ex}")

                if raw_bytes is None:
                    with open(abs_p, "rb") as fh:
                        raw_bytes = fh.read()

                b64 = base64.b64encode(raw_bytes).decode("ascii")
                body = {"message": commit_msg, "content": b64, "branch": branch}
                if sha:
                    body["sha"] = sha
                put_req = urllib.request.Request(
                    api_url,
                    data=json.dumps(body).encode("utf-8"),
                    headers={"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json", "Content-Type": "application/json", "User-Agent": "QUANTLAB-Sync"},
                    method="PUT",
                )
                with urllib.request.urlopen(put_req, timeout=25) as r:
                    if r.status in (200, 201):
                        pushed += 1
            except Exception as ex:
                errors.append(f"{rel_norm}: {ex}")
        ok = pushed > 0 and not errors
        msg = f"pushed {pushed} file(s)" if ok else (errors[0] if errors else "no local batch files found")
        return {"ok": ok, "method": "github_api", "pushed": pushed, "message": msg[:180], "errors": errors[:3], "at": datetime.now().isoformat(timespec="seconds")}

    git_dir = os.path.join(repo_root, ".git")
    if os.path.isdir(git_dir):
        try:
            existing = [p for p in repo_rel_paths if os.path.isfile(os.path.join(repo_root, p.replace("/", os.sep)))]
            if not existing:
                return {"ok": True, "method": "git_cli", "message": "No changed files", "at": datetime.now().isoformat(timespec="seconds")}
            subprocess.run(["git", "add", "-f", "--"] + existing, cwd=repo_root, capture_output=True, text=True, timeout=20)
            st = subprocess.run(["git", "diff", "--cached", "--quiet"], cwd=repo_root, capture_output=True, timeout=10)
            if st.returncode == 0:
                return {"ok": True, "method": "git_cli", "message": "Already up to date", "at": datetime.now().isoformat(timespec="seconds")}
            subprocess.run(["git", "commit", "-m", commit_msg], cwd=repo_root, capture_output=True, text=True, timeout=20)
            ps = subprocess.run(["git", "push", "origin", branch], cwd=repo_root, capture_output=True, text=True, timeout=45)
            return {"ok": ps.returncode == 0, "method": "git_cli", "message": (ps.stdout or ps.stderr or "Pushed").strip()[:200], "at": datetime.now().isoformat(timespec="seconds")}
        except Exception as ge:
            return {"ok": False, "method": "git_cli", "message": str(ge), "at": datetime.now().isoformat(timespec="seconds")}

    return {"ok": False, "method": "skipped", "message": "Set GITHUB_TOKEN on Render to auto-push batches to GitHub", "at": datetime.now().isoformat(timespec="seconds")}


def _append_terminal_log(line: str) -> None:
    ts = datetime.now().strftime("%H:%M:%S")
    full = f"[{ts}] {line}"
    print(full)
    with _PIPELINE_LOCK:
        logs = list(_PIPELINE_STATE.get("terminal_logs", []))
        logs.append(full)
        _PIPELINE_STATE["terminal_logs"] = logs[-60:]


_GITHUB_QUEUE: "queue.Queue[Tuple[Dict[str, Any], List[str], str]]" = queue.Queue()
_GITHUB_WORKER_STARTED = False
_STAGE_QUEUE: "queue.Queue[Tuple[str, Any]]" = queue.Queue()
_STAGE_WORKER_STARTED = False


def _enqueue_pipeline_stage(stage_name: str, fn: Any) -> int:
    """Queue a pipeline stage to run sequentially in the background so n8n HTTP nodes never timeout."""
    global _STAGE_WORKER_STARTED
    if not _STAGE_WORKER_STARTED:
        _STAGE_WORKER_STARTED = True

        def _stage_worker() -> None:
            while True:
                s_name, task_fn = _STAGE_QUEUE.get()
                try:
                    task_fn()
                except Exception as ex:
                    _append_terminal_log(f"[STAGE {s_name} ERROR] {ex}")
                    _update_pipeline_state(running=False, stage="error", last_error=str(ex), last_message=f"{s_name} error: {ex}")
                finally:
                    _STAGE_QUEUE.task_done()

        threading.Thread(target=_stage_worker, daemon=True).start()

    _STAGE_QUEUE.put((stage_name, fn))
    return _STAGE_QUEUE.qsize()


def _ensure_github_worker() -> None:
    global _GITHUB_WORKER_STARTED
    if _GITHUB_WORKER_STARTED:
        return
    _GITHUB_WORKER_STARTED = True

    def _worker() -> None:
        while True:
            entry, files, commit_msg = _GITHUB_QUEUE.get()
            try:
                with _PIPELINE_LOCK:
                    entry["github_status"] = "pushing to GitHub (FIFO queue)..."
                res = _push_batch_to_github(files, commit_msg)
                status_txt = f"{res.get('method')}: {'OK' if res.get('ok') else res.get('message', 'skipped')}"
                _append_terminal_log(f"[GITHUB QUEUE #{entry['batch_no']}] {status_txt}")
                with _PIPELINE_LOCK:
                    entry["github_status"] = status_txt
                    _PIPELINE_STATE["last_github_sync"] = res
                if entry.get("stage") == "scrape_ohlcv" and entry.get("sample_symbols"):
                    try:
                        from merge_github_batch import merge_batch_into_full_history

                        m_res = merge_batch_into_full_history(
                            symbols=entry.get("sample_symbols", []),
                            pull_from_github=False,
                        )
                        _append_terminal_log(
                            f"[MERGE QUEUE #{entry['batch_no']}] merged {m_res.get('merged_count', 0)} ticker(s) -> data/processed/yahoo_india"
                        )
                        with _PIPELINE_LOCK:
                            entry["merge_status"] = f"merged {m_res.get('merged_count', 0)}"
                            _PIPELINE_STATE["last_merge_sync"] = m_res
                    except Exception as mex:
                        _append_terminal_log(f"[MERGE QUEUE #{entry['batch_no']} WARN] {mex}")
                _update_pipeline_state()
            except Exception as ex:
                with _PIPELINE_LOCK:
                    entry["github_status"] = f"error: {ex}"
            finally:
                _GITHUB_QUEUE.task_done()

    threading.Thread(target=_worker, daemon=True).start()


def _record_pipeline_batch(
    stage: str,
    source: str,
    count: int,
    sample_symbols: List[str],
    github_files: Optional[List[str]] = None,
    batch_no: Optional[int] = None,
    total_batches: Optional[int] = None,
    pct: Optional[float] = None,
) -> None:
    """Record a batch event in _PIPELINE_STATE and enqueue that batch to GitHub in FIFO order."""
    with _PIPELINE_LOCK:
        b_id = batch_no if batch_no is not None else (len(_PIPELINE_STATE.get("recent_batches", [])) + 1)
    q_pos = _GITHUB_QUEUE.qsize() + 1 if github_files else 0
    entry = {
        "batch_no": b_id,
        "total_batches": total_batches or b_id,
        "pct": pct if pct is not None else 100.0,
        "stage": stage,
        "source": source,
        "count": count,
        "sample_symbols": list(sample_symbols[:25]),
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "github_status": f"queued (#{q_pos} in FIFO)" if github_files else "local_only",
    }
    with _PIPELINE_LOCK:
        batches = list(_PIPELINE_STATE.get("recent_batches", []))
        batches.insert(0, entry)
        _PIPELINE_STATE["recent_batches"] = batches[:25]
        _PIPELINE_STATE["batch_no"] = entry["batch_no"]
        _PIPELINE_STATE["total_batches"] = entry["total_batches"]
        _PIPELINE_STATE["batch_pct"] = entry["pct"]

    if github_files:
        _ensure_github_worker()
        _GITHUB_QUEUE.put((entry, github_files, f"n8n batch #{b_id}/{entry['total_batches']} ({stage}, {entry['pct']}%) [skip ci]"))
    else:
        _update_pipeline_state()


def _build_recent_batch_rows(stage: str, symbols: List[str]) -> List[Dict[str, Any]]:
    """Build preview rows for ONLY the most recent batch's symbols."""
    rows: List[Dict[str, Any]] = []
    if not symbols:
        return rows
    syms_clean = [s.strip().upper() for s in symbols[:25]]
    if stage == "scrape_ohlcv":
        raw_y_dir = os.path.join(BASE_DIR, "data", "raw", "yahoo_india")
        for sym in syms_clean[:25]:
            fp = os.path.join(raw_y_dir, f"{sym}.csv")
            last_date, last_close, bars = "", None, 0
            status_lbl = "Delisted/Empty"
            if os.path.isfile(fp):
                status_lbl = "Saved"
                try:
                    with open(fp, "r", encoding="utf-8", errors="ignore") as fh:
                        lines = [ln.strip() for ln in fh if ln.strip()]
                    bars = max(0, len(lines) - 1)
                    if len(lines) >= 2:
                        parts = lines[-1].split(",")
                        last_date = parts[0][:10]
                        for val in parts[1:5]:
                            try:
                                last_close = round(float(val), 2)
                                break
                            except ValueError:
                                continue
                except Exception:
                    pass
            rows.append({"symbol": sym, "stage": "OHLCV", "date_or_fy": last_date or "--", "price_or_rev": last_close, "metric_1": bars, "metric_2": status_lbl})
    elif stage == "technicals":
        fp = os.path.join(BASE_DIR, "data2", "fundamentals", "all_backtestable_technicals.csv")
        if os.path.isfile(fp):
            try:
                df = pd.read_csv(fp)
                sub = df[df["symbol"].astype(str).str.upper().isin(syms_clean)].tail(25)
                for _, r in sub.iterrows():
                    rows.append({"symbol": r.get("symbol"), "stage": "Technicals", "date_or_fy": r.get("last_date"), "price_or_rev": r.get("current_price"), "metric_1": r.get("day_rsi"), "metric_2": r.get("day_adx")})
            except Exception:
                pass
    elif stage == "fundamentals":
        fp = os.path.join(BASE_DIR, "data2", "fundamentals", "all_backtestable_fundamentals.csv")
        if os.path.isfile(fp):
            try:
                df = pd.read_csv(fp)
                sub = df[df["symbol"].astype(str).str.upper().isin(syms_clean)].tail(25)
                for _, r in sub.iterrows():
                    rows.append({"symbol": r.get("symbol"), "stage": "Fundamentals", "date_or_fy": r.get("latest_fy"), "price_or_rev": r.get("total_revenue_annual_cr"), "metric_1": r.get("roe_annual_pct"), "metric_2": r.get("fcf_annual_cr")})
            except Exception:
                pass
    return sanitize_json_obj(rows)


def _on_batch_progress(info: Dict[str, Any], source: str) -> None:
    stage = str(info.get("stage", "batch"))
    log_line = str(info.get("log_line", ""))
    syms = list(info.get("sample_symbols", []))
    if log_line:
        _append_terminal_log(log_line)
    recent_rows = _build_recent_batch_rows(stage, syms)
    _update_pipeline_state(
        stage=stage,
        batch_no=info.get("batch_no", 0),
        total_batches=info.get("total_batches", 0),
        batch_pct=info.get("pct", 0.0),
        last_message=log_line or f"Batch {info.get('batch_no')}/{info.get('total_batches')} ({info.get('pct')}%)",
        recent_batch_rows=recent_rows,
        recent_batch_symbols=syms,
        recent_batch_stage=stage,
    )
    if stage == "technicals":
        gh_files = ["TE_backteting_equtiy-main/data2/fundamentals/all_backtestable_technicals.csv"]
    elif stage == "fundamentals":
        gh_files = [
            "TE_backteting_equtiy-main/data2/fundamentals/all_backtestable_fundamentals.csv",
            "TE_backteting_equtiy-main/data2/fundamentals/all_backtestable_manifest.json",
        ]
    else:
        gh_files = [
            f"TE_backteting_equtiy-main/data/raw/yahoo_india/{s}.csv"
            for s in syms
            if os.path.isfile(os.path.join(BASE_DIR, "data", "raw", "yahoo_india", f"{s}.csv"))
        ]
        gh_files.append("TE_backteting_equtiy-main/data2/fundamentals/pipeline_status.json")
    _record_pipeline_batch(
        stage=stage,
        source=source,
        count=int(info.get("count", 0)),
        sample_symbols=syms,
        github_files=gh_files,
        batch_no=info.get("batch_no"),
        total_batches=info.get("total_batches"),
        pct=info.get("pct"),
    )


_STATUS_CACHE_TS: float = 0.0
_STATUS_CACHE_PAYLOAD: Optional[Dict[str, Any]] = None


def _get_recent_rows_preview() -> Dict[str, List[Dict[str, Any]]]:
    """Return the last 10 rows of fundamentals, technicals, and recently updated OHLCV files."""
    out: Dict[str, List[Dict[str, Any]]] = {"fundamentals": [], "technicals": [], "ohlcv": []}
    fund_csv = os.path.join(BASE_DIR, "data2", "fundamentals", "all_backtestable_fundamentals.csv")
    tech_csv = os.path.join(BASE_DIR, "data2", "fundamentals", "all_backtestable_technicals.csv")
    raw_y_dir = os.path.join(BASE_DIR, "data", "raw", "yahoo_india")

    if os.path.isfile(fund_csv):
        try:
            df = pd.read_csv(fund_csv).tail(10)
            cols = [c for c in ("symbol", "latest_fy", "total_revenue_annual_cr", "net_profit_annual_cr", "pe_ttm", "roe_annual_pct", "roce_annual_pct", "fcf_annual_cr") if c in df.columns]
            out["fundamentals"] = sanitize_json_obj(df[cols].iloc[::-1].to_dict(orient="records"))
        except Exception:
            pass

    if os.path.isfile(tech_csv):
        try:
            df = pd.read_csv(tech_csv).tail(10)
            cols = [c for c in ("symbol", "last_date", "current_price", "day_change_pct", "day_rsi", "day_adx", "day_sma50", "day_sma200") if c in df.columns]
            out["technicals"] = sanitize_json_obj(df[cols].iloc[::-1].to_dict(orient="records"))
        except Exception:
            pass

    if os.path.isdir(raw_y_dir):
        try:
            entries = []
            with os.scandir(raw_y_dir) as it:
                for entry in it:
                    if entry.name.endswith(".csv") and not entry.name.startswith("_"):
                        entries.append((entry.path, entry.name[:-4]))
                        if len(entries) >= 10:
                            break
            for fp, sym in entries:
                last_date, last_close, n_rows = "", None, 0
                try:
                    with open(fp, "r", encoding="utf-8", errors="ignore") as fh:
                        lines = [ln.strip() for ln in fh if ln.strip()]
                    n_rows = max(0, len(lines) - 1)
                    if len(lines) >= 2:
                        parts = lines[-1].split(",")
                        last_date = parts[0][:10]
                        for val in parts[1:5]:
                            try:
                                last_close = round(float(val), 2)
                                break
                            except ValueError:
                                continue
                except Exception:
                    pass
                out["ohlcv"].append({"symbol": sym, "last_date": last_date, "close": last_close, "bars": n_rows, "updated_at": last_date})
        except Exception:
            pass
    return out


def _get_pipeline_counts() -> Dict[str, int]:
    raw_y_dir = os.path.join(BASE_DIR, "data", "raw", "yahoo_india")
    proc_y_dir = os.path.join(BASE_DIR, "data", "processed", "yahoo_india")
    fund_csv = os.path.join(BASE_DIR, "data2", "fundamentals", "all_backtestable_fundamentals.csv")
    tech_csv = os.path.join(BASE_DIR, "data2", "fundamentals", "all_backtestable_technicals.csv")
    hist_dir = os.path.join(BASE_DIR, "data2", "fundamentals", "history")

    raw_cnt = len([f for f in os.listdir(raw_y_dir) if f.endswith(".csv") and not f.startswith("_")]) if os.path.isdir(raw_y_dir) else 0
    proc_cnt = len([f for f in os.listdir(proc_y_dir) if f.endswith(".csv") and not f.startswith("_")]) if os.path.isdir(proc_y_dir) else 0
    hist_cnt = len([f for f in os.listdir(hist_dir) if f.endswith(".csv")]) if os.path.isdir(hist_dir) else 0

    def _csv_rows(fp: str) -> int:
        if not os.path.isfile(fp):
            return 0
        try:
            with open(fp, "r", encoding="utf-8", errors="ignore") as fh:
                return max(0, sum(1 for _ in fh) - 1)
        except Exception:
            return 0

    return {
        "raw_yahoo_india_csvs": raw_cnt,
        "processed_yahoo_india_csvs": proc_cnt,
        "fundamentals_rows": _csv_rows(fund_csv),
        "technicals_rows": _csv_rows(tech_csv),
        "history_csvs": hist_cnt,
    }


def _update_pipeline_state(**kwargs: Any) -> Dict[str, Any]:
    with _PIPELINE_LOCK:
        _PIPELINE_STATE.update(kwargs)
        snap = dict(_PIPELINE_STATE)
    try:
        os.makedirs(os.path.dirname(_PIPELINE_STATE_FILE), exist_ok=True)
        with open(_PIPELINE_STATE_FILE, "w", encoding="utf-8") as fh:
            json.dump(snap, fh, indent=2)
    except Exception:
        pass
    return snap


def _get_pipeline_status_payload() -> Dict[str, Any]:
    global _STATUS_CACHE_TS, _STATUS_CACHE_PAYLOAD
    import time as _time
    with _PIPELINE_LOCK:
        state_snap = dict(_PIPELINE_STATE)
    now = _time.time()
    if _STATUS_CACHE_PAYLOAD is not None and (now - _STATUS_CACHE_TS) < 30.0:
        return {**_STATUS_CACHE_PAYLOAD, "pipeline": state_snap}
    counts = _get_pipeline_counts()
    prev = _get_recent_rows_preview()
    base_payload = {
        "status": "OK",
        **counts,
        "preview": prev,
        "downloads": {
            "fundamentals": "/api/pipeline/download?dataset=fundamentals",
            "technicals": "/api/pipeline/download?dataset=technicals",
            "bundle": "/api/pipeline/download?dataset=bundle",
        },
    }
    _STATUS_CACHE_PAYLOAD = base_payload
    _STATUS_CACHE_TS = now
    return {**base_payload, "pipeline": state_snap}


def _build_dataset_zip_bytes(dataset_kind: str = "bundle") -> bytes:
    buf = io.BytesIO()
    fund_dir = os.path.join(BASE_DIR, "data2", "fundamentals")
    raw_y_dir = os.path.join(BASE_DIR, "data", "raw", "yahoo_india")
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as zf:
        if dataset_kind == "recent_batch":
            with _PIPELINE_LOCK:
                syms = list(_PIPELINE_STATE.get("recent_batch_symbols", []))
                st_name = str(_PIPELINE_STATE.get("recent_batch_stage", "scrape_ohlcv"))
            if st_name == "scrape_ohlcv":
                for s in syms:
                    fp = os.path.join(raw_y_dir, f"{s}.csv")
                    if os.path.isfile(fp):
                        zf.write(fp, arcname=os.path.join("ohlcv", f"{s}.csv"))
            elif st_name == "technicals":
                fp = os.path.join(fund_dir, "all_backtestable_technicals.csv")
                if os.path.isfile(fp):
                    zf.write(fp, arcname="all_backtestable_technicals.csv")
            else:
                fp = os.path.join(fund_dir, "all_backtestable_fundamentals.csv")
                if os.path.isfile(fp):
                    zf.write(fp, arcname="all_backtestable_fundamentals.csv")
        elif dataset_kind == "ohlcv":
            if os.path.isdir(raw_y_dir):
                for fn in os.listdir(raw_y_dir):
                    if fn.endswith(".csv") and not fn.startswith("_"):
                        zf.write(os.path.join(raw_y_dir, fn), arcname=os.path.join("yahoo_india", fn))
        elif dataset_kind == "fundamentals_zip":
            fp = os.path.join(fund_dir, "all_backtestable_fundamentals.csv")
            if os.path.isfile(fp):
                zf.write(fp, arcname="all_backtestable_fundamentals.csv")
            hist_dir = os.path.join(fund_dir, "history")
            if os.path.isdir(hist_dir):
                for fn in os.listdir(hist_dir):
                    if fn.endswith(".csv"):
                        zf.write(os.path.join(hist_dir, fn), arcname=os.path.join("history", fn))
        elif dataset_kind == "technicals_zip":
            fp = os.path.join(fund_dir, "all_backtestable_technicals.csv")
            if os.path.isfile(fp):
                zf.write(fp, arcname="all_backtestable_technicals.csv")
        else:
            for fn in ("all_backtestable_fundamentals.csv", "all_backtestable_technicals.csv", "all_backtestable_manifest.json", "pipeline_status.json"):
                fp = os.path.join(fund_dir, fn)
                if os.path.isfile(fp):
                    zf.write(fp, arcname=fn)
            hist_dir = os.path.join(fund_dir, "history")
            if os.path.isdir(hist_dir):
                for fn in os.listdir(hist_dir):
                    if fn.endswith(".csv"):
                        zf.write(os.path.join(hist_dir, fn), arcname=os.path.join("history", fn))
    return buf.getvalue()


def request_pipeline_stop() -> Dict[str, Any]:
    """Signal active scraper/stage/GitHub workers to stop and drain pending queues."""
    _PIPELINE_STOP_EVENT.set()
    drained_stages = 0
    while not _STAGE_QUEUE.empty():
        try:
            _STAGE_QUEUE.get_nowait()
            _STAGE_QUEUE.task_done()
            drained_stages += 1
        except Exception:
            break
    drained_gh = 0
    while not _GITHUB_QUEUE.empty():
        try:
            _GITHUB_QUEUE.get_nowait()
            _GITHUB_QUEUE.task_done()
            drained_gh += 1
        except Exception:
            break
    _append_terminal_log(f"[PIPELINE] Manual STOP requested (cleared {drained_stages} stage(s), {drained_gh} GitHub batch(es)).")
    _update_pipeline_state(
        running=False,
        stage="stopped",
        finished_at=datetime.now().isoformat(timespec="seconds"),
        last_message="Stopped manually from UI.",
    )
    return {"status": "STOPPED", "drained_stages": drained_stages, "drained_github": drained_gh}


def _run_pipeline_background(mode: str = "full", source: str = "ui_manual", exchange: str = "all", limit: Optional[int] = None, workers: int = 3) -> None:
    _PIPELINE_STOP_EVENT.clear()
    try:
        stats: Dict[str, Any] = {}
        if mode in ("full", "ohlcv_only"):
            _update_pipeline_state(stage="scrape_ohlcv", batch_no=0, total_batches=0, batch_pct=0.0, last_message="Scraping incremental Yahoo Finance OHLCV...")
            _append_terminal_log("[PIPELINE] Stage: Scraping Yahoo Finance OHLCV in batches...")
            from yahoo_india_scraper import download_universe
            stats["scrape"] = download_universe(
                exchange=exchange,
                incremental=True,
                limit=limit,
                batch_callback=lambda info: _on_batch_progress(info, source),
                stop_check=_PIPELINE_STOP_EVENT.is_set,
            )
            if _PIPELINE_STOP_EVENT.is_set():
                return

            _update_pipeline_state(stage="preprocess", last_message="Preprocessing raw OHLCV -> data/processed/yahoo_india...")
            from clean_data import clean_all
            stats["preprocess"] = clean_all(source="all", force=False, quiet=True)
            _record_pipeline_batch("preprocess", source, stats["preprocess"].get("cleaned", 0) if isinstance(stats["preprocess"], dict) else 0, [])

        if mode in ("full", "technicals_only"):
            _update_pipeline_state(stage="technicals", batch_no=0, total_batches=0, batch_pct=0.0, last_message="Computing all backtestable daily technicals...")
            _append_terminal_log("[PIPELINE] Stage: Computing daily technicals in batches...")
            from fetch_all_backtestable_data import run_all_backtestable_collection
            stats["technicals"] = run_all_backtestable_collection(
                exchange=exchange,
                skip_ohlcv=True,
                skip_fundamentals=True,
                skip_technicals=False,
                limit=limit,
                batch_callback=lambda info: _on_batch_progress(info, source),
            )

        if mode in ("full", "fundamentals_only"):
            _update_pipeline_state(stage="fundamentals", batch_no=0, total_batches=0, batch_pct=0.0, last_message="Fetching incremental multi-year fundamentals (Screener.in)...")
            _append_terminal_log("[PIPELINE] Stage: Fetching multi-year fundamentals in batches...")
            from fetch_all_backtestable_data import run_all_backtestable_collection
            stats["fundamentals"] = run_all_backtestable_collection(
                exchange=exchange,
                skip_ohlcv=True,
                skip_fundamentals=False,
                skip_technicals=True,
                limit=limit,
                workers=workers,
                batch_callback=lambda info: _on_batch_progress(info, source),
            )

        _update_pipeline_state(
            running=False,
            stage="completed",
            finished_at=datetime.now().isoformat(timespec="seconds"),
            last_message=f"Dataset sync ({mode}) completed cleanly.",
            last_error=None,
            last_stats=sanitize_json_obj(stats),
        )
    except Exception as e:
        _update_pipeline_state(
            running=False,
            stage="error",
            finished_at=datetime.now().isoformat(timespec="seconds"),
            last_error=str(e),
        )


