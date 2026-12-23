#!/usr/bin/env python3
"""harness_ui: Ultra-lightweight stdlib-only standalone GUI & TUI for qwen-llama-harness.

Zero external dependencies (Python 3.10+ standard library only).
Provides:
  - Shared thread-safe HarnessController (live status/event tailing, stats &
    RL/RSI/LTM telemetry, safe redacted settings manager, standalone task
    runner with cooperative cancel_event).
  - Standalone local web GUI (--gui): 127.0.0.1 ThreadingHTTPServer with
    per-session token auth, SSE live updates, modern dark-mode vanilla SPA
    (Workspace / Statistics / Settings), launched in an Edge/Chrome --app window
    when available.
  - Cross-platform ANSI TUI (--tui): zero-curses alternate-screen terminal UI
    using msvcrt/ctypes on Windows and termios/tty/select on Linux/macOS.
"""
from __future__ import annotations

import argparse
from collections import deque
import contextlib
import hmac
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import os
import re
import secrets
import shutil
import subprocess
import sys
import threading
import time
import unicodedata
import urllib.parse
import webbrowser

import harness

HERE = os.path.dirname(os.path.abspath(__file__))

# Editable settings descriptor: (dotted_path, label, kind, options_or_bounds, group)
SETTINGS_SCHEMA: list[tuple[str, str, str, object, str]] = [
    ("api_base", "API Base URL", "str", None, "Connection"),
    ("model", "Model ID (auto)", "str", None, "Connection"),
    ("write_root", "Workspace Root", "str", None, "Connection"),
    ("default_shell", "Default Shell", "enum", ("auto", "fastsh", "pwsh", "powershell", "bash", "sh", "direct"), "Connection"),
    ("think", "Think Level", "enum", ("off", "low", "med", "high"), "Quality & Steps"),
    ("temperature", "Temperature", "float", (0.0, 2.0), "Quality & Steps"),
    ("top_p", "Top-P", "float", (0.0, 1.0), "Quality & Steps"),
    ("top_k", "Top-K", "int", (1, 200), "Quality & Steps"),
    ("timeout_s", "API Timeout (s)", "int", (30, 1800), "Quality & Steps"),
    ("quality.mode", "Quality Mode", "enum", ("strict", "standard", "fast"), "Quality & Steps"),
    ("quality.critic_rounds", "Critic Rounds", "int", (0, 6), "Quality & Steps"),
    ("quality.gate_retries", "Gate Retries", "int", (0, 12), "Quality & Steps"),
    ("quality.evidence_fields", "Evidence Fields Gate", "bool", None, "Quality & Steps"),
    ("quality.adversarial_review", "Adversarial Review", "enum", ("auto", "true", "false"), "Quality & Steps"),
    ("steps.tier", "Step Tier", "enum", ("auto", "scan", "standard", "verify", "fix"), "Quality & Steps"),
    ("steps.auto_resume_rounds", "Auto-Resume Rounds", "int", (0, 10), "Quality & Steps"),
    ("context.n_ctx", "Context Size (0=auto)", "int", (0, 262144), "Context & Memory"),
    ("context.mask_keep_recent", "Mask Keep Recent", "int", (2, 32), "Context & Memory"),
    ("memory.max_inject_chars", "Memory Inject Chars", "int", (400, 12000), "Context & Memory"),
    ("memory.max_entries", "Memory Max Entries", "int", (1, 40), "Context & Memory"),
    ("learning.enabled", "Internal RL & RSI", "bool", None, "Learning & Subagents"),
    ("learning.auto_llm_evolve", "Auto LLM Evolve", "bool", None, "Learning & Subagents"),
    ("learning.evolve_every", "Evolve Every N Ep.", "int", (1, 100), "Learning & Subagents"),
    ("subagents.enabled", "Subagents Enabled", "bool", None, "Learning & Subagents"),
    ("subagents.max_parallel", "Subagent Max Parallel", "int", (1, 8), "Learning & Subagents"),
    ("subagents.adversarial_probe", "Adversarial Probe", "enum", ("auto", "true", "false"), "Learning & Subagents"),
    ("search.native_helper", "Native qh-fast Search", "bool", None, "Search & Web"),
    ("search.prefer_rg", "Prefer ripgrep (rg)", "bool", None, "Search & Web"),
    ("search.git_threads", "git grep Threads", "int", (1, 32), "Search & Web"),
    ("web.enabled", "Web Browser Enabled", "bool", None, "Search & Web"),
    ("web.headless_js", "Headless JS (CDP)", "enum", ("auto", "true", "false"), "Search & Web"),
    ("web.cdp_idle_s", "CDP Idle Reap (s)", "int", (5, 600), "Search & Web"),
    ("web.tavily_search_depth", "Tavily Search Depth", "enum", ("basic", "advanced", "fast", "ultra-fast"), "Search & Web"),
    ("web.tavily_extract_depth", "Tavily Extract Depth", "enum", ("basic", "advanced"), "Search & Web"),
    ("remote.host", "Remote SSH Host", "str", None, "Remote SSH"),
    ("remote.root", "Remote Root", "str", None, "Remote SSH"),
    ("remote.multiplex", "Remote SSH Mux", "bool", None, "Remote SSH"),
    ("remote.native_helper", "Remote qh-fast", "bool", None, "Remote SSH"),
]

_EVENT_HDR_RE = re.compile(r"^@@(think|cmd|result|say|peer|sys)(?:\s+(.*))?$")


def _get_nested(cfg: dict, path: str, default=None):
    cur = cfg
    for part in path.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return default
        cur = cur[part]
    return cur


def _set_nested(cfg: dict, path: str, value) -> None:
    parts = path.split(".")
    cur = cfg
    for part in parts[:-1]:
        if not isinstance(cur.get(part), dict):
            cur[part] = {}
        cur = cur[part]
    cur[parts[-1]] = value


def _coerce_setting(kind: str, bounds, raw_val):
    if kind == "bool":
        if isinstance(raw_val, bool):
            return raw_val
        s = str(raw_val).strip().lower()
        if s in ("true", "1", "yes", "on"):
            return True
        if s in ("false", "0", "no", "off"):
            return False
        raise ValueError(f"invalid bool: {raw_val!r}")
    if kind == "int":
        v = int(float(raw_val))
        lo, hi = bounds
        if v < lo or v > hi:
            raise ValueError(f"value {v} out of range [{lo}, {hi}]")
        return v
    if kind == "float":
        v = float(raw_val)
        lo, hi = bounds
        if v < lo or v > hi:
            raise ValueError(f"value {v} out of range [{lo}, {hi}]")
        return round(v, 4)
    if kind == "enum":
        s = str(raw_val).strip().lower()
        if s not in bounds:
            raise ValueError(f"must be one of {list(bounds)}")
        return s
    return str(raw_val).strip()


def _parse_live_events(text: str) -> list[dict]:
    events: list[dict] = []
    cur: dict | None = None
    for line in text.splitlines():
        m = _EVENT_HDR_RE.match(line)
        if m:
            if cur is not None:
                cur["body"] = "\n".join(cur["lines"]).strip()[:600]
                del cur["lines"]
                events.append(cur)
            cur = {"kind": m.group(1), "label": (m.group(2) or "").strip()[:80], "lines": []}
        elif cur is not None:
            if len(cur["lines"]) < 14:
                cur["lines"].append(harness._redact(line)[:220])
    if cur is not None:
        cur["body"] = "\n".join(cur["lines"]).strip()[:600]
        del cur["lines"]
        events.append(cur)
    return events


class HarnessController:
    """Thread-safe controller shared by the standalone GUI and ANSI TUI."""

    def __init__(self, cfg: dict | None = None, config_path: str | None = None,
                 auto_probe: bool = True):
        self.cfg = cfg if cfg is not None else harness.load_config(config_path=config_path)
        self.cfg_path = self.cfg.get("_config_path") or (
            os.path.abspath(os.path.expanduser(config_path)) if config_path else None
        )
        self.auto_probe = auto_probe
        self._lock = threading.Lock()
        self._events: deque[dict] = deque(maxlen=160)
        self._live_offset = 0
        self._live_initialized = False
        self._last_probe_ts = 0.0
        self._probe_cache: dict = {
            "healthy": False, "model": None, "models": [],
            "n_ctx": 0, "total_slots": 1, "api_base": self.cfg.get("api_base") or harness.DEFAULT_API,
        }
        self._backed_up_paths: set[str] = set()
        self._worker: threading.Thread | None = None
        self._cancel_event: threading.Event | None = None
        self._active_harness: harness.Harness | None = None
        self._conv_messages: list[dict] = []
        self._task_seq = 0
        self.last_answer = ""
        self.last_summary: dict = {}
        self.last_error = ""
        self.doctor_text = ""
        self.evolve_result: dict | None = None
        self._paths_from_cfg()

    def _paths_from_cfg(self) -> None:
        wr = self.cfg.get("write_root") or os.getcwd()
        sd_raw = os.path.normpath(os.path.expanduser(str(self.cfg.get("state_dir") or ".qwen-harness")))
        self.state_dir = os.path.join(wr, sd_raw)
        self.live_path = os.path.normpath(os.path.expanduser(
            os.environ.get("QWEN_HARNESS_LIVE")
            or os.environ.get("LLAMA_DASH_LIVE")
            or self.cfg.get("live_file")
            or os.path.join(self.state_dir, "live-output.txt")
        ))
        self.status_path = os.path.normpath(os.path.expanduser(
            os.environ.get("QWEN_HARNESS_STATUS")
            or self.cfg.get("status_file")
            or os.path.join(self.state_dir, "status.json")
        ))
        self.ckpt_path = os.path.join(self.state_dir, "checkpoint.json")

    def _tail_live(self) -> None:
        if not os.path.isfile(self.live_path):
            return
        try:
            sz = os.path.getsize(self.live_path)
            if not self._live_initialized:
                self._live_offset = max(0, sz - 32768)
                self._live_initialized = True
            elif sz < self._live_offset:
                self._live_offset = 0
            if sz == self._live_offset:
                return
            with open(self.live_path, "rb") as f:
                f.seek(self._live_offset)
                chunk = f.read(min(65536, sz - self._live_offset))
                self._live_offset = f.tell()
            text = chunk.decode("utf-8", errors="replace")
            for ev in _parse_live_events(text):
                self._events.append(ev)
        except OSError:
            pass

    def refresh_probe(self, force: bool = False) -> dict:
        if not self.auto_probe and not force:
            return dict(self._probe_cache)
        now = time.monotonic()
        if not force and (now - self._last_probe_ts) < 5.0:
            return dict(self._probe_cache)
        self._last_probe_ts = now
        api_key = harness._resolve_api_key(self.cfg)
        info = harness.probe_llama_server(
            self.cfg.get("api_base") or harness.DEFAULT_API, api_key, timeout=1.5
        )
        self._probe_cache = info
        return dict(info)

    @property
    def is_running(self) -> bool:
        return self._worker is not None and self._worker.is_alive()

    def _read_disk_status(self) -> tuple[dict, bool]:
        if not os.path.isfile(self.status_path):
            return {}, False
        try:
            st = harness._load_json_safe(self.status_path, {})
            if not isinstance(st, dict):
                return {}, False
            age = time.time() - os.path.getmtime(self.status_path)
            ext_running = (not self.is_running) and st.get("state") == "running" and age < 120.0
            return st, ext_running
        except OSError:
            return {}, False

    def _load_learning(self) -> dict:
        pol = harness._load_json_safe(os.path.join(self.state_dir, "rl_policy.json"), {"total_episodes": 0, "contexts": {}})
        epi = harness._load_json_safe(os.path.join(self.state_dir, "episodic_memory.json"), [])
        evr = harness._load_json_safe(os.path.join(self.state_dir, "evolved_rules.json"), {"generation": 0, "rules": []})
        ltm = harness._load_json_safe(os.path.join(self.state_dir, "memory_index.json"), {})
        ltm_entries = ltm.get("entries") if isinstance(ltm, dict) else (ltm if isinstance(ltm, list) else [])
        if not isinstance(ltm_entries, list):
            ltm_entries = []
        arms: list[dict] = []
        for ctx, bucket in sorted((pol.get("contexts") or {}).items()):
            if not isinstance(bucket, dict):
                continue
            for tactic, rec in sorted(bucket.items()):
                if not isinstance(rec, dict):
                    continue
                n = int(rec.get("n") or 0)
                q = float(rec.get("q") or 0.0)
                arms.append({"context": ctx, "tactic": tactic, "n": n, "q": round(q, 3)})
        arms.sort(key=lambda a: (-a["n"], -a["q"]))
        episodes = []
        if isinstance(epi, list):
            for e in epi[-10:]:
                if isinstance(e, dict):
                    episodes.append({
                        "task": str(e.get("task") or "")[:90],
                        "ctx": str(e.get("context") or ""),
                        "tactic": str(e.get("tactic") or ""),
                        "q": round(float(e.get("q_value", e.get("reward", 0.0)) or 0.0), 3),
                        "reward": round(float(e.get("reward") or 0.0), 3),
                        "outcome": str(e.get("outcome") or ""),
                    })
        episodes.reverse()
        rules = []
        for r in (evr.get("rules") or [])[:16]:
            if isinstance(r, dict):
                rules.append({
                    "id": str(r.get("id") or ""),
                    "scope": str(r.get("scope") or "all"),
                    "fitness": round(float(r.get("fitness") or 0.0), 3),
                    "uses": int(r.get("uses") or 0),
                    "rule": str(r.get("rule") or "")[:180],
                })
        rules.sort(key=lambda x: -x["fitness"])
        top_ltm = sorted(
            [x for x in ltm_entries if isinstance(x, dict)],
            key=lambda x: (-float(x.get("q_utility") or 0.0), -int(x.get("reinforcements") or 0)),
        )[:6]
        return {
            "total_episodes": int(pol.get("total_episodes") or 0),
            "arms": arms[:16],
            "episodic_count": len(epi) if isinstance(epi, list) else 0,
            "episodes": episodes,
            "rsi_generation": int(evr.get("generation") or 0),
            "episodes_seen": int(evr.get("episodes_seen") or 0),
            "rules": rules,
            "ltm_count": len(ltm_entries),
            "ltm_top": [
                {"date": str(x.get("date") or ""), "tags": x.get("tags") or [],
                 "q": round(float(x.get("q_utility") or 0.0), 2),
                 "text": str(x.get("text") or "")[:140]}
                for x in top_ltm
            ],
        }

    def secret_status(self) -> dict:
        web_cfg = self.cfg.get("web") if isinstance(self.cfg.get("web"), dict) else {}
        tv = harness._secret(
            {"token_env": str(web_cfg.get("tavily_api_key_env") or "TAVILY_API_KEY"),
             "token_file": str(web_cfg.get("tavily_api_key_file") or "")},
            base_dir=self.cfg.get("_config_dir") or HERE,
        )
        return {
            "llama_key_configured": bool(harness._resolve_api_key(self.cfg)),
            "tavily_key_configured": bool(tv),
            "remote_configured": bool((self.cfg.get("remote") or {}).get("host")),
        }

    def settings_view(self) -> list[dict]:
        rows = []
        for path, label, kind, meta, group in SETTINGS_SCHEMA:
            val = _get_nested(self.cfg, path, "")
            if kind == "enum" and isinstance(val, bool):
                val = "true" if val else "false"
            rows.append({
                "path": path, "label": label, "kind": kind,
                "options": list(meta) if kind == "enum" else None,
                "min": meta[0] if kind in ("int", "float") else None,
                "max": meta[1] if kind in ("int", "float") else None,
                "group": group, "value": val,
            })
        return rows

    def save_settings(self, updates: dict) -> dict:
        schema_map = {p: (kind, meta) for p, _, kind, meta, _ in SETTINGS_SCHEMA}
        validated: dict[str, object] = {}
        for k, raw in (updates or {}).items():
            if k not in schema_map:
                continue
            kind, meta = schema_map[k]
            validated[k] = _coerce_setting(kind, meta, raw)
        if not validated:
            return {"saved": False, "reason": "no valid fields"}
        with self._lock:
            target_path = self.cfg_path or os.path.join(
                self.cfg.get("write_root") or os.getcwd(), "qwen-harness.json"
            )
            disk_cfg: dict = {}
            if os.path.isfile(target_path):
                disk_cfg = harness._load_json_safe(target_path, {})
                if target_path not in self._backed_up_paths:
                    try:
                        shutil.copy2(target_path, target_path + ".bak")
                        self._backed_up_paths.add(target_path)
                    except OSError:
                        pass
            else:
                disk_cfg = {k: v for k, v in self.cfg.items() if not k.startswith("_")}
            for path, val in validated.items():
                if path == "quality.adversarial_review" and val in ("true", "false"):
                    val = (val == "true")
                _set_nested(disk_cfg, path, val)
            harness.atomic_write(target_path, json.dumps(disk_cfg, indent=2, ensure_ascii=False) + "\n")
            merged = harness._deep_merge(harness.default_config(), disk_cfg)
            merged["_config_path"] = target_path
            merged["_config_dir"] = os.path.dirname(target_path)
            merged["write_root"] = os.path.abspath(os.path.expanduser(str(merged.get("write_root") or ".")))
            merged["read_roots"] = {
                k: os.path.abspath(os.path.expanduser(v))
                for k, v in (merged.get("read_roots") or {}).items()
            }
            for key in ("state_dir", "status_file", "live_file"):
                if merged.get(key):
                    merged[key] = os.path.normpath(os.path.expanduser(str(merged[key])))
            self.cfg = merged
            self.cfg_path = target_path
            self._paths_from_cfg()
            self._last_probe_ts = 0.0
            self._events.append({"kind": "sys", "label": "settings", "body": f"saved {len(validated)} field(s) to {os.path.basename(target_path)}"})
            return {"saved": True, "path": target_path, "updated": list(validated.keys())}

    def reload_config(self) -> dict:
        with self._lock:
            self.cfg = harness.load_config(config_path=self.cfg_path)
            self._paths_from_cfg()
            self._last_probe_ts = 0.0
            return {"reloaded": True, "path": self.cfg.get("_config_path") or "(defaults)"}

    def start_task(self, prompt: str, think: str | None = None, mode: str | None = None,
                   tier: str | None = None, adversarial: bool = False,
                   keep_context: bool = True, force: bool = False) -> dict:
        text = str(prompt or "").strip()
        if not text:
            return {"started": False, "error": "empty prompt"}
        if self.is_running:
            return {"started": False, "error": "a task is already running in this UI"}
        ext_st, ext_running = self._read_disk_status()
        if ext_running and not force:
            return {
                "started": False,
                "conflict": True,
                "error": f"external task #{ext_st.get('task_id')} is currently running on llama-server (pass force=true to override)",
            }
        self._task_seq += 1
        tid = f"ui-{self._task_seq}"
        cancel_ev = threading.Event()
        run_cfg = json.loads(json.dumps({k: v for k, v in self.cfg.items() if not k.startswith("_")}))
        run_cfg["_config_path"] = self.cfg.get("_config_path")
        run_cfg["_config_dir"] = self.cfg.get("_config_dir") or HERE
        if mode and mode in ("strict", "standard", "fast"):
            run_cfg.setdefault("quality", {})["mode"] = mode
        h = harness.Harness(run_cfg)
        self._cancel_event = cancel_ev
        self._active_harness = h
        self.last_error = ""
        if not keep_context:
            self._conv_messages.clear()
        self._events.append({"kind": "sys", "label": f"start {tid}", "body": text[:200]})

        def _worker():
            try:
                ans, summary = harness.run_agent(
                    text, cfg=run_cfg, think=think or None, harness=h,
                    task_id=tid, title=text[:60],
                    conversation_messages=self._conv_messages if keep_context else None,
                    task_tier=None if (not tier or tier == "auto") else tier,
                    adversarial=True if adversarial else None,
                    cancel_event=cancel_ev,
                )
                with self._lock:
                    self.last_answer = ans
                    self.last_summary = summary
            except Exception as e:  # noqa: BLE001
                err = harness._redact(str(e))
                with self._lock:
                    self.last_error = err
                    self._events.append({"kind": "result", "label": "ERR", "body": err[:400]})
            finally:
                try:
                    h.close()
                except Exception:  # noqa: BLE001
                    pass
                with self._lock:
                    self._active_harness = None
                    self._cancel_event = None

        self._worker = threading.Thread(target=_worker, daemon=True)
        self._worker.start()
        return {"started": True, "task_id": tid}

    def cancel_task(self) -> dict:
        ev = self._cancel_event
        if ev is None or not self.is_running:
            return {"cancelled": False, "error": "no active task"}
        ev.set()
        self._events.append({"kind": "sys", "label": "cancel", "body": "cancellation requested"})
        return {"cancelled": True}

    def reset_context(self) -> dict:
        if self.is_running:
            return {"reset": False, "error": "cannot reset while task is running"}
        with self._lock:
            self._conv_messages.clear()
            self.last_answer = ""
            self.last_summary = {}
            self.last_error = ""
            self._events.append({"kind": "sys", "label": "reset", "body": "conversation cleared"})
        return {"reset": True}

    def run_doctor(self) -> str:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            harness.cmd_doctor(self.cfg)
        out = harness._redact(buf.getvalue()).strip()
        self.doctor_text = out
        self._events.append({"kind": "sys", "label": "doctor", "body": out[:500]})
        return out

    def run_evolve(self) -> dict:
        h = harness.Harness(self.cfg)
        try:
            res = harness.recursive_self_improve(h, self.cfg)
        finally:
            h.close()
        self.evolve_result = res
        self._events.append({"kind": "sys", "label": "evolve", "body": json.dumps(res, ensure_ascii=False)[:400]})
        return res

    def search_memory(self, query: str, limit: int = 10) -> str:
        h = harness.Harness(self.cfg)
        try:
            return harness._redact(h.memory_search(query, limit=limit))
        finally:
            h.close()

    def get_state(self, probe: bool = True) -> dict:
        with self._lock:
            self._tail_live()
            server = self.refresh_probe(force=False) if probe else dict(self._probe_cache)
            disk_st, ext_running = self._read_disk_status()
            active_h = self._active_harness
            if active_h is not None and self.is_running:
                st = dict(active_h.status)
                todos = list(active_h.todos)
                scratch = dict(active_h.scratch)
                stats = dict(active_h.stats)
            elif disk_st:
                st = dict(disk_st)
                todos = list(disk_st.get("todos") or [])
                scratch = dict(disk_st.get("scratch") or {})
                stats = dict(disk_st.get("stats") or {})
            else:
                st = {"version": harness.VERSION, "state": "idle", "phase": "idle", "step": 0, "max_steps": 0, "elapsed_s": 0}
                todos = []
                scratch = {}
                stats = dict(self.last_summary.get("stats") or {})
            tc = int(stats.get("tool_calls") or 0)
            ok1 = int(stats.get("first_try_ok") or 0)
            stats["first_try_rate"] = round((ok1 * 100.0 / tc), 1) if tc > 0 else 0.0
            return {
                "version": harness.VERSION,
                "workspace": self.cfg.get("write_root") or "",
                "config_path": self.cfg_path or "(built-in defaults)",
                "running": self.is_running,
                "external_running": ext_running,
                "external_task": disk_st.get("task_id") if ext_running else None,
                "conv_turns": sum(1 for m in self._conv_messages if m.get("role") == "user"),
                "server": server,
                "status": st,
                "todos": todos,
                "scratch": scratch,
                "stats": stats,
                "events": list(self._events)[-80:],
                "learning": self._load_learning(),
                "last_answer": self.last_answer,
                "last_error": self.last_error,
                "doctor_text": self.doctor_text,
                "evolve_result": self.evolve_result,
                "settings": self.settings_view(),
                "secret_status": self.secret_status(),
            }


# ---------- Embedded Dark-Mode SPA (Zero External Assets) ----------
_GUI_HTML = r'''<!doctype html>
<html lang="ko">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>qwen-llama-harness</title>
<style>
:root{--bg:#0d1117;--panel:#161b22;--panel2:#1f2630;--line:#30363d;--fg:#e6edf3;--mut:#8b949e;--acc:#58a6ff;--ok:#3fb950;--warn:#d29922;--err:#f85149;--pur:#bc8cff}
*{box-sizing:border-box;margin:0;padding:0}
body{background:var(--bg);color:var(--fg);font:13px/1.45 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif;height:100vh;display:flex;flex-direction:column;overflow:hidden}
header{display:flex;align-items:center;gap:12px;padding:10px 16px;background:var(--panel);border-bottom:1px solid var(--line);flex-shrink:0}
.brand{font-weight:700;font-size:15px;letter-spacing:-.2px}.brand span{color:var(--acc)}
.pill{padding:2px 8px;border-radius:999px;font-size:11px;border:1px solid var(--line);color:var(--mut);background:var(--panel2)}
.pill.ok{color:var(--ok);border-color:#238636}.pill.warn{color:var(--warn);border-color:#9e6a03}.pill.err{color:var(--err);border-color:#da3633}
nav{display:flex;gap:4px;margin-left:auto}
nav button{background:transparent;border:1px solid transparent;color:var(--mut);padding:6px 12px;border-radius:6px;cursor:pointer;font-weight:600}
nav button.active{background:var(--panel2);color:var(--fg);border-color:var(--line)}
nav button:hover{color:var(--fg)}
main{flex:1;overflow:hidden;position:relative}
.tab{display:none;height:100%;overflow:auto;padding:14px 16px}.tab.active{display:flex;flex-direction:column;gap:12px}
.grid2{display:grid;grid-template-columns:1.35fr 1fr;gap:12px;flex:1;min-height:0}
.card{background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:12px;display:flex;flex-direction:column;gap:8px;min-height:0}
.card h3{font-size:12px;text-transform:uppercase;letter-spacing:.6px;color:var(--mut);display:flex;justify-content:space-between;align-items:center}
textarea,input[type=text],input[type=number],select{background:var(--bg);border:1px solid var(--line);color:var(--fg);border-radius:6px;padding:6px 8px;font:inherit;outline:none}
textarea:focus,input:focus,select:focus{border-color:var(--acc)}
textarea{resize:vertical;min-height:66px;width:100%}
.row{display:flex;gap:8px;align-items:center;flex-wrap:wrap}
.btn{background:var(--panel2);border:1px solid var(--line);color:var(--fg);padding:6px 12px;border-radius:6px;cursor:pointer;font-weight:600;font-size:12px}
.btn:hover{border-color:var(--mut)}.btn.pri{background:#1f6feb;border-color:#388bfd}.btn.pri:hover{background:#388bfd}.btn.dng{background:#da363322;border-color:#da3633;color:var(--err)}
.btn:disabled{opacity:.45;cursor:not-allowed}
.stream{flex:1;overflow:auto;display:flex;flex-direction:column;gap:6px;padding-right:4px}
.ev{background:var(--bg);border:1px solid var(--line);border-left:3px solid var(--mut);border-radius:4px;padding:6px 8px;font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;font-size:11.5px;white-space:pre-wrap;word-break:break-word}
.ev.think{border-left-color:var(--pur)}.ev.cmd{border-left-color:var(--acc)}.ev.result{border-left-color:var(--ok)}.ev.err{border-left-color:var(--err)}.ev.say{border-left-color:#e3b341}.ev.sys{border-left-color:var(--warn)}
.ev-h{color:var(--mut);font-size:10.5px;margin-bottom:2px}
.todo{display:flex;gap:6px;align-items:flex-start;font-size:12px}.todo.done{color:var(--mut);text-decoration:line-through}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(145px,1fr));gap:10px}
.kpi{background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:10px 12px}
.kpi .k{font-size:11px;color:var(--mut)}.kpi .v{font-size:20px;font-weight:700;margin-top:2px}.kpi .s{font-size:11px;color:var(--mut)}
.bar{height:8px;background:var(--bg);border:1px solid var(--line);border-radius:4px;overflow:hidden}.bar>i{display:block;height:100%;background:var(--acc)}
table{width:100%;border-collapse:collapse;font-size:12px}
th,td{text-align:left;padding:5px 6px;border-bottom:1px solid var(--line);vertical-align:top}th{color:var(--mut);font-weight:600}
.sg{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:12px}
.fld{display:flex;justify-content:space-between;align-items:center;gap:10px;padding:4px 0}
.fld label{font-size:12px;color:var(--fg)}.fld input,.fld select{width:160px}
.banner{background:#9e6a0322;border:1px solid #9e6a03;color:#e3b341;padding:6px 10px;border-radius:6px;font-size:12px}
.toast{position:fixed;bottom:14px;right:14px;background:var(--panel2);border:1px solid var(--acc);padding:8px 12px;border-radius:6px;font-size:12px;display:none}
.pre{background:var(--bg);border:1px solid var(--line);border-radius:6px;padding:8px;font-family:ui-monospace,Menlo,Consolas,monospace;font-size:11.5px;white-space:pre-wrap;overflow:auto;max-height:240px}
@media(max-width:860px){.grid2{grid-template-columns:1fr}}
</style>
</head>
<body>
<header>
  <div class="brand">qwen-<span>harness</span> <small id="ver" style="color:var(--mut);font-weight:400"></small></div>
  <span id="srv-pill" class="pill">server…</span>
  <span id="run-pill" class="pill">idle</span>
  <span id="step-pill" class="pill">step 0/0</span>
  <nav>
    <button class="active" data-tab="ws">작업 Workspace</button>
    <button data-tab="st">통계 Statistics</button>
    <button data-tab="cf">설정 Settings</button>
  </nav>
</header>
<main>
  <section id="tab-ws" class="tab active">
    <div id="ext-warn" class="banner" style="display:none"></div>
    <div class="card">
      <textarea id="prompt" placeholder="작업을 입력하세요 (Ctrl+Enter 실행)…"></textarea>
      <div class="row">
        <label>think <select id="opt-think"><option>high</option><option>med</option><option>low</option><option>off</option></select></label>
        <label>mode <select id="opt-mode"><option>strict</option><option>standard</option><option>fast</option></select></label>
        <label>tier <select id="opt-tier"><option>auto</option><option>scan</option><option>standard</option><option>verify</option><option>fix</option></select></label>
        <label><input type="checkbox" id="opt-adv"/> adversarial</label>
        <label><input type="checkbox" id="opt-keep" checked/> multi-turn</label>
        <span style="flex:1"></span>
        <button id="btn-reset" class="btn">대화 초기화</button>
        <button id="btn-cancel" class="btn dng" disabled>중지</button>
        <button id="btn-start" class="btn pri">실행 Run</button>
      </div>
    </div>
    <div class="grid2">
      <div class="card"><h3>실시간 스트림 Live Stream <span id="ev-cnt">0</span></h3><div id="stream" class="stream"></div></div>
      <div style="display:flex;flex-direction:column;gap:12px;min-height:0">
        <div class="card" style="flex:0 0 auto;max-height:38%;overflow:auto"><h3>할 일 & 원장 Todos / Ledger</h3><div id="todos"></div><div id="ledger" style="font-size:11.5px;color:var(--mut)"></div></div>
        <div class="card" style="flex:1;overflow:auto"><h3>최종 응답 Answer</h3><div id="answer" class="pre" style="flex:1;max-height:none">(대기 중)</div></div>
      </div>
    </div>
  </section>
  <section id="tab-st" class="tab">
    <div class="kpis" id="kpis"></div>
    <div class="card"><h3>컨텍스트 예산 Context Usage <span id="ctx-lbl"></span></h3><div class="bar"><i id="ctx-bar" style="width:0%"></i></div></div>
    <div class="grid2">
      <div class="card" style="overflow:auto"><h3>내부 강화 학습 Internal RL (UCB1 & MemRL)</h3><div id="rl-arms"></div><h3 style="margin-top:8px">최근 에피소드</h3><div id="rl-epi"></div></div>
      <div class="card" style="overflow:auto"><h3>재귀적 자기 개선 RSI & 장기기억 2.0</h3>
        <div class="row"><button id="btn-evolve" class="btn pri">자기개선 실행 (/evolve)</button><button id="btn-doctor" class="btn">진단 (--doctor)</button></div>
        <div id="rsi-rules"></div>
        <h3 style="margin-top:8px">장기기억 검색</h3>
        <div class="row"><input type="text" id="mem-q" placeholder="키워드 검색…" style="flex:1"/><button id="btn-mem" class="btn">검색</button></div>
        <div id="mem-out" class="pre" style="display:none"></div>
        <div id="doc-out" class="pre" style="display:none"></div>
      </div>
    </div>
  </section>
  <section id="tab-cf" class="tab">
    <div class="card"><div class="row">
      <span id="cfg-path" style="color:var(--mut);font-size:12px"></span>
      <span id="sec-badges" class="row"></span>
      <span style="flex:1"></span>
      <button id="btn-reload" class="btn">다시 불러오기</button>
      <button id="btn-save" class="btn pri">저장 및 즉시 반영</button>
    </div></div>
    <div id="settings-grid" class="sg"></div>
  </section>
</main>
<div id="toast" class="toast"></div>
<script>
const TOKEN = new URLSearchParams(location.hash.slice(1)).get('token') || sessionStorage.getItem('qh_tok') || '';
if (TOKEN) sessionStorage.setItem('qh_tok', TOKEN);
if (location.hash) history.replaceState(null, '', location.pathname);
const hdrs = () => ({'Content-Type':'application/json','X-Harness-Token':TOKEN});
const $ = id => document.getElementById(id);
let settingsLoaded = false;

function toast(msg, isErr=false){
  const t = $('toast'); t.textContent = msg; t.style.borderColor = isErr?'var(--err)':'var(--acc)';
  t.style.display='block'; clearTimeout(window._tt); window._tt=setTimeout(()=>t.style.display='none', 2800);
}
function esc(s){return String(s??'').replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));}

document.querySelectorAll('nav button').forEach(b=>b.onclick=()=>{
  document.querySelectorAll('nav button').forEach(x=>x.classList.remove('active'));
  document.querySelectorAll('.tab').forEach(x=>x.classList.remove('active'));
  b.classList.add('active'); $('tab-'+b.dataset.tab).classList.add('active');
});

async function api(path, opts={}){
  const r = await fetch(path, {...opts, headers:{...hdrs(), ...(opts.headers||{})}});
  const d = await r.json().catch(()=>({error:'invalid json'}));
  if (!r.ok) throw new Error(d.error || ('HTTP '+r.status));
  return d;
}

function renderSettings(rows, sec, cfgPath){
  $('cfg-path').textContent = 'Config: ' + cfgPath;
  $('sec-badges').innerHTML =
    `<span class="pill ${sec.llama_key_configured?'ok':''}">LLAMA_KEY: ${sec.llama_key_configured?'set':'none'}</span>` +
    `<span class="pill ${sec.tavily_key_configured?'ok':''}">TAVILY_KEY: ${sec.tavily_key_configured?'set':'none'}</span>` +
    `<span class="pill ${sec.remote_configured?'ok':''}">SSH: ${sec.remote_configured?'configured':'off'}</span>`;
  const groups = {};
  rows.forEach(r => (groups[r.group]=groups[r.group]||[]).push(r));
  $('settings-grid').innerHTML = Object.entries(groups).map(([g, list]) => {
    const body = list.map(f => {
      let ctrl = '';
      if (f.kind === 'bool') ctrl = `<input type="checkbox" data-p="${esc(f.path)}" data-k="bool" ${f.value?'checked':''} style="width:auto"/>`;
      else if (f.kind === 'enum') ctrl = `<select data-p="${esc(f.path)}" data-k="enum">${f.options.map(o=>`<option ${String(f.value)===o?'selected':''}>${esc(o)}</option>`).join('')}</select>`;
      else if (f.kind === 'int' || f.kind === 'float') ctrl = `<input type="number" step="${f.kind==='float'?'0.05':'1'}" min="${f.min}" max="${f.max}" data-p="${esc(f.path)}" data-k="${f.kind}" value="${esc(f.value)}"/>`;
      else ctrl = `<input type="text" data-p="${esc(f.path)}" data-k="str" value="${esc(f.value)}"/>`;
      return `<div class="fld"><label>${esc(f.label)}</label>${ctrl}</div>`;
    }).join('');
    return `<div class="card"><h3>${esc(g)}</h3>${body}</div>`;
  }).join('');
  settingsLoaded = true;
}

function render(s){
  $('ver').textContent = 'v' + s.version;
  const sv = s.server || {};
  const sp = $('srv-pill');
  sp.className = 'pill ' + (sv.healthy?'ok':'err');
  sp.textContent = sv.healthy ? `${sv.model||'model'} · ctx ${sv.n_ctx||'?'} · slots ${sv.total_slots||1}` : 'server offline';
  const st = s.status || {};
  const rp = $('run-pill');
  rp.className = 'pill ' + (s.running?'warn':(s.external_running?'warn':'ok'));
  rp.textContent = s.running ? `running: ${st.phase||''}` : (s.external_running ? `ext #${s.external_task}: ${st.phase||''}` : (st.phase||'idle'));
  $('step-pill').textContent = `step ${st.step||0}/${st.max_steps||0} · ${st.elapsed_s||0}s`;
  $('btn-start').disabled = !!s.running;
  $('btn-cancel').disabled = !s.running;
  const ew = $('ext-warn');
  if (s.external_running){ ew.style.display='block'; ew.textContent=`외부 브리지/에이전트 작업(#${s.external_task})이 실행 중입니다. 단일 슬롯(n_slots=1) 서버에서는 충돌할 수 있습니다.`; }
  else ew.style.display='none';

  const evs = s.events || [];
  $('ev-cnt').textContent = evs.length;
  const stream = $('stream');
  const nearBottom = stream.scrollHeight - stream.scrollTop - stream.clientHeight < 60;
  stream.innerHTML = evs.slice(-60).map(e => {
    const cls = (e.kind==='result' && e.label==='ERR') ? 'err' : e.kind;
    return `<div class="ev ${esc(cls)}"><div class="ev-h">@@${esc(e.kind)} ${esc(e.label)}</div>${esc(e.body)}</div>`;
  }).join('');
  if (nearBottom) stream.scrollTop = stream.scrollHeight;

  const todos = s.todos || [];
  $('todos').innerHTML = todos.length ? todos.map(t=>`<div class="todo ${t.done?'done':''}">${t.done?'☑':'☐'} ${esc(t.text)}</div>`).join('') : '<div style="color:var(--mut);font-size:12px">(todo 없음)</div>';
  const sc = s.scratch || {};
  $('ledger').textContent = `plan=${sc.plan?'O':'X'} hyp=${(sc.hypotheses||[]).length} ev=${(sc.evidence||[]).length} ver=${(sc.verifications||[]).length} ref=${(sc.reflections||[]).length}`;
  $('answer').textContent = s.last_error ? ('ERROR: '+s.last_error) : (s.last_answer || '(대기 중)');

  const x = s.stats || {};
  const lr = s.learning || {};
  const kpis = [
    ['Tool Calls', x.tool_calls||0, `1st-try ${x.first_try_rate||0}% / err ${x.failures||0}`],
    ['Tokens', `${(x.prompt_tokens||0)+(x.completion_tokens||0)}`, `in ${x.prompt_tokens||0} / out ${x.completion_tokens||0}`],
    ['Mask / Compact', `${x.mask_events||0} / ${x.compactions||0}`, `saved ${x.mask_saved_chars||0}B · dedup ${x.dedup_hits||0}`],
    ['Gate / Critic', `${x.gate_rejections||0} / ${x.critic_rounds||0}`, `rev ${x.critic_revisions||0} · resume ${x.resumes||0}`],
    ['SSH Mux / 1-shot', `${x.ssh_mux_calls||0} / ${x.ssh_oneshot_calls||0}`, `subagent ${x.subagent_runs||0} · probe ${x.subagent_probes||0}`],
    ['Web / CDP', `${x.web_requests||0} / ${x.web_cdp_launches||0}`, `LTM ${lr.ltm_count||0} · RSI gen ${lr.rsi_generation||0}`],
  ];
  $('kpis').innerHTML = kpis.map(([k,v,sub])=>`<div class="kpi"><div class="k">${esc(k)}</div><div class="v">${esc(v)}</div><div class="s">${esc(sub)}</div></div>`).join('');

  const ctxTok = st.context_tokens || 0, nCtx = sv.n_ctx || 65536;
  const pct = Math.min(100, Math.round(ctxTok * 100 / Math.max(1, nCtx)));
  $('ctx-lbl').textContent = `${ctxTok} / ${nCtx} tok (${pct}%)`;
  $('ctx-bar').style.width = pct + '%';

  $('rl-arms').innerHTML = (lr.arms||[]).length ? `<table><tr><th>Context</th><th>Tactic</th><th>N</th><th>Q</th></tr>` +
    lr.arms.map(a=>`<tr><td>${esc(a.context)}</td><td>${esc(a.tactic)}</td><td>${a.n}</td><td>${a.q}</td></tr>`).join('') + `</table>` : '<div style="color:var(--mut)">아직 에피소드가 없습니다.</div>';
  $('rl-epi').innerHTML = (lr.episodes||[]).length ? `<table><tr><th>Outcome</th><th>Q</th><th>Task</th></tr>` +
    lr.episodes.slice(0,6).map(e=>`<tr><td>${esc(e.outcome)}</td><td>${e.q}</td><td>${esc(e.task)}</td></tr>`).join('') + `</table>` : '';
  $('rsi-rules').innerHTML = (lr.rules||[]).length ? `<table><tr><th>ID</th><th>Fit</th><th>Rule</th></tr>` +
    lr.rules.map(r=>`<tr><td>${esc(r.id)}</td><td>${r.fitness}</td><td>${esc(r.rule)}</td></tr>`).join('') + `</table>` : '<div style="color:var(--mut)">활성 진화 규칙 없음</div>';
  if (s.doctor_text){ $('doc-out').style.display='block'; $('doc-out').textContent=s.doctor_text; }
  if (!settingsLoaded) renderSettings(s.settings||[], s.secret_status||{}, s.config_path||'');
}

async function startTask(force=false){
  const prompt = $('prompt').value.trim(); if (!prompt) return;
  try {
    const r = await api('/api/task/start', {method:'POST', body:JSON.stringify({
      prompt, think:$('opt-think').value, mode:$('opt-mode').value, tier:$('opt-tier').value,
      adversarial:$('opt-adv').checked, keep_context:$('opt-keep').checked, force
    })});
    if (r.conflict && confirm(r.error + '\n강제 실행할까요?')) return startTask(true);
    toast('작업 시작됨: ' + r.task_id);
  } catch(e){ toast(e.message, true); }
}
$('btn-start').onclick = ()=>startTask(false);
$('prompt').onkeydown = e=>{ if((e.ctrlKey||e.metaKey)&&e.key==='Enter') startTask(false); };
$('btn-cancel').onclick = async()=>{ try{ await api('/api/task/cancel',{method:'POST'}); toast('중지 요청됨'); }catch(e){ toast(e.message,true);} };
$('btn-reset').onclick = async()=>{ try{ await api('/api/task/reset',{method:'POST'}); toast('대화 초기화 완료'); }catch(e){ toast(e.message,true);} };
$('btn-doctor').onclick = async()=>{ try{ toast('진단 중…'); await api('/api/action/doctor',{method:'POST'}); toast('진단 완료'); }catch(e){ toast(e.message,true);} };
$('btn-evolve').onclick = async()=>{ try{ toast('자기개선 실행 중…'); const r=await api('/api/action/evolve',{method:'POST'}); $('doc-out').style.display='block'; $('doc-out').textContent=JSON.stringify(r,null,2); toast('자기개선 완료'); }catch(e){ toast(e.message,true);} };
$('btn-mem').onclick = async()=>{
  const q=$('mem-q').value.trim(); if(!q) return;
  try{ const r=await api('/api/memory/search',{method:'POST',body:JSON.stringify({query:q})}); $('mem-out').style.display='block'; $('mem-out').textContent=r.result||''; }catch(e){ toast(e.message,true);}
};
$('btn-save').onclick = async()=>{
  const updates = {};
  document.querySelectorAll('#settings-grid [data-p]').forEach(el => {
    updates[el.dataset.p] = el.dataset.k==='bool' ? el.checked : el.value;
  });
  try{ const r=await api('/api/settings',{method:'POST',body:JSON.stringify(updates)}); toast('저장됨: '+(r.updated||[]).length+'개 항목'); settingsLoaded=false; }catch(e){ toast(e.message,true);}
};
$('btn-reload').onclick = async()=>{ try{ await api('/api/settings/reload',{method:'POST'}); settingsLoaded=false; toast('설정 다시 불러옴'); }catch(e){ toast(e.message,true);} };

async function connectSSE(){
  try{
    const s = await api('/api/state'); render(s);
    const resp = await fetch('/api/events', {headers:{'X-Harness-Token':TOKEN}});
    if (!resp.ok) throw new Error('SSE HTTP '+resp.status);
    const reader = resp.body.getReader(); const dec = new TextDecoder(); let buf = '';
    while(true){
      const {value, done} = await reader.read(); if (done) break;
      buf += dec.decode(value, {stream:true});
      const parts = buf.split('\n\n'); buf = parts.pop();
      for (const blk of parts){
        const ln = blk.split('\n').find(l=>l.startsWith('data:'));
        if (ln){ try{ render(JSON.parse(ln.slice(5).trim())); }catch(_){} }
      }
    }
  } catch(e){
    $('srv-pill').textContent = 'auth/conn err';
    setTimeout(connectSSE, 2000);
  }
}
connectSSE();
</script>
</body>
</html>'''


def _open_gui_window(url: str) -> None:
    exe = harness._find_headless_browser()
    if exe:
        try:
            subprocess.Popen(
                [exe, f"--app={url}", "--window-size=1180,780"],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                **harness._headless(),
            )
            return
        except OSError:
            pass
    try:
        webbrowser.open(url)
    except Exception:  # noqa: BLE001
        pass


class HarnessGuiServer:
    """Loopback-only authenticated HTTP/SSE server hosting the standalone GUI."""

    def __init__(self, ctrl: HarnessController, port: int = 0, token: str | None = None):
        self.ctrl = ctrl
        self.token = token or secrets.token_hex(24)
        parent = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _check_auth(self) -> bool:
                got = self.headers.get("X-Harness-Token") or ""
                if not hmac.compare_digest(got.encode("utf-8"), parent.token.encode("utf-8")):
                    self._json({"error": "unauthorized"}, 401)
                    return False
                return True

            def _json(self, obj: dict, code: int = 200) -> None:
                body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)

            def _read_json(self) -> dict:
                n = int(self.headers.get("Content-Length") or 0)
                if n < 0 or n > 262144:
                    raise ValueError("invalid body length")
                if n == 0:
                    return {}
                obj = json.loads(self.rfile.read(n).decode("utf-8"))
                if not isinstance(obj, dict):
                    raise ValueError("JSON object required")
                return obj

            def do_GET(self):
                path = urllib.parse.urlsplit(self.path).path
                if path == "/":
                    body = _GUI_HTML.encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(body)))
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    self.wfile.write(body)
                    return
                if not self._check_auth():
                    return
                if path == "/api/state":
                    self._json(parent.ctrl.get_state())
                    return
                if path == "/api/events":
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Connection", "keep-alive")
                    self.end_headers()
                    try:
                        while True:
                            payload = json.dumps(parent.ctrl.get_state(), ensure_ascii=False)
                            self.wfile.write(f"data: {payload}\n\n".encode("utf-8"))
                            self.wfile.flush()
                            time.sleep(0.5)
                    except (BrokenPipeError, ConnectionResetError, OSError):
                        return
                self._json({"error": "not found"}, 404)

            def do_POST(self):
                if not self._check_auth():
                    return
                path = urllib.parse.urlsplit(self.path).path
                try:
                    data = self._read_json()
                    if path == "/api/task/start":
                        res = parent.ctrl.start_task(
                            prompt=data.get("prompt", ""),
                            think=data.get("think"),
                            mode=data.get("mode"),
                            tier=data.get("tier"),
                            adversarial=bool(data.get("adversarial", False)),
                            keep_context=bool(data.get("keep_context", True)),
                            force=bool(data.get("force", False)),
                        )
                        self._json(res, 200 if res.get("started") or res.get("conflict") else 400)
                        return
                    if path == "/api/task/cancel":
                        self._json(parent.ctrl.cancel_task())
                        return
                    if path == "/api/task/reset":
                        self._json(parent.ctrl.reset_context())
                        return
                    if path == "/api/action/doctor":
                        self._json({"ok": True, "text": parent.ctrl.run_doctor()})
                        return
                    if path == "/api/action/evolve":
                        self._json(parent.ctrl.run_evolve())
                        return
                    if path == "/api/memory/search":
                        q = str(data.get("query") or "").strip()
                        self._json({"result": parent.ctrl.search_memory(q) if q else ""})
                        return
                    if path == "/api/settings":
                        self._json(parent.ctrl.save_settings(data))
                        return
                    if path == "/api/settings/reload":
                        self._json(parent.ctrl.reload_config())
                        return
                    self._json({"error": "not found"}, 404)
                except ValueError as e:
                    self._json({"error": str(e)}, 400)
                except Exception as e:  # noqa: BLE001
                    self._json({"error": harness._redact(str(e))}, 500)

        self.httpd = ThreadingHTTPServer(("127.0.0.1", int(port)), Handler)
        self.port = self.httpd.server_address[1]
        self.url = f"http://127.0.0.1:{self.port}/#token={self.token}"

    def start_background(self) -> threading.Thread:
        t = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        t.start()
        return t

    def shutdown(self) -> None:
        try:
            self.httpd.shutdown()
        except Exception:  # noqa: BLE001
            pass
        try:
            self.httpd.server_close()
        except Exception:  # noqa: BLE001
            pass


def serve_gui(cfg: dict, port: int = 0, open_browser: bool = True) -> int:
    ctrl = HarnessController(cfg=cfg)
    srv = HarnessGuiServer(ctrl, port=port)
    print(f"qwen-llama-harness GUI v{harness.VERSION}: {srv.url}", flush=True)
    if open_browser:
        _open_gui_window(srv.url)
    try:
        srv.httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nGUI stopped.")
    finally:
        ctrl.cancel_task()
        srv.shutdown()
    return 0


# ---------- Cross-Platform Zero-Curses ANSI TUI ----------
def _disp_width(text: str) -> int:
    w = 0
    for ch in text:
        w += 2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1
    return w


def _fit_width(text: str, width: int) -> str:
    clean = str(text).replace("\r", " ").replace("\n", " ")
    out = []
    w = 0
    for ch in clean:
        cw = 2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1
        if w + cw > width:
            break
        out.append(ch)
        w += cw
    return "".join(out) + (" " * max(0, width - w))


class TuiState:
    def __init__(self, think: str = "high", mode: str = "strict"):
        self.tab = 0  # 0=Workspace, 1=Statistics, 2=Settings
        self.scroll = 0
        self.sel_setting = 0
        self.pending_edits: dict[str, object] = {}
        self.think = think
        self.mode = mode
        self.notice = ""
        self.input_mode: str | None = None  # None | "prompt" | "setting"
        self.input_buf = ""
        self.input_key = ""


def _setting_value(ctrl: HarnessController, ts: TuiState, path: str):
    if path in ts.pending_edits:
        return ts.pending_edits[path]
    return _get_nested(ctrl.cfg, path, "")


def render_tui_frame(ctrl: HarnessController, ts: TuiState, width: int = 100, height: int = 28) -> str:
    w = max(60, width)
    h = max(16, height)
    s = ctrl.get_state(probe=False)
    sv = s["server"]
    st = s["status"]
    lines: list[str] = []

    tabs = ["[1] Workspace", "[2] Statistics", "[3] Settings"]
    tab_bar = "  ".join(f"\x1b[7m {t} \x1b[0m" if i == ts.tab else f" {t} " for i, t in enumerate(tabs))
    hdr_info = (
        f" qwen-harness v{s['version']} | {sv.get('model') or 'offline'} "
        f"| ctx={sv.get('n_ctx') or '?'} | {st.get('state')}/{st.get('phase')} "
        f"| step {st.get('step',0)}/{st.get('max_steps',0)} "
        f"| think={ts.think} mode={ts.mode}"
    )
    lines.append("\x1b[1;44;37m" + _fit_width(hdr_info, w) + "\x1b[0m")
    lines.append(tab_bar + "\x1b[K")
    lines.append("-" * w)

    body_h = h - 5
    if ts.tab == 0:
        lw = max(32, (w * 58) // 100)
        rw = w - lw - 3
        evs = s["events"]
        ev_rows: list[str] = []
        for e in evs:
            ev_rows.append(f"@@{e['kind']} {e['label']}")
            for bl in str(e.get("body") or "").splitlines()[:3]:
                ev_rows.append("  " + bl)
        if not ev_rows:
            ev_rows = ["(no events yet — press 'n' to run a standalone task)"]
        end_idx = max(0, len(ev_rows) - ts.scroll)
        start_idx = max(0, end_idx - body_h)
        vis_ev = ev_rows[start_idx:end_idx]

        right_rows: list[str] = ["[Todos]"]
        for t in (s["todos"] or [])[:8]:
            right_rows.append(f"{'[x]' if t.get('done') else '[ ]'} {t.get('text','')}")
        if not s["todos"]:
            right_rows.append("(none)")
        sc = s["scratch"] or {}
        right_rows.append("")
        right_rows.append("[Ledger]")
        right_rows.append(f"plan={'O' if sc.get('plan') else 'X'} hyp={len(sc.get('hypotheses') or [])} ev={len(sc.get('evidence') or [])} ver={len(sc.get('verifications') or [])} ref={len(sc.get('reflections') or [])}")
        right_rows.append("")
        right_rows.append("[Latest Answer]")
        ans = s["last_error"] or s["last_answer"] or "(idle)"
        for al in ans.splitlines()[:10]:
            right_rows.append(al)

        for i in range(body_h):
            left = _fit_width(vis_ev[i] if i < len(vis_ev) else "", lw)
            right = _fit_width(right_rows[i] if i < len(right_rows) else "", rw)
            lines.append(f"{left} | {right}")
    elif ts.tab == 1:
        x = s["stats"]
        lr = s["learning"]
        sec_lines = [
            f"=== Execution & Tool Stats ===",
            f"  Tool Calls:   {x.get('tool_calls',0)}  (1st-try {x.get('first_try_rate',0)}% | retry {x.get('retry_ok',0)} | err {x.get('failures',0)} | parse {x.get('parse_failures',0)})",
            f"  Tokens:       prompt={x.get('prompt_tokens',0)}  completion={x.get('completion_tokens',0)}  ctx_now={st.get('context_tokens',0)}/{sv.get('n_ctx') or '?'}",
            f"  Context Mgmt: mask={x.get('mask_events',0)} ({x.get('mask_saved_chars',0)}B saved)  compact={x.get('compactions',0)}  dedup={x.get('dedup_hits',0)}",
            f"  Quality/Flow: gate_rej={x.get('gate_rejections',0)}  critic={x.get('critic_rounds',0)} (rev {x.get('critic_revisions',0)})  resumes={x.get('resumes',0)}/{x.get('auto_resumes',0)}",
            f"  Infra:        ssh_mux={x.get('ssh_mux_calls',0)}  ssh_1shot={x.get('ssh_oneshot_calls',0)}  web={x.get('web_requests',0)}  cdp={x.get('web_cdp_launches',0)}  sub={x.get('subagent_runs',0)}  probe={x.get('subagent_probes',0)}",
            "",
            f"=== Internal RL (episodes={lr.get('total_episodes',0)}, memrl={lr.get('episodic_count',0)}) ===",
        ]
        for a in (lr.get("arms") or [])[:6]:
            sec_lines.append(f"  {a['context']:<14} {a['tactic']:<20} n={a['n']:<3} Q={a['q']:+.3f}")
        if not lr.get("arms"):
            sec_lines.append("  (no RL episodes yet)")
        sec_lines.append("")
        sec_lines.append(f"=== RSI & Long-Term Memory (gen={lr.get('rsi_generation',0)}, rules={len(lr.get('rules') or [])}, LTM={lr.get('ltm_count',0)}) ===")
        for r in (lr.get("rules") or [])[:5]:
            sec_lines.append(f"  [{r['id']} fit={r['fitness']:+.2f}] {r['rule']}")
        if s.get("doctor_text"):
            sec_lines.append("")
            sec_lines.append("=== Last Doctor ===")
            for dl in s["doctor_text"].splitlines()[:6]:
                sec_lines.append("  " + dl)
        for i in range(body_h):
            lines.append(_fit_width(sec_lines[i] if i < len(sec_lines) else "", w))
    else:
        rows = SETTINGS_SCHEMA
        start_idx = max(0, min(ts.sel_setting - body_h // 2, max(0, len(rows) - body_h)))
        for i in range(body_h):
            idx = start_idx + i
            if idx >= len(rows):
                lines.append(" " * w)
                continue
            path, label, kind, _, group = rows[idx]
            val = _setting_value(ctrl, ts, path)
            dirty = "*" if path in ts.pending_edits else " "
            row_txt = f"{dirty} [{group[:12]:<12}] {label:<24} = {val}"
            if idx == ts.sel_setting:
                lines.append("\x1b[7m" + _fit_width(row_txt, w) + "\x1b[0m")
            else:
                lines.append(_fit_width(row_txt, w))

    lines.append("-" * w)
    if ts.input_mode == "prompt":
        foot = f"TASK> {ts.input_buf}_   (Enter=run, Esc=cancel)"
    elif ts.input_mode == "setting":
        foot = f"EDIT {ts.input_key}> {ts.input_buf}_   (Enter=apply, Esc=cancel)"
    elif ts.tab == 0:
        foot = "n:Task  x:Cancel  c:Reset  m:Mode  t:Think  j/k:Scroll  Tab/1-3:Tabs  q:Quit"
    elif ts.tab == 1:
        foot = "d:Doctor  e:Evolve(RSI)  r:Refresh  Tab/1-3:Tabs  q:Quit"
    else:
        foot = "j/k:Move  Enter/Space:Edit  s:Save  R:Reload  Tab/1-3:Tabs  q:Quit"
    if ts.notice and not ts.input_mode:
        foot = f"{ts.notice} | {foot}"
    lines.append("\x1b[2m" + _fit_width(foot, w) + "\x1b[0m")
    return "\x1b[H" + "\n".join(lines)


def handle_tui_key(ctrl: HarnessController, ts: TuiState, key: str) -> bool:
    """Handle one decoded key token. Returns False to quit."""
    if ts.input_mode is not None:
        if key == "ESC":
            ts.input_mode = None
            ts.input_buf = ""
            ts.notice = "cancelled"
        elif key == "ENTER":
            val = ts.input_buf.strip()
            mode = ts.input_mode
            target_key = ts.input_key
            ts.input_mode = None
            ts.input_buf = ""
            if mode == "prompt" and val:
                res = ctrl.start_task(val, think=ts.think, mode=ts.mode)
                ts.notice = f"started {res['task_id']}" if res.get("started") else str(res.get("error"))
                ts.scroll = 0
            elif mode == "setting" and target_key:
                ts.pending_edits[target_key] = val
                ts.notice = f"staged {target_key}={val} (press 's' to save)"
        elif key == "BS":
            ts.input_buf = ts.input_buf[:-1]
        elif len(key) == 1 and key >= " ":
            ts.input_buf += key
        return True

    if key in ("q", "CTRL_C"):
        return False
    if key == "TAB":
        ts.tab = (ts.tab + 1) % 3
        return True
    if key in ("1", "2", "3"):
        ts.tab = int(key) - 1
        return True

    if ts.tab == 0:
        if key in ("n", "ENTER"):
            ts.input_mode = "prompt"
            ts.input_buf = ""
        elif key == "x":
            res = ctrl.cancel_task()
            ts.notice = "cancelling…" if res.get("cancelled") else str(res.get("error"))
        elif key == "c":
            res = ctrl.reset_context()
            ts.notice = "cleared" if res.get("reset") else str(res.get("error"))
        elif key == "m":
            order = ("strict", "standard", "fast")
            ts.mode = order[(order.index(ts.mode) + 1) % len(order)] if ts.mode in order else "strict"
            ts.notice = f"mode={ts.mode}"
        elif key == "t":
            order = ("high", "med", "low", "off")
            ts.think = order[(order.index(ts.think) + 1) % len(order)] if ts.think in order else "high"
            ts.notice = f"think={ts.think}"
        elif key in ("UP", "k"):
            ts.scroll = min(200, ts.scroll + 2)
        elif key in ("DOWN", "j"):
            ts.scroll = max(0, ts.scroll - 2)
        elif key == "PGUP":
            ts.scroll = min(200, ts.scroll + 10)
        elif key == "PGDN":
            ts.scroll = max(0, ts.scroll - 10)
    elif ts.tab == 1:
        if key == "r":
            ctrl.refresh_probe(force=True)
            ts.notice = "refreshed"
        elif key == "d":
            ctrl.run_doctor()
            ts.notice = "doctor done"
        elif key == "e":
            res = ctrl.run_evolve()
            ts.notice = f"evolve gen={res.get('generation', '?')}"
    else:
        if key in ("UP", "k"):
            ts.sel_setting = max(0, ts.sel_setting - 1)
        elif key in ("DOWN", "j"):
            ts.sel_setting = min(len(SETTINGS_SCHEMA) - 1, ts.sel_setting + 1)
        elif key in ("ENTER", " "):
            path, _, kind, meta, _ = SETTINGS_SCHEMA[ts.sel_setting]
            cur = _setting_value(ctrl, ts, path)
            if kind == "bool":
                ts.pending_edits[path] = not bool(cur)
                ts.notice = f"staged {path}={ts.pending_edits[path]} (press 's' to save)"
            elif kind == "enum":
                opts = list(meta)
                s_cur = ("true" if cur else "false") if isinstance(cur, bool) else str(cur)
                idx = (opts.index(s_cur) + 1) % len(opts) if s_cur in opts else 0
                ts.pending_edits[path] = opts[idx]
                ts.notice = f"staged {path}={opts[idx]} (press 's' to save)"
            else:
                ts.input_mode = "setting"
                ts.input_key = path
                ts.input_buf = str(cur)
        elif key == "s":
            if not ts.pending_edits:
                ts.notice = "no pending edits"
            else:
                try:
                    res = ctrl.save_settings(ts.pending_edits)
                    ts.pending_edits.clear()
                    ts.notice = f"saved {len(res.get('updated') or [])} field(s)"
                except ValueError as e:
                    ts.notice = f"err: {e}"
        elif key == "R":
            ctrl.reload_config()
            ts.pending_edits.clear()
            ts.notice = "reloaded"
    return True


def _enable_win_vt() -> None:
    if os.name != "nt":
        return
    try:
        import ctypes
        k32 = ctypes.windll.kernel32
        h = k32.GetStdHandle(-11)
        mode = ctypes.c_uint32()
        if k32.GetConsoleMode(h, ctypes.byref(mode)):
            k32.SetConsoleMode(h, mode.value | 0x0004)
    except Exception:  # noqa: BLE001
        pass


def _read_key_win() -> str | None:
    import msvcrt
    if not msvcrt.kbhit():
        return None
    ch = msvcrt.getwch()
    if ch == "\x03":
        return "CTRL_C"
    if ch == "\r":
        return "ENTER"
    if ch == "\t":
        return "TAB"
    if ch == "\x1b":
        return "ESC"
    if ch == "\x08":
        return "BS"
    if ch in ("\x00", "\xe0"):
        ext = msvcrt.getwch()
        return {"H": "UP", "P": "DOWN", "I": "PGUP", "Q": "PGDN"}.get(ext, "")
    return ch


def _read_key_posix(fd: int) -> str | None:
    import select
    r, _, _ = select.select([fd], [], [], 0.2)
    if not r:
        return None
    ch = os.read(fd, 1).decode("utf-8", errors="ignore")
    if not ch:
        return None
    if ch == "\x03":
        return "CTRL_C"
    if ch in ("\r", "\n"):
        return "ENTER"
    if ch == "\t":
        return "TAB"
    if ch in ("\x7f", "\x08"):
        return "BS"
    if ch == "\x1b":
        r2, _, _ = select.select([fd], [], [], 0.03)
        if not r2:
            return "ESC"
        seq = os.read(fd, 4).decode("utf-8", errors="ignore")
        return {"[A": "UP", "[B": "DOWN", "[5~": "PGUP", "[6~": "PGDN"}.get(seq, "ESC")
    return ch


def run_tui(cfg: dict) -> int:
    ctrl = HarnessController(cfg=cfg)
    ctrl.refresh_probe(force=True)
    ts = TuiState(
        think=str(cfg.get("think") or "high"),
        mode=str((cfg.get("quality") or {}).get("mode") or "strict"),
    )
    if os.name == "nt":
        _enable_win_vt()
        sys.stdout.write("\x1b[?1049h\x1b[?25l")
        sys.stdout.flush()
        try:
            while True:
                cols, rows = shutil.get_terminal_size((100, 28))
                sys.stdout.write(render_tui_frame(ctrl, ts, cols, rows))
                sys.stdout.flush()
                k = _read_key_win()
                if k is not None and not handle_tui_key(ctrl, ts, k):
                    break
                time.sleep(0.12)
        finally:
            ctrl.cancel_task()
            sys.stdout.write("\x1b[?25h\x1b[?1049l")
            sys.stdout.flush()
    else:
        import termios
        import tty
        fd = sys.stdin.fileno()
        old = termios.tcgetattr(fd)
        sys.stdout.write("\x1b[?1049h\x1b[?25l")
        sys.stdout.flush()
        try:
            tty.setcbreak(fd)
            while True:
                cols, rows = shutil.get_terminal_size((100, 28))
                sys.stdout.write(render_tui_frame(ctrl, ts, cols, rows))
                sys.stdout.flush()
                k = _read_key_posix(fd)
                if k is not None and not handle_tui_key(ctrl, ts, k):
                    break
        finally:
            ctrl.cancel_task()
            termios.tcsetattr(fd, termios.TCSADRAIN, old)
            sys.stdout.write("\x1b[?25h\x1b[?1049l")
            sys.stdout.flush()
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="qwen-harness-ui", description="Standalone GUI/TUI for qwen-llama-harness")
    ap.add_argument("--config", help="Path to JSON config file")
    ap.add_argument("--workspace", help="Override write_root workspace directory")
    ap.add_argument("--api", help="Override llama.cpp API base URL")
    ap.add_argument("--gui", action="store_true", help="Force GUI mode")
    ap.add_argument("--tui", action="store_true", help="Force TUI mode")
    ap.add_argument("--ui-port", type=int, default=0, help="Port for GUI loopback server")
    ap.add_argument("--no-open", action="store_true", help="Do not auto-open browser window")
    args = ap.parse_args(argv)
    cfg = harness.load_config(config_path=args.config, workspace=args.workspace, api_base=args.api)
    use_tui = args.tui or (not args.gui and os.name != "nt" and bool(os.environ.get("SSH_CONNECTION")) and not os.environ.get("DISPLAY"))
    if use_tui:
        return run_tui(cfg)
    return serve_gui(cfg, port=args.ui_port, open_browser=not args.no_open)


if __name__ == "__main__":
    raise SystemExit(main())
