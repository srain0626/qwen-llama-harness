#!/usr/bin/env python3
"""harness_ui: Unified ultra-lightweight stdlib-only Dashboard, GUI & TUI for qwen-llama-harness.

Zero external dependencies (Python 3.10+ standard library only).
Unifies llama.cpp live telemetry (formerly llama-dash) and the standalone
qwen-llama-harness Agent Studio into a single module:
  - LlamaTelemetry: zero-subprocess Windows PDH / Linux /proc hardware monitor,
    persistent keep-alive socket client for /slots, /props, /v1/models,
    incremental server.err.log tail (timing, MTP draft acceptance, graph reuse,
    recent task history), optional sensors.json, and 240-sample ring buffers.
  - HarnessController: shared thread-safe state hub (live event stream,
    per-tool breakdown, efficiency metrics, RL/RSI/LTM telemetry, redacted
    hot-reload settings manager, standalone task runner with cancel_event).
  - Cross-platform 4-tab ANSI TUI (--tui / --dash / --once): Live Dash,
    Workspace, Statistics & Graphs, and Settings — zero curses, CJK-exact
    box drawing, 2x half-block area graphs, sparklines, color/mono themes.
  - Standalone dark-mode SVG-chart Web GUI (--gui): loopback-only
    ThreadingHTTPServer with per-session token auth, SSE live updates,
    zero-CDN vanilla SPA with inline SVG area/dual/bar charts.
"""
from __future__ import annotations

import argparse
from collections import deque
import contextlib
import glob
import hmac
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import math
import os
import re
import secrets
import shutil
import signal
import socket
import ssl
import subprocess
import sys
import threading
import time
import unicodedata
import urllib.parse
import webbrowser

import harness

HERE = os.path.dirname(os.path.abspath(__file__))
IS_WIN = os.name == "nt"
HIST_CAP = 240

# Editable settings descriptor: (dotted_path, label, kind, options_or_bounds, group)
SETTINGS_SCHEMA: list[tuple[str, str, str, object, str]] = [
    ("api_base", "API Base URL", "str", None, "Connection"),
    ("model", "Model ID (auto)", "str", None, "Connection"),
    ("write_root", "Workspace Root", "str", None, "Connection"),
    ("default_shell", "Default Shell", "enum", ("auto", "fastsh", "pwsh", "powershell", "bash", "sh", "direct"), "Connection"),
    ("allow_all_commands", "Allow All Commands", "bool", None, "Connection"),
    ("think", "Think Level", "enum", ("auto", "off", "low", "med", "high", "xhigh"), "Quality & Steps"),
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
    ("dashboard.interval_s", "Dash Poll Interval (s)", "float", (0.2, 10.0), "Dashboard"),
    ("dashboard.vram_gb", "GPU Total VRAM (GiB)", "float", (1.0, 512.0), "Dashboard"),
    ("dashboard.theme", "TUI Theme", "enum", ("color", "mono"), "Dashboard"),
    ("dashboard.log_file", "llama-server Log Path", "str", None, "Dashboard"),
    ("dashboard.sensors_file", "Sensors JSON Path", "str", None, "Dashboard"),
    ("metrics.enabled", "Record Benchmark Metrics", "bool", None, "Metrics"),
    ("metrics.export_csv", "Export agent_runs.csv", "bool", None, "Metrics"),
    ("metrics.log_llm_calls", "Log Low-Level LLM Calls", "bool", None, "Metrics"),
    ("metrics.dir", "Metrics Directory", "str", None, "Metrics"),
    ("think_policy.floor", "Auto Think Floor", "enum", ("off", "low", "med", "high"), "Quality & Steps"),
    ("think_policy.ceiling", "Auto Think Ceiling", "enum", ("low", "med", "high", "xhigh"), "Quality & Steps"),
    ("think_policy.learn", "Learn Think Policy", "bool", None, "Learning & Memory"),
    ("finetune.enabled", "Collect Fine-Tuning Data", "bool", None, "Dataset & Backend"),
    ("finetune.collect_dpo", "Collect DPO Pairs", "bool", None, "Dataset & Backend"),
    ("finetune.dir", "Fine-Tuning Dataset Dir", "str", None, "Dataset & Backend"),
    ("harness_runtime", "Agent Harness Runtime", "enum", ("auto", "rust", "python"), "Dataset & Backend"),
    ("backend.provider", "Inference Backend", "enum", ("llama.cpp", "ferrum", "openai-compat", "custom"), "Dataset & Backend"),
    ("backend.ferrum_backend", "Ferrum GPU Backend", "enum", ("auto", "cuda", "rocm", "vulkan", "cpu"), "Dataset & Backend"),
    ("backend.spec_type", "Speculative Mode", "enum", ("auto", "draft-mtp", "draft-dflash", "draft-dflash2", "ngram", "none"), "Dataset & Backend"),
    ("backend.model_path", "Server GGUF Model Path", "str", None, "Dataset & Backend"),
    ("backend.draft_model_path", "Draft Model GGUF (DFlash)", "str", None, "Dataset & Backend"),
    ("backend.start_cmd", "Server Custom Start Cmd", "str", None, "Dataset & Backend"),
    ("backend.stop_cmd", "Server Custom Stop Cmd", "str", None, "Dataset & Backend"),
]

_EVENT_HDR_RE = re.compile(r"^@@(think|cmd|result|say|peer|sys)(?:\s+(.*))?$")
_ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")

# llama-server log regexes
_RE_TG = re.compile(r"task\s+(\d+)\s*\|\s+n_gen =\s+(\d+),\s+tg =\s+([\d.]+) t/s,\s+tg_3s =\s+([\d.]+) t/s")
_RE_PP = re.compile(r"task\s+(\d+)\s*\|\s+prompt eval time =\s+([\d.]+) ms /\s+(\d+) tokens \(.*?([\d.]+) tokens per second\)")
_RE_EV = re.compile(r"task\s+(\d+)\s*\|\s+eval time =\s+([\d.]+) ms /\s+(\d+) tokens \(.*?([\d.]+) tokens per second\)")
_RE_TOT = re.compile(r"task\s+(\d+)\s*\|\s+total time =\s+([\d.]+) ms /\s+(\d+) tokens")
_RE_DRAFT = re.compile(r"task\s+(\d+)\s*\|\s+draft acceptance =\s+([\d.]+) \(\s*(\d+) accepted /\s+(\d+) generated\), mean len =\s+([\d.]+)")
_RE_LAUNCH = re.compile(r"task\s+(\d+)\s*\|\s+processing task")
_RE_RELEASE = re.compile(r"task\s+(\d+)\s*\|\s+stop processing: n_tokens =\s+(\d+), truncated =\s+(\d+)")
_RE_GRAPH = re.compile(r"graphs reused =\s+(\d+)")
_RE_REALLOC = re.compile(r"graph reallocs =\s+(\d+)\s+/\s+(\d+)")
_RE_LCP = re.compile(r"selected slot by LCP similarity, f_sim_best =\s+([\d.]+).*?f_keep =\s+([\d.]+)")

_VRAM_BUCKETS_GIB = (16, 24, 32, 48, 64, 80, 96, 128, 192, 256, 512)
_BLOCKS = " ▁▂▃▄▅▆▇█"


# ---------- Helpers ----------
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


def _char_width(ch: str) -> int:
    o = ord(ch)
    if o < 0x300:
        return 1
    if unicodedata.combining(ch):
        return 0
    return 2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1


def _disp_width(text: str) -> int:
    return sum(_char_width(ch) for ch in text)


def _strip_ansi(text: str) -> str:
    return _ANSI_RE.sub("", text)


def _clip(text: str, width: int) -> str:
    if width <= 0:
        return ""
    out: list[str] = []
    w = 0
    for ch in text:
        cw = _char_width(ch)
        if w + cw > width:
            break
        out.append(ch)
        w += cw
    return "".join(out)


def _fit_width(text: str, width: int) -> str:
    clean = str(text).replace("\r", " ").replace("\n", " ")
    clipped = _clip(clean, width)
    return clipped + (" " * max(0, width - _disp_width(clipped)))


def _wrap_text(text: str, width: int) -> list[str]:
    w = max(1, width)
    lines: list[str] = []
    for para in text.split("\n"):
        if not para:
            lines.append("")
            continue
        cur: list[str] = []
        curw = 0
        for ch in para:
            cw = _char_width(ch)
            if curw + cw > w and cur:
                lines.append("".join(cur))
                cur, curw = [], 0
            cur.append(ch)
            curw += cw
        lines.append("".join(cur))
    return lines


def _fmt_int(n) -> str:
    return f"{int(n):,}" if n is not None else "-"


def _fmt_gb(b) -> str:
    return f"{float(b) / 1073741824:.2f}G" if b is not None else "-"


def _fmt_rate(bps) -> str:
    if bps is None:
        return "-"
    val = float(bps)
    for unit, div in (("G/s", 1073741824), ("M/s", 1048576), ("K/s", 1024)):
        if val >= div:
            return f"{val / div:.1f}{unit}"
    return f"{val:.0f}B/s"


def _fmt_dur(sec) -> str:
    if sec is None:
        return "-"
    sec_i = max(0, int(sec))
    h, rem = divmod(sec_i, 3600)
    m, s_ = divmod(rem, 60)
    return f"{h}:{m:02d}:{s_:02d}" if h else f"{m:02d}:{s_:02d}"


def _series_stats(vals, positive_only: bool = False) -> dict:
    raw = [float(v) for v in vals if v is not None and (v > 0 if positive_only else True)]
    if not raw:
        return {"now": None, "avg": None, "p50": None, "p95": None, "max": None}
    s_vals = sorted(raw)
    n = len(s_vals)
    p50 = s_vals[int(0.50 * (n - 1))]
    p95 = s_vals[int(0.95 * (n - 1))]
    last_val = None
    for v in reversed(list(vals)):
        if v is not None and (float(v) > 0 if positive_only else True):
            last_val = float(v)
            break
    return {
        "now": round(last_val, 2) if last_val is not None else None,
        "avg": round(sum(raw) / n, 2),
        "p50": round(p50, 2),
        "p95": round(p95, 2),
        "max": round(s_vals[-1], 2),
    }


def _spark(values, width: int, vmax: float | None = None) -> str:
    if width <= 0:
        return ""
    vals = list(values)[-width:]
    vals = [None] * (width - len(vals)) + vals
    hi = vmax if (vmax is not None and vmax > 0) else max([float(v) for v in vals if v is not None] or [1.0])
    hi = hi if hi > 0 else 1.0
    out: list[str] = []
    for v in vals:
        if v is None:
            out.append(" ")
        else:
            idx = int(round(max(0.0, min(1.0, float(v) / hi)) * 8))
            out.append(_BLOCKS[idx])
    return "".join(out)


def _area_graph(values, width: int, rows: int, vmax: float | None = None) -> tuple[list[str], float]:
    """2x vertical resolution half-block area graph."""
    w = max(1, width)
    r = max(1, rows)
    vals = list(values)[-w:]
    vals = [None] * (w - len(vals)) + vals
    hi = vmax if (vmax is not None and vmax > 0) else max([float(v) for v in vals if v is not None] or [1.0])
    hi = hi if hi > 0 else 1.0
    levels = r * 2
    heights: list[int] = []
    for v in vals:
        if v is None:
            heights.append(-1)
        else:
            heights.append(int(round(max(0.0, min(1.0, float(v) / hi)) * levels)))
    lines: list[str] = []
    for row in range(r):
        top_lv = levels - row * 2
        bot_lv = top_lv - 1
        chars: list[str] = []
        for hv in heights:
            if hv >= top_lv:
                chars.append("█")
            elif hv >= bot_lv and hv > 0:
                chars.append("▄")
            elif hv == 0 and row == r - 1:
                chars.append("▁")
            else:
                chars.append(" ")
        lines.append("".join(chars))
    return lines, hi


def _write_pidfile(path: str | None) -> str | None:
    if not path:
        return None
    full = os.path.abspath(os.path.expanduser(str(path)))
    try:
        os.makedirs(os.path.dirname(full), exist_ok=True)
        with open(full, "w", encoding="utf-8") as f:
            f.write(str(os.getpid()))
        return full
    except OSError:
        return None


def _remove_pidfile(path: str | None) -> None:
    if not path:
        return
    try:
        with open(path, encoding="utf-8") as f:
            if f.read().strip() == str(os.getpid()):
                os.remove(path)
    except OSError:
        pass


# ---------- Persistent Socket Client for llama.cpp ----------
class LlamaSocketClient:
    """Lightweight keep-alive HTTP/HTTPS socket client (avoids http.client overhead)."""

    def __init__(self, base_url: str, api_key: str = ""):
        _, root = harness._normalize_api(base_url)
        parsed = urllib.parse.urlsplit(root)
        self.scheme = (parsed.scheme or "http").lower()
        self.host = parsed.hostname or "127.0.0.1"
        self.port = parsed.port or (443 if self.scheme == "https" else 80)
        self.base_path = (parsed.path or "").rstrip("/")
        self.key = api_key or ""
        self.sock: socket.socket | None = None
        self.buf = b""

    def _connect(self, timeout: float) -> None:
        self.close()
        raw = socket.create_connection((self.host, self.port), timeout=timeout)
        if self.scheme == "https":
            ctx = ssl.create_default_context()
            raw = ctx.wrap_socket(raw, server_hostname=self.host)
        raw.settimeout(timeout)
        self.sock = raw
        self.buf = b""

    def _read_until(self, marker: bytes) -> bytes:
        assert self.sock is not None
        while marker not in self.buf:
            chunk = self.sock.recv(65536)
            if not chunk:
                raise OSError("connection closed")
            self.buf += chunk
            if len(self.buf) > 4_194_304:
                raise OSError("response too large")
        head, self.buf = self.buf.split(marker, 1)
        return head

    def _read_exact(self, n: int) -> bytes:
        assert self.sock is not None
        while len(self.buf) < n:
            chunk = self.sock.recv(65536)
            if not chunk:
                raise OSError("connection closed")
            self.buf += chunk
        body, self.buf = self.buf[:n], self.buf[n:]
        return body

    def _read_chunked(self) -> bytes:
        parts: list[bytes] = []
        while True:
            size_line = self._read_until(b"\r\n").split(b";", 1)[0].strip()
            size = int(size_line or b"0", 16)
            if size == 0:
                self._read_until(b"\r\n")
                return b"".join(parts)
            parts.append(self._read_exact(size))
            self._read_exact(2)

    def get_json(self, path: str, timeout: float = 0.9):
        full_path = self.base_path + path
        last_err: Exception | None = None
        for _ in (1, 2):
            try:
                if self.sock is None:
                    self._connect(timeout)
                assert self.sock is not None
                self.sock.settimeout(timeout)
                req = [
                    f"GET {full_path} HTTP/1.1",
                    f"Host: {self.host}:{self.port}",
                    "Accept: application/json",
                ]
                if self.key:
                    req.append("Authorization: Bearer " + self.key)
                req.append("Connection: keep-alive")
                self.sock.sendall(("\r\n".join(req) + "\r\n\r\n").encode("ascii"))
                head = self._read_until(b"\r\n\r\n").decode("iso-8859-1", "replace")
                status_parts = head.split("\r\n", 1)[0].split(" ", 2)
                status = int(status_parts[1]) if len(status_parts) > 1 else 0
                headers: dict[str, str] = {}
                for ln in head.split("\r\n")[1:]:
                    k, _, v = ln.partition(":")
                    headers[k.strip().lower()] = v.strip()
                if "chunked" in headers.get("transfer-encoding", "").lower():
                    body = self._read_chunked()
                elif "content-length" in headers:
                    body = self._read_exact(int(headers["content-length"]))
                else:
                    body = b""
                if headers.get("connection", "").lower() == "close":
                    self.close()
                if status != 200:
                    raise OSError(f"HTTP {status}")
                return json.loads(body.decode("utf-8", "replace"))
            except Exception as e:  # noqa: BLE001
                last_err = e
                self.close()
        raise last_err or OSError("request failed")

    def close(self) -> None:
        if self.sock is not None:
            try:
                self.sock.close()
            except OSError:
                pass
            self.sock = None
            self.buf = b""


# ---------- Incremental llama-server Log Tail ----------
def _discover_log_path(cfg: dict) -> str:
    dash_cfg = cfg.get("dashboard") if isinstance(cfg.get("dashboard"), dict) else {}
    explicit = str(dash_cfg.get("log_file") or "").strip()
    if explicit:
        return os.path.normpath(os.path.expanduser(explicit))
    env_p = os.environ.get("LLAMA_LOG", "").strip()
    if env_p:
        return os.path.normpath(os.path.expanduser(env_p))
    bases: list[str] = []
    for cand_base in (cfg.get("write_root"), cfg.get("_config_dir"), HERE):
        if cand_base:
            ab = os.path.abspath(str(cand_base))
            if ab not in bases:
                bases.append(ab)
    names = ("server.err.log", "llama-server.log", "llama.log")
    for b in bases:
        for fn in names:
            p = os.path.join(b, fn)
            if os.path.isfile(p):
                return p
    for b in bases:
        parent = os.path.dirname(b)
        if not parent or parent == b:
            continue
        for fn in names:
            for match in sorted(glob.glob(os.path.join(parent, "*llama*", fn))):
                if os.path.isfile(match):
                    return match
    return ""


class LlamaLogTail:
    """Incremental tail parser for llama-server timing, MTP draft, and graph reuse logs."""

    def __init__(self, path: str = "", on_task_release=None):
        self.path = path
        self.on_task_release = on_task_release
        self.offset = 0
        self.partial = ""
        self.seeded = False
        self.last: dict = {}
        self._active: dict[int, dict] = {}
        self._pending_release: dict[int, dict] = {}
        self.new_completed: deque[dict] = deque(maxlen=64)
        self.recent_tasks: deque[dict] = deque(maxlen=15)
        self.live_tg: float | None = None
        self.live_tg3: float | None = None
        self.live_ngen: int | None = None
        self.live_task: int | None = None
        self.last_lcp_sim: float | None = None
        self.last_lcp_keep: float | None = None
        self.tasks_done = 0
        self.tokens_done = 0
        self.accept_sum = 0.0
        self.accept_n = 0
        self.draft_history: deque[float] = deque(maxlen=HIST_CAP)
        self.error: str | None = None

    def set_path(self, path: str) -> None:
        if path != self.path:
            self.path = path
            self.offset = 0
            self.partial = ""
            self.seeded = False
            self._active.clear()
            self._pending_release.clear()
            self.new_completed.clear()
            self.error = None

    def reset_session(self) -> None:
        self.tasks_done = 0
        self.tokens_done = 0
        self.accept_sum = 0.0
        self.accept_n = 0
        self.draft_history.clear()
        self.new_completed.clear()

    def _build_snap_rec(self, tid: int, rec: dict, rel_tok: int, trunc: int) -> dict:
        return {
            "task": tid,
            "pp_tokens": rec.get("pp_tokens"),
            "pp_tps": round(rec["pp_tps"], 1) if rec.get("pp_tps") is not None else None,
            "pp_ms": round(rec["pp_ms"], 1) if rec.get("pp_ms") is not None else None,
            "ev_tokens": rec.get("ev_tokens"),
            "ev_tps": round(rec["ev_tps"], 1) if rec.get("ev_tps") is not None else None,
            "total_ms": round(rec["total_ms"], 1) if rec.get("total_ms") is not None else None,
            "total_s": round(rec["total_ms"] / 1000.0, 2) if rec.get("total_ms") is not None else None,
            "total_tokens": rec.get("total_tokens"),
            "ctx_tokens_after": rel_tok,
            "draft_pct": round(rec["draft_acc"] * 100.0, 1) if rec.get("draft_acc") is not None else None,
            "draft_ok": rec.get("draft_ok"),
            "draft_gen": rec.get("draft_gen"),
            "draft_mean": round(rec["draft_mean"], 2) if rec.get("draft_mean") is not None else None,
            "graphs_reused": self.last.get("graphs_reused"),
            "reallocs": self.last.get("reallocs"),
            "lcp_sim": self.last_lcp_sim,
            "lcp_keep": self.last_lcp_keep,
            "truncated": trunc,
        }

    def _finalize_task(self, tid: int, rec: dict, rel_tok: int, trunc: int, count_session: bool) -> dict:
        snap_rec = self._build_snap_rec(tid, rec, rel_tok, trunc)
        self.recent_tasks.append(snap_rec)
        if count_session:
            self.tasks_done += 1
            self.tokens_done += int(rec.get("ev_tokens") or 0)
            self.new_completed.append(snap_rec)
            if callable(self.on_task_release):
                try:
                    self.on_task_release(snap_rec)
                except Exception:  # noqa: BLE001
                    pass
        return snap_rec

    def _feed(self, line: str, count_session: bool) -> None:
        m = _RE_TG.search(line)
        if m:
            tid = int(m.group(1))
            self.live_task = tid
            self.live_ngen = int(m.group(2))
            self.live_tg = float(m.group(3))
            self.live_tg3 = float(m.group(4))
            return
        m = _RE_PP.search(line)
        if m:
            tid = int(m.group(1))
            upd = {"task": tid, "pp_ms": float(m.group(2)), "pp_tokens": int(m.group(3)), "pp_tps": float(m.group(4))}
            self.last.update(upd)
            self._active.setdefault(tid, {"task": tid}).update(upd)
            return
        m = _RE_EV.search(line)
        if m:
            tid = int(m.group(1))
            upd = {"ev_ms": float(m.group(2)), "ev_tokens": int(m.group(3)), "ev_tps": float(m.group(4))}
            self.last.update(upd)
            self._active.setdefault(tid, {"task": tid}).update(upd)
            return
        m = _RE_TOT.search(line)
        if m:
            tid = int(m.group(1))
            upd = {"total_ms": float(m.group(2)), "total_tokens": int(m.group(3))}
            self.last.update(upd)
            self._active.setdefault(tid, {"task": tid}).update(upd)
            pend = self._pending_release.pop(tid, None)
            if pend is not None:
                rec = self._active.pop(tid, {"task": tid})
                self._finalize_task(tid, rec, pend["release_tokens"], pend["truncated"], pend["count_session"])
            return
        m = _RE_DRAFT.search(line)
        if m:
            tid = int(m.group(1))
            acc = float(m.group(2))
            upd = {
                "draft_acc": acc, "draft_ok": int(m.group(3)),
                "draft_gen": int(m.group(4)), "draft_mean": float(m.group(5)),
            }
            self.last.update(upd)
            self._active.setdefault(tid, {"task": tid}).update(upd)
            # Update draft fields in-place when an older engine logs draft acceptance after release/total.
            for item in reversed(self.recent_tasks):
                if item.get("task") == tid:
                    item["draft_pct"] = round(acc * 100.0, 1)
                    item["draft_ok"] = int(m.group(3))
                    item["draft_gen"] = int(m.group(4))
                    item["draft_mean"] = round(float(m.group(5)), 2)
                    break
            self.draft_history.append(round(acc * 100.0, 1))
            if count_session:
                self.accept_sum += acc
                self.accept_n += 1
            return
        m = _RE_GRAPH.search(line)
        if m:
            self.last["graphs_reused"] = int(m.group(1))
            return
        m = _RE_REALLOC.search(line)
        if m:
            self.last["reallocs"] = int(m.group(1))
            self.last["reallocs_total"] = int(m.group(2))
            return
        m = _RE_LCP.search(line)
        if m:
            self.last_lcp_sim = float(m.group(1))
            self.last_lcp_keep = float(m.group(2))
            return
        m = _RE_RELEASE.search(line)
        if m:
            tid = int(m.group(1))
            rel_tok = int(m.group(2))
            trunc = int(m.group(3))
            self.last.update(release_task=tid, release_tokens=rel_tok, truncated=trunc)
            rec = self._active.pop(tid, None)
            if rec is None:
                rec = dict(self.last) if self.last.get("task") == tid else {"task": tid}
            rec["release_tokens"] = rel_tok
            rec["truncated"] = trunc
            if rec.get("ev_tokens") is not None or rec.get("pp_tokens") is not None:
                self._finalize_task(tid, rec, rel_tok, trunc, count_session)
            else:
                # Out-of-order log lines (e.g. ferrum <= 0.3.1 prints release before print_timing):
                # wait for _RE_TOT for this exact task id so tasks never shift by 1.
                self._pending_release[tid] = {
                    "release_tokens": rel_tok,
                    "truncated": trunc,
                    "count_session": count_session,
                }
                if len(self._pending_release) > 32:
                    for k in sorted(self._pending_release)[:16]:
                        self._pending_release.pop(k, None)
            self.live_tg = self.live_tg3 = self.live_ngen = None
            if len(self._active) > 32:
                for k in sorted(self._active)[:16]:
                    self._active.pop(k, None)
            return
        m = _RE_LAUNCH.search(line)
        if m:
            self.live_task = int(m.group(1))

    def poll(self) -> None:
        if not self.path:
            self.error = None
            return
        try:
            size = os.path.getsize(self.path)
        except OSError as e:
            self.error = f"log: {e.strerror or e}"
            return
        self.error = None
        if not self.seeded:
            self.offset = max(0, size - 524288)
            self.seeded = True
            count = False
        else:
            count = True
        if size < self.offset:
            self.offset = 0
            self.partial = ""
        if size == self.offset:
            return
        try:
            with open(self.path, "rb") as f:
                f.seek(self.offset)
                data = f.read(min(size - self.offset, 1048576))
                self.offset = f.tell()
        except OSError as e:
            self.error = f"log read: {e.strerror or e}"
            return
        text = self.partial + data.decode("utf-8", "replace")
        lines = text.split("\n")
        self.partial = lines.pop()
        for line in lines:
            if line:
                self._feed(line, count)


# ---------- Zero-Subprocess Hardware Collectors ----------
class SysInfo:
    def __init__(self):
        self.cpu_total: float | None = None
        self.cores: list[float] = []
        self.ram_total: float | None = None
        self.ram_avail: float | None = None
        self.ram_load: float | None = None
        self.committed_pct: float | None = None
        self.llama_pid: int | None = None
        self.proc_name: str = ""
        self.llama_ws: float | None = None
        self.llama_private: float | None = None
        self.llama_cpu: float | None = None
        self.llama_elapsed: float | None = None
        self.gpu_util: float | None = None
        self.vram_ded: float | None = None
        self.vram_shared: float | None = None
        self.vram_total: float | None = None
        self.disk_r: float | None = None
        self.disk_w: float | None = None
        self.net_bps: float | None = None
        self.cpu_temp: float | None = None
        self.gpu_temp: float | None = None
        self.gpu_power: float | None = None
        self.gpu_fan: float | None = None
        self.temp_note: str | None = None
        self.self_rss_mb: float | None = None
        self.error: str | None = None

    def to_dict(self) -> dict:
        return {
            "cpu_total": round(self.cpu_total, 1) if self.cpu_total is not None else None,
            "cores": [round(c, 1) for c in self.cores],
            "ram_total": self.ram_total,
            "ram_avail": self.ram_avail,
            "ram_load": round(self.ram_load, 1) if self.ram_load is not None else None,
            "committed_pct": round(self.committed_pct, 1) if self.committed_pct is not None else None,
            "llama_pid": self.llama_pid,
            "proc_name": self.proc_name,
            "llama_ws": self.llama_ws,
            "llama_private": self.llama_private,
            "llama_cpu": round(self.llama_cpu, 1) if self.llama_cpu is not None else None,
            "llama_elapsed": self.llama_elapsed,
            "gpu_util": round(self.gpu_util, 1) if self.gpu_util is not None else None,
            "vram_ded": self.vram_ded,
            "vram_shared": self.vram_shared,
            "vram_total": self.vram_total,
            "disk_r": self.disk_r,
            "disk_w": self.disk_w,
            "net_bps": self.net_bps,
            "cpu_temp": self.cpu_temp,
            "gpu_temp": self.gpu_temp,
            "gpu_power": self.gpu_power,
            "gpu_fan": self.gpu_fan,
            "temp_note": self.temp_note,
            "self_rss_mb": round(self.self_rss_mb, 1) if self.self_rss_mb is not None else None,
            "error": self.error,
        }


def _self_rss_mb() -> float | None:
    try:
        if IS_WIN:
            import ctypes

            class PMC(ctypes.Structure):
                _fields_ = [
                    ("cb", ctypes.c_ulong),
                    ("page_faults", ctypes.c_ulong),
                    ("peak_ws", ctypes.c_size_t),
                    ("ws", ctypes.c_size_t),
                    ("peak_pool", ctypes.c_size_t),
                    ("pool", ctypes.c_size_t),
                    ("peak_nonpool", ctypes.c_size_t),
                    ("nonpool", ctypes.c_size_t),
                    ("pagefile", ctypes.c_size_t),
                    ("peak_pagefile", ctypes.c_size_t),
                ]

            pmc = PMC()
            pmc.cb = ctypes.sizeof(PMC)
            k32 = ctypes.WinDLL("kernel32.dll")
            psapi = ctypes.WinDLL("psapi.dll")
            k32.GetCurrentProcess.restype = ctypes.c_void_p
            psapi.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong]
            if psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb):
                return pmc.ws / 1048576.0
        else:
            with open("/proc/self/status", encoding="utf-8") as f:
                for line in f:
                    if line.startswith("VmRSS:"):
                        return int(line.split()[1]) / 1024.0
    except Exception:  # noqa: BLE001
        pass
    return None


class WindowsPdhSys:
    """Direct ctypes PDH performance counters on Windows (zero subprocesses)."""

    PDH_FMT_DOUBLE = 0x00000200

    def __init__(self):
        import ctypes
        self.ctypes = ctypes
        self.pdh = ctypes.WinDLL("pdh.dll")
        self.kernel32 = ctypes.WinDLL("kernel32.dll")
        self.query = None
        self.counters: dict = {}
        self.arrays: dict = {}
        self.gpu_pid: int | None = None
        self.primed = False
        self.info = SysInfo()
        self.info.temp_note = "no sensor"

    def _open(self, gpu_pid: int | None) -> None:
        ctypes = self.ctypes
        self._close()
        query = ctypes.c_void_p()
        if self.pdh.PdhOpenQueryW(None, 0, ctypes.byref(query)) != 0:
            raise OSError("PdhOpenQuery failed")
        self.query = query
        self.gpu_pid = gpu_pid
        singles = {
            "cpu_total": r"\Processor(_Total)\% Processor Time",
            "ram_avail_mb": r"\Memory\Available MBytes",
            "committed_pct": r"\Memory\% Committed Bytes In Use",
            "ferrum_ws": r"\Process(ferrum)\Working Set",
            "ferrum_private": r"\Process(ferrum)\Private Bytes",
            "ferrum_cpu": r"\Process(ferrum)\% Processor Time",
            "ferrum_pid": r"\Process(ferrum)\ID Process",
            "ferrum_elapsed": r"\Process(ferrum)\Elapsed Time",
            "llama_ws": r"\Process(llama)\Working Set",
            "llama_private": r"\Process(llama)\Private Bytes",
            "llama_cpu": r"\Process(llama)\% Processor Time",
            "llama_pid": r"\Process(llama)\ID Process",
            "llama_elapsed": r"\Process(llama)\Elapsed Time",
            "ls_ws": r"\Process(llama-server)\Working Set",
            "ls_private": r"\Process(llama-server)\Private Bytes",
            "ls_cpu": r"\Process(llama-server)\% Processor Time",
            "ls_pid": r"\Process(llama-server)\ID Process",
            "ls_elapsed": r"\Process(llama-server)\Elapsed Time",
            "disk_r": r"\PhysicalDisk(_Total)\Disk Read Bytes/sec",
            "disk_w": r"\PhysicalDisk(_Total)\Disk Write Bytes/sec",
        }
        arrays = {
            "cores": r"\Processor(*)\% Processor Time",
            "vram_ded": r"\GPU Adapter Memory(*)\Dedicated Usage",
            "vram_shared": r"\GPU Adapter Memory(*)\Shared Usage",
            "net": r"\Network Interface(*)\Bytes Total/sec",
            "gpu": (
                rf"\GPU Engine(pid_{gpu_pid}_*)\Utilization Percentage"
                if gpu_pid else r"\GPU Engine(*)\Utilization Percentage"
            ),
        }
        self.counters, self.arrays = {}, {}
        for name, path in singles.items():
            h = ctypes.c_void_p()
            if self.pdh.PdhAddEnglishCounterW(query, path, 0, ctypes.byref(h)) == 0:
                self.counters[name] = h
        for name, path in arrays.items():
            h = ctypes.c_void_p()
            if self.pdh.PdhAddEnglishCounterW(query, path, 0, ctypes.byref(h)) == 0:
                self.arrays[name] = h
        self.pdh.PdhCollectQueryData(query)
        self.primed = False

    def _close(self) -> None:
        if self.query:
            try:
                self.pdh.PdhCloseQuery(self.query)
            except Exception:  # noqa: BLE001
                pass
            self.query = None

    def _value(self, handle) -> float | None:
        ctypes = self.ctypes

        class FmtValue(ctypes.Structure):
            _fields_ = [("status", ctypes.c_ulong), ("value", ctypes.c_double)]

        fv = FmtValue()
        rc = self.pdh.PdhGetFormattedCounterValue(handle, self.PDH_FMT_DOUBLE, None, ctypes.byref(fv))
        if rc != 0 or fv.status != 0:
            return None
        return fv.value

    def _array(self, handle) -> list[tuple[str, float]]:
        ctypes = self.ctypes
        buf_size = ctypes.c_ulong(0)
        count = ctypes.c_ulong(0)
        self.pdh.PdhGetFormattedCounterArrayW(handle, self.PDH_FMT_DOUBLE, ctypes.byref(buf_size), ctypes.byref(count), None)
        if buf_size.value == 0:
            return []
        buf = ctypes.create_string_buffer(buf_size.value)
        rc = self.pdh.PdhGetFormattedCounterArrayW(handle, self.PDH_FMT_DOUBLE, ctypes.byref(buf_size), ctypes.byref(count), buf)
        if rc != 0:
            return []

        class Item(ctypes.Structure):
            _fields_ = [("name", ctypes.c_wchar_p), ("status", ctypes.c_ulong), ("value", ctypes.c_double)]

        items = (Item * count.value).from_buffer(buf)
        return [(it.name or "", it.value) for it in items if it.status == 0]

    def _ram(self, info: SysInfo) -> None:
        ctypes = self.ctypes

        class MemStatus(ctypes.Structure):
            _fields_ = [
                ("length", ctypes.c_ulong),
                ("memory_load", ctypes.c_ulong),
                ("total_phys", ctypes.c_ulonglong),
                ("avail_phys", ctypes.c_ulonglong),
                ("total_page", ctypes.c_ulonglong),
                ("avail_page", ctypes.c_ulonglong),
                ("total_virt", ctypes.c_ulonglong),
                ("avail_virt", ctypes.c_ulonglong),
                ("avail_ext", ctypes.c_ulonglong),
            ]

        ms = MemStatus()
        ms.length = ctypes.sizeof(MemStatus)
        if self.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms)):
            info.ram_total = float(ms.total_phys)
            info.ram_avail = float(ms.avail_phys)
            info.ram_load = float(ms.memory_load)

    def poll(self) -> SysInfo:
        info = self.info
        try:
            if self.query is None:
                self._open(self.gpu_pid)
            self.pdh.PdhCollectQueryData(self.query)
            v = {k: self._value(h) for k, h in self.counters.items()}
            prefix = "ferrum" if v.get("ferrum_pid") else ("llama" if v.get("llama_pid") else ("ls" if v.get("ls_pid") else "ferrum"))
            pid = int(v[f"{prefix}_pid"]) if v.get(f"{prefix}_pid") else None
            if pid != self.gpu_pid:
                self._open(pid)
                self.pdh.PdhCollectQueryData(self.query)
                v = {k: self._value(h) for k, h in self.counters.items()}
                prefix = "ferrum" if v.get("ferrum_pid") else ("llama" if v.get("llama_pid") else ("ls" if v.get("ls_pid") else "ferrum"))
            info.cpu_total = v.get("cpu_total")
            info.committed_pct = v.get("committed_pct")
            info.llama_pid = pid
            info.proc_name = "ferrum" if (pid and prefix == "ferrum") else ("llama" if pid else "")
            info.llama_ws = v.get(f"{prefix}_ws")
            info.llama_private = v.get(f"{prefix}_private")
            ncpu = os.cpu_count() or 1
            raw_lcpu = v.get(f"{prefix}_cpu")
            info.llama_cpu = (raw_lcpu / ncpu) if raw_lcpu is not None else None
            info.llama_elapsed = v.get(f"{prefix}_elapsed")
            info.disk_r = v.get("disk_r")
            info.disk_w = v.get("disk_w")
            self._ram(info)
            if v.get("ram_avail_mb") is not None and info.ram_avail is None:
                info.ram_avail = v["ram_avail_mb"] * 1048576.0
            if "cores" in self.arrays:
                cores = [(n, val) for n, val in self._array(self.arrays["cores"]) if n.isdigit()]
                cores.sort(key=lambda x: int(x[0]))
                info.cores = [val for _, val in cores]
            if "vram_ded" in self.arrays:
                vals = [val for _, val in self._array(self.arrays["vram_ded"])]
                info.vram_ded = max(vals) if vals else None
            if "vram_shared" in self.arrays:
                vals = [val for _, val in self._array(self.arrays["vram_shared"])]
                info.vram_shared = max(vals) if vals else None
            if "gpu" in self.arrays:
                vals = [val for _, val in self._array(self.arrays["gpu"])]
                info.gpu_util = min(100.0, sum(vals)) if vals else 0.0
            else:
                info.gpu_util = None
            if "net" in self.arrays:
                info.net_bps = sum(
                    val for n, val in self._array(self.arrays["net"])
                    if "loopback" not in n.lower() and "isatap" not in n.lower()
                )
            info.self_rss_mb = _self_rss_mb()
            info.error = None
            self.primed = True
        except Exception as e:  # noqa: BLE001
            info.error = f"PDH: {e}"
            self._close()
        return info

    def close(self) -> None:
        self._close()


class PosixProcSys:
    """Zero-subprocess Linux/POSIX hardware collector using /proc and /sys."""

    def __init__(self):
        self.info = SysInfo()
        self.info.temp_note = "no sensor"
        self.prev_cpu: dict[str, list[int]] | None = None
        self.prev_net: int | None = None
        self.prev_disk: tuple[int, int] | None = None
        self.prev_t: float | None = None
        self._proc_scan_t = 0.0
        self._llama_pid: int | None = None
        self._proc_name: str = ""
        self._prev_pid_ticks: tuple[int, float] | None = None
        self._clk_tck = float(os.sysconf("SC_CLK_TCK") if hasattr(os, "sysconf") else 100)

    def _read_cpu(self) -> dict[str, list[int]]:
        rows: dict[str, list[int]] = {}
        with open("/proc/stat", encoding="utf-8") as f:
            for line in f:
                if line.startswith("cpu"):
                    parts = line.split()
                    rows[parts[0]] = [int(x) for x in parts[1:]]
        return rows

    @staticmethod
    def _cpu_pct(prev: list[int] | None, cur: list[int] | None) -> float | None:
        if not prev or not cur or len(prev) < 4 or len(cur) < 4:
            return None
        idle = (cur[3] + (cur[4] if len(cur) > 4 else 0)) - (prev[3] + (prev[4] if len(prev) > 4 else 0))
        total = sum(cur) - sum(prev)
        return 100.0 * (1.0 - idle / total) if total > 0 else None

    def _find_llama_pid(self, now: float) -> int | None:
        if self._llama_pid and os.path.isdir(f"/proc/{self._llama_pid}") and (now - self._proc_scan_t) < 10.0:
            return self._llama_pid
        if (now - self._proc_scan_t) < 10.0 and self._llama_pid is None and self._proc_scan_t > 0:
            return None
        self._proc_scan_t = now
        self._llama_pid = None
        try:
            for name in os.listdir("/proc"):
                if not name.isdigit():
                    continue
                try:
                    with open(f"/proc/{name}/comm", encoding="utf-8", errors="ignore") as f:
                        comm = f.read().strip().lower()
                    if comm in ("ferrum", "llama-server", "llama", "llama-cli"):
                        self._llama_pid = int(name)
                        self._proc_name = "ferrum" if comm == "ferrum" else "llama"
                        return self._llama_pid
                except OSError:
                    continue
        except OSError:
            pass
        return None

    def _poll_llama_proc(self, info: SysInfo, now: float) -> None:
        pid = self._find_llama_pid(now)
        info.llama_pid = pid
        info.proc_name = self._proc_name if pid else ""
        if not pid:
            info.llama_ws = info.llama_private = info.llama_cpu = info.llama_elapsed = None
            self._prev_pid_ticks = None
            return
        try:
            with open(f"/proc/{pid}/status", encoding="utf-8") as f:
                for line in f:
                    if line.startswith("VmRSS:"):
                        info.llama_ws = float(int(line.split()[1]) * 1024)
                    elif line.startswith("VmSize:"):
                        info.llama_private = float(int(line.split()[1]) * 1024)
            with open(f"/proc/{pid}/stat", encoding="utf-8") as f:
                raw = f.read()
            rp = raw.rfind(")")
            fields = raw[rp + 2:].split()
            utime, stime = int(fields[11]), int(fields[12])
            starttime = int(fields[19])
            total_ticks = utime + stime
            if self._prev_pid_ticks is not None:
                prev_ticks, prev_t = self._prev_pid_ticks
                dt = now - prev_t
                if dt > 0.1:
                    ncpu = os.cpu_count() or 1
                    info.llama_cpu = max(0.0, ((total_ticks - prev_ticks) / self._clk_tck) / dt * 100.0 / ncpu)
            self._prev_pid_ticks = (total_ticks, now)
            with open("/proc/uptime", encoding="utf-8") as f:
                uptime = float(f.read().split()[0])
            info.llama_elapsed = max(0.0, uptime - starttime / self._clk_tck)
        except (OSError, ValueError, IndexError):
            pass

    def _poll_drm_and_hwmon(self, info: SysInfo) -> None:
        for base in sorted(glob.glob("/sys/class/drm/card*/device")):
            busy_p = os.path.join(base, "gpu_busy_percent")
            if os.path.isfile(busy_p):
                try:
                    with open(busy_p, encoding="utf-8") as f:
                        info.gpu_util = float(f.read().strip())
                except (OSError, ValueError):
                    pass
            used_p = os.path.join(base, "mem_info_vram_used")
            tot_p = os.path.join(base, "mem_info_vram_total")
            if os.path.isfile(used_p):
                try:
                    with open(used_p, encoding="utf-8") as f:
                        info.vram_ded = float(f.read().strip())
                except (OSError, ValueError):
                    pass
            if os.path.isfile(tot_p):
                try:
                    with open(tot_p, encoding="utf-8") as f:
                        info.vram_total = float(f.read().strip())
                except (OSError, ValueError):
                    pass
            break
        for hm in sorted(glob.glob("/sys/class/hwmon/hwmon*")):
            try:
                with open(os.path.join(hm, "name"), encoding="utf-8") as f:
                    nm = f.read().strip().lower()
                tp = os.path.join(hm, "temp1_input")
                if os.path.isfile(tp):
                    with open(tp, encoding="utf-8") as f:
                        temp_c = float(f.read().strip()) / 1000.0
                    if any(k in nm for k in ("k10temp", "coretemp", "zenpower", "cpu")) and info.cpu_temp is None:
                        info.cpu_temp = temp_c
                        info.temp_note = "hwmon"
                    elif any(k in nm for k in ("amdgpu", "radeon", "nouveau", "gpu")) and info.gpu_temp is None:
                        info.gpu_temp = temp_c
                        info.temp_note = "hwmon"
            except (OSError, ValueError):
                continue

    def poll(self) -> SysInfo:
        info = self.info
        try:
            now = time.monotonic()
            dt = (now - self.prev_t) if (self.prev_t is not None and (now - self.prev_t) > 0.05) else None
            rows = self._read_cpu()
            if self.prev_cpu:
                info.cpu_total = self._cpu_pct(self.prev_cpu.get("cpu"), rows.get("cpu"))
                core_vals = [
                    self._cpu_pct(self.prev_cpu.get(k), rows[k])
                    for k in sorted(rows, key=lambda x: (len(x), x))
                    if k != "cpu"
                ]
                info.cores = [c for c in core_vals if c is not None]
            self.prev_cpu = rows
            mem: dict[str, int] = {}
            with open("/proc/meminfo", encoding="utf-8") as f:
                for line in f:
                    k, _, rest = line.partition(":")
                    parts = rest.split()
                    if parts and parts[0].isdigit():
                        mem[k] = int(parts[0]) * 1024
            info.ram_total = float(mem["MemTotal"]) if "MemTotal" in mem else None
            info.ram_avail = float(mem["MemAvailable"]) if "MemAvailable" in mem else None
            if info.ram_total and info.ram_avail is not None:
                info.ram_load = 100.0 * (1.0 - info.ram_avail / info.ram_total)
            if mem.get("CommitLimit") and mem.get("Committed_AS") is not None:
                info.committed_pct = 100.0 * mem["Committed_AS"] / max(1, mem["CommitLimit"])
            net = 0
            with open("/proc/net/dev", encoding="utf-8") as f:
                for line in f.readlines()[2:]:
                    name, _, rest = line.partition(":")
                    if name.strip() != "lo":
                        p = rest.split()
                        if len(p) >= 9:
                            net += int(p[0]) + int(p[8])
            if self.prev_net is not None and dt:
                info.net_bps = max(0.0, (net - self.prev_net) / dt)
            self.prev_net = net
            if os.path.isfile("/proc/diskstats"):
                r_sec = w_sec = 0
                with open("/proc/diskstats", encoding="utf-8") as f:
                    for line in f:
                        p = line.split()
                        if len(p) < 10:
                            continue
                        dev = p[2]
                        if re.match(r"^(?:sd[a-z]+|nvme\d+n\d+|vd[a-z]+|hd[a-z]+)$", dev):
                            r_sec += int(p[5])
                            w_sec += int(p[9])
                if self.prev_disk is not None and dt:
                    info.disk_r = max(0.0, (r_sec - self.prev_disk[0]) * 512.0 / dt)
                    info.disk_w = max(0.0, (w_sec - self.prev_disk[1]) * 512.0 / dt)
                self.prev_disk = (r_sec, w_sec)
            self.prev_t = now
            self._poll_llama_proc(info, now)
            self._poll_drm_and_hwmon(info)
            info.self_rss_mb = _self_rss_mb()
            info.error = None
        except Exception as e:  # noqa: BLE001
            info.error = f"/proc: {e}"
        return info

    def close(self) -> None:
        pass


def _read_sensors(info: SysInfo, paths: list[str]) -> None:
    for path in paths:
        if not path or not os.path.isfile(path):
            continue
        try:
            if time.time() - os.path.getmtime(path) > 30:
                continue
            with open(path, encoding="utf-8") as f:
                d = json.load(f)
            if not isinstance(d, dict):
                continue
            info.cpu_temp = d.get("cpu_temp", info.cpu_temp)
            info.gpu_temp = d.get("gpu_temp", info.gpu_temp)
            info.gpu_power = d.get("gpu_power_w", info.gpu_power)
            info.gpu_fan = d.get("gpu_fan_rpm", info.gpu_fan)
            if info.cpu_temp is not None or info.gpu_temp is not None:
                info.temp_note = "sensors.json"
            return
        except (OSError, ValueError):
            continue


# ---------- Unified Telemetry Aggregator ----------
class LlamaTelemetry:
    """Combines llama.cpp HTTP /slots·/props·/v1/models, server log tail, and OS hardware counters."""

    def __init__(self, cfg: dict, probe_network: bool = True, live_path: str = ""):
        self.probe_network = probe_network
        self.lock = threading.Lock()
        self.client: LlamaSocketClient | None = None
        self.log = LlamaLogTail("", on_task_release=self._on_task_release)
        self.sys = WindowsPdhSys() if IS_WIN else PosixProcSys()
        self.sysinfo = SysInfo()
        self.interval_s = 1.0
        self.vram_total = 16.0 * 1073741824.0
        self.sensor_paths: list[str] = []
        self.metrics_dir = ""
        self.metrics_enabled = True
        self.log_llm_calls = True
        self._last_comp_ts = 0.0
        self.paused = False
        self.started = time.time()
        self.last_poll_t = 0.0
        self.props_at = 0.0
        self.prev_t: float | None = None
        self.prev_slot: dict | None = None
        self.prev_slots: dict[int, dict] = {}
        self.slots_view: list[dict] = []
        self.task_since: float | None = None
        # server state
        self.online = False
        self.error: str | None = None
        self.api_base = harness.DEFAULT_API
        self.model: str | None = None
        self.model_path: str | None = None
        self.server_engine: str | None = None
        self.models: list[str] = []
        self.ftype: str | None = None
        self.n_ctx: int | None = None
        self.total_slots = 1
        self.busy_slots = 0
        self.n_params: int | None = None
        self.model_size: int | None = None
        self.slot: dict = {}
        self.cur: dict | None = None
        # derived instantaneous & last-completed metrics
        self.tg_inst: float | None = None
        self.pp_inst: float | None = None
        self.tg_show: float | None = None
        self.tg_last: float | None = None
        self.tg_max = 0.0
        self.pp_show: float | None = None
        self.pp_last: float | None = None
        self.pp_max = 0.0
        self._seeded_from_log = False
        self._seen_slot_pp_tasks: dict[int, int] = {}
        self.kv_hit_pct: float | None = None
        self.ctx_used = 0
        self.ctx_pct = 0.0
        # 240-sample multi-series ring buffers
        self.hist_tg: deque[float] = deque(maxlen=HIST_CAP)
        self.hist_pp: deque[float] = deque(maxlen=HIST_CAP)
        self.hist_ctx_pct: deque[float] = deque(maxlen=HIST_CAP)
        self.hist_kv_hit: deque[float] = deque(maxlen=HIST_CAP)
        self.hist_draft_acc: deque[float] = deque(maxlen=HIST_CAP)
        self.hist_gpu: deque[float] = deque(maxlen=HIST_CAP)
        self.hist_vram: deque[float] = deque(maxlen=HIST_CAP)
        self.hist_cpu: deque[float] = deque(maxlen=HIST_CAP)
        self.hist_ram: deque[float] = deque(maxlen=HIST_CAP)
        self.hist_io: deque[float] = deque(maxlen=HIST_CAP)
        self.hist_agent_ctx: deque[int] = deque(maxlen=HIST_CAP)
        self.reconfigure(cfg, live_path=live_path)

    def reconfigure(self, cfg: dict, live_path: str = "") -> None:
        with self.lock:
            dash = cfg.get("dashboard") if isinstance(cfg.get("dashboard"), dict) else {}
            try:
                self.interval_s = max(0.2, min(10.0, float(dash.get("interval_s", 1.0) or 1.0)))
            except (TypeError, ValueError):
                self.interval_s = 1.0
            try:
                vram_gb = float(os.environ.get("LLAMA_DASH_VRAM_GB") or dash.get("vram_gb") or 16.0)
                self.vram_total = max(1.0, vram_gb) * 1073741824.0
            except (TypeError, ValueError):
                self.vram_total = 16.0 * 1073741824.0
            api_base = str(cfg.get("api_base") or harness.DEFAULT_API)
            api_key = harness._resolve_api_key(cfg)
            self.api_base = api_base
            if self.client is not None:
                self.client.close()
            self.client = LlamaSocketClient(api_base, api_key)
            self.props_at = 0.0
            new_log_p = _discover_log_path(cfg)
            if new_log_p != self.log.path:
                self._seeded_from_log = False
            self.log.set_path(new_log_p)
            sensors: list[str] = []
            for p in (
                str(dash.get("sensors_file") or "").strip(),
                os.environ.get("LLAMA_SENSORS_FILE", "").strip(),
                os.path.join(os.path.dirname(live_path), "sensors.json") if live_path else "",
                os.path.join(str(cfg.get("_config_dir") or ""), "sensors.json") if cfg.get("_config_dir") else "",
                os.path.join(HERE, "sensors.json"),
            ):
                if p:
                    norm = os.path.normpath(os.path.expanduser(p))
                    if norm not in sensors:
                        sensors.append(norm)
            self.sensor_paths = sensors
            wr = str(cfg.get("write_root") or os.getcwd())
            sd = os.path.join(wr, os.path.normpath(os.path.expanduser(str(cfg.get("state_dir") or ".qwen-harness"))))
            m_cfg = cfg.get("metrics") if isinstance(cfg.get("metrics"), dict) else {}
            self.metrics_enabled = bool(m_cfg.get("enabled", True))
            self.log_llm_calls = bool(m_cfg.get("log_llm_calls", True))
            self.metrics_dir = harness.resolve_metrics_dir(cfg, sd)

    def _on_task_release(self, snap_rec: dict) -> None:
        if not self.metrics_enabled or not self.log_llm_calls or not self.metrics_dir:
            return
        try:
            os.makedirs(self.metrics_dir, exist_ok=True)
            si = self.sysinfo
            ram_used_gb = round((si.ram_total - (si.ram_avail or 0.0)) / 1073741824.0, 2) if si.ram_total else None
            row = {
                "schema": 1,
                "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "model": self.model or "unknown",
                "model_ftype": self.ftype or "",
                "n_params": self.n_params,
                "model_size_gb": round(float(self.model_size) / 1073741824.0, 2) if self.model_size else None,
                "n_ctx": self.n_ctx,
                "total_slots": self.total_slots,
                "busy_slots": self.busy_slots,
                **snap_rec,
                "kv_hit_pct": self.kv_hit_pct,
                "gpu_util": round(si.gpu_util, 1) if si.gpu_util is not None else None,
                "vram_ded_gb": round(si.vram_ded / 1073741824.0, 2) if si.vram_ded is not None else None,
                "vram_shared_gb": round(si.vram_shared / 1073741824.0, 2) if si.vram_shared is not None else None,
                "cpu_total": round(si.cpu_total, 1) if si.cpu_total is not None else None,
                "llama_ws_gb": round(si.llama_ws / 1073741824.0, 2) if si.llama_ws is not None else None,
                "ram_used_gb": ram_used_gb,
                "gpu_temp": si.gpu_temp,
                "gpu_power_w": si.gpu_power,
            }
            out_p = os.path.join(self.metrics_dir, "llm_calls.jsonl")
            with open(out_p, "a", encoding="utf-8") as f:
                f.write(json.dumps(harness._redact_obj(row), ensure_ascii=False) + "\n")
            now = time.monotonic()
            if (now - self._last_comp_ts) >= 15.0:
                self._last_comp_ts = now
                harness.rebuild_model_comparison(self.metrics_dir)
        except OSError:
            pass

    def reset_history(self) -> None:
        with self.lock:
            for buf in (
                self.hist_tg, self.hist_pp, self.hist_ctx_pct, self.hist_kv_hit,
                self.hist_draft_acc, self.hist_gpu, self.hist_vram, self.hist_cpu,
                self.hist_ram, self.hist_io, self.hist_agent_ctx,
            ):
                buf.clear()
            self.tg_max = 0.0
            self.pp_max = 0.0
            self.tg_last = None
            self.pp_last = None
            self.pp_show = None
            self._seen_slot_pp_tasks.clear()
            self.log.reset_session()
            self.started = time.time()

    def _poll_props(self, now: float) -> None:
        if self.client is None or (now - self.props_at < 30.0 and self.model):
            return
        try:
            props = self.client.get_json("/props", timeout=0.9)
            if isinstance(props, dict):
                self.model = props.get("model_alias") or self.model
                self.model_path = str(props.get("model_path") or "") or self.model_path
                self.server_engine = "ferrum" if props.get("ferrum_backend") else ("llama.cpp" if props else self.server_engine)
                self.ftype = props.get("model_ftype") or self.ftype
                ts = props.get("total_slots")
                if isinstance(ts, int) and ts > 0:
                    self.total_slots = ts
                gen = props.get("default_generation_settings") or {}
                if isinstance(gen.get("n_ctx"), int) and gen["n_ctx"] > 0:
                    self.n_ctx = gen["n_ctx"]
        except Exception:  # noqa: BLE001
            pass
        try:
            models = self.client.get_json("/v1/models", timeout=0.9)
            data_list = (models.get("data") or []) if isinstance(models, dict) else []
            ids = [str(m.get("id")) for m in data_list if isinstance(m, dict) and m.get("id")]
            if ids:
                self.models = ids
                self.model = self.model or ids[0]
            if data_list and isinstance(data_list[0], dict):
                meta = data_list[0].get("meta") or {}
                if isinstance(meta, dict):
                    self.n_params = meta.get("n_params") or self.n_params
                    self.model_size = meta.get("size") or self.model_size
                    if isinstance(meta.get("n_ctx"), int) and meta["n_ctx"] > 0:
                        self.n_ctx = meta["n_ctx"]
            self.props_at = now
        except Exception:  # noqa: BLE001
            pass

    def poll(self, force: bool = False, agent_ctx_tokens: int = 0) -> dict:
        if not self.probe_network and not force:
            return self.snapshot()
        now = time.monotonic()
        with self.lock:
            if self.paused and not force:
                return self._snapshot_locked()
            min_gap = max(0.2, self.interval_s * 0.45)
            if not force and self.last_poll_t > 0 and (now - self.last_poll_t) < min_gap:
                return self._snapshot_locked()
            self.last_poll_t = now
            dt = (now - self.prev_t) if self.prev_t is not None else None

            self.log.poll()
            if self.log.seeded and not self._seeded_from_log:
                self._seeded_from_log = True
                for rec in self.log.recent_tasks:
                    ev_t = rec.get("ev_tps")
                    pp_t = rec.get("pp_tps")
                    if ev_t is not None and float(ev_t) > 0:
                        ev_f = round(float(ev_t), 2)
                        self.hist_tg.append(ev_f)
                        self.tg_last = ev_f
                        self.tg_max = max(self.tg_max, ev_f)
                    if pp_t is not None and float(pp_t) > 0:
                        pp_f = round(float(pp_t), 1)
                        self.hist_pp.append(pp_f)
                        self.pp_last = pp_f
                        self.pp_max = max(self.pp_max, pp_f)
                    if rec.get("draft_pct") is not None:
                        self.hist_draft_acc.append(round(float(rec["draft_pct"]), 1))
                    if rec.get("lcp_keep") is not None:
                        self.hist_kv_hit.append(round(min(100.0, float(rec["lcp_keep"]) * 100.0), 1))
                if self.tg_last is None and self.log.last.get("ev_tps") and float(self.log.last["ev_tps"]) > 0:
                    self.tg_last = round(float(self.log.last["ev_tps"]), 2)
                    self.tg_max = max(self.tg_max, self.tg_last)
                if self.pp_last is None and self.log.last.get("pp_tps") and float(self.log.last["pp_tps"]) > 0:
                    self.pp_last = round(float(self.log.last["pp_tps"]), 1)
                    self.pp_max = max(self.pp_max, self.pp_last)

            self.sysinfo = self.sys.poll()
            _read_sensors(self.sysinfo, self.sensor_paths)
            if self.sysinfo.vram_total and self.sysinfo.vram_total > self.vram_total:
                self.vram_total = float(self.sysinfo.vram_total)
            if self.sysinfo.vram_ded and self.sysinfo.vram_ded > self.vram_total:
                ded_gib = self.sysinfo.vram_ded / 1073741824.0
                for b in _VRAM_BUCKETS_GIB:
                    if b >= ded_gib:
                        self.vram_total = float(b) * 1073741824.0
                        break
            self.sysinfo.vram_total = self.vram_total

            # Query /slots (multi-slot aware)
            raw_slots: list[dict] = []
            if self.client is not None:
                try:
                    slots = self.client.get_json("/slots", timeout=0.9)
                    self.online = True
                    self.error = None
                    if isinstance(slots, list) and slots:
                        raw_slots = [sl for sl in slots if isinstance(sl, dict)]
                        self.total_slots = max(self.total_slots, len(raw_slots))
                        self.busy_slots = sum(1 for sl in raw_slots if sl.get("is_processing"))
                        picked = next((sl for sl in raw_slots if sl.get("is_processing")), raw_slots[0])
                        self.slot = picked
                    else:
                        self.slot = {}
                        self.busy_slots = 0
                    self._poll_props(now)
                except Exception as e:  # noqa: BLE001
                    self.online = False
                    self.error = harness._redact(str(e))
                    self.slot = {}
                    self.busy_slots = 0

            # Compute per-slot views and aggregate concurrent throughput
            new_slots_view: list[dict] = []
            new_prev_slots: dict[int, dict] = {}
            raw_tg_sum = 0.0
            raw_pp_sum = 0.0
            has_tg_delta = False
            has_pp_delta = False
            any_proc = False
            just_finished_pp = 0.0
            synth_done: list[dict] = []
            for idx_sl, sl in enumerate(raw_slots):
                nt_list = sl.get("next_token") or [{}]
                nt = nt_list[0] if (isinstance(nt_list, list) and nt_list and isinstance(nt_list[0], dict)) else {}
                sl_tim = sl.get("timings") if isinstance(sl.get("timings"), dict) else {}
                sid = int(sl.get("id", idx_sl))
                tid_raw = sl.get("id_task")
                tid_int = int(tid_raw) if isinstance(tid_raw, (int, float)) else 0
                pr = int(sl.get("n_prompt_tokens") or 0)
                ca = int(sl.get("n_prompt_tokens_cache") or 0)
                dec = int(nt.get("n_decoded") if nt.get("n_decoded") is not None else (sl.get("n_decoded") or 0))
                raw_sl_ctx = int(sl.get("n_ctx") or 0)
                sl_ctx = raw_sl_ctx if raw_sl_ctx >= 64 else int(self.n_ctx or 0)
                used = pr + dec
                tim_pp = float(sl_tim.get("prompt_per_second") or 0.0) if sl_tim.get("prompt_per_second") is not None else 0.0
                tim_tg = float(sl_tim.get("predicted_per_second") or 0.0) if sl_tim.get("predicted_per_second") is not None else 0.0
                sv_item = {
                    "id": sid,
                    "task": tid_raw,
                    "processing": bool(sl.get("is_processing")),
                    "decoded": dec,
                    "remain": nt.get("n_remain"),
                    "prompt": pr,
                    "processed": int(sl.get("n_prompt_tokens_processed") or 0),
                    "cache": ca,
                    "n_ctx": sl_ctx,
                    "kv_hit_pct": round(min(100.0, ca * 100.0 / pr), 1) if pr > 0 else None,
                    "ctx_pct": round(min(100.0, used * 100.0 / sl_ctx), 1) if sl_ctx > 0 else 0.0,
                    "params": sl.get("params") if isinstance(sl.get("params"), dict) else {},
                    "timings": sl_tim,
                }
                ps = self.prev_slots.get(sid)
                if sv_item["processing"]:
                    any_proc = True
                    if dec > 0:
                        if tim_tg > 0:
                            raw_tg_sum += tim_tg
                            has_tg_delta = True
                        elif (
                            ps and dt and dt > 0.08
                            and ps.get("task") == sv_item["task"]
                            and int(ps.get("decoded") or 0) > 0
                        ):
                            # Pure decode-to-decode poll window (no prefill time mixed into `dt`!).
                            d_dec = sv_item["decoded"] - int(ps.get("decoded") or 0)
                            if d_dec > 0:
                                raw_tg_sum += d_dec / dt
                                has_tg_delta = True
                        elif dec >= 6 and dt and dt >= 0.2:
                            # Prefill->decode transition tick: subtract reported prompt_ms when available
                            # so prefill duration inside `dt` does not create bogus 15..20 t/s dips!
                            p_s = float(sl_tim.get("prompt_ms") or 0.0) / 1000.0
                            eff_dt = max(0.12, dt - min(dt * 0.85, p_s)) if p_s > 0.0 else dt
                            raw_tg_sum += dec / eff_dt
                            has_tg_delta = True
                        if tim_pp > 0 and self._seen_slot_pp_tasks.get(sid) != tid_int:
                            self._seen_slot_pp_tasks[sid] = tid_int
                            just_finished_pp = max(just_finished_pp, tim_pp)
                            self.pp_last = round(tim_pp, 1)
                            self.pp_max = max(self.pp_max, self.pp_last)
                    if dec == 0 or (ps and ps.get("task") == sv_item["task"] and sv_item["processed"] > int(ps.get("processed") or 0)):
                        if tim_pp > 0:
                            raw_pp_sum += tim_pp
                            has_pp_delta = True
                        elif ps and dt and dt > 0.05 and ps.get("task") == sv_item["task"]:
                            d_pp = sv_item["processed"] - int(ps.get("processed") or 0)
                            if d_pp > 0:
                                raw_pp_sum += d_pp / dt
                                has_pp_delta = True
                        elif dt and dt > 0.05 and sv_item["processed"] > ca:
                            raw_pp_sum += (sv_item["processed"] - ca) / dt
                            has_pp_delta = True
                elif not self.log.path and ps and ps.get("processing"):
                    p_ms = float(sl_tim.get("prompt_ms") or 0.0)
                    e_ms = float(sl_tim.get("predicted_ms") or 0.0)
                    p_tok = int(sl_tim.get("prompt_n") or max(0, pr - ca))
                    e_tok = int(sl_tim.get("predicted_n") or dec)
                    s_rec = {
                        "task": ps.get("task") or tid_raw,
                        "pp_tokens": p_tok or None,
                        "pp_tps": round(tim_pp, 1) if tim_pp > 0 else None,
                        "pp_ms": round(p_ms, 1) if p_ms > 0 else None,
                        "ev_tokens": e_tok or None,
                        "ev_tps": round(tim_tg, 1) if tim_tg > 0 else None,
                        "total_ms": round(p_ms + e_ms, 1) if (p_ms + e_ms) > 0 else None,
                        "total_s": round((p_ms + e_ms) / 1000.0, 2) if (p_ms + e_ms) > 0 else None,
                        "total_tokens": (p_tok + e_tok) or None,
                        "ctx_tokens_after": pr + dec,
                        "draft_pct": None,
                    }
                    if tim_tg > 0 or tim_pp > 0:
                        synth_done.append(s_rec)
                        self.log.recent_tasks.append(s_rec)
                        self.log.last.update(
                            task=s_rec["task"], pp_tps=s_rec["pp_tps"], pp_tokens=s_rec["pp_tokens"],
                            pp_ms=s_rec["pp_ms"], ev_tps=s_rec["ev_tps"], ev_tokens=s_rec["ev_tokens"],
                            ev_ms=round(e_ms, 1) if e_ms > 0 else None, total_ms=s_rec["total_ms"],
                            total_tokens=s_rec["total_tokens"],
                        )
                new_slots_view.append(sv_item)
                new_prev_slots[sid] = sv_item
            self.slots_view = new_slots_view
            self.prev_slots = new_prev_slots

            cur: dict | None = None
            if new_slots_view:
                cur = next((x for x in new_slots_view if x["processing"]), new_slots_view[0])
                if cur.get("n_ctx") and int(cur["n_ctx"]) >= 64:
                    self.n_ctx = int(cur["n_ctx"])

            if any_proc and cur:
                if self.task_since is None or (self.prev_slot and self.prev_slot.get("task") != cur["task"]):
                    self.task_since = now
            else:
                self.task_since = None

            dt_clamped = max(0.1, min(3.0, float(dt or 1.0)))
            ema_alpha = 1.0 - math.exp(-dt_clamped / 1.25)
            last_busy_at = float(getattr(self, "_last_busy_at", 0.0) or 0.0)
            tg_seed = getattr(self, "_tg_ema_seed", None)
            if any_proc:
                self._last_busy_at = now
                if has_tg_delta:
                    base_tg = self.tg_inst if self.tg_inst is not None else (
                        tg_seed if (tg_seed is not None and (now - last_busy_at) <= 4.0) else None
                    )
                    self.tg_inst = raw_tg_sum if base_tg is None else (ema_alpha * raw_tg_sum + (1.0 - ema_alpha) * base_tg)
                    self._tg_ema_seed = self.tg_inst
                elif cur and cur["decoded"] == 0:
                    self.tg_inst = None
                if has_pp_delta:
                    self.pp_inst = raw_pp_sum if self.pp_inst is None else (ema_alpha * raw_pp_sum + (1.0 - ema_alpha) * self.pp_inst)
                    self.pp_max = max(self.pp_max, self.pp_inst)
                elif cur and cur["decoded"] > 0:
                    self.pp_inst = None
            else:
                self.tg_inst = None
                self.pp_inst = None
                if (now - last_busy_at) > 4.0:
                    self._tg_ema_seed = None

            self.cur = cur
            self.prev_slot = cur
            self.prev_t = now

            tg_show = self.tg_inst
            if tg_show is None and cur and cur["processing"]:
                tg_show = self.log.live_tg3 or self.log.live_tg
            self.tg_show = tg_show
            if tg_show and tg_show > 0:
                self.tg_last = round(tg_show, 2)
                self.tg_max = max(self.tg_max, tg_show)
            self.pp_show = self.pp_inst
            if self.pp_show and self.pp_show > 0:
                self.pp_last = round(self.pp_show, 1)
                self.pp_max = max(self.pp_max, self.pp_show)

            if cur and cur["prompt"] > 0:
                self.kv_hit_pct = round(min(100.0, cur["cache"] * 100.0 / cur["prompt"]), 1)
            else:
                self.kv_hit_pct = None
            self.ctx_used = ((cur["prompt"] + cur["decoded"]) if cur else 0)
            self.ctx_pct = round(min(100.0, self.ctx_used * 100.0 / self.n_ctx), 1) if (self.n_ctx and self.n_ctx > 0) else 0.0

            # Push ring buffers (draining sub-interval completed tasks so short calls appear on graphs,
            # and holding active `tg_last` across brief <=2.5s inter-step tool executions so the chart
            # does not sawtooth 75 -> 0 -> 75 on every read_file/grep call!)
            done_tasks = list(self.log.new_completed) + synth_done
            self.log.new_completed.clear()
            if done_tasks:
                self._last_busy_at = now
                for rec in done_tasks:
                    ev_t = rec.get("ev_tps")
                    pp_t = rec.get("pp_tps")
                    if ev_t is not None and float(ev_t) > 0:
                        ev_f = round(float(ev_t), 2)
                        self.hist_tg.append(ev_f)
                        self.tg_last = ev_f
                        self._tg_ema_seed = ev_f
                        self.tg_max = max(self.tg_max, ev_f)
                    if pp_t is not None and float(pp_t) > 0:
                        pp_f = round(float(pp_t), 1)
                        self.hist_pp.append(pp_f)
                        self.pp_last = pp_f
                        self.pp_max = max(self.pp_max, pp_f)
            else:
                in_brief_tool_gap = (
                    tg_show is None
                    and self.tg_last is not None
                    and self.tg_last > 0
                    and agent_ctx_tokens > 0
                    and (now - float(getattr(self, "_last_busy_at", 0.0) or 0.0)) <= 2.5
                )
                self.hist_tg.append(
                    round(tg_show, 2) if tg_show is not None else (round(self.tg_last, 2) if in_brief_tool_gap else 0.0)
                )
                if self.pp_show is not None and self.pp_show > 0:
                    self.hist_pp.append(round(float(self.pp_show), 1))
                elif just_finished_pp > 0:
                    self.hist_pp.append(round(just_finished_pp, 1))
                else:
                    self.hist_pp.append(0.0)
            self.hist_ctx_pct.append(self.ctx_pct)
            self.hist_kv_hit.append(self.kv_hit_pct if self.kv_hit_pct is not None else (self.hist_kv_hit[-1] if self.hist_kv_hit else 0.0))
            draft_pct = (self.log.last["draft_acc"] * 100.0) if self.log.last.get("draft_acc") is not None else None
            self.hist_draft_acc.append(round(draft_pct, 1) if draft_pct is not None else 0.0)

            si = self.sysinfo
            self.hist_gpu.append(round(si.gpu_util, 1) if si.gpu_util is not None else 0.0)
            vram_pct = (si.vram_ded * 100.0 / self.vram_total) if (si.vram_ded is not None and self.vram_total > 0) else 0.0
            self.hist_vram.append(round(min(100.0, vram_pct), 1))
            self.hist_cpu.append(round(si.cpu_total, 1) if si.cpu_total is not None else 0.0)
            self.hist_ram.append(round(si.ram_load, 1) if si.ram_load is not None else 0.0)
            io_mb = ((si.disk_r or 0.0) + (si.disk_w or 0.0) + (si.net_bps or 0.0)) / 1048576.0
            self.hist_io.append(round(io_mb, 2))
            self.hist_agent_ctx.append(int(agent_ctx_tokens or self.ctx_used or 0))
            return self._snapshot_locked()

    def _snapshot_locked(self) -> dict:
        accept_avg = (self.log.accept_sum / self.log.accept_n * 100.0) if self.log.accept_n else (
            self.log.last["draft_acc"] * 100.0 if self.log.last.get("draft_acc") is not None else None
        )
        elapsed_s = (time.monotonic() - self.task_since) if self.task_since is not None else None
        return {
            "online": self.online,
            "error": self.error,
            "api_base": self.api_base,
            "model": self.model,
            "model_path": self.model_path,
            "server_engine": self.server_engine,
            "models": list(self.models),
            "ftype": self.ftype,
            "n_ctx": self.n_ctx,
            "total_slots": self.total_slots,
            "busy_slots": self.busy_slots,
            "n_params": self.n_params,
            "model_size": self.model_size,
            "slot": dict(self.cur) if self.cur else {},
            "slots": [dict(x) for x in self.slots_view],
            "elapsed_s": round(elapsed_s, 1) if elapsed_s is not None else None,
            "tg_show": round(self.tg_show, 2) if self.tg_show is not None else None,
            "tg_inst": round(self.tg_inst, 2) if self.tg_inst is not None else None,
            "tg_last": round(self.tg_last, 2) if self.tg_last is not None else None,
            "pp_inst": round(self.pp_inst, 1) if self.pp_inst is not None else None,
            "pp_show": round(self.pp_show, 1) if self.pp_show is not None else None,
            "pp_last": round(self.pp_last, 1) if self.pp_last is not None else None,
            "pp_max": round(self.pp_max, 1),
            "tg_max": round(self.tg_max, 2),
            "kv_hit_pct": self.kv_hit_pct,
            "ctx_used": self.ctx_used,
            "ctx_pct": self.ctx_pct,
            "log_error": self.log.error,
            "live_tg": self.log.live_tg,
            "live_ngen": self.log.live_ngen,
            "last_task": dict(self.log.last),
            "session": {
                "tasks_done": self.log.tasks_done,
                "tokens_done": self.log.tokens_done,
                "accept_avg_pct": round(accept_avg, 1) if accept_avg is not None else None,
                "uptime_s": round(time.time() - self.started, 1),
            },
            "recent_tasks": list(self.log.recent_tasks)[::-1],
            "sys": self.sysinfo.to_dict(),
            "series": {
                "tg": list(self.hist_tg),
                "pp": list(self.hist_pp),
                "ctx_pct": list(self.hist_ctx_pct),
                "kv_hit": list(self.hist_kv_hit),
                "draft_acc": list(self.hist_draft_acc),
                "gpu": list(self.hist_gpu),
                "vram": list(self.hist_vram),
                "cpu": list(self.hist_cpu),
                "ram": list(self.hist_ram),
                "io_mb": list(self.hist_io),
                "agent_ctx": list(self.hist_agent_ctx),
            },
            "stats": {
                "tg": _series_stats(self.hist_tg, positive_only=True),
                "pp": _series_stats(self.hist_pp, positive_only=True),
                "kv_hit": _series_stats(self.hist_kv_hit, positive_only=True),
                "draft_acc": _series_stats(self.hist_draft_acc, positive_only=True),
                "gpu": _series_stats(self.hist_gpu),
                "cpu": _series_stats(self.hist_cpu),
                "ram": _series_stats(self.hist_ram),
            },
            "paused": self.paused,
            "interval_s": self.interval_s,
        }

    def snapshot(self) -> dict:
        with self.lock:
            return self._snapshot_locked()

    def close(self) -> None:
        with self.lock:
            if self.client is not None:
                self.client.close()
            try:
                self.sys.close()
            except Exception:  # noqa: BLE001
                pass


# ---------- Shared Controller ----------
class HarnessController:
    """Thread-safe controller shared by the standalone GUI and unified ANSI TUI."""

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
        self._live_raw = ""
        self._live_age: float | None = None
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
        self.memory_result = ""
        self.evolve_result: dict | None = None
        self._srv_lock = threading.Lock()
        self._srv_action = ""
        self._srv_action_ts = 0.0
        self._srv_target_provider = ""
        self._srv_last_msg = ""
        self._last_known_model_path = ""
        self._managed_proc: subprocess.Popen | None = None
        self._paths_from_cfg()
        self.telemetry = LlamaTelemetry(self.cfg, probe_network=auto_probe, live_path=self.live_path)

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
        self.metrics_dir = harness.resolve_metrics_dir(self.cfg, self.state_dir)
        self.finetune_dir = harness.resolve_finetune_dir(self.cfg, self.state_dir)

    def _tail_live(self) -> None:
        if not os.path.isfile(self.live_path):
            self._live_age = None
            return
        try:
            st = os.stat(self.live_path)
            sz = st.st_size
            self._live_age = max(0.0, time.time() - st.st_mtime)
            if not self._live_initialized:
                self._live_offset = max(0, sz - 32768)
                self._live_initialized = True
                # Seed raw tail for folded stream view
                with open(self.live_path, "rb") as f:
                    f.seek(max(0, sz - 32768))
                    self._live_raw = f.read().decode("utf-8", "replace").replace("\r\n", "\n").replace("\r", "")
                for ev in _parse_live_events(self._live_raw):
                    self._events.append(ev)
                self._live_offset = sz
                return
            if sz < self._live_offset:
                self._live_offset = 0
                self._live_raw = ""
            if sz == self._live_offset:
                return
            with open(self.live_path, "rb") as f:
                f.seek(self._live_offset)
                chunk = f.read(min(65536, sz - self._live_offset))
                self._live_offset = f.tell()
            text = chunk.decode("utf-8", "replace").replace("\r\n", "\n").replace("\r", "")
            self._live_raw = (self._live_raw + text)[-32768:]
            for ev in _parse_live_events(text):
                self._events.append(ev)
        except OSError:
            pass

    def poll_telemetry(self, force: bool = False) -> dict:
        active_h = self._active_harness
        agent_ctx = int((active_h.status.get("context_tokens") or 0)) if (active_h and self.is_running) else 0
        if not agent_ctx and os.path.isfile(self.status_path):
            disk_st = harness._load_json_safe(self.status_path, {})
            if isinstance(disk_st, dict):
                agent_ctx = int(disk_st.get("context_tokens") or 0)
        snap = self.telemetry.poll(force=force, agent_ctx_tokens=agent_ctx)
        if snap.get("online"):
            if snap.get("model_path"):
                self._last_known_model_path = str(snap["model_path"])
            self._probe_cache = {
                "api_base": self.cfg.get("api_base") or harness.DEFAULT_API,
                "healthy": True,
                "model": snap.get("model"),
                "models": snap.get("models") or ([snap["model"]] if snap.get("model") else []),
                "n_ctx": snap.get("n_ctx") or 0,
                "total_slots": snap.get("total_slots") or 1,
                "server_engine": snap.get("server_engine"),
            }
        return snap

    def _effective_provider(self) -> str:
        b_cfg = self.cfg.get("backend") if isinstance(self.cfg.get("backend"), dict) else {}
        return str(b_cfg.get("provider") or "llama.cpp").strip().lower() or "llama.cpp"

    def _parse_local_api_endpoint(self) -> tuple[str, int, bool]:
        b_cfg = self.cfg.get("backend") if isinstance(self.cfg.get("backend"), dict) else {}
        raw = str(b_cfg.get("api_base") or self.cfg.get("api_base") or harness.DEFAULT_API).strip()
        if "://" not in raw:
            raw = "http://" + raw
        pu = urllib.parse.urlparse(raw)
        host = (pu.hostname or "127.0.0.1").strip()
        port = pu.port or (443 if pu.scheme == "https" else 80)
        is_local = host.lower() in ("127.0.0.1", "localhost", "0.0.0.0", "::1", "[::1]")
        return host, int(port), is_local

    @staticmethod
    def _is_allowed_srv_exe(name: str) -> bool:
        base = os.path.basename(str(name or "").replace("\\", "/")).strip().lower()
        return base in {
            "ferrum", "ferrum.exe",
            "llama", "llama.exe",
            "llama-server", "llama-server.exe",
            "llama-cli", "llama-cli.exe",
        }

    @classmethod
    def _win_pid_exe_name(cls, pid: int) -> str:
        try:
            import ctypes
            k32 = ctypes.windll.kernel32
            h = k32.OpenProcess(0x1000, False, int(pid))
            if h:
                try:
                    buf = ctypes.create_unicode_buffer(1024)
                    sz = ctypes.c_ulong(1024)
                    if k32.QueryFullProcessImageNameW(h, 0, buf, ctypes.byref(sz)):
                        return buf.value
                finally:
                    k32.CloseHandle(h)
        except Exception:  # noqa: BLE001
            pass
        try:
            r = subprocess.run(
                ["tasklist", "/FI", f"PID eq {int(pid)}", "/FO", "CSV", "/NH"],
                capture_output=True, text=True, encoding="utf-8", errors="replace",
                timeout=4, creationflags=0x08000000,
            )
            for line in (r.stdout or "").splitlines():
                if line.startswith('"'):
                    return line.split('"', 2)[1]
        except Exception:  # noqa: BLE001
            pass
        return ""

    def _find_local_server_pids(self, port: int) -> list[int]:
        pids: set[int] = set()
        mp = self._managed_proc
        if mp is not None and mp.poll() is None and mp.pid and mp.pid != os.getpid():
            pids.add(int(mp.pid))
        port_s = str(int(port))
        if IS_WIN:
            try:
                r = subprocess.run(
                    ["netstat", "-ano", "-p", "tcp"],
                    capture_output=True, text=True, encoding="utf-8", errors="replace",
                    timeout=4, creationflags=0x08000000,
                )
                for line in (r.stdout or "").splitlines():
                    parts = line.split()
                    if len(parts) < 5 or parts[0].upper() != "TCP" or parts[3].upper() != "LISTENING":
                        continue
                    local = parts[1]
                    if ":" not in local or local.rsplit(":", 1)[1] != port_s:
                        continue
                    if not parts[4].isdigit():
                        continue
                    pid = int(parts[4])
                    if pid <= 4 or pid == os.getpid():
                        continue
                    if self._is_allowed_srv_exe(self._win_pid_exe_name(pid)):
                        pids.add(pid)
            except Exception:  # noqa: BLE001
                pass
        else:
            inodes: set[str] = set()
            port_hex = f"{int(port):04X}"
            for tcp_file in ("/proc/net/tcp", "/proc/net/tcp6"):
                if not os.path.isfile(tcp_file):
                    continue
                try:
                    with open(tcp_file, encoding="utf-8", errors="ignore") as f:
                        next(f, None)
                        for line in f:
                            parts = line.split()
                            if len(parts) >= 10 and parts[3] == "0A" and ":" in parts[1]:
                                if parts[1].rsplit(":", 1)[1].upper() == port_hex:
                                    inodes.add(f"socket:[{parts[9]}]")
                except OSError:
                    continue
            if inodes and os.path.isdir("/proc"):
                for name in os.listdir("/proc"):
                    if not name.isdigit():
                        continue
                    pid = int(name)
                    if pid <= 1 or pid == os.getpid():
                        continue
                    try:
                        with open(f"/proc/{pid}/comm", encoding="utf-8", errors="ignore") as f:
                            comm = f.read().strip()
                        if not self._is_allowed_srv_exe(comm):
                            continue
                        fd_dir = f"/proc/{pid}/fd"
                        for fd in os.listdir(fd_dir):
                            try:
                                if os.readlink(os.path.join(fd_dir, fd)) in inodes:
                                    pids.add(pid)
                                    break
                            except OSError:
                                continue
                    except OSError:
                        continue
            elif not os.path.isdir("/proc"):
                try:
                    r = subprocess.run(
                        ["lsof", "-nP", f"-iTCP:{port_s}", "-sTCP:LISTEN", "-t"],
                        capture_output=True, text=True, timeout=4,
                    )
                    for ln in (r.stdout or "").splitlines():
                        if ln.strip().isdigit():
                            pid = int(ln.strip())
                            if pid <= 1 or pid == os.getpid():
                                continue
                            pr = subprocess.run(
                                ["ps", "-p", str(pid), "-o", "comm="],
                                capture_output=True, text=True, timeout=4,
                            )
                            if self._is_allowed_srv_exe(pr.stdout.strip()):
                                pids.add(pid)
                except Exception:  # noqa: BLE001
                    pass
        return sorted(pids)

    def _stop_server_sync(self) -> tuple[bool, str]:
        b_cfg = self.cfg.get("backend") if isinstance(self.cfg.get("backend"), dict) else {}
        stop_cmd = str(b_cfg.get("stop_cmd") or "").strip()
        host, port, is_local = self._parse_local_api_endpoint()
        env = dict(os.environ)
        env["QWEN_BACKEND_PROVIDER"] = self._effective_provider()
        if stop_cmd:
            try:
                r = subprocess.run(
                    stop_cmd, shell=True, env=env, capture_output=True, text=True,
                    encoding="utf-8", errors="replace", timeout=30,
                    creationflags=(0x08000000 if IS_WIN else 0),
                )
                if r.returncode != 0:
                    err = (r.stderr or r.stdout or f"rc={r.returncode}").strip()[:160]
                    return False, f"stop_cmd 실패: {err}"
            except Exception as e:  # noqa: BLE001
                return False, f"stop_cmd 오류: {harness._redact(str(e))}"
        elif not is_local:
            return False, f"원격 서버({host}:{port})는 backend.stop_cmd 설정이 필요합니다"
        else:
            pids = self._find_local_server_pids(port)
            if not pids:
                with self.telemetry.lock:
                    self.telemetry.online = False
                    self.telemetry.slot = {}
                    self.telemetry.busy_slots = 0
                self._probe_cache["healthy"] = False
                return True, "이미 꺼져 있음 (OFF)"
            for pid in pids:
                if IS_WIN:
                    subprocess.run(
                        ["taskkill", "/PID", str(pid), "/T", "/F"],
                        capture_output=True, creationflags=0x08000000, timeout=10,
                    )
                else:
                    try:
                        os.kill(pid, signal.SIGTERM)
                    except OSError:
                        pass
            if not IS_WIN:
                deadline_sig = time.monotonic() + 3.0
                while time.monotonic() < deadline_sig and self._find_local_server_pids(port):
                    time.sleep(0.2)
                for pid in self._find_local_server_pids(port):
                    try:
                        os.kill(pid, signal.SIGKILL)
                    except OSError:
                        pass
        deadline = time.monotonic() + 10.0
        api_key = harness._resolve_api_key(self.cfg)
        while time.monotonic() < deadline:
            still = self._find_local_server_pids(port) if (is_local and not stop_cmd) else []
            if not still:
                info = harness.probe_llama_server(
                    self.cfg.get("api_base") or harness.DEFAULT_API, api_key, timeout=0.6,
                    backend_cfg=self.cfg.get("backend"),
                )
                if not info.get("healthy"):
                    break
            time.sleep(0.35)
        self._managed_proc = None
        with self.telemetry.lock:
            self.telemetry.online = False
            self.telemetry.slot = {}
            self.telemetry.busy_slots = 0
            self.telemetry.props_at = 0.0
        self._probe_cache["healthy"] = False
        return True, "서버 종료됨 (OFF)"

    def _start_server_sync(self, provider: str) -> tuple[bool, str]:
        prov = str(provider or self._effective_provider()).strip().lower() or "llama.cpp"
        b_cfg = self.cfg.get("backend") if isinstance(self.cfg.get("backend"), dict) else {}
        start_cmd = str(b_cfg.get("start_cmd") or "").strip()
        host, port, is_local = self._parse_local_api_endpoint()
        env = dict(os.environ)
        env["QWEN_BACKEND_PROVIDER"] = prov
        if start_cmd:
            try:
                subprocess.Popen(
                    start_cmd, shell=True, env=env,
                    stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                    creationflags=(0x08000000 if IS_WIN else 0),
                    start_new_session=(not IS_WIN),
                )
            except Exception as e:  # noqa: BLE001
                return False, f"start_cmd 오류: {harness._redact(str(e))}"
        else:
            if not is_local:
                return False, f"원격 서버({host}:{port})는 backend.start_cmd 설정이 필요합니다"
            model_path = os.path.expanduser(str(b_cfg.get("model_path") or self._last_known_model_path or "").strip())
            if not model_path or not os.path.isfile(model_path):
                return False, "모델 경로 미설정 — [4] Settings에서 backend.model_path 또는 backend.start_cmd 설정"
            bin_path = harness.find_ferrum_binary(self.cfg) if prov == "ferrum" else harness.find_llama_server_binary(self.cfg)
            if not bin_path:
                return False, f"{prov} 실행 파일을 찾을 수 없습니다"
            ctx_cfg = int(((self.cfg.get("context") or {}).get("n_ctx") or 0))
            n_ctx = ctx_cfg if ctx_cfg > 0 else (self.telemetry.n_ctx or 65536)
            api_key = harness._resolve_api_key(self.cfg)
            bind_host = "127.0.0.1" if host in ("localhost", "127.0.0.1") else host
            args = [
                bin_path, "serve", "-m", model_path,
                "--host", bind_host, "--port", str(port),
                "-c", str(n_ctx), "-np", "2", "-kvu",
                "-ctk", "q8_0", "-ctv", "q8_0",
            ]
            if api_key:
                args.extend(["--api-key", api_key])
            draft_path = os.path.expanduser(str(b_cfg.get("draft_model_path") or "").strip())
            spec_mode = str(b_cfg.get("spec_type") or "auto").strip().lower()
            is_muse_gguf = harness.is_muse_glimmer_model(model_path)
            if prov == "ferrum":
                fb = str(b_cfg.get("ferrum_backend") or "auto").strip().lower()
                if fb not in ("auto", "cuda", "rocm", "vulkan", "cpu"):
                    fb = "auto"
                vram_res = "384" if IS_WIN else "128"
                args.extend(["--backend", fb, "--vram-reserve-mb", vram_res])
                if spec_mode == "ngram":
                    args.extend(["--spec-type", "ngram", "--spec-draft-n-max", "4"])
                elif spec_mode in ("draft-dflash", "draft-dflash2"):
                    args.extend(["--spec-type", spec_mode, "--spec-draft-n-max", "4"])
                elif spec_mode == "draft-mtp" or (spec_mode == "auto" and not is_muse_gguf):
                    args.extend(["--spec-type", "draft-mtp", "--spec-draft-n-max", "2"])
            else:
                args.extend(["-ngl", "99", "-fa", "on", "--jinja"])
                if draft_path and os.path.isfile(draft_path) and spec_mode != "none":
                    eff_spec = spec_mode
                    if eff_spec == "auto":
                        dlow = f"{model_path} {draft_path}".lower()
                        eff_spec = "draft-dflash2" if ("1.5" in dlow or "dflash2" in dlow or "dflash-2" in dlow) else (
                            "draft-dflash" if ("glimmer" in dlow or "dflash" in dlow) else ""
                        )
                    args.extend(["--spec-draft-model", draft_path, "--spec-draft-n-max", "12", "--spec-draft-ngl", "99"])
                    if eff_spec and eff_spec != "auto":
                        args.extend(["--spec-type", eff_spec])
            extra = b_cfg.get("extra_args")
            if isinstance(extra, list):
                args.extend(str(x) for x in extra if x is not None)
            dash_cfg = self.cfg.get("dashboard") if isinstance(self.cfg.get("dashboard"), dict) else {}
            log_p = os.path.normpath(os.path.expanduser(str(dash_cfg.get("log_file") or os.path.join(self.state_dir, "server.err.log"))))
            try:
                os.makedirs(os.path.dirname(log_p), exist_ok=True)
                err_f = open(log_p, "ab")
            except OSError:
                err_f = subprocess.DEVNULL
            try:
                self._managed_proc = subprocess.Popen(
                    args, env=env,
                    stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=err_f,
                    creationflags=((0x08000000 | 0x00000200) if IS_WIN else 0),
                    start_new_session=(not IS_WIN),
                )
            except Exception as e:  # noqa: BLE001
                if err_f is not subprocess.DEVNULL:
                    err_f.close()
                return False, f"서버 실행 실패: {harness._redact(str(e))}"
            if err_f is not subprocess.DEVNULL:
                err_f.close()
        api_key = harness._resolve_api_key(self.cfg)
        deadline = time.monotonic() + 180.0
        while time.monotonic() < deadline:
            mp = self._managed_proc
            if mp is not None and mp.poll() is not None:
                return False, f"{prov} 조기 종료 (rc={mp.returncode})"
            info = harness.probe_llama_server(
                self.cfg.get("api_base") or harness.DEFAULT_API, api_key, timeout=1.0,
                backend_cfg=self.cfg.get("backend"),
            )
            if info.get("healthy"):
                with self.telemetry.lock:
                    self.telemetry.props_at = 0.0
                self.poll_telemetry(force=True)
                return True, f"서버 켜짐: {prov}"
            time.sleep(1.0)
        return False, f"{prov} 시작 시간 초과 (180s)"

    def _spawn_srv_worker(self, action: str, target_provider: str, fn) -> dict:
        with self._srv_lock:
            if self._srv_action:
                return {"ok": False, "action": self._srv_action, "error": f"이미 {self._srv_action} 진행 중…"}
            self._srv_action = action
            self._srv_action_ts = time.monotonic()
            self._srv_target_provider = target_provider
            self._srv_last_msg = f"{action} ({target_provider})…"
        self._events.append({"kind": "sys", "label": "server", "body": self._srv_last_msg})

        def _run():
            ok, msg = False, "error"
            try:
                ok, msg = fn()
            except Exception as e:  # noqa: BLE001
                ok, msg = False, harness._redact(str(e))
            finally:
                with self._srv_lock:
                    self._srv_action = ""
                    self._srv_action_ts = 0.0
                    self._srv_last_msg = msg
                self._events.append({"kind": "sys", "label": "server" if ok else "server-err", "body": msg})

        threading.Thread(target=_run, daemon=True).start()
        return {"ok": True, "action": action, "target": target_provider, "message": self._srv_last_msg}

    def server_power_status(self) -> dict:
        with self._srv_lock:
            elapsed = (time.monotonic() - self._srv_action_ts) if self._srv_action else 0.0
            return {
                "action": self._srv_action,
                "elapsed_s": round(elapsed, 1),
                "provider": self._effective_provider(),
                "target": self._srv_target_provider,
                "server_engine": self.telemetry.server_engine,
                "last_msg": self._srv_last_msg,
            }

    def start_backend_server(self) -> dict:
        prov = self._effective_provider()
        return self._spawn_srv_worker("starting", prov, lambda: self._start_server_sync(prov))

    def stop_backend_server(self, force: bool = False) -> dict:
        _, ext_running = self._read_disk_status()
        if not force and (self.is_running or ext_running or self.telemetry.busy_slots > 0):
            return {
                "ok": False, "busy": True,
                "error": "작업 실행 중 — 취소(x) 후 끄거나 Shift+O로 강제 종료",
            }
        return self._spawn_srv_worker("stopping", self._effective_provider(), self._stop_server_sync)

    def toggle_backend_server(self, force: bool = False) -> dict:
        with self._srv_lock:
            if self._srv_action:
                return {"ok": False, "error": f"이미 {self._srv_action} 진행 중…"}
        online = bool(self.telemetry.online or self._probe_cache.get("healthy"))
        if online:
            return self.stop_backend_server(force=force)
        return self.start_backend_server()

    def switch_backend_provider(self, target: str | None = None, restart_if_online: bool = True, force: bool = False) -> dict:
        with self._srv_lock:
            if self._srv_action:
                return {"ok": False, "error": f"이미 {self._srv_action} 진행 중…"}
        cur = self.telemetry.server_engine or self._effective_provider()
        next_prov = str(target).strip().lower() if target else ("llama.cpp" if cur == "ferrum" else "ferrum")
        if next_prov not in ("ferrum", "llama.cpp"):
            return {"ok": False, "error": f"지원하지 않는 엔진: {next_prov}"}
        online = bool(self.telemetry.online or self._probe_cache.get("healthy"))
        if online and restart_if_online:
            _, ext_running = self._read_disk_status()
            if not force and (self.is_running or ext_running or self.telemetry.busy_slots > 0):
                return {"ok": False, "busy": True, "error": "작업 실행 중 — 완료 후 전환하세요"}
        self.save_settings({"backend.provider": next_prov})
        if online and restart_if_online:
            def _do_switch():
                ok, msg = self._stop_server_sync()
                if not ok:
                    return False, msg
                return self._start_server_sync(next_prov)
            return self._spawn_srv_worker("switching", next_prov, _do_switch)
        msg = f"엔진 설정됨: {next_prov} (o로 켜기)"
        with self._srv_lock:
            self._srv_last_msg = msg
        return {"ok": True, "action": "", "target": next_prov, "message": msg}

    def reset_telemetry(self) -> dict:
        self.telemetry.reset_history()
        self._events.append({"kind": "sys", "label": "telemetry", "body": "graphs and session counters reset"})
        return {"reset": True}

    def set_paused(self, paused: bool | None = None) -> dict:
        with self.telemetry.lock:
            self.telemetry.paused = (not self.telemetry.paused) if paused is None else bool(paused)
            val = self.telemetry.paused
        return {"paused": val}

    def set_interval(self, interval_s: float) -> dict:
        with self.telemetry.lock:
            self.telemetry.interval_s = max(0.2, min(10.0, float(interval_s)))
            val = self.telemetry.interval_s
        return {"interval_s": round(val, 2)}

    def refresh_probe(self, force: bool = False) -> dict:
        if not self.auto_probe and not force:
            return dict(self._probe_cache)
        now = time.monotonic()
        if not force and (now - self._last_probe_ts) < 5.0:
            return dict(self._probe_cache)
        self._last_probe_ts = now
        if force:
            snap = self.poll_telemetry(force=True)
            if snap.get("online"):
                return dict(self._probe_cache)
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
                arms.append({
                    "context": ctx, "tactic": tactic,
                    "n": int(rec.get("n") or 0),
                    "q": round(float(rec.get("q") or 0.0), 3),
                })
        arms.sort(key=lambda a: (-a["n"], -a["q"]))
        episodes: list[dict] = []
        reward_series: list[float] = []
        pass_n = 0
        q_sum = 0.0
        q_cnt = 0
        if isinstance(epi, list):
            for e in epi[-48:]:
                if not isinstance(e, dict):
                    continue
                rv = float(e.get("reward", e.get("q_value", 0.0)) or 0.0)
                qv = float(e.get("q_value", e.get("reward", 0.0)) or 0.0)
                reward_series.append(round(rv, 3))
                if str(e.get("outcome") or e.get("phase") or "") == "completed" or rv > 0:
                    pass_n += 1
                q_sum += qv
                q_cnt += 1
            for e in epi[-10:]:
                if isinstance(e, dict):
                    episodes.append({
                        "task": str(e.get("task") or "")[:90],
                        "ctx": str(e.get("context") or e.get("context_key") or ""),
                        "tactic": str(e.get("tactic") or e.get("arm") or ""),
                        "q": round(float(e.get("q_value", e.get("reward", 0.0)) or 0.0), 3),
                        "reward": round(float(e.get("reward") or 0.0), 3),
                        "outcome": str(e.get("outcome") or e.get("phase") or ""),
                    })
        episodes.reverse()
        rules: list[dict] = []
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
            "reward_series": reward_series,
            "pass_rate": round(pass_n * 100.0 / q_cnt, 1) if q_cnt > 0 else 0.0,
            "avg_q": round(q_sum / q_cnt, 3) if q_cnt > 0 else 0.0,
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

    @staticmethod
    def _compute_tool_breakdown(stats: dict, recent_tools: list) -> list[dict]:
        tc_map = stats.get("tool_counts")
        counts: dict[str, list[int]] = {}
        if isinstance(tc_map, dict) and tc_map:
            for k, v in tc_map.items():
                if isinstance(v, dict):
                    counts[str(k)] = [int(v.get("calls") or 0), int(v.get("err") or 0)]
        else:
            for item in (recent_tools or []):
                if isinstance(item, dict) and item.get("tool"):
                    nm = str(item["tool"])
                    rec = counts.setdefault(nm, [0, 0])
                    rec[0] += 1
                    if not item.get("ok", True):
                        rec[1] += 1
        rows = []
        for tool, (c, e) in counts.items():
            if c <= 0:
                continue
            rows.append({
                "tool": tool, "calls": c, "err": e,
                "ok_pct": round((c - e) * 100.0 / c, 1),
            })
        rows.sort(key=lambda r: (-r["calls"], -r["err"], r["tool"]))
        return rows[:14]

    @staticmethod
    def _compute_efficiency(stats: dict, tel_snap: dict) -> dict:
        tc = int(stats.get("tool_calls") or 0)
        ok1 = int(stats.get("first_try_ok") or 0)
        mux = int(stats.get("ssh_mux_calls") or 0)
        one = int(stats.get("ssh_oneshot_calls") or 0)
        web_req = int(stats.get("web_requests") or 0)
        cdp = int(stats.get("web_cdp_launches") or 0)
        return {
            "first_try_rate": round(ok1 * 100.0 / tc, 1) if tc > 0 else 0.0,
            "ssh_mux_hit_pct": round(mux * 100.0 / (mux + one), 1) if (mux + one) > 0 else 0.0,
            "web_light_pct": round(max(0, web_req - cdp) * 100.0 / web_req, 1) if web_req > 0 else 0.0,
            "kv_cache_hit_pct": tel_snap.get("kv_hit_pct"),
            "mtp_accept_pct": (tel_snap.get("session") or {}).get("accept_avg_pct"),
            "mask_saved_kb": round(int(stats.get("mask_saved_chars") or 0) / 1024.0, 1),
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
            self.telemetry.reconfigure(self.cfg, live_path=self.live_path)
            self._last_probe_ts = 0.0
            self._events.append({"kind": "sys", "label": "settings", "body": f"saved {len(validated)} field(s) to {os.path.basename(target_path)}"})
            return {"saved": True, "path": target_path, "updated": list(validated.keys())}

    def reload_config(self) -> dict:
        with self._lock:
            self.cfg = harness.load_config(config_path=self.cfg_path)
            self._paths_from_cfg()
            self.telemetry.reconfigure(self.cfg, live_path=self.live_path)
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
                rt = str(run_cfg.get("harness_runtime") or "auto").strip().lower()
                can_rust = (
                    not keep_context
                    and rt in ("auto", "rust")
                    and hasattr(harness, "run_rust_agent")
                    and bool(harness.find_ferrum_binary(run_cfg))
                    and not hasattr(harness.run_agent, "assert_called")
                )
                if can_rust:
                    ans, summary = harness.run_rust_agent(
                        text, cfg=run_cfg, think=think or None,
                        task_id=tid, title=text[:60],
                        task_tier=None if (not tier or tier == "auto") else tier,
                        adversarial=True if adversarial else None,
                        cancel_event=cancel_ev,
                    )
                else:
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
            out = harness._redact(h.memory_search(query, limit=limit))
            self.memory_result = out
            return out
        finally:
            h.close()

    def rebuild_benchmark(self) -> dict:
        comp = harness.rebuild_model_comparison(self.metrics_dir)
        self._events.append({"kind": "sys", "label": "benchmark", "body": f"models={len(comp.get('models') or [])} runs={comp.get('agent_runs_count',0)} llm_calls={comp.get('llm_calls_count',0)}"})
        return comp

    def _load_finetune_summary(self) -> dict:
        try:
            return harness.dataset_summary(self.finetune_dir)
        except Exception:  # noqa: BLE001
            return {"dir": self.finetune_dir, "sft_total": 0, "sft_gold": 0, "sft_silver": 0, "sft_rejected": 0, "dpo_pairs": 0, "grpo_prompts": 0}

    def export_dataset(self, out_dir: str = "", fmt: str = "all", min_reward: float = 0.35,
                       only_gold: bool = False) -> dict:
        target = os.path.abspath(os.path.expanduser(out_dir)) if out_dir else os.path.join(self.finetune_dir, "export")
        manifest = harness.export_finetune_dataset(
            self.finetune_dir, target, fmt=fmt, min_reward=min_reward,
            only_completed=True, only_gold=bool(only_gold),
        )
        self._events.append({"kind": "sys", "label": "dataset", "body": f"exported {manifest.get('counts')} -> {target}"})
        return manifest

    def _load_benchmark(self) -> dict:
        comp_path = os.path.join(self.metrics_dir, "model_comparison.json")
        data = harness._load_json_safe(comp_path, {})
        if not isinstance(data, dict) or not data.get("models"):
            ar_p = os.path.join(self.metrics_dir, "agent_runs.jsonl")
            lc_p = os.path.join(self.metrics_dir, "llm_calls.jsonl")
            if os.path.isfile(ar_p) or os.path.isfile(lc_p):
                data = harness.rebuild_model_comparison(self.metrics_dir)
            else:
                data = {"metrics_dir": self.metrics_dir, "agent_runs_count": 0, "llm_calls_count": 0, "models": [], "matched_tasks": []}
        return data

    def get_state(self, probe: bool = True) -> dict:
        with self._lock:
            self._tail_live()
            tel_snap = self.poll_telemetry(force=False) if probe else self.telemetry.snapshot()
            server = dict(self._probe_cache)
            if not tel_snap.get("online") and probe and self.auto_probe:
                server = self.refresh_probe(force=False)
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
            recent_tools = list(st.get("recent_tools") or [])
            eff = self._compute_efficiency(stats, tel_snap)
            stats["first_try_rate"] = eff["first_try_rate"]
            tool_breakdown = self._compute_tool_breakdown(stats, recent_tools)
            return {
                "version": harness.VERSION,
                "workspace": self.cfg.get("write_root") or "",
                "config_path": self.cfg_path or "(built-in defaults)",
                "running": self.is_running,
                "external_running": ext_running,
                "external_task": disk_st.get("task_id") if ext_running else None,
                "conv_turns": sum(1 for m in self._conv_messages if m.get("role") == "user"),
                "server": server,
                "server_ctl": self.server_power_status(),
                "telemetry": tel_snap,
                "paused": tel_snap.get("paused", False),
                "interval_s": tel_snap.get("interval_s", 1.0),
                "rss_mb": (tel_snap.get("sys") or {}).get("self_rss_mb") or _self_rss_mb(),
                "status": st,
                "todos": todos,
                "scratch": scratch,
                "stats": stats,
                "efficiency": eff,
                "tool_breakdown": tool_breakdown,
                "events": list(self._events)[-80:],
                "live_age": self._live_age,
                "learning": self._load_learning(),
                "benchmark": self._load_benchmark(),
                "finetune": self._load_finetune_summary(),
                "last_answer": self.last_answer,
                "last_error": self.last_error,
                "doctor_text": self.doctor_text,
                "memory_result": self.memory_result,
                "evolve_result": self.evolve_result,
                "settings": self.settings_view(),
                "secret_status": self.secret_status(),
            }

    def close(self) -> None:
        self.cancel_task()
        self.telemetry.close()


# ---------- Embedded Dark-Mode SVG-Chart SPA (Zero External Assets) ----------
_GUI_HTML = r'''<!doctype html>
<html lang="ko">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>qwen-llama-harness · llama-dash</title>
<style>
:root{--bg:#0d1117;--panel:#161b22;--panel2:#1f2630;--line:#30363d;--fg:#e6edf3;--mut:#8b949e;--acc:#58a6ff;--ok:#3fb950;--warn:#d29922;--err:#f85149;--pur:#bc8cff;--cyan:#39c5cf}
*{box-sizing:border-box;margin:0;padding:0}
body{background:var(--bg);color:var(--fg);font:12.5px/1.42 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif;height:100vh;display:flex;flex-direction:column;overflow:hidden}
header{display:flex;align-items:center;gap:8px;padding:8px 14px;background:var(--panel);border-bottom:1px solid var(--line);flex-shrink:0;flex-wrap:wrap}
.brand{font-weight:700;font-size:14.5px;letter-spacing:-.2px}.brand span{color:var(--acc)}
.pill{padding:2px 8px;border-radius:999px;font-size:11px;border:1px solid var(--line);color:var(--mut);background:var(--panel2);white-space:nowrap}
.pill.ok{color:var(--ok);border-color:#238636}.pill.warn{color:var(--warn);border-color:#9e6a03}.pill.err{color:var(--err);border-color:#da3633}
nav{display:flex;gap:3px;margin-left:auto}
nav button{background:transparent;border:1px solid transparent;color:var(--mut);padding:5px 10px;border-radius:6px;cursor:pointer;font-weight:600;font-size:12px}
nav button.active{background:var(--panel2);color:var(--fg);border-color:var(--line)}
nav button:hover{color:var(--fg)}
.hdr-ctl{display:flex;gap:4px;align-items:center}
.hdr-ctl button,.hdr-ctl select{background:var(--panel2);border:1px solid var(--line);color:var(--fg);padding:3px 7px;border-radius:5px;font-size:11px;cursor:pointer}
main{flex:1;overflow:hidden;position:relative}
.tab{display:none;height:100%;overflow:auto;padding:12px 14px}.tab.active{display:flex;flex-direction:column;gap:10px}
.grid2{display:grid;grid-template-columns:1.25fr 1fr;gap:10px;min-height:0}
.grid2.eq{grid-template-columns:1fr 1fr}
.grid2.grow{flex:1}
.card{background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:10px 12px;display:flex;flex-direction:column;gap:6px;min-height:0}
.card h3{font-size:11px;text-transform:uppercase;letter-spacing:.6px;color:var(--mut);display:flex;justify-content:space-between;align-items:center;gap:8px}
textarea,input[type=text],input[type=number],select{background:var(--bg);border:1px solid var(--line);color:var(--fg);border-radius:6px;padding:5px 8px;font:inherit;outline:none}
textarea:focus,input:focus,select:focus{border-color:var(--acc)}
textarea{resize:vertical;min-height:60px;width:100%}
.row{display:flex;gap:8px;align-items:center;flex-wrap:wrap}
.btn{background:var(--panel2);border:1px solid var(--line);color:var(--fg);padding:5px 11px;border-radius:6px;cursor:pointer;font-weight:600;font-size:11.5px}
.btn:hover{border-color:var(--mut)}.btn.pri{background:#1f6feb;border-color:#388bfd}.btn.pri:hover{background:#388bfd}.btn.dng{background:#da363322;border-color:#da3633;color:var(--err)}
.btn:disabled{opacity:.45;cursor:not-allowed}
.stream{flex:1;overflow:auto;display:flex;flex-direction:column;gap:5px;padding-right:4px;max-height:360px}
.stream.full{max-height:none}
.ev{background:var(--bg);border:1px solid var(--line);border-left:3px solid var(--mut);border-radius:4px;padding:5px 8px;font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;font-size:11px;white-space:pre-wrap;word-break:break-word}
.ev.think{border-left-color:var(--pur)}.ev.cmd{border-left-color:var(--acc)}.ev.result{border-left-color:var(--ok)}.ev.err{border-left-color:var(--err)}.ev.say{border-left-color:#e3b341}.ev.peer{border-left-color:var(--cyan)}.ev.sys{border-left-color:var(--warn)}
.ev-h{color:var(--mut);font-size:10px;margin-bottom:2px}
.todo{display:flex;gap:6px;align-items:flex-start;font-size:11.5px}.todo.done{color:var(--mut);text-decoration:line-through}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(138px,1fr));gap:8px}
.kpi{background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:8px 10px}
.kpi .k{font-size:10.5px;color:var(--mut);text-transform:uppercase;letter-spacing:.35px}.kpi .v{font-size:18px;font-weight:700;margin-top:2px;font-variant-numeric:tabular-nums}.kpi .s{font-size:10.5px;color:var(--mut)}
.bar{height:7px;background:var(--bg);border:1px solid var(--line);border-radius:4px;overflow:hidden}.bar>i{display:block;height:100%;background:var(--acc)}
.cores{display:grid;grid-template-columns:repeat(auto-fill,minmax(44px,1fr));gap:4px}
.core{background:var(--bg);border:1px solid var(--line);border-radius:4px;padding:2px 4px;font-size:9.5px;color:var(--mut);font-variant-numeric:tabular-nums}
.core .cb{height:4px;background:var(--panel2);border-radius:2px;overflow:hidden;margin-top:2px}.core .cb i{display:block;height:100%;background:var(--ok)}
.chart-box{width:100%;min-height:92px;position:relative}
.chart-box svg{width:100%;height:100%;display:block}
.kv-grid{display:grid;grid-template-columns:108px 1fr;gap:3px 8px;font-size:11.5px}
.kv-grid .kl{color:var(--mut)}
table{width:100%;border-collapse:collapse;font-size:11.5px;font-variant-numeric:tabular-nums}
th,td{text-align:left;padding:4px 6px;border-bottom:1px solid var(--line);vertical-align:top}th{color:var(--mut);font-weight:600}
.sg{display:grid;grid-template-columns:repeat(auto-fit,minmax(290px,1fr));gap:10px}
.fld{display:flex;justify-content:space-between;align-items:center;gap:10px;padding:3px 0}
.fld label{font-size:11.5px;color:var(--fg)}.fld input,.fld select{width:155px}
.banner{background:#9e6a0322;border:1px solid #9e6a03;color:#e3b341;padding:6px 10px;border-radius:6px;font-size:11.5px}
.toast{position:fixed;bottom:14px;right:14px;background:var(--panel2);border:1px solid var(--acc);padding:7px 12px;border-radius:6px;font-size:12px;display:none;z-index:9}
.pre{background:var(--bg);border:1px solid var(--line);border-radius:6px;padding:7px;font-family:ui-monospace,Menlo,Consolas,monospace;font-size:11px;white-space:pre-wrap;overflow:auto;max-height:220px}
@media(max-width:920px){.grid2,.grid2.eq{grid-template-columns:1fr}}
</style>
</head>
<body>
<header>
  <div class="brand">qwen-<span>harness</span> · dash <small id="ver" style="color:var(--mut);font-weight:400"></small></div>
  <span id="srv-pill" class="pill">server…</span>
  <span id="run-pill" class="pill">idle</span>
  <span id="rss-pill" class="pill">RSS -</span>
  <div class="hdr-ctl">
    <button id="btn-srv-pwr" title="Turn inference server ON/OFF (o)">Server</button>
    <button id="btn-srv-eng" title="Switch ferrum ↔ llama.cpp (f)">Engine</button>
    <button id="btn-pause" title="Pause telemetry">Pause</button>
    <select id="sel-int" title="Poll interval"><option value="0.5">0.5s</option><option value="1" selected>1s</option><option value="2">2s</option></select>
    <button id="btn-rst-tel" title="Reset graphs & counters">Reset Graphs</button>
  </div>
  <nav>
    <button class="active" data-tab="ld">대시보드 Live Dash</button>
    <button data-tab="ws">작업 Workspace</button>
    <button data-tab="st">통계·그래프 Analytics</button>
    <button data-tab="cf">설정 Settings</button>
  </nav>
</header>
<main>
  <section id="tab-ld" class="tab active">
    <div id="ld-kpis" class="kpis"></div>
    <div class="grid2 eq">
      <div class="card"><h3><span>Throughput (gen / prefill t/s)</span><span id="lbl-thr"></span></h3><div id="ch-thr" class="chart-box" style="height:112px"></div></div>
      <div class="card"><h3><span>KV Cache Hit % · MTP Draft %</span><span id="lbl-kvm"></span></h3><div id="ch-kvm" class="chart-box" style="height:112px"></div></div>
    </div>
    <div class="grid2 eq">
      <div class="card"><h3><span>GPU Engine % · VRAM %</span><span id="lbl-gpu"></span></h3><div id="ch-gpu" class="chart-box" style="height:102px"></div></div>
      <div class="card"><h3><span>CPU % · RAM % & Per-Core Grid</span><span id="lbl-cpu"></span></h3><div id="ch-cpu" class="chart-box" style="height:76px"></div><div id="cores" class="cores"></div></div>
    </div>
    <div class="grid2">
      <div class="card">
        <h3><span>Live Stream & Quick Run</span><span id="ld-ev-cnt">0</span></h3>
        <div id="ld-stream" class="stream" style="max-height:190px"></div>
        <div class="row" style="margin-top:2px">
          <input type="text" id="qprompt" placeholder="빠른 작업 실행 (Enter)…" style="flex:1"/>
          <button id="btn-qrun" class="btn pri">실행</button>
        </div>
      </div>
      <div class="card">
        <h3><span>Slot · Last LLM · Agent</span><span id="ld-slot-badge"></span></h3>
        <div id="ld-kv" class="kv-grid"></div>
        <div id="ld-agent" class="kv-grid" style="border-top:1px solid var(--line);padding-top:6px;margin-top:2px"></div>
      </div>
    </div>
  </section>

  <section id="tab-ws" class="tab">
    <div id="ext-warn" class="banner" style="display:none"></div>
    <div class="card">
      <textarea id="prompt" placeholder="작업을 입력하세요 (Ctrl+Enter 실행)…"></textarea>
      <div class="row">
        <label>think <select id="opt-think"><option value="auto" selected>auto</option><option value="xhigh">xhigh</option><option value="high">high</option><option value="med">med</option><option value="low">low</option><option value="off">off</option></select></label>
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
    <div class="grid2 grow">
      <div class="card"><h3>실시간 스트림 Live Stream <span id="ev-cnt">0</span></h3><div id="stream" class="stream full"></div></div>
      <div style="display:flex;flex-direction:column;gap:10px;min-height:0">
        <div class="card" style="flex:0 0 auto;max-height:40%;overflow:auto"><h3>할 일 & 원장 Todos / Ledger</h3><div id="todos"></div><div id="ledger" style="font-size:11px;color:var(--mut)"></div></div>
        <div class="card" style="flex:1;overflow:auto"><h3>최종 응답 Answer</h3><div id="answer" class="pre" style="flex:1;max-height:none">(대기 중)</div></div>
      </div>
    </div>
  </section>

  <section id="tab-st" class="tab">
    <div class="kpis" id="kpis"></div>
    <div class="grid2 eq">
      <div class="card"><h3><span>컨텍스트 토큰 궤적 (Mask/Compact 기준선)</span><span id="ctx-lbl"></span></h3><div id="ch-ctx" class="chart-box" style="height:102px"></div></div>
      <div class="card"><h3><span>도구별 호출 · 오류 분포 Per-Tool Breakdown</span><span id="lbl-tools"></span></h3><div id="ch-tools" class="chart-box" style="min-height:102px"></div></div>
    </div>
    <div class="grid2 eq">
      <div class="card"><h3><span>내부 RL Reward / Q 추세</span><span id="lbl-rl"></span></h3><div id="ch-rl" class="chart-box" style="height:98px"></div><div id="rl-arms" style="margin-top:4px;overflow:auto"></div></div>
      <div class="card" style="overflow:auto"><h3>최근 LLM 서버 작업 Recent Tasks</h3><div id="recent-tasks"></div></div>
    </div>
    <div class="grid2 eq">
      <div class="card" style="overflow:auto"><h3>최근 RL 에피소드</h3><div id="rl-epi"></div></div>
      <div class="card" style="overflow:auto"><h3>재귀적 자기 개선 RSI & 장기기억 2.0</h3>
        <div class="row"><button id="btn-evolve" class="btn pri">자기개선 실행 (/evolve)</button><button id="btn-doctor" class="btn">진단 (--doctor)</button></div>
        <div id="rsi-rules"></div>
        <div class="row" style="margin-top:4px"><input type="text" id="mem-q" placeholder="장기기억 검색…" style="flex:1"/><button id="btn-mem" class="btn">검색</button></div>
        <div id="mem-out" class="pre" style="display:none"></div>
        <div id="doc-out" class="pre" style="display:none"></div>
      </div>
    </div>
    <div class="card" style="overflow:auto">
      <h3><span>모델 비교 리더보드 Model Benchmark Comparison</span><span class="row"><span id="bench-meta" style="font-size:10.5px;color:var(--mut)"></span><button id="btn-bench" class="btn">집계 갱신</button></span></h3>
      <div id="bench-tbl"></div>
    </div>
    <div class="card" style="overflow:auto">
      <h3><span>파인튜닝 데이터셋 Fine-Tuning Dataset</span><span class="row"><span id="ft-meta" style="font-size:10.5px;color:var(--mut)"></span><button id="btn-ft-exp" class="btn">Export (SFT/DPO/GRPO)</button></span></h3>
      <div id="ft-out" style="font-size:11.5px;color:var(--mut)"></div>
    </div>
  </section>

  <section id="tab-cf" class="tab">
    <div class="card"><div class="row">
      <span id="cfg-path" style="color:var(--mut);font-size:11.5px"></span>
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
function fmtGb(b){return b==null?'-':(b/1073741824).toFixed(2)+'G';}
function fmtRate(b){if(b==null)return '-';if(b>=1073741824)return (b/1073741824).toFixed(1)+'G/s';if(b>=1048576)return (b/1048576).toFixed(1)+'M/s';if(b>=1024)return (b/1024).toFixed(1)+'K/s';return Math.round(b)+'B/s';}

function svgArea(vals, opts={}){
  const W=460, H=opts.h||100, pad=18;
  const arr = (vals && vals.length) ? vals.map(v=>Number(v||0)) : [0,0];
  const minV = opts.min!=null ? opts.min : 0;
  const maxV = opts.max!=null ? opts.max : Math.max(1, ...arr)*1.15;
  const span = Math.max(0.001, maxV - minV);
  const col = opts.color||'#58a6ff';
  const gid = 'g'+Math.random().toString(36).slice(2,7);
  const pts = arr.map((v,i)=>{
    const x = (arr.length===1?W/2:(i/(arr.length-1))*W);
    const y = H-4 - ((Math.max(minV,Math.min(maxV,v))-minV)/span)*(H-pad);
    return [x.toFixed(1), y.toFixed(1)];
  });
  const line = pts.map(p=>p.join(',')).join(' ');
  const area = `0,${H-4} ${line} ${W},${H-4}`;
  let extras = '';
  (opts.guides||[]).forEach(g=>{
    const gy = H-4 - ((Math.max(minV,Math.min(maxV,g.v))-minV)/span)*(H-pad);
    extras += `<line x1="0" y1="${gy.toFixed(1)}" x2="${W}" y2="${gy.toFixed(1)}" stroke="${g.c}" stroke-dasharray="4 3" stroke-width="1"/><text x="4" y="${Math.max(9,gy-2).toFixed(1)}" fill="${g.c}" font-size="9">${esc(g.l)}</text>`;
  });
  return `<svg viewBox="0 0 ${W} ${H}" preserveAspectRatio="none"><defs><linearGradient id="${gid}" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stop-color="${col}" stop-opacity=".35"/><stop offset="100%" stop-color="${col}" stop-opacity=".02"/></linearGradient></defs><line x1="0" y1="${H-4}" x2="${W}" y2="${H-4}" stroke="#30363d" stroke-width="1"/>${extras}<polygon points="${area}" fill="url(#${gid})"/><polyline points="${line}" fill="none" stroke="${col}" stroke-width="1.8"/><text x="${W-4}" y="11" text-anchor="end" fill="#8b949e" font-size="9.5">${maxV.toFixed(opts.dec||0)}${esc(opts.unit||'')}</text></svg>`;
}

function svgDualArea(v1, v2, opts={}){
  const W=460, H=opts.h||100, pad=16;
  const a1 = (v1&&v1.length)?v1.map(v=>Number(v||0)):[0,0];
  const a2 = (v2&&v2.length)?v2.map(v=>Number(v||0)):[0,0];
  const sharedMax = opts.max!=null ? opts.max : Math.max(1, ...a1, ...a2)*1.15;
  const max1 = opts.dualAxis ? Math.max(1, ...a1)*1.15 : sharedMax;
  const max2 = opts.dualAxis ? Math.max(1, ...a2)*1.15 : sharedMax;
  const c1=opts.c1||'#58a6ff', c2=opts.c2||'#bc8cff';
  const g1='a'+Math.random().toString(36).slice(2,7);
  const mk = (arr, mx) => arr.map((v,i)=>[(arr.length===1?W/2:(i/(arr.length-1))*W).toFixed(1),(H-4-(Math.max(0,Math.min(mx,v))/mx)*(H-pad)).toFixed(1)].join(',')).join(' ');
  const p1=mk(a1, max1), p2=mk(a2, max2);
  const maxLbl = opts.dualAxis ? `${max1.toFixed(0)} / ${max2.toFixed(0)}${esc(opts.unit||'')}` : `${sharedMax.toFixed(0)}${esc(opts.unit||'')}`;
  return `<svg viewBox="0 0 ${W} ${H}" preserveAspectRatio="none"><defs><linearGradient id="${g1}" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stop-color="${c1}" stop-opacity=".28"/><stop offset="100%" stop-color="${c1}" stop-opacity=".02"/></linearGradient></defs><line x1="0" y1="${H/2}" x2="${W}" y2="${H/2}" stroke="#30363d" stroke-dasharray="3 4" stroke-width=".7"/><line x1="0" y1="${H-4}" x2="${W}" y2="${H-4}" stroke="#30363d" stroke-width="1"/><polygon points="0,${H-4} ${p1} ${W},${H-4}" fill="url(#${g1})"/><polyline points="${p1}" fill="none" stroke="${c1}" stroke-width="1.8"/><polyline points="${p2}" fill="none" stroke="${c2}" stroke-width="1.5" stroke-dasharray="4 2"/><text x="4" y="10" fill="${c1}" font-size="9.5">━ ${esc(opts.l1||'')}</text><text x="115" y="10" fill="${c2}" font-size="9.5">┅ ${esc(opts.l2||'')}</text><text x="${W-4}" y="10" text-anchor="end" fill="#8b949e" font-size="9.5">${maxLbl}</text></svg>`;
}

function svgHorizBars(items){
  if (!items || !items.length) return '<div style="color:var(--mut);font-size:11.5px">(데이터 없음)</div>';
  const mx = Math.max(1, ...items.map(x=>x.calls||0));
  return items.slice(0,8).map(it=>{
    const pct = Math.max(2, Math.round((it.calls||0)*100/mx));
    const ec = it.err>0?'var(--err)':'var(--ok)';
    return `<div style="display:grid;grid-template-columns:110px 1fr 78px;gap:6px;align-items:center;font-size:11px;margin:2px 0"><span style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap">${esc(it.tool)}</span><div class="bar"><i style="width:${pct}%;background:${it.err>0?'var(--warn)':'var(--acc)'}"></i></div><span style="text-align:right;color:${ec}">${it.calls} (${it.err} err)</span></div>`;
  }).join('');
}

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
  const tel = s.telemetry || {};
  const sv = s.server || {};
  const sys = tel.sys || {};
  const slot = tel.slot || {};
  const lt = tel.last_task || {};
  const ses = tel.session || {};
  const st = s.status || {};
  const ser = tel.series || {};
  const ts = tel.stats || {};
  const online = !!(tel.online || sv.healthy);

  const sp = $('srv-pill');
  sp.className = 'pill ' + (online?'ok':'err');
  sp.textContent = online ? `${tel.model||sv.model||'model'} · ${tel.ftype?tel.ftype+' · ':''}ctx ${tel.n_ctx||sv.n_ctx||'?'} · ${tel.busy_slots||0}/${tel.total_slots||sv.total_slots||1}` : 'server offline';
  const rp = $('run-pill');
  rp.className = 'pill ' + (s.running?'warn':(slot.processing?'warn':(s.external_running?'warn':'ok')));
  rp.textContent = s.running ? `agent: ${st.phase||''}` : (slot.processing ? `PROCESSING #${slot.task??''}` : (s.external_running ? `ext #${s.external_task}: ${st.phase||''}` : 'IDLE'));
  $('rss-pill').textContent = 'RSS ' + (s.rss_mb!=null ? s.rss_mb.toFixed(0)+'MB' : '-');
  $('btn-pause').textContent = s.paused ? 'Resume' : 'Pause';
  const sc = s.server_ctl || {};
  const eng = tel.server_engine || sc.provider || 'llama.cpp';
  const bp = $('btn-srv-pwr');
  const be = $('btn-srv-eng');
  if (bp && be){
    bp.disabled = !!sc.action;
    be.disabled = !!sc.action;
    if (sc.action === 'starting') bp.textContent = `Starting ${sc.elapsed_s||0}s…`;
    else if (sc.action === 'stopping') bp.textContent = 'Stopping…';
    else if (sc.action === 'switching') bp.textContent = `Switch→${sc.target||eng}…`;
    else bp.textContent = online ? 'Server OFF' : 'Server ON';
    be.textContent = `Engine: ${eng}`;
  }
  $('btn-start').disabled = !!s.running;
  $('btn-cancel').disabled = !s.running;
  const ew = $('ext-warn');
  if (s.external_running){ ew.style.display='block'; ew.textContent=`외부 에이전트 작업(#${s.external_task})이 실행 중입니다. 단일 슬롯(n_slots=1) 서버에서는 충돌할 수 있습니다.`; }
  else ew.style.display='none';

  // Tab 1: Live Dash KPIs + SVG charts
  const tgSt = ts.tg || {};
  const vramPct = (sys.vram_ded!=null && sys.vram_total) ? (sys.vram_ded*100/sys.vram_total).toFixed(0)+'%' : '-';
  const tgDisp = tel.tg_show!=null?tel.tg_show.toFixed(1)+' t/s':(tel.tg_last!=null?'last '+tel.tg_last.toFixed(1)+' t/s':'- t/s');
  const ppDisp = tel.pp_show!=null?tel.pp_show.toFixed(0)+' t/s':(tel.pp_last!=null?'last '+tel.pp_last.toFixed(0)+' t/s':(lt.pp_tps!=null?lt.pp_tps.toFixed(0)+' t/s':'- t/s'));
  const lKpis = [
    ['Gen Speed', tgDisp, `avg ${tgSt.avg??'-'} · p95 ${tgSt.p95??'-'} · max ${tel.tg_max??0}`],
    ['Prefill / TTFT', ppDisp, lt.pp_ms!=null?`${(lt.pp_ms/1000).toFixed(2)}s (${lt.pp_tokens||0} tok)`:'-'],
    ['KV Cache Hit', tel.kv_hit_pct!=null?tel.kv_hit_pct.toFixed(1)+'%':'-', `cached ${slot.cache||0} / prompt ${slot.prompt||0}`],
    ['MTP Draft Acc', ses.accept_avg_pct!=null?ses.accept_avg_pct.toFixed(1)+'%':(lt.draft_acc!=null?(lt.draft_acc*100).toFixed(1)+'%':'-'), lt.draft_mean!=null?`mean len ${lt.draft_mean.toFixed(2)} · ${lt.draft_ok||0}/${lt.draft_gen||0}`:'-'],
    ['GPU / VRAM', sys.gpu_util!=null?sys.gpu_util.toFixed(0)+'%':'-', `VRAM ${vramPct} (${fmtGb(sys.vram_ded)}/${fmtGb(sys.vram_total)})`],
    ['CPU / RAM', sys.cpu_total!=null?sys.cpu_total.toFixed(0)+'%':'-', `RAM ${sys.ram_load!=null?sys.ram_load.toFixed(0)+'%':'-'} · ${fmtGb(sys.ram_avail)} free`],
    ['IO / Graphs', sys.disk_r!=null?fmtRate((sys.disk_r||0)+(sys.disk_w||0)):'-', `net ${fmtRate(sys.net_bps)} · reuse ${lt.graphs_reused??'-'}`],
  ];
  $('ld-kpis').innerHTML = lKpis.map(([k,v,sub])=>`<div class="kpi"><div class="k">${esc(k)}</div><div class="v">${esc(v)}</div><div class="s">${esc(sub)}</div></div>`).join('');
  const tgLbl = tel.tg_show!=null?tel.tg_show.toFixed(1):(tel.tg_last!=null?'last '+tel.tg_last.toFixed(1):'-');
  const ppLbl = tel.pp_show!=null?tel.pp_show.toFixed(0):(tel.pp_last!=null?'last '+tel.pp_last.toFixed(0):'-');
  $('lbl-thr').textContent = `tg ${tgLbl} · pp ${ppLbl} t/s`;
  $('ch-thr').innerHTML = svgDualArea(ser.tg, ser.pp, {h:112, dualAxis:true, c1:'#58a6ff', c2:'#3fb950', l1:'tg t/s', l2:'pp t/s', unit:' t/s'});
  $('lbl-kvm').textContent = `KV ${tel.kv_hit_pct??'-'}% · MTP ${ses.accept_avg_pct??'-'}%`;
  $('ch-kvm').innerHTML = svgDualArea(ser.kv_hit, ser.draft_acc, {h:112, max:100, c1:'#39c5cf', c2:'#bc8cff', l1:'KV hit %', l2:'MTP acc %', unit:'%'});
  $('lbl-gpu').textContent = `engine ${sys.gpu_util??'-'}% · vram ${vramPct}`;
  $('ch-gpu').innerHTML = svgDualArea(ser.gpu, ser.vram, {h:102, max:100, c1:'#d29922', c2:'#f85149', l1:'GPU %', l2:'VRAM %', unit:'%'});
  $('lbl-cpu').textContent = `cpu ${sys.cpu_total??'-'}% · ram ${sys.ram_load??'-'}%`;
  $('ch-cpu').innerHTML = svgDualArea(ser.cpu, ser.ram, {h:76, max:100, c1:'#3fb950', c2:'#58a6ff', l1:'CPU %', l2:'RAM %', unit:'%'});
  $('cores').innerHTML = (sys.cores||[]).map((c,i)=>`<div class="core">C${i} ${c.toFixed(0)}%<div class="cb"><i style="width:${Math.min(100,c)}%"></i></div></div>`).join('');

  $('ld-slot-badge').textContent = `slots ${tel.busy_slots||0}/${tel.total_slots||1} · ${tel.ctx_pct||0}% ctx`;
  const slotsArr = tel.slots || [];
  const slotLines = slotsArr.length >= 2 ? slotsArr.map(sl => [`Slot ${sl.id}`, `${sl.processing?'BUSY':'IDLE'} #${sl.task??'-'} · ${sl.prompt||0}+${sl.decoded||0} tok · KV ${sl.kv_hit_pct??'-'}%`]) : [];
  const kvRows = [
    ...slotLines,
    ['Slot Context', `${tel.ctx_used||0} / ${tel.n_ctx||'?'} tok (${tel.ctx_pct||0}%)`],
    ['Decoded / Rem', `${slot.decoded||0} / ${slot.remain??'-'} tok`],
    ['Last Eval', lt.ev_tps!=null?`${lt.ev_tps.toFixed(1)} t/s (${lt.ev_tokens||0} tok · ${((lt.ev_ms||0)/1000).toFixed(2)}s)`:'-'],
    ['Graphs', `reused ${lt.graphs_reused??'-'} · realloc ${lt.reallocs??'-'}`],
    ['Session', `${ses.tasks_done||0} tasks · ${ses.tokens_done||0} tok`],
    ['llama Proc', sys.llama_pid?`pid ${sys.llama_pid} · WS ${fmtGb(sys.llama_ws)} · Priv ${fmtGb(sys.llama_private)}`:'-'],
  ];
  $('ld-kv').innerHTML = kvRows.map(([k,v])=>`<span class="kl">${esc(k)}</span><span>${esc(v)}</span>`).join('');
  const todos = s.todos || [];
  const tDone = todos.filter(t=>t.done).length;
  const x = s.stats || {};
  const agThink = st.think_mode==='auto' && st.think_level ? `auto→${st.think_level}${st.think_reason?' ('+st.think_reason+')':''}` : (st.think_level||st.think_mode||'-');
  const agRows = [
    ['Agent Task', st.task_id?`#${st.task_id} ${String(st.title||'').slice(0,48)}`:'(idle)'],
    ['Phase / Step', `${st.phase||'idle'} · ${st.step||0}/${st.max_steps||0} · ${st.elapsed_s||0}s`],
    ['Think Route', agThink],
    ['Todos / Tools', `${tDone}/${todos.length} done · ${x.tool_calls||0} calls (${x.first_try_rate||0}% 1st)`],
    ['Tokens', `in ${x.prompt_tokens||0} + out ${x.completion_tokens||0}`],
  ];
  $('ld-agent').innerHTML = agRows.map(([k,v])=>`<span class="kl">${esc(k)}</span><span>${esc(v)}</span>`).join('');

  // Shared live stream
  const evs = s.events || [];
  const evHtml = evs.slice(-60).map(e => {
    const cls = (e.kind==='result' && e.label==='ERR') ? 'err' : e.kind;
    return `<div class="ev ${esc(cls)}"><div class="ev-h">@@${esc(e.kind)} ${esc(e.label)}</div>${esc(e.body)}</div>`;
  }).join('');
  $('ev-cnt').textContent = evs.length;
  $('ld-ev-cnt').textContent = evs.length;
  for (const sid of ['stream','ld-stream']){
    const el = $(sid);
    const nb = el.scrollHeight - el.scrollTop - el.clientHeight < 60;
    el.innerHTML = evHtml;
    if (nb) el.scrollTop = el.scrollHeight;
  }

  // Tab 2: Workspace
  $('todos').innerHTML = todos.length ? todos.map(t=>`<div class="todo ${t.done?'done':''}">${t.done?'☑':'☐'} ${esc(t.text)}</div>`).join('') : '<div style="color:var(--mut);font-size:11.5px">(todo 없음)</div>';
  const sc = s.scratch || {};
  $('ledger').textContent = `plan=${sc.plan?'O':'X'} hyp=${(sc.hypotheses||[]).length} ev=${(sc.evidence||[]).length} ver=${(sc.verifications||[]).length} ref=${(sc.reflections||[]).length}`;
  $('answer').textContent = s.last_error ? ('ERROR: '+s.last_error) : (s.last_answer || '(대기 중)');

  // Tab 3: Analytics
  const eff = s.efficiency || {};
  const lr = s.learning || {};
  const kpis = [
    ['Tool Calls', x.tool_calls||0, `1st-try ${eff.first_try_rate||0}% · err ${x.failures||0}`],
    ['Tokens', (x.prompt_tokens||0)+(x.completion_tokens||0), `in ${x.prompt_tokens||0} / out ${x.completion_tokens||0}`],
    ['Mask / Compact', `${x.mask_events||0} / ${x.compactions||0}`, `saved ${eff.mask_saved_kb||0}KB · dedup ${x.dedup_hits||0}`],
    ['Gate / Critic', `${x.gate_rejections||0} / ${x.critic_rounds||0}`, `rev ${x.critic_revisions||0} · resume ${x.resumes||0}`],
    ['SSH Mux Hit', `${eff.ssh_mux_hit_pct||0}%`, `mux ${x.ssh_mux_calls||0} / 1shot ${x.ssh_oneshot_calls||0}`],
    ['Web Tier-1', `${eff.web_light_pct||0}%`, `req ${x.web_requests||0} · cdp ${x.web_cdp_launches||0}`],
    ['RL / RSI / LTM', `gen ${lr.rsi_generation||0}`, `pass ${lr.pass_rate||0}% · LTM ${lr.ltm_count||0}`],
  ];
  $('kpis').innerHTML = kpis.map(([k,v,sub])=>`<div class="kpi"><div class="k">${esc(k)}</div><div class="v">${esc(v)}</div><div class="s">${esc(sub)}</div></div>`).join('');

  const nCtx = tel.n_ctx || sv.n_ctx || 65536;
  const ctxNow = st.context_tokens || tel.ctx_used || 0;
  $('ctx-lbl').textContent = `${ctxNow} / ${nCtx} tok (${Math.round(ctxNow*100/Math.max(1,nCtx))}%)`;
  $('ch-ctx').innerHTML = svgArea(ser.agent_ctx, {h:102, max:nCtx, color:'#58a6ff', unit:' tok', guides:[
    {v:nCtx*0.72, c:'#d29922', l:'mask 72%'},
    {v:nCtx*0.88, c:'#f85149', l:'compact 88%'}
  ]});
  const tb = s.tool_breakdown || [];
  $('lbl-tools').textContent = `${tb.length} tool(s)`;
  $('ch-tools').innerHTML = svgHorizBars(tb);
  $('lbl-rl').textContent = `ep ${lr.total_episodes||0} · pass ${lr.pass_rate||0}% · avg Q ${lr.avg_q??0}`;
  $('ch-rl').innerHTML = svgArea(lr.reward_series||[], {h:98, min:-1, max:1, dec:2, color:'#3fb950', guides:[{v:0,c:'#8b949e',l:'0.0'}]});

  const rt = tel.recent_tasks || [];
  $('recent-tasks').innerHTML = rt.length ? `<table><tr><th>#Task</th><th>Prefill</th><th>Gen</th><th>MTP</th><th>Sec</th></tr>` +
    rt.slice(0,12).map(t=>`<tr><td>${t.task}</td><td>${t.pp_tokens??'-'} @ ${t.pp_tps??'-'}</td><td>${t.ev_tokens??'-'} @ ${t.ev_tps??'-'}</td><td>${t.draft_pct!=null?t.draft_pct+'%':'-'}</td><td>${t.total_s??'-'}</td></tr>`).join('') + `</table>`
    : '<div style="color:var(--mut)">로그에서 완료된 작업 기록 없음</div>';
  $('rl-arms').innerHTML = (lr.arms||[]).length ? `<table><tr><th>Context</th><th>Tactic</th><th>N</th><th>Q</th></tr>` +
    lr.arms.slice(0,8).map(a=>`<tr><td>${esc(a.context)}</td><td>${esc(a.tactic)}</td><td>${a.n}</td><td>${a.q}</td></tr>`).join('') + `</table>` : '<div style="color:var(--mut)">아직 에피소드가 없습니다.</div>';
  $('rl-epi').innerHTML = (lr.episodes||[]).length ? `<table><tr><th>Outcome</th><th>Q</th><th>Task</th></tr>` +
    lr.episodes.slice(0,8).map(e=>`<tr><td>${esc(e.outcome)}</td><td>${e.q}</td><td>${esc(e.task)}</td></tr>`).join('') + `</table>` : '<div style="color:var(--mut)">에피소드 없음</div>';
  $('rsi-rules').innerHTML = (lr.rules||[]).length ? `<table><tr><th>ID</th><th>Fit</th><th>Rule</th></tr>` +
    lr.rules.map(r=>`<tr><td>${esc(r.id)}</td><td>${r.fitness}</td><td>${esc(r.rule)}</td></tr>`).join('') + `</table>` : '<div style="color:var(--mut)">활성 진화 규칙 없음</div>';
  if (s.doctor_text){ $('doc-out').style.display='block'; $('doc-out').textContent=s.doctor_text; }
  const bm = s.benchmark || {};
  const bms = bm.models || [];
  $('bench-meta').textContent = `${bm.agent_runs_count||0} runs · ${bm.llm_calls_count||0} llm · ${bm.metrics_dir||''}`;
  $('bench-tbl').innerHTML = bms.length ? `<table><tr><th>Model [Quant]</th><th>Runs/Pass%</th><th>1st-Try%</th><th>CritRev</th><th>Gen p50/p95</th><th>PP t/s</th><th>KV / MTP</th><th>Ctx &lt;8k→32k+</th><th>VRAM</th><th>Reward</th></tr>` +
    bms.map(m=>{const cs=m.ctx_scaling||{};return `<tr><td>${esc(m.model_key)}</td><td>${m.runs} / ${m.completion_rate_pct}%</td><td>${m.first_try_tool_pct}%</td><td>${m.critic_rev_per_run}</td><td>${m.tg_tps_p50??'-'}/${m.tg_tps_p95??'-'}</td><td>${m.pp_tps_avg??'-'}</td><td>${m.kv_hit_avg_pct??'-'}% / ${m.mtp_accept_avg_pct??'-'}%</td><td>${cs['<8k']??'-'}→${cs['32k-64k']??cs['16k-32k']??'-'}</td><td>${m.peak_vram_ded_gb??'-'}G</td><td>${m.avg_reward??'-'}</td></tr>`;}).join('') + `</table>`
    : '<div style="color:var(--mut)">아직 누적된 모델 비교 기록이 없습니다.</div>';
  const ft = s.finetune || {};
  $('ft-meta').textContent = `gold ${ft.sft_gold||0} · silver ${ft.sft_silver||0} · DPO ${ft.dpo_pairs||0} · GRPO ${ft.grpo_prompts||0}`;
  $('ft-out').textContent = ft.dir ? `저장 경로: ${ft.dir} (총 SFT ${ft.sft_total||0}, rejected ${ft.sft_rejected||0})` : '데이터셋 수집 비활성';
  if (!settingsLoaded) renderSettings(s.settings||[], s.secret_status||{}, s.config_path||'');
}

async function startTask(promptText, force=false){
  const prompt = (promptText||'').trim(); if (!prompt) return;
  try {
    const r = await api('/api/task/start', {method:'POST', body:JSON.stringify({
      prompt, think:$('opt-think').value, mode:$('opt-mode').value, tier:$('opt-tier').value,
      adversarial:$('opt-adv').checked, keep_context:$('opt-keep').checked, force
    })});
    if (r.conflict && confirm(r.error + '\n강제 실행할까요?')) return startTask(prompt, true);
    toast('작업 시작됨: ' + r.task_id);
  } catch(e){ toast(e.message, true); }
}
$('btn-start').onclick = ()=>startTask($('prompt').value, false);
$('btn-qrun').onclick = ()=>{const v=$('qprompt').value; if(v.trim()){startTask(v,false);$('qprompt').value='';}};
$('qprompt').onkeydown = e=>{if(e.key==='Enter'){const v=$('qprompt').value;if(v.trim()){startTask(v,false);$('qprompt').value='';}}};
$('prompt').onkeydown = e=>{ if((e.ctrlKey||e.metaKey)&&e.key==='Enter') startTask($('prompt').value, false); };
$('btn-cancel').onclick = async()=>{ try{ await api('/api/task/cancel',{method:'POST'}); toast('중지 요청됨'); }catch(e){ toast(e.message,true);} };
$('btn-reset').onclick = async()=>{ try{ await api('/api/task/reset',{method:'POST'}); toast('대화 초기화 완료'); }catch(e){ toast(e.message,true);} };
$('btn-pause').onclick = async()=>{ try{ const r=await api('/api/action/pause',{method:'POST'}); toast(r.paused?'일시정지':'재개'); }catch(e){ toast(e.message,true);} };
if ($('btn-srv-pwr')) $('btn-srv-pwr').onclick = async()=>{ try{ const r=await api('/api/server/toggle',{method:'POST',body:JSON.stringify({})}); toast(r.message||r.error||'ok',!r.ok); }catch(e){ toast(e.message,true);} };
if ($('btn-srv-eng')) $('btn-srv-eng').onclick = async()=>{ try{ const r=await api('/api/server/switch',{method:'POST',body:JSON.stringify({})}); toast(r.message||r.error||'ok',!r.ok); }catch(e){ toast(e.message,true);} };
$('sel-int').onchange = async()=>{ try{ await api('/api/action/interval',{method:'POST',body:JSON.stringify({interval_s:Number($('sel-int').value)})}); toast('주기 변경: '+$('sel-int').value+'s'); }catch(e){ toast(e.message,true);} };
$('btn-rst-tel').onclick = async()=>{ try{ await api('/api/action/reset_telemetry',{method:'POST'}); toast('그래프 초기화 완료'); }catch(e){ toast(e.message,true);} };
$('btn-doctor').onclick = async()=>{ try{ toast('진단 중…'); await api('/api/action/doctor',{method:'POST'}); toast('진단 완료'); }catch(e){ toast(e.message,true);} };
$('btn-evolve').onclick = async()=>{ try{ toast('자기개선 실행 중…'); const r=await api('/api/action/evolve',{method:'POST'}); $('doc-out').style.display='block'; $('doc-out').textContent=JSON.stringify(r,null,2); toast('자기개선 완료'); }catch(e){ toast(e.message,true);} };
$('btn-bench').onclick = async()=>{ try{ const r=await api('/api/action/rebuild_benchmark',{method:'POST'}); toast('집계 갱신: '+(r.models||[]).length+' model(s)'); }catch(e){ toast(e.message,true);} };
$('btn-ft-exp').onclick = async()=>{ try{ const r=await api('/api/action/export_dataset',{method:'POST',body:JSON.stringify({})}); toast('데이터셋 내보내기 완료: '+JSON.stringify(r.counts||{})); }catch(e){ toast(e.message,true);} };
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
                [exe, f"--app={url}", "--window-size=1280,840"],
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
    """Loopback-only authenticated HTTP/SSE server hosting the unified GUI dashboard."""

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
                            time.sleep(max(0.35, min(2.0, parent.ctrl.telemetry.interval_s * 0.5)))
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
                    if path == "/api/action/reset_telemetry":
                        self._json(parent.ctrl.reset_telemetry())
                        return
                    if path == "/api/action/pause":
                        self._json(parent.ctrl.set_paused(data.get("paused")))
                        return
                    if path == "/api/action/interval":
                        self._json(parent.ctrl.set_interval(float(data.get("interval_s", 1.0))))
                        return
                    if path == "/api/action/doctor":
                        self._json({"ok": True, "text": parent.ctrl.run_doctor()})
                        return
                    if path == "/api/action/evolve":
                        self._json(parent.ctrl.run_evolve())
                        return
                    if path == "/api/action/rebuild_benchmark":
                        self._json(parent.ctrl.rebuild_benchmark())
                        return
                    if path == "/api/action/export_dataset":
                        self._json(parent.ctrl.export_dataset(
                            out_dir=str(data.get("out_dir") or ""),
                            fmt=str(data.get("format") or "all"),
                            min_reward=float(data.get("min_reward", 0.35)),
                            only_gold=bool(data.get("only_gold", False)),
                        ))
                        return
                    if path == "/api/memory/search":
                        q = str(data.get("query") or "").strip()
                        self._json({"result": parent.ctrl.search_memory(q) if q else ""})
                        return
                    if path == "/api/server/toggle":
                        self._json(parent.ctrl.toggle_backend_server(force=bool(data.get("force", False))))
                        return
                    if path == "/api/server/start":
                        self._json(parent.ctrl.start_backend_server())
                        return
                    if path == "/api/server/stop":
                        self._json(parent.ctrl.stop_backend_server(force=bool(data.get("force", False))))
                        return
                    if path == "/api/server/switch":
                        self._json(parent.ctrl.switch_backend_provider(
                            target=data.get("target") or None,
                            restart_if_online=bool(data.get("restart_if_online", True)),
                            force=bool(data.get("force", False)),
                        ))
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


def serve_gui(cfg: dict, port: int = 0, open_browser: bool = True, pid_file: str | None = None) -> int:
    pf = _write_pidfile(pid_file)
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
        ctrl.close()
        srv.shutdown()
        _remove_pidfile(pf)
    return 0


# ---------- Unified 4-Tab Box-Drawn ANSI TUI ----------
_THEMES = {
    "color": {
        "rst": "\x1b[0m",
        "bg": "\x1b[48;5;233m",
        "fg": "\x1b[38;5;252m",
        "mid": "\x1b[38;5;245m",
        "dim": "\x1b[38;5;241m",
        "faint": "\x1b[38;5;238m",
        "border": "\x1b[38;5;67m",
        "title": "\x1b[1;38;5;117m",
        "bold": "\x1b[1m",
        "rev": "\x1b[7m",
        "ok": "\x1b[38;5;78m",
        "warn": "\x1b[38;5;214m",
        "err": "\x1b[38;5;203m",
        "pur": "\x1b[38;5;177m",
        "cyan": "\x1b[38;5;81m",
        "hdr": "\x1b[1;48;5;24;38;5;231m",
    },
    "mono": {
        "rst": "\x1b[0m",
        "bg": "\x1b[48;5;16m",
        "fg": "\x1b[38;5;248m",
        "mid": "\x1b[38;5;243m",
        "dim": "\x1b[38;5;239m",
        "faint": "\x1b[38;5;236m",
        "border": "\x1b[38;5;236m",
        "title": "\x1b[1;38;5;248m",
        "bold": "\x1b[1m",
        "rev": "\x1b[7m",
        "ok": "\x1b[38;5;248m",
        "warn": "\x1b[38;5;248m",
        "err": "\x1b[1;38;5;252m",
        "pur": "\x1b[38;5;243m",
        "cyan": "\x1b[38;5;248m",
        "hdr": "\x1b[1;7m",
    },
    "plain": {k: "" for k in (
        "rst", "bg", "fg", "mid", "dim", "faint", "border", "title",
        "bold", "rev", "ok", "warn", "err", "pur", "cyan", "hdr",
    )},
}


def _sty(text: str, pal: dict, *keys: str) -> str:
    if not pal["rst"] or not keys:
        return text
    codes = "".join(pal[k] for k in keys if pal.get(k))
    return f"{codes}{text}{pal['rst']}{pal['bg']}{pal['fg']}" if codes else text


def _bar(pct: float | None, width: int, pal: dict, fill_key: str = "ok") -> str:
    w = max(1, width)
    p = 0.0 if pct is None else max(0.0, min(100.0, float(pct)))
    filled = int(round(p / 100.0 * w))
    return _sty("█" * filled, pal, fill_key) + _sty("░" * (w - filled), pal, "faint")


def _horiz_bar(val: float, vmax: float, width: int, pal: dict, fill_key: str = "cyan") -> str:
    w = max(1, width)
    hi = vmax if vmax > 0 else 1.0
    filled = int(round(max(0.0, min(1.0, val / hi)) * w))
    return _sty("█" * filled, pal, fill_key) + _sty("░" * (w - filled), pal, "faint")


class _Panel:
    def __init__(self, title: str, width: int, pal: dict):
        self.title = title
        self.width = max(12, width)
        self.inner = self.width - 4
        self.pal = pal
        self.rows: list[tuple[str, int]] = []

    def add(self, styled: str, plain_width: int | None = None) -> None:
        pw = plain_width if plain_width is not None else _disp_width(_strip_ansi(styled))
        self.rows.append((styled, pw))

    def text(self, plain: str, color_key: str = "fg") -> None:
        self.add(_sty(_fit_width(plain, self.inner), self.pal, color_key), self.inner)

    def kv(self, label: str, value: str, label_w: int = 12, val_key: str = "fg") -> None:
        avail = max(4, self.inner - label_w)
        parts: list[str] = []
        cur = ""
        for seg in str(value).split(" · "):
            cand = seg if not cur else f"{cur} · {seg}"
            if _disp_width(cand) <= avail or not cur:
                cur = cand
            else:
                parts.append(cur)
                cur = seg
        parts.append(cur)
        for i, row in enumerate(parts):
            lab = label if i == 0 else ""
            cl = _clip(row, avail)
            st = _sty(_fit_width(lab, label_w), self.pal, "dim") + _sty(cl, self.pal, val_key)
            self.add(st, label_w + _disp_width(cl))

    def render(self, height: int) -> list[str]:
        h = max(3, height)
        pal = self.pal
        t_str = f" {self.title} "
        t_clipped = _clip(t_str, max(1, self.width - 4))
        rem = max(0, self.width - 3 - _disp_width(t_clipped))
        top = _sty("┌─", pal, "border") + _sty(t_clipped, pal, "title") + _sty("─" * rem + "┐", pal, "border")
        out = [top]
        body = self.rows[:h - 2]
        for styled, pw in body:
            out.append(_sty("│", pal, "border") + " " + styled + (" " * max(0, self.inner - pw)) + " " + _sty("│", pal, "border"))
        for _ in range(h - 2 - len(body)):
            out.append(_sty("│", pal, "border") + (" " * (self.width - 2)) + _sty("│", pal, "border"))
        out.append(_sty("└" + ("─" * (self.width - 2)) + "┘", pal, "border"))
        return out


_STREAM_KINDS = {
    "think":  ("생각", "┆ ", "pur", "dim"),
    "say":    ("출력", "▎ ", "warn", "fg"),
    "cmd":    ("명령", "» ", "cyan", "fg"),
    "result": ("결과", "← ", "ok", "mid"),
    "peer":   ("PEER", "@ ", "rev", "mid"),
    "sys":    ("시스", "· ", "dim", "dim"),
}


def _parse_stream_sections(text: str) -> list[tuple[str, str, str]]:
    sections: list[tuple[str, str, str]] = []
    kind, label, buf = "say", "", []

    def flush():
        body = "\n".join(buf).strip("\n")
        if body.strip() or label:
            sections.append((kind, label, body))

    for line in text.split("\n"):
        m = _EVENT_HDR_RE.match(line)
        if m:
            flush()
            kind, label, buf = m.group(1), (m.group(2) or "").strip(), []
        elif line.startswith("# task") or line.startswith("# qwen-"):
            flush()
            kind, label, buf = "peer", line[2:].strip(), []
        elif line.startswith("tool ") and kind != "cmd":
            flush()
            kind, label, buf = "cmd", "", [line[5:]]
        else:
            buf.append(line)
    flush()
    return sections


def _stream_rows(sections: list[tuple[str, str, str]], inner: int, pal: dict) -> list[tuple[str, int]]:
    rows: list[tuple[str, int]] = []
    body_w = max(4, inner - 2)
    for idx, (kind, label, body) in enumerate(sections):
        tag, prefix, tag_k, body_k = _STREAM_KINDS.get(kind, _STREAM_KINDS["say"])
        if kind == "result" and label.upper().startswith("ERR"):
            tag_k = "err"
        head = f"[{tag}]" + (f" {label}" if label else "")
        rows.append((_sty(_fit_width(harness._redact(head), inner), pal, tag_k), inner))
        wrapped = []
        for ln in _wrap_text(harness._redact(body), body_w):
            wrapped.append((_sty(prefix, pal, "faint") + _sty(_fit_width(ln, body_w), pal, body_k), inner))
        is_last = idx == len(sections) - 1
        if not is_last and len(wrapped) > 4:
            folded = len(wrapped) - 3
            rows.extend(wrapped[:2])
            rows.append((_sty(_fit_width(f"  … {folded}줄 접음", inner), pal, "faint"), inner))
            rows.append(wrapped[-1])
        else:
            rows.extend(wrapped)
    return rows


class TuiState:
    def __init__(self, think: str = "auto", mode: str = "strict", tab: int = 0, theme: str = "color"):
        self.tab = tab  # 0=Live Dash, 1=Workspace, 2=Statistics, 3=Settings
        self.theme = theme if theme in _THEMES else "color"
        self.scroll = 0
        self.sel_setting = 0
        self.pending_edits: dict[str, object] = {}
        self.think = think
        self.mode = mode
        self.notice = ""
        self.input_mode: str | None = None  # None | "prompt" | "setting" | "memory"
        self.input_buf = ""
        self.input_key = ""


def _setting_value(ctrl: HarnessController, ts: TuiState, path: str):
    if path in ts.pending_edits:
        return ts.pending_edits[path]
    return _get_nested(ctrl.cfg, path, "")


def _panel_stream(ctrl: HarnessController, ts: TuiState, width: int, height: int, pal: dict) -> list[str]:
    age = ctrl._live_age
    if ctrl._live_raw and age is not None and age < 15:
        title = "STREAM · live"
    elif ctrl._live_raw and age is not None:
        title = f"STREAM · {_fmt_dur(age)} ago"
    else:
        title = "STREAM"
    p = _Panel(title, width, pal)
    inner_h = max(1, height - 2)
    if inner_h >= 6 and ctrl._live_raw:
        p.add(_sty(_fit_width("생각┆ 출력▎ 명령» 결과← PEER@  (n:Task /:Mem j/k:Scroll)", p.inner), pal, "faint"), p.inner)
        inner_h -= 1
    if ctrl._live_raw:
        rows = _stream_rows(_parse_stream_sections(ctrl._live_raw.rstrip("\n")), p.inner, pal)
    else:
        evs = list(ctrl._events)
        rows = []
        for e in evs:
            rows.append((_sty(_fit_width(f"@@{e['kind']} {e['label']}", p.inner), pal, "cyan"), p.inner))
            for bl in str(e.get("body") or "").splitlines()[:2]:
                rows.append((_sty(_fit_width("  " + bl, p.inner), pal, "mid"), p.inner))
        if not rows:
            rows = [(_sty(_fit_width("(대기 중 — 'n' 작업 실행 / live-output 자동 표시)", p.inner), pal, "mid"), p.inner)]
    end_idx = max(0, len(rows) - ts.scroll)
    start_idx = max(0, end_idx - inner_h)
    for st, pw in rows[start_idx:end_idx]:
        p.add(st, pw)
    return p.render(height)


def _panel_agent(s: dict, width: int, height: int, pal: dict) -> list[str]:
    p = _Panel("AGENT · qwen harness", width, pal)
    st = s["status"]
    todos = s["todos"]
    x = s["stats"]
    if not st or (not st.get("task_id") and st.get("phase") == "idle" and not x.get("tool_calls")):
        p.text("하네스 대기 중 (작업 시작 시 표시)", "mid")
        return p.render(height)
    title = str(st.get("title") or "").replace("\n", " ")[:56]
    p.kv("작업", f"#{st.get('task_id')} {title}")
    tier = f" · {st['step_tier']}" if st.get("step_tier") else ""
    th_s = ""
    if st.get("think_mode") == "auto" and st.get("think_level"):
        th_s = f" · auto→{st['think_level']}"
    elif st.get("think_level"):
        th_s = f" · think={st['think_level']}"
    p.kv("단계", f"{st.get('phase')} · step {st.get('step',0)}/{st.get('max_steps',0)}{tier}{th_s} · {_fmt_dur(st.get('elapsed_s'))}")
    if todos:
        done = sum(1 for t in todos if t.get("done"))
        cur = next((str(t.get("text") or "") for t in todos if not t.get("done")), "완료")
        p.kv("todo", f"{done}/{len(todos)} · {cur[:46]}")
    sc = s.get("scratch") or {}
    p.kv("원장/도구", f"P:{'O' if sc.get('plan') else 'X'} H:{len(sc.get('hypotheses') or [])} E:{len(sc.get('evidence') or [])} V:{len(sc.get('verifications') or [])} · call {x.get('tool_calls',0)} err {x.get('failures',0)}")
    p.kv("토큰/압축", f"{_fmt_int(x.get('prompt_tokens'))}+{_fmt_int(x.get('completion_tokens'))} · mask {x.get('mask_events',0)} cmp {x.get('compactions',0)}")
    for item in (st.get("recent_tools") or [])[-3:]:
        mark = "ok" if item.get("ok") else "ERR"
        ck = "mid" if item.get("ok") else "err"
        p.text(f"{item.get('at','')} {item.get('tool')} [{mark}] {str(item.get('summary',''))[:50]}", ck)
    return p.render(height)


def _panel_slot(tel: dict, width: int, height: int, pal: dict) -> list[str]:
    p = _Panel("SLOT / KV CACHE", width, pal)
    if not tel.get("online"):
        p.text(f"오프라인 ({tel.get('error') or 'no connection'})", "mid")
        return p.render(height)
    slots_list = tel.get("slots") or []
    if len(slots_list) >= 2:
        for sl in slots_list[:3]:
            st_l = "생성" if sl.get("processing") else "대기"
            used_l = int(sl.get("prompt") or 0) + int(sl.get("decoded") or 0)
            kv_l = f"{sl['kv_hit_pct']:.0f}%" if sl.get("kv_hit_pct") is not None else "-"
            p.kv(f"S{sl.get('id', 0)}", f"{st_l} #{sl.get('task')} · {_fmt_int(used_l)}/{_fmt_int(sl.get('n_ctx') or tel.get('n_ctx'))} · KV {kv_l}", label_w=4)
        return p.render(height)
    slot = tel.get("slot") or {}
    params = slot.get("params") or {}
    state = "생성 중" if slot.get("processing") else "대기"
    p.kv("상태", f"{state} · task {slot.get('task')} · 경과 {_fmt_dur(tel.get('elapsed_s'))}")
    kv_s = f" · KV hit {tel['kv_hit_pct']:.1f}%" if tel.get("kv_hit_pct") is not None else ""
    p.kv("프롬프트", f"{_fmt_int(slot.get('prompt'))} tok (처리 {_fmt_int(slot.get('processed'))} · 캐시 {_fmt_int(slot.get('cache'))}){kv_s}")
    rem = slot.get("remain")
    p.kv("생성", f"{_fmt_int(slot.get('decoded'))} tok" + (f" · 남음 {_fmt_int(rem)}" if rem is not None and rem >= 0 else ""))
    if tel.get("n_ctx"):
        pct = float(tel.get("ctx_pct") or 0.0)
        bw = max(8, p.inner - 12 - 22)
        p.add(
            _sty(_fit_width("컨텍스트", 12), pal, "dim")
            + _bar(pct, bw, pal, "warn" if pct >= 72 else "ok")
            + _sty(f" {pct:4.1f}% {_fmt_int(tel.get('ctx_used'))}/{_fmt_int(tel['n_ctx'])}", pal, "mid"),
        )
    samp = []
    for lb, k, fmt in (("temp", "temperature", "{:.2f}"), ("top_p", "top_p", "{:.2f}"), ("top_k", "top_k", "{:.0f}")):
        if params.get(k) is not None:
            samp.append(f"{lb} {fmt.format(params[k])}")
    if params.get("n_predict") is not None:
        samp.append(f"max {_fmt_int(params['n_predict'])}")
    if samp:
        p.kv("샘플링", " · ".join(samp))
    return p.render(height)


def _panel_last_llm(tel: dict, width: int, height: int, pal: dict) -> list[str]:
    p = _Panel("LAST LLM / MTP", width, pal)
    lt = tel.get("last_task") or {}
    ses = tel.get("session") or {}
    if lt.get("pp_tps") is not None or lt.get("ev_tps") is not None:
        p.kv("프롬프트", f"{(lt.get('pp_tps') or 0):.0f} t/s ({_fmt_int(lt.get('pp_tokens'))} tok · {(lt.get('pp_ms') or 0)/1000:.2f}s)")
        p.kv("생성 평가", f"{(lt.get('ev_tps') or 0):.1f} t/s ({_fmt_int(lt.get('ev_tokens'))} tok · {(lt.get('ev_ms') or 0)/1000:.2f}s)")
    if lt.get("total_ms") is not None:
        p.kv("총 시간", f"{lt['total_ms']/1000:.2f}s ({_fmt_int(lt.get('total_tokens'))} tok)")
    if lt.get("draft_acc") is not None:
        p.kv("MTP draft", f"{lt['draft_acc']*100:.1f}% ({_fmt_int(lt.get('draft_ok'))}/{_fmt_int(lt.get('draft_gen'))} · mean {lt.get('draft_mean',0):.2f})")
    if lt.get("graphs_reused") is not None:
        p.kv("그래프", f"재사용 {_fmt_int(lt['graphs_reused'])} · realloc {_fmt_int(lt.get('reallocs'))}")
    acc_avg = ses.get("accept_avg_pct")
    p.kv("세션", f"{ses.get('tasks_done',0)}건 · {_fmt_int(ses.get('tokens_done'))} tok" + (f" · MTP {acc_avg:.1f}%" if acc_avg is not None else "") + f" · {_fmt_dur(ses.get('uptime_s'))}")
    if tel.get("n_params"):
        p.kv("모델", f"{tel['n_params']/1e9:.1f}B" + (f" · {_fmt_gb(tel.get('model_size'))}" if tel.get("model_size") else ""))
    return p.render(height)


def _panel_throughput(tel: dict, width: int, height: int, pal: dict) -> list[str]:
    p = _Panel("THROUGHPUT · 생성/프롬프트 t/s", width, pal)
    ser = tel.get("series") or {}
    tg_st = (tel.get("stats") or {}).get("tg") or {}
    pp_st = (tel.get("stats") or {}).get("pp") or {}
    slot = tel.get("slot") or {}
    graph_rows = max(2, height - 4)
    gw = max(8, p.inner - 5)
    tg_win = [float(v) for v in (ser.get("tg") or [])[-gw:] if v is not None]
    vmax = max(20.0, max(tg_win or [0.0]) * 1.15)
    graph, hi = _area_graph(ser.get("tg") or [], gw, graph_rows, vmax=vmax)
    for i, ln in enumerate(graph):
        lb = f"{hi:4.0f}" if i == 0 else ("    " if i < graph_rows - 1 else "   0")
        p.add(_sty(ln, pal, "cyan") + " " + _sty(lb, pal, "dim"), gw + 5)

    # Row 1: Generation speed (single guaranteed line, never wrapped/clipped)
    if tel.get("tg_show") is not None:
        tg_lead = f"{tel['tg_show']:5.1f} t/s"
    elif slot.get("processing") and tel.get("pp_show") is not None:
        tg_lead = "prefill…"
    elif slot.get("processing") and tel.get("tg_last") is not None:
        tg_lead = f"run ({tel['tg_last']:.1f})"
    elif slot.get("processing"):
        tg_lead = "running…"
    elif tel.get("tg_last") is not None:
        tg_lead = f"last {tel['tg_last']:.1f}"
    else:
        tg_lead = "-"
    avg_s = f"{tg_st['avg']:.1f}" if tg_st.get("avg") is not None else "-"
    p95_s = f"{tg_st['p95']:.1f}" if tg_st.get("p95") is not None else "-"
    max_s = f"{tel.get('tg_max', 0):.1f}" if (tel.get("tg_max") or 0) > 0 else "-"
    tg_line = f"{tg_lead} · avg {avg_s} · p95 {p95_s} · max {max_s}"
    p.add(_sty(_fit_width("생성", 5), pal, "dim") + _sty(_fit_width(tg_line, max(4, p.inner - 5)), pal, "fg"), p.inner)

    # Row 2: Prompt prefill speed + full-width green sparkline
    pp_cur = f"{tel['pp_show']:.0f}" if tel.get("pp_show") is not None else (f"{tel['pp_last']:.0f}" if tel.get("pp_last") is not None else "-")
    pp_avg = f"/{pp_st['avg']:.0f}" if pp_st.get("avg") is not None else ""
    pp_lbl = _fit_width(f"프롬 {pp_cur}{pp_avg} t/s ", 21)
    pw = max(6, p.inner - _disp_width(pp_lbl))
    p.add(_sty(pp_lbl, pal, "dim") + _sty(_spark(ser.get("pp") or [], pw), pal, "ok"), _disp_width(pp_lbl) + pw)
    return p.render(height)


def _panel_kv_mtp_trends(tel: dict, width: int, height: int, pal: dict) -> list[str]:
    p = _Panel("KV CACHE · MTP · CTX 트렌드", width, pal)
    ser = tel.get("series") or {}
    lw = 10
    sw = max(8, p.inner - lw - 13)
    kv_now = tel.get("kv_hit_pct")
    kv_avg = ((tel.get("stats") or {}).get("kv_hit") or {}).get("avg")
    kv_s = f" {(kv_now if kv_now is not None else 0):4.1f}%/{(kv_avg if kv_avg is not None else 0):.0f}%"
    p.add(
        _sty(_fit_width("KV hit", lw), pal, "dim")
        + _sty(_spark(ser.get("kv_hit") or [], sw, vmax=100.0), pal, "cyan")
        + _sty(kv_s, pal, "mid"),
    )
    ses = tel.get("session") or {}
    mtp_now = ses.get("accept_avg_pct")
    if height >= 4:
        p.add(
            _sty(_fit_width("MTP acc", lw), pal, "dim")
            + _sty(_spark(ser.get("draft_acc") or [], sw, vmax=100.0), pal, "pur")
            + _sty(f" {(mtp_now if mtp_now is not None else 0):4.1f}%", pal, "mid"),
        )
    if height >= 5:
        ctx_now = float(tel.get("ctx_pct") or 0.0)
        p.add(
            _sty(_fit_width("CTX occ", lw), pal, "dim")
            + _sty(_spark(ser.get("ctx_pct") or [], sw, vmax=100.0), pal, "warn" if ctx_now >= 72 else "ok")
            + _sty(f" {ctx_now:4.1f}%", pal, "mid"),
        )
    return p.render(height)


def _panel_gpu(tel: dict, width: int, height: int, pal: dict) -> list[str]:
    p = _Panel("GPU / VRAM", width, pal)
    sysi = tel.get("sys") or {}
    ser = tel.get("series") or {}
    lw = 10
    bw = max(8, p.inner - lw - 5)
    util = sysi.get("gpu_util")
    proc_lbl = "ferrum" if (sysi.get("proc_name") == "ferrum" or tel.get("server_engine") == "ferrum") else "llama"
    p.add(_sty(_fit_width(f"{proc_lbl} GPU", lw), pal, "dim") + _bar(util, bw, pal, "warn") + _sty(f" {util:3.0f}%" if util is not None else "   -", pal, "fg"))
    gr = max(1, height - 6)
    graph, _ = _area_graph(ser.get("gpu") or [], bw, gr, vmax=100.0)
    for ln in graph:
        p.add((" " * lw) + _sty(ln, pal, "warn"), lw + bw)
    if sysi.get("vram_ded") is not None and sysi.get("vram_total"):
        pct = min(100.0, sysi["vram_ded"] * 100.0 / sysi["vram_total"])
        p.add(_sty(_fit_width("VRAM", lw), pal, "dim") + _bar(pct, bw, pal, "err" if pct >= 90 else "cyan") + _sty(f" {pct:3.0f}%", pal, "fg"))
        p.kv("", f"{_fmt_gb(sysi['vram_ded'])}/{_fmt_gb(sysi['vram_total'])} 전용" + (f" · 공유 {_fmt_gb(sysi['vram_shared'])}" if sysi.get("vram_shared") is not None else ""), label_w=lw)
    temp_s = f"{sysi['gpu_temp']:.0f}°C" if sysi.get("gpu_temp") is not None else "n/a"
    extra = []
    if sysi.get("gpu_power") is not None:
        extra.append(f"{sysi['gpu_power']:.0f}W")
    if sysi.get("gpu_fan") is not None:
        extra.append(f"{sysi['gpu_fan']:.0f}rpm")
    p.kv("온도", temp_s + (" · " + " · ".join(extra) if extra else "") + (f" ({sysi.get('temp_note')})" if sysi.get("gpu_temp") is None and sysi.get("temp_note") else ""), label_w=lw)
    return p.render(height)


def _panel_cpu_ram(tel: dict, width: int, height: int, pal: dict) -> list[str]:
    p = _Panel("CPU / CORES / RAM / IO", width, pal)
    sysi = tel.get("sys") or {}
    ser = tel.get("series") or {}
    lw = 10
    bw = max(8, p.inner - lw - 5)
    ct = sysi.get("cpu_total")
    p.add(_sty(_fit_width("CPU 전체", lw), pal, "dim") + _bar(ct, bw, pal, "ok") + _sty(f" {ct:3.0f}%" if ct is not None else "   -", pal, "fg"))
    inner_h = max(1, height - 2)
    cores = sysi.get("cores") or []
    if cores:
        rows = 2 if inner_h >= 10 else 1
        per = max(1, (len(cores) + rows - 1) // rows)
        cell = max(2, (bw - (per - 1)) // per)
        rem = max(0, bw - (cell * per + per - 1))
        gaps = [1 + (1 if i < rem else 0) for i in range(max(0, per - 1))]
        for r in range(rows):
            chunk = cores[r * per:(r + 1) * per]
            if not chunk:
                continue
            row_s = _sty(_fit_width("코어" if r == 0 else "", lw), pal, "dim")
            row_w = lw
            for i, cv in enumerate(chunk):
                if i:
                    g = gaps[i - 1]
                    row_s += " " * g
                    row_w += g
                row_s += _bar(cv, cell, pal, "ok")
                row_w += cell
            p.add(row_s, row_w)
    if inner_h >= 9:
        p.add(_sty(_fit_width("CPU 기록", lw), pal, "dim") + _sty(_spark(ser.get("cpu") or [], bw, vmax=100.0), pal, "ok"), lw + bw)
    proc_lbl = "ferrum" if (sysi.get("proc_name") == "ferrum" or tel.get("server_engine") == "ferrum") else "llama"
    l_cpu = f"{sysi['llama_cpu']:.0f}%" if sysi.get("llama_cpu") is not None else "-"
    p.kv(proc_lbl, f"CPU {l_cpu}" + (f" · pid {sysi['llama_pid']}" if sysi.get("llama_pid") else "") + (f" · {_fmt_dur(sysi.get('llama_elapsed'))}" if sysi.get("llama_elapsed") else ""), label_w=lw)
    if sysi.get("ram_total"):
        used = sysi["ram_total"] - (sysi.get("ram_avail") or 0.0)
        pct = min(100.0, used * 100.0 / sysi["ram_total"])
        p.add(_sty(_fit_width("RAM", lw), pal, "dim") + _bar(pct, bw, pal, "err" if pct >= 92 else "cyan") + _sty(f" {pct:3.0f}%", pal, "fg"))
        p.kv("", f"{_fmt_gb(used)}/{_fmt_gb(sysi['ram_total'])} · 여유 {_fmt_gb(sysi.get('ram_avail'))}" + (f" · 커밋 {sysi['committed_pct']:.0f}%" if sysi.get("committed_pct") is not None else ""), label_w=lw)
    if sysi.get("llama_ws") is not None:
        p.kv("메모리", f"WS {_fmt_gb(sysi['llama_ws'])}" + (f" · Priv {_fmt_gb(sysi['llama_private'])}" if sysi.get("llama_private") is not None else ""), label_w=lw)
    io_parts = []
    if sysi.get("disk_r") is not None:
        io_parts.append(f"R {_fmt_rate(sysi['disk_r'])} W {_fmt_rate(sysi.get('disk_w'))}")
    if sysi.get("net_bps") is not None:
        io_parts.append(f"Net {_fmt_rate(sysi['net_bps'])}")
    if io_parts:
        p.kv("IO", " · ".join(io_parts), label_w=lw)
    return p.render(height)


def _render_compact_dash(s: dict, width: int, height: int, pal: dict) -> list[str]:
    tel = s.get("telemetry") or {}
    slot = tel.get("slot") or {}
    sysi = tel.get("sys") or {}
    ser = tel.get("series") or {}
    lines: list[str] = []
    tg = f"{tel['tg_show']:.1f} t/s" if tel.get("tg_show") is not None else "-"
    lines.append(_sty(_fit_width(f"{'BUSY' if slot.get('processing') else 'IDLE'} · task {slot.get('task')} · {tg} · KV {tel.get('kv_hit_pct') or '-'}%", width), pal, "fg"))
    lines.append(_sty(_fit_width(f"prompt {_fmt_int(slot.get('prompt'))} · dec {_fmt_int(slot.get('decoded'))} tok · ctx {tel.get('ctx_pct') or 0:.0f}%", width), pal, "mid"))
    lines.append(_sty(_spark(ser.get("tg") or [], width), pal, "cyan"))
    lines.append(_sty(_fit_width(f"GPU {sysi.get('gpu_util') or '-'}% · VRAM {_fmt_gb(sysi.get('vram_ded'))} · CPU {sysi.get('cpu_total') or '-'}%", width), pal, "mid"))
    return lines[:max(1, height)]


def render_tui_frame(ctrl: HarnessController, ts: TuiState, width: int = 120, height: int = 36,
                     plain: bool = False) -> str:
    w = max(60, int(width))
    h = max(18, int(height))
    pal = _THEMES["plain"] if plain else _THEMES.get(ts.theme, _THEMES["color"])
    s = ctrl.get_state(probe=False)
    tel = s.get("telemetry") or {}
    sv = s["server"]
    st = s["status"]
    slot = tel.get("slot") or {}
    online = bool(tel.get("online") or sv.get("healthy"))
    lines: list[str] = []

    # Header line
    clock = time.strftime("%H:%M:%S")
    sctl = s.get("server_ctl") or {}
    eng = tel.get("server_engine") or sctl.get("provider") or "llama.cpp"
    s_act = sctl.get("action") or ""
    if s_act == "starting":
        badge_txt = f" STARTING {eng} {sctl.get('elapsed_s', 0):.0f}s "
        badge = _sty(badge_txt, pal, "rev", "warn")
    elif s_act == "stopping":
        badge_txt = " STOPPING… "
        badge = _sty(badge_txt, pal, "rev", "warn")
    elif s_act == "switching":
        badge_txt = f" SWITCH→{sctl.get('target') or eng} {sctl.get('elapsed_s', 0):.0f}s "
        badge = _sty(badge_txt, pal, "rev", "warn")
    elif not online:
        badge_txt = " OFFLINE (o:켜기) "
        badge = _sty(badge_txt, pal, "rev", "err")
    elif s["running"]:
        badge_txt = " AGENT RUN "
        badge = _sty(badge_txt, pal, "rev", "warn")
    elif slot.get("processing"):
        badge_txt = " PROCESSING "
        badge = _sty(badge_txt, pal, "rev", "ok")
    else:
        badge_txt = " IDLE "
        badge = _sty(badge_txt, pal, "bold")
    model = tel.get("model") or sv.get("model") or "offline"
    meta_parts = [f"[{eng}]"]
    if tel.get("ftype"):
        meta_parts.append(str(tel["ftype"]))
    n_ctx = tel.get("n_ctx") or sv.get("n_ctx")
    if n_ctx:
        meta_parts.append(f"ctx {_fmt_int(n_ctx)}")
    meta_parts.append(f"slots {tel.get('total_slots') or sv.get('total_slots') or 1}")
    if tel.get("tg_show") is not None:
        tg_txt = f"{tel['tg_show']:.1f} t/s"
    elif slot.get("processing") and tel.get("pp_show") is not None:
        tg_txt = f"pp {tel['pp_show']:.0f} t/s"
    elif tel.get("tg_last") is not None:
        tg_txt = f"last {tel['tg_last']:.1f} t/s"
    else:
        tg_txt = "- t/s"
    kv_txt = f"KV {tel['kv_hit_pct']:.0f}%" if tel.get("kv_hit_pct") is not None else "KV -"
    hdr_left = f" QWEN-HARNESS · DASH v{s['version']}  {model}  {' · '.join(meta_parts)} "
    hdr_right = f" {tg_txt} · {kv_txt} · {clock} "
    gap = max(1, w - _disp_width(hdr_left) - _disp_width(badge_txt) - _disp_width(hdr_right))
    lines.append(pal["hdr"] + _clip(hdr_left, w) + badge + (" " * gap) + _clip(hdr_right, max(0, w - _disp_width(hdr_left) - _disp_width(badge_txt))) + pal["rst"] + pal["bg"] + pal["fg"])

    # Tab bar
    tab_names = ("[1] Live Dash", "[2] Workspace", "[3] Statistics", "[4] Settings")
    tb = " ".join(
        _sty(f" {nm} ", pal, "rev", "bold") if i == ts.tab else _sty(f" {nm} ", pal, "dim")
        for i, nm in enumerate(tab_names)
    )
    rss_s = f"RSS {s['rss_mb']:.0f}MB" if s.get("rss_mb") is not None else "RSS -"
    paused_s = " [PAUSED]" if s.get("paused") else ""
    live_th = (
        f"auto→{st['think_level']}({st.get('think_reason','')[:12]})"
        if st.get("think_mode") == "auto" and st.get("think_level") and st.get("phase") not in ("idle", None)
        else ts.think
    )
    tb_right = f"think={live_th} mode={ts.mode} {ts.theme} {rss_s}{paused_s} "
    tb_plain_l = sum(_disp_width(f" {nm} ") + 1 for nm in tab_names)
    lines.append(tb + (" " * max(1, w - tb_plain_l - _disp_width(tb_right))) + _sty(tb_right, pal, "mid"))

    body_h = h - 4  # header + tabs + sep + footer
    lines.append(_sty("─" * w, pal, "border"))

    if ts.tab == 0:
        if w < 76 or body_h < 18:
            lines.extend(_render_compact_dash(s, w, body_h, pal))
        else:
            lw = int(w * 0.54)
            rw = w - lw - 1
            slot_h = 7 if body_h >= 24 else 6
            last_h = 8 if body_h >= 30 else 6
            has_agent = bool(st.get("task_id") or (s.get("stats") or {}).get("tool_calls"))
            agent_h = (9 if body_h >= 29 else 7) if has_agent else 4
            out_h = body_h - slot_h - agent_h - last_h
            if out_h < 7:
                need = 7 - out_h
                take_l = min(need, max(0, last_h - 5))
                last_h -= take_l
                need -= take_l
                take_a = min(need, max(0, agent_h - 4))
                agent_h -= take_a
                out_h += take_l + take_a
            cpu_h = max(8, min(12, body_h - 16))
            kvm_h = 5 if body_h >= 28 else 4
            gpu_h = max(6, min(10, (body_h - cpu_h - kvm_h) // 2))
            thr_h = max(6, body_h - cpu_h - kvm_h - gpu_h)
            if thr_h + kvm_h + gpu_h + cpu_h > body_h:
                cpu_h = max(6, cpu_h - (thr_h + kvm_h + gpu_h + cpu_h - body_h))

            left = (
                _panel_stream(ctrl, ts, lw, out_h, pal)
                + _panel_agent(s, lw, agent_h, pal)
                + _panel_slot(tel, lw, slot_h, pal)
                + _panel_last_llm(tel, lw, last_h, pal)
            )
            right = (
                _panel_throughput(tel, rw, thr_h, pal)
                + _panel_kv_mtp_trends(tel, rw, kvm_h, pal)
                + _panel_gpu(tel, rw, gpu_h, pal)
                + _panel_cpu_ram(tel, rw, cpu_h, pal)
            )
            for i in range(body_h):
                l_ln = left[i] if i < len(left) else (" " * lw)
                r_ln = right[i] if i < len(right) else (" " * rw)
                lines.append(l_ln + " " + r_ln)
    elif ts.tab == 1:
        lw = max(34, int(w * 0.58))
        rw = w - lw - 1
        left = _panel_stream(ctrl, ts, lw, body_h, pal)
        todo_h = max(6, min(12, body_h // 3))
        ans_h = body_h - todo_h
        tp = _Panel("TODOS / LEDGER", rw, pal)
        for t in (s["todos"] or [])[:max(1, todo_h - 4)]:
            tp.text(f"{'[x]' if t.get('done') else '[ ]'} {t.get('text','')}", "dim" if t.get("done") else "fg")
        if not s["todos"]:
            tp.text("(todo 없음)", "mid")
        sc = s.get("scratch") or {}
        tp.kv("원장", f"plan={'O' if sc.get('plan') else 'X'} hyp={len(sc.get('hypotheses') or [])} ev={len(sc.get('evidence') or [])} ver={len(sc.get('verifications') or [])} ref={len(sc.get('reflections') or [])}", label_w=6)
        ap = _Panel("LATEST ANSWER / MEMORY", rw, pal)
        if s.get("memory_result"):
            ap.text("[Memory Search]", "cyan")
            for ml in str(s["memory_result"]).splitlines()[:5]:
                ap.text(ml, "mid")
        ans = s["last_error"] or s["last_answer"] or "(idle)"
        for al in _wrap_text(ans, ap.inner)[:max(1, ans_h - 4)]:
            ap.text(al, "err" if s["last_error"] else "fg")
        right = tp.render(todo_h) + ap.render(ans_h)
        for i in range(body_h):
            lines.append((left[i] if i < len(left) else " " * lw) + " " + (right[i] if i < len(right) else " " * rw))
    elif ts.tab == 2:
        lw = max(36, int(w * 0.52))
        rw = w - lw - 1
        ser = tel.get("series") or {}
        st_tel = tel.get("stats") or {}
        inf_h = max(11, body_h - 10)
        rt_h = body_h - inf_h
        ip = _Panel("INFERENCE · MTP · KV GRAPHS", lw, pal)
        tg_st = st_tel.get("tg") or {}
        pp_st = st_tel.get("pp") or {}
        gw = max(8, ip.inner - 5)
        gh = max(2, min(5, (inf_h - 8) // 2 + 2))
        tg_win = [float(v) for v in (ser.get("tg") or [])[-gw:] if v is not None]
        tg_max = max(20.0, max(tg_win or [0.0]) * 1.15)
        g_tg, hi_tg = _area_graph(ser.get("tg") or [], gw, gh, vmax=tg_max)
        tg_cur_lbl = f"{tel['tg_show']:.1f}" if tel.get("tg_show") is not None else (f"last {tel['tg_last']:.1f}" if tel.get("tg_last") is not None else "-")
        ip.text(f"Gen t/s  {tg_cur_lbl} avg={tg_st.get('avg') or '-'} p50={tg_st.get('p50') or '-'} p95={tg_st.get('p95') or '-'} max={tg_st.get('max') or '-'}", "cyan")
        for i, gl in enumerate(g_tg):
            ip.add(_sty(gl, pal, "cyan") + " " + _sty(f"{hi_tg:4.0f}" if i == 0 else "    ", pal, "dim"), gw + 5)
        pp_lbl = f"{tel['pp_show']:.0f}" if tel.get("pp_show") is not None else (f"{tel['pp_last']:.0f}" if tel.get("pp_last") is not None else "-")
        pp_avg_lbl = f"/{pp_st['avg']:.0f}" if pp_st.get("avg") is not None else ""
        pp_meta = _fit_width(f" {pp_lbl}{pp_avg_lbl}", 10)
        sw = max(8, ip.inner - 13)
        sw_pp = max(6, sw - _disp_width(pp_meta))
        ip.add(_sty(_fit_width("Prefill t/s", 12), pal, "dim") + _sty(_spark(ser.get("pp") or [], sw_pp), pal, "ok") + _sty(pp_meta, pal, "mid"))
        ip.add(_sty(_fit_width("MTP draft %", 12), pal, "dim") + _sty(_spark(ser.get("draft_acc") or [], sw, vmax=100.0), pal, "pur"))
        ip.add(_sty(_fit_width("KV hit %", 12), pal, "dim") + _sty(_spark(ser.get("kv_hit") or [], sw, vmax=100.0), pal, "cyan"))
        ip.add(_sty(_fit_width("Context %", 12), pal, "dim") + _sty(_spark(ser.get("ctx_pct") or [], sw, vmax=100.0), pal, "warn"))

        rp = _Panel("RECENT LLM TASKS", lw, pal)
        rt_list = tel.get("recent_tasks") or []
        if rt_list:
            rp.text(f"{'#Task':<8} {'PP tok@t/s':<14} {'TG tok@t/s':<14} {'MTP%':<6} {'Sec'}", "dim")
            for t in rt_list[:max(1, rt_h - 3)]:
                pp_s = f"{t.get('pp_tokens') or '-'}@{t.get('pp_tps') or '-'}"
                tg_s = f"{t.get('ev_tokens') or '-'}@{t.get('ev_tps') or '-'}"
                mp_s = f"{t['draft_pct']:.0f}%" if t.get("draft_pct") is not None else "-"
                rp.text(f"{str(t.get('task')):<8} {pp_s:<14} {tg_s:<14} {mp_s:<6} {t.get('total_s') or '-'}", "fg")
        else:
            rp.text("(no completed tasks in server log yet)", "mid")

        x = s["stats"]
        eff = s.get("efficiency") or {}
        lr = s["learning"]
        ex_h = max(7, min(9, body_h // 3))
        tb_h = max(6, min(9, body_h // 3))
        rl_h = body_h - ex_h - tb_h
        ep = _Panel("Execution & Tool Stats", rw, pal)
        ep.kv("Tools", f"{x.get('tool_calls',0)} (1st {eff.get('first_try_rate',0)}% · retry {x.get('retry_ok',0)} · err {x.get('failures',0)})", label_w=8)
        ep.kv("Tokens", f"in {_fmt_int(x.get('prompt_tokens'))} + out {_fmt_int(x.get('completion_tokens'))} · mask {eff.get('mask_saved_kb',0)}KB", label_w=8)
        ep.kv("Quality", f"gate {x.get('gate_rejections',0)} · critic {x.get('critic_rounds',0)} (rev {x.get('critic_revisions',0)}) · res {x.get('resumes',0)}", label_w=8)
        ep.kv("Infra", f"SSH mux {eff.get('ssh_mux_hit_pct',0)}% · Web T1 {eff.get('web_light_pct',0)}% · sub {x.get('subagent_runs',0)}", label_w=8)

        tp = _Panel("PER-TOOL BREAKDOWN", rw, pal)
        tb_rows = s.get("tool_breakdown") or []
        if tb_rows:
            mx_c = max(1, tb_rows[0]["calls"])
            bw_t = max(6, tp.inner - 26)
            for row in tb_rows[:max(1, tb_h - 2)]:
                nm = _fit_width(row["tool"], 14)
                fk = "warn" if row["err"] > 0 else "cyan"
                cnt_s = f" {row['calls']:>3}({row['err']}e)"
                tp.add(_sty(nm, pal, "fg") + _horiz_bar(row["calls"], mx_c, bw_t, pal, fk) + _sty(cnt_s, pal, "err" if row["err"] > 0 else "mid"))
        else:
            tp.text("(no tool calls recorded yet)", "mid")

        lp = _Panel(f"Internal RL & RSI (ep={lr.get('total_episodes',0)} · gen={lr.get('rsi_generation',0)} · LTM={lr.get('ltm_count',0)})", rw, pal)
        r_ser = lr.get("reward_series") or []
        if r_ser:
            norm_r = [max(0.0, min(100.0, (v + 1.0) * 50.0)) for v in r_ser]
            lp.add(_sty(_fit_width("Reward", 8), pal, "dim") + _sty(_spark(norm_r, max(6, lp.inner - 24), vmax=100.0), pal, "ok") + _sty(f" pass {lr.get('pass_rate',0):.0f}%", pal, "mid"))
        for a in (lr.get("arms") or [])[:3]:
            lp.text(f"  {a['context']:<12} {a['tactic']:<18} n={a['n']} Q={a['q']:+.2f}", "mid")
        if s.get("doctor_text"):
            lp.text("[Doctor] " + s["doctor_text"].splitlines()[0][:lp.inner - 9], "cyan")
        ft_sum = s.get("finetune") or {}
        if ft_sum:
            lp.text(f"[Fine-Tuning Dataset] gold={ft_sum.get('sft_gold',0)} silver={ft_sum.get('sft_silver',0)} dpo={ft_sum.get('dpo_pairs',0)} grpo={ft_sum.get('grpo_prompts',0)}", "ok")
        bm_models = ((s.get("benchmark") or {}).get("models") or [])
        if bm_models:
            lp.text("[Model Benchmark]", "cyan")
            for bm in bm_models[:3]:
                lp.text(f"  {bm['model_key'][:18]:<18} r={bm['runs']} ok={bm['completion_rate_pct']:.0f}% tg={bm['tg_tps_p50'] or '-'} mtp={bm['mtp_accept_avg_pct'] or '-'}%", "fg")
        else:
            for r in (lr.get("rules") or [])[:2]:
                lp.text(f"  [{r['id']} {r['fitness']:+.2f}] {r['rule']}", "dim")

        left = ip.render(inf_h) + rp.render(rt_h)
        right = ep.render(ex_h) + tp.render(tb_h) + lp.render(rl_h)
        for i in range(body_h):
            lines.append((left[i] if i < len(left) else " " * lw) + " " + (right[i] if i < len(right) else " " * rw))
    else:
        sp = _Panel(f"SETTINGS ({ctrl.cfg_path or 'defaults'})", w, pal)
        rows = SETTINGS_SCHEMA
        inner_h = max(1, body_h - 2)
        start_idx = max(0, min(ts.sel_setting - inner_h // 2, max(0, len(rows) - inner_h)))
        for i in range(inner_h):
            idx = start_idx + i
            if idx >= len(rows):
                break
            path, label, _, _, group = rows[idx]
            val = _setting_value(ctrl, ts, path)
            dirty = "*" if path in ts.pending_edits else " "
            row_txt = f"{dirty} [{group[:12]:<12}] {label:<24} = {val}"
            if idx == ts.sel_setting:
                sp.add(_sty(_fit_width(row_txt, sp.inner), pal, "rev", "bold"), sp.inner)
            else:
                sp.add(_sty(_fit_width(row_txt, sp.inner), pal, "fg" if dirty == " " else "warn"), sp.inner)
        lines.extend(sp.render(body_h))

    # Footer
    if ts.input_mode == "prompt":
        foot = f"TASK> {ts.input_buf}_   (Enter=run, Esc=cancel)"
    elif ts.input_mode == "setting":
        foot = f"EDIT {ts.input_key}> {ts.input_buf}_   (Enter=apply, Esc=cancel)"
    elif ts.input_mode == "memory":
        foot = f"MEMORY SEARCH> {ts.input_buf}_   (Enter=search, Esc=cancel)"
    elif ts.tab == 0:
        foot = f"o:On/Off  f:Engine  n:Task  /:Mem  x:Cancel  p:Pause  r:Reset  v:Theme  +/-:{s.get('interval_s',1.0):.1f}s  Tab/1-4  q:Quit"
    elif ts.tab == 1:
        foot = "o:On/Off  f:Engine  n:Task  /:Mem  x:Cancel  c:Clear  m:Mode  t:Think  j/k:Scroll  v:Theme  Tab/1-4  q:Quit"
    elif ts.tab == 2:
        foot = "o:On/Off  f:Engine  d:Doctor  e:Evolve  b:Bench  r:Refresh  0:ResetGraphs  p:Pause  v:Theme  Tab/1-4  q:Quit"
    else:
        foot = "o:On/Off  f:Engine  j/k:Move  Enter/Space:Edit  s:Save  R:Reload  v:Theme  Tab/1-4  q:Quit"
    if ts.notice and not ts.input_mode:
        foot = f"{ts.notice} | {foot}"
    lines.append(_sty(_fit_width(" " + foot, w), pal, "dim"))

    if plain:
        return "\n".join(_strip_ansi(ln) for ln in lines[:h])
    buf = "\x1b[H" + pal["bg"] + pal["fg"]
    buf += "\x1b[K\r\n".join(lines[:h])
    buf += "\x1b[K\x1b[J" + pal["rst"]
    return buf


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
            elif mode == "memory" and val:
                ctrl.search_memory(val)
                ts.tab = 1
                ts.notice = f"memory: {val[:24]}"
            elif mode == "setting" and target_key:
                ts.pending_edits[target_key] = val
                ts.notice = f"staged {target_key}={val} (press 's' to save)"
        elif key == "BS":
            ts.input_buf = ts.input_buf[:-1]
        elif len(key) == 1 and key >= " ":
            ts.input_buf += key
        return True

    # Global hotkeys
    if key in ("q", "CTRL_C"):
        return False
    if key == "TAB":
        ts.tab = (ts.tab + 1) % 4
        return True
    if key in ("1", "2", "3", "4"):
        ts.tab = int(key) - 1
        return True
    if key == "v":
        ts.theme = "mono" if ts.theme == "color" else "color"
        ts.notice = f"theme={ts.theme}"
        return True
    if key == "p":
        res = ctrl.set_paused()
        ts.notice = "paused" if res["paused"] else "resumed"
        return True
    if key in ("o", "O"):
        res = ctrl.toggle_backend_server(force=(key == "O"))
        ts.notice = res.get("message") or res.get("error") or ""
        return True
    if key == "f":
        res = ctrl.switch_backend_provider()
        ts.notice = res.get("message") or res.get("error") or ""
        return True
    if key in ("+", "="):
        res = ctrl.set_interval(ctrl.telemetry.interval_s / 1.5)
        ts.notice = f"interval={res['interval_s']:.1f}s"
        return True
    if key in ("-", "_"):
        res = ctrl.set_interval(ctrl.telemetry.interval_s * 1.5)
        ts.notice = f"interval={res['interval_s']:.1f}s"
        return True

    if ts.tab in (0, 1):
        if key in ("n", "ENTER"):
            ts.input_mode = "prompt"
            ts.input_buf = ""
        elif key == "/":
            ts.input_mode = "memory"
            ts.input_buf = ""
        elif key == "x":
            res = ctrl.cancel_task()
            ts.notice = "cancelling…" if res.get("cancelled") else str(res.get("error"))
        elif key == "c":
            res = ctrl.reset_context()
            ts.notice = "cleared" if res.get("reset") else str(res.get("error"))
        elif key == "r" and ts.tab == 0:
            ctrl.reset_telemetry()
            ts.notice = "graphs reset"
        elif key == "m":
            order = ("strict", "standard", "fast")
            ts.mode = order[(order.index(ts.mode) + 1) % len(order)] if ts.mode in order else "strict"
            ts.notice = f"mode={ts.mode}"
        elif key == "t":
            order = ("auto", "high", "med", "low", "off", "xhigh")
            ts.think = order[(order.index(ts.think) + 1) % len(order)] if ts.think in order else "auto"
            ts.notice = f"think={ts.think}"
        elif key in ("UP", "k"):
            ts.scroll = min(240, ts.scroll + 2)
        elif key in ("DOWN", "j"):
            ts.scroll = max(0, ts.scroll - 2)
        elif key == "PGUP":
            ts.scroll = min(240, ts.scroll + 10)
        elif key == "PGDN":
            ts.scroll = max(0, ts.scroll - 10)
    elif ts.tab == 2:
        if key == "r":
            ctrl.refresh_probe(force=True)
            ts.notice = "refreshed"
        elif key == "0":
            ctrl.reset_telemetry()
            ts.notice = "graphs reset"
        elif key == "d":
            ctrl.run_doctor()
            ts.notice = "doctor done"
        elif key == "e":
            res = ctrl.run_evolve()
            ts.notice = f"evolve gen={res.get('generation', '?')}"
        elif key == "b":
            comp = ctrl.rebuild_benchmark()
            ts.notice = f"bench models={len(comp.get('models') or [])}"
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
    if not IS_WIN:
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


def _read_key_posix(fd: int, timeout_s: float = 0.05) -> str | None:
    import select
    r, _, _ = select.select([fd], [], [], timeout_s)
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


def render_once(cfg: dict, width: int = 0, height: int = 0) -> int:
    """Poll telemetry twice for rate deltas and print one plain-text unified frame."""
    ctrl = HarnessController(cfg=cfg, auto_probe=True)
    try:
        ctrl.poll_telemetry(force=True)
        time.sleep(0.8)
        ctrl.poll_telemetry(force=True)
        sz = shutil.get_terminal_size((128, 40))
        fw = int(width) if width and width > 0 else min(max(sz.columns, 100), 160)
        fh = int(height) if height and height > 0 else min(max(sz.lines, 34), 48)
        ts = TuiState(
            think=str(cfg.get("think") or "auto"),
            mode=str((cfg.get("quality") or {}).get("mode") or "strict"),
            tab=0,
            theme="plain",
        )
        frame = render_tui_frame(ctrl, ts, width=fw, height=fh, plain=True)
        sys.stdout.write(frame + "\n")
        sys.stdout.flush()
    finally:
        ctrl.close()
    return 0


def run_tui(cfg: dict, pid_file: str | None = None) -> int:
    pf = _write_pidfile(pid_file)
    ctrl = HarnessController(cfg=cfg, auto_probe=True)
    ctrl.poll_telemetry(force=True)
    dash_cfg = cfg.get("dashboard") if isinstance(cfg.get("dashboard"), dict) else {}
    theme = str(dash_cfg.get("theme") or "color").lower()
    if theme not in ("color", "mono"):
        theme = "color"
    ts = TuiState(
        think=str(cfg.get("think") or "auto"),
        mode=str((cfg.get("quality") or {}).get("mode") or "strict"),
        tab=0,
        theme=theme,
    )
    stop_flag = {"stop": False}

    def _on_sig(signum, frame):
        stop_flag["stop"] = True

    signal.signal(signal.SIGINT, _on_sig)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _on_sig)

    old_tty = None
    fd = -1
    if IS_WIN:
        _enable_win_vt()
    elif sys.stdin.isatty():
        import termios
        import tty
        fd = sys.stdin.fileno()
        old_tty = termios.tcgetattr(fd)
        tty.setcbreak(fd)

    sys.stdout.write("\x1b[?1049h\x1b[?25l")
    sys.stdout.flush()
    try:
        next_poll = 0.0
        dirty = True
        while not stop_flag["stop"]:
            now = time.monotonic()
            if now >= next_poll:
                if not ctrl.telemetry.paused:
                    ctrl.poll_telemetry(force=False)
                next_poll = now + max(0.2, ctrl.telemetry.interval_s)
                dirty = True
            if dirty:
                cols, rows = shutil.get_terminal_size((120, 36))
                sys.stdout.write(render_tui_frame(ctrl, ts, cols, rows, plain=False))
                sys.stdout.flush()
                dirty = False
            k = _read_key_win() if IS_WIN else (_read_key_posix(fd, 0.05) if fd >= 0 else None)
            if k is not None:
                if not handle_tui_key(ctrl, ts, k):
                    break
                dirty = True
                if k in ("r", "0", "p", "d", "e"):
                    next_poll = 0.0
            if IS_WIN or fd < 0:
                time.sleep(0.04)
    finally:
        ctrl.close()
        if old_tty is not None:
            import termios
            termios.tcsetattr(fd, termios.TCSADRAIN, old_tty)
        sys.stdout.write("\x1b[0m\x1b[?25h\x1b[?1049l")
        sys.stdout.flush()
        _remove_pidfile(pf)
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="qwen-harness-ui", description="Unified llama-dash + standalone GUI/TUI for qwen-llama-harness")
    ap.add_argument("--config", help="Path to JSON config file")
    ap.add_argument("--workspace", help="Override write_root workspace directory")
    ap.add_argument("--api", help="Override llama.cpp API base URL")
    ap.add_argument("--gui", action="store_true", help="Force GUI mode")
    ap.add_argument("--tui", action="store_true", help="Force TUI dashboard mode")
    ap.add_argument("--dash", action="store_true", help="Alias for --tui")
    ap.add_argument("--once", action="store_true", help="Print one plain-text dashboard snapshot and exit")
    ap.add_argument("--interval", type=float, default=0.0, help="Telemetry poll interval in seconds")
    ap.add_argument("--log", help="Path to llama-server log file")
    ap.add_argument("--pid-file", help="Optional PID file path")
    ap.add_argument("--width", type=int, default=0, help="Width override for --once")
    ap.add_argument("--height", type=int, default=0, help="Height override for --once")
    ap.add_argument("--ui-port", type=int, default=0, help="Port for GUI loopback server")
    ap.add_argument("--no-open", action="store_true", help="Do not auto-open browser window")
    args = ap.parse_args(argv)
    cfg = harness.load_config(config_path=args.config, workspace=args.workspace, api_base=args.api)
    if args.interval and args.interval > 0:
        cfg.setdefault("dashboard", {})["interval_s"] = max(0.2, min(10.0, float(args.interval)))
    if args.log:
        cfg.setdefault("dashboard", {})["log_file"] = args.log
    if args.once:
        return render_once(cfg, width=args.width, height=args.height)
    use_tui = args.tui or args.dash or (not args.gui and os.name != "nt" and bool(os.environ.get("SSH_CONNECTION")) and not os.environ.get("DISPLAY"))
    if use_tui:
        return run_tui(cfg, pid_file=args.pid_file)
    return serve_gui(cfg, port=args.ui_port, open_browser=not args.no_open, pid_file=args.pid_file)


if __name__ == "__main__":
    raise SystemExit(main())
