//! Persistent framed SSH multiplexer (`ferrum` zero-crate pure-Rust port).
//!
//! Eliminates per-call SSH handshake overhead on Windows, Linux, and macOS by keeping
//! a thread-safe pool of persistent byte-length-prefixed worker sessions alive across
//! tool calls AND across consecutive in-process `/v1/agent/run` tasks.

use std::collections::{HashMap, VecDeque};
use std::io::{BufRead, BufReader, Read, Write};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::mpsc::{self, Receiver};
use std::sync::{Arc, Mutex, OnceLock};
use std::thread;
use std::time::{Duration, Instant};

use crate::agent_tools::{expand_tilde, fnv1a64_hex, headless_command};
use crate::chat::json;

const QH_FAST_C_SRC: &str = include_str!("../../native/qh_fast.c");
const QH_FAST_RS_SRC: &str = include_str!("../../native/qh_fast.rs");

const REMOTE_MUX_WORKER_PY: &str = r##"import difflib, hashlib, itertools, json, os, platform, re, shlex, shutil, signal, subprocess, sys, tempfile, threading, time
if os.name == "nt":
    import msvcrt
    msvcrt.setmode(0, os.O_BINARY)
    msvcrt.setmode(1, os.O_BINARY)
_C_DIR = os.path.join(os.path.expanduser("~"), ".cache", "ferrum")
_BG_DIR = os.path.join(_C_DIR, "bg")
_BG_PROCS = {}
_BG_SEQ = 0
_BG_LOCK = threading.Lock()
_RG = shutil.which("rg")
_FD = shutil.which("fd") or shutil.which("fdfind")
_GIT = shutil.which("git")
def _pick_sh():
    if os.name == "nt":
        for p in (r"C:\Program Files\Git\bin\bash.exe", r"C:\Program Files\Git\usr\bin\bash.exe"):
            if os.path.isfile(p):
                return p
        w = shutil.which("bash")
        if w and "system32" not in w.lower():
            return w
        return shutil.which("sh") or "cmd"
    return shutil.which("bash") or "/bin/sh"
_SH = _pick_sh()
_NAT = None
_REPO_CACHE = {}
_SYM_ERE = (
    r"^[[:space:]]*(pub[[:space:]]+)?(async[[:space:]]+)?"
    r"(fn|struct|enum|trait|type|class|def|func|interface|theorem|lemma|inductive|"
    r"export[[:space:]]+(async[[:space:]]+)?(function|class|interface|type))"
    r"[[:space:]]+[A-Za-z_][A-Za-z0-9_]*"
)
_SKIP = {".git","target","node_modules","__pycache__",".venv","dist","build",".qwen-harness",".ferrum-harness"}
def _send(obj):
    b = json.dumps(obj, ensure_ascii=False).encode("utf-8")
    sys.stdout.buffer.write(f"{len(b)}\n".encode("ascii") + b)
    sys.stdout.buffer.flush()
def _recv():
    hdr = sys.stdin.buffer.readline()
    if not hdr:
        return None
    n = int(hdr.strip())
    buf = bytearray()
    while len(buf) < n:
        ch = sys.stdin.buffer.read(n - len(buf))
        if not ch:
            return None
        buf.extend(ch)
    return json.loads(buf.decode("utf-8"))
def _fmt(out, err):
    out = out or ""
    err = err or ""
    return (f"{out}\n[stderr]\n{err}" if out else f"[stderr]\n{err}") if err else out
def _idx_path(root):
    os.makedirs(_C_DIR, exist_ok=True)
    return os.path.join(_C_DIR, "qhidx-" + hashlib.sha1(root.encode("utf-8","replace")).hexdigest()[:10] + ".bin")
def _is_bare(p):
    return p.endswith(".git") or os.path.isfile(os.path.join(p, "HEAD"))
def _pure_lit(pat):
    return bool(pat) and not any(c in pat for c in ".*+?^$[](){}|\\")
def _ensure_native(req):
    global _NAT
    h = str(req.get("src_hash") or "")
    if not h:
        return {"ok": True, "native_path": _NAT, "reason": "no hash"}
    os.makedirs(_C_DIR, exist_ok=True)
    plat = sys.platform
    arch = (platform.machine() or "unknown").lower()
    tgt = os.path.join(_C_DIR, f"qh-fast-{plat}-{arch}-{h}")
    if os.path.isfile(tgt):
        try:
            p = subprocess.run([tgt, "version"], capture_output=True, text=True, timeout=5)
            if p.returncode == 0 and p.stdout.strip().startswith("qh-fast "):
                _NAT = tgt
                return {"ok": True, "native_path": tgt, "cached": True}
        except Exception:
            pass
    c_src = req.get("c_src") or ""
    rs_src = req.get("rs_src") or ""
    with tempfile.TemporaryDirectory() as td:
        for kind, src, compilers, args_fn in (
            ("c", c_src, ("gcc", "cc", "clang"), lambda cc, sp, tp: [cc, "-O3", "-std=c11", "-o", tp, sp]),
            ("rs", rs_src, ("rustc",), lambda rc, sp, tp: [rc, "-C", "opt-level=3", "--edition=2021", "-o", tp, sp]),
        ):
            if not src:
                continue
            comp = next((shutil.which(c) for c in compilers if shutil.which(c)), None)
            if not comp:
                continue
            sp = os.path.join(td, f"qh_fast.{kind}")
            tp = os.path.join(td, "qh-fast")
            with open(sp, "w", encoding="utf-8") as f:
                f.write(src)
            try:
                p = subprocess.run(args_fn(comp, sp, tp), capture_output=True, text=True, timeout=60)
                if p.returncode == 0 and os.path.isfile(tp):
                    os.chmod(tp, 0o755)
                    vp = subprocess.run([tp, "version"], capture_output=True, text=True, timeout=5)
                    if vp.returncode == 0 and vp.stdout.strip().startswith("qh-fast "):
                        dst_tmp = tgt + f".tmp.{os.getpid()}"
                        shutil.copy2(tp, dst_tmp)
                        os.chmod(dst_tmp, 0o755)
                        os.replace(dst_tmp, tgt)
                        _NAT = tgt
                        return {"ok": True, "native_path": tgt, "compiler": os.path.basename(comp)}
            except Exception:
                continue
    return {"ok": True, "native_path": None, "reason": "no working compiler"}
def _write_exit_file(exit_path, rc):
    tmp = exit_path + f".tmp.{os.getpid()}"
    try:
        os.makedirs(os.path.dirname(exit_path), exist_ok=True)
        if not os.path.isfile(exit_path):
            with open(tmp, "w", encoding="utf-8") as ef:
                ef.write(str(int(rc)))
            os.replace(tmp, exit_path)
    except OSError:
        pass
def _read_tail_file(path, cap):
    try:
        sz = os.path.getsize(path)
        with open(path, "rb") as f:
            if sz > cap:
                f.seek(sz - cap)
            raw = f.read(cap)
        return sz, raw.decode("utf-8", errors="replace")
    except OSError:
        return 0, ""
def _cleanup_bg_files(*paths):
    for p in paths:
        try:
            if p and os.path.exists(p):
                os.remove(p)
        except OSError:
            pass
def _op_bg_start(req):
    global _BG_SEQ
    cmd = str(req.get("command") or "")
    if not cmd.strip():
        return {"ok": False, "err": "empty command"}
    stdin_data = req.get("stdin_data")
    wait_s = max(0.05, min(float(req.get("wait_s") if req.get("wait_s") is not None else 0.25), 600.0))
    ephemeral = bool(req.get("ephemeral", False))
    os.makedirs(_BG_DIR, exist_ok=True)
    with _BG_LOCK:
        _BG_SEQ += 1
        raw_id = str(req.get("job_id") or "").strip()
        jid = re.sub(r"[^A-Za-z0-9_-]+", "", raw_id) if raw_id else f"rbg-{os.getpid()}-{_BG_SEQ}"
    log_path = os.path.join(_BG_DIR, f"{jid}.log")
    exit_path = os.path.join(_BG_DIR, f"{jid}.exit")
    exit_tmp = exit_path + ".tmp"
    meta_path = os.path.join(_BG_DIR, f"{jid}.json")
    _cleanup_bg_files(exit_path, exit_tmp)
    t0 = time.time()
    log_fh = open(log_path, "wb")
    if os.name == "nt":
        if _SH == "cmd":
            spawn = ["cmd.exe", "/d", "/s", "/c", cmd]
        else:
            spawn = [_SH, "-c", cmd]
        kw = {"stdout": log_fh, "stderr": subprocess.STDOUT}
    else:
        wrapped = (
            f"({cmd}); __rc=$?; "
            f"printf '%s' \"$__rc\" > {shlex.quote(exit_tmp)} && "
            f"mv -f {shlex.quote(exit_tmp)} {shlex.quote(exit_path)}; "
            f"exit $__rc"
        )
        spawn = [_SH, "-c", wrapped]
        kw = {"stdout": log_fh, "stderr": subprocess.STDOUT, "start_new_session": True}
    if stdin_data is None:
        kw["stdin"] = subprocess.DEVNULL
    else:
        kw["stdin"] = subprocess.PIPE
    proc = subprocess.Popen(spawn, **kw)
    if stdin_data is not None and proc.stdin is not None:
        try:
            proc.stdin.write(stdin_data.encode("utf-8") if isinstance(stdin_data, str) else stdin_data)
            proc.stdin.close()
        except OSError:
            pass
    meta = {"job_id": jid, "pid": proc.pid, "cmd": cmd[:500], "started": t0, "log_path": log_path, "exit_path": exit_path}
    try:
        with open(meta_path, "w", encoding="utf-8") as mf:
            json.dump(meta, mf)
    except OSError:
        pass
    with _BG_LOCK:
        _BG_PROCS[jid] = {"proc": proc, "meta": meta}
    def _watch(p, fh, ep):
        try:
            rc = p.wait()
        except Exception:
            rc = -1
        finally:
            try:
                fh.close()
            except OSError:
                pass
            _write_exit_file(ep, rc)
    threading.Thread(target=_watch, args=(proc, log_fh, exit_path), daemon=True).start()
    deadline = t0 + wait_s
    while True:
        rc = proc.poll()
        if rc is not None:
            time.sleep(0.02)
            _write_exit_file(exit_path, rc)
            _, out = _read_tail_file(log_path, 12000)
            with _BG_LOCK:
                _BG_PROCS.pop(jid, None)
            if ephemeral:
                _cleanup_bg_files(log_path, exit_path, exit_tmp, meta_path)
            return {
                "ok": True,
                "backgrounded": False,
                "rc": int(rc),
                "out": out[:12000],
                "stdout": out[:12000],
                "stderr": "",
                "elapsed_s": round(time.time() - t0, 2),
            }
        if time.time() >= deadline:
            sz, partial = _read_tail_file(log_path, 4000)
            return {
                "ok": True,
                "backgrounded": True,
                "job_id": jid,
                "pid": proc.pid,
                "log_path": log_path,
                "log_size": sz,
                "elapsed_s": round(time.time() - t0, 2),
                "out": partial[:4000],
            }
        time.sleep(0.03)
def _op_bg_poll(req):
    jids = [str(x) for x in (req.get("job_ids") or [])]
    tail_chars = max(200, min(int(req.get("tail_chars") or 3000), 12000))
    now = time.time()
    out = {}
    for jid in jids:
        safe = re.sub(r"[^A-Za-z0-9_-]+", "", jid)
        log_path = os.path.join(_BG_DIR, f"{safe}.log")
        exit_path = os.path.join(_BG_DIR, f"{safe}.exit")
        meta_path = os.path.join(_BG_DIR, f"{safe}.json")
        with _BG_LOCK:
            entry = _BG_PROCS.get(safe)
        meta = entry["meta"] if entry else {}
        if not meta and os.path.isfile(meta_path):
            try:
                with open(meta_path, encoding="utf-8") as mf:
                    meta = json.load(mf)
            except Exception:
                meta = {}
        pid = int(meta.get("pid") or 0)
        started = float(meta.get("started") or now)
        status = "missing"
        rc = None
        if entry is not None:
            pr = entry["proc"].poll()
            if pr is None:
                status = "running"
            else:
                status = "exited"
                rc = int(pr)
                _write_exit_file(exit_path, rc)
                with _BG_LOCK:
                    _BG_PROCS.pop(safe, None)
        elif os.path.isfile(exit_path):
            status = "exited"
            try:
                with open(exit_path, encoding="utf-8") as ef:
                    rc = int(ef.read().strip())
            except Exception:
                rc = 0
        elif pid > 0:
            if os.name != "nt":
                try:
                    os.kill(pid, 0)
                    status = "running"
                except OSError:
                    status = "exited"
                    rc = -1
            else:
                status = "missing"
        sz, tail = _read_tail_file(log_path, tail_chars)
        out[jid] = {
            "status": status,
            "rc": rc,
            "pid": pid,
            "elapsed_s": round(max(0.0, now - started), 2),
            "log_size": sz,
            "tail": tail,
        }
    return {"ok": True, "jobs": out}
def _op_bg_stop(req):
    raw_id = str(req.get("job_id") or "")
    safe = re.sub(r"[^A-Za-z0-9_-]+", "", raw_id)
    if not safe:
        return {"ok": False, "err": "missing job_id"}
    exit_path = os.path.join(_BG_DIR, f"{safe}.exit")
    meta_path = os.path.join(_BG_DIR, f"{safe}.json")
    with _BG_LOCK:
        entry = _BG_PROCS.pop(safe, None)
    pid = 0
    if entry is not None:
        proc = entry["proc"]
        pid = int(proc.pid)
        if os.name != "nt":
            try:
                os.killpg(pid, signal.SIGTERM)
            except OSError:
                try:
                    proc.terminate()
                except OSError:
                    pass
            time.sleep(0.2)
            if proc.poll() is None:
                try:
                    os.killpg(pid, signal.SIGKILL)
                except OSError:
                    try:
                        proc.kill()
                    except OSError:
                        pass
        else:
            try:
                proc.kill()
            except OSError:
                pass
    elif os.path.isfile(meta_path):
        try:
            with open(meta_path, encoding="utf-8") as mf:
                pid = int(json.load(mf).get("pid") or 0)
        except Exception:
            pid = 0
        if pid > 0 and os.name != "nt":
            try:
                os.killpg(pid, signal.SIGTERM)
            except OSError:
                try:
                    os.kill(pid, signal.SIGTERM)
                except OSError:
                    pass
            time.sleep(0.2)
            try:
                os.killpg(pid, signal.SIGKILL)
            except OSError:
                pass
    _write_exit_file(exit_path, -15)
    return {"ok": True, "stopped": safe, "pid": pid}
def _op_exec(req):
    if req.get("background") or req.get("auto_bg"):
        is_bg = bool(req.get("background"))
        tmo = max(1.0, min(float(req.get("timeout") or 120), 600.0))
        sub = dict(req)
        sub["wait_s"] = 0.25 if is_bg else tmo
        sub["ephemeral"] = not is_bg
        return _op_bg_start(sub)
    cmd = str(req.get("command") or "")
    tmo = max(5, min(int(req.get("timeout") or 120), 600))
    sd = req.get("stdin_data")
    kw = {"capture_output": True, "text": True, "timeout": tmo, "errors": "replace"}
    if sd is None:
        kw["stdin"] = subprocess.DEVNULL
    else:
        kw["input"] = sd
    p = subprocess.run([_SH, "-c", cmd], **kw)
    return {"ok": True, "rc": p.returncode, "out": _fmt(p.stdout, p.stderr)[:12000], "stdout": (p.stdout or "")[:12000], "stderr": (p.stderr or "")[:4000]}
def _op_read(req):
    p = str(req["path"])
    s = max(1, int(req.get("start") or 1))
    e = max(s, int(req.get("end") or (s + 199)))
    cap = int(req.get("cap") or 12000)
    try:
        total = 0
        lines = []
        with open(p, encoding="utf-8", errors="replace") as f:
            for idx, ln in enumerate(f, 1):
                total = idx
                if s <= idx <= e:
                    lines.append(f"{idx}: {ln.rstrip()}")
        return {"ok": True, "rc": 0, "total": total, "out": "\n".join(lines)[:cap]}
    except OSError as ex:
        return {"ok": True, "rc": 1, "total": 0, "out": str(ex)}
def _op_list(req):
    p = str(req["path"])
    pat = str(req.get("glob") or "*")
    lim = max(1, min(int(req.get("limit") or 100), 500))
    try:
        if os.path.isfile(p):
            return {"ok": True, "rc": 0, "out": p}
        items = []
        for dp, dns, fns in os.walk(p):
            dns[:] = sorted(d for d in dns if d not in _SKIP)
            for fn in sorted(fns):
                rel = os.path.relpath(os.path.join(dp, fn), p).replace("\\", "/")
                if pat in ("", "*") or __import__("fnmatch").fnmatch(fn, pat) or __import__("fnmatch").fnmatch(rel, pat):
                    items.append(rel)
                    if len(items) >= lim:
                        return {"ok": True, "rc": 0, "out": "\n".join(items) + f"\n(top {lim})"}
        return {"ok": True, "rc": 0, "out": "\n".join(items) or "(empty)"}
    except OSError as ex:
        return {"ok": True, "rc": 1, "out": str(ex)}
def _op_write(req):
    p = str(req["path"])
    content = str(req.get("content") or "")
    try:
        os.makedirs(os.path.dirname(os.path.abspath(p)), exist_ok=True)
        tmp = p + f".tmp-{os.getpid()}"
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(content)
        os.replace(tmp, p)
        return {"ok": True, "rc": 0, "out": "wrote"}
    except OSError as ex:
        return {"ok": True, "rc": 1, "out": str(ex)}
def _edit_check(t, old):
    c = t.count(old)
    if c > 1:
        ls, pos = [], 0
        while True:
            i = t.find(old, pos)
            if i < 0: break
            ls.append(str(t.count("\n", 0, i) + 1)); pos = i + max(1, len(old))
        return f"old occurs {c} times (lines {', '.join(ls[:10])}), need 1"
    if c == 0:
        sl, ol = t.splitlines(), old.splitlines()
        w = max(1, len(ol))
        on = "\n".join(x.strip() for x in ol)
        br, bi = 0.0, 0
        lim = min(len(sl), 4000)
        st = 1 if lim <= 1500 else max(1, w // 2)
        for i in range(0, max(1, lim - w + 1), st):
            r = difflib.SequenceMatcher(None, on, "\n".join(x.strip() for x in sl[i:i+w])).quick_ratio()
            if r > br: br, bi = r, i
        if sl:
            br = difflib.SequenceMatcher(None, on, "\n".join(x.strip() for x in sl[bi:bi+w])).ratio()
        if br >= 0.35:
            s, e = bi + 1, min(len(sl), bi + w)
            sn = "\n".join(f"{k}: {sl[k-1]}" for k in range(s, e + 1))[:600]
            return f"old occurs 0 times, need 1. closest ({s}-{e}, sim {br:.2f}):\n{sn}"
        return "old occurs 0 times, need 1"
    return None
def _op_edit(req):
    p, old, new = str(req["path"]), str(req["old"]), str(req["new"])
    try:
        with open(p, encoding="utf-8") as f:
            t = f.read()
    except OSError as ex:
        return {"ok": True, "rc": 1, "out": str(ex)}
    err = _edit_check(t, old)
    if err:
        return {"ok": True, "rc": 1, "out": err}
    u = t.replace(old, new, 1)
    if p.endswith(".py"):
        try: compile(u, p, "exec")
        except SyntaxError as ex:
            return {"ok": True, "rc": 1, "out": f"edit refused, syntax error: {ex}"}
    tmp = p + f".tmp-{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(u)
    os.replace(tmp, p)
    return {"ok": True, "rc": 0, "out": "edited\n"}
def _op_multi_edit(req):
    p = str(req["path"])
    edits = req.get("edits") or []
    try:
        with open(p, encoding="utf-8") as f:
            t = f.read()
    except OSError as ex:
        return {"ok": True, "rc": 1, "out": str(ex)}
    cur = t
    for i, ed in enumerate(edits):
        old, new = str(ed.get("old") or ""), str(ed.get("new") or "")
        err = _edit_check(cur, old)
        if err:
            return {"ok": True, "rc": 1, "out": f"edit[{i}] refused: {err}"}
        cur = cur.replace(old, new, 1)
    if p.endswith(".py"):
        try: compile(cur, p, "exec")
        except SyntaxError as ex:
            return {"ok": True, "rc": 1, "out": f"multi_edit refused, syntax error: {ex}"}
    tmp = p + f".tmp-{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(cur)
    os.replace(tmp, p)
    return {"ok": True, "rc": 0, "out": f"applied {len(edits)} edit(s)"}
def _op_grep(req):
    root = str(req["path"])
    pat = str(req["pattern"])
    glob = str(req.get("glob") or "*")
    mh = max(1, min(int(req.get("max_hits") or 50), 200))
    use_nat = bool(req.get("native", True)) and bool(_NAT)
    prefer_rg = bool(req.get("prefer_rg", True)) and bool(_RG)
    gt = max(1, int(req.get("git_threads") or 8))
    if use_nat and not _is_bare(root) and os.path.isdir(root) and _pure_lit(pat):
        p = subprocess.run([_NAT, "query", root, _idx_path(root), pat, glob, str(mh), "0"],
                           capture_output=True, text=True, timeout=30, errors="replace")
        if p.returncode == 0 and p.stdout.strip():
            return {"ok": True, "out": p.stdout.strip()}
    if prefer_rg and not _is_bare(root):
        cmd = [_RG, "--no-heading", "--line-number", "--color=never", "--max-filesize", "2M"]
        for ex in (".git","target","node_modules","__pycache__",".venv"):
            cmd += ["-g", f"!{ex}"]
        if glob and glob != "*":
            cmd += ["-g", glob]
        cmd += ["-e", pat, "--", root]
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=30, errors="replace")
        if p.returncode == 1:
            return {"ok": True, "out": "(no matches)"}
        if p.returncode == 0:
            hits = []
            pref = root.rstrip("/") + "/"
            for ln in p.stdout.splitlines():
                hits.append((ln[len(pref):] if ln.startswith(pref) else ln)[:220])
                if len(hits) >= mh:
                    return {"ok": True, "out": "\n".join(hits) + f"\n(top {mh})"}
            return {"ok": True, "out": "\n".join(hits) or "(no matches)"}
    if _GIT and _is_bare(root):
        cmd = [_GIT, "-C", root, "grep", "-n", "-I", f"--threads={gt}", "-E", "-e", pat, "HEAD"]
        if glob and glob != "*":
            cmd += ["--", glob]
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=30, errors="replace")
        if p.returncode == 1:
            return {"ok": True, "out": "(no matches)"}
        if p.returncode == 0:
            all_lines = p.stdout.splitlines()
            hits = [(ln[5:] if ln.startswith("HEAD:") else ln)[:220] for ln in all_lines[:mh]]
            if len(all_lines) > mh:
                hits.append(f"(top {mh})")
            return {"ok": True, "out": "\n".join(hits) or "(no matches)"}
    p = subprocess.run(["grep", "-rnE", f"--include={glob}", "-e", pat, root],
                       capture_output=True, text=True, timeout=30, errors="replace")
    lines = p.stdout.splitlines()[:mh]
    return {"ok": True, "out": "\n".join(lines) or "(no matches)"}
def _op_symbols(req):
    root = str(req["path"])
    query = str(req.get("query") or "")
    rev = str(req.get("rev") or "")
    lim = max(1, min(80, int(req.get("max_files") or 40)))
    gt = max(1, int(req.get("git_threads") or 8))
    use_nat = bool(req.get("native", True)) and bool(_NAT)
    if not rev and not _is_bare(root) and os.path.isdir(root) and use_nat:
        p = subprocess.run([_NAT, "symbols", root, _idx_path(root), query, str(lim)],
                           capture_output=True, text=True, timeout=30, errors="replace")
        if p.returncode == 0 and p.stdout.strip():
            return {"ok": True, "out": p.stdout.strip()}
    files, syms, head = [], {}, ""
    if _GIT and (rev or _is_bare(root)):
        t_rev = rev or "HEAD"
        if not re.fullmatch(r"[A-Za-z0-9._/~^-]+", t_rev):
            return {"ok": False, "err": "invalid git revision"}
        pr = subprocess.run([_GIT, "-C", root, "rev-parse", t_rev], capture_output=True, text=True, timeout=20, errors="replace")
        sha = pr.stdout.strip().splitlines()[0] if pr.returncode == 0 and pr.stdout.strip() else ""
        if re.fullmatch(r"[0-9a-f]{7,40}", sha):
            head = sha
            ck = (root, sha)
            if ck in _REPO_CACHE:
                files, syms = _REPO_CACHE[ck]
            else:
                pl = subprocess.run([_GIT, "-C", root, "ls-tree", "-r", "--name-only", sha],
                                    capture_output=True, text=True, timeout=45, errors="replace")
                files = [ln.strip() for ln in pl.stdout.splitlines() if ln.strip()][:2000] if pl.returncode == 0 else []
                pg = subprocess.run([_GIT, "-C", root, "grep", "-n", "-I", f"--threads={gt}", "-E", _SYM_ERE, sha],
                                    capture_output=True, text=True, timeout=60, errors="replace")
                if pg.returncode == 0:
                    pref = sha + ":"
                    for ln in pg.stdout.splitlines():
                        if ln.startswith(pref): ln = ln[len(pref):]
                        parts = ln.split(":", 2)
                        if len(parts) == 3:
                            lst = syms.setdefault(parts[0], [])
                            if len(lst) < 24:
                                lst.append(f":{parts[1]} {parts[2].strip()[:90]}")
                if len(_REPO_CACHE) >= 4:
                    _REPO_CACHE.pop(next(iter(_REPO_CACHE)))
                _REPO_CACHE[ck] = (files, syms)
    if not files and not _is_bare(root):
        if _FD:
            pf = subprocess.run([_FD, "--type", "f", "--max-depth", "5", "--exclude", ".git",
                                 "--exclude", "target", "--exclude", "node_modules", ".", root],
                                capture_output=True, text=True, timeout=20, errors="replace")
            pref = root.rstrip("/") + "/"
            files = [(ln[len(pref):] if ln.startswith(pref) else ln).strip() for ln in pf.stdout.splitlines()[:400] if ln.strip()]
        else:
            for dp, dns, fns in os.walk(root):
                dns[:] = sorted(d for d in dns if d not in _SKIP)
                for fn in sorted(fns):
                    files.append(os.path.relpath(os.path.join(dp, fn), root).replace("\\", "/"))
                    if len(files) >= 400: break
                if len(files) >= 400: break
        if _RG:
            pg = subprocess.run([_RG, "--no-heading", "--line-number", "--color=never", "-e", _SYM_ERE, "--", root],
                                capture_output=True, text=True, timeout=30, errors="replace")
            pref = root.rstrip("/") + "/"
            for ln in pg.stdout.splitlines()[:800]:
                if ln.startswith(pref): ln = ln[len(pref):]
                parts = ln.split(":", 2)
                if len(parts) == 3:
                    lst = syms.setdefault(parts[0], [])
                    if len(lst) < 24:
                        lst.append(f":{parts[1]} {parts[2].strip()[:90]}")
        head = "remote-fs"
    kws = list(dict.fromkeys(w for w in re.findall(r"[a-z0-9_]{2,}", query.lower())))[:20]
    scored = []
    for rel in files:
        low = rel.lower()
        sl = syms.get(rel) or []
        sb = " ".join(sl).lower()
        sc = 0.05 * min(10, len(sl))
        if any(t in low for t in ("src/","lib.","main.","mod.","__init__.py","index.")): sc += 0.5
        for w in kws:
            if w in low: sc += 3.0
            if w in sb: sc += 2.0
        scored.append((sc, rel))
    scored.sort(key=lambda x: (-x[0], x[1]))
    picked = scored[:lim]
    htag = f"@{head[:8]}" if re.fullmatch(r"[0-9a-f]{7,40}", head) else (f" ({head})" if head else "")
    lines = [f"[Repo Map: .{htag} ({len(files)} files, top {len(picked)})]"]
    tot = len(lines[0])
    for _, rel in picked:
        sl = syms.get(rel) or []
        blk = rel + ("\n  " + " | ".join(sl[:12]) if sl else "")
        if tot + len(blk) + 1 > 4000:
            lines.append("... (truncated)")
            break
        lines.append(blk)
        tot += len(blk) + 1
    return {"ok": True, "out": "\n".join(lines)}
def _op_impact(req):
    root = str(req["path"])
    syms = [str(s) for s in (req.get("symbols") or []) if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{2,}", str(s))][:12]
    rev = str(req.get("rev") or "")
    base_rev = str(req.get("base_rev") or "")
    gt = max(1, int(req.get("git_threads") or 8))
    use_nat = bool(req.get("native", True)) and bool(_NAT)
    if not syms and base_rev and _GIT:
        er = rev or "HEAD"
        if not re.fullmatch(r"[A-Za-z0-9._/~^-]+", base_rev) or not re.fullmatch(r"[A-Za-z0-9._/~^-]+", er):
            return {"ok": False, "err": "invalid git ref"}
        pd = subprocess.run([_GIT, "-C", root, "diff", "-U0", f"{base_rev}..{er}"],
                            capture_output=True, text=True, timeout=45, errors="replace")
        if pd.returncode == 0:
            drx = re.compile(r"\b(?:fn|def|class|struct|enum|trait|interface|type|func|theorem|lemma|function|const)\s+([A-Za-z_][A-Za-z0-9_]{2,})")
            for ln in pd.stdout.splitlines():
                if ln.startswith("@@") or (ln.startswith(("+","-")) and not ln.startswith(("+++","---"))):
                    for m in drx.finditer(ln):
                        tok = m.group(1)
                        if tok not in syms: syms.append(tok)
                        if len(syms) >= 12: break
                if len(syms) >= 12: break
    if not syms:
        return {"ok": False, "err": "no valid symbols"}
    if not rev and not _is_bare(root) and os.path.isdir(root) and use_nat:
        p = subprocess.run([_NAT, "impact", root, _idx_path(root), ",".join(syms)],
                           capture_output=True, text=True, timeout=30, errors="replace")
        if p.returncode == 0 and p.stdout.strip():
            return {"ok": True, "out": p.stdout.strip()}
    pat = r"\b(" + "|".join(re.escape(s) for s in syms) + r")\b"
    hits = []
    if _GIT and (rev or _is_bare(root)):
        tr = rev or "HEAD"
        pg = subprocess.run([_GIT, "-C", root, "grep", "-n", "-I", f"--threads={gt}", "-E", pat, tr],
                            capture_output=True, text=True, timeout=45, errors="replace")
        if pg.returncode == 0:
            pref = tr + ":"
            hits = [ln[len(pref):] if ln.startswith(pref) else ln for ln in pg.stdout.splitlines()[:250]]
    elif _RG and not _is_bare(root):
        pr = subprocess.run([_RG, "--no-heading", "--line-number", "--color=never", "-e", pat, "--", root],
                            capture_output=True, text=True, timeout=30, errors="replace")
        pref = root.rstrip("/") + "/"
        hits = [ln[len(pref):] if ln.startswith(pref) else ln for ln in pr.stdout.splitlines()[:250]]
    dr = re.compile(r"\b(?:pub\s+)?(?:async\s+)?(?:fn|def|class|struct|enum|trait|interface|type|func|theorem|lemma|function|inductive)\s+(?:" + "|".join(re.escape(s) for s in syms) + r")\b")
    defs, tests, callers = [], [], []
    for h in hits:
        parts = h.split(":", 2)
        if len(parts) < 3: continue
        fp, lno, snip = parts[0], parts[1], parts[2].strip()[:140]
        fmt = f"{fp}:{lno}: {snip}"
        if dr.search(snip): defs.append(fmt)
        elif "test" in fp.lower() or "spec" in fp.lower() or "#[test]" in snip or "def test_" in snip: tests.append(fmt)
        else: callers.append(fmt)
    sec = [f"[Symbol Impact: {', '.join(syms)} ({len(hits)} hit(s))]"]
    for lbl, bkt, cap in (("[Definitions]", defs, 12), ("[Related Tests]", tests, 15), ("[Callers & References]", callers, 25)):
        sec.append(lbl)
        sec.extend([f"- {x}" for x in bkt[:cap]] if bkt else ["- (none)"])
    return {"ok": True, "out": "\n".join(sec)[:4500]}
_OPS = {
    "ping": lambda r: {"ok": True, "rg": _RG, "fd": _FD, "git": _GIT,
                       "platform": sys.platform, "arch": (platform.machine() or "unknown").lower(),
                       "native_path": _NAT},
    "ensure_native": _ensure_native,
    "exec": _op_exec,
    "bg_start": _op_bg_start,
    "bg_poll": _op_bg_poll,
    "bg_stop": _op_bg_stop,
    "read": _op_read,
    "list": _op_list,
    "write": _op_write,
    "edit": _op_edit,
    "multi_edit": _op_multi_edit,
    "grep": _op_grep,
    "symbols": _op_symbols,
    "impact": _op_impact,
}
while True:
    req = _recv()
    if req is None:
        break
    try:
        op = req.get("op")
        if op == "batch":
            res = [_OPS[x["op"]](x) for x in (req.get("ops") or [])]
            _send({"ok": True, "results": res})
        elif op in _OPS:
            _send(_OPS[op](req))
        else:
            _send({"ok": False, "err": f"unknown op: {op}"})
    except Exception as ex:
        _send({"ok": False, "err": str(ex)[:400]})
"##;

pub fn base64_encode(input: &[u8]) -> String {
    const TBL: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity((input.len() + 2) / 3 * 4);
    let mut i = 0;
    while i < input.len() {
        let b0 = input[i] as u32;
        let b1 = if i + 1 < input.len() { input[i + 1] as u32 } else { 0 };
        let b2 = if i + 2 < input.len() { input[i + 2] as u32 } else { 0 };
        let n = (b0 << 16) | (b1 << 8) | b2;
        out.push(TBL[((n >> 18) & 63) as usize] as char);
        out.push(TBL[((n >> 12) & 63) as usize] as char);
        out.push(if i + 1 < input.len() { TBL[((n >> 6) & 63) as usize] as char } else { '=' });
        out.push(if i + 2 < input.len() { TBL[(n & 63) as usize] as char } else { '=' });
        i += 3;
    }
    out
}

#[derive(Clone, Debug)]
struct MuxConfig {
    host: String,
    port: Option<usize>,
    key_file: String,
    ssh_bin: String,
    pool_size: usize,
    idle_s: u64,
    native_helper: bool,
    local_cmd: Option<Vec<String>>,
}

impl MuxConfig {
    fn from_remote_val(remote: &json::Val) -> Option<Self> {
        let host = remote.get("host").and_then(|v| v.as_str()).unwrap_or("").trim().to_string();
        if host.is_empty() {
            return None;
        }
        let mult = remote.get("multiplex").and_then(|v| v.as_bool()).unwrap_or(true);
        if !mult {
            return None;
        }
        let ssh_bin = remote
            .get("ssh")
            .and_then(|v| v.as_str())
            .filter(|s| !s.trim().is_empty())
            .unwrap_or("ssh")
            .to_string();
        let key_file = remote.get("key_file").and_then(|v| v.as_str()).unwrap_or("").to_string();
        let port = remote.get("port").and_then(|v| v.as_usize());
        let pool_size = remote.get("mux_pool_size").and_then(|v| v.as_usize()).unwrap_or(2).clamp(1, 8);
        let idle_s = remote.get("mux_idle_s").and_then(|v| v.as_usize()).unwrap_or(300).max(10) as u64;
        let native_helper = remote.get("native_helper").and_then(|v| v.as_bool()).unwrap_or(true);
        Some(Self {
            host,
            port,
            key_file,
            ssh_bin,
            pool_size,
            idle_s,
            native_helper,
            local_cmd: None,
        })
    }

    fn cache_key(&self) -> String {
        format!(
            "{}|{}|{}|{}",
            self.host,
            self.port.map(|p| p.to_string()).unwrap_or_default(),
            self.key_file,
            self.ssh_bin
        )
    }
}

struct MuxSessionInner {
    child: Child,
    stdin: ChildStdin,
    rx: Receiver<Option<json::Val>>,
    stderr_tail: Arc<Mutex<Vec<u8>>>,
    alive: bool,
    last_used: Instant,
    info: json::Val,
}

impl MuxSessionInner {
    fn spawn(cfg: &MuxConfig) -> Result<Self, String> {
        let mut cmd: Command = if let Some(ref lc) = cfg.local_cmd {
            if lc.is_empty() {
                return Err("empty local_cmd".to_string());
            }
            let mut c = headless_command(&lc[0]);
            for a in &lc[1..] {
                c.arg(a);
            }
            c
        } else {
            let mut c = headless_command(&cfg.ssh_bin);
            c.args([
                "-T",
                "-o", "BatchMode=yes",
                "-o", "ConnectTimeout=10",
                "-o", "StrictHostKeyChecking=accept-new",
                "-o", "ServerAliveInterval=30",
                "-o", "ServerAliveCountMax=3",
            ]);
            if !cfg.key_file.is_empty() {
                let kp = expand_tilde(&cfg.key_file);
                if kp.exists() {
                    c.args(["-o", "IdentitiesOnly=yes", "-i"]);
                    c.arg(kp);
                }
            }
            if let Some(port) = cfg.port {
                c.arg("-p").arg(port.to_string());
            }
            c.arg(&cfg.host);
            c.arg("bash -ls -c 'exec python3 -u -c \"import base64,sys;exec(base64.b64decode(sys.stdin.buffer.readline()).decode())\"'");
            c
        };
        cmd.stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped());
        let mut child = cmd.spawn().map_err(|e| format!("mux spawn failed: {}", e))?;
        let mut stdin = child.stdin.take().ok_or("mux stdin unavailable")?;
        let stdout = child.stdout.take().ok_or("mux stdout unavailable")?;
        let stderr = child.stderr.take().ok_or("mux stderr unavailable")?;

        let worker_b64 = base64_encode(REMOTE_MUX_WORKER_PY.as_bytes());
        stdin
            .write_all(format!("{}\n", worker_b64).as_bytes())
            .and_then(|_| stdin.flush())
            .map_err(|e| {
                let _ = child.kill();
                format!("mux bootstrap write failed: {}", e)
            })?;

        let (tx, rx) = mpsc::channel::<Option<json::Val>>();
        thread::spawn(move || {
            let mut reader = BufReader::new(stdout);
            let mut hdr = String::new();
            loop {
                hdr.clear();
                match reader.read_line(&mut hdr) {
                    Ok(0) | Err(_) => break,
                    Ok(_) => {}
                }
                let Ok(len) = hdr.trim().parse::<usize>() else { break };
                if len > 64 * 1024 * 1024 {
                    break;
                }
                let mut buf = vec![0u8; len];
                if reader.read_exact(&mut buf).is_err() {
                    break;
                }
                let Ok(txt) = String::from_utf8(buf) else { break };
                let Ok(val) = json::parse(&txt) else { break };
                if tx.send(Some(val)).is_err() {
                    return;
                }
            }
            let _ = tx.send(None);
        });

        let stderr_tail = Arc::new(Mutex::new(Vec::<u8>::new()));
        let stderr_clone = Arc::clone(&stderr_tail);
        thread::spawn(move || {
            let mut s = stderr;
            let mut chunk = [0u8; 512];
            loop {
                match s.read(&mut chunk) {
                    Ok(0) | Err(_) => break,
                    Ok(n) => {
                        let mut g = stderr_clone.lock().unwrap();
                        g.extend_from_slice(&chunk[..n]);
                        if g.len() > 1024 {
                            let drop_n = g.len() - 1024;
                            g.drain(0..drop_n);
                        }
                    }
                }
            }
        });

        let mut sess = Self {
            child,
            stdin,
            rx,
            stderr_tail,
            alive: true,
            last_used: Instant::now(),
            info: json::Val::Null,
        };

        let mut ping_obj = std::collections::BTreeMap::new();
        ping_obj.insert("op".to_string(), json::Val::Str("ping".to_string()));
        let info = sess.request(&json::Val::Obj(ping_obj), 20)?;
        if !info.get("ok").and_then(|v| v.as_bool()).unwrap_or(false) {
            sess.close();
            return Err(format!("mux ping failed: {}", info.to_json()));
        }
        sess.info = info;

        if cfg.native_helper && cfg.local_cmd.is_none() {
            let src_hash = fnv1a64_hex(format!("{}{}", QH_FAST_C_SRC, QH_FAST_RS_SRC).as_bytes());
            let mut req = std::collections::BTreeMap::new();
            req.insert("op".to_string(), json::Val::Str("ensure_native".to_string()));
            req.insert("src_hash".to_string(), json::Val::Str(src_hash));
            req.insert("c_src".to_string(), json::Val::Str(QH_FAST_C_SRC.to_string()));
            req.insert("rs_src".to_string(), json::Val::Str(QH_FAST_RS_SRC.to_string()));
            if let Ok(nres) = sess.request(&json::Val::Obj(req), 75) {
                if let Some(np) = nres.get("native_path").and_then(|v| v.as_str()).filter(|s| !s.is_empty()) {
                    if let json::Val::Obj(ref mut im) = sess.info {
                        im.insert("native_path".to_string(), json::Val::Str(np.to_string()));
                    }
                }
            }
        }

        Ok(sess)
    }

    fn stderr_hint(&self) -> String {
        let g = self.stderr_tail.lock().unwrap();
        let s = String::from_utf8_lossy(&g);
        let t = s.trim();
        if t.len() > 200 {
            t[t.len() - 200..].to_string()
        } else {
            t.to_string()
        }
    }

    fn request(&mut self, payload: &json::Val, timeout_s: u64) -> Result<json::Val, String> {
        if !self.alive {
            return Err("EOF: mux session closed".to_string());
        }
        let body = payload.to_json();
        let frame = format!("{}\n{}", body.len(), body);
        if let Err(e) = self.stdin.write_all(frame.as_bytes()).and_then(|_| self.stdin.flush()) {
            self.close();
            return Err(format!("EOF: mux write failed: {}", e));
        }
        match self.rx.recv_timeout(Duration::from_secs(timeout_s.max(5))) {
            Ok(Some(v)) => {
                self.last_used = Instant::now();
                Ok(v)
            }
            Ok(None) => {
                let hint = self.stderr_hint();
                self.close();
                if hint.is_empty() {
                    Err("EOF: mux worker exited".to_string())
                } else {
                    Err(format!("EOF: mux worker exited ({})", hint))
                }
            }
            Err(_) => {
                self.close();
                Err(format!("timeout: mux request timed out after {}s", timeout_s))
            }
        }
    }

    fn close(&mut self) {
        self.alive = false;
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

impl Drop for MuxSessionInner {
    fn drop(&mut self) {
        if self.alive {
            self.close();
        }
    }
}

pub struct SshMultiplexer {
    cfg: MuxConfig,
    pool: Mutex<VecDeque<MuxSessionInner>>,
}

impl SshMultiplexer {
    fn new(cfg: MuxConfig) -> Self {
        Self {
            cfg,
            pool: Mutex::new(VecDeque::new()),
        }
    }

    #[cfg(test)]
    pub fn with_local_cmd(cmd: Vec<String>, pool_size: usize) -> Self {
        Self::new(MuxConfig {
            host: "local-test".to_string(),
            port: None,
            key_file: String::new(),
            ssh_bin: String::new(),
            pool_size: pool_size.max(1),
            idle_s: 60,
            native_helper: false,
            local_cmd: Some(cmd),
        })
    }

    fn acquire(&self) -> Result<MuxSessionInner, String> {
        let idle = Duration::from_secs(self.cfg.idle_s);
        loop {
            let popped = self.pool.lock().unwrap().pop_back();
            let Some(mut s) = popped else {
                return MuxSessionInner::spawn(&self.cfg);
            };
            if s.alive && s.last_used.elapsed() < idle {
                return Ok(s);
            }
            s.close();
        }
    }

    fn release(&self, mut sess: MuxSessionInner) {
        if !sess.alive {
            sess.close();
            return;
        }
        let mut g = self.pool.lock().unwrap();
        if g.len() < self.cfg.pool_size {
            g.push_back(sess);
        } else {
            sess.close();
        }
    }

    pub fn call(&self, payload: &json::Val, timeout_s: u64, idempotent: bool) -> Result<json::Val, String> {
        let attempts = if idempotent { 2 } else { 1 };
        let mut last_err = String::new();
        for att in 0..attempts {
            let mut sess = self.acquire()?;
            match sess.request(payload, timeout_s) {
                Ok(val) => {
                    self.release(sess);
                    return Ok(val);
                }
                Err(e) => {
                    sess.close();
                    let is_eof = e.starts_with("EOF:");
                    last_err = e;
                    if !is_eof || att + 1 >= attempts {
                        return Err(last_err);
                    }
                }
            }
        }
        Err(last_err)
    }

    #[allow(dead_code)]
    pub fn close_all(&self) {
        let mut g = self.pool.lock().unwrap();
        while let Some(mut s) = g.pop_front() {
            s.close();
        }
    }
}

static GLOBAL_MUX_POOL: OnceLock<Mutex<HashMap<String, Arc<SshMultiplexer>>>> = OnceLock::new();

pub fn get_or_create_mux(remote: &json::Val) -> Option<Arc<SshMultiplexer>> {
    let mcfg = MuxConfig::from_remote_val(remote)?;
    let key = mcfg.cache_key();
    let pool = GLOBAL_MUX_POOL.get_or_init(|| Mutex::new(HashMap::new()));
    let mut g = pool.lock().unwrap();
    if let Some(existing) = g.get(&key) {
        return Some(Arc::clone(existing));
    }
    let mux = Arc::new(SshMultiplexer::new(mcfg));
    g.insert(key, Arc::clone(&mux));
    Some(mux)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;
    use std::fs;

    fn find_python() -> Option<String> {
        for cand in ["python3", "python"] {
            if let Ok(out) = headless_command(cand)
                .args(["-c", "import sys; print(sys.version_info[0])"])
                .output()
            {
                if out.status.success() && String::from_utf8_lossy(&out.stdout).trim() == "3" {
                    return Some(cand.to_string());
                }
            }
        }
        None
    }

    #[test]
    fn ssh_mux_framed_ops_syntax_guard_and_eof_recovery() {
        let Some(py) = find_python() else { return };
        let base = std::env::temp_dir().join(format!("ferrum_mux_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        fs::create_dir_all(&base).unwrap();
        let target = base.join("sample.py");

        let mux = SshMultiplexer::with_local_cmd(
            vec![
                py,
                "-u".to_string(),
                "-c".to_string(),
                "import base64,sys;exec(base64.b64decode(sys.stdin.buffer.readline()).decode())".to_string(),
            ],
            1,
        );

        let mk = |pairs: Vec<(&str, json::Val)>| -> json::Val {
            let mut m = BTreeMap::new();
            for (k, v) in pairs {
                m.insert(k.to_string(), v);
            }
            json::Val::Obj(m)
        };

        let p = mux.call(&mk(vec![("op", json::Val::Str("ping".into()))]), 10, true).unwrap();
        assert_eq!(p.get("ok").and_then(|v| v.as_bool()), Some(true));

        let w = mux
            .call(
                &mk(vec![
                    ("op", json::Val::Str("write".into())),
                    ("path", json::Val::Str(target.to_string_lossy().into_owned())),
                    ("content", json::Val::Str("def greet():\n    return 'hello_mux'\n".into())),
                ]),
                10,
                false,
            )
            .unwrap();
        assert_eq!(w.get("rc").and_then(|v| v.as_usize()), Some(0));

        let r = mux
            .call(
                &mk(vec![
                    ("op", json::Val::Str("read".into())),
                    ("path", json::Val::Str(target.to_string_lossy().into_owned())),
                    ("start", json::Val::Num(1.0)),
                    ("end", json::Val::Num(5.0)),
                ]),
                10,
                true,
            )
            .unwrap();
        assert_eq!(r.get("total").and_then(|v| v.as_usize()), Some(2));
        assert!(r.get("out").and_then(|v| v.as_str()).unwrap().contains("hello_mux"));

        // Python syntax error refused by remote edit
        let bad = mux
            .call(
                &mk(vec![
                    ("op", json::Val::Str("edit".into())),
                    ("path", json::Val::Str(target.to_string_lossy().into_owned())),
                    ("old", json::Val::Str("return 'hello_mux'".into())),
                    ("new", json::Val::Str("return ('unclosed".into())),
                ]),
                10,
                false,
            )
            .unwrap();
        assert_eq!(bad.get("rc").and_then(|v| v.as_usize()), Some(1));
        assert!(bad.get("out").and_then(|v| v.as_str()).unwrap().contains("syntax error"));

        // Valid edit succeeds
        let ok_ed = mux
            .call(
                &mk(vec![
                    ("op", json::Val::Str("edit".into())),
                    ("path", json::Val::Str(target.to_string_lossy().into_owned())),
                    ("old", json::Val::Str("hello_mux".into())),
                    ("new", json::Val::Str("hello_edited".into())),
                ]),
                10,
                false,
            )
            .unwrap();
        assert_eq!(ok_ed.get("rc").and_then(|v| v.as_usize()), Some(0));

        // Grep finds edited token
        let g = mux
            .call(
                &mk(vec![
                    ("op", json::Val::Str("grep".into())),
                    ("path", json::Val::Str(base.to_string_lossy().into_owned())),
                    ("pattern", json::Val::Str("hello_edited".into())),
                ]),
                10,
                true,
            )
            .unwrap();
        assert!(g.get("out").and_then(|v| v.as_str()).unwrap().contains("sample.py"));

        // Simulate abrupt worker crash and confirm idempotent auto-recovery
        let popped = mux.pool.lock().unwrap().pop_back();
        if let Some(mut s) = popped {
            let _ = s.child.kill();
            let _ = s.child.wait();
            // Put dead-fd session back so acquire sees `alive=true` and hits EOF on request
            mux.pool.lock().unwrap().push_back(s);
        }
        let rec = mux.call(&mk(vec![("op", json::Val::Str("ping".into()))]), 10, true).unwrap();
        assert_eq!(rec.get("ok").and_then(|v| v.as_bool()), Some(true));

        // Non-blocking remote background job via bg_start (also verifies concurrent ping + bg_poll)
        let bg_cmd = format!(
            "{} -c \"import time; print('bg_start_ok', flush=True); time.sleep(0.8); print('bg_done_ok', flush=True)\"",
            if cfg!(windows) { "python" } else { "python3" }
        );
        let bg_res = mux
            .call(
                &mk(vec![
                    ("op", json::Val::Str("bg_start".into())),
                    ("job_id", json::Val::Str("mux_bg_1".into())),
                    ("command", json::Val::Str(bg_cmd)),
                    ("wait_s", json::Val::Num(0.1)),
                ]),
                10,
                false,
            )
            .unwrap();
        assert_eq!(bg_res.get("backgrounded").and_then(|v| v.as_bool()), Some(true));
        let p_mid = mux.call(&mk(vec![("op", json::Val::Str("ping".into()))]), 10, true).unwrap();
        assert_eq!(p_mid.get("ok").and_then(|v| v.as_bool()), Some(true));

        let mut finished = false;
        for _ in 0..30 {
            let poll = mux
                .call(
                    &mk(vec![
                        ("op", json::Val::Str("bg_poll".into())),
                        ("job_ids", json::Val::Arr(vec![json::Val::Str("mux_bg_1".into())])),
                    ]),
                    10,
                    true,
                )
                .unwrap();
            let j = poll.get("jobs").and_then(|m| m.get("mux_bg_1")).unwrap();
            if j.get("status").and_then(|v| v.as_str()) == Some("exited") {
                assert_eq!(j.get("rc").and_then(|v| v.as_i64()), Some(0));
                assert!(j.get("tail").and_then(|v| v.as_str()).unwrap_or("").contains("bg_done_ok"));
                finished = true;
                break;
            }
            thread::sleep(Duration::from_millis(100));
        }
        assert!(finished, "mux bg_start job did not finish in time");

        mux.close_all();
        let _ = fs::remove_dir_all(&base);
    }
}
