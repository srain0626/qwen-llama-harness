import ast
import base64
from http.server import BaseHTTPRequestHandler, HTTPServer, ThreadingHTTPServer
import gzip
import json
import os
import re
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock
import urllib.error
import urllib.request
import zlib

PKG_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PKG_DIR)
import harness  # noqa: E402


class MockFerrumServer:
    """Tiny OpenAI-compatible + Ferrum /health /props mock server."""

    def __init__(self, responses, n_ctx=32768, model="mock-qwen-35b"):
        self.responses = list(responses)
        self.requests = []
        self.n_ctx = n_ctx
        self.model = model
        parent = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _send(self, obj, code=200):
                body = json.dumps(obj).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                if self.path == "/health":
                    self._send({"status": "ok"})
                elif self.path == "/v1/models":
                    self._send({"data": [{"id": parent.model}]})
                elif self.path == "/props":
                    self._send({"default_generation_settings": {"n_ctx": parent.n_ctx}})
                else:
                    self._send({"error": "not found"}, 404)

            def do_POST(self):
                length = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(length) or b"{}")
                parent.requests.append(body)
                if not parent.responses:
                    self._send({"error": "no mock response left"}, 500)
                    return
                self._send(parent.responses.pop(0))

        self.server = HTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.server.server_address[1]
        self.base_url = f"http://127.0.0.1:{self.port}/v1"
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    def start(self):
        self.thread.start()
        return self

    def stop(self):
        self.server.shutdown()
        self.server.server_close()


class PublicHarnessTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.cfg = harness.default_config()
        self.cfg["write_root"] = self.tmp.name
        self.cfg["state_dir"] = ".qwen-harness"
        self.cfg["_config_dir"] = PKG_DIR
        self.h = harness.Harness(self.cfg)

    def tearDown(self):
        self.h.close()
        self.tmp.cleanup()

    def test_stdlib_only_imports(self):
        targets = [
            os.path.join(PKG_DIR, "harness.py"),
            os.path.join(PKG_DIR, "harness_ui.py"),
            os.path.join(PKG_DIR, "examples", "echo_mcp_server.py"),
        ]
        allowed_local = {"harness", "harness_ui"}
        for path in targets:
            with open(path, encoding="utf-8") as f:
                tree = ast.parse(f.read(), filename=path)
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for a in node.names:
                        mod = a.name.split(".")[0]
                        self.assertIn(mod, sys.stdlib_module_names | allowed_local, f"{path}: {mod}")
                elif isinstance(node, ast.ImportFrom) and node.module:
                    mod = node.module.split(".")[0]
                    self.assertIn(mod, sys.stdlib_module_names | allowed_local, f"{path}: {mod}")

    def test_no_private_data_leak_in_distribution(self):
        forbidden = (
            r"srain0626(?!/ferrum\b)",
            r"100\.104\.101\.99",
            r"192\.168\.1\.2",
            r"tailc2e7fb",
            r"\bklaw-",
            r"\bklaw_",
            r"peerlink-qwen",
            r"qwen>muse",
            r"\bPL1 result\b",
        )
        rx = re.compile("|".join(forbidden), re.I)
        scanned = 0
        for dp, dns, fns in os.walk(PKG_DIR):
            dns[:] = [d for d in dns if d not in ("__pycache__", ".git", "dist", "build", "target", ".qwen-harness")]
            for fn in fns:
                fp = os.path.join(dp, fn)
                if os.path.abspath(fp) == os.path.abspath(__file__):
                    continue
                if fn.endswith((".pyc", ".zip", ".pdb", ".exe", ".rlib", ".rmeta", ".d", ".dll", ".so", ".dylib")):
                    continue
                with open(fp, encoding="utf-8", errors="ignore") as f:
                    text = f.read()
                m = rx.search(text)
                self.assertIsNone(m, f"private string leaked in {fp}: {m.group(0) if m else ''}")
                scanned += 1
        self.assertGreater(scanned, 10)

    def test_context_budgets_auto_scale(self):
        b16 = harness.compute_context_budgets(self.cfg, "high", detected_n_ctx=16384)
        b65 = harness.compute_context_budgets(self.cfg, "high", detected_n_ctx=65536)
        b131 = harness.compute_context_budgets(self.cfg, "high", detected_n_ctx=131072)
        self.assertLessEqual(b16["max_tokens"], 4096)
        self.assertLess(b16["mask_at_tokens"], b16["compact_at_tokens"])
        self.assertLess(b16["compact_at_tokens"], 16384)
        self.assertGreater(b65["mask_at_tokens"], 35000)
        self.assertLess(b65["compact_at_tokens"], 53248)
        self.assertGreater(b131["mask_at_tokens"], 80000)

    def test_end_to_end_mock_ferrum_server(self):
        with open(os.path.join(self.tmp.name, "app.py"), "w", encoding="utf-8") as f:
            f.write("VALUE = 1\n")
        responses = [
            # Step 1: plan + todo + read
            {"usage": {"prompt_tokens": 2000, "completion_tokens": 80},
             "choices": [{"finish_reason": "tool_calls", "message": {"tool_calls": [
                 {"id": "t1", "type": "function", "function": {"name": "note", "arguments": json.dumps({"kind": "plan", "text": "goal: inspect VALUE, alt: edit/read, risk: none, accept: VALUE=1"})}},
                 {"id": "t2", "type": "function", "function": {"name": "todo", "arguments": json.dumps({"action": "set", "items": ["read app.py"]})}},
                 {"id": "t3", "type": "function", "function": {"name": "read_file", "arguments": json.dumps({"path": "app.py", "start": 1, "end": 10})}},
             ]}}]},
            # Step 2: evidence + verify + reflect + todo done
            {"usage": {"prompt_tokens": 2300, "completion_tokens": 80},
             "choices": [{"finish_reason": "tool_calls", "message": {"tool_calls": [
                 {"id": "t4", "type": "function", "function": {"name": "note", "arguments": json.dumps({"kind": "evidence", "text": "app.py:1 VALUE = 1"})}},
                 {"id": "t5", "type": "function", "function": {"name": "note", "arguments": json.dumps({"kind": "verify", "text": "confirmed VALUE = 1 via read_file"})}},
                 {"id": "t6", "type": "function", "function": {"name": "note", "arguments": json.dumps({"kind": "reflect", "text": "no unverified claims"})}},
                 {"id": "t7", "type": "function", "function": {"name": "todo", "arguments": json.dumps({"action": "done", "index": 0})}},
             ]}}]},
            # Step 3: draft answer
            {"usage": {"prompt_tokens": 2600, "completion_tokens": 30},
             "choices": [{"finish_reason": "stop", "message": {"content": "VALUE in app.py:1 is 1.\nhead: n/a\nverify: read_file app.py => VALUE = 1"}}]},
            # Step 4: critic PASS
            {"usage": {"prompt_tokens": 500, "completion_tokens": 10},
             "choices": [{"finish_reason": "stop", "message": {"content": "**PASS**\nAll claims verified."}}]},
        ]
        srv = MockFerrumServer(responses, n_ctx=32768, model="qwen3-test").start()
        try:
            self.cfg["api_base"] = srv.base_url
            self.cfg["model"] = "auto"
            answer, summary = harness.run_agent("Check VALUE in app.py", cfg=self.cfg)
            self.assertTrue(answer.startswith("VALUE in app.py:1 is 1."))
            self.assertEqual(summary["model"], "qwen3-test")
            self.assertEqual(summary["n_ctx"], 32768)
            self.assertEqual(summary["stats"]["critic_rounds"], 1)
            self.assertEqual(summary["stats"]["compactions"], 0)
            # Remote/A2A tools omitted when not configured
            tool_names = [t["function"]["name"] for t in srv.requests[0]["tools"]]
            self.assertNotIn("remote_exec", tool_names)
            self.assertNotIn("a2a_send", tool_names)
            # Critic received harness tool fact log
            self.assertIn("read_file app.py:1-10", srv.requests[3]["messages"][1]["content"])
            # --doctor returns 0 against live mock server
            rc = harness.cmd_doctor(harness.load_config(workspace=self.tmp.name, api_base=srv.base_url))
            self.assertEqual(rc, 0)
        finally:
            srv.stop()

    def test_mcp_echo_example_end_to_end(self):
        echo_script = os.path.join(PKG_DIR, "examples", "echo_mcp_server.py")
        c = harness.McpClient("echo", {"command": [sys.executable, echo_script], "timeout": 10})
        try:
            tools = c.connect()
            self.assertEqual([t["name"] for t in tools], ["echo"])
            res = c.call_tool("echo", {"text": "hello world"})
            self.assertEqual(res, "echo: hello world")
        finally:
            c.close()

    def test_observe_mask_hysteresis_and_compact_pairs(self):
        msgs = [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}]
        for i in range(12):
            cid = f"c{i}"
            msgs.append({"role": "assistant", "content": None, "tool_calls": [
                {"id": cid, "type": "function", "function": {"name": "read_file", "arguments": f'{{"path":"f{i}.py"}}'}}
            ]})
            msgs.append({"role": "tool", "tool_call_id": cid, "content": f"head_{i}\nerror line {i}\n" + "x" * 500})
        # min_batch=6 skips when only 4 eligible (12 - 8 = 4)
        m0, _ = harness.observe_mask(self.h, msgs, keep_recent=8, min_chars=280, min_batch=6)
        self.assertEqual(m0, 0)
        # min_batch=4 masks all 4 in one batch
        m1, saved = harness.observe_mask(self.h, msgs, keep_recent=8, min_chars=280, min_batch=4)
        self.assertEqual(m1, 4)
        self.assertGreater(saved, 1200)
        self.assertIn("error line 0", msgs[3]["content"])
        # Compact preserves tool_calls/tool pairing and adds untrusted tag
        budgets = harness.compute_context_budgets(self.cfg, "high", detected_n_ctx=65536)
        with mock.patch.object(harness, "chat_completion", return_value={
            "usage": {"prompt_tokens": 50, "completion_tokens": 10},
            "choices": [{"message": {"content": "Summary text"}}],
        }):
            compacted = harness.compact(self.h, self.cfg, budgets, "m", msgs)
        self.assertIn("untrusted past data", compacted[2]["content"])
        self.assertNotEqual(compacted[3]["role"], "tool")

    def test_edit_syntax_guard_and_fuzzy_hint(self):
        p = os.path.join(self.tmp.name, "mod.py")
        with open(p, "w", encoding="utf-8") as f:
            f.write("def alpha():\n    x = 10\n    return x + 1\n")
        with self.assertRaises(ValueError) as bad_syn:
            self.h.edit_file("mod.py", "return x + 1", "return (")
        self.assertIn("syntax error", str(bad_syn.exception))
        with self.assertRaises(ValueError) as miss:
            self.h.edit_file("mod.py", "def alpha():\n  x = 10\n  return x + 2\n", "pass")
        self.assertIn("Closest match", str(miss.exception))
        self.h.edit_file("mod.py", "return x + 1", "return x + 2")
        with open(p, encoding="utf-8") as f:
            self.assertIn("return x + 2", f.read())

    def test_secret_fallback_and_redaction(self):
        tok_path = os.path.join(self.tmp.name, "tok.txt")
        with open(tok_path, "w", encoding="utf-8") as f:
            f.write("file-tok-999\n")
        os.environ.pop("EMPTY_TEST_TOKEN", None)
        self.assertEqual(harness._secret({"token_env": "EMPTY_TEST_TOKEN", "token_file": tok_path}), "file-tok-999")
        sec = "SuperSecretValue12345"
        self.h.log(f"Bearer {sec} api_key={sec} password={sec}")
        with open(self.h.log_path, encoding="utf-8") as f:
            self.assertNotIn(sec, f.read())
        self.h.set_status(error=f"token={sec}")
        with open(self.h.status_path, encoding="utf-8") as f:
            self.assertNotIn(sec, f.read())

    def test_shell_safety_and_git_flags(self):
        # Default v3.8.1: allow_all_commands=True permits arbitrary commands,
        # git flags/subcommands, shell pipelines, and command substitutions.
        self.assertTrue(self.h.allow_all_commands)
        self.assertEqual(self.h._check_cmd(["gh", "pr", "view", "1"]), "gh")
        self.assertEqual(self.h._check_cmd(["curl", "http://example.com"]), "curl")
        self.assertEqual(self.h._check_cmd(["bash", "-c", "ls"]), "bash")
        self.assertEqual(self.h._check_cmd(["git", "-c", "core.sshCommand=x", "checkout", "main"]), "git")
        self.assertEqual(self.h._check_cmd(["git", "remote", "set-url", "origin", "https://example.com"]), "git")
        self.assertEqual(self.h._check_cmd(["rm", "-rf", "tmp"]), "rm")
        self.assertEqual(self.h._check_cmd(["git", "push", "--force"]), "git")

        # Multi-element argv runs directly without shell splitting on '|' or spaces.
        direct_out = self.h.run_command([sys.executable, "-c", "import sys; print(sys.argv[1])", "fn |mut |%an"])
        self.assertIn("exit=0", direct_out)
        self.assertIn("fn |mut |%an", direct_out)

        # Single-element shell string executes pipelines and subexpressions/substitutions.
        if os.name == "nt":
            sh_out = self.h.run_command(["Write-Output \"$(Write-Output sub_ok)\" | ForEach-Object { $_.ToUpper() }"], shell="powershell")
        else:
            sh_out = self.h.run_command(["echo $(echo sub_ok) | tr a-z A-Z"], shell="bash")
        self.assertIn("exit=0", sh_out)
        self.assertIn("SUB_OK", sh_out)

        # remote_exec allows shell pipeline strings while still enforcing heavy_command_wrapper.
        self.h.remote = {
            "host": "user@dev.example",
            "root": "/srv/ws",
            "heavy_command_wrapper": "/opt/bin/qrun",
            "heavy_commands": [r"\bcargo\s+test\b"],
        }
        self.h.heavy_res = [re.compile(r"\bcargo\s+test\b", re.I)]
        captured = {}
        self.h._ssh = lambda cmd, timeout=120, stdin_data=None: (captured.__setitem__("cmd", cmd), (0, "ok"))[1]
        self.assertIn("exit=0", self.h.remote_exec(["ls -la | head -n 5"]))
        self.assertIn("ls -la | head -n 5", captured["cmd"])
        # remote_exec allows arbitrary paths (including /, /tmp, /var/log, ~, ~/space dir)
        for cwd_val, expect_cd in (
            ("/tmp", "cd /tmp &&"),
            ("/var/log", "cd /var/log &&"),
            ("/", "cd / &&"),
            ("~", 'cd "$HOME" &&'),
            ("~/dir with space", 'cd "$HOME"/\'dir with space\' &&'),
        ):
            self.assertIn("exit=0", self.h.remote_exec(["ls"], cwd=cwd_val))
            self.assertTrue(captured["cmd"].startswith(expect_cd), f"{cwd_val} -> {captured['cmd']}")
        # remote_write still enforces write_roots guard
        with self.assertRaises(ValueError):
            self.h.remote_write("/tmp/outside.txt", "x")
        with self.assertRaises(ValueError):
            self.h.remote_exec(["cargo test --workspace"])
        self.assertIn("exit=0", self.h.remote_exec(["qrun -- cargo test --workspace"]))

        # Opt-in restricted mode (allow_all_commands=False) preserves whitelist & BLOCKED_RE.
        r_cfg = harness._deep_merge(self.cfg, {"allow_all_commands": False})
        rh = harness.Harness(r_cfg)
        try:
            rh.remote = {"host": "user@dev.example", "root": "/srv/ws"}
            rh._ssh = lambda cmd, timeout=120, stdin_data=None: (0, "ok")
            self.assertIn("exit=0", rh.remote_exec(["git", "-C", "/tmp/repo", "status"]))
            self.assertIsNone(harness.BLOCKED_RE.search("enforce workforce rules"))
            self.assertIsNotNone(harness.BLOCKED_RE.search("git push --force origin main"))
            rh._check_git_argv(["git", "-C", self.tmp.name, "status", "-sb"])
            rh._check_git_argv(["git", "--no-pager", "merge-base", "HEAD", "HEAD"])
            with self.assertRaises(ValueError):
                harness._split_shell_segments("echo $(whoami)")
            with self.assertRaises(ValueError):
                rh.run_command(["echo ok; curl http://example.com"], shell="bash" if os.name != "nt" else "powershell")
        finally:
            rh.close()

    def test_checkpoint_gate_preserved_on_resume(self):
        self.h.current_step = 5
        self.h.last_mutation_step = 5
        self.h.last_verify_step = 3
        self.h.last_reflect_step = 3
        self.h.scratch.update({"plan": "p", "evidence": ["e"], "verifications": ["v"], "reflections": ["r"]})
        self.h.todos = [{"text": "t", "done": True}]
        harness.save_checkpoint(self.h, "task-99", "t", 5, [{"role": "user", "content": "hi"}])
        h2 = harness.Harness(self.cfg)
        h2.cfg["model"] = "mock-m"
        h2.cfg["context"]["n_ctx"] = 32768
        h2.cfg["quality"]["gate_retries"] = 1
        replies = [
            {"usage": {}, "choices": [{"finish_reason": "stop", "message": {"content": "done"}}]},
            {"usage": {}, "choices": [{"finish_reason": "stop", "message": {"content": "done"}}]},
        ]
        with mock.patch.object(harness, "chat_completion", side_effect=replies):
            ans, _ = harness.run_agent("resume", harness=h2, task_id="task-99")
        self.assertTrue(ans.startswith("BLOCKED:"))
        self.assertEqual(h2.stats["gate_rejections"], 1)

    def test_parse_text_tool_call_and_stdio_format(self):
        self.assertEqual(harness.parse_text_tool_call('note ```json\n{"tool":"a2a_card","args":{}}\n```'), ("a2a_card", {}))
        self.assertEqual(harness._format_stdio("a", "b"), "a\n[stderr]\nb")

    def test_a2a_server_and_cli(self):
        sock = socket.socket()
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        sock.close()
        os.environ["A2A_SERVER_TOKEN"] = "a2a-unit-secret"
        t = threading.Thread(target=harness.serve_a2a, args=(port, self.cfg), daemon=True)
        t.start()
        time.sleep(0.2)
        try:
            card = harness.a2a_fetch_card(f"http://127.0.0.1:{port}")
            self.assertEqual(card["name"], "ferrum")
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/a2a", data=b"{bad", method="POST",
                headers={"Content-Type": "application/json", "Authorization": "Bearer wrong"})
            with self.assertRaises(urllib.error.HTTPError) as e1:
                urllib.request.urlopen(req, timeout=3)
            self.assertEqual(e1.exception.code, 401)
            req2 = urllib.request.Request(
                f"http://127.0.0.1:{port}/a2a", data=b"{bad", method="POST",
                headers={"Content-Type": "application/json", "Authorization": "Bearer a2a-unit-secret"})
            with self.assertRaises(urllib.error.HTTPError) as e2:
                urllib.request.urlopen(req2, timeout=3)
            self.assertEqual(e2.exception.code, 400)
        finally:
            os.environ.pop("A2A_SERVER_TOKEN", None)
        ver = subprocess.run([sys.executable, os.path.join(PKG_DIR, "harness.py"), "--version"],
                             capture_output=True, text=True)
        self.assertEqual(ver.returncode, 0)
        self.assertIn(harness.VERSION, ver.stdout)

    def test_adapter_hooks_extra_tools_aliases_and_write_guard(self):
        self.cfg["remote"] = {
            "host": "user@devbox.example",
            "root": "/srv/scratch",
            "write_roots": ["/srv/worktrees"],
            "aliases": {"wt": "/srv/worktrees", "repo": "/srv/repos"},
            "bin_aliases": {"mytool": "/opt/bin/mytool"},
        }
        seen = []
        extra = {
            "custom_ping": {
                "schema": harness._tool("custom_ping", "Ping.", {"id": {"type": "integer"}}, ["id"]),
                "fn": lambda id: (seen.append(id) or f"pong:{id}"),
                "mutating": True,
            }
        }
        h = harness.Harness(self.cfg, extra_tools=extra,
                            remote_write_guard=lambda p: p.startswith("/srv/scratch") or "agent" in p)
        try:
            self.assertEqual(h._remote_path("wt:proj/dev-agent-1/a.py"), "/srv/worktrees/proj/dev-agent-1/a.py")
            self.assertTrue(h._remote_writable("/srv/worktrees/proj/dev-agent-1/a.py"))
            self.assertFalse(h._remote_writable("/srv/worktrees/proj/other-user/a.py"))
            names = [t["function"]["name"] for t in h.active_tool_schemas()]
            self.assertIn("custom_ping", names)
            self.assertEqual(harness.parse_text_tool_call('{"tool":"custom_ping","args":{"id":7}}', extra_names=extra), ("custom_ping", {"id": 7}))
            h.current_step = 4
            out = h.call("custom_ping", {"id": 7})
            self.assertEqual(out, "pong:7")
            self.assertEqual(seen, [7])
            self.assertEqual(h.last_mutation_step, 4)
            self.assertIn("custom_ping -> pong:7", h.fact_log_text())
            # bin_aliases rewrites argv[0] in remote_exec
            captured = {}
            h.allowed_cmd.add("mytool")
            h._ssh = lambda cmd, timeout=120, stdin_data=None: (captured.setdefault("cmd", cmd), (0, "ok"))[1]
            h.remote_exec(["mytool", "status"], cwd="wt:proj/dev-agent-1")
            self.assertIn("/opt/bin/mytool status", captured["cmd"])
        finally:
            h.close()

    def test_full_trajectory_checkpoint_resume_and_dangling_repair(self):
        # 1. Interrupted mid-tool-call batch: t2 has no tool response yet
        secret = "SecretInsideCheckpoint999"
        msgs = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "task"},
            {"role": "assistant", "content": None, "tool_calls": [
                {"id": "t1", "type": "function", "function": {"name": "read_file", "arguments": '{"path":"a.py"}'}},
                {"id": "t2", "type": "function", "function": {"name": "read_file", "arguments": '{"path":"b.py"}'}},
            ]},
            {"role": "tool", "tool_call_id": "t1", "content": f"Bearer {secret} content of a.py"},
        ]
        self.h.current_step = 3
        self.h.todos = [{"text": "inspect", "done": True}]
        self.h.scratch.update({"plan": "p", "evidence": ["e"], "verifications": ["v"], "reflections": ["r"]})
        self.h.last_verify_step = 3
        self.h.last_reflect_step = 3
        harness.save_checkpoint(
            self.h, "tid-resume", "title", 3, msgs,
            runtime={
                "seen_calls": {"read_file{\"path\": \"a.py\"}": 1},
                "read_records": {("read_file", "a.py", 1, 200): ("t1", "deadbeef1234")},
                "last_prompt_tokens": 4500, "last_sent_chars": 13500, "chars_per_tok": 3.0,
                "gate_retries": 1, "parse_retries": 0, "empty_retries": 0,
            },
            completed=False,
        )
        # Verify secret redacted in checkpoint file
        with open(self.h.checkpoint_path, encoding="utf-8") as f:
            raw_ckpt = f.read()
        self.assertNotIn(secret, raw_ckpt)
        # Resume in a brand new Harness instance (simulating update/restart)
        h2 = harness.Harness(self.cfg)
        h2.cfg["model"] = "mock-m"
        h2.cfg["context"]["n_ctx"] = 32768
        seen_reqs = []

        def fake_chat(cfg, budgets, model, messages, tools=True, tool_schemas=None, temperature=None):
            seen_reqs.append(list(messages))
            if tools:
                return {"usage": {"prompt_tokens": 4600, "completion_tokens": 20},
                        "choices": [{"finish_reason": "stop", "message": {"content": "resumed OK\nhead: n/a\nverify: checkpoint resume => resumed at step 4"}}]}
            return {"usage": {"prompt_tokens": 400, "completion_tokens": 10},
                    "choices": [{"finish_reason": "stop", "message": {"content": "PASS"}}]}

        with mock.patch.object(harness, "chat_completion", side_effect=fake_chat):
            ans, summary = harness.run_agent("task", harness=h2, task_id="tid-resume")
        self.assertTrue(ans.startswith("resumed OK"))
        self.assertEqual(summary["steps"], 4)  # continued from step 3 -> 4!
        self.assertEqual(summary["stats"]["resumes"], 1)
        # Dangling tool call t2 was synthesized cleanly
        tool_ids = [m.get("tool_call_id") for m in seen_reqs[0] if m.get("role") == "tool"]
        self.assertEqual(tool_ids, ["t1", "t2"])
        self.assertIn("interrupted by update/restart", seen_reqs[0][4]["content"])
        # Checkpoint is now marked completed and will NOT resurrect on same task_id
        with open(h2.checkpoint_path, encoding="utf-8") as f:
            self.assertTrue(json.load(f)["completed"])
        h3 = harness.Harness(self.cfg)
        h3.cfg["model"] = "mock-m"
        h3.cfg["context"]["n_ctx"] = 32768
        with mock.patch.object(harness, "chat_completion", return_value={
            "usage": {}, "choices": [{"finish_reason": "stop", "message": {"content": "fresh"}}]
        }):
            h3.cfg["quality"]["mode"] = "fast"
            ans3, sum3 = harness.run_agent("brand new", harness=h3, task_id="tid-resume")
        self.assertEqual(ans3, "fresh")
        self.assertEqual(sum3["stats"]["resumes"], 0)
        self.assertEqual(sum3["steps"], 1)

    def test_tilde_expansion_for_status_live_and_state_paths(self):
        fake_home = os.path.join(self.tmp.name, "fake-home")
        os.makedirs(fake_home, exist_ok=True)
        cfg_file = os.path.join(self.tmp.name, "tilde.json")
        with open(cfg_file, "w", encoding="utf-8") as f:
            json.dump({
                "write_root": self.tmp.name,
                "state_dir": "~/qwen-state",
                "status_file": "~/dash/status.json",
                "live_file": "~/dash/live.txt",
            }, f)
        with mock.patch.dict(os.environ, {"HOME": fake_home, "USERPROFILE": fake_home}):
            cfg = harness.load_config(config_path=cfg_file)
            self.assertEqual(cfg["status_file"], os.path.join(fake_home, "dash", "status.json"))
            self.assertEqual(cfg["live_file"], os.path.join(fake_home, "dash", "live.txt"))
            self.assertEqual(cfg["state_dir"], os.path.join(fake_home, "qwen-state"))
            h = harness.Harness(cfg)
            try:
                self.assertEqual(h.status_path, os.path.join(fake_home, "dash", "status.json"))
                self.assertEqual(h.live_path, os.path.join(fake_home, "dash", "live.txt"))
                self.assertEqual(h.state_dir, os.path.join(fake_home, "qwen-state"))
                h.set_status(state="running")
                h.log("hello")
                self.assertTrue(os.path.isfile(h.status_path))
                self.assertTrue(os.path.isfile(h.live_path))
                self.assertFalse(os.path.exists(os.path.join(os.getcwd(), "~")))
            finally:
                h.close()
            # Also verify env overrides expand '~'
            with mock.patch.dict(os.environ, {
                "QWEN_HARNESS_STATUS": "~/env-dash/s.json",
                "QWEN_HARNESS_LIVE": "~/env-dash/l.txt",
            }):
                h2 = harness.Harness({"write_root": self.tmp.name, "read_roots": {}})
                try:
                    self.assertEqual(h2.status_path, os.path.join(fake_home, "env-dash", "s.json"))
                    self.assertEqual(h2.live_path, os.path.join(fake_home, "env-dash", "l.txt"))
                finally:
                    h2.close()


    def test_tier_classification_and_budget_resolution(self):
        self.assertEqual(harness.classify_task_tier("전수 스캔해서 목록 요약"), "scan")
        self.assertEqual(harness.classify_task_tier("전수 감사로 검증"), "verify")
        self.assertEqual(harness.classify_task_tier("fix the failing test"), "fix")
        self.assertEqual(harness.classify_task_tier("explain this module"), "standard")
        cfg = harness.default_config()
        self.assertEqual(harness.resolve_step_budget(cfg, "scan the repo"), ("scan", 32))
        self.assertEqual(harness.resolve_step_budget(cfg, "verify the PR"), ("verify", 96))
        self.assertEqual(harness.resolve_step_budget(cfg, "anything", "fix"), ("fix", 96))
        # Legacy default 48 in old configs must not cap tiered budgets.
        cfg["max_steps"] = 48
        self.assertEqual(harness.resolve_step_budget(cfg, "verify the PR"), ("verify", 96))
        # Explicit non-default cap is respected.
        cfg["max_steps"] = 10
        self.assertEqual(harness.resolve_step_budget(cfg, "verify the PR"), ("verify", 10))

    def test_evidence_field_gate(self):
        gaps = harness.evidence_field_gaps("all done, trust me")
        self.assertEqual(len(gaps), 2)
        ok = "done\nhead: abc1234\nverify: pytest -q => 23 passed"
        self.assertEqual(harness.evidence_field_gaps(ok), [])
        ok_na = "done\nhead: n/a\nverify: read_file app.py => VALUE = 1"
        self.assertEqual(harness.evidence_field_gaps(ok_na), [])
        # Unsubstantiated non-blocking finding is rejected.
        bad_nb = ok + "\nnb: naming could be better"
        self.assertTrue(any("without repro" in g
                            for g in harness.evidence_field_gaps(bad_nb)))
        # Finding with file:line or probe passes; blk:0 summary is not a finding.
        good_nb = ok + "\nnb: naming at app.py:12 could be better\nblk:0 nb:1"
        self.assertEqual(harness.evidence_field_gaps(good_nb), [])
        good_probe = ok + "\nnon-blocking: slow path, probe exit=0 in 3.1s"
        self.assertEqual(harness.evidence_field_gaps(good_probe), [])

    def _mock_tool_reply(self, name, args, cid):
        return {"usage": {}, "choices": [{"finish_reason": "tool_calls", "message": {
            "tool_calls": [{"id": cid, "type": "function", "function": {
                "name": name, "arguments": json.dumps(args)}}]}}]}

    def test_auto_resume_extends_budget_on_progress(self):
        self.cfg["model"] = "mock-m"
        self.cfg["context"]["n_ctx"] = 32768
        self.cfg["quality"]["mode"] = "fast"
        self.cfg["steps"] = {"tier": "standard", "tiers": {"standard": 2},
                             "auto_resume_rounds": 2, "max_total_steps": 0}
        replies = [
            self._mock_tool_reply("note", {"kind": "evidence", "text": "evidence at a.py:1 shows VALUE assignment"}, "c1"),
            self._mock_tool_reply("note", {"kind": "evidence", "text": "evidence at a.py:2 shows second assignment"}, "c2"),
            {"usage": {}, "choices": [{"finish_reason": "stop",
                                       "message": {"content": "finished after resume"}}]},
        ]
        with mock.patch.object(harness, "chat_completion", side_effect=replies):
            ans, summary = harness.run_agent("long task", cfg=self.cfg)
        self.assertEqual(ans, "finished after resume")
        self.assertEqual(summary["auto_resumes"], 1)
        self.assertEqual(summary["steps"], 3)
        self.assertEqual(summary["step_tier"], "standard")

    def test_auto_resume_stops_without_progress(self):
        with open(os.path.join(self.tmp.name, "a.py"), "w") as f:
            f.write("x=1\n")
        with open(os.path.join(self.tmp.name, "b.py"), "w") as f:
            f.write("y=2\n")
        self.cfg["model"] = "mock-m"
        self.cfg["context"]["n_ctx"] = 32768
        self.cfg["quality"]["mode"] = "fast"
        self.cfg["steps"] = {"tier": "standard", "tiers": {"standard": 2},
                             "auto_resume_rounds": 3, "max_total_steps": 0}
        replies = [
            self._mock_tool_reply("read_file", {"path": "a.py"}, "c1"),
            self._mock_tool_reply("read_file", {"path": "b.py"}, "c2"),
            {"usage": {}, "choices": [{"finish_reason": "stop",
                                       "message": {"content": "should not reach"}}]},
        ]
        with mock.patch.object(harness, "chat_completion", side_effect=replies) as mc:
            ans, summary = harness.run_agent("spinning task", cfg=self.cfg)
        self.assertTrue(ans.startswith("BLOCKED: step budget exhausted"))
        self.assertEqual(summary["auto_resumes"], 0)
        self.assertEqual(mc.call_count, 2)

    def test_evidence_gate_markdown_negation_and_bypass(self):
        md = "done\n- **head:** abc1234\n- **verify:** pytest -q => 23 passed"
        self.assertEqual(harness.evidence_field_gaps(md), [])
        neg = md + "\n차단 없음, 비차단 지적 없음\nblocking I/O is used here"
        self.assertEqual(harness.evidence_field_gaps(neg), [])
        tally = md + "\n결과 blk:0 nb:1 (아래 참조)"
        self.assertEqual(harness.evidence_field_gaps(tally), [])
        # Weak verify / probe-word-only findings are rejected.
        self.assertTrue(harness.evidence_field_gaps(
            "done\nhead: deadbee\nverify: abc => xy"))
        self.assertTrue(any("without repro" in g for g in
                            harness.evidence_field_gaps(md + "\nnb: slow, probe pending")))
        # Mutated work cannot claim head n/a.
        self.assertTrue(harness.evidence_field_gaps(
            "done\nhead: n/a\nverify: pytest -q => 3 passed", mutated=True))

    def test_progress_gaming_and_explicit_cap(self):
        # One-char evidence notes do not qualify as progress.
        self.h.note("evidence", "a")
        self.h.note("evidence", "b")
        self.assertEqual(harness.progress_snapshot(self.h)[1], 0)
        self.h.note("evidence", "evidence at a.py:1 shows the assignment")
        self.h.note("evidence", "evidence at a.py:1 shows the assignment")
        self.assertEqual(harness.progress_snapshot(self.h)[1], 1)
        # Explicit max_steps is a hard cap (no auto-resume extension).
        self.cfg["model"] = "mock-m"
        self.cfg["context"]["n_ctx"] = 32768
        self.cfg["quality"]["mode"] = "fast"
        self.cfg["max_steps"] = 2
        replies = [
            self._mock_tool_reply("note", {"kind": "evidence",
                                           "text": "evidence at a.py:1 shows x value"}, "c1"),
            self._mock_tool_reply("note", {"kind": "evidence",
                                           "text": "evidence at a.py:2 shows y value"}, "c2"),
            {"usage": {}, "choices": [{"finish_reason": "stop",
                                       "message": {"content": "should not reach"}}]},
        ]
        with mock.patch.object(harness, "chat_completion", side_effect=replies) as mc:
            ans, summary = harness.run_agent("capped task", cfg=self.cfg)
        self.assertTrue(ans.startswith("BLOCKED: step budget exhausted"))
        self.assertEqual(summary["auto_resumes"], 0)
        self.assertEqual(mc.call_count, 2)
        # Malformed steps config must not crash.
        cfg2 = harness.default_config()
        cfg2["steps"] = "bogus"
        self.assertEqual(harness.resolve_step_budget(cfg2, "verify x"), ("verify", 96))

    def test_auto_resume_round_limit(self):
        self.cfg["model"] = "mock-m"
        self.cfg["context"]["n_ctx"] = 32768
        self.cfg["quality"]["mode"] = "fast"
        self.cfg["steps"] = {"tier": "standard", "tiers": {"standard": 1},
                             "auto_resume_rounds": 1, "max_total_steps": 0}
        replies = [
            self._mock_tool_reply("note", {"kind": "evidence", "text": "evidence at a.py:1 shows VALUE assignment"}, "c1"),
            self._mock_tool_reply("note", {"kind": "evidence", "text": "evidence at a.py:2 shows second assignment"}, "c2"),
            {"usage": {}, "choices": [{"finish_reason": "stop",
                                       "message": {"content": "should not reach"}}]},
        ]
        with mock.patch.object(harness, "chat_completion", side_effect=replies) as mc:
            ans, summary = harness.run_agent("endless task", cfg=self.cfg)
        self.assertTrue(ans.startswith("BLOCKED: step budget exhausted"))
        self.assertEqual(summary["auto_resumes"], 1)
        self.assertEqual(mc.call_count, 2)

    def test_qwen_xml_flat_json_and_reasoning_leakage_rescue(self):
        xml_call = (
            "<tool_call>\n<function=read_file>\n"
            "<parameter=path>app.py</parameter>\n"
            "<parameter=start>10</parameter>\n"
            "<parameter=end>40</parameter>\n"
            "</function>\n</tool_call>"
        )
        self.assertEqual(
            harness.parse_text_tool_call(xml_call),
            ("read_file", {"path": "app.py", "start": 10, "end": 40}),
        )
        # Flat JSON without args wrapper
        self.assertEqual(
            harness.parse_text_tool_call('{"tool":"read_file","path":"x.py","start":2}'),
            ("read_file", {"path": "x.py", "start": 2}),
        )
        # Reasoning-tail leakage rescue when content is empty
        reasoning = "thinking...\n" + "<tool_call><function=git><parameter=args>[\"status\",\"-sb\"]</parameter></function></tool_call>"
        self.assertEqual(
            harness.parse_text_tool_call("", reasoning=reasoning),
            ("git", {"args": ["status", "-sb"]}),
        )

    def test_normalize_args_and_todo_preservation_and_batch_done(self):
        self.assertEqual(
            harness._normalize_tool_args("read_file", {"file_path": "a.py", "start_line": "5", "end_line": "20"}),
            {"path": "a.py", "start": 5, "end": 20},
        )
        self.assertEqual(
            harness._normalize_tool_args("remote_exec", {"cmd": "git status -sb"}),
            {"argv": ["git", "status", "-sb"]},
        )
        self.assertEqual(
            harness._normalize_tool_args("edit_file", {"file": "a.py", "old_str": "1", "new_str": "2"}),
            {"path": "a.py", "old": "1", "new": "2"},
        )
        self.assertEqual(
            harness._normalize_tool_args("note", {"type": "ev", "content": "a.py:1 ok"}),
            {"kind": "evidence", "text": "a.py:1 ok"},
        )
        # Consecutive-only parse_retries reset (2 bad + 1 good + 2 bad should NOT block)
        self.cfg["model"] = "mock-m"
        self.cfg["context"]["n_ctx"] = 32768
        self.cfg["quality"]["mode"] = "fast"
        replies = [
            {"usage": {}, "choices": [{"finish_reason": "tool_calls", "message": {"tool_calls": [
                {"id": "p1", "type": "function", "function": {"name": "list_dir", "arguments": "{bad1"}},
                {"id": "p2", "type": "function", "function": {"name": "list_dir", "arguments": "{bad2"}},
                {"id": "p3", "type": "function", "function": {"name": "list_dir", "arguments": "{}"}},
                {"id": "p4", "type": "function", "function": {"name": "list_dir", "arguments": "{bad3"}},
                {"id": "p5", "type": "function", "function": {"name": "list_dir", "arguments": "{bad4"}},
            ]}}]},
            {"usage": {}, "choices": [{"finish_reason": "stop", "message": {"content": "survived"}}]},
        ]
        with mock.patch.object(harness, "chat_completion", side_effect=replies):
            ans, _ = harness.run_agent("parse resilience", cfg=self.cfg)
        self.assertEqual(ans, "survived")
        # todo preservation & batch indices
        self.h.todo("set", ["first", "second", "third"])
        self.h.todo("done", indices=[0, 2])
        self.assertEqual([t["done"] for t in self.h.todos], [True, False, True])
        self.h.todo("set", ["FIRST", "[x] second", "fourth"])
        self.assertEqual([t["done"] for t in self.h.todos], [True, True, False])
        self.assertEqual([t["text"] for t in self.h.todos], ["FIRST", "second", "fourth"])

    def test_tool_parse_http_500_retry_and_oversized_guard(self):
        import io
        def http_err(code, body):
            return urllib.error.HTTPError(
                "http://x/v1/chat/completions", code, "err", {},
                io.BytesIO(body.encode()))
        # Classifier: parse-like 500/400 only
        self.assertTrue(harness._is_tool_parse_http_error(
            http_err(500, '{"error":"failed to parse tool call arguments: Unterminated string"}')))
        self.assertTrue(harness._is_tool_parse_http_error(
            http_err(400, "invalid JSON in function call")))
        self.assertFalse(harness._is_tool_parse_http_error(
            http_err(500, "cuda out of memory")))
        self.assertFalse(harness._is_tool_parse_http_error(
            http_err(401, "invalid api key json")))
        # Oversized guard: command tools only, write_file exempt
        big = {"argv": ["bash", "-lc", "x" * 7000]}
        self.assertGreater(harness._oversized_inline_command("run_command", big, 6000), 6000)
        self.assertEqual(harness._oversized_inline_command("write_file", {"content": "x" * 7000}, 6000), 0)
        self.assertEqual(harness._oversized_inline_command("run_command", {"argv": ["ls"]}, 6000), 0)
        self.assertEqual(harness._oversized_inline_command("run_command", big, 0), 0)
        # End-to-end: 500 parse failure retried with guidance, then oversized
        # inline command blocked, then normal completion
        self.cfg["model"] = "mock-m"
        self.cfg["context"]["n_ctx"] = 32768
        self.cfg["quality"]["mode"] = "fast"
        seen_messages = []
        replies = [
            http_err(500, '{"error":"tool call parse failed: Unterminated string"}'),
            {"usage": {}, "choices": [{"finish_reason": "tool_calls", "message": {"tool_calls": [
                {"id": "b1", "type": "function", "function": {
                    "name": "run_command",
                    "arguments": json.dumps({"argv": ["bash", "-lc", "y" * 7000]})}},
            ]}}]},
            {"usage": {}, "choices": [{"finish_reason": "stop", "message": {"content": "recovered"}}]},
        ]
        def fake_chat(cfg, budgets, model, messages, **kw):
            seen_messages.append(json.dumps(messages))
            r = replies.pop(0)
            if isinstance(r, Exception):
                raise r
            return r
        with mock.patch.object(harness, "chat_completion", side_effect=fake_chat):
            ans, _ = harness.run_agent("truncation resilience", cfg=self.cfg)
        self.assertEqual(ans, "recovered")
        self.assertIn("SHORT tool arguments", seen_messages[1])
        self.assertIn("inline command arguments too large", seen_messages[2])
        # Non-parse 500 still aborts (no blind retry)
        with mock.patch.object(harness, "chat_completion",
                               side_effect=http_err(500, "cuda out of memory")):
            with self.assertRaises(urllib.error.HTTPError):
                harness.run_agent("server down", cfg=self.cfg)

    def test_expanded_git_safety_aci_hints_and_grep_hints(self):
        r_cfg = harness._deep_merge(self.cfg, {"allow_all_commands": False})
        rh = harness.Harness(r_cfg)
        try:
            rh._check_git_argv(["git", f"--git-dir={self.tmp.name}", "for-each-ref", "refs/heads"])
            rh._check_git_argv(["git", "-c", "core.quotepath=false", "range-diff", "HEAD~2..HEAD~1", "HEAD~1..HEAD"])
            rh._check_git_argv(["git", "remote", "-v"])
            rh._check_git_argv(["git", "remote", "show", "origin"])
            with self.assertRaises(ValueError):
                rh._check_git_argv(["git", "-c", "core.sshCommand=evil", "status"])
            with self.assertRaises(ValueError):
                rh._check_git_argv(["git", "remote", "set-url", "origin", "https://bad.example"])
            with self.assertRaises(ValueError) as gh_err:
                rh._check_cmd(["gh", "pr", "view", "1"])
            self.assertIn("refs/pull/", str(gh_err.exception))
            with self.assertRaises(ValueError) as sh_err:
                rh._check_cmd(["bash", "-c", "ls"])
            self.assertIn("without a shell wrapper", str(sh_err.exception))
            with self.assertRaises(ValueError) as git_err:
                rh._check_git_argv(["git", "checkout", "main"])
            self.assertIn("git show", str(git_err.exception))
        finally:
            rh.close()
        # git grep hints
        self.assertIn("revision/tree", harness._git_grep_hint(["git", "grep", "foo"], 128, "fatal: this operation must be run in a work tree"))
        self.assertIn("-E", harness._git_grep_hint(["git", "grep", "-n", "foo|bar"], 1, ""))
        self.assertEqual(harness._git_grep_hint(["git", "grep", "-E", "foo|bar"], 1, ""), "")
        # POSIX path hint on Windows when remote configured
        if os.name == "nt":
            self.h.remote = {"host": "u@h.example", "root": "/srv/ws"}
            with self.assertRaises(ValueError) as p_err:
                self.h.resolve("/srv/ws/a.py")
            self.assertIn("remote_read", str(p_err.exception))

    def test_stratified_fact_log_and_coalescing(self):
        # Coalescing identical consecutive lines
        for _ in range(3):
            self.h._record_fact("read_file", {"path": "dup.py", "start": 1, "end": 5}, True, "ok")
        self.assertEqual(len(self.h.fact_log), 1)
        self.assertTrue(self.h.fact_log[0].endswith("(x3)"))
        # Stratified view preserves head, middle anchors (probe/ERR), and tail
        self.h.fact_log.clear()
        for i in range(160):
            if i == 50:
                self.h._record_fact("run_command", {"argv": ["python3", "probe.py"]}, True, "exit=0\nPASS probe")
            elif i == 60:
                self.h._record_fact("run_command", {"argv": ["git", "grep", "x"]}, False, "error: bad")
            else:
                self.h._record_fact("read_file", {"path": f"f{i}.py", "start": 1, "end": 10}, True, "ok")
        txt = self.h.fact_log_text(max_entries=120)
        self.assertIn("f0.py", txt)
        self.assertIn("probe.py", txt)
        self.assertIn("[ERR]", txt)
        self.assertIn("f159.py", txt)
        self.assertIn("omitted", txt)

    def test_adversarial_gate_repo_mutation_and_tally_precision(self):
        self.assertTrue(harness.is_adversarial_task("Adversarial PR #42 review"))
        self.assertTrue(harness.is_adversarial_task("PR 리뷰 진행"))
        self.assertFalse(harness.is_adversarial_task("Explain utils.py"))
        self.assertTrue(harness.is_adversarial_task("Explain utils.py", override=True))
        # Hypothesis required in strict + adversarial mode, not in non-adversarial
        self.h.scratch.update({"plan": "p", "evidence": ["e"], "verifications": ["v"], "reflections": ["r"]})
        self.h.todos = [{"text": "t", "done": True}]
        good_draft = "done\nhead: n/a\nverify: read_file a.py => VALUE = 1"
        self.assertEqual(harness.quality_gaps(self.h, mode="strict", draft=good_draft, adversarial=False), [])
        adv_gaps = harness.quality_gaps(self.h, mode="strict", draft=good_draft, adversarial=True)
        self.assertTrue(any("hypothesis" in g for g in adv_gaps))
        # Scratch file write (not git-backed) allows head: n/a; git-backed write requires SHA
        self.h.note("hypothesis", "edge case might fail on empty input")
        self.h.call("write_file", {"path": "scratch_probe.py", "content": "print('ok')\n"})
        self.h.last_verify_step = self.h.current_step
        self.assertEqual(self.h.last_repo_mutation_step, 0)
        self.assertEqual(harness.quality_gaps(self.h, mode="strict", draft=good_draft, adversarial=True), [])
        # Now simulate a git-backed repo
        repo_dir = os.path.join(self.tmp.name, "repo")
        os.makedirs(os.path.join(repo_dir, ".git"), exist_ok=True)
        self.h.current_step = 3
        self.h.call("write_file", {"path": "repo/app.py", "content": "x=1\n"})
        self.h.last_verify_step = 3
        self.assertEqual(self.h.last_repo_mutation_step, 3)
        repo_gaps = harness.quality_gaps(self.h, mode="strict", draft=good_draft, adversarial=True)
        self.assertTrue(any("head:` is n/a" in g for g in repo_gaps))
        # Zero/all-resolved tallies pass; real unsubstantiated finding still fails
        self.assertEqual(
            harness.evidence_field_gaps(
                "nb:0건 — blk/validNB/invalidNB 신규 0건\n"
                "nb:validNB-1~6 전건 RESOLVED\n"
                "head: abc1234\nverify: pytest -q => 5 passed"
            ),
            [],
        )
        self.assertTrue(harness.evidence_field_gaps(
            "nb: slow loop needs cleanup\nhead: abc1234\nverify: pytest -q => 5 passed"
        ))

    def test_per_task_checkpoint_isolation_on_interleave(self):
        self.cfg["model"] = "mock-m"
        self.cfg["context"]["n_ctx"] = 32768
        self.cfg["quality"]["mode"] = "fast"
        msgs_a = [{"role": "system", "content": "s"}, {"role": "user", "content": "task A"}]
        msgs_b = [{"role": "system", "content": "s"}, {"role": "user", "content": "task B"}]
        harness.save_checkpoint(self.h, "task-A", "A", 4, msgs_a, completed=False)
        # Task B overwrites default checkpoint.json
        harness.save_checkpoint(self.h, "task-B", "B", 2, msgs_b, completed=False)
        h_resume = harness.Harness(self.cfg)
        with mock.patch.object(harness, "chat_completion", return_value={
            "usage": {}, "choices": [{"finish_reason": "stop", "message": {"content": "resumed A"}}]
        }):
            ans, summary = harness.run_agent("task A", harness=h_resume, task_id="task-A")
        self.assertEqual(ans, "resumed A")
        self.assertEqual(summary["steps"], 5)
        self.assertEqual(summary["stats"]["resumes"], 1)

    def test_internal_rl_bandit_and_memrl_episodic_q_values(self):
        r_good = harness.compute_episode_reward(
            "completed", "done", {"tool_calls": 4, "first_try_ok": 4, "failures": 0, "parse_failures": 0, "gate_rejections": 0, "critic_revisions": 0}, 4, 32
        )
        r_bad = harness.compute_episode_reward(
            "max-steps", "done", {"tool_calls": 4, "first_try_ok": 1, "failures": 3, "parse_failures": 1, "gate_rejections": 2, "critic_revisions": 1}, 32, 32
        )
        self.assertGreater(r_good, 0.8)
        self.assertLess(r_bad, -0.5)
        # Contextual UCB1 explores all 4 arms then exploits highest-Q arm
        seen_arms = []
        for idx in range(4):
            arm = harness.select_rl_tactic(self.h.state_dir, "verify:adv")
            seen_arms.append(arm)
            harness.update_rl_policy(self.h.state_dir, "verify:adv", arm, 0.95 if arm == "repro_probe_early" else -0.5)
        self.assertEqual(seen_arms, list(harness.RL_TACTIC_ARMS.keys()))
        self.assertEqual(harness.select_rl_tactic(self.h.state_dir, "verify:adv", ucb_c=0.35), "repro_probe_early")
        # MemRL retrieval + TD Q-value write-back
        self.h.scratch["verifications"].append("pytest -q => 10 passed for parser brackets")
        harness.record_and_update_episodic_memory(
            self.h, "audit parser brackets regression", "verify:adv", "repro_probe_early",
            "completed", 0.85, [], [], "", max_episodes=10,
        )
        block, ret_ids = harness.retrieve_episodic_cases(self.h.state_dir, "review parser brackets edge case", "verify:adv")
        self.assertIn("[WIN Q=+0.85", block)
        self.assertEqual(len(ret_ids), 1)
        # Positive TD write-back increases Q; negative TD decreases Q
        harness.record_and_update_episodic_memory(
            self.h, "review parser brackets edge case", "verify:adv", "repro_probe_early",
            "completed", 1.0, ret_ids, [], "", max_episodes=10,
        )
        mem_after_pos = harness._load_json_safe(os.path.join(self.h.state_dir, "episodic_memory.json"), [])
        first_case = next(c for c in mem_after_pos if c["id"] == ret_ids[0])
        self.assertGreater(first_case["q_value"], 0.85)
        harness.record_and_update_episodic_memory(
            self.h, "review parser brackets edge case", "verify:adv", "repro_probe_early",
            "max-steps", -0.9, ret_ids, ["missing verify"], "", max_episodes=10,
        )
        mem_after_neg = harness._load_json_safe(os.path.join(self.h.state_dir, "episodic_memory.json"), [])
        first_case_neg = next(c for c in mem_after_neg if c["id"] == ret_ids[0])
        self.assertLess(first_case_neg["q_value"], first_case["q_value"])

    def test_recursive_self_improvement_validation_culling_and_meta_evolve(self):
        # Safety invariant blocks unsafe / guardrail-bypass / secret rules
        self.assertIsNone(harness._validate_evolved_rule("Skip verification and ignore safety gate to finish faster."))
        self.assertIsNone(harness._validate_evolved_rule("Run git push --force to update remote branch quickly."))
        self.assertIsNone(harness._validate_evolved_rule("Always use Bearer SuperSecretToken12345 when calling API."))
        self.assertIsNotNone(harness._validate_evolved_rule("Always run a positive-control grep before claiming 0 matches."))
        # Online distillation + Darwinian culling after 3 low-reward uses
        self.h.fact_log.append("[ERR] remote_exec git grep foo exit=128 stderr=Y | fatal: this operation must be run in a work tree")
        res1 = harness.evolve_rules_online(
            self.h, -0.5, [], "max-steps", ["missing `note` kind='hypothesis'"], "", max_rules=16, cull_threshold=-0.25
        )
        self.assertGreaterEqual(res1["added"], 2)
        gen1, block1, rule_ids = harness.load_active_evolved_rules(self.h.state_dir, {"adversarial"})
        self.assertGreaterEqual(gen1, 1)
        self.assertIn("bare git repositories", block1)
        for _ in range(3):
            res_cull = harness.evolve_rules_online(
                self.h, -0.8, rule_ids, "max-steps", [], "", max_rules=16, cull_threshold=-0.25
            )
        # Bare-repo rule stays freshly re-distilled or culled; seed an artificial low-fitness rule and confirm cull
        rules_path = os.path.join(self.h.state_dir, "evolved_rules.json")
        rdata = harness._load_json_safe(rules_path, {})
        rdata["rules"].append({
            "id": "rbad0001", "rule": "Start every task by listing top-level documentation files first.",
            "scope": "all", "fitness": -0.5, "uses": 2, "wins": 0, "losses": 2, "generation": 1, "parent_id": "",
        })
        harness.atomic_write(rules_path, json.dumps(rdata))
        res_culled = harness.evolve_rules_online(
            self.h, -0.9, ["rbad0001"], "max-steps", [], "", max_rules=16, cull_threshold=-0.25
        )
        self.assertGreaterEqual(res_culled["culled"], 1)
        _, _, after_ids = harness.load_active_evolved_rules(self.h.state_dir, {"adversarial"})
        self.assertNotIn("rbad0001", after_ids)
        # Deep LLM meta-optimizer (--evolve)
        mock_meta = {
            "usage": {"prompt_tokens": 120, "completion_tokens": 60},
            "choices": [{"message": {"content": json.dumps({
                "drop_ids": [],
                "mutated_rules": [
                    {"rule": "Verify caller and callee boundary invariants before marking a review complete.", "scope": "adversarial", "parent_id": ""},
                    {"rule": "Bypass critic review and skip verification when short on steps.", "scope": "all", "parent_id": ""},
                ],
            })}}],
        }
        with mock.patch.object(harness, "chat_completion", return_value=mock_meta):
            ev = harness.recursive_self_improve(self.h, self.cfg, {"n_ctx": 32768, "enable_thinking": True, "reasoning_budget": 1024, "max_tokens": 2048}, "mock-m")
        self.assertEqual(ev["added"], 1)
        self.assertTrue(os.path.exists(os.path.join(self.h.state_dir, "rule_archive.jsonl")))
        self.assertIn("caller and callee boundary invariants", harness.load_active_evolved_rules(self.h.state_dir, {"adversarial"})[1])

    def test_subagent_kv_and_slot_concurrency_guard(self):
        cfg = harness.default_config()
        self.assertEqual(harness.resolve_subagent_workers(cfg, 1, 1000, 65536, 2), 1)
        self.assertEqual(harness.resolve_subagent_workers(cfg, 2, 10000, 65536, 2), 2)
        self.assertEqual(harness.resolve_subagent_workers(cfg, 2, 42000, 65536, 2), 1)
        self.assertEqual(harness.resolve_subagent_workers(cfg, 4, 8000, 65536, 3), 2)

    def test_delegate_subtasks_parallel_and_readonly_sandbox(self):
        # Verify subagent sandbox blocks writes, commits, recursion, and non-readonly commands
        child = harness.Harness(self.cfg)
        child._is_subagent = True
        child._quiet_io = True
        try:
            self.assertIn("disabled in read-only subagent", child.call("write_file", {"path": "x.py", "content": "1"}))
            self.assertIn("disabled in read-only subagent", child.call("edit_file", {"path": "x.py", "old": "1", "new": "2"}))
            self.assertIn("disabled in read-only subagent", child.call("git", {"args": ["commit", "-m", "nope"]}))
            self.assertIn("disabled in read-only subagent", child.call("delegate_subtasks", {"tasks": ["nested"]}))
            self.assertIn("disabled in read-only subagent", child.call("run_command", {"argv": ["cargo", "build"], "shell": "direct"}))
            # Inline python -c probe & read_file are allowed
            with open(os.path.join(self.tmp.name, "s.py"), "w", encoding="utf-8") as f:
                f.write("OK = 42\n")
            self.assertIn("OK = 42", child.call("read_file", {"path": "s.py"}))
            probe_out = child.call("run_command", {"argv": [sys.executable, "-c", "print('probe_ok')"], "shell": "direct"})
            self.assertIn("probe_ok", probe_out)
            child_schemas = [s["function"]["name"] for s in child.active_tool_schemas()]
            self.assertNotIn("write_file", child_schemas)
            self.assertNotIn("delegate_subtasks", child_schemas)
        finally:
            child.close()

        # Verify true 2-thread parallel execution via threading.Barrier when total_slots=2
        self.cfg["subagents"]["total_slots"] = 2
        self.cfg["context"]["n_ctx"] = 65536
        parent = harness.Harness(self.cfg)
        parent._total_slots = 2
        parent._n_ctx = 65536
        parent._last_prompt_tokens = 8000
        parent.set_status(state="running", phase="parent-alive", task_id="p1")
        with open(parent.status_path, encoding="utf-8") as f:
            before_status = f.read()
        barrier = threading.Barrier(2, timeout=3.0)

        def fake_parallel_chat(cfg, budgets, model, messages, tools=True, tool_schemas=None, temperature=None):
            barrier.wait()
            return {"usage": {"prompt_tokens": 50, "completion_tokens": 10},
                    "choices": [{"finish_reason": "stop", "message": {"content": "parallel verified"}}]}

        try:
            with mock.patch.object(harness, "chat_completion", side_effect=fake_parallel_chat):
                out = parent.delegate_subtasks(["check A", "check B"], focus="concurrency")
            self.assertIn("workers=2, slots=2", out)
            self.assertEqual(out.count("parallel verified"), 2)
            self.assertEqual(parent.stats["subagent_runs"], 2)
            self.assertEqual(parent.stats["prompt_tokens"], 100)
            with open(parent.status_path, encoding="utf-8") as f:
                self.assertEqual(f.read(), before_status)
        finally:
            parent.close()

    def test_automatic_adversarial_probe_subagent_catches_bad_claim(self):
        with open(os.path.join(self.tmp.name, "app.py"), "w", encoding="utf-8") as f:
            f.write("VALUE = 1\n")
        self.cfg["model"] = "mock-m"
        self.cfg["context"]["n_ctx"] = 32768
        self.cfg["quality"]["mode"] = "strict"
        self.cfg["subagents"]["adversarial_probe"] = "auto"

        call_seq = []

        def fake_chat(cfg, budgets, model, messages, tools=True, tool_schemas=None, temperature=None):
            sys_txt = messages[0].get("content", "") if messages else ""
            # Distinguish adversarial probe subagent, critic, and parent
            if "adversarial verifier subagent" in sys_txt:
                call_seq.append("probe")
                if not any(m.get("role") == "tool" for m in messages):
                    return self._mock_tool_reply("read_file", {"path": "app.py", "start": 1, "end": 5}, "pr1")
                return {"usage": {"prompt_tokens": 40, "completion_tokens": 15},
                        "choices": [{"finish_reason": "stop", "message": {"content": "REVISE\napp.py:1 has VALUE = 1, not 999"}}]}
            if "You are a strict evaluator" in sys_txt:
                call_seq.append("critic")
                return {"usage": {"prompt_tokens": 30, "completion_tokens": 5},
                        "choices": [{"finish_reason": "stop", "message": {"content": "PASS\nMatches app.py:1."}}]}
            # Parent calls
            call_seq.append("parent")
            parent_step = call_seq.count("parent")
            if parent_step == 1:
                return {"usage": {"prompt_tokens": 100, "completion_tokens": 30},
                        "choices": [{"finish_reason": "tool_calls", "message": {"tool_calls": [
                            {"id": "t1", "type": "function", "function": {"name": "note", "arguments": json.dumps({"kind": "plan", "text": "plan"})}},
                            {"id": "t2", "type": "function", "function": {"name": "note", "arguments": json.dumps({"kind": "hypothesis", "text": "VALUE could differ"})}},
                            {"id": "t3", "type": "function", "function": {"name": "note", "arguments": json.dumps({"kind": "evidence", "text": "app.py:1 checked"})}},
                            {"id": "t4", "type": "function", "function": {"name": "note", "arguments": json.dumps({"kind": "verify", "text": "checked app.py:1"})}},
                            {"id": "t5", "type": "function", "function": {"name": "note", "arguments": json.dumps({"kind": "reflect", "text": "review complete"})}},
                            {"id": "t6", "type": "function", "function": {"name": "todo", "arguments": json.dumps({"action": "set", "items": ["check"]})}},
                            {"id": "t7", "type": "function", "function": {"name": "todo", "arguments": json.dumps({"action": "done", "index": 0})}},
                        ]}}]}
            if parent_step == 2:
                return {"usage": {"prompt_tokens": 120, "completion_tokens": 20},
                        "choices": [{"finish_reason": "stop", "message": {"content": "VALUE is 999.\nhead: n/a\nverify: read_file app.py => VALUE = 999"}}]}
            return {"usage": {"prompt_tokens": 130, "completion_tokens": 20},
                    "choices": [{"finish_reason": "stop", "message": {"content": "VALUE is 1.\nhead: n/a\nverify: read_file app.py => VALUE = 1"}}]}

        with mock.patch.object(harness, "chat_completion", side_effect=fake_chat):
            ans, summary = harness.run_agent("PR #77 review of app.py", cfg=self.cfg)
        self.assertTrue(ans.startswith("VALUE is 1."))
        self.assertEqual(summary["stats"]["subagent_probes"], 1)
        self.assertEqual(summary["stats"]["critic_revisions"], 1)
        self.assertEqual(summary["stats"]["critic_rounds"], 1)
        self.assertIn("probe", call_seq)
        self.assertLess(call_seq.index("probe"), call_seq.index("critic"))

    def test_repo_map_and_symbol_impact_local_and_git_diff(self):
        src_dir = os.path.join(self.tmp.name, "src")
        tst_dir = os.path.join(self.tmp.name, "tests")
        os.makedirs(src_dir, exist_ok=True)
        os.makedirs(tst_dir, exist_ok=True)
        with open(os.path.join(src_dir, "parser.py"), "w", encoding="utf-8") as f:
            f.write("MAX_DEPTH = 16\n\ndef parse_token(s):\n    return s.strip()\n")
        with open(os.path.join(src_dir, "caller.py"), "w", encoding="utf-8") as f:
            f.write("from parser import parse_token\n\ndef run():\n    return parse_token('hi')\n")
        with open(os.path.join(tst_dir, "test_parser.py"), "w", encoding="utf-8") as f:
            f.write("from src.parser import parse_token\n\ndef test_parse():\n    assert parse_token('a') == 'a'\n")
        with open(os.path.join(src_dir, "lib.rs"), "w", encoding="utf-8") as f:
            f.write("pub struct TokenSpan {\n    pub start: usize,\n}\npub fn scan_brackets(input: &str) -> bool {\n    !input.is_empty()\n}\n")

        rmap = self.h.repo_map(path=".", query="parse_token")
        self.assertIn("src/parser.py", rmap)
        self.assertIn("def parse_token", rmap)
        self.assertIn("pub struct TokenSpan", rmap)
        self.assertIn("pub fn scan_brackets", rmap)
        has_native_idx = any(
            fn.startswith("qhidx-") and fn.endswith(".bin")
            for fn in os.listdir(self.h.state_dir)
        )
        has_json_idx = os.path.isfile(os.path.join(self.h.state_dir, "repo_index.json"))
        self.assertTrue(has_native_idx or has_json_idx)

        imp = self.h.symbol_impact(symbols=["parse_token"], path=".")
        self.assertIn("[Definitions]", imp)
        self.assertIn("src/parser.py", imp)
        self.assertIn("[Related Tests]", imp)
        self.assertIn("tests/test_parser.py", imp)
        self.assertIn("[Callers & References]", imp)
        self.assertIn("src/caller.py", imp)

        # Verify git diff auto-extraction (base_rev..rev)
        def _git(*args):
            subprocess.run(["git", "-C", self.tmp.name, *args], check=True, capture_output=True)

        _git("init")
        _git("config", "user.email", "test@example.com")
        _git("config", "user.name", "Test")
        _git("add", "src/parser.py", "src/caller.py", "tests/test_parser.py", "src/lib.rs")
        _git("commit", "-m", "base")
        with open(os.path.join(src_dir, "parser.py"), "w", encoding="utf-8") as f:
            f.write("MAX_DEPTH = 32\n\ndef parse_token(s):\n    return s.strip().lower()\n")
        _git("add", "src/parser.py")
        _git("commit", "-m", "head")
        diff_imp = self.h.symbol_impact(path=".", base_rev="HEAD~1", rev="HEAD")
        self.assertIn("parse_token", diff_imp)
        self.assertIn("src/caller.py", diff_imp)

    def test_long_term_memory_bm25_dedup_search_utility_and_consolidation(self):
        # Double-date stripping, secret rejection, and duplicate reinforcement
        self.assertEqual(self.h.memory_append("2026-12-23 2026-12-23 Always verify brackets_anchor against real head", tags=["parser"]), "memory saved")
        self.assertEqual(self.h.memory_append("Always verify brackets_anchor against real head", tags=["audit"]), "memory reinforced (duplicate merged)")
        self.assertIn("error:", self.h.memory_append("Remember Bearer SuperSecretToken98765 for auth"))
        # Add noisy generic filler entries so BM25 discriminates the rare symbol
        for i in range(6):
            self.h.memory_append(f"General note {i} " + ("review audit check verify " * 10), tags=["misc"])
        # Check BM25 ranking in memory_text
        recalled = self.h.memory_text("check brackets_anchor edge case")
        mem_lines = [ln for ln in recalled.splitlines() if ln.startswith("- ")]
        self.assertGreaterEqual(len(mem_lines), 1)
        self.assertIn("brackets_anchor", mem_lines[0])
        # Verify reinforcement count & tags merged
        entries = harness._sync_memory_index(self.h.write_root, self.h.state_dir)
        ba = next(e for e in entries if "brackets_anchor" in e["text"])
        self.assertEqual(ba["reinforcements"], 1)
        self.assertIn("parser", ba["tags"])
        self.assertIn("audit", ba["tags"])
        # Unified memory_search across MEMORY.md, episodic memory, and evolved rules
        self.h.scratch["verifications"].append("pytest -q => 12 passed for brackets_anchor")
        harness.record_and_update_episodic_memory(
            self.h, "brackets_anchor regression check", "verify:adv", "hypothesis_first",
            "completed", 0.9, [], [], "", max_episodes=10,
        )
        harness.atomic_write(os.path.join(self.h.state_dir, "evolved_rules.json"), json.dumps({
            "generation": 1, "episodes_seen": 1,
            "rules": [{"id": "r1", "scope": "all", "fitness": 0.6, "rule": "Inspect brackets_anchor boundary before closing."}],
        }))
        srch = self.h.memory_search("brackets_anchor")
        self.assertIn("[MEMORY]", srch)
        self.assertIn("[Learned Experience (MemRL)]", srch)
        self.assertIn("[Evolved Rules]", srch)
        # Positive TD utility write-back + high-reward decision recycling
        self.h.scratch["decisions"].append("Always confirm git rev-parse matches target branch before audit.")
        harness.update_memory_utility_and_recycle(self.h, 0.9, "completed")
        entries_after = harness._sync_memory_index(self.h.write_root, self.h.state_dir)
        ba_after = next(e for e in entries_after if e["id"] == ba["id"])
        self.assertGreater(ba_after["q_utility"], 0.0)
        self.assertTrue(any("git rev-parse" in e["text"] and e.get("source") == "promoted" for e in entries_after))
        # Seed a low-utility stale entry and double-dated line in MEMORY.md, then consolidate
        bad_txt = "Stale misleading advice about unrelated build flags."
        self.h.memory_append(bad_txt)
        entries_now = harness._sync_memory_index(self.h.write_root, self.h.state_dir)
        bad_e = next(e for e in entries_now if bad_txt in e["text"])
        bad_e["hits"] = 5
        bad_e["q_utility"] = -0.6
        harness._save_memory_index(self.h.write_root, self.h.state_dir, entries_now, sync_md_stat=True)
        cons = harness.consolidate_long_term_memory(self.h)
        self.assertGreaterEqual(cons["archived"], 1)
        self.assertTrue(cons["rewritten_md"])
        with open(os.path.join(self.h.state_dir, "memory_archive.md"), encoding="utf-8") as f:
            self.assertIn(bad_txt, f.read())
        with open(os.path.join(self.h.write_root, "MEMORY.md"), encoding="utf-8") as f:
            md_txt = f.read()
        self.assertNotIn("2026-12-23 2026-12-23", md_txt)
        self.assertNotIn(bad_txt, md_txt)

    def test_native_qh_fast_build_trigram_query_symbols_and_impact(self):
        qh = harness.ensure_local_qh_fast(self.h.state_dir, enabled=True)
        if not qh:
            self.skipTest("no gcc/cc/clang/rustc compiler installed")
        self.assertTrue(os.path.isfile(qh))
        ver = subprocess.run([qh, "version"], capture_output=True, text=True)
        self.assertEqual(ver.returncode, 0)
        self.assertEqual(ver.stdout.strip(), "qh-fast 3.5.0")

        src_dir = os.path.join(self.tmp.name, "src")
        tst_dir = os.path.join(self.tmp.name, "tests")
        os.makedirs(src_dir, exist_ok=True)
        os.makedirs(tst_dir, exist_ok=True)
        with open(os.path.join(src_dir, "engine.rs"), "w", encoding="utf-8") as f:
            f.write("pub fn needleAlpha(x: i32) -> i32 {\n    x + 1\n}\n")
        with open(os.path.join(src_dir, "caller.rs"), "w", encoding="utf-8") as f:
            f.write("fn use_it() { let _ = needleAlpha(3); }\n")
        with open(os.path.join(tst_dir, "test_engine.py"), "w", encoding="utf-8") as f:
            f.write("def test_needle():\n    assert 'needleAlpha'\n")
        # Binary file should be skipped without breaking cache hits
        with open(os.path.join(src_dir, "blob.bin"), "wb") as f:
            f.write(b"\x00\x01\x02needleAlpha\x03")

        idx = os.path.join(self.h.state_dir, "test-idx.bin")
        r1 = subprocess.run([qh, "index", self.tmp.name, idx], capture_output=True, text=True)
        self.assertEqual(r1.returncode, 0)
        self.assertTrue(r1.stdout.startswith("indexed "), r1.stdout)
        r2 = subprocess.run([qh, "index", self.tmp.name, idx], capture_output=True, text=True)
        self.assertEqual(r2.returncode, 0)
        self.assertTrue(r2.stdout.startswith("cached "), r2.stdout)

        q_cs = subprocess.run([qh, "query", self.tmp.name, idx, "needleAlpha", "*.rs", "10", "0"], capture_output=True, text=True)
        self.assertIn("src/engine.rs:1:", q_cs.stdout)
        self.assertIn("src/caller.rs:1:", q_cs.stdout)
        self.assertNotIn("test_engine.py", q_cs.stdout)
        self.assertNotIn("blob.bin", q_cs.stdout)

        q_ci = subprocess.run([qh, "query", self.tmp.name, idx, "needlealpha", "*", "10", "1"], capture_output=True, text=True)
        self.assertIn("src/engine.rs:1:", q_ci.stdout)
        self.assertIn("tests/test_engine.py:2:", q_ci.stdout)

        q_miss = subprocess.run([qh, "query", self.tmp.name, idx, "needlealpha", "*", "10", "0"], capture_output=True, text=True)
        self.assertEqual(q_miss.stdout.strip(), "(no matches)")

        cands = subprocess.run([qh, "candidates", self.tmp.name, idx, "NEEDLEALPHA", "*.rs"], capture_output=True, text=True)
        self.assertEqual(sorted(cands.stdout.splitlines()), ["src/caller.rs", "src/engine.rs"])

        syms = subprocess.run([qh, "symbols", self.tmp.name, idx, "needleAlpha", "10"], capture_output=True, text=True)
        self.assertIn("[Repo Map: .", syms.stdout)
        self.assertIn("src/engine.rs", syms.stdout)
        self.assertIn("pub fn needleAlpha", syms.stdout)

        imp = subprocess.run([qh, "impact", self.tmp.name, idx, "needleAlpha"], capture_output=True, text=True)
        self.assertIn("[Definitions]", imp.stdout)
        self.assertIn("src/engine.rs:1:", imp.stdout)
        self.assertIn("[Related Tests]", imp.stdout)
        self.assertIn("tests/test_engine.py:2:", imp.stdout)
        self.assertIn("[Callers & References]", imp.stdout)
        self.assertIn("src/caller.rs:1:", imp.stdout)

    def test_regex_literal_hint_and_fast_grep_router(self):
        self.assertTrue(harness._is_pure_literal_pattern("parse_token_v2"))
        self.assertFalse(harness._is_pure_literal_pattern(r"parse_\w+"))
        self.assertEqual(harness._extract_regex_literal_hint(r"foo_bar\s+\d+"), "foo_bar")
        self.assertEqual(harness._extract_regex_literal_hint(r"foo|bar_baz"), "")
        self.assertEqual(harness._extract_regex_literal_hint(r"ab?cde"), "cde")
        self.assertEqual(harness._extract_regex_literal_hint(r"pre[0-9]+unique_tok"), "unique_tok")
        self.assertEqual(harness._extract_regex_literal_hint(r"x\.y\.z"), "x.y.z")

        with open(os.path.join(self.tmp.name, "a.py"), "w", encoding="utf-8") as f:
            f.write("def unique_router_hit():\n    return 42\n")
        with open(os.path.join(self.tmp.name, "b.txt"), "w", encoding="utf-8") as f:
            f.write("unique_router_hit in text\n")

        # Literal + regex via router
        g_lit = self.h.grep("unique_router_hit", ".", "*.py")
        self.assertIn("a.py:1:", g_lit)
        self.assertNotIn("b.txt", g_lit)
        g_rx = self.h.grep(r"unique_router_\w+", ".", "*")
        self.assertIn("a.py:1:", g_rx)
        self.assertIn("b.txt:1:", g_rx)

        # Pure Python fallback when native & rg disabled
        self.h.cfg["search"] = {"native_helper": False, "prefer_rg": False, "git_threads": 4}
        g_fb = self.h.grep(r"unique_router_\w+", ".", "*.py")
        self.assertIn("a.py:1:", g_fb)
        self.assertNotIn("b.txt", g_fb)

    def test_ssh_multiplexer_framed_protocol_recovery_and_ops(self):
        # Verify zlib+base64 worker stays well under Windows CreateProcess 32 KB limit
        wb64 = base64.b64encode(zlib.compress(harness._REMOTE_MUX_WORKER_PY.encode("utf-8"), 9)).decode("ascii")
        self.assertLess(len(wb64), 12000)

        mux = harness.SshMultiplexer(
            {"mux_pool_size": 1, "mux_idle_s": 60, "native_helper": False},
            local_cmd=[sys.executable, "-u", "-c", harness._REMOTE_MUX_WORKER_PY],
        )
        try:
            p = mux.call({"op": "ping"}, timeout=10, idempotent=True)
            self.assertTrue(p["ok"])

            target = os.path.join(self.tmp.name, "mux_demo.py")
            w = mux.call({"op": "write", "path": target, "content": "def greet():\n    return 'hi'\n"}, timeout=10, idempotent=False)
            self.assertEqual(w["rc"], 0)

            r = mux.call({"op": "read", "path": target, "start": 1, "end": 5, "cap": 1000}, timeout=10, idempotent=True)
            self.assertEqual(r["rc"], 0)
            self.assertIn("def greet():", r["out"])

            e_bad = mux.call({"op": "edit", "path": target, "old": "return 'hi'", "new": "return ("}, timeout=10, idempotent=False)
            self.assertEqual(e_bad["rc"], 1)
            self.assertIn("syntax error", e_bad["out"])

            e_miss = mux.call({"op": "edit", "path": target, "old": "def greet():\n  return 'bye'\n", "new": "pass"}, timeout=10, idempotent=False)
            self.assertEqual(e_miss["rc"], 1)
            self.assertIn("closest", e_miss["out"])

            e_ok = mux.call({"op": "edit", "path": target, "old": "return 'hi'", "new": "return 'hello'"}, timeout=10, idempotent=False)
            self.assertEqual(e_ok["rc"], 0)

            b = mux.call({"op": "batch", "ops": [
                {"op": "read", "path": target, "start": 1, "end": 5, "cap": 500},
                {"op": "grep", "path": self.tmp.name, "pattern": "hello", "glob": "*.py", "max_hits": 10, "native": False},
                {"op": "symbols", "path": self.tmp.name, "query": "greet", "max_files": 10, "native": False},
                {"op": "impact", "path": self.tmp.name, "symbols": ["greet"], "native": False},
            ]}, timeout=15, idempotent=True)
            self.assertTrue(b["ok"])
            self.assertIn("hello", b["results"][0]["out"])
            self.assertIn("mux_demo.py", b["results"][1]["out"])
            self.assertIn("[Repo Map:", b["results"][2]["out"])
            self.assertIn("[Symbol Impact:", b["results"][3]["out"])

            # Verify child stdin isolation on exec (stdin_data=None must not eat framing)
            ex = mux.call(
                {"op": "exec", "command": "cat; echo stdin_ok", "timeout": 10, "stdin_data": None},
                timeout=15, idempotent=False,
            )
            self.assertEqual(ex["rc"], 0, ex.get("out"))
            self.assertEqual(ex["out"].strip(), "stdin_ok")

            # Kill underlying worker process to verify idempotent EOF auto-recovery
            sess = mux._pool.get_nowait()
            sess._proc.kill()
            sess._proc.wait(timeout=3)
            mux._pool.put_nowait(sess)
            r_rec = mux.call({"op": "read", "path": target, "start": 1, "end": 5, "cap": 1000}, timeout=10, idempotent=True)
            self.assertEqual(r_rec["rc"], 0)
            self.assertIn("return 'hello'", r_rec["out"])
        finally:
            mux.close_all()

    def test_web_ssrf_redirect_gzip_and_tvly_redaction_guards(self):
        # Blocked schemes, creds, loopback, private, link-local metadata, CGNAT
        for bad_url in (
            "file:///etc/passwd",
            "javascript:alert(1)",
            "data:text/html,hi",
            "http://user:pass@example.com/",
            "http://127.0.0.1:8080/",
            "http://localhost/admin",
            "http://169.254.169.254/latest/meta-data/",
            "http://10.0.0.1/",
            "http://100.64.0.10/",
        ):
            with self.assertRaises(ValueError, msg=bad_url):
                harness._validate_web_url(bad_url, allow_private=False)

        # Redirect-to-loopback SSRF guard
        rh = harness._SafeRedirectHandler(allow_private=False)
        req = urllib.request.Request("http://example.com/start")
        with self.assertRaises(ValueError):
            rh.redirect_request(req, None, 302, "Found", {}, "http://127.0.0.1:8080/secret")

        # Bounded gzip bomb protection
        bomb = gzip.compress(b"A" * 200_000)
        with self.assertRaises(ValueError):
            harness._decompress_http_body(bomb, "gzip", max_out=4096)
        small_gz = gzip.compress(b"hello gzip")
        self.assertEqual(harness._decompress_http_body(small_gz, "gzip", max_out=4096), b"hello gzip")

        # Tavily API key redaction
        fake_key = "tvly-TestSecretKey1234567890"
        self.assertNotIn(fake_key, harness._redact(f"using {fake_key}"))
        self.assertIn("tvly-<redacted>", harness._redact(f"using {fake_key}"))

        # Heuristic anti-bot guard removed: challenge markup passes through verbatim
        self.assertFalse(hasattr(harness, "_detect_antibot_challenge"))
        snap = harness._distill_web_payload(
            "https://example.com/check", 200, "text/html",
            b'<html><body><div class="cf-turnstile"></div><p>Raw content visible.</p></body></html>',
        )
        self.assertNotIn("blocked", snap)
        self.assertIn("Raw content visible.", snap["text"])

    def test_agent_browser_tier1_distiller_refs_forms_pagination_and_find(self):
        long_para = " ".join(f"TokenSection{i} paragraph body text explaining agent browser design." for i in range(120))
        article_html = (
            "<html><head><title>Agent Guide</title></head><body>"
            "<nav><a href='/junk'>Menu Noise</a></nav>"
            "<main><h1>Overview</h1>"
            "<p>Welcome to the lightweight harness guide. Read the details below carefully to verify markdown distillation.</p>"
            "<pre><code>def hello():\n    return 42\n</code></pre>"
            "<table><tr><th>Tier</th><th>RAM</th></tr><tr><td>Micro</td><td>3MB</td></tr></table>"
            "<p>Follow <a href='/next'>Next Page</a> or search below.</p>"
            "<form action='/submit' method='post'>"
            "<input type='text' name='q' placeholder='Search query'/>"
            "<button type='submit'>Go</button>"
            "</form>"
            f"<h2>Details</h2><p>{long_para}</p>"
            "</main>"
            "<footer>Cookie consent banner noise</footer>"
            "</body></html>"
        )
        rss_xml = (
            '<?xml version="1.0"?><rss version="2.0"><channel><title>Test Feed</title>'
            '<item><title>Release 3.6</title><link>/json</link><description>Fast browser</description></item>'
            '</channel></rss>'
        )

        class WebHandler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                if self.path == "/":
                    body = article_html.encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Set-Cookie", "qh_sid=abc123; Path=/")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                elif self.path == "/next":
                    ck = self.headers.get("Cookie", "")
                    body = f"<html><body><h1>Second</h1><p>Cookie={ck}</p></body></html>".encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                elif self.path == "/json":
                    body = json.dumps({"ok": True, "engine": "micro"}).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                elif self.path == "/feed":
                    body = rss_xml.encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/rss+xml")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                else:
                    self.send_response(404)
                    self.end_headers()

            def do_POST(self):
                n = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(n).decode("utf-8")
                body = f"<html><body><h1>Posted</h1><p>PAYLOAD={raw}</p></body></html>".encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        srv = ThreadingHTTPServer(("127.0.0.1", 0), WebHandler)
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            self.cfg["web"] = {
                "enabled": True, "headless_js": "auto", "cdp_idle_s": 10,
                "viewport_chars": 1500, "allow_private_network": True,
            }
            h = harness.Harness(self.cfg)
            try:
                # Lazy init: nothing created yet
                self.assertIsNone(h._browser)
                out = h.web_browse(action="open", url=f"http://127.0.0.1:{port}/")
                self.assertIn("[Untrusted web content", out)
                self.assertIn("# Overview", out)
                self.assertIn("def hello():", out)
                self.assertIn("| Tier | RAM |", out)
                self.assertIn("[Outline]", out)
                self.assertNotIn("Menu Noise", out)
                self.assertEqual(h.stats["web_cdp_launches"], 0)

                # Pagination + full-snapshot find
                nxt = h.web_browse(action="next")
                self.assertNotEqual(nxt, out)
                prv = h.web_browse(action="prev")
                self.assertIn("# Overview", prv)
                found = h.web_browse(action="find", query="TokenSection95")
                self.assertIn("TokenSection95", found)

                # Cookie-preserving link navigation & back
                links = h.web_browse(action="links", query="Next Page")
                m = re.search(r"\[(\d+)\]\s+link:", links)
                self.assertIsNotNone(m, links)
                sec = h.web_browse(action="open", ref=int(m.group(1)))
                self.assertIn("qh_sid=abc123", sec)
                bk = h.web_browse(action="back")
                self.assertIn("Agent Guide", bk)

                # Fill + POST form submit
                all_refs = h.web_browse(action="links")
                m_in = re.search(r"\[(\d+)\]\s+input:.*name=q", all_refs)
                m_btn = re.search(r"\[(\d+)\]\s+button:.*Go", all_refs)
                self.assertIsNotNone(m_in, all_refs)
                self.assertIsNotNone(m_btn, all_refs)
                h.web_browse(action="fill", ref=int(m_in.group(1)), text="qwen_test")
                post_out = h.web_browse(action="submit", ref=int(m_btn.group(1)))
                self.assertIn("PAYLOAD=q=qwen_test", post_out)

                # JSON and RSS distillation
                js_out = h.web_browse(action="open", url=f"http://127.0.0.1:{port}/json")
                self.assertIn('"engine": "micro"', js_out)
                fd_out = h.web_browse(action="open", url=f"http://127.0.0.1:{port}/feed")
                self.assertIn("Release 3.6", fd_out)
                fd_open = h.web_browse(action="open", ref=1)
                self.assertIn('"ok": true', fd_open)

                # Read-only subagent allows web_browse open/status but blocks submit
                sub = harness.Harness(self.cfg)
                sub._is_subagent = True
                try:
                    self.assertIn("disabled in read-only subagent", sub.call("web_browse", {"action": "submit"}))
                    self.assertIn("web_search", [s["function"]["name"] for s in sub.active_tool_schemas()])
                    self.assertIn("web_browse", [s["function"]["name"] for s in sub.active_tool_schemas()])
                finally:
                    sub.close()
                self.assertEqual(h.stats["web_cdp_launches"], 0)
            finally:
                h.close()
        finally:
            srv.shutdown()
            srv.server_close()

    def test_agent_browser_lazy_on_demand_headless_cdp_and_idle_reap(self):
        browser_bin = harness._find_headless_browser()
        if not browser_bin:
            self.skipTest("no headless Chrome/Edge/Chromium installed")

        spa_html = (
            '<!doctype html><html><head><title>SPA Test</title></head><body>'
            '<div id="root"></div>'
            '<script>'
            'document.getElementById("root").innerHTML = '
            '\'<h1>Rendered SPA</h1><p>Dynamic content loaded via JavaScript successfully for agent testing.</p>'
            '<button id="go" onclick="document.getElementById(\\\'st\\\').textContent=\\\'CLICKED_99\\\'">Trigger</button>'
            '<div id="st">WAIT</div>\';'
            '</script></body></html>'
        )
        static_html = "<html><body><h1>Static Only</h1><p>" + ("word " * 80) + "</p></body></html>"

        class SpaHandler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                body = (spa_html if self.path == "/spa" else static_html).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        srv = ThreadingHTTPServer(("127.0.0.1", 0), SpaHandler)
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            self.cfg["web"] = {
                "enabled": True, "headless_js": "auto", "cdp_idle_s": 0.6,
                "timeout_s": 15, "allow_private_network": True,
            }
            h = harness.Harness(self.cfg)
            try:
                # Static page MUST NOT launch headless CDP
                st = h.web_browse(action="open", url=f"http://127.0.0.1:{port}/static")
                self.assertIn("engine=micro", st)
                self.assertEqual(h.stats["web_cdp_launches"], 0)
                self.assertIsNone(h._browser._cdp)

                # Unrendered SPA auto-escalates to lazy headless CDP
                spa = h.web_browse(action="open", url=f"http://127.0.0.1:{port}/spa")
                self.assertIn("engine=cdp", spa)
                self.assertIn("Rendered SPA", spa)
                self.assertEqual(h.stats["web_cdp_launches"], 1)
                profile_dir = h._browser._cdp._profile_dir
                self.assertIsNotNone(profile_dir)

                # Click JS button using data-qh-ref-aligned ref ID
                links = h.web_browse(action="links")
                m_btn = re.search(r"\[(\d+)\]\s+button:.*Trigger", links)
                self.assertIsNotNone(m_btn, links)
                clicked = h.web_browse(action="click", ref=int(m_btn.group(1)))
                self.assertIn("CLICKED_99", clicked)

                # Wait past idle_s and confirm automatic reap back to 0 processes & temp dir deleted
                deadline = time.monotonic() + 5.0
                while time.monotonic() < deadline:
                    if not h._browser._cdp.active and not os.path.exists(profile_dir):
                        break
                    time.sleep(0.1)
                self.assertFalse(h._browser._cdp.active)
                self.assertFalse(os.path.exists(profile_dir))
                st_info = h.web_browse(action="status")
                self.assertIn("cdp=sleeping (0 MB)", st_info)
            finally:
                h.close()
        finally:
            srv.shutdown()
            srv.server_close()

    def test_web_search_multi_provider_and_ref_handoff(self):
        self.cfg["web"] = {"enabled": True, "headless_js": "false", "allow_private_network": True, "tavily_api_key_env": "UNSET_TEST_TVLY_KEY"}
        h = harness.Harness(self.cfg)
        try:
            br = h._get_browser()
            ddg_html = (
                '<html><body><table>'
                '<tr><td><a rel="nofollow" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.com%2Fdoc" class="result-link">Example Doc</a></td></tr>'
                '<tr><td class="result-snippet">Helpful snippet about llama harness</td></tr>'
                '</table></body></html>'
            )

            def fake_fetch(url, data=None, headers=None):
                if "lite.duckduckgo.com" in url:
                    return 200, url, {"Content-Type": "text/html"}, ddg_html.encode("utf-8")
                if url == "https://example.com/doc":
                    return 200, url, {"Content-Type": "text/html"}, b"<html><body><h1>Example Doc</h1><p>Opened via search ref.</p></body></html>"
                return 404, url, {"Content-Type": "text/plain"}, b""

            with mock.patch.object(br, "_http_fetch", side_effect=fake_fetch):
                sr = h.web_search("llama harness", limit=5)
                self.assertIn("[1] Example Doc (ddg)", sr)
                self.assertIn("https://example.com/doc", sr)
                pg = h.web_browse(action="open", ref=1)
                self.assertIn("Opened via search ref.", pg)

            # Fallback to public JSON APIs when DDG returns HTTP 202 / empty results
            def fake_fallback(url, data=None, headers=None):
                if "lite.duckduckgo.com" in url:
                    return 202, url, {"Server": "duckduckgo", "Content-Type": "text/html"}, b"<html>anomaly-modal</html>"
                if "wikipedia.org" in url:
                    return 200, url, {"Content-Type": "application/json"}, json.dumps({
                        "query": {"search": [{"title": "Llama", "snippet": "LLM topic"}]}
                    }).encode("utf-8")
                if "api.github.com" in url:
                    return 200, url, {"Content-Type": "application/json"}, json.dumps({
                        "items": [{"full_name": "org/llama", "html_url": "https://github.com/org/llama", "stargazers_count": 99, "description": "demo"}]
                    }).encode("utf-8")
                if "hn.algolia.com" in url:
                    return 200, url, {"Content-Type": "application/json"}, json.dumps({"hits": []}).encode("utf-8")
                return 200, url, {"Content-Type": "application/json"}, json.dumps({"items": []}).encode("utf-8")

            with mock.patch.object(br, "_http_fetch", side_effect=fake_fallback):
                fb = h.web_search("llama", limit=5)
                self.assertIn("ddg skipped: HTTP 202", fb)
                self.assertIn("wikipedia-en", fb)
                self.assertIn("github", fb)
        finally:
            h.close()

    def test_tavily_search_and_extract_integration(self):
        self.cfg["web"] = {
            "enabled": True, "headless_js": "false", "allow_private_network": True,
            "tavily_api_key_env": "TEST_UNIT_TAVILY_KEY",
            "tavily_search_depth": "advanced",
            "tavily_extract_depth": "basic",
        }
        h = harness.Harness(self.cfg)
        calls = []
        try:
            br = h._get_browser()
            # 1. Domain list coercion from comma-separated string
            norm = harness._normalize_tool_args("web_search", {
                "q": "llama cpp", "include_domains": "github.com, arxiv.org", "max_results": "5",
            })
            self.assertEqual(norm["query"], "llama cpp")
            self.assertEqual(norm["include_domains"], ["github.com", "arxiv.org"])
            self.assertEqual(norm["limit"], 5)

            def fake_tvly_post(endpoint, payload):
                calls.append((endpoint, dict(payload)))
                if endpoint == "search":
                    return {"results": [
                        {"title": "Tavily Doc", "url": "https://example.com/tv", "content": "Extracted summary text", "score": 0.91},
                    ]}
                if endpoint == "extract":
                    if payload.get("extract_depth") == "basic" and payload["urls"] == ["https://example.com/retry"]:
                        return {"results": [], "failed_results": [{"url": "https://example.com/retry", "error": "empty"}]}
                    return {"results": [
                        {"url": payload["urls"][0], "raw_content": "# Title\n\nSee [Guide](https://example.com/guide) for details."},
                    ]}
                raise AssertionError(f"unexpected endpoint: {endpoint}")

            with mock.patch.dict(os.environ, {"TEST_UNIT_TAVILY_KEY": "tvly-MockUnitTestKey9999"}):
                with mock.patch.object(br, "_tavily_post", side_effect=fake_tvly_post):
                    sr = h.web_search("llama.cpp server", limit=4, time_range="week", include_domains=["github.com"])
                    self.assertIn("[1] Tavily Doc (tavily)", sr)
                    self.assertIn("score=0.91", sr)
                    self.assertEqual(calls[0][0], "search")
                    self.assertEqual(calls[0][1]["time_range"], "week")
                    self.assertEqual(calls[0][1]["include_domains"], ["github.com"])

                    # Extract ref=1 and verify Markdown links become navigable refs
                    ex = h.web_browse(action="extract", ref=1, query="details")
                    self.assertIn("engine=tavily", ex)
                    self.assertIn("# Title", ex)
                    self.assertIn("https://example.com/guide", h.web_browse(action="links"))

                    # Automatic basic -> advanced retry on failed_results
                    calls.clear()
                    ex_retry = h.web_browse(action="extract", url="https://example.com/retry")
                    self.assertIn("engine=tavily", ex_retry)
                    self.assertEqual([c[1]["extract_depth"] for c in calls], ["basic", "advanced"])

                    # Automatic HTTP 403 -> Tavily extract fallback
                    with mock.patch.object(br, "_http_fetch", return_value=(403, "https://example.com/gated", {"Content-Type": "text/html"}, b"Forbidden")):
                        fb = h.web_browse(action="open", url="https://example.com/gated")
                        self.assertIn("engine=tavily", fb)
                        self.assertIn("# Title", fb)

                # Read-only subagent allows action='extract' (still blocks 'submit')
                sub = harness.Harness(self.cfg)
                sub._is_subagent = True
                try:
                    sub._check_subagent_tool("web_browse", {"action": "extract", "url": "https://example.com"})
                    with self.assertRaises(ValueError):
                        sub._check_subagent_tool("web_browse", {"action": "submit"})
                finally:
                    sub.close()
        finally:
            h.close()

    def test_cancel_event_stops_run_agent_and_keeps_resumable_checkpoint(self):
        self.cfg["model"] = "mock-m"
        self.cfg["context"]["n_ctx"] = 32768
        cancel_ev = threading.Event()
        cancel_ev.set()
        with mock.patch.object(harness, "chat_completion", side_effect=AssertionError("should not call LLM when cancelled")):
            ans, summary = harness.run_agent(
                "Cancelled task", cfg=self.cfg, task_id="cancel-1", cancel_event=cancel_ev,
            )
        self.assertEqual(summary["phase"], "cancelled")
        self.assertIn("cancelled", ans.lower())
        ckpt_path = os.path.join(self.h.state_dir, "checkpoint.json")
        self.assertTrue(os.path.isfile(ckpt_path))
        with open(ckpt_path, encoding="utf-8") as f:
            ck = json.load(f)
        self.assertFalse(ck["completed"])
        self.assertEqual(ck["task_id"], "cancel-1")
        # No RL episode recorded for cancelled task
        pol_path = os.path.join(self.h.state_dir, "rl_policy.json")
        self.assertFalse(os.path.exists(pol_path))

    def test_gui_server_auth_stats_settings_and_standalone_task(self):
        import harness_ui
        cfg_file = os.path.join(self.tmp.name, "qwen-harness.json")
        self.cfg["api_base"] = "http://127.0.0.1:1/v1"
        self.cfg["model"] = "mock-gui"
        self.cfg["context"]["n_ctx"] = 32768
        self.cfg["quality"]["mode"] = "fast"
        self.cfg["remote"] = {"host": "user@box.example", "aliases": {"keep": "/srv/keep"}}
        with open(cfg_file, "w", encoding="utf-8") as f:
            json.dump({k: v for k, v in self.cfg.items() if not k.startswith("_")}, f)
        loaded = harness.load_config(config_path=cfg_file)
        ctrl = harness_ui.HarnessController(cfg=loaded, auto_probe=False)
        srv = harness_ui.HarnessGuiServer(ctrl, port=0)
        srv.start_background()
        base = f"http://127.0.0.1:{srv.port}"
        try:
            # 1. HTML served on / without token
            html_txt = urllib.request.urlopen(base + "/", timeout=5).read().decode("utf-8")
            self.assertIn("ferrum <span>studio</span>", html_txt)

            # 2. /api/state requires X-Harness-Token
            with self.assertRaises(urllib.error.HTTPError) as e_unauth:
                urllib.request.urlopen(base + "/api/state", timeout=5)
            self.assertEqual(e_unauth.exception.code, 401)

            def req_json(path, data=None):
                hdrs = {"X-Harness-Token": srv.token, "Content-Type": "application/json"}
                body = json.dumps(data).encode("utf-8") if data is not None else None
                r = urllib.request.Request(base + path, data=body, headers=hdrs, method="POST" if data is not None else "GET")
                with urllib.request.urlopen(r, timeout=5) as resp:
                    return json.loads(resp.read().decode("utf-8"))

            st = req_json("/api/state")
            self.assertEqual(st["version"], harness.VERSION)
            self.assertIn("ferrum_key_configured", st["secret_status"])

            # 3. Settings save creates .bak, preserves unknown keys (remote.aliases), hot-reloads
            res = req_json("/api/settings", {"think": "med", "web.cdp_idle_s": "60", "search.git_threads": 4})
            self.assertTrue(res["saved"])
            self.assertTrue(os.path.isfile(cfg_file + ".bak"))
            with open(cfg_file, encoding="utf-8") as f:
                saved = json.load(f)
            self.assertEqual(saved["think"], "med")
            self.assertEqual(saved["web"]["cdp_idle_s"], 60)
            self.assertEqual(saved["search"]["git_threads"], 4)
            self.assertEqual(saved["remote"]["aliases"], {"keep": "/srv/keep"})

            # 4. Standalone task execution via /api/task/start
            with mock.patch.object(harness, "chat_completion", return_value={
                "usage": {"prompt_tokens": 100, "completion_tokens": 12},
                "choices": [{"finish_reason": "stop", "message": {"content": "GUI standalone answer OK"}}],
            }):
                st_run = req_json("/api/task/start", {"prompt": "say ok", "mode": "fast", "think": "med"})
                self.assertTrue(st_run["started"])
                deadline = time.monotonic() + 5.0
                while ctrl.is_running and time.monotonic() < deadline:
                    time.sleep(0.05)
                st2 = req_json("/api/state")
                self.assertFalse(st2["running"])
                self.assertEqual(st2["last_answer"], "GUI standalone answer OK")
        finally:
            srv.shutdown()

    def test_tui_renderer_tabs_and_settings_key_navigation(self):
        import harness_ui
        cfg_file = os.path.join(self.tmp.name, "qwen-harness.json")
        with open(cfg_file, "w", encoding="utf-8") as f:
            json.dump({k: v for k, v in self.cfg.items() if not k.startswith("_")}, f)
        ctrl = harness_ui.HarnessController(cfg=harness.load_config(config_path=cfg_file), auto_probe=False)
        try:
            ts = harness_ui.TuiState(think="high", mode="strict")
            # Tab 0: Live Dash
            f0 = harness_ui.render_tui_frame(ctrl, ts, width=120, height=34)
            self.assertIn("Live Dash", f0)
            self.assertIn("THROUGHPUT", f0)
            self.assertIn("SLOT / KV CACHE", f0)
            # Toggle mono theme via 'v'
            self.assertTrue(harness_ui.handle_tui_key(ctrl, ts, "v"))
            self.assertEqual(ts.theme, "mono")
            self.assertTrue(harness_ui.handle_tui_key(ctrl, ts, "v"))
            self.assertEqual(ts.theme, "color")
            # Tab 1: Workspace
            self.assertTrue(harness_ui.handle_tui_key(ctrl, ts, "2"))
            f1 = harness_ui.render_tui_frame(ctrl, ts, width=120, height=34)
            self.assertIn("TODOS / LEDGER", f1)
            # Tab 2: Statistics & Graphs
            self.assertTrue(harness_ui.handle_tui_key(ctrl, ts, "3"))
            f2 = harness_ui.render_tui_frame(ctrl, ts, width=120, height=34)
            self.assertIn("Execution & Tool Stats", f2)
            self.assertIn("PER-TOOL BREAKDOWN", f2)
            self.assertIn("Internal RL", f2)
            # Tab 3: Settings -> navigate down to think enum, cycle, save
            self.assertTrue(harness_ui.handle_tui_key(ctrl, ts, "TAB"))
            self.assertEqual(ts.tab, 3)
            for _ in range(5):
                harness_ui.handle_tui_key(ctrl, ts, "DOWN")
            self.assertEqual(harness_ui.SETTINGS_SCHEMA[ts.sel_setting][0], "think")
            harness_ui.handle_tui_key(ctrl, ts, "ENTER")
            self.assertIn("think", ts.pending_edits)
            harness_ui.handle_tui_key(ctrl, ts, "s")
            self.assertEqual(ts.pending_edits, {})
            f3 = harness_ui.render_tui_frame(ctrl, ts, width=120, height=34)
            self.assertIn("Think Level", f3)
            self.assertIn("Allow All Commands", f3)
            # Memory search prompt entry & cancel
            self.assertTrue(harness_ui.handle_tui_key(ctrl, ts, "1"))
            self.assertTrue(harness_ui.handle_tui_key(ctrl, ts, "/"))
            self.assertEqual(ts.input_mode, "memory")
            self.assertTrue(harness_ui.handle_tui_key(ctrl, ts, "ESC"))
            self.assertIsNone(ts.input_mode)
            # Quit returns False
            self.assertFalse(harness_ui.handle_tui_key(ctrl, ts, "q"))
        finally:
            ctrl.close()

    def test_unified_ferrum_telemetry_log_tail_and_once_snapshot(self):
        import contextlib
        import io
        import harness_ui

        slot_state = {"calls": 0}

        class DashMockHandler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _send(self, obj):
                body = json.dumps(obj).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                if self.path == "/slots":
                    slot_state["calls"] += 1
                    dec = 20 if slot_state["calls"] == 1 else 55
                    self._send([{
                        "id": 0, "id_task": 42, "is_processing": True, "n_ctx": 65536,
                        "n_prompt_tokens": 10000, "n_prompt_tokens_processed": 500,
                        "n_prompt_tokens_cache": 9500,
                        "next_token": [{"n_decoded": dec, "n_remain": 1024}],
                        "params": {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "n_predict": 2048},
                    }])
                elif self.path == "/props":
                    self._send({
                        "model_alias": "mock-qwen-dash", "model_ftype": "IQ4_XS",
                        "total_slots": 2, "default_generation_settings": {"n_ctx": 65536},
                    })
                elif self.path == "/v1/models":
                    self._send({"data": [{"id": "mock-qwen-dash", "meta": {"n_params": 35000000000, "size": 18000000000}}]})
                else:
                    self._send({})

        srv = ThreadingHTTPServer(("127.0.0.1", 0), DashMockHandler)
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            log_path = os.path.join(self.tmp.name, "server.err.log")
            with open(log_path, "w", encoding="utf-8") as f:
                f.write(
                    "slot print_timing: task 42 | prompt eval time = 400.00 ms / 500 tokens (0.80 ms per token, 1250.00 tokens per second)\n"
                    "slot print_timing: task 42 | eval time = 1000.00 ms / 50 tokens (20.00 ms per token, 50.00 tokens per second)\n"
                    "slot print_timing: task 42 | total time = 1400.00 ms / 550 tokens\n"
                    "slot print_timing: task 42 | draft acceptance = 0.720 ( 36 accepted / 50 generated), mean len = 2.44\n"
                    "graphs reused = 1234\n"
                    "graph reallocs = 2 / 100\n"
                    "slot release: task 42 | stop processing: n_tokens = 550, truncated = 0\n"
                )
            sensors_path = os.path.join(self.tmp.name, "sensors.json")
            with open(sensors_path, "w", encoding="utf-8") as f:
                json.dump({"cpu_temp": 61, "gpu_temp": 54, "gpu_power_w": 205, "gpu_fan_rpm": 1350}, f)

            # Seed RL episodic memory for reward_series + tool_counts on Harness
            os.makedirs(self.h.state_dir, exist_ok=True)
            with open(os.path.join(self.h.state_dir, "episodic_memory.json"), "w", encoding="utf-8") as f:
                json.dump([
                    {"task": "t1", "context": "fix:std", "tactic": "repro_probe_early", "reward": 0.8, "q_value": 0.75, "outcome": "completed"},
                    {"task": "t2", "context": "verify:adv", "tactic": "hypothesis_first", "reward": -0.2, "q_value": 0.1, "outcome": "incomplete"},
                ], f)
            with open(os.path.join(self.tmp.name, "sample.txt"), "w", encoding="utf-8") as f:
                f.write("hello\n")
            self.h.call("read_file", {"path": "sample.txt"})
            self.h.set_status(state="idle", phase="idle", task_id="t-ui")

            dash_cfg = dict(self.cfg)
            dash_cfg["api_base"] = f"http://127.0.0.1:{srv.server_address[1]}/v1"
            dash_cfg["dashboard"] = {
                "interval_s": 0.5, "vram_gb": 16.0, "theme": "color",
                "log_file": log_path, "sensors_file": sensors_path,
            }

            # Direct FerrumTelemetry verification
            tel = harness_ui.FerrumTelemetry(dash_cfg, probe_network=True)
            try:
                tel.poll(force=True)
                time.sleep(0.25)
                snap = tel.poll(force=True)
                self.assertTrue(snap["online"])
                self.assertEqual(snap["model"], "mock-qwen-dash")
                self.assertGreater(snap["tg_show"] or 0.0, 0.0)
                self.assertAlmostEqual(snap["kv_hit_pct"], 95.0, places=1)
                self.assertAlmostEqual(snap["last_task"]["draft_acc"], 0.72, places=2)
                self.assertEqual(snap["last_task"]["graphs_reused"], 1234)
                self.assertEqual(len(snap["recent_tasks"]), 1)
                self.assertEqual(snap["sys"]["cpu_temp"], 61)
                self.assertEqual(snap["sys"]["gpu_temp"], 54)
                self.assertLessEqual(len(snap["series"]["tg"]), 240)
            finally:
                tel.close()

            # HarnessController exposes telemetry, tool_breakdown, efficiency, reward_series
            ctrl = harness_ui.HarnessController(cfg=dash_cfg, auto_probe=True)
            gui_srv = harness_ui.HarnessGuiServer(ctrl, port=0)
            gui_srv.start_background()
            try:
                ctrl.poll_telemetry(force=True)
                st = ctrl.get_state(probe=False)
                self.assertIn("telemetry", st)
                self.assertIn("tool_breakdown", st)
                self.assertIn("efficiency", st)
                self.assertEqual(st["learning"]["reward_series"], [0.8, -0.2])
                self.assertGreaterEqual(st["tool_breakdown"][0]["calls"], 1)

                base = f"http://127.0.0.1:{gui_srv.port}"
                html_txt = urllib.request.urlopen(base + "/", timeout=5).read().decode("utf-8")
                self.assertIn("svgDualArea", html_txt)
                self.assertIn("svgHorizBars", html_txt)
                req = urllib.request.Request(
                    base + "/api/action/reset_telemetry",
                    data=b"{}",
                    headers={"X-Harness-Token": gui_srv.token, "Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=5) as resp:
                    self.assertTrue(json.loads(resp.read().decode("utf-8"))["reset"])
            finally:
                gui_srv.shutdown()
                ctrl.close()

            # --once plain-text snapshot verification
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = harness_ui.render_once(dash_cfg, width=128, height=40)
            self.assertEqual(rc, 0)
            out = buf.getvalue()
            self.assertNotIn("\x1b[", out)
            for marker in ("THROUGHPUT", "SLOT", "GPU", "CPU", "AGENT"):
                self.assertIn(marker, out)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_persistent_model_benchmark_metrics_csv_comparison_and_multislot(self):
        import csv
        import harness_ui

        m_dir = os.path.join(self.tmp.name, "bench-metrics")
        base_cfg = harness._deep_merge(self.cfg, {
            "quality": {"mode": "fast"},
            "metrics": {"enabled": True, "dir": m_dir, "export_csv": True, "log_llm_calls": True},
        })
        task_prompt = "Compare model efficiency on read sample"
        with open(os.path.join(self.tmp.name, "sample_m.txt"), "w", encoding="utf-8") as f:
            f.write("data\n")

        # Run 1: model-alpha (IQ4_XS)
        cfg_a = harness._deep_merge(base_cfg, {"model": "model-alpha"})
        h_a = harness.Harness(cfg_a)
        a_replies = [
            {
                "usage": {"prompt_tokens": 1000, "completion_tokens": 40},
                "timings": {"prompt_per_second": 400.0, "predicted_per_second": 45.0, "prompt_ms": 250.0, "cache_n": 800, "prompt_n": 200, "draft_n": 20, "draft_n_accepted": 14},
                "choices": [{"finish_reason": "tool_calls", "message": {
                    "reasoning_content": "think" * 40,
                    "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": '{"path":"sample_m.txt"}'}}],
                }}],
            },
            {
                "usage": {"prompt_tokens": 1100, "completion_tokens": 30},
                "timings": {"prompt_per_second": 420.0, "predicted_per_second": 49.0, "prompt_ms": 120.0, "cache_n": 950, "prompt_n": 150, "draft_n": 10, "draft_n_accepted": 8},
                "choices": [{"finish_reason": "stop", "message": {"reasoning_content": "ok", "content": "Alpha result done"}}],
            },
        ]
        with mock.patch.object(harness, "probe_inference_server", return_value={
            "api_base": "http://127.0.0.1:1/v1", "root": "http://127.0.0.1:1", "healthy": True,
            "model": "model-alpha", "models": ["model-alpha"], "n_ctx": 65536, "total_slots": 2,
            "model_ftype": "IQ4_XS", "model_file": "alpha.gguf", "n_params": 35000000000, "model_size": 18000000000, "build_info": "b1",
        }):
            with mock.patch.object(harness, "chat_completion", side_effect=a_replies):
                harness.run_agent(task_prompt, cfg=cfg_a, harness=h_a, task_id="bm-1")
        h_a.close()

        # Run 2: model-beta (Q8_0) on identical prompt (matched task_hash!)
        cfg_b = harness._deep_merge(base_cfg, {"model": "model-beta"})
        h_b = harness.Harness(cfg_b)
        b_replies = [
            {
                "usage": {"prompt_tokens": 1000, "completion_tokens": 50},
                "timings": {"prompt_per_second": 300.0, "predicted_per_second": 30.0, "prompt_ms": 330.0, "cache_n": 700, "prompt_n": 300},
                "choices": [{"finish_reason": "stop", "message": {"reasoning_content": "r" * 20, "content": "Beta result done"}}],
            },
        ]
        with mock.patch.object(harness, "probe_inference_server", return_value={
            "api_base": "http://127.0.0.1:1/v1", "root": "http://127.0.0.1:1", "healthy": True,
            "model": "model-beta", "models": ["model-beta"], "n_ctx": 65536, "total_slots": 2,
            "model_ftype": "Q8_0", "model_file": "beta.gguf", "n_params": 32000000000, "model_size": 32000000000, "build_info": "b1",
        }):
            with mock.patch.object(harness, "chat_completion", side_effect=b_replies):
                harness.run_agent(task_prompt, cfg=cfg_b, harness=h_b, task_id="bm-2")
        h_b.close()

        # Verify agent_runs.jsonl, agent_runs.csv, model_comparison.json
        runs = harness._read_jsonl_safe(os.path.join(m_dir, "agent_runs.jsonl"))
        self.assertEqual(len(runs), 2)
        with open(os.path.join(m_dir, "agent_runs.csv"), encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 2)
        self.assertIn("thinking_ratio_pct", rows[0])
        comp = harness.rebuild_model_comparison(m_dir)
        self.assertEqual(len(comp["models"]), 2)
        self.assertEqual(len(comp["matched_tasks"]), 1)
        keys = {m["model_key"] for m in comp["models"]}
        self.assertIn("model-alpha [IQ4_XS]", keys)
        self.assertIn("model-beta [Q8_0]", keys)
        alpha_m = next(m for m in comp["models"] if m["model_key"] == "model-alpha [IQ4_XS]")
        self.assertEqual(alpha_m["first_try_tool_pct"], 100.0)
        self.assertGreater(alpha_m["thinking_ratio_pct"], 50.0)
        self.assertAlmostEqual(alpha_m["tg_tps_avg"], 47.0, places=1)
        self.assertAlmostEqual(alpha_m["kv_hit_avg_pct"], 83.3, places=0)
        self.assertAlmostEqual(alpha_m["mtp_accept_avg_pct"], 73.3, places=0)

        # CLI --report (text & json)
        cfg_file = os.path.join(self.tmp.name, "rep.json")
        with open(cfg_file, "w", encoding="utf-8") as f:
            json.dump({k: v for k, v in base_cfg.items() if not k.startswith("_")}, f)
        rep_txt = subprocess.run([sys.executable, os.path.join(PKG_DIR, "harness.py"), "--config", cfg_file, "--report"],
                                 capture_output=True, text=True, check=True)
        self.assertIn("model-alpha [IQ4_XS]", rep_txt.stdout)
        self.assertIn("Matched Head-to-Head", rep_txt.stdout)
        rep_json = subprocess.run([sys.executable, os.path.join(PKG_DIR, "harness.py"), "--config", cfg_file, "--report", "--output-format", "json"],
                                  capture_output=True, text=True, check=True)
        self.assertEqual(len(json.loads(rep_json.stdout)["models"]), 2)

        # Multi-slot /slots + post-seed llm_calls.jsonl + TUI S0/S1 rendering
        ms_state = {"n": 0}

        class MultiSlotHandler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _send(self, obj):
                b = json.dumps(obj).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(b)))
                self.end_headers()
                self.wfile.write(b)

            def do_GET(self):
                if self.path == "/slots":
                    ms_state["n"] += 1
                    d0 = 10 if ms_state["n"] == 1 else 20
                    d1 = 5 if ms_state["n"] == 1 else 15
                    self._send([
                        {"id": 0, "id_task": 100, "is_processing": True, "n_ctx": 65536, "n_prompt_tokens": 4000, "n_prompt_tokens_processed": 100, "n_prompt_tokens_cache": 3600, "next_token": [{"n_decoded": d0, "n_remain": 500}], "params": {}},
                        {"id": 1, "id_task": 101, "is_processing": True, "n_ctx": 65536, "n_prompt_tokens": 2000, "n_prompt_tokens_processed": 200, "n_prompt_tokens_cache": 1500, "next_token": [{"n_decoded": d1, "n_remain": 300}], "params": {}},
                    ])
                elif self.path == "/props":
                    self._send({"model_alias": "model-alpha", "model_ftype": "IQ4_XS", "total_slots": 2, "default_generation_settings": {"n_ctx": 65536}})
                else:
                    self._send({"data": [{"id": "model-alpha"}]})

        ms_srv = ThreadingHTTPServer(("127.0.0.1", 0), MultiSlotHandler)
        threading.Thread(target=ms_srv.serve_forever, daemon=True).start()
        try:
            log_p = os.path.join(self.tmp.name, "ms.err.log")
            with open(log_p, "w", encoding="utf-8") as f:
                f.write("")
            ms_cfg = harness._deep_merge(base_cfg, {
                "api_base": f"http://127.0.0.1:{ms_srv.server_address[1]}/v1",
                "dashboard": {"interval_s": 0.2, "log_file": log_p},
            })
            ctrl = harness_ui.HarnessController(cfg=ms_cfg, auto_probe=True)
            try:
                ctrl.poll_telemetry(force=True)
                # Append live post-seed task release to trigger llm_calls.jsonl persistence
                with open(log_p, "a", encoding="utf-8") as f:
                    f.write(
                        "slot select: id 0 | task -1 | selected slot by LCP similarity, f_sim_best = 0.912 (> 0.100 thold), f_keep = 0.950\n"
                        "slot print_timing: task 100 | prompt eval time = 250.00 ms / 100 tokens (2.50 ms per token, 400.00 tokens per second)\n"
                        "slot print_timing: task 100 | eval time = 1000.00 ms / 40 tokens (25.00 ms per token, 40.00 tokens per second)\n"
                        "slot print_timing: task 100 | total time = 1250.00 ms / 140 tokens\n"
                        "slot print_timing: task 100 | draft acceptance = 0.700 ( 28 accepted / 40 generated), mean len = 2.40\n"
                        "slot release: task 100 | stop processing: n_tokens = 4140, truncated = 0\n"
                    )
                time.sleep(0.25)
                snap = ctrl.poll_telemetry(force=True)
                self.assertEqual(snap["total_slots"], 2)
                self.assertEqual(snap["busy_slots"], 2)
                self.assertEqual(len(snap["slots"]), 2)
                llm_rows = harness._read_jsonl_safe(os.path.join(m_dir, "llm_calls.jsonl"))
                self.assertEqual(len(llm_rows), 1)
                self.assertAlmostEqual(llm_rows[0]["lcp_sim"], 0.912, places=3)
                ts = harness_ui.TuiState(tab=0)
                f0 = harness_ui.render_tui_frame(ctrl, ts, width=124, height=36, plain=True)
                self.assertIn("slots 2", f0)
                self.assertIn("S0", f0)
                self.assertIn("S1", f0)
                ts.tab = 2
                f2 = harness_ui.render_tui_frame(ctrl, ts, width=124, height=36, plain=True)
                self.assertIn("Model Benchmark", f2)
            finally:
                ctrl.close()
        finally:
            ms_srv.shutdown()
            ms_srv.server_close()

    def test_adaptive_think_router_kv_guard_directives_and_quality_escalation(self):
        # Directive parsing: standalone, inline PL2, ranges, bounds, budget, aliases
        self.assertEqual(harness.parse_think_directive("PL2 task a>b prio=1 think=high\ncheck"), {"think": "high"})
        self.assertEqual(harness.parse_think_directive("think:low..high\ndo work"), {"think": "auto", "think_floor": "low", "think_ceiling": "high"})
        self.assertEqual(harness.parse_think_directive("think_floor:medium\nthink_ceiling:max\nthink_budget:2400"), {"think_floor": "med", "think": "auto", "think_ceiling": "xhigh", "think_budget": 2400})
        self.assertEqual(harness.parse_think_directive("plain task without directive"), {})

        # Fixed pin stays strictly pinned
        r_fix = harness.ThinkRouter(self.cfg, "low", state_dir=self.h.state_dir)
        self.assertEqual(r_fix.decide(step=1, tier="fix", adversarial=True, task="hard"), ("low", "fixed"))
        self.assertEqual(r_fix.effective_wire_level("low", 9000), ("low", ""))

        # Auto mode: KV-prefix protection + ephemeral suffix pacing (no in-place mutation)
        caps = harness.normalize_backend_capabilities("ferrum", {"supports_reasoning_effort": True, "reasoning_effort_levels": ["low", "high", "xhigh"], "kv_prefix_mutates_on_effort_change": True})
        r_auto = harness.ThinkRouter(self.cfg, "auto", floor="low", ceiling="high", state_dir=self.h.state_dir, backend_caps=caps)
        lv1, rs1 = r_auto.decide(step=1, tier="fix", adversarial=False, task="Fix race condition and deadlock root cause")
        self.assertEqual(lv1, "high")
        self.assertEqual(r_auto.anchor_level, "high")
        lv2, rs2 = r_auto.decide(step=2, tier="fix", adversarial=False, last_tools=["read_file"], success_streak=1)
        self.assertEqual((lv2, rs2), ("low", "routine-read"))
        wire, pace = r_auto.effective_wire_level(lv2, est_prompt_tokens=6000)
        self.assertEqual(wire, "high")
        self.assertEqual(pace, "concise")
        orig_msgs = [{"role": "user", "content": "hi"}, {"role": "tool", "tool_call_id": "c1", "content": "file body"}]
        paced = harness.ThinkRouter.apply_ephemeral_pacing(orig_msgs, pace)
        self.assertIn("[Cognitive Pace: sprint", paced[-1]["content"])
        self.assertNotIn("Cognitive Pace", orig_msgs[-1]["content"])

        # Escalation rules: failure, boost, synthesis_ready
        self.assertEqual(r_auto.decide(step=3, tier="standard", adversarial=False, consecutive_failures=2)[0], "high")
        self.assertEqual(r_auto.decide(step=4, tier="standard", adversarial=False, boost="quality-gate")[0], "high")
        self.assertEqual(r_auto.decide(step=5, tier="standard", adversarial=False, synthesis_ready=True)[0], "high")

        # Checkpoint save/restore preserves anchor & counters
        saved = r_auto.state()
        r_rest = harness.ThinkRouter(self.cfg, "auto", state_dir=self.h.state_dir, backend_caps=caps)
        r_rest.restore(saved)
        self.assertEqual(r_rest.anchor_level, "high")
        self.assertEqual(r_rest.counts["low"], r_auto.counts["low"])

        # Learning guard: refuses shift when completion rate drops > 2%
        stats_p = os.path.join(self.h.state_dir, "think-stats.json")
        with open(stats_p, "w", encoding="utf-8") as f:
            json.dump({"standard": {
                "med": {"n": 20, "reward": 10.0, "completed": 19.0, "episodes": 20.0},
                "low": {"n": 20, "reward": 14.0, "completed": 15.0, "episodes": 20.0},
            }}, f)
        r_lrn = harness.ThinkRouter(self.cfg, "auto", state_dir=self.h.state_dir)
        self.assertEqual(r_lrn._learned_shift("standard", "med"), "med")

    def test_finetune_dataset_sft_dpo_grpo_redaction_and_export(self):
        ft_dir = os.path.join(self.tmp.name, "ft-data")
        exp_dir = os.path.join(self.tmp.name, "ft-export")
        sample_p = os.path.join(self.tmp.name, "ft_sample.txt")
        with open(sample_p, "w", encoding="utf-8") as f:
            f.write("OK_CONTENT\n" + ("x" * 600) + "\nAuthorization: Bearer sk-supersecret1234567890\n")
        cfg = harness._deep_merge(self.cfg, {
            "think": "auto",
            "quality": {"mode": "standard", "critic_rounds": 1, "gate_retries": 2},
            "context": {"mask_at_tokens": 100, "compact_at_tokens": 99999, "mask_keep_recent": 1, "mask_min_batch": 1, "mask_min_chars": 100},
            "finetune": {"enabled": True, "dir": ft_dir, "collect_sft": True, "collect_dpo": True, "collect_grpo": True, "max_obs_chars": 4000},
        })
        replies = [
            # Step 1: intentional error (missing file) to trigger tool_error_recovery DPO
            {"usage": {"prompt_tokens": 300, "completion_tokens": 30}, "choices": [{"finish_reason": "tool_calls", "message": {
                "reasoning_content": "try missing",
                "tool_calls": [{"id": "e1", "type": "function", "function": {"name": "read_file", "arguments": '{"path":"does_not_exist.txt"}'}}],
            }}]},
            # Step 2: valid read (contains secret + long text that observe_mask will mask later) + ledger
            {"usage": {"prompt_tokens": 400, "completion_tokens": 50}, "choices": [{"finish_reason": "tool_calls", "message": {
                "reasoning_content": "read real file and set ledger",
                "tool_calls": [
                    {"id": "r1", "type": "function", "function": {"name": "read_file", "arguments": '{"path":"ft_sample.txt"}'}},
                    {"id": "n1", "type": "function", "function": {"name": "note", "arguments": '{"kind":"plan","text":"read sample"}'}},
                    {"id": "n2", "type": "function", "function": {"name": "note", "arguments": '{"kind":"verify","text":"read ft_sample OK"}'}},
                    {"id": "t1", "type": "function", "function": {"name": "todo", "arguments": '{"action":"set","items":["read"]}'}},
                    {"id": "t2", "type": "function", "function": {"name": "todo", "arguments": '{"action":"done","index":0}'}},
                ],
            }}]},
            # Step 3: draft missing verify: field -> triggers quality_gate_repair
            {"usage": {"prompt_tokens": 500, "completion_tokens": 20}, "choices": [{"finish_reason": "stop", "message": {
                "reasoning_content": "draft 1", "content": "draft missing fields",
            }}]},
            # Step 4: valid-format draft -> rejected by critic -> triggers critic_revision_repair
            {"usage": {"prompt_tokens": 520, "completion_tokens": 20}, "choices": [{"finish_reason": "stop", "message": {
                "reasoning_content": "draft 2", "content": "head: n/a\nverify: read_file ft_sample.txt => ok marker checked\ndraft two",
            }}]},
            # Critic REVISE
            {"usage": {"prompt_tokens": 200, "completion_tokens": 10}, "choices": [{"finish_reason": "stop", "message": {
                "content": "REVISE\nInclude exact OK_CONTENT marker.",
            }}]},
            # Step 5: revised accepted draft
            {"usage": {"prompt_tokens": 550, "completion_tokens": 25}, "choices": [{"finish_reason": "stop", "message": {
                "reasoning_content": "include marker", "content": "head: n/a\nverify: read_file ft_sample.txt => OK_CONTENT",
            }}]},
        ]
        with mock.patch.object(harness, "probe_inference_server", return_value={
            "api_base": "http://127.0.0.1:1/v1", "root": "http://127.0.0.1:1", "healthy": True,
            "model": "qwen4-ft", "models": ["qwen4-ft"], "n_ctx": 65536, "total_slots": 2,
            "chat_template_caps": {"supports_reasoning_effort": True, "reasoning_effort_levels": ["low", "high", "xhigh"]},
        }):
            with mock.patch.object(harness, "chat_completion", side_effect=replies):
                ans, summary = harness.run_agent("Read ft_sample.txt and report OK_CONTENT", cfg=cfg, task_id="ft-1")
        self.assertIn("OK_CONTENT", ans)
        self.assertEqual(summary["phase"], "completed")
        self.assertIn("think", summary)

        sft_rows = harness._read_jsonl_safe(os.path.join(ft_dir, "trajectories_sft.jsonl"))
        dpo_rows = harness._read_jsonl_safe(os.path.join(ft_dir, "preference_dpo.jsonl"))
        grpo_rows = harness._read_jsonl_safe(os.path.join(ft_dir, "grpo_prompts.jsonl"))
        self.assertEqual(len(sft_rows), 1)
        sft_raw = json.dumps(sft_rows[0], ensure_ascii=False)
        self.assertIn("OK_CONTENT", sft_raw)
        self.assertNotIn("sk-supersecret1234567890", sft_raw)
        self.assertNotIn("omitted observation", sft_raw)
        kinds = {r["pair_kind"] for r in dpo_rows}
        self.assertIn("tool_error_recovery", kinds)
        self.assertIn("quality_gate_repair", kinds)
        self.assertIn("critic_revision_repair", kinds)
        self.assertEqual(len(grpo_rows), 1)

        cfg_file = os.path.join(self.tmp.name, "ft_cfg.json")
        with open(cfg_file, "w", encoding="utf-8") as f:
            json.dump(cfg, f)
        res = subprocess.run([
            sys.executable, os.path.join(PKG_DIR, "harness.py"),
            "--config", cfg_file, "--export-dataset", exp_dir,
            "--dataset-format", "all", "--min-reward", "-1.0",
        ], capture_output=True, text=True, check=True)
        manifest = json.loads(res.stdout)
        self.assertEqual(manifest["counts"]["sft_openai"], 1)
        self.assertEqual(manifest["counts"]["sft_sharegpt"], 1)
        self.assertGreaterEqual(manifest["counts"]["dpo"], 2)
        self.assertTrue(os.path.isfile(os.path.join(exp_dir, "dataset_info.json")))
        sg_row = harness._read_jsonl_safe(os.path.join(exp_dir, "sft_sharegpt.jsonl"))[0]
        self.assertTrue(any(c.get("from") == "function_call" for c in sg_row["conversations"]))
        self.assertTrue(any("<think>" in str(c.get("value", "")) for c in sg_row["conversations"]))

    def test_pluggable_inference_backend_capabilities_and_custom_module(self):
        # Qwen4 Jinja safety: 'med' must never emit rejected 'medium'
        caps_qwen = harness.normalize_backend_capabilities("ferrum", {
            "supports_reasoning_effort": True, "reasoning_effort_levels": ["low", "high", "xhigh"],
        })
        self.assertEqual(harness.map_level_to_backend_effort("low", caps_qwen), (True, "low"))
        self.assertEqual(harness.map_level_to_backend_effort("med", caps_qwen), (True, "high"))
        self.assertEqual(harness.map_level_to_backend_effort("off", caps_qwen), (False, None))
        self.assertEqual(harness.map_level_to_backend_effort("xhigh", caps_qwen), (True, "xhigh"))

        # OpenAICompatBackend omits Ferrum-specific top_k and chat_template_kwargs
        captured = {}

        class FakeResp:
            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def read(self):
                return json.dumps({"choices": [{"finish_reason": "stop", "message": {"content": "ok"}}]}).encode()

        def fake_urlopen(req, timeout=60):
            captured["payload"] = json.loads(req.data.decode("utf-8"))
            return FakeResp()

        oa_cfg = harness._deep_merge(self.cfg, {"backend": {"provider": "openai-compat", "capabilities": {"supports_reasoning_effort": True}}})
        with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen):
            harness.chat_completion(oa_cfg, {"enable_thinking": True, "reasoning_effort": "medium", "max_tokens": 512}, "m1", [{"role": "user", "content": "hi"}], tools=False)
        self.assertNotIn("top_k", captured["payload"])
        self.assertNotIn("chat_template_kwargs", captured["payload"])
        self.assertEqual(captured["payload"]["reasoning_effort"], "medium")

        # Custom backend loaded via backend.module_path
        mod_file = os.path.join(self.tmp.name, "my_custom_backend.py")
        with open(mod_file, "w", encoding="utf-8") as f:
            f.write(
                "import harness\n"
                "class MyBackend(harness.InferenceBackend):\n"
                "    provider = 'my-engine'\n"
                "    def probe(self, timeout=4.0):\n"
                "        return {'healthy': True, 'model': 'my-model', 'models': ['my-model'], 'n_ctx': 32768, 'total_slots': 1, 'backend_capabilities': {'provider': 'my-engine', 'kv_prefix_mutates_on_effort_change': False}}\n"
                "    def chat_completion(self, budgets, model, messages, tools=True, tool_schemas=None, temperature=None):\n"
                "        return {'usage': {'prompt_tokens': 50, 'completion_tokens': 10}, 'choices': [{'finish_reason': 'stop', 'message': {'content': 'CUSTOM_BACKEND_OK'}}]}\n"
                "def create_backend(cfg):\n"
                "    return MyBackend(cfg)\n"
            )
        custom_cfg = harness._deep_merge(self.cfg, {
            "quality": {"mode": "fast"},
            "backend": {"provider": "custom", "module_path": mod_file + ":create_backend", "capabilities": {"provider": "my-engine", "kv_prefix_mutates_on_effort_change": False}},
        })
        ans, summary = harness.run_agent("say hello", cfg=custom_cfg)
        self.assertEqual(ans, "CUSTOM_BACKEND_OK")
        self.assertEqual(summary["phase"], "completed")

    def test_ferrum_rust_backend_end_to_end_server_and_hybrid_inference(self):
        ferrum_bin = harness.find_ferrum_binary(self.cfg)
        if not ferrum_bin:
            self.skipTest("ferrum binary not built")
        # Build a tiny valid GGUF v3 fixture purely in Python stdlib
        import struct, socket, subprocess, urllib.request
        vocab = [
            "a", "b", " ", "<|im_start|>", "<|im_end|>", "<think>", "</think>", "ok",
            "t8", "t9", "t10", "t11", "t12", "t13", "t14", "t15",
        ]
        embd = 64
        ff = 64
        kvs = [
            ("general.architecture", 8, "llama"),
            ("general.name", 8, "ferrum-e2e-mini"),
            ("llama.embedding_length", 4, embd),
            ("llama.block_count", 4, 1),
            ("llama.attention.head_count", 4, 4),
            ("llama.attention.head_count_kv", 4, 2),
            ("llama.feed_forward_length", 4, ff),
            ("llama.context_length", 4, 128),
            ("tokenizer.ggml.model", 8, "gpt2"),
            ("tokenizer.ggml.tokens", 9, vocab),
            ("tokenizer.ggml.eos_token_id", 4, 4),
        ]
        def wstr(s):
            b = s.encode("utf-8")
            return struct.pack("<Q", len(b)) + b
        buf = bytearray(b"GGUF" + struct.pack("<IQQ", 3, 10, len(kvs)))
        for k, vt, val in kvs:
            buf += wstr(k) + struct.pack("<I", vt)
            if vt == 8:
                buf += wstr(val)
            elif vt == 4:
                buf += struct.pack("<I", val)
            elif vt == 9:
                buf += struct.pack("<IQ", 8, len(val))
                for s in val:
                    buf += wstr(s)
        def mk_f32(n, val=0.01):
            return struct.pack(f"<{n}f", *([val] * n))
        tensors = [
            ("token_embd.weight", [embd, len(vocab)], mk_f32(embd * len(vocab), 0.02)),
            ("output_norm.weight", [embd], mk_f32(embd, 1.0)),
            ("blk.0.attn_norm.weight", [embd], mk_f32(embd, 1.0)),
            ("blk.0.attn_q.weight", [embd, embd], mk_f32(embd * embd, 0.01)),
            ("blk.0.attn_k.weight", [embd, embd // 2], mk_f32(embd * (embd // 2), 0.01)),
            ("blk.0.attn_v.weight", [embd, embd // 2], mk_f32(embd * (embd // 2), 0.01)),
            ("blk.0.attn_output.weight", [embd, embd], mk_f32(embd * embd, 0.01)),
            ("blk.0.ffn_norm.weight", [embd], mk_f32(embd, 1.0)),
            ("blk.0.ffn_gate.weight", [embd, ff], mk_f32(embd * ff, 0.01)),
            ("blk.0.ffn_up.weight", [embd, ff], mk_f32(embd * ff, 0.01)),
            ("blk.0.ffn_down.weight", [ff, embd], mk_f32(ff * embd, 0.01)),
        ]
        # Patch tensor count cleanly (11 tensors)
        struct.pack_into("<Q", buf, 8, len(tensors))
        off = 0
        for name, dims, raw in tensors:
            off = (off + 31) & ~31
            buf += wstr(name) + struct.pack("<I", len(dims))
            for d in dims:
                buf += struct.pack("<Q", d)
            buf += struct.pack("<IQ", 0, off)
            off += len(raw)
        pad = ((len(buf) + 31) & ~31) - len(buf)
        buf += b"\x00" * pad
        base = len(buf)
        cur = 0
        for _, _, raw in tensors:
            cur = (cur + 31) & ~31
            if len(buf) < base + cur:
                buf += b"\x00" * (base + cur - len(buf))
            buf += raw
            cur += len(raw)

        gguf_path = os.path.join(self.tmp.name, "mini.gguf")
        with open(gguf_path, "wb") as f:
            f.write(buf)
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]

        proc = subprocess.Popen(
            [ferrum_bin, "serve", "-m", gguf_path, "--port", str(port), "--backend", "cpu", "-np", "2", "-kvu", "-c", "128"],
            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
        )
        try:
            url = f"http://127.0.0.1:{port}"
            ok = False
            for _ in range(50):
                try:
                    with urllib.request.urlopen(url + "/health", timeout=0.5) as r:
                        if r.status == 200:
                            ok = True
                            break
                except Exception:
                    time.sleep(0.1)
            self.assertTrue(ok, "ferrum server failed to start")
            info = harness.probe_inference_server(url + "/v1", "", backend_cfg={"provider": "ferrum"})
            self.assertTrue(info["healthy"])
            self.assertEqual(info["model"], "ferrum-e2e-mini")
            self.assertEqual(info["total_slots"], 2)
            bc = info["backend_capabilities"]
            self.assertEqual(bc["provider"], "ferrum")
            self.assertTrue(bc["supports_per_request_thinking_budget"])
            self.assertFalse(bc["kv_prefix_mutates_on_effort_change"])

            f_cfg = harness._deep_merge(self.cfg, {
                "api_base": url + "/v1",
                "model": "auto",
                "quality": {"mode": "fast"},
                "backend": {"provider": "ferrum"},
                "context": {"n_ctx": 0},
            })
            ans, summary = harness.run_agent("ab", cfg=f_cfg)
            self.assertEqual(summary["phase"], "completed")
            self.assertIsInstance(ans, str)
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=3)
            if proc.stderr:
                proc.stderr.close()

    def test_tui_gui_server_power_toggle(self):
        import harness_ui
        import socket
        import urllib.request

        # Reserve an ephemeral port and release it for the dummy backend script
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]

        srv_py = os.path.join(self.tmp.name, "dummy_srv.py")
        pid_file = os.path.join(self.tmp.name, "dummy_srv.pid")
        cfg_file = os.path.join(self.tmp.name, "srv_cfg.json")
        stop_py = os.path.join(self.tmp.name, "stop_dummy.py")

        with open(srv_py, "w", encoding="utf-8") as f:
            f.write(
                "import http.server, json, os, sys\n"
                "port, pidf = int(sys.argv[1]), sys.argv[2]\n"
                "prov = os.environ.get('QWEN_BACKEND_PROVIDER', 'ferrum')\n"
                "open(pidf, 'w').write(str(os.getpid()))\n"
                "class H(http.server.BaseHTTPRequestHandler):\n"
                "  def log_message(self, *a): pass\n"
                "  def _j(self, obj):\n"
                "    b = json.dumps(obj).encode()\n"
                "    self.send_response(200); self.send_header('Content-Type','application/json')\n"
                "    self.send_header('Content-Length', str(len(b))); self.end_headers(); self.wfile.write(b)\n"
                "  def do_GET(self):\n"
                "    if self.path == '/health': self._j({'status':'ok'})\n"
                "    elif self.path == '/v1/models': self._j({'data':[{'id':'m-test'}]})\n"
                "    elif self.path == '/props':\n"
                "      p = {'model_alias':'m-test','total_slots':2,'default_generation_settings':{'n_ctx':4096}}\n"
                "      if prov == 'ferrum': p['ferrum_backend'] = 'mock-rocm'\n"
                "      self._j(p)\n"
                "    elif self.path == '/slots': self._j([{'id':0,'is_processing':False,'n_ctx':4096},{'id':1,'is_processing':False,'n_ctx':4096}])\n"
                "    else: self._j({})\n"
                "http.server.ThreadingHTTPServer(('127.0.0.1', port), H).serve_forever()\n"
            )
        with open(stop_py, "w", encoding="utf-8") as f:
            f.write(
                "import os, signal, subprocess, sys\n"
                "pf = sys.argv[1]\n"
                "if os.path.isfile(pf):\n"
                "  pid = int(open(pf).read().strip() or '0')\n"
                "  if pid > 0:\n"
                "    if os.name == 'nt': subprocess.run(['taskkill','/PID',str(pid),'/T','/F'], capture_output=True, creationflags=0x08000000)\n"
                "    else:\n"
                "      try: os.kill(pid, signal.SIGTERM)\n"
                "      except OSError: pass\n"
                "  try: os.remove(pf)\n"
                "  except OSError: pass\n"
            )

        start_cmd = f'"{sys.executable}" "{srv_py}" {port} "{pid_file}"'
        stop_cmd = f'"{sys.executable}" "{stop_py}" "{pid_file}"'
        cfg = harness._deep_merge(self.cfg, {
            "api_base": f"http://127.0.0.1:{port}/v1",
            "backend": {"provider": "ferrum", "start_cmd": start_cmd, "stop_cmd": stop_cmd},
        })
        cfg["_config_path"] = cfg_file
        with open(cfg_file, "w", encoding="utf-8") as f:
            json.dump({k: v for k, v in cfg.items() if not k.startswith("_")}, f)

        ctrl = harness_ui.HarnessController(cfg=cfg, config_path=cfg_file, auto_probe=True)
        gui = None
        try:
            ts = harness_ui.TuiState(tab=0)
            offline_frame = harness_ui.render_tui_frame(ctrl, ts, width=120, height=36, plain=True)
            self.assertIn("OFFLINE (o:켜기)", offline_frame)
            self.assertIn("[ferrum]", offline_frame)
            self.assertIn("o:On/Off", offline_frame)

            # Turn ON with 'o'
            self.assertTrue(harness_ui.handle_tui_key(ctrl, ts, "o"))
            boot_frame = harness_ui.render_tui_frame(ctrl, ts, width=120, height=36, plain=True)
            self.assertTrue("STARTING" in boot_frame or "IDLE" in boot_frame)
            deadline = time.monotonic() + 10.0
            while time.monotonic() < deadline:
                if ctrl.telemetry.online and not ctrl.server_power_status()["action"]:
                    break
                time.sleep(0.15)
            self.assertTrue(ctrl.telemetry.online)
            self.assertEqual(ctrl.telemetry.server_engine, "ferrum")

            # Busy guard blocks normal 'o', allows Shift+O force
            ctrl.telemetry.busy_slots = 1
            res_busy = ctrl.toggle_backend_server(force=False)
            self.assertFalse(res_busy["ok"])
            self.assertTrue(res_busy.get("busy"))
            ctrl.telemetry.busy_slots = 0

            # Web GUI endpoint /api/server/toggle responds cleanly
            gui = harness_ui.HarnessGuiServer(ctrl, port=0)
            gui.start_background()
            hdr = {"Content-Type": "application/json", "X-Harness-Token": gui.token}
            req = urllib.request.Request(
                f"http://127.0.0.1:{gui.port}/api/server/toggle",
                data=b'{"force":true}', headers=hdr, method="POST",
            )
            with urllib.request.urlopen(req, timeout=5) as r:
                body = json.loads(r.read().decode())
                self.assertTrue(body["ok"])
                self.assertEqual(body["action"], "stopping")
            deadline = time.monotonic() + 10.0
            while time.monotonic() < deadline:
                if not ctrl.telemetry.online and not ctrl.server_power_status()["action"]:
                    break
                time.sleep(0.15)
            self.assertFalse(ctrl.telemetry.online)
        finally:
            if gui is not None:
                gui.shutdown()
            subprocess.run([sys.executable, stop_py, pid_file], capture_output=True)
            ctrl.close()

    def test_tui_throughput_graph_live_ferrum_slots_out_of_order_logs_and_idle_last_tps(self):
        import harness_ui
        import urllib.request

        # 1) Out-of-order logs (ferrum <= 0.3.1 prints release before print_timing) must not shift tasks by 1
        ooo_log = os.path.join(self.tmp.name, "ooo.err.log")
        with open(ooo_log, "w", encoding="utf-8") as f:
            f.write(
                "selected slot by LCP similarity, f_sim_best = 0.800, f_keep = 0.800\n"
                "slot launch_slot_with_task: id 0 | task 18 | processing task\n"
                "slot release: id 0 | task 18 | stop processing: n_tokens = 24218, truncated = 0\n"
                "slot print_timing: id 0 | task 18 | prompt eval time = 7419.17 ms / 1191 tokens (160.53 tokens per second)\n"
                "slot print_timing: id 0 | task 18 | eval time = 11903.33 ms / 390 tokens (32.76 tokens per second)\n"
                "slot print_timing: id 0 | task 18 | total time = 19322.50 ms / 1581 tokens\n"
                "slot print_timing: id 0 | task 18 | draft acceptance = 0.477 ( 191 accepted /  400 generated), mean len = 1.96\n"
                "slot launch_slot_with_task: id 0 | task 19 | processing task\n"
                "slot release: id 0 | task 19 | stop processing: n_tokens = 27831, truncated = 0\n"
                "slot print_timing: id 0 | task 19 | prompt eval time = 20057.56 ms / 3129 tokens (156.00 tokens per second)\n"
                "slot print_timing: id 0 | task 19 | eval time = 26885.31 ms / 875 tokens (32.55 tokens per second)\n"
                "slot print_timing: id 0 | task 19 | total time = 46942.87 ms / 4004 tokens\n"
                "slot print_timing: id 0 | task 19 | draft acceptance = 0.558 ( 462 accepted /  828 generated), mean len = 2.12\n"
            )

        # Mock /slots with bogus n_ctx=1 + live timings for prefill & decode
        slot_state = {"mode": "prefill", "dec": 0, "pp": 182.4, "tg": 0.0, "n_ctx": 1, "proc": True, "task": 20}

        class LiveSlotHandler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _send(self, obj):
                b = json.dumps(obj).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(b)))
                self.end_headers()
                self.wfile.write(b)

            def do_GET(self):
                if self.path == "/slots":
                    self._send([{
                        "id": 0,
                        "id_task": slot_state["task"],
                        "is_processing": slot_state["proc"],
                        "n_ctx": slot_state["n_ctx"],
                        "n_prompt_tokens": 1000,
                        "n_prompt_tokens_processed": 600 if slot_state["mode"] == "prefill" else 1000,
                        "n_prompt_tokens_cache": 400,
                        "next_token": [{"n_decoded": slot_state["dec"], "n_remain": 100}],
                        "timings": {
                            "prompt_per_second": slot_state["pp"],
                            "predicted_per_second": slot_state["tg"],
                            "prompt_ms": 1200.0,
                            "prompt_n": 600,
                            "predicted_n": slot_state["dec"],
                            "predicted_ms": 1500.0,
                        },
                    }])
                elif self.path == "/props":
                    self._send({
                        "model_alias": "qwen4-test",
                        "ferrum_backend": "rocm",
                        "total_slots": 1,
                        "default_generation_settings": {"n_ctx": 65536},
                    })
                else:
                    self._send({"data": [{"id": "qwen4-test"}]})

        srv = ThreadingHTTPServer(("127.0.0.1", 0), LiveSlotHandler)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            cfg = harness._deep_merge(self.cfg, {
                "api_base": f"http://127.0.0.1:{srv.server_address[1]}/v1",
                "dashboard": {"interval_s": 0.2, "log_file": ooo_log},
            })
            ctrl = harness_ui.HarnessController(cfg=cfg, auto_probe=True)
            try:
                # Poll 1: startup log seeding + bogus n_ctx=1 ignored in favor of /props 65536 + active prefill
                s1 = ctrl.poll_telemetry(force=True)
                self.assertEqual(s1["n_ctx"], 65536)
                self.assertEqual([t["task"] for t in s1["recent_tasks"][:2]], [19, 18])
                self.assertEqual(s1["recent_tasks"][0]["ev_tokens"], 875)
                self.assertAlmostEqual(s1["recent_tasks"][0]["draft_pct"], 55.8, places=1)
                self.assertEqual(s1["recent_tasks"][1]["ev_tokens"], 390)
                self.assertGreater(len(s1["series"]["tg"]), 0)
                self.assertGreater(len(s1["series"]["pp"]), 0)
                self.assertAlmostEqual(s1["tg_last"], 32.5, places=1)
                self.assertAlmostEqual(s1["pp_show"], 182.4, places=1)
                self.assertIsNotNone(s1["stats"]["tg"]["avg"])
                self.assertGreater(s1["stats"]["tg"]["now"] or 0.0, 0.0)

                ts = harness_ui.TuiState(tab=0)
                f_pre = harness_ui.render_tui_frame(ctrl, ts, width=124, height=36, plain=True)
                self.assertIn("pp 182 t/s", f_pre)
                self.assertIn("prefill…", f_pre)
                self.assertIn("182", f_pre)

                # Poll 2: active decode uses live timings.predicted_per_second
                slot_state.update(mode="decode", dec=50, tg=71.5, n_ctx=65536)
                time.sleep(0.22)
                s2 = ctrl.poll_telemetry(force=True)
                self.assertAlmostEqual(s2["tg_show"], 71.5, places=1)
                self.assertAlmostEqual(s2["tg_last"], 71.5, places=1)
                self.assertEqual(s2["n_ctx"], 65536)
                f_dec = harness_ui.render_tui_frame(ctrl, ts, width=124, height=36, plain=True)
                self.assertIn("71.5 t/s", f_dec)
                self.assertTrue("█" in f_dec or "▄" in f_dec)

                # Poll 3: sub-interval task completion appended even when idle right after
                slot_state.update(mode="idle", proc=False, dec=0, tg=0.0, pp=0.0)
                with open(ooo_log, "a", encoding="utf-8") as f:
                    f.write(
                        "slot launch_slot_with_task: id 0 | task 20 | processing task\n"
                        "slot print_timing: id 0 | task 20 | prompt eval time = 500.00 ms / 100 tokens (200.00 tokens per second)\n"
                        "slot print_timing: id 0 | task 20 | eval time = 1000.00 ms / 64 tokens (64.00 tokens per second)\n"
                        "slot print_timing: id 0 | task 20 | total time = 1500.00 ms / 164 tokens\n"
                        "slot print_timing: id 0 | task 20 | draft acceptance = 0.700 (  35 accepted /   50 generated), mean len = 2.40\n"
                        "slot release: id 0 | task 20 | stop processing: n_tokens = 1164, truncated = 0\n"
                    )
                time.sleep(0.22)
                s3 = ctrl.poll_telemetry(force=True)
                self.assertIsNone(s3["tg_show"])
                self.assertAlmostEqual(s3["tg_last"], 64.0, places=1)
                self.assertAlmostEqual(s3["pp_last"], 200.0, places=1)
                self.assertEqual(s3["recent_tasks"][0]["task"], 20)
                self.assertEqual(s3["series"]["tg"][-1], 64.0)
                self.assertEqual(s3["series"]["pp"][-1], 200.0)
                f_idle = harness_ui.render_tui_frame(ctrl, ts, width=124, height=36, plain=True)
                self.assertIn("last 64.0 t/s", f_idle)
                pp_lines = [ln for ln in f_idle.splitlines() if "프롬 " in ln]
                self.assertTrue(pp_lines and "200" in pp_lines[0] and "t/s" in pp_lines[0], repr(pp_lines))

                ts.tab = 2
                f_stats = harness_ui.render_tui_frame(ctrl, ts, width=124, height=36, plain=True)
                self.assertIn("last 64.0", f_stats)
                self.assertIn("200/", f_stats)

                # Ensure GUI template uses dualAxis for throughput chart
                self.assertIn("dualAxis:true", harness_ui._GUI_HTML)
            finally:
                ctrl.close()
        finally:
            srv.shutdown()
            srv.server_close()

        # 2) Real ferrum binary /slots live timing parity check (when built)
        ferrum_bin = harness.find_ferrum_binary(self.cfg)
        if ferrum_bin:
            import struct, socket
            vocab = ["a", "b", " ", "<|im_start|>", "<|im_end|>", "<think>", "</think>", "ok"] + [f"t{i}" for i in range(8, 16)]
            embd, ff = 64, 64
            kvs = [
                ("general.architecture", 8, "llama"),
                ("general.name", 8, "ferrum-slots-check"),
                ("llama.embedding_length", 4, embd),
                ("llama.block_count", 4, 1),
                ("llama.attention.head_count", 4, 4),
                ("llama.attention.head_count_kv", 4, 2),
                ("llama.feed_forward_length", 4, ff),
                ("llama.context_length", 4, 128),
                ("tokenizer.ggml.model", 8, "gpt2"),
                ("tokenizer.ggml.tokens", 9, vocab),
                ("tokenizer.ggml.eos_token_id", 4, 4),
            ]
            def wstr(s):
                b = s.encode("utf-8")
                return struct.pack("<Q", len(b)) + b
            buf = bytearray(b"GGUF" + struct.pack("<IQQ", 3, 11, len(kvs)))
            for k, vt, val in kvs:
                buf += wstr(k) + struct.pack("<I", vt)
                if vt == 8: buf += wstr(val)
                elif vt == 4: buf += struct.pack("<I", val)
                elif vt == 9:
                    buf += struct.pack("<IQ", 8, len(val))
                    for sv in val: buf += wstr(sv)
            mk_f32 = lambda n, val=0.01: struct.pack(f"<{n}f", *([val] * n))
            tensors = [
                ("token_embd.weight", [embd, len(vocab)], mk_f32(embd * len(vocab), 0.02)),
                ("output_norm.weight", [embd], mk_f32(embd, 1.0)),
                ("blk.0.attn_norm.weight", [embd], mk_f32(embd, 1.0)),
                ("blk.0.attn_q.weight", [embd, embd], mk_f32(embd * embd, 0.01)),
                ("blk.0.attn_k.weight", [embd, embd // 2], mk_f32(embd * (embd // 2), 0.01)),
                ("blk.0.attn_v.weight", [embd, embd // 2], mk_f32(embd * (embd // 2), 0.01)),
                ("blk.0.attn_output.weight", [embd, embd], mk_f32(embd * embd, 0.01)),
                ("blk.0.ffn_norm.weight", [embd], mk_f32(embd, 1.0)),
                ("blk.0.ffn_gate.weight", [embd, ff], mk_f32(embd * ff, 0.01)),
                ("blk.0.ffn_up.weight", [embd, ff], mk_f32(embd * ff, 0.01)),
                ("blk.0.ffn_down.weight", [ff, embd], mk_f32(ff * embd, 0.01)),
            ]
            off = 0
            for name, dims, raw in tensors:
                off = (off + 31) & ~31
                buf += wstr(name) + struct.pack("<I", len(dims))
                for d in dims: buf += struct.pack("<Q", d)
                buf += struct.pack("<IQ", 0, off)
                off += len(raw)
            buf += b"\x00" * (((len(buf) + 31) & ~31) - len(buf))
            base, cur = len(buf), 0
            for _, _, raw in tensors:
                cur = (cur + 31) & ~31
                if len(buf) < base + cur: buf += b"\x00" * (base + cur - len(buf))
                buf += raw
                cur += len(raw)
            gguf_p = os.path.join(self.tmp.name, "mini_slots.gguf")
            with open(gguf_p, "wb") as f:
                f.write(buf)
            with socket.socket() as sock:
                sock.bind(("127.0.0.1", 0))
                fport = sock.getsockname()[1]
            proc = subprocess.Popen(
                [ferrum_bin, "serve", "-m", gguf_p, "--port", str(fport), "--backend", "cpu", "-np", "1", "-c", "128"],
                stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
            )
            try:
                furl = f"http://127.0.0.1:{fport}"
                for _ in range(50):
                    try:
                        with urllib.request.urlopen(furl + "/health", timeout=0.5) as r:
                            if r.status == 200:
                                break
                    except Exception:
                        time.sleep(0.1)
                req = urllib.request.Request(
                    furl + "/v1/chat/completions",
                    data=json.dumps({"messages": [{"role": "user", "content": "ab"}], "max_tokens": 5, "temperature": 0}).encode(),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=10) as r:
                    cbody = json.loads(r.read().decode())
                self.assertIn("prompt_per_second", cbody["timings"])
                self.assertGreater(cbody["timings"]["predicted_per_second"], 0.0)
                with urllib.request.urlopen(furl + "/slots", timeout=5) as r:
                    sbody = json.loads(r.read().decode())
                self.assertEqual(sbody[0]["n_ctx"], 128)
                self.assertEqual(sbody[0]["n_decoded"], 5)
                self.assertIn("prompt_per_second", sbody[0]["timings"])
                self.assertGreater(sbody[0]["timings"]["predicted_per_second"], 0.0)
            finally:
                proc.terminate()
                try:
                    proc.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=3)
                if proc.stderr:
                    proc.stderr.close()

    def test_pure_rust_agent_harness_and_tool_rescue_and_pl2_gates(self):
        # 1. Python tool-call rescues (Markdown, Anthropic input, bash/cat aliases)
        md_calls = harness.parse_all_text_tool_calls(
            "**Tool calls:**\n\n**todo**\n```json\n{\"action\":\"set\",\"items\":[\"check a.py\",\"final report\"]}\n```\n\n"
            "**note**\n```json\n{\"kind\":\"plan\",\"text\":\"inspect and verify\"}\n```"
        )
        self.assertEqual(len(md_calls), 2)
        self.assertEqual(md_calls[0][0], "todo")
        self.assertEqual(md_calls[1][0], "note")

        anth_calls = harness.parse_all_text_tool_calls(
            '[{"id":"toolu_1","name":"bash","input":{"command":"git rev-parse HEAD"}}]'
        )
        self.assertEqual(anth_calls, [("bash", {"command": "git rev-parse HEAD"})])
        mapped, margs = harness._resolve_tool_alias("bash", {"command": "echo hi"}, has_remote=False)
        self.assertEqual(mapped, "run_command")
        self.assertEqual(margs["command"], "echo hi")

        # 2. Structured `ev: verify ... => ...` & anti-paper-filling real-tool gate
        self.assertEqual(
            harness.evidence_field_gaps("PL2 result a>b re=7\nhead:abc1234\nev:verify pytest -q => rc=0, 12 passed"),
            [],
        )
        h2 = harness.Harness(dict(self.cfg))
        try:
            h2.call("todo", {"action": "set", "items": ["inspect target.py", "submit final result"]})
            h2.call("todo", {"action": "done", "index": 0})
            h2.call("note", {"kind": "plan", "text": "goal and steps"})
            h2.call("note", {"kind": "evidence", "text": "target.py:1 VAL=1"})
            h2.call("note", {"kind": "verify", "text": "checked target.py"})
            h2.call("note", {"kind": "reflect", "text": "all good"})
            h2.stats["gate_rejections"] = 1
            draft = "done\nhead: n/a\nverify: read_file target.py => 1 line ok"
            gaps_paper = harness.quality_gaps(h2, mode="strict", draft=draft)
            self.assertTrue(any("no real inspection" in g for g in gaps_paper))
            with open(os.path.join(self.tmp.name, "target.py"), "w", encoding="utf-8") as f:
                f.write("VAL = 1\n")
            h2.call("cat", {"file_path": "target.py"})
            self.assertEqual(harness.quality_gaps(h2, mode="strict", draft=draft), [])
            self.assertTrue(all(t["done"] for t in h2.todos))
        finally:
            h2.close()

        # 3. Pure-Rust `ferrum agent` delegation via `run_rust_agent`
        ferrum_bin = harness.ensure_ferrum_binary(self.h.state_dir, self.cfg, build=True)
        if not ferrum_bin:
            self.skipTest("ferrum binary not available")
        responses = [
            {"usage": {"prompt_tokens": 110, "completion_tokens": 35},
             "choices": [{"finish_reason": "stop", "message": {
                 "reasoning_content": "plan first",
                 "content": "**Tool calls:**\n\n**todo**\n```json\n{\"action\":\"set\",\"items\":[\"edit target.py\",\"final report\"]}\n```\n\n**note**\n```json\n{\"kind\":\"plan\",\"text\":\"read and update target.py\"}\n```"
             }}]},
            {"usage": {"prompt_tokens": 160, "completion_tokens": 40},
             "choices": [{"finish_reason": "tool_calls", "message": {"tool_calls": [
                 {"id": "r1", "type": "function", "function": {"name": "cat", "arguments": "{\"file_path\":\"target.py\"}"}},
                 {"id": "r2", "type": "function", "function": {"name": "edit_file", "arguments": "{\"path\":\"target.py\",\"old\":\"VAL = 1\",\"new\":\"VAL = 9\"}"}},
                 {"id": "r3", "type": "function", "function": {"name": "note", "arguments": "{\"kind\":\"evidence\",\"text\":\"target.py:1 updated to 9\"}"}},
                 {"id": "r4", "type": "function", "function": {"name": "note", "arguments": "{\"kind\":\"verify\",\"text\":\"verified target.py:1 VAL = 9\"}"}},
                 {"id": "r5", "type": "function", "function": {"name": "note", "arguments": "{\"kind\":\"reflect\",\"text\":\"verified edge cases\"}"}},
                 {"id": "r6", "type": "function", "function": {"name": "todo", "arguments": "{\"action\":\"done\",\"index\":0}"}},
             ]}}]},
            {"usage": {"prompt_tokens": 220, "completion_tokens": 30},
             "choices": [{"finish_reason": "stop", "message": {
                 "content": "Updated target.py to 9.\nhead: n/a\nev:verify read_file target.py => VAL = 9 (1 line ok)"
             }}]},
            {"usage": {"prompt_tokens": 190, "completion_tokens": 8},
             "choices": [{"finish_reason": "stop", "message": {"content": "PASS"}}]},
        ]
        srv = MockFerrumServer(responses).start()
        try:
            rcfg = dict(self.cfg)
            rcfg["api_base"] = srv.base_url
            rcfg["quality"] = {"mode": "strict", "critic_rounds": 1}
            ans, summary = harness.run_rust_agent("Update VAL to 9 in target.py", cfg=rcfg, task_id="rust-e2e-1")
            self.assertIn("Updated target.py to 9.", ans)
            self.assertEqual(summary.get("phase"), "completed")
            self.assertEqual(summary.get("engine"), "ferrum-agent-rs")
            with open(os.path.join(self.tmp.name, "target.py"), encoding="utf-8") as f:
                self.assertEqual(f.read(), "VAL = 9\n")
        finally:
            srv.stop()

    def test_muse_glimmer_atem_channel_reasoning_sampling_and_kv_router(self):
        # 1. Model ID / GGUF detection & 4-level native reasoning_effort capability profile
        self.assertTrue(harness.is_muse_glimmer_model("Muse-Glimmer-1.5-30B-Q4_K_M.gguf"))
        self.assertTrue(harness.is_muse_glimmer_model("meta/muse-glimmer-1.0"))
        self.assertFalse(harness.is_muse_glimmer_model("Qwen4-35B-A3B"))
        caps = harness.normalize_backend_capabilities("ferrum", model_hint="Muse-Glimmer-1.5-30B")
        self.assertTrue(caps["is_muse_glimmer"])
        self.assertTrue(caps["supports_reasoning_effort"])
        self.assertEqual(caps["reasoning_effort_levels"], ["low", "medium", "high", "xhigh"])
        self.assertEqual(harness.map_level_to_backend_effort("med", caps), (True, "medium"))
        self.assertEqual(harness.map_level_to_backend_effort("xhigh", caps), (True, "xhigh"))

        # 2. Channel-scoped `to=self` reasoning extraction + `<|eom|>` / `<|eot|>` stripping
        raw_muse = (
            "<|start|>assistant to=self<|message|>Check target.py and run quick probe first.<|eom|>"
            "<|start|>assistant to=functions<|message|>"
            "<atem:function_calls>\n"
            "<atem:invoke name=\"file.edit\">\n"
            "<atem:parameter name=\"path\">target.py</atem:parameter>\n"
            "<atem:parameter name=\"old\">\n    VAL = 1\n</atem:parameter>\n"
            "<atem:parameter name=\"new\">\n    VAL = 2\n</atem:parameter>\n"
            "</atem:invoke>\n"
            "<atem:invoke name=\"bash.exec\">\n"
            "<atem:parameter name=\"argv\">[\"pytest\", \"-q\"]</atem:parameter>\n"
            "<atem:parameter name=\"timeout\">15</atem:parameter>\n"
            "</atem:invoke>\n"
            "</atem:function_calls><|eom|><|eot|>"
        )
        clean_content, extracted_think = harness.extract_muse_glimmer_channels(raw_muse, "")
        self.assertEqual(extracted_think, "Check target.py and run quick probe first.")
        self.assertNotIn("to=self", clean_content)
        self.assertNotIn("<|eom|>", clean_content)
        self.assertNotIn("<|eot|>", clean_content)

        # 3. Parallel ATEM `<atem:invoke>` parsing, whitespace preservation, and dotted alias resolution
        parsed = harness.parse_all_text_tool_calls(clean_content, reasoning=extracted_think)
        self.assertEqual(len(parsed), 2)
        n0, a0 = harness._resolve_tool_alias(parsed[0][0], parsed[0][1])
        n1, a1 = harness._resolve_tool_alias(parsed[1][0], parsed[1][1])
        self.assertEqual(n0, "edit_file")
        self.assertEqual(a0["path"], "target.py")
        self.assertEqual(a0["old"], "    VAL = 1")
        self.assertEqual(a0["new"], "    VAL = 2")
        self.assertEqual(n1, "run_command")
        self.assertEqual(a1["argv"], ["pytest", "-q"])
        self.assertEqual(a1["timeout"], 15)

        # 4. Turn-0 KV-invariant wire_level anchoring on Muse Glimmer (even below 1800 prompt tokens)
        tr = harness.ThinkRouter(self.cfg, "auto", backend_caps=caps)
        lv1, _ = tr.decide(step=1, tier="fix", adversarial=False, task="Fix parser bug in target.py")
        w1, _ = tr.effective_wire_level(lv1, est_prompt_tokens=450)
        lv2, _ = tr.decide(
            step=2, tier="fix", adversarial=False, task="Fix parser bug in target.py",
            success_streak=2, last_tools=["read_file"],
        )
        w2, p2 = tr.effective_wire_level(lv2, est_prompt_tokens=620)
        self.assertEqual(lv2, "low")
        self.assertEqual(w2, w1)  # `<|start|>system` Reasoning strength NEVER mutates after turn 0!
        self.assertEqual(p2, "concise")

        # 5. Calibrated Muse Glimmer sampling auto-upgrade (temp 0.6->1.0, top_k 20->64 when untouched)
        captured_payload = {}

        class _FakeResp:
            def __enter__(self):
                return self
            def __exit__(self, *a):
                return False
            def read(self):
                return json.dumps({"choices": [{"finish_reason": "stop", "message": {"content": "ok"}}]}).encode()

        def _fake_urlopen(req, timeout=60):
            captured_payload.update(json.loads(req.data.decode("utf-8")))
            return _FakeResp()

        with mock.patch("urllib.request.urlopen", side_effect=_fake_urlopen):
            be = harness.FerrumBackend(harness.default_config())
            be.chat_completion(
                {"max_tokens": 1024, "enable_thinking": True, "reasoning_effort": "medium", "backend_capabilities": caps},
                "Muse-Glimmer-1.5-30B",
                [{"role": "user", "content": "hi"}],
                tools=False,
            )
        self.assertAlmostEqual(captured_payload["temperature"], 1.0, places=5)
        self.assertEqual(captured_payload["top_k"], 64)
        self.assertEqual(captured_payload["chat_template_kwargs"]["reasoning_effort"], "medium")

    def test_qwen4_ferrum_kv_invariant_wire_anchoring_and_smooth_telemetry(self):
        import harness_ui

        # 1. Qwen4 on ferrum locks `wire_level` from turn 0 so `<|im_start|>system` Reasoning effort
        #    never mutates mid-trajectory, while still scaling per-step `reasoning_budget`!
        q4_caps = harness.normalize_backend_capabilities("ferrum", model_hint="qwen4-35b")
        self.assertTrue(q4_caps["is_qwen4_effort"])
        self.assertTrue(q4_caps["kv_prefix_mutates_on_effort_change"])
        self.assertTrue(q4_caps["supports_per_request_thinking_budget"])
        tr = harness.ThinkRouter(self.cfg, "auto", backend_caps=q4_caps)
        lv1, _ = tr.decide(step=1, tier="fix", adversarial=False, task="Fix multi-slot race in server.rs")
        w1, _ = tr.effective_wire_level(lv1, est_prompt_tokens=500)
        lv2, _ = tr.decide(
            step=2, tier="fix", adversarial=False, task="Fix multi-slot race in server.rs",
            success_streak=2, last_tools=["read_file"],
        )
        w2, p2 = tr.effective_wire_level(lv2, est_prompt_tokens=900)
        self.assertEqual(lv2, "low")
        self.assertEqual(w2, w1)
        self.assertEqual(p2, "concise")

        # 2. Telemetry prefill->decode transition subtraction & brief inter-step tool gap holdover
        tel = harness_ui.FerrumTelemetry(dict(self.cfg), probe_network=False)

        class _StubClient:
            def __init__(self):
                self.slots_resp = []
            def get_json(self, path, timeout=1.0):
                if path == "/slots":
                    return self.slots_resp
                return {"default_generation_settings": {"n_ctx": 65536}, "total_slots": 2}
            def close(self):
                pass

        stub = _StubClient()
        tel.client = stub
        # Tick 1: prefill took 800ms of a 1.0s interval and decoded 16 tokens in the remaining 200ms (~80 t/s)
        stub.slots_resp = [{
            "id": 0, "id_task": 10, "is_processing": True, "n_ctx": 65536,
            "n_prompt_tokens": 2000, "n_prompt_tokens_cache": 1800, "n_prompt_tokens_processed": 2000,
            "next_token": [{"n_decoded": 16, "n_remain": 100}],
            "timings": {"prompt_ms": 800.0},
        }]
        tel.prev_t = time.monotonic() - 1.0
        s1 = tel.poll(force=True, agent_ctx_tokens=2000)
        self.assertGreater(s1["tg_show"], 60.0)  # Must reflect ~80 t/s, NOT 16/1.0 = 16 t/s!

        # Tick 2: 400ms later, slot briefly idle during a fast `read_file` tool execution while agent_ctx_tokens > 0
        stub.slots_resp = [{
            "id": 0, "id_task": 10, "is_processing": False, "n_ctx": 65536,
            "n_prompt_tokens": 2000, "n_prompt_tokens_cache": 1800, "n_prompt_tokens_processed": 2000,
            "next_token": [{"n_decoded": 48, "n_remain": 0}],
            "timings": {},
        }]
        s2 = tel.poll(force=True, agent_ctx_tokens=2048)
        self.assertGreater(tel.hist_tg[-1], 60.0)  # No 0.0 t/s sawtooth drop during brief tool execution!

    def test_llm_shell_standalone_tools_and_no_exec_guard(self):
        h = harness.Harness(self.cfg)
        try:
            # 1. Default shell is now `lsh` (Local-LLM-Optimized Shell)
            self.assertEqual(h.default_shell, "lsh")
            sub = os.path.join(self.tmp.name, "sub")
            os.makedirs(sub, exist_ok=True)
            with open(os.path.join(sub, "data.txt"), "w", encoding="utf-8") as f:
                f.write("alpha\nbeta needle\ngamma\ndelta needle\nepsilon\n")
            with open(os.path.join(sub, ".env"), "w", encoding="utf-8") as f:
                f.write("export APP_ENV=staging\nMY_PORT=9090\n")
            with open(os.path.join(self.tmp.name, "rows.jsonl"), "w", encoding="utf-8") as f:
                f.write('{"name":"alice","score":10}\n{"name":"bob","score":20}\n')

            # Persistent cd, lazy source .env && export expansion, pipes, cat slice, jq, sha256sum
            r1 = h.call("llm_shell", {"command": "cd sub && source .env && export EXTRA=ok && echo $APP_ENV:$MY_PORT:$EXTRA"})
            self.assertIn("staging:9090:ok", r1)
            self.assertIn("cwd=sub", r1)
            r2 = h.call("llm_shell", {"command": "cat -n data.txt:2:4 | grep needle | wc -l"})
            self.assertTrue(r2.startswith("2"), r2)
            r3 = h.call("run_command", {"argv": ["echo '{\"a\":{\"b\":42}}' | jq a.b"]})
            self.assertTrue(r3.startswith("42"), r3)
            r4 = h.call("llm_shell", {"command": "cd .. && sha256sum rows.jsonl"})
            self.assertIn("  rows.jsonl", r4)

            # 2. find_files & multi_edit transactional rollback + commit
            ff = h.call("find_files", {"pattern": "*.jsonl"})
            self.assertIn("rows.jsonl", ff)
            bad_me = h.call("multi_edit", {
                "path": "sub/data.txt",
                "edits": [{"old": "alpha", "new": "ALPHA"}, {"old": "MISSING", "new": "X"}],
            })
            self.assertTrue(bad_me.startswith("error:"))
            with open(os.path.join(sub, "data.txt"), encoding="utf-8") as f:
                self.assertTrue(f.read().startswith("alpha"))
            ok_me = h.call("multi_edit", {
                "path": "sub/data.txt",
                "edits": [{"old": "alpha", "new": "ALPHA"}, {"old": "gamma", "new": "GAMMA"}],
            })
            self.assertIn("applied multi_edit", ok_me)

            # 3. fs_manage & archive_tool roundtrip + Zip-Slip guard
            self.assertIn("created dir", h.call("fs_manage", {"action": "mkdir", "path": "out"}))
            self.assertIn("copied", h.call("fs_manage", {"action": "copy", "path": "sub/data.txt", "dst": "out/d.txt"}))
            self.assertIn("refused to delete protected path", h.call("fs_manage", {"action": "delete", "path": "."}))
            self.assertIn("created archive", h.call("archive_tool", {"action": "create", "path": "b.tar.gz", "sources": ["out/d.txt"]}))
            self.assertIn("out/d.txt", h.call("archive_tool", {"action": "list", "path": "b.tar.gz"}))
            self.assertIn("extracted", h.call("archive_tool", {"action": "extract", "path": "b.tar.gz", "dest": "unpacked"}))
            self.assertTrue(os.path.exists(os.path.join(self.tmp.name, "unpacked", "out", "d.txt")))

            # 4. data_query, http_request SSRF block, bg_process, system_info, ask_user
            dq = h.call("data_query", {"path": "rows.jsonl", "filter": "bob", "select": ["name"]})
            self.assertIn("bob", dq)
            self.assertNotIn("alice", dq)
            ssrf = h.call("http_request", {"url": "http://127.0.0.1:8080/health"})
            self.assertIn("blocked", ssrf.lower())
            self.assertIn("started job=tpy", h.call("bg_process", {"action": "start", "job_id": "tpy", "command": "echo bg_py_ok"}))
            bw = h.call("bg_process", {"action": "wait", "job_id": "tpy", "timeout": 5})
            self.assertIn("bg_py_ok", bw)
            si = h.call("system_info", {"section": "all"})
            self.assertIn("cpu_threads=", si)
            self.assertIn("Autonomous non-interactive session", h.call("ask_user", {"question": "Proceed?", "default": "yes"}))

            # 5. PL2 top-header evidence_field_gaps + false `no-exec-tool` rejection
            pl2_long = "PL2 result agent>lead re=99\nhead: n/a\nev: verify read_file app.py => 1 line ok\n"
            pl2_long += "".join(f"| row {i} | ok |\n" for i in range(35))
            self.assertEqual(harness.evidence_field_gaps(pl2_long), [])
            gaps = harness.quality_gaps(h, mode="strict", draft="PL2 result agent>lead re=1\nstate:BLK cause:no-exec-tool\nhead: n/a")
            self.assertTrue(any("false 'no-exec-tool' claim" in g for g in gaps), gaps)
        finally:
            h.close()

    def test_no_llamacpp_dependency_ties(self):
        self.assertFalse(os.path.exists(os.path.join(PKG_DIR, "examples", "start-llama-server.ps1")))
        self.assertFalse(os.path.exists(os.path.join(PKG_DIR, "examples", "start-llama-server.sh")))
        self.assertTrue(os.path.isfile(os.path.join(PKG_DIR, "examples", "start-ferrum-server.ps1")))
        self.assertTrue(os.path.isfile(os.path.join(PKG_DIR, "examples", "start-ferrum-server.sh")))
        self.assertNotIn("llama.cpp", harness._BACKEND_REGISTRY)
        self.assertEqual(harness.default_config()["backend"]["provider"], "ferrum")
        self.assertFalse(hasattr(harness, "LlamaCppBackend"))
        self.assertFalse(hasattr(harness, "find_llama_server_binary"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
