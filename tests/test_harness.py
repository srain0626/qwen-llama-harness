import ast
import base64
from http.server import BaseHTTPRequestHandler, HTTPServer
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

PKG_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PKG_DIR)
import harness  # noqa: E402


class MockLlamaServer:
    """Tiny OpenAI-compatible + llama.cpp /health /props mock server."""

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
            os.path.join(PKG_DIR, "examples", "echo_mcp_server.py"),
        ]
        for path in targets:
            with open(path, encoding="utf-8") as f:
                tree = ast.parse(f.read(), filename=path)
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for a in node.names:
                        mod = a.name.split(".")[0]
                        self.assertIn(mod, sys.stdlib_module_names, f"{path}: {mod}")
                elif isinstance(node, ast.ImportFrom) and node.module:
                    mod = node.module.split(".")[0]
                    self.assertIn(mod, sys.stdlib_module_names, f"{path}: {mod}")

    def test_no_private_data_leak_in_distribution(self):
        forbidden = (
            r"srain0626",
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
            dns[:] = [d for d in dns if d not in ("__pycache__", ".git", "dist", "build")]
            for fn in fns:
                fp = os.path.join(dp, fn)
                if os.path.abspath(fp) == os.path.abspath(__file__):
                    continue
                if fn.endswith((".pyc", ".zip")):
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

    def test_end_to_end_mock_llama_server(self):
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
        srv = MockLlamaServer(responses, n_ctx=32768, model="qwen3-test").start()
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
        self.assertIsNone(harness.BLOCKED_RE.search("enforce workforce rules"))
        self.assertIsNotNone(harness.BLOCKED_RE.search("git push --force origin main"))
        self.h._check_git_argv(["git", "-C", self.tmp.name, "status", "-sb"])
        self.h._check_git_argv(["git", "--no-pager", "merge-base", "HEAD", "HEAD"])
        with self.assertRaises(ValueError):
            harness._split_shell_segments("echo $(whoami)")
        with self.assertRaises(ValueError):
            self.h.run_command(["echo ok; curl http://example.com"], shell="bash" if os.name != "nt" else "powershell")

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
            self.assertEqual(card["name"], "qwen-llama-harness")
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
        self.assertIn("3.3.0", ver.stdout)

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


if __name__ == "__main__":
    unittest.main(verbosity=2)
