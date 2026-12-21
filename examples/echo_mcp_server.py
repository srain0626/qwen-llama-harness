#!/usr/bin/env python3
"""Minimal stdlib-only stdio MCP server example (echo tool).

Test with:
  python harness.py --config examples/config.full.json --doctor
"""
import json
import sys


def respond(msg_id, result):
    sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": msg_id, "result": result}) + "\n")
    sys.stdout.flush()


def main():
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        req = json.loads(line)
        method = req.get("method")
        msg_id = req.get("id")
        if msg_id is None:
            continue  # notification
        if method == "initialize":
            respond(msg_id, {
                "protocolVersion": "2025-03-26",
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "echo-mcp", "version": "1.0.0"},
            })
        elif method == "tools/list":
            respond(msg_id, {
                "tools": [{
                    "name": "echo",
                    "description": "Echo back the provided text.",
                    "inputSchema": {
                        "type": "object",
                        "properties": {"text": {"type": "string"}},
                        "required": ["text"],
                    },
                }]
            })
        elif method == "tools/call":
            args = (req.get("params") or {}).get("arguments") or {}
            respond(msg_id, {
                "content": [{"type": "text", "text": f"echo: {args.get('text', '')}"}],
                "isError": False,
            })
        else:
            sys.stdout.write(json.dumps({
                "jsonrpc": "2.0", "id": msg_id,
                "error": {"code": -32601, "message": f"unknown method: {method}"},
            }) + "\n")
            sys.stdout.flush()


if __name__ == "__main__":
    main()
