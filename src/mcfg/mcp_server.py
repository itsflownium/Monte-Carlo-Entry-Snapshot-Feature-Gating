"""Minimal MCP server (JSON-RPC 2.0 over stdio, newline-delimited) exposing MCFG setup tools to agents.

Tools: doctor, inspect, calibrate, serve, status, telemetry. Each tool runs the ``mcfg`` CLI with
``--json --yes`` in a subprocess and returns its JSON. Guardrails are the CLI's: downloads need
``allow_download: true``; ``serve`` binds 127.0.0.1 unless ``host`` is given.
"""
from __future__ import annotations

import json
import subprocess
import sys
import urllib.request
from typing import Any, Dict

PROTOCOL = "2024-11-05"

TOOLS = [
    {"name": "doctor", "description": "Check GPU, CUDA, PyTorch, transformers, disk and Hugging Face login.",
     "inputSchema": {"type": "object", "properties": {}}},
    {"name": "inspect", "description": "Load a looped model, detect its layout and verify the wrapper reproduces its forward pass.",
     "inputSchema": {"type": "object", "properties": {"model": {"type": "string"}, "allow_download": {"type": "boolean"}},
                     "required": ["model"]}},
    {"name": "calibrate", "description": "Calibrate gate thresholds + auto mode for a model (minutes of GPU time).",
     "inputSchema": {"type": "object", "properties": {"model": {"type": "string"}, "out": {"type": "string"},
                                                      "allow_download": {"type": "boolean"}}, "required": ["model"]}},
    {"name": "serve", "description": "Start the OpenAI-compatible server in the background (127.0.0.1 unless host is given).",
     "inputSchema": {"type": "object", "properties": {"model": {"type": "string"}, "config": {"type": "string"},
                                                      "host": {"type": "string"}, "port": {"type": "integer"}}}},
    {"name": "status", "description": "Query a running MCFG server's /mcfg/status (requests, tokens, avg passes, config).",
     "inputSchema": {"type": "object", "properties": {"url": {"type": "string"}}}},
    {"name": "telemetry", "description": "Run one short generation through a running server and return its MCFG usage block.",
     "inputSchema": {"type": "object", "properties": {"url": {"type": "string"}, "prompt": {"type": "string"}},
                     "required": ["prompt"]}},
]


def _cli(*args) -> Dict[str, Any]:
    p = subprocess.run([sys.executable, "-m", "mcfg.cli", *args, "--json", "--yes"], capture_output=True, text=True)
    lines = [l for l in p.stdout.splitlines() if l.strip().startswith("{")]
    if lines:
        return json.loads(lines[-1])
    return {"ok": False, "error": "CLI_FAILED", "detail": (p.stderr or p.stdout)[-2000:]}


def call_tool(name: str, a: Dict[str, Any]) -> Dict[str, Any]:
    dl = ["--allow-download"] if a.get("allow_download") else []
    if name == "doctor":
        return _cli("doctor")
    if name == "inspect":
        return _cli("inspect", a["model"], *dl)
    if name == "calibrate":
        return _cli("calibrate", a["model"], *dl, *(["--out", a["out"]] if a.get("out") else []))
    if name == "serve":
        args = [sys.executable, "-m", "mcfg.cli", "serve", "--yes"]
        if a.get("config"):
            args += ["--config", a["config"]]
        if a.get("model"):
            args.insert(4, a["model"])
        if a.get("host"):
            args += ["--host", a["host"]]
        port = int(a.get("port") or 8000)
        args += ["--port", str(port)]
        proc = subprocess.Popen(args, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
        host = a.get("host") or "127.0.0.1"
        return {"ok": True, "pid": proc.pid, "url": f"http://{host}:{port}/v1",
                "note": "loading takes a while; poll the status tool until it responds"}
    base = (a.get("url") or "http://127.0.0.1:8000").rstrip("/").removesuffix("/v1")
    if name == "status":
        with urllib.request.urlopen(base + "/mcfg/status", timeout=10) as r:
            return {"ok": True, **json.loads(r.read())}
    if name == "telemetry":
        body = json.dumps({"prompt": a["prompt"], "max_tokens": 32}).encode()
        req = urllib.request.Request(base + "/v1/completions", body, {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=600) as r:
            res = json.loads(r.read())
        return {"ok": True, "text": res["choices"][0]["text"], "mcfg": res["usage"]["mcfg"]}
    return {"ok": False, "error": "UNKNOWN_TOOL", "detail": name}


def handle(msg: Dict[str, Any]):
    mid, method = msg.get("id"), msg.get("method")
    if method == "initialize":
        res = {"protocolVersion": PROTOCOL, "capabilities": {"tools": {}},
               "serverInfo": {"name": "mcfg", "version": "0.1.0"}}
    elif method == "tools/list":
        res = {"tools": TOOLS}
    elif method == "tools/call":
        p = msg.get("params") or {}
        try:
            out = call_tool(p.get("name"), p.get("arguments") or {})
            res = {"content": [{"type": "text", "text": json.dumps(out)}], "isError": not out.get("ok", False)}
        except Exception as e:
            res = {"content": [{"type": "text", "text": json.dumps({"ok": False, "error": type(e).__name__, "detail": str(e)})}],
                   "isError": True}
    elif method in ("notifications/initialized", "initialized") or mid is None:
        return None
    elif method == "ping":
        res = {}
    else:
        return {"jsonrpc": "2.0", "id": mid, "error": {"code": -32601, "message": f"unknown method {method}"}}
    return {"jsonrpc": "2.0", "id": mid, "result": res}


def run_stdio():
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            continue
        resp = handle(msg)
        if resp is not None:
            sys.stdout.write(json.dumps(resp) + "\n")
            sys.stdout.flush()
