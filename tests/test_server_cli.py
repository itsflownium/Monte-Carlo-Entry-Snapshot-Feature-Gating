"""OpenAI-compatible server, CLI (--json / guardrails / error codes) and MCP server, on the toy model."""
import json
import subprocess
import sys

import pytest
import torch

from mcfg.adapters.toy import ToyAdapter, make_toy
from mcfg.calibration import Calibrator
from mcfg.config import GateConfig
from mcfg.wrapper import MCFGGenerator

DEV = "cuda" if torch.cuda.is_available() else "cpu"


class CharTok:
    """Tiny byte tokenizer standing in for a HF tokenizer."""
    eos_token_id = None
    pad_token_id = 0
    chat_template = None
    vocab_size = 512

    def __call__(self, text, add_special_tokens=True, return_tensors=None):
        ids = [1 + (b % 255) for b in text.encode()]
        class R: pass
        r = R(); r.input_ids = ids if return_tensors is None else torch.tensor([ids])
        return r

    def decode(self, ids, skip_special_tokens=True):
        return "".join(chr(97 + (int(i) % 26)) for i in ids)


@pytest.fixture(scope="module")
def client():
    from fastapi.testclient import TestClient
    from mcfg.server import MCFGServerState, build_app
    model = make_toy("toy-tiny", device=DEV)
    ad = ToyAdapter(model)
    g = torch.Generator().manual_seed(0)
    cal = Calibrator(ad, GateConfig(max_passes=4, min_passes=1, sample_frac=0.25)).run(
        [torch.randint(0, 512, (1, 48), generator=g).to(DEV) for _ in range(6)])
    gen = MCFGGenerator(ad, GateConfig(max_passes=4, min_passes=1), cal)
    state = MCFGServerState(gen, CharTok(), "toy", automode=None)
    return TestClient(build_app(state))


def test_models_and_health(client):
    assert client.get("/health").json()["ok"]
    assert client.get("/v1/models").json()["data"][0]["id"] == "toy"


def test_completion(client):
    r = client.post("/v1/completions", json={"prompt": "hello world", "max_tokens": 8}).json()
    assert r["object"] == "text_completion"
    assert len(r["choices"][0]["text"]) == 8
    u = r["usage"]
    assert u["completion_tokens"] == 8 and 1.0 <= u["mcfg"]["avg_passes"] <= 4.0


def test_chat_and_mcfg_fields(client):
    r = client.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "hi"}], "max_tokens": 6,
                                                  "mcfg_mode": "off"}).json()
    assert r["choices"][0]["message"]["role"] == "assistant"
    assert r["usage"]["mcfg"]["mode"] == "off" and r["usage"]["mcfg"]["avg_passes"] == 4.0
    r = client.post("/v1/completions", json={"prompt": "abc", "max_tokens": 6, "max_passes": 2, "min_passes": 1}).json()
    assert r["usage"]["mcfg"]["avg_passes"] <= 2.0


def test_streaming(client):
    with client.stream("POST", "/v1/completions", json={"prompt": "stream me", "max_tokens": 5, "stream": True}) as r:
        lines = [l for l in r.iter_lines() if l.startswith("data: ")]
    assert lines[-1] == "data: [DONE]"
    chunks = [json.loads(l[6:]) for l in lines[:-1]]
    assert "".join(c["choices"][0]["text"] for c in chunks) and "usage" in chunks[-1]
    with client.stream("POST", "/v1/chat/completions", json={"messages": [{"role": "user", "content": "x"}],
                                                             "max_tokens": 4, "stream": True}) as r:
        lines = [l for l in r.iter_lines() if l.startswith("data: ")]
    assert lines[-1] == "data: [DONE]" and json.loads(lines[0][6:])["object"] == "chat.completion.chunk"


def test_chat_template_token_ids(client, monkeypatch):
    def apply_chat_template(self, messages, *, add_generation_prompt, tokenize, return_dict=True):
        ids = self(messages[0]["content"]).input_ids
        return {"input_ids": ids} if return_dict else ids

    monkeypatch.setattr(CharTok, "chat_template", "template")
    monkeypatch.setattr(CharTok, "apply_chat_template", apply_chat_template, raising=False)
    response = client.post("/v1/chat/completions", json={
        "messages": [{"role": "user", "content": "hi"}], "max_tokens": 2,
    })
    assert response.status_code == 200
    assert response.json()["usage"]["prompt_tokens"] == 2


def test_status(client):
    s = client.get("/mcfg/status").json()
    assert s["requests"] >= 1 and "config" in s


# ------------------------------------------------------------------------------------------- CLI
def _cli(*args):
    p = subprocess.run([sys.executable, "-m", "mcfg.cli", *args], capture_output=True, text=True, timeout=600)
    return p.returncode, p.stdout, p.stderr


def test_doctor_json_schema():
    code, out, _ = _cli("doctor", "--json")
    d = json.loads(out.strip().splitlines()[-1])
    assert "ok" in d and isinstance(d["checks"], list)
    assert {"check", "ok", "detail"} <= set(d["checks"][0])


def test_guardrail_no_download_without_flag():
    code, out, _ = _cli("inspect", "some-org/definitely-not-a-cached-model-xyz", "--json", "--yes")
    d = json.loads(out.strip().splitlines()[-1])
    assert code == 2 and d["error"] == "GUARDRAIL" and "--allow-download" in d["hint"]


def test_yes_never_prompts():
    p = subprocess.run([sys.executable, "-m", "mcfg.cli", "init", "some-org/not-cached-xyz", "--yes", "--json"],
                       input="", capture_output=True, text=True, timeout=600)
    d = json.loads(p.stdout.strip().splitlines()[-1])
    assert d["ok"] is False and d["error"] in ("GUARDRAIL", "NO_GPU")


def test_serve_defaults_to_localhost():
    from mcfg.cli import build_parser
    a = build_parser().parse_args(["serve", "x"])
    assert a.host is None  # resolves to 127.0.0.1 unless given explicitly


def test_mcp_protocol():
    from mcfg.mcp_server import handle
    init = handle({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
    assert init["result"]["serverInfo"]["name"] == "mcfg"
    tools = handle({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})["result"]["tools"]
    assert {t["name"] for t in tools} == {"doctor", "inspect", "calibrate", "serve", "status", "telemetry"}
    res = handle({"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "doctor", "arguments": {}}})
    payload = json.loads(res["result"]["content"][0]["text"])
    assert "checks" in payload
    assert handle({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None


def test_agents_md_shipped_in_package():
    import os
    import mcfg
    pkg = os.path.join(os.path.dirname(mcfg.__file__), "AGENTS.md")
    root = os.path.join(os.path.dirname(mcfg.__file__), "..", "..", "AGENTS.md")
    assert open(pkg).read() == open(root).read()
