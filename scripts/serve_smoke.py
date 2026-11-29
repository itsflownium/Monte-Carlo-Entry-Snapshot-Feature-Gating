"""Phase 2 end-to-end check: start `mcfg serve` on a real model, call it like any OpenAI client, record results."""
import json, subprocess, sys, time, urllib.request
model, port, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
proc = subprocess.Popen([sys.executable, "-m", "mcfg.cli", "serve", model, "--port", str(port), "--yes"],
                        stdout=open(out + ".log", "w"), stderr=subprocess.STDOUT)
base = f"http://127.0.0.1:{port}"
res = {"model": model, "ok": False}
try:
    for _ in range(300):
        try:
            urllib.request.urlopen(base + "/health", timeout=2); break
        except Exception:
            time.sleep(2)
    def post(path, body):
        req = urllib.request.Request(base + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=600) as r:
            return r.read().decode()
    t = time.time()
    c = json.loads(post("/v1/completions", {"prompt": "The capital of France is", "max_tokens": 24}))
    res["completion"] = {"text": c["choices"][0]["text"], "usage": c["usage"], "s": round(time.time() - t, 2)}
    ch = json.loads(post("/v1/chat/completions", {"messages": [{"role": "user", "content": "Name three primary colors."}],
                                                  "max_tokens": 32, "mcfg_mode": "auto"}))
    res["chat"] = {"text": ch["choices"][0]["message"]["content"], "usage": ch["usage"]}
    stream = post("/v1/completions", {"prompt": "Once upon a time", "max_tokens": 16, "stream": True})
    chunks = [l[6:] for l in stream.splitlines() if l.startswith("data: ")]
    res["stream"] = {"chunks": len(chunks), "done": chunks[-1] == "[DONE]",
                     "text": "".join(json.loads(c)["choices"][0].get("text", "") for c in chunks[:-1])}
    res["models"] = json.loads(urllib.request.urlopen(base + "/v1/models").read())
    res["status"] = json.loads(urllib.request.urlopen(base + "/mcfg/status").read())
    res["ok"] = bool(res["completion"]["text"]) and res["stream"]["done"]
except Exception as e:
    res["error"] = f"{type(e).__name__}: {e}"
finally:
    proc.terminate()
    try:
        proc.wait(30)
    except Exception:
        proc.kill()
json.dump(res, open(out, "w"), indent=1, default=str)
print(json.dumps({k: res.get(k) for k in ("ok", "error")}), res.get("completion", {}).get("text"))
