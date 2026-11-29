import sys, time, torch
from torch.profiler import profile, ProfilerActivity
from mcfg.loading import load_model, model_type_of
from mcfg.spec import resolve_adapter
from mcfg.config import GateConfig
from mcfg.wrapper import MCFGGenerator
name, passes = sys.argv[1], int(sys.argv[2])
m, tok = load_model(name)
ad = resolve_adapter(m)
ids = tok("The history of the Roman Empire is", return_tensors="pt").input_ids.cuda()
gen = MCFGGenerator(ad, GateConfig(mode="off", max_passes=passes))
gen.generate(ids, max_new_tokens=4)
with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
    out = gen.generate(ids, max_new_tokens=9)
print("ours ms/tok", out.telemetry.summary()["decode_ms_per_step"])
print(prof.key_averages().table(sort_by="cpu_time_total", row_limit=28))
ka = prof.key_averages()
cuda_total = sum(e.self_device_time_total for e in ka) / 1000
print("total CUDA self ms over 8 steps:", round(cuda_total, 1))
