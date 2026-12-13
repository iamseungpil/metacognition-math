"""a256 (12-06): average actor weights of several kept checkpoints (cheap check, no training). Usage: a256_avg.py OUT_NAME IN_NAME [IN_NAME ...]
Writes keep_hedge/<OUT_NAME>/actor/ (other files of the first input are symlinked) + .kept. Float tensors = mean, others = first input."""
import os, sys, torch
K = "/hdd_data/seungpil/scratch/checkpoints/keep_hedge"; F = "model_world_size_1_rank_0.pt"
out, ins = sys.argv[1], sys.argv[2:]
acc = None
for n in ins:
    sd = torch.load(f"{K}/{n}/actor/{F}", map_location="cpu", weights_only=False)
    if acc is None: acc = {k: (v.double() if torch.is_floating_point(v) else v) for k, v in sd.items()}; dt = {k: v.dtype for k, v in sd.items()}
    else:
        assert sd.keys() == acc.keys()
        for k, v in sd.items():
            if torch.is_floating_point(v): acc[k] += v.double()
    del sd
res = {k: ((v / len(ins)).to(dt[k]) if torch.is_floating_point(v) else v) for k, v in acc.items()}
od = f"{K}/{out}/actor"; os.makedirs(od, exist_ok=True)
torch.save(res, f"{od}/{F}")
for f in os.listdir(f"{K}/{ins[0]}/actor"):
    if f != F and not os.path.exists(f"{od}/{f}"): os.symlink(f"{K}/{ins[0]}/actor/{f}", f"{od}/{f}")
open(f"{K}/{out}/.kept", "w").write("avg of " + " ".join(ins) + "\n"); print("wrote", od, os.path.getsize(f"{od}/{F}"))
