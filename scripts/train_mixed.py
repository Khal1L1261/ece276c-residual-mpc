"""Stage 3: domain-randomised training (mass 0.9-1.7, damping 0-3, Coulomb 0-2 per episode).

Trains 'mixed' (x, tau) and 'mixed_ctx' (x, tau, context) models on the same data.
"""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from rmpc.dynamics import NominalDynamics
from rmpc.data import collect_mixed
from rmpc.reference import make_reference
from rmpc.residual import train_residual, save

ap = argparse.ArgumentParser()
ap.add_argument("--episodes", type=int, default=200)
ap.add_argument("--epochs", type=int, default=100)
ap.add_argument("--out", default="results/residual")
a = ap.parse_args()
os.makedirs(os.path.join(a.out, "models"), exist_ok=True)
f0 = NominalDynamics()
bank = np.vstack([make_reference(p, T=8)["q_ref"][::50] for p in ["circle", "figure8"]])
t0 = time.time()
data = collect_mixed(f0, a.episodes, 8.0, np.random.default_rng(123), bank)
np.savez_compressed(os.path.join(a.out, "data_mixed.npz"), **data)
print(f"{len(data['x'])} transitions in {time.time()-t0:.0f}s")
rep = {}
for name, ctx in [("mixed", False), ("mixed_ctx", True)]:
    t0 = time.time()
    net, stats, info = train_residual(data, epochs=a.epochs, use_ctx=ctx)
    save(os.path.join(a.out, "models", f"{name}.pt"), net, stats)
    rep[name] = dict(split=info["split"], val_rmse_qd_f0=float(np.sqrt(np.mean(info["val_rmse_f0"][7:] ** 2))),
                     val_rmse_qd_aug=float(np.sqrt(np.mean(info["val_rmse_aug"][7:] ** 2))),
                     train_s=time.time() - t0)
    print(name, rep[name])
path = os.path.join(a.out, "train_report.json")
old = json.load(open(path)) if os.path.exists(path) else {}
old.update(rep)
with open(path, "w") as f:
    json.dump(old, f, indent=1)
