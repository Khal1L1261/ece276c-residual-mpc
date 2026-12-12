"""Stage 2a: collect transitions on each training plant and fit one residual MLP per plant.

Usage: python scripts/train_residuals.py [--episodes 80] [--T 8] [--out results/residual]
"""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from rmpc.dynamics import NominalDynamics
from rmpc.data import collect
from rmpc.sim import Perturbation
from rmpc.reference import make_reference
from rmpc.residual import train_residual, save

TRAIN = {
    "nominal": Perturbation.make("nominal"),
    "mass1.3": Perturbation.make("mass x1.3", mass_scale=1.3),
    "damping2.0": Perturbation.make("damping 2.0", damping=2.0),
    "coulomb1.5": Perturbation.make("coulomb 1.5", coulomb=[1.5] * 4 + [0.5] * 3),
    "combined": Perturbation.make("combined", mass_scale=1.3, damping=1.0, coulomb=[1.0] * 4 + [0.3] * 3),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=80)
    ap.add_argument("--T", type=float, default=8.0)
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--out", default="results/residual")
    ap.add_argument("--only", nargs="*", default=None)
    a = ap.parse_args()
    os.makedirs(os.path.join(a.out, "models"), exist_ok=True)
    f0 = NominalDynamics()
    # Exploration centred on poses from the task workspace (the test trajectories
    # themselves are never executed during data collection).
    bank = np.vstack([make_reference(p, T=8)["q_ref"][::50] for p in ["circle", "figure8"]])
    report = {}
    for name, pert in TRAIN.items():
        if a.only and name not in a.only:
            continue
        t0 = time.time()
        data = collect(f0, pert, a.episodes, a.T, np.random.default_rng(hash(name) % 2**31), bank)
        np.savez_compressed(os.path.join(a.out, f"data_{name}.npz"), **data)
        tc = time.time() - t0
        print(f"[{name}] {len(data['x'])} transitions in {tc:.0f}s; training...")
        net, stats, info = train_residual(data, epochs=a.epochs)
        save(os.path.join(a.out, "models", f"{name}.pt"), net, stats)
        r = dict(n=len(data["x"]), collect_s=tc, train_s=time.time() - t0 - tc,
                 val_rmse_qd_f0=float(np.sqrt(np.mean(info["val_rmse_f0"][7:] ** 2))),
                 val_rmse_qd_aug=float(np.sqrt(np.mean(info["val_rmse_aug"][7:] ** 2))),
                 val_rmse_q_f0=float(np.sqrt(np.mean(info["val_rmse_f0"][:7] ** 2))),
                 val_rmse_q_aug=float(np.sqrt(np.mean(info["val_rmse_aug"][:7] ** 2))))
        report[name] = r
        print(f"   one-step val RMSE qd: f0 {r['val_rmse_qd_f0']:.4g} -> f0+d {r['val_rmse_qd_aug']:.4g} rad/s "
              f"({r['train_s']:.0f}s train)")
    path = os.path.join(a.out, "train_report.json")
    old = json.load(open(path)) if os.path.exists(path) else {}
    old.update(report); json.dump(old, open(path, "w"), indent=1)


if __name__ == "__main__":
    main()
