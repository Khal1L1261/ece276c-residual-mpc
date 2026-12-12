"""Nominal MPC baseline: nominal vs perturbed plants, circle + figure-8.

Usage:  python scripts/run_baseline.py [--T 8] [--seeds 3] [--out results/baseline]
"""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from rmpc.dynamics import NominalDynamics
from rmpc.reference import make_reference
from rmpc.sim import Perturbation
from rmpc.runner import run_episode, metrics
from rmpc.mpc import MPCConfig

SCENARIOS = [
    Perturbation.make("nominal"),
    Perturbation.make("mass x1.3", mass_scale=1.3),
    Perturbation.make("mass x1.6", mass_scale=1.6),
    Perturbation.make("damping 2.0", damping=2.0),
    Perturbation.make("coulomb 1.5", coulomb=[1.5, 1.5, 1.5, 1.5, 0.5, 0.5, 0.5]),
    Perturbation.make("combined", mass_scale=1.3, damping=1.0,
                      coulomb=[1.0, 1.0, 1.0, 1.0, 0.3, 0.3, 0.3]),
]
COLORS = ["#2a6fdb", "#e8833a", "#c0392b", "#27ae60", "#8e44ad", "#555555"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--T", type=float, default=8.0)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--x0_noise", type=float, default=0.02)
    ap.add_argument("--H", type=int, default=15)
    ap.add_argument("--out", default="results/baseline")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    cfg = MPCConfig(H=a.H)
    f0 = NominalDynamics(dt=0.01)
    rows, logs = [], {}
    for path in ["circle", "figure8"]:
        ref = make_reference(path, T=a.T)
        print(f"[{path}] IK max err {1e3*ref['ik_max_err']:.2f} mm")
        for pert in SCENARIOS:
            for seed in range(a.seeds):
                t0 = time.time()
                log = run_episode(f0, ref, pert, cfg, x0_noise=a.x0_noise if seed else 0.0, seed=seed)
                m = metrics(log, ref)
                m.update(path=path, scenario=pert.name, seed=seed)
                rows.append(m)
                if seed == 0:
                    logs[(path, pert.name)] = log
                print(f"  {pert.name:12s} seed {seed}: EE RMSE {m['ee_rmse_mm']:.2f} mm "
                      f"(vs FK {m['ee_rmse_vs_fk_mm']:.2f}), q RMSE {m['q_rmse_mrad']:.2f} mrad, "
                      f"solve {m['solve_ms']:.1f} ms, fails {m['n_fail']}  [{time.time()-t0:.0f}s]")
        logs[(path, "_ref")] = ref

    with open(os.path.join(a.out, "metrics.json"), "w") as f:
        json.dump([{k: (float(v) if isinstance(v, (np.floating, np.integer, float, int)) else v)
                    for k, v in r.items()} for r in rows], f, indent=1)
    summary = summarize(rows)
    with open(os.path.join(a.out, "summary.md"), "w") as f:
        f.write(summary)
    print(summary)
    plot(logs, a.out)


def summarize(rows):
    keys = ["ee_rmse_mm", "ee_rmse_vs_fk_mm", "ee_max_mm", "q_rmse_mrad", "pred_rmse_qd",
            "tau_mean", "tau_peak", "dtau_mean", "solve_ms"]
    hdr = ["path", "scenario"] + keys
    out = "| " + " | ".join(hdr) + " |\n|" + "---|" * len(hdr) + "\n"
    seen = []
    for r in rows:
        if (r["path"], r["scenario"]) in seen:
            continue
        seen.append((r["path"], r["scenario"]))
        g = [x for x in rows if x["path"] == r["path"] and x["scenario"] == r["scenario"]]
        cells = [r["path"], r["scenario"]]
        for k in keys:
            v = np.array([x[k] for x in g])
            cells.append(f"{v.mean():.3g} ± {v.std():.2g}" if len(v) > 1 else f"{v.mean():.3g}")
        out += "| " + " | ".join(cells) + " |\n"
    return out


def plot(logs, out):
    names = [s.name for s in SCENARIOS]
    for path in ["circle", "figure8"]:
        ref = logs[(path, "_ref")]
        fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
        ax[0].plot(ref["ee_ref"][:, 1], ref["ee_ref"][:, 2], "k--", lw=2, label="reference")
        for n, c in zip(names, COLORS):
            L = logs[(path, n)]; nn = len(L["ee"])
            ax[0].plot(L["ee"][:, 1], L["ee"][:, 2], color=c, lw=1, label=n)
            e = 1e3 * np.linalg.norm(L["ee"] - ref["ee_ref"][:nn], axis=1)
            ax[1].plot(L["t"], e, color=c, lw=1.2, label=n)
            eq = 1e3 * np.linalg.norm(L["x"][:, :7] - ref["q_ref"][:nn], axis=1)
            ax[2].plot(L["t"], eq, color=c, lw=1.2, label=n)
        ax[0].set(xlabel="y [m]", ylabel="z [m]", title=f"{path}: EE path (y-z plane)"); ax[0].axis("equal")
        ax[1].set(xlabel="t [s]", ylabel="EE position error [mm]", title="EE tracking error")
        ax[2].set(xlabel="t [s]", ylabel="||q - q_ref|| [mrad]", title="Joint tracking error")
        for x in ax: x.grid(alpha=0.3)
        ax[1].legend(fontsize=8)
        fig.tight_layout(); fig.savefig(os.path.join(out, f"tracking_{path}.png"), dpi=130); plt.close(fig)

        fig, ax = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
        for n, c in zip(["nominal", "combined"], ["#2a6fdb", "#555555"]):
            L = logs[(path, n)]
            ax[0].plot(L["t"], L["tau"][:, 1], color=c, label=f"{n}: tau_2")
            ax[0].plot(L["t"], L["tau"][:, 3], color=c, ls=":", label=f"{n}: tau_4")
            ax[1].plot(L["t"][:len(L['pred_err'])], np.linalg.norm(L["pred_err"][:, 7:], axis=1),
                       color=c, label=n)
        ax[0].set(ylabel="torque [Nm]", title=f"{path}: commanded torques"); ax[0].legend(fontsize=8)
        ax[1].set(xlabel="t [s]", ylabel="||qd_sim - qd_pred|| [rad/s]",
                  title="One-step velocity prediction error of f0 (what the residual should learn)")
        ax[1].legend(fontsize=8)
        for x in ax: x.grid(alpha=0.3)
        fig.tight_layout(); fig.savefig(os.path.join(out, f"torque_prederr_{path}.png"), dpi=130); plt.close(fig)


if __name__ == "__main__":
    main()
