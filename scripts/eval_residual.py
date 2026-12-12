"""Stage 2b: nominal MPC vs residual MPC on seen and held-out plants (proposal Table I).

Usage: python scripts/eval_residual.py [--T 8] [--seeds 3] [--workers 4]
"""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from multiprocessing import Pool
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

C = [1.0] * 4
# (test name, plant kwargs, residual model used, held-out?)
TESTS = [
    ("nominal",          dict(),                                                         "nominal",    False),
    ("mass x1.0",        dict(),                                                         "mass1.3",    True),
    ("mass x1.15",       dict(mass_scale=1.15),                                          "mass1.3",    True),
    ("mass x1.3",        dict(mass_scale=1.3),                                           "mass1.3",    False),
    ("mass x1.45",       dict(mass_scale=1.45),                                          "mass1.3",    True),
    ("mass x1.6",        dict(mass_scale=1.6),                                           "mass1.3",    True),
    ("damping 2.0",      dict(damping=2.0),                                              "damping2.0", False),
    ("damping 3.0",      dict(damping=3.0),                                              "damping2.0", True),
    ("coulomb 1.5",      dict(coulomb=[1.5] * 4 + [0.5] * 3),                            "coulomb1.5", False),
    ("coulomb 1.0",      dict(coulomb=[1.0] * 4 + [0.33] * 3),                           "coulomb1.5", True),
    ("combined",         dict(mass_scale=1.3, damping=1.0, coulomb=[1.0] * 4 + [0.3] * 3), "combined", False),
    ("combined unseen",  dict(mass_scale=1.45, damping=1.5, coulomb=[1.3] * 4 + [0.4] * 3), "combined", True),
    # Outside the domain-randomisation range (mass 0.9-1.7, damping 0-3, Coulomb 0-2):
    ("mass x1.8",        dict(mass_scale=1.8),                                           "mass1.3",    True),
    ("extreme",          dict(mass_scale=1.8, damping=4.0, coulomb=[2.5] * 4 + [0.8] * 3), "combined", True),
]
# controller name -> (residual model: 'per-plant' uses the TESTS column, else a file; jac_mode)
CTRLS = {
    "nominal": (None, None),
    "residual": ("per-plant", "full"),          # stage 2
    "residual-affine": ("per-plant", "none"),   # stage 3: residual only in affine term
    "mixed-ctx": ("mixed_ctx", "none"),         # stage 3: domain-randomised + context
    "mixed": ("mixed", "none"),
}
PATHS = ["circle", "figure8"]
G = {}


def _init(T, model_dir):
    import torch
    torch.set_num_threads(1)
    from rmpc.dynamics import NominalDynamics
    from rmpc.reference import make_reference
    G["f0"] = NominalDynamics()
    G["refs"] = {p: make_reference(p, T=T) for p in PATHS}
    G["model_dir"] = model_dir


def _job(args):
    from rmpc.dynamics import AugmentedDynamics
    from rmpc.residual import load
    from rmpc.sim import Perturbation
    from rmpc.runner import run_episode, metrics
    test, kw, model_name, held, path, seed, ctrl, x0n = args
    ref = G["refs"][path]
    mfile, jm = CTRLS[ctrl]
    if mfile is None:
        model = G["f0"]
    else:
        mfile = model_name if mfile == "per-plant" else mfile
        model = AugmentedDynamics(G["f0"], load(os.path.join(G["model_dir"], f"{mfile}.pt")), jm)
    log = run_episode(model, ref, Perturbation.make(test, **kw), x0_noise=x0n if seed else 0.0, seed=seed)
    m = metrics(log, ref)
    m.update(test=test, model=model_name, held_out=held, path=path, seed=seed, ctrl=ctrl)
    keep = None
    if seed == 0:
        keep = dict(t=log["t"], ee=log["ee"], x=log["x"], tau=log["tau"], pred_err=log["pred_err"])
    return m, keep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--T", type=float, default=8.0)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--x0_noise", type=float, default=0.02)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--models", default="results/residual/models")
    ap.add_argument("--out", default="results/residual")
    ap.add_argument("--ctrls", nargs="*", default=["nominal", "residual"])
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    jobs = [(t, kw, mn, h, p, s, c, a.x0_noise) for (t, kw, mn, h) in TESTS for p in PATHS
            for s in range(a.seeds) for c in a.ctrls]
    G["ctrls"] = a.ctrls
    t0 = time.time(); rows, logs = [], {}
    with Pool(a.workers, initializer=_init, initargs=(a.T, a.models)) as pool:
        for i, (m, keep) in enumerate(pool.imap_unordered(_job, jobs)):
            rows.append(m)
            if keep is not None:
                logs[(m["test"], m["path"], m["ctrl"])] = keep
            print(f"[{i+1}/{len(jobs)} {time.time()-t0:.0f}s] {m['test']:16s} {m['path']:8s} s{m['seed']} "
                  f"{m['ctrl']:8s} EE {m['ee_rmse_mm']:.2f} mm  solve {m['solve_ms']:.0f} ms", flush=True)
    json.dump([{k: (float(v) if isinstance(v, (np.floating, np.integer)) else v) for k, v in r.items()}
               for r in rows], open(os.path.join(a.out, f"eval_metrics{a.tag}.json"), "w"), indent=1)
    np.save(os.path.join(a.out, f"eval_logs{a.tag}.npy"), logs, allow_pickle=True)
    s = summarize(rows, a.ctrls)
    with open(os.path.join(a.out, f"eval_summary{a.tag}.md"), "w", encoding="utf-8") as output:
        output.write(s)
    print(s)
    plots(rows, logs, a.out, a.T, a.ctrls, a.tag)


def agg(rows, test, ctrl, key, path=None):
    v = np.array([r[key] for r in rows if r["test"] == test and r["ctrl"] == ctrl
                  and (path is None or r["path"] == path)])
    return v.mean(), v.std()


def summarize(rows, ctrls):
    keys = [("ee_rmse_mm", "EE RMSE [mm]"), ("q_rmse_mrad", "q RMSE [mrad]"),
            ("pred_rmse_qd", "1-step q̇ pred RMSE"), ("tau_mean", "mean absolute torque"),
            ("dtau_mean", "mean absolute torque change"), ("solve_ms", "solve [ms]")]
    out = "Mean ± std over both paths × seeds. Controllers: " + ", ".join(ctrls) + "\n\n"
    out += "| test plant | per-plant model | held-out | " + " | ".join(f"{h} {c}" for _, h in keys for c in ctrls) + " |\n"
    out += "|---" * (3 + len(ctrls) * len(keys)) + "|\n"
    for t, _, mn, h in TESTS:
        if not any(r["test"] == t for r in rows):
            continue
        cells = [t, mn, "yes" if h else "no"]
        for k, _ in keys:
            for c in ctrls:
                m, s = agg(rows, t, c, k)
                cells.append(f"{m:.3g} ± {s:.2g}")
        out += "| " + " | ".join(cells) + " |\n"
    return out


PAL = {"nominal": "#8c8c8c", "residual": "#2a6fdb", "residual-affine": "#e8833a", "mixed-ctx": "#27ae60", "mixed": "#7851a9"}


def plots(rows, logs, out, T, ctrls, tag=""):
    # 1) bar chart: EE RMSE per test plant, nominal vs residual
    names = [t for t, *_ in TESTS if any(r["test"] == t for r in rows)]
    held = [h for t, *_, h in TESTS if t in names]
    x = np.arange(len(names)); w = 0.8 / len(ctrls)
    fig, ax = plt.subplots(figsize=(15, 4.8))
    for i, c in enumerate(ctrls):
        ms = np.array([agg(rows, n, c, "ee_rmse_mm") for n in names])
        ax.bar(x + (i - (len(ctrls) - 1) / 2) * w, ms[:, 0], w, yerr=ms[:, 1], color=PAL[c], capsize=2,
               label=f"{c} MPC")
    ax.set_xticks(x); ax.set_xticklabels([n + ("*" if h else "") for n, h in zip(names, held)],
                                         rotation=25, ha="right")
    ax.set_ylabel("EE RMSE [mm]"); ax.grid(axis="y", alpha=0.3); ax.legend()
    ax.set_title("Closed-loop tracking (* = plant not seen by the per-plant model)")
    fig.tight_layout(); fig.savefig(os.path.join(out, f"ee_rmse_bar{tag}.png"), dpi=130); plt.close(fig)

    # 2) error/prediction vs mass mismatch (mass1.3 model)
    mass = [("mass x1.0", 1.0), ("mass x1.15", 1.15), ("mass x1.3", 1.3), ("mass x1.45", 1.45), ("mass x1.6", 1.6)]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    mass = [m for m in mass + [("mass x1.8", 1.8)] if any(r["test"] == m[0] for r in rows)]
    for c in ctrls:
        col = PAL[c]
        for j, k in enumerate(["ee_rmse_mm", "pred_rmse_qd"]):
            ms = np.array([agg(rows, n, c, k) for n, _ in mass])
            ax[j].errorbar([s for _, s in mass], ms[:, 0], ms[:, 1], marker="o", color=col, label=f"{c} MPC", capsize=3)
    for j, yl in enumerate(["EE RMSE [mm]", "one-step q̇ prediction RMSE [rad/s]"]):
        ax[j].axvline(1.3, color="k", ls=":", lw=1); ax[j].set(xlabel="true mass scale (residual trained at ×1.3)", ylabel=yl)
        ax[j].grid(alpha=0.3); ax[j].legend()
    ax[1].set_yscale("log")
    fig.tight_layout(); fig.savefig(os.path.join(out, f"mass_sweep{tag}.png"), dpi=130); plt.close(fig)

    # 3) time series for combined / combined unseen, circle
    fig, ax = plt.subplots(2, 2, figsize=(13, 7), sharex=True)
    for col_i, t in enumerate(["combined", "combined unseen"]):
        for c in ctrls:
            col = PAL[c]
            L = logs.get((t, "circle", c))
            if L is None: continue
            from rmpc.reference import make_reference
            ref = make_reference("circle", T=T); n = len(L["ee"])
            ax[0, col_i].plot(L["t"], 1e3 * np.linalg.norm(L["ee"] - ref["ee_ref"][:n], axis=1), color=col, label=c)
            ax[1, col_i].plot(L["t"], L["tau"][:, 1], color=col, label=f"{c} τ2")
        ax[0, col_i].set(title=f"circle, plant: {t}", ylabel="EE error [mm]"); ax[0, col_i].legend()
        ax[1, col_i].set(xlabel="t [s]", ylabel="τ2 [Nm]"); ax[1, col_i].legend()
        for r in range(2): ax[r, col_i].grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(os.path.join(out, f"combined_timeseries{tag}.png"), dpi=130); plt.close(fig)


if __name__ == "__main__":
    main()
