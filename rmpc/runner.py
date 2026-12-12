"""Closed-loop episode runner + metrics."""
import numpy as np
from . import panda as P
from .sim import PandaSim, Perturbation
from .mpc import MPC, MPCConfig


def run_episode(model, ref, pert: Perturbation, cfg: MPCConfig = MPCConfig(),
                dt_sim=0.001, x0_noise=0.0, seed=0, log_pred=True):
    dt = ref["t"][1] - ref["t"][0]
    H = cfg.H
    sim = PandaSim(pert, dt_ctrl=dt, dt_sim=dt_sim)
    rng = np.random.default_rng(seed)
    q0 = ref["q_ref"][0] + x0_noise * rng.standard_normal(7)
    x = sim.reset(q0)
    mpc = MPC(model, cfg)
    if hasattr(getattr(model, "d", None), "reset"):
        model.d.reset()
    N = len(ref["t"]) - H - 1
    pad = lambda a, k: a[k:k + H + 1]
    log = {k: [] for k in ["x", "tau", "ee", "solve_time", "pred_err", "status"]}
    for k in range(N):
        tau, info = mpc.solve(x, pad(ref["q_ref"], k), pad(ref["qd_ref"], k), pad(ref["qdd_ref"], k))
        x_pred = model.step(x, tau) if log_pred else None
        log["x"].append(x); log["tau"].append(tau); log["ee"].append(sim.ee_pos())
        log["solve_time"].append(info["solve_time"]); log["status"].append(info["status"])
        x_prev = x
        x = sim.step(tau)
        d = getattr(model, "d", None)
        if hasattr(d, "observe"):
            d.observe(x_prev, tau, x, model.f0)
        if log_pred:
            log["pred_err"].append(x - x_pred)
        if not np.all(np.isfinite(x)):
            break
    sim.close()
    out = {k: np.array(v) for k, v in log.items()}
    out["t"] = ref["t"][:len(out["x"])]
    return out


def metrics(log, ref):
    n = len(log["x"])
    q, qd = log["x"][:, :7], log["x"][:, 7:]
    e_ee = np.linalg.norm(log["ee"] - ref["ee_ref"][:n], axis=1)
    e_fk = np.linalg.norm(log["ee"] - ref["ee_fk"][:n], axis=1)
    e_q = q - ref["q_ref"][:n]
    tau = log["tau"]
    return dict(
        ee_rmse_mm=1e3 * np.sqrt(np.mean(e_ee ** 2)),
        ee_max_mm=1e3 * e_ee.max(),
        ee_rmse_vs_fk_mm=1e3 * np.sqrt(np.mean(e_fk ** 2)),
        q_rmse_mrad=1e3 * np.sqrt(np.mean(e_q ** 2)),
        qd_rmse=np.sqrt(np.mean((qd - ref["qd_ref"][:n]) ** 2)),
        tau_mean=np.mean(np.abs(tau)),
        tau_peak=np.abs(tau).max(),
        dtau_mean=np.mean(np.abs(np.diff(tau, axis=0))),
        pred_rmse_q=np.sqrt(np.mean(log["pred_err"][:, :7] ** 2)) if len(log["pred_err"]) else np.nan,
        pred_rmse_qd=np.sqrt(np.mean(log["pred_err"][:, 7:] ** 2)) if len(log["pred_err"]) else np.nan,
        solve_ms=1e3 * np.mean(log["solve_time"]),
        n_fail=int(sum("solved" not in s for s in log["status"])),
        steps=n,
    )
