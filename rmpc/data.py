"""Transition data collection (proposal Sec. V-A, eq. 3).

Exploration policy: nominal computed-torque tracking of random smooth joint-space
references (sum of sinusoids around random poses in the task workspace) plus
Gaussian torque noise. Collects (x_k, tau_k, x_{k+1}) on a perturbed plant and the
residual target Delta x_k = x_{k+1} - f0(x_k, tau_k).
"""
import numpy as np
from . import panda as P
from .sim import PandaSim


def random_joint_reference(rng, q_center, T, dt, amp=(0.05, 0.35), freq=(0.1, 0.6), n_sin=3):
    t = np.arange(0, T, dt)
    q = np.tile(q_center, (len(t), 1)).astype(float)
    for _ in range(n_sin):
        A = rng.uniform(*amp, 7) * rng.choice([-1, 1], 7) / n_sin * 2
        w = 2 * np.pi * rng.uniform(*freq, 7)
        ph = rng.uniform(0, 2 * np.pi, 7)
        q += A * (np.sin(w * t[:, None] + ph) - np.sin(ph))   # starts at q_center
    q = np.clip(q, P.Q_MIN + 0.1, P.Q_MAX - 0.1)
    qd = np.gradient(q, dt, axis=0); qdd = np.gradient(qd, dt, axis=0)
    return q, qd, qdd


def collect(f0, pert, n_episodes, T, rng, pose_bank, dt=0.01, tau_noise=1.5,
            kp=100.0, kd=20.0):
    X, U, Xn = [], [], []
    noise_scale = np.r_[np.full(4, 1.0), np.full(3, 0.25)] * tau_noise
    for ep in range(n_episodes):
        qc = pose_bank[rng.integers(len(pose_bank))] + rng.normal(0, 0.15, 7)
        qc = np.clip(qc, P.Q_MIN + 0.2, P.Q_MAX - 0.2)
        qr, qdr, qddr = random_joint_reference(rng, qc, T, dt)
        sim = PandaSim(pert, dt_ctrl=dt)
        x = sim.reset(qr[0])
        for k in range(len(qr) - 1):
            q, qd = x[:7], x[7:]
            a = qddr[k] + kp * (qr[k] - q) + kd * (qdr[k] - qd)
            tau = f0.mass_matrix(q) @ a + f0.bias(q, qd) + noise_scale * rng.standard_normal(7)
            tau = np.clip(tau, -P.TAU_MAX, P.TAU_MAX)
            xn = sim.step(tau)
            X.append(x); U.append(tau); Xn.append(xn)
            x = xn
        sim.close()
    X, U, Xn = map(np.array, (X, U, Xn))
    F0 = np.array([f0.step(x, u) for x, u in zip(X, U)])
    return dict(x=X, tau=U, x_next=Xn, dx=Xn - F0,
                episode=np.repeat(np.arange(n_episodes), len(qr) - 1))


CTX_LEN = 5


def context_from_history(res_hist, n=CTX_LEN):
    """Context = mean of the last n observed one-step velocity residuals (R^7)."""
    if len(res_hist) == 0:
        return np.zeros(7)
    return np.mean(res_hist[-n:], axis=0)


def recompute_context(data, n):
    """Rebuild the context column of a collect_mixed dataset for window length n."""
    ctx = np.zeros((len(data["x"]), 7))
    for ep in np.unique(data["episode"]):
        idx = np.where(data["episode"] == ep)[0]
        r = data["dx"][idx, 7:]
        for j, i in enumerate(idx):
            ctx[i] = r[max(0, j - n):j].mean(0) if j > 0 else 0.0
    return ctx


def sample_plant(rng, mass=(0.9, 1.7), damping=(0.0, 3.0), coulomb=(0.0, 2.0)):
    from .sim import Perturbation
    c = rng.uniform(*coulomb)
    return Perturbation.make("random", mass_scale=rng.uniform(*mass), damping=rng.uniform(*damping),
                             coulomb=[c] * 4 + [c / 3] * 3)


def collect_mixed(f0, n_episodes, T, rng, pose_bank, dt=0.01, tau_noise=1.5, kp=100.0, kd=20.0,
                  plant_sampler=sample_plant):
    """Domain-randomised collection: new random plant every episode. Also records the
    history context (what a deployed controller could have observed)."""
    X, U, Xn, CTX, PID = [], [], [], [], []
    noise_scale = np.r_[np.full(4, 1.0), np.full(3, 0.25)] * tau_noise
    for ep in range(n_episodes):
        pert = plant_sampler(rng)
        qc = np.clip(pose_bank[rng.integers(len(pose_bank))] + rng.normal(0, 0.15, 7),
                     P.Q_MIN + 0.2, P.Q_MAX - 0.2)
        qr, qdr, qddr = random_joint_reference(rng, qc, T, dt)
        sim = PandaSim(pert, dt_ctrl=dt)
        x = sim.reset(qr[0]); hist = []
        for k in range(len(qr) - 1):
            q, qd = x[:7], x[7:]
            a = qddr[k] + kp * (qr[k] - q) + kd * (qdr[k] - qd)
            tau = f0.mass_matrix(q) @ a + f0.bias(q, qd) + noise_scale * rng.standard_normal(7)
            tau = np.clip(tau, -P.TAU_MAX, P.TAU_MAX)
            ctx = context_from_history(hist)
            xn = sim.step(tau)
            X.append(x); U.append(tau); Xn.append(xn); CTX.append(ctx); PID.append(ep)
            hist.append((xn - f0.step(x, tau))[7:])
            x = xn
        sim.close()
    X, U, Xn, CTX = map(np.array, (X, U, Xn, CTX))
    F0 = np.array([f0.step(x, u) for x, u in zip(X, U)])
    return dict(x=X, tau=U, x_next=Xn, dx=Xn - F0, ctx=CTX, episode=np.array(PID))
