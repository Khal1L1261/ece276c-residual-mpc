"""Receding-horizon tracking MPC (proposal eq. (2)) as a sparse QP solved with OSQP.

Decision variables z = [x_1..x_H, tau_0..tau_{H-1}].
Dynamics are linearized (LTV) along a rollout of the prediction model using the
previous solution's shifted torque sequence, then the QP is

  min  sum_k ||q_k - q_ref||_Q^2 + ||qd_k - qd_ref||_V^2      (k = 1..H, terminal weight on k=H)
     + sum_k ||tau_k - tau_ff,k||_R^2 + ||tau_k - tau_{k-1}||_S^2   (k = 0..H-1)
  s.t. x_{k+1} = A_k x_k + B_k tau_k + c_k,  q_min <= q_k <= q_max,  |tau_k| <= tau_max

tau_ff defaults to 0 (pure eq. (2)); with ff='gravity' or 'id' it is the nominal
inverse-dynamics torque of the reference, which removes the steady-state bias an
absolute-torque penalty would cause.
"""
import time
from dataclasses import dataclass
import numpy as np
import scipy.sparse as sp
import osqp
from . import panda as P


@dataclass
class MPCConfig:
    H: int = 15
    Q: float = 1e4          # joint position weight
    V: float = 1e1          # joint velocity weight
    R: float = 1e-3         # torque weight (around tau_ff)
    S: float = 1e-2         # torque-rate weight
    Qf_scale: float = 5.0   # terminal multiplier on Q, V
    ff: str = "id"          # 'none' | 'gravity' | 'id'
    n_lin_iters: int = 1    # SQP-style relinearization passes per control step
    q_margin: float = 0.02  # shrink joint limits slightly


class MPC:
    def __init__(self, model, cfg: MPCConfig = MPCConfig(), nominal_for_ff=None):
        self.m, self.cfg = model, cfg
        self.ffm = nominal_for_ff if nominal_for_ff is not None else getattr(model, "f0", model)
        self.u_prev_seq = None
        self.tau_last = None
        n, m, H = P.NX, P.NQ, cfg.H
        self.nz = H * n + H * m
        self.ix = lambda k: slice((k - 1) * n, k * n)         # x_k, k = 1..H
        self.iu = lambda k: slice(H * n + k * m, H * n + (k + 1) * m)  # tau_k, k = 0..H-1
        self._build_cost_hessian()

    def _build_cost_hessian(self):
        c, H, n, m = self.cfg, self.cfg.H, P.NX, P.NQ
        P_ = np.zeros((self.nz, self.nz))
        Wx = np.diag(np.r_[np.full(7, c.Q), np.full(7, c.V)])
        for k in range(1, H + 1):
            s = self.ix(k)
            P_[s, s] += Wx * (c.Qf_scale if k == H else 1.0)
        for k in range(H):
            s = self.iu(k)
            P_[s, s] += c.R * np.eye(m)
            P_[s, s] += c.S * np.eye(m)            # (tau_k - tau_{k-1})^2, diag part
            if k > 0:
                sp_ = self.iu(k - 1)
                P_[sp_, sp_] += c.S * np.eye(m)
                P_[s, sp_] -= c.S * np.eye(m)
                P_[sp_, s] -= c.S * np.eye(m)
        self.Wx = Wx
        self.P = sp.csc_matrix(2 * P_)  # OSQP minimizes 1/2 z'Pz + q'z

    def _tau_ff(self, ref_q, ref_qd, ref_qdd):
        if self.cfg.ff == "none":
            return np.zeros((len(ref_q), 7))
        if self.cfg.ff == "gravity":
            return np.array([self.ffm.gravity(q) for q in ref_q])
        return np.array([self.ffm.inverse_dynamics(q, v, a)
                         for q, v, a in zip(ref_q, ref_qd, ref_qdd)])

    def solve(self, x0, ref_q, ref_qd, ref_qdd):
        """ref_* have shape [H+1, 7] (index 0 = current time). Returns tau_0, info."""
        c, H, n, m = self.cfg, self.cfg.H, P.NX, P.NQ
        t0 = time.perf_counter()
        tff = np.clip(self._tau_ff(ref_q[:H], ref_qd[:H], ref_qdd[:H]), -P.TAU_MAX, P.TAU_MAX)
        if self.u_prev_seq is None:
            u_bar = tff.copy()
            self.tau_last = tff[0].copy()
        else:
            u_bar = np.vstack([self.u_prev_seq[1:], self.u_prev_seq[-1:]])

        if hasattr(self.m, "begin_solve"):
            self.m.begin_solve(x0)
        for _ in range(c.n_lin_iters):
            # Rollout + LTV linearization of the prediction model.
            Aeq = sp.lil_matrix((H * n, self.nz)); beq = np.zeros(H * n)
            x = x0.copy()
            for k in range(H):
                A, B, cc = self.m.linearize(x, u_bar[k])
                r = slice(k * n, (k + 1) * n)
                Aeq[r, self.ix(k + 1)] = -np.eye(n)
                Aeq[r, self.iu(k)] = B
                if k == 0:
                    beq[r] = -(A @ x0 + cc)
                else:
                    Aeq[r, self.ix(k)] = A
                    beq[r] = -cc
                x = self.m.step(x, u_bar[k])
            # Linear cost terms.
            qv = np.zeros(self.nz)
            for k in range(1, H + 1):
                xr = np.r_[ref_q[k], ref_qd[k]]
                w = c.Qf_scale if k == H else 1.0
                qv[self.ix(k)] = -2 * w * self.Wx @ xr
            for k in range(H):
                qv[self.iu(k)] += -2 * c.R * tff[k]
            qv[self.iu(0)] += -2 * c.S * self.tau_last
            # Bounds: joint limits on q_k, torque limits on tau_k (velocities free).
            lb = np.full(self.nz, -np.inf); ub = np.full(self.nz, np.inf)
            for k in range(1, H + 1):
                s = self.ix(k)
                lb[s.start:s.start + 7] = P.Q_MIN + c.q_margin
                ub[s.start:s.start + 7] = P.Q_MAX - c.q_margin
            for k in range(H):
                lb[self.iu(k)] = -P.TAU_MAX; ub[self.iu(k)] = P.TAU_MAX
            Acon = sp.vstack([Aeq.tocsc(), sp.eye(self.nz, format="csc")], format="csc")
            l = np.r_[beq, lb]; u = np.r_[beq, ub]
            solver = osqp.OSQP()
            solver.setup(self.P, qv, Acon, l, u, verbose=False, eps_abs=1e-6, eps_rel=1e-6,
                         max_iter=20000, polish=True, warm_starting=True)
            z_ws = np.zeros(self.nz)
            for k in range(H):
                z_ws[self.iu(k)] = u_bar[k]
            solver.warm_start(x=z_ws)
            res = solver.solve()
            status = res.info.status
            if res.x is None or "solved" not in status:
                tau_seq = u_bar  # fall back to previous plan
            else:
                tau_seq = np.array([res.x[self.iu(k)] for k in range(H)])
            u_bar = tau_seq

        self.u_prev_seq = tau_seq
        self.tau_last = tau_seq[0].copy()
        return tau_seq[0], dict(solve_time=time.perf_counter() - t0, status=status)
