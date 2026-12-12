"""Prediction models for MPC.

x = [q, qd] in R^14, tau in R^7.

  NominalDynamics      x+ = f0(x, tau)   (rigid-body model, eq. (1), semi-implicit Euler)
  AugmentedDynamics    x+ = f0(x, tau) + d_theta(x, tau)   (eq. (4))

Every model exposes
  step(x, tau) -> x+
  linearize(x, tau) -> (A, B, c) with x+ ~= A x + B tau + c
so the MPC never needs to know which model it is using.
"""
import numpy as np
import pybullet as p
from . import panda as P


class NominalDynamics:
    """Nominal f0 from a separate PyBullet instance holding the *assumed* parameters."""

    def __init__(self, dt=0.01, eps=1e-6):
        self.dt, self.eps = dt, eps
        self.cid = P.connect()
        self.rid = P.load_panda(self.cid)

    # --- continuous-time rigid-body terms -------------------------------------------
    def mass_matrix(self, q):
        M = np.array(p.calculateMassMatrix(self.rid, P.full_q(q), physicsClientId=self.cid))
        return M[:7, :7]

    def bias(self, q, qd):
        """h(q, qd) = C(q, qd) qd + g(q)."""
        tau = p.calculateInverseDynamics(self.rid, P.full_q(q), list(qd) + [0, 0],
                                         [0.0] * 9, physicsClientId=self.cid)
        return np.array(tau[:7])

    def gravity(self, q):
        return self.bias(q, np.zeros(7))

    def inverse_dynamics(self, q, qd, qdd):
        tau = p.calculateInverseDynamics(self.rid, P.full_q(q), list(qd) + [0, 0],
                                         list(qdd) + [0, 0], physicsClientId=self.cid)
        return np.array(tau[:7])

    def accel(self, q, qd, tau, M=None):
        M = self.mass_matrix(q) if M is None else M
        return np.linalg.solve(M, tau - self.bias(q, qd))

    # --- discrete-time model ---------------------------------------------------------
    def step(self, x, tau):
        q, qd = x[:7], x[7:]
        qdd = self.accel(q, qd, tau)
        qd1 = qd + self.dt * qdd
        q1 = q + self.dt * qd1          # semi-implicit (symplectic) Euler
        return np.concatenate([q1, qd1])

    def linearize(self, x, tau):
        """Jacobians of f0: analytic in tau, central finite differences in x."""
        dt, eps = self.dt, self.eps
        q, qd = x[:7], x[7:]
        M = self.mass_matrix(q)
        Minv = np.linalg.inv(M)
        a0 = Minv @ (tau - self.bias(q, qd))
        da_dq = np.zeros((7, 7)); da_dv = np.zeros((7, 7))
        for i in range(7):
            e = np.zeros(7); e[i] = eps
            da_dq[:, i] = (self.accel(q + e, qd, tau) - self.accel(q - e, qd, tau)) / (2 * eps)
            da_dv[:, i] = (Minv @ (self.bias(q, qd - e) - self.bias(q, qd + e))) / (2 * eps)
        I = np.eye(7)
        A = np.block([[I + dt * dt * da_dq, dt * I + dt * dt * da_dv],
                      [dt * da_dq,          I + dt * da_dv]])
        B = np.vstack([dt * dt * Minv, dt * Minv])
        qd1 = qd + dt * a0
        fx = np.concatenate([q + dt * qd1, qd1])
        c = fx - A @ x - B @ tau
        return A, B, c


class ResidualModel:
    """Interface for a learned residual d_theta(x, tau) -> Delta x (R^14).

    Implementations must provide __call__ and jacobian. See TorchResidual.
    """

    def __call__(self, x, tau):
        raise NotImplementedError

    def jacobian(self, x, tau):
        """Return (dD/dx [14x14], dD/dtau [14x7])."""
        raise NotImplementedError


class TorchResidual(ResidualModel):
    """Wraps a torch.nn.Module taking concat([x, tau]) (R^21) -> R^14.

    Jacobians come from torch.autograd.functional.jacobian. Optional input/output
    normalisation statistics can be passed in (applied inside the wrapper).
    """

    def __init__(self, net, in_mean=None, in_std=None, out_mean=None, out_std=None):
        import torch
        self.torch, self.net = torch, net.eval()
        f = lambda v: None if v is None else torch.as_tensor(v, dtype=torch.float64)
        self.im, self.isd, self.om, self.osd = map(f, (in_mean, in_std, out_mean, out_std))
        self.net.double()

    def _f(self, z):
        if self.im is not None:
            z = (z - self.im) / self.isd
        y = self.net(z)
        if self.om is not None:
            y = y * self.osd + self.om
        return y

    def __call__(self, x, tau):
        with self.torch.no_grad():
            z = self.torch.as_tensor(np.concatenate([x, tau]), dtype=self.torch.float64)
            return self._f(z).numpy()

    def jacobian(self, x, tau):
        z = self.torch.as_tensor(np.concatenate([x, tau]), dtype=self.torch.float64)
        J = self.torch.autograd.functional.jacobian(self._f, z).numpy()
        return J[:, :14], J[:, 14:]


class AugmentedDynamics:
    """x+ = f0(x, tau) + d_theta(x, tau)  (proposal eq. (4)).

    jac_mode controls how the residual enters the local linear model:
      'full'   A += dd/dx, B += dd/dtau at every stage (stage-2 default)
      'first'  residual Jacobian evaluated once per MPC solve (first call after
               begin_solve()) and reused across the horizon
      'none'   residual enters only through the affine term c (A, B from f0)
    """

    def __init__(self, nominal: NominalDynamics, residual: ResidualModel, jac_mode="full"):
        self.f0, self.d = nominal, residual
        self.dt = nominal.dt
        self.jac_mode = jac_mode
        self._J = None

    def begin_solve(self, x0=None):
        self._J = None
        if hasattr(self.d, "begin_solve"):
            self.d.begin_solve(x0)

    def step(self, x, tau):
        return self.f0.step(x, tau) + self.d(x, tau)

    def linearize(self, x, tau):
        A, B, _ = self.f0.linearize(x, tau)
        if self.jac_mode == "full":
            Dx, Du = self.d.jacobian(x, tau)
        elif self.jac_mode == "first":
            if self._J is None:
                self._J = self.d.jacobian(x, tau)
            Dx, Du = self._J
        else:
            Dx, Du = 0.0, 0.0
        A, B = A + Dx, B + Du
        c = self.step(x, tau) - A @ x - B @ tau
        return A, B, c
