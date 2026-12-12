"""PyBullet 'true' plant with hidden, configurable dynamics perturbations."""
from dataclasses import dataclass, field
import numpy as np
import pybullet as p
from . import panda as P


@dataclass
class Perturbation:
    """Hidden plant changes. Controllers never see these."""
    mass_scale: float = 1.0                # scales mass and inertia of arm links
    mass_scale_links: tuple = tuple(range(9))  # links 0..8 (link1..hand)
    damping: np.ndarray = field(default_factory=lambda: np.zeros(7))   # viscous, N m s/rad
    coulomb: np.ndarray = field(default_factory=lambda: np.zeros(7))   # Coulomb, N m
    name: str = "nominal"

    @staticmethod
    def make(name, mass_scale=1.0, damping=0.0, coulomb=0.0):
        return Perturbation(mass_scale=mass_scale,
                            damping=np.broadcast_to(np.asarray(damping, float), (7,)).copy(),
                            coulomb=np.broadcast_to(np.asarray(coulomb, float), (7,)).copy(),
                            name=name)


class PandaSim:
    """Torque-controlled Panda. Control step dt_ctrl, physics step dt_sim (ZOH torque)."""

    def __init__(self, perturb: Perturbation = None, dt_ctrl=0.01, dt_sim=0.001):
        self.pert = perturb or Perturbation()
        self.dt_ctrl, self.dt_sim = dt_ctrl, dt_sim
        self.n_sub = int(round(dt_ctrl / dt_sim))
        self.cid = P.connect()
        p.setTimeStep(dt_sim, physicsClientId=self.cid)
        p.setPhysicsEngineParameter(numSubSteps=0, physicsClientId=self.cid)
        self.rid = P.load_panda(self.cid)
        self._apply_perturbation()
        # Disable default velocity motors on arm joints -> pure torque control.
        p.setJointMotorControlArray(self.rid, P.ARM_JOINTS, p.VELOCITY_CONTROL,
                                    forces=[0.0] * 7, physicsClientId=self.cid)

    def _apply_perturbation(self):
        s = self.pert.mass_scale
        if s != 1.0:
            for j in self.pert.mass_scale_links:
                info = p.getDynamicsInfo(self.rid, j, physicsClientId=self.cid)
                m, inertia = info[0], info[2]
                p.changeDynamics(self.rid, j, mass=m * s,
                                 localInertiaDiagonal=[i * s for i in inertia],
                                 physicsClientId=self.cid)

    def reset(self, q0, qd0=None):
        qd0 = np.zeros(7) if qd0 is None else qd0
        for j, (qi, vi) in enumerate(zip(q0, qd0)):
            p.resetJointState(self.rid, j, qi, vi, physicsClientId=self.cid)
        for j in P.FINGER_JOINTS:
            p.resetJointState(self.rid, j, P.FINGER_POS, 0.0, physicsClientId=self.cid)
        p.setJointMotorControlArray(self.rid, P.FINGER_JOINTS, p.POSITION_CONTROL,
                                    targetPositions=[P.FINGER_POS] * 2, forces=[20.0] * 2,
                                    physicsClientId=self.cid)
        return self.state()

    def state(self):
        js = p.getJointStates(self.rid, P.ARM_JOINTS, physicsClientId=self.cid)
        q = np.array([s[0] for s in js]); qd = np.array([s[1] for s in js])
        return np.concatenate([q, qd])

    def ee_pos(self):
        return np.array(p.getLinkState(self.rid, P.EE_LINK, computeForwardKinematics=True,
                                       physicsClientId=self.cid)[4])

    def step(self, tau):
        """Apply torque (clipped to limits) for one control period. Returns new state."""
        tau = np.clip(tau, -P.TAU_MAX, P.TAU_MAX)
        d, c = self.pert.damping, self.pert.coulomb
        for _ in range(self.n_sub):
            qd = self.state()[7:]
            # Hidden joint friction: viscous + smoothed Coulomb, applied as torque.
            tau_f = -d * qd - c * np.tanh(qd / 0.01)
            p.setJointMotorControlArray(self.rid, P.ARM_JOINTS, p.TORQUE_CONTROL,
                                        forces=list(tau + tau_f), physicsClientId=self.cid)
            p.stepSimulation(physicsClientId=self.cid)
        return self.state()

    def close(self):
        p.disconnect(self.cid)
