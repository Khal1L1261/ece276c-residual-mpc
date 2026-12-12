"""End-effector reference paths -> joint references via IK."""
import numpy as np
import pybullet as p
from . import panda as P

EE_ORN = p.getQuaternionFromEuler([np.pi, 0.0, 0.0])   # gripper pointing down


def circle(t, center=(0.45, 0.0, 0.45), radius=0.12, period=4.0):
    w = 2 * np.pi / period
    c = np.asarray(center)
    return c + radius * np.stack([np.zeros_like(t), np.cos(w * t) - 1.0, np.sin(w * t)], -1)


def figure8(t, center=(0.45, 0.0, 0.45), a=0.15, b=0.08, period=6.0):
    w = 2 * np.pi / period
    c = np.asarray(center)
    return c + np.stack([np.zeros_like(t), a * np.sin(w * t), b * np.sin(2 * w * t)], -1)


PATHS = {"circle": circle, "figure8": figure8}


def smooth_start(t, T_ramp):
    """Time warp s(t): ds/dt ramps 0 -> 1 with a quintic smoothstep over T_ramp,
    so the reference starts at rest with zero acceleration."""
    if T_ramp <= 0:
        return t
    u = np.clip(t / T_ramp, 0, 1)
    g = 2.5 * u**4 - 3.0 * u**5 + u**6          # g' = 10u^3 - 15u^4 + 6u^5
    return np.where(t < T_ramp, T_ramp * g, t - 0.5 * T_ramp)


def make_reference(path="circle", T=8.0, dt=0.01, T_ramp=1.0, q_seed=P.Q_HOME, **kw):
    """Return dict with t, ee_ref [N,3], q_ref, qd_ref, qdd_ref [N,7]."""
    t = np.arange(0.0, T + 1e-9, dt)
    s = smooth_start(t, T_ramp)
    ee = PATHS[path](s, **kw)
    cid = P.connect()
    rid = P.load_panda(cid)
    q = np.array(q_seed, float)
    qs = []
    for k, pos in enumerate(ee):
        for _ in range(5 if k else 50):   # refine; seed from previous solution
            for j in range(7):
                p.resetJointState(rid, j, q[j], physicsClientId=cid)
            sol = p.calculateInverseKinematics(
                rid, P.EE_LINK, pos, EE_ORN,
                lowerLimits=list(P.Q_MIN) + [0, 0], upperLimits=list(P.Q_MAX) + [0.04, 0.04],
                jointRanges=list(P.Q_MAX - P.Q_MIN) + [0.04, 0.04],
                restPoses=list(P.Q_HOME) + [P.FINGER_POS] * 2,
                maxNumIterations=100, residualThreshold=1e-7, physicsClientId=cid)
            q = np.array(sol[:7])
        qs.append(q.copy())
    q_ref = np.array(qs)
    # Forward kinematics of q_ref: the EE path the joint reference actually encodes.
    ee_fk = []
    for k in range(len(t)):
        for j in range(7):
            p.resetJointState(rid, j, q_ref[k, j], physicsClientId=cid)
        ee_fk.append(p.getLinkState(rid, P.EE_LINK, computeForwardKinematics=True,
                                    physicsClientId=cid)[4])
    p.disconnect(cid)
    ee_fk = np.array(ee_fk)
    err = np.linalg.norm(ee_fk - ee, axis=1)
    qd_ref = np.gradient(q_ref, dt, axis=0)
    qdd_ref = np.gradient(qd_ref, dt, axis=0)
    return dict(t=t, ee_ref=ee, ee_fk=ee_fk, q_ref=q_ref, qd_ref=qd_ref, qdd_ref=qdd_ref,
                ik_max_err=float(np.max(err)))
