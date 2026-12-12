"""Shared Panda constants and PyBullet loading helpers."""
import numpy as np
import pybullet as p
import pybullet_data

URDF = "franka_panda/panda.urdf"
ARM_JOINTS = list(range(7))          # panda_joint1..7
FINGER_JOINTS = [9, 10]
EE_LINK = 11                         # panda_grasptarget
NQ = 7
NX = 2 * NQ
FINGER_POS = 0.02

Q_MIN = np.array([-2.9671, -1.8326, -2.9671, -3.1416, -2.9671, -0.0873, -2.9671])
Q_MAX = np.array([2.9671, 1.8326, 2.9671, 0.0, 2.9671, 3.8223, 2.9671])
TAU_MAX = np.array([87.0, 87.0, 87.0, 87.0, 12.0, 12.0, 12.0])
Q_HOME = np.array([0.0, -0.3, 0.0, -2.2, 0.0, 2.0, 0.785])


def connect():
    cid = p.connect(p.DIRECT)
    p.setAdditionalSearchPath(pybullet_data.getDataPath(), physicsClientId=cid)
    p.setGravity(0, 0, -9.81, physicsClientId=cid)
    return cid


def load_panda(cid):
    rid = p.loadURDF(URDF, useFixedBase=True, flags=p.URDF_USE_INERTIA_FROM_FILE,
                     physicsClientId=cid)
    for j in range(p.getNumJoints(rid, physicsClientId=cid)):
        # PyBullet adds default linear/angular damping (0.04); remove it so the
        # nominal plant matches the rigid-body model exactly.
        p.changeDynamics(rid, j, linearDamping=0.0, angularDamping=0.0,
                         jointDamping=0.0, physicsClientId=cid)
    return rid


def full_q(q):
    """7 arm joints -> 9 movable joints (arm + fingers) as PyBullet expects."""
    return list(q) + [FINGER_POS, FINGER_POS]
