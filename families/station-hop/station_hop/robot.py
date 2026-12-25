"""Unitree G1 with a built-in hand controller: palm targets in the body frame, a grip command per hand and a hip swing."""

from pathlib import Path

import mujoco
import numpy as np

ASSET = Path(__file__).parent / "unitree_g1" / "g1_with_hands.xml"
SIDES = (("left", 1.0), ("right", -1.0))
ARM = ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw")
FINGERS = ("thumb_0", "thumb_1", "thumb_2", "middle_0", "middle_1", "index_0", "index_1")
MIRROR = np.array([1, -1, -1, 1, -1, 1, -1.0])
LEGS = {"hip_pitch": -0.12, "knee": 0.30, "ankle_pitch": 0.40}
OPEN = np.array([0, -0.65, 0, 0, 0, 0, 0])
CLOSED = np.array([0, 0.9, 1.4, -1.3, -1.6, -1.3, -1.6])
PALM = np.array([0.13, -0.023, 0.0])  # where a gripped rail sits in the left wrist frame; y mirrors for the right
TARGET_LOW, TARGET_HIGH = np.array([0.06, 0.40, -0.22]), np.array([0.50, 0.58, 0.26])  # forward, outward, up
HAND_SPEED, HIP_SPEED, GRIP_TIME = 0.6, 1.6, 0.3
ARM_GAINS, WRIST_GAINS, FINGER_GAINS = (150, 9), (60, 3), (3, 0.08)
HIP_RANGE = (-1.4, 0.9)
CARGO_AT, CARGO_SIZE = [-0.20, 0, 0.16], [0.11, 0.15, 0.20]  # on the back, torso frame
WEIGHT = np.array([1, 1, 1, 0.3, 0.3, 0.1])  # turning about the rail (body z) matters least
# Left-arm posture the redundant joint relaxes to.
REFERENCE = np.array([1.46, 1.721, 1.909, 0.257, -0.99, 0.731, 1.135])


def torque_limit(name):
    if "hand" in name:
        return 2.45 if "thumb_0" in name else 1.4
    if "wrist_pitch" in name or "wrist_yaw" in name:
        return 5
    return 25 if any(part in name for part in ("shoulder", "elbow", "wrist")) else 50 if "ankle" in name else 88


def coarsen(robot):
    """Draw every visual mesh from about 1/24 of its size: the originals have a million triangles, too many for 10 Hz cameras."""
    folder, coarse = ASSET.parent / robot.meshdir, {}
    for mesh in list(robot.meshes):
        triangles = np.frombuffer(
            (folder / mesh.file).read_bytes()[84:],
            np.dtype([("normal", "<f4", 3), ("corners", "<f4", (3, 3)), ("pad", "<u2")]),
        )
        points = triangles["corners"].reshape(-1, 3).astype(float)
        cells = np.round((points - points.min(0)) / (np.ptp(points, axis=0).max() / 24)).astype(int)
        _, index, count = np.unique(cells, axis=0, return_inverse=True, return_counts=True)
        index = index.reshape(-1)
        vertices = np.column_stack([np.bincount(index, points[:, axis]) / count for axis in range(3)])
        faces = index.reshape(-1, 3)
        faces = faces[(faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 2] != faces[:, 0])]
        coarse[mesh.name] = f"{mesh.name}_coarse"
        copy = robot.add_mesh(
            name=coarse[mesh.name],
            uservert=vertices.ravel(),
            userface=np.unique(faces, axis=0).ravel(),
            scale=mesh.scale,
        )
        copy.inertia = mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL
    for geom in robot.geoms:
        if geom.type == mujoco.mjtGeom.mjGEOM_MESH and geom.contype == 0 and geom.conaffinity == 0:
            geom.meshname = coarse[geom.meshname]


def attach(spec, cargo=0.0):
    """Add the robot to a scene spec, with soft arms and the torque limits of the real motors."""
    robot = mujoco.MjSpec.from_file(str(ASSET))
    for key in list(robot.keys):
        robot.delete(key)
    coarsen(robot)
    robot.body("torso_link").add_camera(name="head", pos=[0.06, 0, 0.50], xyaxes=[0, -1, 0, -1, 0, 0], fovy=85)
    if cargo:
        pack = robot.body("torso_link").add_body(name="cargo", pos=CARGO_AT)
        pack.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=CARGO_SIZE, mass=cargo, rgba=[0.90, 0.89, 0.84, 1])
    for actuator in robot.actuators:
        limit = torque_limit(actuator.name)
        actuator.forcerange = [-limit, limit]
        if any(part in actuator.name for part in ("shoulder", "elbow", "wrist")):
            gains = WRIST_GAINS if "wrist" in actuator.name else ARM_GAINS
        elif "hand" in actuator.name:
            gains = FINGER_GAINS  # soft, so the squeeze fades smoothly when a hand opens
        else:
            continue
        stiffness, damping = gains
        actuator.gainprm[0], actuator.biasprm[1], actuator.biasprm[2] = stiffness, -stiffness, -damping
    spec.attach(robot, frame=spec.worldbody.add_frame(), prefix="g1_")


def rotation_error(current, wanted):
    quat, error = np.empty(4), np.empty(3)
    mujoco.mju_mat2Quat(quat, (wanted @ current.T).ravel())
    mujoco.mju_quat2Vel(error, quat, 1.0)
    return error


class Hand:
    def __init__(self, model, side, sign):
        joints = [model.joint(f"g1_{side}_{name}_joint") for name in ARM]
        self.sign = sign
        self.qpos = np.array([joint.qposadr[0] for joint in joints])
        self.dofs = np.array([joint.dofadr[0] for joint in joints])
        self.low, self.high = np.array([joint.range for joint in joints]).T + np.array([[0.02], [-0.02]])
        self.motors = np.array([model.actuator(joint.name).id for joint in joints])
        self.lag = -model.actuator_biasprm[self.motors, 2] / model.actuator_gainprm[self.motors, 0]
        self.fingers = np.array([model.actuator(f"g1_{side}_hand_{name}_joint").id for name in FINGERS])
        self.finger_qpos = model.jnt_qposadr[model.actuator_trnid[self.fingers, 0]]
        self.wrist = model.body(f"g1_{side}_wrist_yaw_link").id
        self.palm = PALM * [1, sign, 1]
        self.reference = REFERENCE * (1 if sign > 0 else MIRROR)
        # Pelvis frame: x is the chest side (down in flight), y is left, z points to the head (forward in flight).
        reach, along = np.array([0, sign, 0.0]), np.array([0, 0, 1.0])
        self.orientation = np.column_stack((reach, np.cross(along, reach), along))
        self.joints = self.reference.copy()
        self.grip = 0.0

    def pelvis_point(self, target):
        return np.array([-target[2], self.sign * target[1], target[0]])


class Controller:
    def __init__(self, model, data, dt):
        self.model, self.data, self.dt = model, data, dt
        self.scratch = mujoco.MjData(model)
        self.pelvis = model.body("g1_pelvis").id
        self.root = int(model.jnt_qposadr[model.body_jntadr[self.pelvis]])
        self.root_dof = int(model.jnt_dofadr[model.body_jntadr[self.pelvis]])
        self.hands = [Hand(model, side, sign) for side, sign in SIDES]
        self.hips = [model.actuator(f"g1_{side}_hip_pitch_joint").id for side, _ in SIDES]
        self.hip = 0.0
        for name, value in LEGS.items():
            for side, _ in SIDES:
                data.qpos[model.joint(f"g1_{side}_{name}_joint").qposadr[0]] = value
                data.ctrl[model.actuator(f"g1_{side}_{name}_joint").id] = value

    def place(self, targets, grip):
        """Put both arms at their first targets before the episode starts."""
        for hand, target in zip(self.hands, targets):
            hand.target, hand.grip = np.array(target, float), grip
            for _ in range(200):
                self._solve(hand, 0.1)
            self.data.qpos[hand.qpos] = hand.joints
            self.data.qpos[hand.finger_qpos] = hand.sign * OPEN
        self.command(np.r_[targets[0], grip, targets[1], grip, 0.0])

    def _pose(self, hand):
        """Palm position and Jacobian for the commanded joints, with the pelvis fixed at the origin."""
        scratch = self.scratch
        scratch.qpos[self.root : self.root + 7] = 0, 0, 0, 1, 0, 0, 0
        scratch.qpos[hand.qpos] = hand.joints
        mujoco.mj_kinematics(self.model, scratch)
        mujoco.mj_comPos(self.model, scratch)
        rotation = scratch.xmat[hand.wrist].reshape(3, 3)
        point = scratch.xpos[hand.wrist] + rotation @ hand.palm
        linear, angular = np.zeros((3, self.model.nv)), np.zeros((3, self.model.nv))
        mujoco.mj_jac(self.model, scratch, linear, angular, point, hand.wrist)
        return point, rotation, np.vstack((linear, angular))[:, hand.dofs]

    def _solve(self, hand, step=0.08):
        point, rotation, jacobian = self._pose(hand)
        error = WEIGHT * np.r_[hand.pelvis_point(hand.target) - point, rotation_error(rotation, hand.orientation)]
        jacobian = WEIGHT[:, None] * jacobian
        inverse = jacobian.T @ np.linalg.inv(jacobian @ jacobian.T + 3e-5 * np.eye(6))
        change = inverse @ error + (np.eye(7) - inverse @ jacobian) @ (0.1 * (hand.reference - hand.joints))
        hand.joints = np.clip(hand.joints + np.clip(change, -step, step), hand.low, hand.high)

    def command(self, action):
        """One control period: move the internal targets toward the action and drive the motors."""
        ctrl = self.data.ctrl
        for index, hand in enumerate(self.hands):
            wanted, grip = np.clip(action[4 * index : 4 * index + 3], TARGET_LOW, TARGET_HIGH), action[4 * index + 3]
            move = wanted - hand.target
            hand.target = hand.target + move * min(1.0, HAND_SPEED * self.dt / max(np.linalg.norm(move), 1e-9))
            hand.grip += np.clip(np.clip(grip, 0, 1) - hand.grip, -self.dt / GRIP_TIME, self.dt / GRIP_TIME)
            before = hand.joints
            self._solve(hand)
            self._solve(hand)
            ctrl[hand.motors] = hand.joints + hand.lag * (hand.joints - before) / self.dt
            ctrl[hand.fingers] = hand.sign * (OPEN + hand.grip * (CLOSED - OPEN))
        self.hip += np.clip(np.clip(action[8], *HIP_RANGE) - self.hip, -HIP_SPEED * self.dt, HIP_SPEED * self.dt)
        ctrl[self.hips] = LEGS["hip_pitch"] + self.hip

    def palm(self, hand):
        """Measured palm point relative to the pelvis as (forward, outward, up)."""
        data = self.data
        point = data.xpos[hand.wrist] + data.xmat[hand.wrist].reshape(3, 3) @ hand.palm
        return self.relative(point, hand.sign)

    def relative(self, point, sign):
        data = self.data
        local = data.xmat[self.pelvis].reshape(3, 3).T @ (np.asarray(point) - data.xpos[self.pelvis])
        return np.array([local[2], sign * local[1], -local[0]])
