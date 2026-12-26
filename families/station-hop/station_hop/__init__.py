"""A humanoid hops between handrails inside a space station module."""

import random

import mujoco
import numpy as np

from . import robot, scene

CONTROL_DT, DURATION = 0.02, 34.0
START_FORWARD, START_UP = 0.46, -0.04
HELD_SPEED = 0.05
FLIGHT = np.array(
    [[0, 0, 1.0], [0, 1, 0], [-1, 0, 0]]
)  # pelvis axes in the world when flying straight: head +x, chest down

LEVELS = {
    1: dict(x=(1.2, 2.7), z=0.24, y=(0.43, 0.54), stagger=0.10, shift=(0.0, 0.08)),
    2: dict(x=(1.2, 2.0), z=0.16, y=(0.43, 0.50), stagger=0.18, least=0.12, shift=(0.05, 0.11)),
    3: dict(
        x=(1.2, 2.5), z=0.20, y=(0.43, 0.52), stagger=0.10, shift=(0.05, 0.09), drift=(0.12, 0.24), spin=(12.0, 24.0)
    ),
    4: dict(x=(0.95, 1.2), z=0.11, y=(0.43, 0.50), stagger=0.0, shift=(0.02, 0.06), steps=2),
    5: dict(x=(1.2, 2.6), z=0.22, y=(0.43, 0.52), stagger=0.10, shift=(0.0, 0.08), cargo=(8.0, 22.0)),
    6: dict(
        x=(2.0, 2.7),
        z=0.20,
        y=(0.43, 0.55),
        stagger=0.10,
        shift=(0.0, 0.08),
        tray=(0.75, 0.90),
        dwell=(8.5, 9.8),
        travel=(2.0, 3.0),
    ),
    7: dict(x=(1.2, 3.0), z=0.26, y=(0.43, 0.55), stagger=0.0, single=True),
    8: dict(
        x=(1.9, 2.6),
        z=0.14,
        y=(0.43, 0.50),
        stagger=0.0,
        shift=(0.05, 0.09),
        cargo=(8.0, 14.0),
        drift=(0.08, 0.16),
        spin=(8.0, 16.0),
        tray=(0.75, 0.90),
        dwell=(6.3, 7.6),
        travel=(2.0, 3.0),
    ),
}
TRAY_END = 0.93  # height of the tray at both ends of its lift

_LOW, _HIGH = robot.TARGET_LOW.tolist(), robot.TARGET_HIGH.tolist()
INSTRUCTIONS = f"""HOP BETWEEN HANDRAILS IN A SPACE STATION (MuJoCo, zero gravity, metres, SI units)

SCENE
World frame: +x runs along the module, +y left, +z towards the lamps. The walls are at y=+-{scene.WALL:g}, floor and ceiling near z=+-1. A Unitree G1 humanoid (34 kg) floats face down, head towards +x, between two short handrails parallel to x: the blue pair at x=0, y=+-{scene.RAIL_Y:g}, z=0. A second pair of yellow rails is mounted further along +x. Every rail is a rod of radius {scene.RAIL_R:g} and length {2 * scene.RAIL_HALF:g}, centred on its position; grey posts join its ends to the wall. The two yellow rails share one height z and sit at y=+-d with d between 0.43 and 0.55, but one is further along x than the other: left at x+s, right at x-s, with s between -0.1 and 0.1. All four numbers are seeded and not published; look for them. The task text says when a level changes this layout.
There is no air drag, no thruster and nothing to push on between the rails: after both hands let go, the centre of mass moves in a straight line at constant speed until something is touched.

BODY COORDINATES
Hand positions are (forward, outward, up) in metres, measured from the pelvis and turning with it: forward points to the head, up to the back, outward to the hand's own side. At the start the pelvis is at x={-START_FORWARD:g}, y=0, z={-START_UP:g} and the open hands are already around the blue rails at forward {START_FORWARD:g}, outward {scene.RAIL_Y:g}, up {START_UP:g}.

ACTION = [left_forward, left_outward, left_up, left_grip, right_forward, right_outward, right_up, right_grip, hip]
The first three numbers of each hand are the wanted palm point: the place where a gripped rod's axis sits in the palm. A built-in controller moves the target at up to {robot.HAND_SPEED:g} m/s and drives the arm joints, which are springs of limited strength; it knows nothing about the body's own motion. The fingers point outward and lie above the rod, the thumb closes from below. So an open hand comes off a rod by moving up, and goes onto one from above (about 0.07 clear). If a held rail stays put, moving a hand target backwards pulls the body forwards.
grip 0..1: 0 open, 1 closed; a full stroke takes {robot.GRIP_TIME:g} s.
hip {robot.HIP_RANGE[0]:g}..{robot.HIP_RANGE[1]:g} rad: swings both legs together, up to {robot.HIP_SPEED:g} rad/s. Angular momentum is conserved in flight, so swinging the legs pitches the body the other way; it is the only attitude control. Moving the arms also shifts the body.

CLOCKS
Control {CONTROL_DT:g} s (50 Hz), horizon {DURATION:g} s, physics step 0.002 s, cameras 10 Hz.

CAMERAS
Pinhole, focal length in pixels = height / (2 tan(fovy / 2)), principal point at the image centre.
- g1_head (320x240, fovy 85 degrees): fixed to the body at forward 0.544, outward 0, up -0.056, looking forward; image up is body up, image right is the robot's right.
- cabin (320x240, fovy 60 degrees): fixed at (3.95, -0.60, 0.66) in the world, looking back at the robot; image right is world (0.27, 0.963, 0), image up is world (-0.301, 0.084, 0.950) (normalised).

SENSORS
attitude (4): pelvis quaternion wxyz, pelvis axes x = chest, y = left, z = head. rates (3): angular velocity in pelvis axes, rad/s. palms (6): measured left then right palm point (forward, outward, up). grips (2): grip strokes after rate limiting. hip (1): commanded hip angle after rate limiting."""

SUCCESS = (
    f"At the horizon every yellow rail is held by the hand on its side, with the thumb and at least one finger on the rod, and the body has stopped "
    f"(under {HELD_SPEED:g} m/s). Touching the station with anything but the hands and forearms fails at any time."
)

SPEC = {
    "id": "station-hop",
    "title": "Humanoid handrail hop in a space station",
    "instructions": INSTRUCTIONS,
    "success_criteria": SUCCESS,
    "control_dt_s": CONTROL_DT,
    "duration_s": DURATION,
    "camera_fps": 10.0,
    "action": {
        "names": [f"{side}_{name}" for side in ("left", "right") for name in ("forward", "outward", "up", "grip")]
        + ["hip"],
        "low": [*_LOW, 0.0, *_LOW, 0.0, robot.HIP_RANGE[0]],
        "high": [*_HIGH, 1.0, *_HIGH, 1.0, robot.HIP_RANGE[1]],
    },
    "cameras": [{"name": name, "width": 320, "height": 240} for name in ("g1_head", "cabin")],
    "sensors": {"attitude": 4, "rates": 3, "palms": 6, "grips": 2, "hip": 1},
    "levels": [
        {
            "level": 1,
            "summary": "One hop: pull off, coast and catch two staggered rails whose distance, height and spacing change.",
        },
        {"level": 2, "summary": "The yellow pair is strongly staggered and shifted sideways."},
        {"level": 3, "summary": "The body starts drifting and turning and must be steadied on the blue rails first."},
        {"level": 4, "summary": "Three hops in a row, holding every pair on the way."},
        {"level": 5, "summary": "A pack of unknown mass on the back."},
        {"level": 6, "summary": "A moving tray crosses the path, so the launch must be timed."},
        {"level": 7, "summary": "A single yellow rail on an unknown side, caught with one hand."},
        {"level": 8, "summary": "A moving start, a pack of unknown mass, a shifted pair and the moving tray together."},
    ],
    "video_camera": "video_wide",
}


def sample(level, seed):
    cfg = LEVELS[level]
    rng = random.Random((level << 32) ^ seed)
    params = {
        "level": level,
        "x": rng.uniform(*cfg["x"]),
        "y": rng.uniform(*cfg["y"]),
        "z": rng.uniform(-cfg["z"], cfg["z"]),
        "stagger": rng.uniform(-cfg["stagger"], cfg["stagger"])
        if "least" not in cfg
        else rng.choice((-1, 1)) * rng.uniform(cfg["least"], cfg["stagger"]),
    }
    params["side"] = rng.choice(("left", "right")) if cfg.get("single") else "both"
    params["shift"] = rng.choice((-1, 1)) * rng.uniform(*cfg["shift"]) if "shift" in cfg else 0.0
    params["cargo"] = rng.uniform(*cfg["cargo"]) if "cargo" in cfg else 0.0
    for name in (
        "drift",
        "spin",
    ):  # start velocity (m/s, world) and rotation (degrees/s, world), each in a random direction
        direction = np.array([rng.gauss(0, 1) for _ in "xyz"])
        size = rng.uniform(*cfg[name]) if name in cfg else 0.0
        params.update(
            {f"{name}_{axis}": float(value) for axis, value in zip("xyz", size * direction / np.linalg.norm(direction))}
        )
    for step in range(1, cfg.get("steps", 0) + 1):  # pairs to hold on the way; the sampled pair above comes last
        params.update(
            {
                f"step{step}_x": params["x"],
                f"step{step}_y": params["y"],
                f"step{step}_z": params["z"],
                f"step{step}_shift": params["shift"],
            }
        )
        params["x"] += rng.uniform(*cfg["x"])
        params["y"], params["z"] = rng.uniform(*cfg["y"]), rng.uniform(-cfg["z"], cfg["z"])
        params["shift"] = rng.choice((-1, 1)) * rng.uniform(*cfg["shift"])
    params["steps"] = cfg.get("steps", 0)
    for name in ("tray", "dwell", "travel"):
        params[name] = rng.uniform(*cfg[name]) if name in cfg else 0.0
    params["phase"] = rng.uniform(0, 2 * (params["dwell"] + params["travel"]))
    return params


def instruction(params):
    cfg = LEVELS[params["level"]]
    text = "Pull yourself off the blue handrails, coast to the yellow pair and stop there holding both. "
    if cfg.get("single"):
        text = "Pull yourself off the blue handrails, coast to a single yellow rail and stop there holding it with one hand. It is on the left (y=d) or on the right (y=-d), with s=0; there is no rail opposite. "
    if "least" in cfg:
        text += f"One yellow rail is {2 * cfg['least']:g} to {2 * cfg['stagger']:g} m further along than the other, left or right at random (s between {cfg['least']:g} and {cfg['stagger']:g} in size). "
    if "shift" in cfg:
        text += f"The pair is shifted sideways by {cfg['shift'][0]:g} to {cfg['shift'][1]:g} m, left or right at random, so its rails are at y=c+-d with that shift c{'' if cfg['stagger'] else ', and s=0'}. "
    if "cargo" in cfg:
        low, high = cfg["cargo"]
        text += f"You carry a pack on your back: {low:g} to {high:g} kg, different every time and not measured by any sensor. "
    if "drift" in cfg:
        (slow, fast), (least, most) = cfg["drift"], cfg["spin"]
        text += f"You start in motion, with the open hands around the blue rails: drifting at {slow:g} to {fast:g} m/s and turning at {least:g} to {most:g} degrees/s, both in random directions. Catch the blue rails before you slip off them. "
    if "tray" in cfg:
        text += (
            f"A red tray, {2 * scene.TRAY[1]:g} m wide, crosses your path at x between {cfg['tray'][0]:g} and {cfg['tray'][1]:g}. A lift carries it between the ceiling and the floor (z=+-{TRAY_END:g}) again and again: "
            f"it waits {cfg['dwell'][0]:g} to {cfg['dwell'][1]:g} s at each end and needs {cfg['travel'][0]:g} to {cfg['travel'][1]:g} s in between, both constant within an episode. When it moves is different every time; touching it counts as touching the station. "
        )
    if "steps" in cfg:
        near, far = cfg["x"]
        return (
            f"Three yellow pairs follow each other along +x, each {near:g} to {far:g} m further than the pair before it, all with s=0, d between {cfg['y'][0]:g} and {cfg['y'][1]:g} and up to {cfg['z']:g} m above or below the blue rails. Each pair is shifted sideways on its own by {cfg['shift'][0]:g} to {cfg['shift'][1]:g} m, left or right, so its rails are at y=c+-d with that shift c. "
            f"Hop from pair to pair and hold each of them with both hands before you go on; a skipped pair fails. Stop at the third. {SUCCESS}"
        ).replace("every yellow rail", "each rail of the third yellow pair")
    return (
        text
        + f"The centre is somewhere between x={cfg['x'][0]:g} and x={cfg['x'][1]:g}, up to {cfg['z']:g} m above or below the blue rails. {SUCCESS}"
    )


class Episode:
    def __init__(self, params):
        self.params = params
        self.rails = {}
        for side, sign in robot.SIDES:
            self.rails[f"start_{side}"] = (0.0, sign, scene.RAIL_Y, 0.0)
            if params["side"] in (side, "both"):
                self.rails[f"goal_{side}"] = (
                    params["x"] + sign * params["stagger"],
                    sign,
                    params["y"] + sign * params["shift"],
                    params["z"],
                )
        for step in range(1, params["steps"] + 1):
            for side, sign in robot.SIDES:
                x, y, z, shift = (params[f"step{step}_{key}"] for key in ("x", "y", "z", "shift"))
                self.rails[f"step{step}_{side}"] = (x, sign, y + sign * shift, z)
        self.reached = 0  # pairs on the way that were held by both hands, in order
        self.model = scene.build(self.rails, params["cargo"], params["tray"])
        self.data = mujoco.MjData(self.model)
        model, data = self.model, self.data
        self.robot = robot.Controller(model, data, CONTROL_DT)
        root = self.robot.root
        quat = np.empty(4)
        mujoco.mju_mat2Quat(quat, FLIGHT.ravel())
        data.qpos[root : root + 7] = [-START_FORWARD, 0, -START_UP, *quat]
        grip_point = (START_FORWARD, scene.RAIL_Y, START_UP)
        self.robot.place([grip_point, grip_point], 0.0)
        names = [model.body(index).name for index in range(model.nbody)]
        self.limb = np.array([any(part in name for part in ("hand", "wrist", "elbow")) for name in names])
        self.own = np.array([name.startswith("g1_") for name in names])
        self.static = np.array(
            [model.body_weldid[index] == 0 or model.body_mocapid[index] >= 0 for index in range(model.nbody)]
        )
        self.action = np.array([*grip_point, 0.0] * 2 + [0.0])
        self.crash = None
        self._move_tray()
        mujoco.mj_forward(model, data)
        drift, spin = (np.array([params[f"{name}_{axis}"] for axis in "xyz"]) for name in ("drift", "spin"))
        spin, dof = np.radians(spin), self.robot.root_dof
        pelvis = self.robot.pelvis
        data.qvel[dof : dof + 3] = drift + np.cross(spin, data.xpos[pelvis] - data.subtree_com[pelvis])
        data.qvel[dof + 3 : dof + 6] = data.xmat[pelvis].reshape(3, 3).T @ spin
        mujoco.mj_forward(model, data)

    def apply(self, action):
        self.action = np.array(action, float)

    def advance(self):
        self.robot.command(self.action)
        for _ in range(round(CONTROL_DT / self.model.opt.timestep)):
            self._move_tray()
            mujoco.mj_step(self.model, self.data)
            self._contacts()
        if self.reached < self.params["steps"] and self.holding(f"step{self.reached + 1}") == 2:
            self.reached += 1

    def _move_tray(self):
        if not self.params["tray"]:
            return
        dwell, travel = self.params["dwell"], self.params["travel"]
        half, phase = divmod(self.data.time + self.params["phase"], dwell + travel)
        u = max(phase - dwell, 0.0) / travel
        self.data.mocap_pos[0, 2] = TRAY_END * (1 - 2 * u * u * (3 - 2 * u)) * (1 if half % 2 == 0 else -1)

    def _contacts(self):
        if self.crash or not self.data.ncon:
            return
        bodies = self.model.geom_bodyid[self.data.contact.geom]
        body, other = np.concatenate((bodies, bodies[:, ::-1])).T
        hit = self.static[other] & self.own[body] & ~self.limb[body]
        if hit.any():
            self.crash = self.model.body(int(body[hit][0])).name.removeprefix("g1_").removesuffix("_link")

    def holding(self, pair):
        """How many hands hold their rail of a pair with the thumb and a finger."""
        held = 0
        for side, _ in robot.SIDES:
            if f"{pair}_{side}" not in self.rails:
                continue
            rail = self.model.geom(f"{pair}_{side}").id
            touching = {
                self.model.body(self.model.geom_bodyid[c.geom1 if c.geom2 == rail else c.geom2]).name
                for c in self.data.contact
                if rail in (c.geom1, c.geom2)
            }
            thumb = any(f"{side}_hand_thumb" in name for name in touching)
            held += thumb and any(
                f"{side}_hand_{finger}" in name for name in touching for finger in ("index", "middle")
            )
        return int(held)

    def velocity(self):
        mujoco.mj_subtreeVel(self.model, self.data)
        return self.data.subtree_linvel[self.robot.pelvis].copy()

    def sensors(self):
        data, body = self.data, self.robot
        return {
            "attitude": data.xquat[body.pelvis],
            "rates": data.qvel[body.root_dof + 3 : body.root_dof + 6],
            "palms": np.concatenate([body.palm(hand) for hand in body.hands]),
            "grips": [hand.grip for hand in body.hands],
            "hip": [body.hip],
        }

    def verdict(self):
        wanted = 2 if self.params["side"] == "both" else 1
        held, speed = self.holding("goal"), float(np.linalg.norm(self.velocity()))
        checks = (
            (self.crash is not None, f"{self.crash} touched the station"),
            (self.reached < self.params["steps"], f"pair {self.reached + 1} on the way was never held by both hands"),
            (held < wanted, f"{held} of {wanted} hands hold the yellow rails"),
            (speed > HELD_SPEED, "body is still moving"),
        )
        reason = next((text for failed, text in checks if failed), None)
        position = self.data.xpos[self.robot.pelvis]
        metrics = {
            "held": held,
            "speed": speed,
            "x": float(position[0]),
            "goal_x": self.params["x"],
            "goal_y": self.params["y"],
            "goal_z": self.params["z"],
            "crash": self.crash or "",
        }
        return {"success": reason is None, "reason": reason or "holding the yellow rails at rest", "metrics": metrics}
