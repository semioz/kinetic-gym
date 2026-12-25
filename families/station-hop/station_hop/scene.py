"""Inside of a space station module: equipment racks, pairs of handrails and a lift with a tray."""

import math

import mujoco
import numpy as np

from . import robot

TRAY = (0.15, 0.55, 0.07)  # half sizes of the lift tray
RAIL_Y, RAIL_R, RAIL_HALF, WALL = 0.50, 0.012, 0.14, 0.80  # rail centre line and wall distance from the module axis
X0, X1, ZT, ZB = -1.3, 4.2, 1.02, -1.08
V = 'contype="0" conaffinity="0" mass="0"'


def _decor():
    rng = np.random.default_rng(2)

    def box(p, s, m, e=""):
        return f'<geom {V} type="box" size="{s[0]:.4f} {s[1]:.4f} {s[2]:.4f}" pos="{p[0]:.4f} {p[1]:.4f} {p[2]:.4f}" material="{m}" {e}/>'

    def cap(p, q, r, m):
        return f'<geom {V} type="capsule" size="{r}" fromto="{" ".join(f"{x:.4f}" for x in (*p, *q))}" material="{m}"/>'

    w = []
    L = (X1 - X0) / 2
    cx = (X0 + X1) / 2
    for s in (1, -1):
        w.append(f'<geom type="box" size="{L} .03 1.1" pos="{cx} {s * (WALL + 0.06)} 0" material="frame"/>')
    w += [
        f'<geom type="box" size="{L} 1 .03" pos="{cx} 0 {ZT + 0.06}" material="frame"/>',
        f'<geom type="box" size="{L} 1 .03" pos="{cx} 0 {ZB - 0.06}" material="frame"/>',
    ]
    n = 5
    pw = (X1 - X0) / n
    for i in range(n):  # equipment racks on every side
        x = X0 + (i + 0.5) * pw
        for s in (1, -1):
            y = s * (WALL + 0.012)
            w.append(box((x, y, 0), (pw / 2 - 0.012, 0.02, 1.0), "panel" if (i + (s > 0)) % 2 else "panel2"))
            for z, h in ((0.62, 0.22), (0.12, 0.2), (-0.70, 0.24)):
                k = rng.integers(4)
                f = y - s * 0.022
                if k == 0:
                    w += [
                        box((x, f, z), (pw / 2 - 0.09, 0.006, h - 0.03), "drawer"),
                        box((x - 0.2, f - s * 0.012, z), (0.09, 0.008, 0.012), "alu"),
                    ]
                elif k == 1:
                    w += [
                        box((x - 0.12, f, z), (0.24, 0.008, 0.15), "dark"),
                        box((x - 0.12, f - s * 0.009, z), (0.215, 0.002, 0.125), "screen"),
                    ] + [
                        box((x + 0.26, f, z + 0.1 - 0.05 * j), (0.05, 0.008, 0.014), ("led", "alu", "amber")[j % 3])
                        for j in range(5)
                    ]
                elif k == 2:
                    w += [
                        f'<geom {V} type="cylinder" size="{0.05} .012" pos="{x - 0.27 + 0.18 * j} {f} {z}" euler="90 0 0" material="{"dark" if j % 2 else "alu"}"/>'
                        for j in range(4)
                    ]
                else:
                    w += [
                        box((x, f - s * 0.05, z), (pw / 2 - 0.1, 0.055, h - 0.05), "bag"),
                        box((x - 0.18, f - s * 0.107, z), (0.02, 0.003, h - 0.05), "strap"),
                        box((x + 0.18, f - s * 0.107, z), (0.02, 0.003, h - 0.05), "strap"),
                    ]
        w += [
            box((x, 0, ZB - 0.02), (pw / 2 - 0.012, 0.9, 0.02), "panel2" if i % 2 else "panel"),
            box((x, 0, ZT + 0.02), (pw / 2 - 0.012, 0.9, 0.02), "panel"),
        ]
        for s in (1, -1):
            w.append(box((x, s * 0.55, ZT - 0.005), (pw / 2 - 0.12, 0.08, 0.012), "lamp"))
    for z, y in ((ZT - 0.06, 0.84), (ZT - 0.06, -0.84)):
        w += [cap((X0, y, z), (X1, y, z), 0.018, "cable"), cap((X0, y * 0.96, z), (X1, y * 0.96, z), 0.010, "blue")]
    # far hatch
    a = np.linspace(0, 2 * math.pi, 41)
    ex = X1 - 0.03
    w.append(box((X1, 0, 0), (0.03, 1, 1.1), "panel2"))
    w += [
        box((X0, 0, 0), (0.03, 1, 1.1), "panel2"),
        f'<geom {V} type="cylinder" size=".56 .012" pos="{X0 + 0.04} 0 0" euler="0 90 0" material="drawer"/>',
    ]
    w.append(f'<geom {V} type="cylinder" size=".56 .012" pos="{X1 - 0.04} 0 0" euler="0 90 0" material="drawer"/>')
    w += [
        cap(
            (ex - 0.03, 0.62 * math.cos(p), 0.62 * math.sin(p)),
            (ex - 0.03, 0.62 * math.cos(q), 0.62 * math.sin(q)),
            0.04,
            "alu",
        )
        for p, q in zip(a, a[1:])
    ]
    w.append(f'<geom {V} type="cylinder" size=".13 .008" pos="{X1 - 0.06} 0 .18" euler="0 90 0" material="earthglow"/>')
    w += [cap((X1 - 0.09, -0.3, -0.2), (X1 - 0.09, 0.3, -0.2), 0.014, "blue")]
    return w, box


def _rail(box, name, x, side, y, z):
    color = "blue" if name.startswith("start") else "goal"
    posts = "".join(
        box((x + e * (RAIL_HALF - 0.012), side * (y + WALL) / 2, z), (0.014, (WALL - y) / 2 + 0.004, 0.012), "alu")
        for e in (1, -1)
    )
    return (
        f'<geom name="{name}" type="capsule" size="{RAIL_R} {RAIL_HALF}" pos="{x} {side * y} {z}" euler="0 90 0" material="{color}" '
        f'friction="1.2 .02 .002" condim="6"/>' + posts
    )


def build(rails, cargo=0.0, tray_x=0.0):
    """rails: name -> (x, side, outward distance, height); tray_x places the lift tray, 0 leaves it out."""
    w, box = _decor()
    w += [_rail(box, name, *place) for name, place in rails.items()]
    if tray_x:
        size = " ".join(map(str, TRAY))
        w.append(
            f'<body name="tray" mocap="true" pos="{tray_x} 0 0"><geom type="box" size="{size}" material="tray"/></body>'
        )
        w += [box((tray_x, side * (WALL - 0.015), 0), (0.03, 0.012, 1.0), "alu") for side in (1, -1)]
    spec = mujoco.MjSpec.from_string(_XML.replace("@STATIC@", "".join(w)))
    robot.attach(spec, cargo)
    return spec.compile()


_XML = """<mujoco><compiler angle="degree"/><option timestep="0.002" gravity="0 0 0" integrator="implicitfast" cone="elliptic" impratio="10"/>
<statistic extent="3" center="1 0 0"/><visual><global offwidth="1280" offheight="1024"/><map znear="0.01" zfar="30"/></visual>
<asset><texture name="env" type="skybox" builtin="gradient" rgb1=".95 .97 1" rgb2=".55 .58 .62" width="128" height="768"/>
<material name="frame" rgba=".55 .57 .6 1" roughness=".7"/><material name="panel" rgba=".86 .87 .87 1" roughness=".6"/><material name="panel2" rgba=".77 .79 .80 1" roughness=".6"/><material name="drawer" rgba=".68 .71 .74 1" roughness=".45" metallic=".2"/>
<material name="alu" rgba=".7 .72 .75 1" roughness=".35" metallic=".8"/><material name="dark" rgba=".05 .05 .06 1" roughness=".4"/><material name="screen" rgba=".10 .42 .75 1" emission="1.2"/><material name="goal" rgba=".95 .72 .02 1" roughness=".45"/><material name="tray" rgba=".80 .06 .08 1" roughness=".5"/><material name="led" rgba=".1 .8 .35 1" emission="1.5"/><material name="amber" rgba=".75 .12 .10 1" roughness=".5"/>
<material name="bag" rgba=".90 .89 .84 1" roughness=".95"/><material name="strap" rgba=".15 .2 .45 1" roughness=".9"/><material name="lamp" rgba="1 .98 .94 1" emission="5"/><material name="cable" rgba=".85 .85 .82 1" roughness=".7"/><material name="blue" rgba=".03 .22 .72 1" roughness=".45"/><material name="earthglow" rgba=".25 .55 1 1" emission="3"/>
<material name="shell" rgba=".93 .94 .95 1" roughness=".4"/></asset>
<worldbody><light pos="-0.3 0 .92" dir="0 0 -1" type="point" intensity="170" castshadow="false"/><light pos="1.3 0 .92" dir="0 0 -1" type="point" intensity="230" castshadow="false"/><light pos="3.0 0 .92" dir="0 0 -1" type="point" intensity="190" castshadow="false"/><light type="image" texture="env" intensity="21000"/>
@STATIC@
<camera name="video_wide" pos="3.95 -.60 .66" xyaxes=".27 .963 0 -.30 .084 .950" fovy="60"/><camera name="cabin" pos="3.95 -.60 .66" xyaxes=".27 .963 0 -.30 .084 .950" fovy="60"/></worldbody></mujoco>"""
