"""Download the Unitree G1 with hands (MuJoCo Menagerie, BSD-3-Clause) into station_hop/unitree_g1."""

import re
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REVISION = "98a70c569c4c1b6da467a20012f766ee1f8dc521"
SOURCE = f"https://raw.githubusercontent.com/google-deepmind/mujoco_menagerie/{REVISION}/unitree_g1/"
TARGET = Path(__file__).parent / "station_hop" / "unitree_g1"


def fetch(name):
    with urllib.request.urlopen(SOURCE + name, timeout=60) as response:
        content = response.read()
    (TARGET / name).write_bytes(content)
    return content


if __name__ == "__main__":
    (TARGET / "assets").mkdir(parents=True, exist_ok=True)
    fetch("LICENSE")
    scene = fetch("g1_with_hands.xml").decode()
    meshes = sorted(set(re.findall(r'file="([\w.-]+)"', scene)))
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(fetch, [f"assets/{mesh}" for mesh in meshes]))
    print(f"{len(meshes)} meshes in {TARGET}")
