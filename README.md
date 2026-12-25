# Kinetic Gym

Coding agents write their own controllers for robots from RGB cameras and sensors while MuJoCo keeps running in real time. The simulator's verdict is the reward: 1 for success, 0 for failure. No perception modules, motion skills or reference policies are supplied.

<img width="1653" height="931" alt="ss 2026-12-06 at 17 25 01" src="https://github.com/user-attachments/assets/f429fd1b-6872-4571-9e1f-1ba569ed4737" />

Task families are built by agents in Workshop and accepted level by level by a model-free owner gate. The published release has five families with eight levels each, on Hugging Face at [`semioz/kinetic-gym-tasks`](https://huggingface.co/datasets/semioz/kinetic-gym-tasks).

Blog posts: [KineticGym](https://semioz.com/blog/kinetic-gym/) (results) and [Workshop](https://semioz.com/blog/kinetic-gym-workshop/) (how the families are built).

![Kinetic Gym architecture](assets/kinetic-gym-workshop-architecture.png)

## Evaluate

Live runs need Python 3.12+ and a Prime account with sandbox and inference access. Evaluations run with [prime-rl](https://github.com/PrimeIntellect-ai/prime-rl)'s `eval`; a CPU-only install is enough:

```sh
git clone https://github.com/PrimeIntellect-ai/prime-rl && (cd prime-rl && git submodule update --init && uv sync)
uv pip install --python prime-rl/.venv/bin/python --no-deps -e .
uv run --no-sync --project prime-rl eval @ configs/eval.toml -m <model> --run.name <name> --dry-run
```

[`eval.toml`](configs/eval.toml) runs pass@5 with three rehearsals over the published release. Each task is one (family, level, seed) episode on held-out seeds. `env.taskset.release = { revision = "<commit>" }` pins a dataset commit and checks every family's digest. `env.taskset.budget` sets the solver's turns, tokens, minutes and optionally USD; for RL, `budget_min_fraction` below 1 varies the budget across tasks. `--select.limit` runs a subset. Live runs are billable.

Report pass@k by family and level from a saved run, without starting anything:

```sh
uv run --no-sync --project prime-rl kinetic-eval-report outputs/kinetic-gym/eval/<name> --k 1 5
```

Replay chosen episodes as 1280x720 videos from their logged actions:

```sh
uv run --no-sync python scripts/replay.py outputs/kinetic-gym/eval/<run-directory> <task-id> [<task-id> ...]
```

## Train

`env.taskset.release.families = ["conveyor"]` loads a subset of the published families. `env.taskset.partial_credit` gives failed episodes `partial_credit * progress` so a model that solves nothing yet still gets a signal; it is for training only, never for benchmark numbers. Conveyor is the only published family with a progress function so far ([`kinetic_gym/progress`](kinetic_gym/progress/)).

For a text-only model, set `env.agent.harness = { id = "kinetic-gym", model_input = ["text"] }`: it is prime-agent, but sends the model no images and tells it that it can't view them.

## Episodes

The agent gets `robot.py` (`spec()`, `state()`, `image(camera)`, `act(action)`, `start()`) and `run_controller.py`, which calls its `act(obs)` from `solution.py` every control period. The scene is frozen until `start()`; after that physics runs whether or not the agent acts, and there is one scored episode. With `rehearsals = N`, the agent can first run its controller on up to N practice seeds of the same level and see each verdict, never the hidden parameters. If the session ends before the scored episode starts, the owner runs the agent's last `solution.py` once.

Each episode runs on its own Prime VM. The simulator, hidden parameters and admin token are root-only; the agent runs as the unprivileged `solver` user, reaches the robot over loopback and has no network egress. Overruns and contract faults are infrastructure errors, never failures.

All runs use `prime/semih/kinetic-gym.x86.workshop-sim:v4`, built from [`scripts/images/workshop-sim`](scripts/images/workshop-sim/Dockerfile) (MuJoCo 4, Filament on CPU Mesa/Xvfb, ffmpeg, Docker). The registry row behind the reported results is pinned as `SIM_IMAGE_*` in `kinetic_gym/qualify.py`.

## Families in progress

[`families/station-hop`](families/station-hop) is a new family that is not part of the published release yet: a Unitree G1 pulls itself off a pair of handrails in a space station, coasts in zero gravity and has to catch the next pair. The eight levels are a single hop, a staggered and shifted pair, a drifting start, three hops in a row, a pack of unknown mass, a moving tray in the way, a one-handed catch and a combination. The owner gate has not run on it. Like the published families it comes without its reference controller. Fetch the robot model (MuJoCo Menagerie, BSD-3-Clause) before loading it:

```sh
python families/station-hop/fetch_robot.py
```

## Workshop

Workshop generates new task families. It lives in [`generators/`](generators/), separate from the environment package:

```sh
uv pip install -e . -e ./generators
uv run --no-sync kinetic-workshop @ configs/workshop-conveyor.toml
```

This only prints the plan; `--execute` starts billable inference and Prime sandboxes. The pipeline is **Architect → Adversary → owner gate → Inspector → bounded repair**:

- The **Architect** writes a family plugin: `SPEC`, `sample(level, seed)`, `instruction(params)` and an `Episode` with `apply`, `advance`, `sensors` and `verdict`.
- The **Adversary** writes camera-free policies that try to pass without solving the task.
- The **owner gate** runs the reference and the blind policies on 20 seeds per level. A level qualifies when the reference succeeds at least 90% of the time and every blind policy at most 5%.
- The **Inspector** reviews a frozen snapshot with the gate report for what the gate can't check.

`roles.architect`, `roles.adversary` and `roles.inspector` set the model and harness per role, and `budget_usd` caps model spend across a build. Family configs for [conveyor](configs/workshop-conveyor.toml), [pinball](configs/workshop-pinball.toml), [marble maze](configs/workshop-marble-maze.toml), [humanoid](configs/workshop-humanoid-step-catch.toml) and [crane](configs/workshop-swinging-crane-hook.toml) are in `configs/`.

`photo` models a family on a picture of a real setup ([`workshop-photo.toml`](configs/workshop-photo.toml)): `kinetic-workshop @ configs/workshop-photo.toml --photo PATH`. Add `--goal "..."` to say what the robot should do; otherwise the Architect picks a job it sees in the photo. Workshop re-encodes it without metadata and puts it in every role's workspace. The Architect records what it read off the photo and what it assumed, since a photo shows no masses, friction or speeds, and the Inspector checks that the setup is recognizable in the scene. `assets` (`--assets DIR`) hands the Architect ready-made models to build the scene from: at most 32 MB, in formats MuJoCo loads (OBJ, STL), with a `LICENSE` file naming their sources, authors and licenses. They are used for visuals; simple geometry carries contact and mass. The result is a family modelled on the photo, not a calibrated copy of the setup. No family has been built this way yet.

Run a build on a Prime coordinator VM so it doesn't depend on your machine staying up:

```sh
uv run --no-sync kinetic-remote run conveyor -- python generators/drive.py configs/workshop-conveyor.toml
uv run --no-sync kinetic-remote status conveyor
uv run --no-sync kinetic-remote fetch conveyor outputs/kinetic-gym/workshop-conveyor
```

`kinetic-qualify --candidate PATH` runs the owner gate on its own, and `python generators/validate.py --physics --engine` checks the generator locally without model calls.

Qualification is sampled validation, not proof of physical fidelity or freedom from exploits.

## License

Apache-2.0.
