# rl/

This is the training layer. It is not a ROS package. It runs in the Isaac container with `$ISAAC_PY` (Python 3.11, Isaac Lab 2.3.1). It follows the [Isaac Lab extension template](https://isaac-sim.github.io/IsaacLab/main/source/overview/developer-guide/template.html) layout, so the package can be installed with pip and imported.

```text
rl/
├── scripts/
│   ├── rospider_rl.sh    Container side of ./rospider rl: runs a rospider-rl script or rl/... script
│   ├── train.py          rospider-rl train.py, unmodified, with the Rsp-* tasks registered too
│   ├── eval_set.py       Stair-set evaluation that also measures leaving the set sideways
│   └── stairs_rounds.sh  Host side: stair training in rounds with evaluation and collapse rejection
└── source/rsp_rl/        Installable package (setup.py, config/extension.toml)
    └── rsp_rl/
        ├── tasks/        Rsp-Stairs-Directed-v0: rospider-rl stair task with a fixed direction
        ├── compat/       Runs third_party/rospider-rl unmodified (planned)
        ├── export/       Checkpoint → policy.onnx + policy_meta.json (planned)
        └── evaluation/   Compares results across simulations (planned)
```

Scripts under `rl/` add `rl/source/rsp_rl` and rospider-rl's `source/` to `sys.path` themselves, so the package does not need to be installed for them.

| Task | Defined in | Difference |
| --- | --- | --- |
| `Rospider-Stairs-v0` | rospider-rl | Heading target and start yaw random over ±π |
| `Rsp-Stairs-Directed-v0` | `rsp_rl/tasks/stairs_directed.py` | Heading fixed along the set, progress and heading rewards, centre-line penalty, off-course termination. Settings are `RSP_*` variables listed in the module docstring. Why: [docs/experiments/2026-11-08-stairs-training.md](../docs/experiments/2026-11-08-stairs-training.md) section 5 |

```bash
./rospider rl rl/scripts/train.py --task Rsp-Stairs-Directed-v0 --headless --num_envs 2048 ...
./rospider rl rl/scripts/eval_set.py --ckpt /home/dev/rospider/data/logs/.../model_N.pt --heading_hold
```

| Subpackage | What it will do |
| --- | --- |
| `compat` | Maps the `~/class_ws/rospider_rl` paths, selects the measured URDF (`RS_URDF`), and passes the `RS_*` environment variables through. `third_party/rospider-rl` stays unmodified. |
| `export` | Writes `policy.onnx` and `policy_meta.json`. The meta file records the observation order, joint order, action scale and control rate. |
| `evaluation` | Puts training-sim and deployment-sim results in the same table. |

Install the package inside the Isaac container:

```bash
$ISAAC_PY -m pip install -e ~/rospider/rl/source/rsp_rl
```

The reference URDF is `src/rsp_description/urdf/rospider_measured.urdf`. The original URDF (`rospider_original.urdf`) is only for comparison runs.
