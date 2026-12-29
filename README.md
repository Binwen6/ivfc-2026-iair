# Interpretable Behavior Planning for Long-Tail Urban Driving

Binwen Liu, Tianyu He · Institute of Artificial Intelligence and Robotics, Xi'an Jiaotong University

📄 This repository contains the code for the paper **[Interpretable Behavior Planning for Long-Tail Urban Driving](https://arxiv.org/abs/2612.42854)**, arXiv:2612.42854, DOI: [10.48550/arXiv.2612.42854](https://doi.org/10.48550/arXiv.2612.42854)

🏆 **Second Prize, Intelligent Vehicle Future Challenge (IVFC) 2026**

<p align="center">
  <img src="assets/demo.webp" width="100%" alt="Demo video of the driving system">
  <br>
  <a href="https://github.com/Binwen6/ivfc-2026-iair/raw/main/assets/demo.mp4">Download the demo video with sound (720p, 10 MB)</a>
</p>

A modular driving system for rare urban situations: road closures, narrow passages, work zones, occupied parking bays, occluded pedestrians and sensor faults. A prioritized rule-based selector chooses the behavior, and an on-road or a low-speed planner carries it out. Every command can be traced to a behavior and to the constraint that set its speed.

![System overview](assets/framework.svg)

## Behaviors

| Priority | Behavior | Code |
|:---:|---|---|
| 1 | Fault pull-over and recovery | [`behaviors/fault_pullover.py`](longtail_drive/behaviors/fault_pullover.py) |
| 2 | Road-closure detour | [`behaviors/closure_detour.py`](longtail_drive/behaviors/closure_detour.py) |
| 3 | Narrow-passage standoff | [`behaviors/narrow_passage.py`](longtail_drive/behaviors/narrow_passage.py) |
| 4 | Work-zone entry | [`behaviors/work_zone_entry.py`](longtail_drive/behaviors/work_zone_entry.py) |
| 5 | Parking | [`behaviors/parking.py`](longtail_drive/behaviors/parking.py) |
| 6 | Route following | [`agent.py`](longtail_drive/agent.py) (`_drive`) |

The other parts are described in [docs/architecture.md](docs/architecture.md).

## Installation

Python 3.10 or newer. No GPU is needed.

```bash
git clone https://github.com/Binwen6/ivfc-2026-iair.git
cd ivfc-2026-iair
pip install -e ".[dev]"
python scripts/download_road_model.py
```

The last command downloads the published YOLOP road model (32 MB) to `weights/yolop-320.onnx`. Without it, work-zone detection uses LiDAR and color only.

## Usage

```python
from longtail_drive.agent import Agent

agent = Agent()
agent.reset(episode)  # sensors, OpenDRIVE map, route, task
command = agent.run_step(observation)  # steer, throttle, brake, reverse
```

[docs/interface.md](docs/interface.md) lists the fields of both dictionaries. The planners can also be used on their own:

```bash
python examples/plan_maneuvers.py
```

This draws a two-arc parking maneuver and a Hybrid A* maneuver into a passing bay.

| Variable | Meaning |
|---|---|
| `LONGTAIL_LOG_DIR` | Existing directory for `trace.jsonl`, the log of behaviors and events |
| `LONGTAIL_ROAD_MODEL` | Path of the road model, default `weights/yolop-320.onnx` |
| `LONGTAIL_EDGE_WEIGHTS` | Path of the work-zone classifier weights, default the bundled file |

## Results

Official IVFC 2026 finals, hidden map, best of two submissions: **85.50**. Each scenario has five levels, and a failed level ends the scenario.

| Scenario | Levels passed | Score |
|---|:---:|---:|
| S1 Opposing left turn | 5/5 | 78.7 |
| S2 Lane-change negotiation | 5/5 | 95.0 |
| S3 Narrow-road meeting | 4/5 | 79.0 |
| S4 Road-closure detour | 5/5 | 64.8 |
| S5 Work-zone guidance | 0/5 | 7.3 |
| S6 Alternative parking | 5/5 | 95.9 |
| S7 Localization drift | 3/5 | 61.1 |
| S8 Timing degradation | 5/5 | 95.6 |
| S9 Occluded pedestrian | 5/5 | 97.0 |
| S10 Fault stop and recovery | 5/5 | 82.5 |
| Long route (3 events passed, blocked at the fourth) | | 71.4 |

This repository is a restructured version of the submitted code. Options that were switched off in the submission have been removed. The competition simulator, maps and scenarios belong to the organizers and are not included, so the official scores cannot be reproduced from this repository alone.

## Tests

```bash
pytest
```

## Limitations

- Several constants match the competition simulator, such as signal timing, lamp geometry and the time after which the vehicle creeps forward or leaves an unreadable signal. **Do not use this code on a real vehicle.**
- Some rules apply only when the task text contains the fault instruction ("pull over") or when the route is longer than 1 km.
- Clearance in work zones, reactive oncoming traffic and transitions between events on long routes remain open problems.

Scenario labels S1 to S10 in code comments refer to the table above.

## Citation

```bibtex
@misc{liu2026longtail,
  title         = {Interpretable Behavior Planning for Long-Tail Urban Driving},
  author        = {Liu, Binwen and He, Tianyu},
  year          = {2026},
  eprint        = {2612.42854},
  archivePrefix = {arXiv},
  primaryClass  = {cs.RO},
  doi           = {10.48550/arXiv.2612.42854},
  url           = {https://arxiv.org/abs/2612.42854}
}
```

## License

[MIT](LICENSE). See [THIRD_PARTY.md](THIRD_PARTY.md) for the road model.
