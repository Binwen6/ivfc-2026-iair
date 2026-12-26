# Architecture

One call to `Agent.run_step` performs these steps:

1. Update the scene state from the sensor packets.
2. Give control to the highest-priority behavior whose trigger holds.
3. Plan with that behavior's planner and return a command.

## Perception

| Module | Role |
|---|---|
| `perception/localization.py` | Dead reckoning with gated GNSS correction |
| `perception/lidar.py` | Ground removal, clustering and tracking |
| `perception/traffic_lights.py`, `gantry.py` | Signal color in map-projected image regions, and the stop decision |
| `perception/edge_fusion.py` | Work-zone patches from LiDAR, color and road mask with a linear classifier |
| `perception/road_segmentation.py` | ONNX inference of the published YOLOP model |
| `perception/edge_camera.py`, `edge_visibility.py`, `row_history.py`, `road_evidence.py` | Supporting evidence for edges, closures and free lanes |
| `mapping/opendrive.py` | Lane graph, junctions, signals and shortest paths |

Sensor-health monitoring is in `Agent._mrm_frozen_ages`. In the code, `mrm` stands for minimum-risk maneuver, the fault pull-over.

## Planning

| Module | Role |
|---|---|
| `agent.py` (`_drive`) | Lateral offset and target speed in Frenet coordinates |
| `planning/reference_path.py` | Arc-length path and projection |
| `planning/maneuver.py` | Bay detection, two-arc templates and general Hybrid A* |
| `planning/hybrid_astar.py` | Faster Hybrid A* for passing bays with a swept-body check |
| `planning/corner_rollout.py`, `work_zone_clearance.py` | Local steering refinement and clearance in work zones |
| `planning/parking_alignment.py` | Footprint checks and short correction maneuvers |
| `planning/detour_replan.py` | Route review after a detour |

## Behaviors

| Module | Role |
|---|---|
| `behaviors/fault_pullover.py` | Fault confirmation, bay choice, stop and recovery |
| `behaviors/closure_detour.py` | Rerouting, retreat along the driven trail and rejoining |
| `behaviors/narrow_passage.py`, `passage_escape.py`, `passage_exit.py`, `meeting.py`, `turnout.py` | Detection and resolution of one-car passages |
| `behaviors/work_zone_entry.py`, `work_zone_motion.py` | Entry into a temporary lane |
| `behaviors/parking.py`, `assigned_parking.py`, `parking_maneuver.py` | Bay search, entry and exit |
| `behaviors/routing.py` | Name of the behavior in control, used for logging |

## Control

| Module | Role |
|---|---|
| `control/controllers.py` | Speed control, pure pursuit and the online steering-gain estimate |
| `control/path_follower.py` | Low-speed tracking in both gears |
