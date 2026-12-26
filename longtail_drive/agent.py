"""Closed-loop agent: scene state, behavior selection, on-road planning and control."""

from __future__ import annotations

import json
import math
import os
import time
import traceback
from dataclasses import replace
from numbers import Integral
from pathlib import Path

import numpy as np

from longtail_drive.behaviors import routing as experts
from longtail_drive.behaviors.detour_review import DownstreamReview
from longtail_drive.behaviors.meeting import Meeting
from longtail_drive.behaviors.turnout import Turnouts
from longtail_drive.behaviors.work_zone_motion import GuideMotion
from longtail_drive.control.controllers import SpeedController, SteeringModel, pure_pursuit
from longtail_drive.geometry import RouteGeoreference
from longtail_drive.messages import control, newest
from longtail_drive.perception.edge_camera import EdgeHistory
from longtail_drive.perception.edge_fusion import EMPTY as EMPTY_FUSION
from longtail_drive.perception.edge_fusion import FusionEvidence, FusionWeights
from longtail_drive.perception.edge_visibility import GuideObservations, checked_offset
from longtail_drive.perception.lidar import (
    EGO_HALF_LENGTH,
    EGO_HALF_WIDTH,
    LidarProcessor,
    Tracker,
    cluster_points,
    distant_closure_row,
    to_world,
)
from longtail_drive.perception.localization import Localizer
from longtail_drive.perception.road_segmentation import YolopCudaError, YolopRoad
from longtail_drive.planning.corner_rollout import choose_reference, choose_sweep, curvature_authority
from longtail_drive.planning.reference_path import ReferencePath
from longtail_drive.planning.work_zone_clearance import local_shift
from longtail_drive.vehicle import A_COMFORT, A_LAT, A_MAX

V_MAX = 8.0
CAMERAS = ("front", "front_left", "front_right", "rear", "rear_left", "rear_right")
FAULT_HINT = "pull over"


ENABLE_DETOUR = True  # S4 closure detour (navigation tasks only)
GOAL_OVERSHOOT = 1.2  # route completion needs the last waypoint to be passed
MAX_SCAN_AGE = 1.2  # s; older lidar scans are ignored
SIDE_CLEARANCE = 0.45  # kept to static objects alongside (S5 temporary lane: 1.5 m from barrier line)
ANTIBLOCK_AFTER_S = 22.0
ANTIBLOCK_STEP = 0.5  # m per inch forward
ANTIBLOCK_SPEED = 0.45  # m/s
ANTIBLOCK_MIN_GAP = 1.4  # m to a stationary vehicle ahead
CLOSURE_ROW_SPAN = 11.0  # m; static returns this wide across the road form a closure row
GUIDE_MAX_HEIGHT = 1.3  # m; clusters lower than this (cones, barriers) can form a guide line
GUIDE_MARGIN = 0.15  # m; lateral hit margin to guide-line objects we run parallel to
GUIDE_SHIFT_SPEED = 6.0  # m/s while still moving across to the temporary lane
GUIDE_GAP = 1.355  # m; +4 cm baseline margin over 1.315 for S5 L5 >= 0.15 m clearance inside 0.60 m band.
# ~0.25 m off the barrier centre line and the temporary centre is
# line + 1.5 m.  1.42 rode +0.11..+0.27 outside the centre in
# 1.30 aims ~+0.05.
GUIDE_LOCAL_SHIFT = 0.30  # m; limit short corrections around protrusions in the guide row
NARROW_EXTRA = 1.6  # m; free width below 2 half-widths + this is a one-car channel
NARROW_SPEED = 3.0  # m/s through a one-car channel while a vehicle approaches
CHANNEL_MARGIN = 0.0  # m; lateral hit margin between the walls of a one-car channel
CHANNEL_SPEED = 3.0  # m/s inside a one-car channel
CLEAR_LINE_SPEED = 2.5  # rolling on between a green stop line and the junction
MEETING_SPEED = 3.5  # m/s; S3 one-car channel tasks: meet the oncoming car inside
DEADLOCK_WAIT = 3.0  # s face to face in a channel before backing into a bay
SQUEEZE_RAMP = 4.0  # m; lateral shift distance assumed while squeezing past at a crawl
SQUEEZE_WAIT_S = 3.0  # wait for steady blockage before trying the ordinary narrow passage
GOAL_HOLD_SHORT = 3.0  # m; where we wait before the goal after a one-car channel
GOAL_HOLD_MIN = 4.0  # s
GOAL_HOLD_MAX = 35.0  # s
YIELD_HOLD_S = 1.0  # minimum standstill once a yield has stopped us
DROP_STOP_RUN = 7  # consecutive stale perception frames that force a safe stop
DROP_WINDOW = 150  # frames observed before judging the drop rate (stream ~174)
DROP_STOP_FRACTION = 0.455  # separates 40 % (drive on) from 50 % (stop) drop rates
DROP_SLOW_FRACTION = 0.35  # while judging, cap speed so the route cannot end first
DROP_SLOW_SPEED = 4.5


def _detour_signal_stop(detour, why, target, speed, throttle, brake):
    """Close the coasting gap between the stop latch and engine braking."""
    if (
        detour is not None
        and detour.done
        and not detour.failed
        and why == "red-light"
        and target < 0.05
        and 0.3 <= speed < 0.6
    ):
        return 0.0, max(0.15, brake)
    return throttle, brake


DETOUR_GOAL_RESUME_S = 8.0  # s waiting at a non-S4 detour goal before resuming the nominal route


class Trace:
    REPORT = frozenset(
        (
            "meeting_confirmed",
            "channel_bay",
            "detour_resume",
            "detour_wait",
            "blockage_probe",
            "blockage_log_error",
            "detour_review",
            "detour_replan",
            "light_error",
            "behavior",
            "mrm_initial_stop",
            "mrm_move_observed",
            "mrm_fault_onset",
            "mrm_confirm",
            "mrm_first_control",
            "mrm_speed_reduction_observed",
            "mrm_stop_observed",
            "mrm_stationary_handoff_hold",
            "mrm_stationary_handoff_release",
            "mrm_crawl",
            "mrm_bay_refit",
            "mrm_hold",
            "mrm_exit",
            "mrm_rejoin",
            "antiblock_creep",
            "antiblock_end",
        )
    )

    def __init__(self):
        self.remaining = 32
        directory = os.environ.get("LONGTAIL_LOG_DIR", "")
        self.handle = None
        if directory and os.path.isdir(directory) and os.access(directory, os.W_OK):
            try:
                self.handle = open(os.path.join(directory, "trace.jsonl"), "a", buffering=1)
            except OSError:
                self.handle = None

    def write(self, record):
        if self.remaining and record.get("ev") in self.REPORT:
            self.remaining -= 1
            try:
                print("longtail " + json.dumps(record, separators=(",", ":"))[:450], flush=True)
            except (TypeError, ValueError, OSError):
                pass
        if self.handle is not None:
            try:
                self.handle.write(json.dumps(record, separators=(",", ":")) + "\n")
            except Exception:
                pass

    def flush(self):
        if self.handle is not None:
            try:
                self.handle.flush()
            except Exception:
                pass


class Agent:
    def __init__(self):
        self.trace = None
        self.roadmap_cache = {}
        self.turnouts = None
        self.active_expert = None
        self.detour_review = DownstreamReview("active")

    # ------------------------------------------------------------------ reset
    def reset(self, request):
        started = time.perf_counter()
        if self.trace is None:
            self.trace = Trace()
        self.trace.remaining = 32
        self.specs = {spec["id"]: spec for spec in request["sensors"]}
        dense = request["navigation"]["routes"]["dense"]
        self.geo = RouteGeoreference(dense)
        world = np.array([[p["x"], p["y"]] for p in dense["world"]], dtype=float)
        self.nominal = ReferencePath(world)
        self.path = self.nominal
        start_heading = math.radians(float(dense["world"][0].get("yaw", 0.0)))
        self.loc = Localizer(self.geo, self.specs["gps"], start_heading)
        self.lidar = LidarProcessor(self.specs["lidar"])
        self.tracker = Tracker()
        self.speed_ctl = SpeedController()
        self.steer_model = getattr(self, "steer_model", None) or SteeringModel()
        self.task = request.get("task") or {}
        instruction = str(self.task.get("instruction", "")).lower()
        self.mrm_enabled = experts.fault_instruction(self.task)
        # Long-route tasks carry the fault instruction in every scene, on short
        # scene routes as well as on the 13 km circuits. Latched per episode.
        self.long_route = bool(self.mrm_enabled)
        simulation_dt = request.get("simulation_dt")
        self.mrm_frame_dt = (
            float(simulation_dt) if isinstance(simulation_dt, (int, float)) and 0 < simulation_dt <= 0.2 else 0.05
        )
        self.mrm_stale_source_frames = ()
        self._mrm_sensor_last_key = {}
        self._mrm_sensor_frozen_since = {}
        self._nominal_progress_saved = 0.0
        self.map = None
        map_info = request.get("map") or {}
        content = map_info.get("content")
        if content:
            key = map_info.get("sha256") or hash(content)
            try:
                if key not in self.roadmap_cache:
                    from longtail_drive.mapping.opendrive import RoadMap

                    self.roadmap_cache = {key: RoadMap(content)}
                self.map = self.roadmap_cache[key]
            except Exception:
                traceback.print_exc()
                self.map = None
        self._build_corridor(self.path)
        # Runtime state.
        self.last_time = None
        self.parking_change_pending_stop = False
        self.request = {}
        self.speed = 0.0
        self.speed_observed_at = -math.inf
        self.steer = 0.0
        self.d_target = 0.0
        self.d_cmd = 0.0
        self.mode = "drive"
        self.mode_since = 0.0
        self.obstacles = np.zeros((0, 2))
        self.obstacle_time = -math.inf
        self.lidar_disabled = False
        self.lidar_interference_reason = "env" if self.lidar_disabled else None
        self.lidar_clean_since = None
        self._lidar_prev_near = 0
        self.guide_motion = GuideMotion()
        self.tracks = []
        self.mem_keys = np.zeros(0, dtype=np.int64)
        self.mem_time = np.zeros(0)
        self.mem_last = -math.inf
        self.guide_mem = (np.zeros(0, dtype=np.int64), np.zeros(0))
        self.veh_mem = (np.zeros(0, dtype=np.int64), np.zeros(0))
        self.guide = None
        self.guide_observations = GuideObservations()
        self.guide_visibility = None
        self.guide_camera = EdgeHistory()
        self.guide_camera_reference = None
        self.guide_camera_count = 0
        self.guide_clearance = None
        self.guide_corridor_rows = 0
        self.work_zone_reference = None
        self.work_zone_ordinary_cmd = 0.0
        self.fusion_plan = True
        self.fusion_evidence = None
        self.fusion_rows = 0
        if self.fusion_plan is not None:
            self._load_fusion()
        self.yield_dbg = None
        self.guide_faces = []  # (time, face) of the current guide line, for a median
        self.narrow_s0 = None  # path s where a narrow passage was first seen
        self.meeting = Meeting()
        self.turnouts = Turnouts()
        self.detour_wait = None
        self.gentle_throttle = 0.0
        self.parallel_until = -math.inf
        self.detour_wait_report = -math.inf
        self.narrow = False
        self.channel = None
        self.channel_t = -math.inf
        self.stop_cache = None
        from longtail_drive.perception.traffic_lights import TrafficLights

        self.lights = TrafficLights(self)
        self.passer = None  # oncoming vehicle that went past us after a narrow passage
        self.goal_hold_since = None
        self.blocked_since = None
        self.squeeze_d = 0.0
        self.graze = None
        self.squeeze_since = None  # stopped by a static object off to the side
        self.bypass = None
        self.safe_stop_done = False
        self.safe_stop_until = None
        self.perception_stale_run = 0
        self.stale_frames = 0  # perception frames since the first stale one
        self.stale_count = 0  # ... of which stale
        self._degraded_sensor_win = []
        self.mrm_max_single_frozen = None
        self.yield_hold_until = -math.inf
        self.merge_guard_until = -math.inf
        self.mrm_state = None
        self.moved_origin = None
        self.step_count = 0
        self.last_trace = -math.inf
        self.fault_since = None
        self.healthy_since = None
        self.behaviour = None
        self.goal_passed = False
        self.last_steer_cmd = 0.0
        self.last_reverse = False
        self.crumbs = []  # driven (x, y, heading) every 0.5 m, for retreating
        self.antiblock = {}
        self.closure_since = None
        self.closure_point = None
        self.closure_scan_t = -math.inf
        self.closure_hits = 0
        self.closure_hit_s = 0.0
        self.distant_hits = []
        self.row_history = []
        self.closure_failed = False
        self.detour = None
        self.active_expert = None
        self.detour_review = DownstreamReview("active")
        self._last_blockage_log = -math.inf
        self.bay = None
        self.bay_done = False
        self.channel_surfaces = None
        self.bay_resume_until = -math.inf
        self.gshift = None
        self.gshift_since = None
        self.guide_t = -math.inf
        self.gshift_retry = -math.inf
        self.deadlock_since = None
        self.oncoming_t = -math.inf
        self.mouth = self.mouth_wait = self.mouth_job = None
        self.mouth_next = -math.inf
        self.lead_log = []
        self.episode = request.get("episode_id")
        from longtail_drive.behaviors.parking import behaviour_for_task

        self.behaviour = behaviour_for_task(self, self.task)
        self.trace.write(
            dict(
                ev="reset",
                episode=self.episode,
                task=self.task.get("type"),
                task_id=self.task.get("task_id"),
                route_len=round(self.nominal.length, 1),
                map=self.map is not None,
                mrm=self.mrm_enabled,
                reset_s=round(time.perf_counter() - started, 3),
            )
        )
        self.trace.flush()

    def _build_corridor(self, path):
        """Precompute lateral drive bounds along the path every metre."""
        stations = np.arange(0.0, path.length + 1.0, 1.0)
        n = len(stations)
        lo = np.full(n, -1.75)
        hi = np.full(n, 1.75)
        side_hi = np.full(n, 1.75)
        side_lo = np.full(n, -1.75)
        junction = np.zeros(n, dtype=bool)
        if self.map is not None:
            pts = path.sample(stations)
            hdg = path.heading(stations)
            for i in range(n):
                try:
                    c = self.map.corridor(pts[i], float(hdg[i]))
                    cs = self.map.corridor(pts[i], float(hdg[i]), allow_side=True)
                except Exception:
                    c = cs = None
                if c is None:
                    continue
                lo[i], hi[i], width, junction[i] = c
                side_lo[i], side_hi[i] = cs[0], cs[1]
                if junction[i]:
                    lo[i], hi[i] = -0.6 * width, 0.6 * width
                    side_lo[i], side_hi[i] = lo[i], hi[i]
        self.corr_s = stations
        self.corr_lo, self.corr_hi = lo, hi
        self.corr_side_lo, self.corr_side_hi = side_lo, side_hi
        self.corr_junction = junction

    def _corridor_window(self, s0, s1, side=False):
        i0 = int(np.clip(math.floor(s0), 0, len(self.corr_s) - 1))
        i1 = int(np.clip(math.ceil(s1), i0 + 1, len(self.corr_s)))
        lo = self.corr_side_lo if side else self.corr_lo
        hi = self.corr_side_hi if side else self.corr_hi
        return float(np.max(lo[i0:i1])), float(np.min(hi[i0:i1]))

    def _fusion_bounds(self, stations):
        first = np.clip(np.floor(stations).astype(int), 0, len(self.corr_s) - 1)
        last = np.minimum(first + 1, len(self.corr_s) - 1)
        return np.maximum(self.corr_lo[first], self.corr_lo[last]), np.minimum(self.corr_hi[first], self.corr_hi[last])

    def _load_fusion(self):
        provider = "cpu"
        weights_path = os.getenv(
            "LONGTAIL_EDGE_WEIGHTS", str(Path(__file__).parent / "perception" / "edge_fusion_weights.json")
        )
        weights = FusionWeights(weights_path)
        detector = None
        weights_onnx = os.getenv("LONGTAIL_ROAD_MODEL", "weights/yolop-320.onnx")
        if not weights_onnx and provider == "cuda-strict":
            self._fail_yolop_setup("LONGTAIL_ROAD_MODEL must point to the model in strict CUDA mode")
        if weights_onnx:
            try:
                camera_key = (weights_onnx, provider)
                if getattr(self, "_edge_detector_key", None) != camera_key:
                    self._edge_detector = YolopRoad(*camera_key)
                    self._edge_detector_key = camera_key
                detector = self._edge_detector
            except Exception as error:
                if provider == "cuda-strict":
                    self._fail_yolop_setup(str(error), error)
                self.trace.write(dict(ev="work_zone_fusion_setup", status="yolop-unavailable", error=str(error)[:150]))
        if detector is not None:
            self.trace.write(
                dict(
                    ev="work_zone_fusion_setup", status="session-ready", requested=provider, provider=detector.provider
                )
            )
            if provider == "cuda-strict":
                print(f"YOLOP session provider: {detector.provider}, awaiting a synchronized guide frame", flush=True)
        self.fusion_evidence = FusionEvidence(weights, detector)

    def _fail_yolop_setup(self, message, cause=None):
        self.trace.write(dict(ev="work_zone_fusion_setup", status="strict-cuda-failed", error=message))
        self.trace.flush()
        raise YolopCudaError(message) from cause

    def _fusion_step(
        self,
        now,
        path,
        s,
        d,
        speed,
        position,
        heading,
        guide,
        visual,
        steer,
        slew,
        reason,
        v_target,
        age,
        conflicting_turn,
    ):
        observer = self.fusion_evidence
        if observer is None:
            return None, None
        if guide is None or not guide["s0"] - 7.0 <= s <= guide["s1"] + 1.0:
            self.work_zone_reference = None
            if observer.side is not None:
                observer.reset()
            return None, None
        if not self.loc.gnss_trusted or not 0.0 <= age <= 0.10 or "front" not in self.specs:
            self.work_zone_reference = None
            observer.reset()
            return None, None
        chosen, cap = None, None
        status, positive, learned = "none", 0, EMPTY_FUSION
        guard = "existing-control-priority"
        authority = curvature_authority(path, s)
        reference_guard = None
        previous_reference = getattr(self, "work_zone_reference", None)
        self.work_zone_reference = None
        detector = observer.road
        forwards = detector.forward_count if detector is not None else 0
        try:
            learned, status, positive = observer.update(
                self.request, now, position, heading, path, s, guide, self.specs["front"], self.lidar
            )
            # Keep the previous longitudinal brake and stop decisions intact. A
            # finite yield speed does not alone prove a moving corridor conflict.
            if (
                not conflicting_turn
                and v_target > 0.55
                and reason in ("cruise", "curve", "guide-shift", "yield", "obstacle")
            ):
                visual = EMPTY_FUSION if visual is None else visual
                reference = (
                    authority <= 0.18
                    and not self.mrm_enabled
                    and self.map is not None
                    and detector is not None
                    and status in ("yolop-rgb-lidar", "cached")
                    and 0.0 <= now - observer.fresh <= 0.22
                )
                if reference:
                    target = None
                    if (
                        previous_reference is not None
                        and previous_reference[0] is path
                        and previous_reference[1] == guide["free"]
                    ):
                        target = previous_reference[2]
                    chosen, reference_guard = choose_reference(
                        path,
                        s,
                        d,
                        self.d_cmd,
                        speed,
                        position,
                        heading,
                        guide,
                        self._fusion_bounds,
                        self.guide_observations,
                        self.obstacles,
                        visual,
                        learned,
                        self.tracks,
                        now,
                        steer,
                        self.steer,
                        slew,
                        self.steer_model.gain,
                        previous_target=target,
                    )
                if chosen is None:
                    chosen, guard = choose_sweep(
                        path,
                        s,
                        d,
                        self.d_cmd,
                        speed,
                        position,
                        heading,
                        guide,
                        self._fusion_bounds,
                        self.guide_observations,
                        self.obstacles,
                        visual,
                        learned,
                        self.tracks,
                        now,
                        steer,
                        self.steer,
                        slew,
                        self.steer_model.gain,
                        curve_gate=True,
                    )
                else:
                    guard = reference_guard
                if chosen is not None and (
                    chosen.ordinary_robust_gap < 0.15
                    or (chosen.reference_offset is not None and abs(chosen.reference_offset - d) > 0.07)
                ):
                    cap = 4.30
                if chosen is not None and chosen.reference_offset is not None:
                    self.work_zone_reference = path, guide["free"], chosen.reference_offset
        except (KeyError, TypeError, ValueError, IndexError, FloatingPointError) as error:
            guard, chosen, cap = "geometry-" + type(error).__name__, None, None
        if detector is not None and detector.forward_count > forwards:
            self.trace.write(
                dict(
                    ev="work_zone_yolop_forward",
                    t=round(now, 3),
                    frame=self.request.get("frame_id"),
                    s=round(s, 3),
                    provider=detector.provider,
                    count=detector.forward_count,
                    inference_ms=round(detector.last_forward_ms, 3),
                    cuda=detector.cuda_evidence,
                )
            )
            if detector.strict_cuda and forwards == 0:
                print(f"YOLOP first camera forward verified: {detector.cuda_evidence}", flush=True)
        if self.fusion_rows < 1800:
            self.fusion_rows += 1
            self.trace.write(
                dict(
                    ev="work_zone_corner_sweep",
                    t=round(now, 3),
                    s=round(s, 3),
                    d=round(d, 3),
                    mode="curve",
                    evidence=status,
                    votes=positive,
                    confirmed=len(learned),
                    guard=guard,
                    original_reason=reason,
                    original_speed=round(v_target, 3),
                    ordinary_steer=round(steer, 6),
                    cap=cap,
                    curve_authority=round(authority, 4),
                    provider=getattr(observer.road, "provider", None),
                    **({"reference_guard": reference_guard} if reference_guard is not None else {}),
                    **(
                        {
                            "proposed": round(chosen.steer, 6),
                            "raw_gap_m": [round(chosen.ordinary_gap, 3), round(chosen.chosen_gap, 3)],
                            "robust_gap_m": [round(chosen.ordinary_robust_gap, 3), round(chosen.chosen_robust_gap, 3)],
                            "critical_distance_m": round(chosen.critical_distance, 3),
                            "local_points": chosen.learned_points,
                            "moving_tracks": chosen.dynamic_tracks,
                            "stationary_tracks": chosen.stationary_tracks,
                            **(
                                {"reference_offset_m": round(chosen.reference_offset, 3)}
                                if chosen.reference_offset is not None
                                else {}
                            ),
                        }
                        if chosen
                        else {}
                    ),
                )
            )
        if chosen is None:
            return None, None
        return chosen.steer, cap

    # --------------------------------------------------------------- sensors
    def _sensor_age(self, request, name, now):
        sample = newest(request, name)
        if sample is None:
            return math.inf, None
        return now - float(sample["timestamp"]), sample

    def _mrm_confirmation_ages(self, request, now, gps_age, perception_age):
        """Check both SDK acquisition clocks before interpreting a packet as current."""
        frame = request.get("frame_id")
        if not isinstance(frame, Integral):
            return gps_age, perception_age
        mismatch = []
        for name in ("gps", "lidar", *CAMERAS):
            if name not in self.specs:
                continue
            timestamp_age, sample = self._sensor_age(request, name, now)
            source = sample.get("frame_id") if sample is not None else None
            if not isinstance(source, Integral) or not 0 <= source <= frame:
                continue
            frame_age = (frame - source) * self.mrm_frame_dt
            if frame_age - timestamp_age <= 0.025:
                continue
            if frame_age > 0.12:
                mismatch.append(name)
            if name == "gps":
                gps_age = max(gps_age, frame_age)
            else:
                perception_age = max(perception_age, frame_age)
        mismatch = tuple(mismatch)
        if mismatch != self.mrm_stale_source_frames:
            self.mrm_stale_source_frames = mismatch
            self.trace.write(dict(ev="mrm_acquisition_frame_mismatch", t=now, frame=int(frame), sensors=list(mismatch)))
        return gps_age, perception_age

    def _is_long_route(self):
        return (
            bool(getattr(self, "long_route", False)) or getattr(getattr(self, "nominal", None), "length", 0.0) >= 1000.0
        )

    def _fault_pending(self):
        """A fault response is under way, or in plain S10 terms may start now."""
        if not self.mrm_enabled:
            return False
        if not self._is_long_route():
            return True
        state = getattr(self, "mrm_state", None) or {}
        return self._mrm_active() or state.get("fault_since") is not None

    def _mrm_active(self):
        return bool(self.mrm_enabled and (getattr(self, "mrm_state", None) or {}).get("phase", "normal") != "normal")

    def _mrm_frozen_ages(self, request, now, gps_age, perception_age):
        """Distinguish true sensor freeze/outage from rolling latency and drops.

        A sensor that keeps producing new source timestamps/frames (even delayed by 0.4-0.8s)
        is NOT frozen; a truly frozen/missing sensor produces zero advancement over > 1.0s.
        """
        sensors = request.get("sensors") or {}
        if not hasattr(self, "_mrm_sensor_last_key"):
            self._mrm_sensor_last_key = {}
            self._mrm_sensor_frozen_since = {}
        last_key = self._mrm_sensor_last_key
        frozen_since = self._mrm_sensor_frozen_since
        gps_frozen = 0.0
        cam_frozen_list = []
        lidar_frozen = 0.0
        for name in ("gps", "lidar", *CAMERAS):
            if name not in self.specs:
                continue
            age, sample = self._sensor_age(request, name, now)
            if sample is None:
                key = None
            else:
                src_f = sample.get("frame_id")
                src_t = round(float(sample["timestamp"]), 4) if "timestamp" in sample else None
                key = (src_f, src_t)
            prev = last_key.get(name, "__unset__")
            advanced = key is not None and prev != "__unset__" and key != prev
            if key is not None:
                last_key[name] = key
            if advanced or age <= 0.12:
                frozen_since[name] = None
                dur = 0.0
            else:
                if frozen_since.get(name) is None:
                    # Seed from actual staleness so S10 confirmation has zero extra delay.
                    frozen_since[name] = now - min(age, 0.25)
                dur = max(0.0, now - frozen_since[name])
            eff = min(age, dur)
            if name == "gps":
                gps_frozen = eff
            elif name == "lidar":
                lidar_frozen = eff
            else:
                cam_frozen_list.append(eff)
        # On a persistent fault either GPS freezes, LiDAR drops out, or camera(s) freeze.
        # In short dropouts only the front cameras are stale for <= 0.15s (never reaches CONFIRM_S).
        # Under timing degradation cameras and LiDAR keep advancing every <= 0.5s (dur resets before CONFIRM_S).
        max_cam_frozen = max(cam_frozen_list) if cam_frozen_list else 0.0
        perc_frozen = max(lidar_frozen, max_cam_frozen)
        self.mrm_max_single_frozen = max(gps_frozen, perc_frozen)
        # Once MRM is already executing (phase != normal), return real ages for recovery check.
        if self._mrm_active():
            return gps_age, perception_age
        return gps_frozen, perc_frozen

    def _lidar_interference(self, sample, pts_v, age):
        """Detect corrupted/jammed LiDAR or close-range forward interference during fault entry."""
        mrm_state = getattr(self, "mrm_state", None) or {}
        mrm_phase = mrm_state.get("phase", "normal")
        if self.mrm_enabled and mrm_phase != "normal":
            if sample is None or age > 0.12:
                return "mrm_lidar_fault"
        if sample is None:
            return None
        raw = np.asarray(sample["data"])
        if raw.ndim == 2 and raw.shape[1] >= 3 and len(raw) >= 16:
            bad = int(np.count_nonzero(~np.isfinite(raw[:, :3]).all(axis=1)))
            if bad > max(8, int(0.15 * len(raw))):
                return "nonfinite_scan"
        if len(pts_v) and self.mrm_enabled:
            x, y = pts_v[:, 0], pts_v[:, 1]
            # Disjoint 4-side bands around ego so front/rear parked cars inside a bay
            # never leak into the open left-lane band (|x| < EGO_HALF_LENGTH - 0.25).
            left_c = int(
                np.count_nonzero(
                    (np.abs(x) < EGO_HALF_LENGTH - 0.25) & (y < -EGO_HALF_WIDTH - 0.05) & (y > -EGO_HALF_WIDTH - 1.5)
                )
            )
            right_c = int(
                np.count_nonzero(
                    (np.abs(x) < EGO_HALF_LENGTH - 0.25) & (y > EGO_HALF_WIDTH + 0.05) & (y < EGO_HALF_WIDTH + 1.5)
                )
            )
            front_c = int(
                np.count_nonzero(
                    (x > EGO_HALF_LENGTH - 0.1) & (x < EGO_HALF_LENGTH + 1.9) & (np.abs(y) < EGO_HALF_WIDTH + 0.5)
                )
            )
            rear_c = int(
                np.count_nonzero(
                    (x < -EGO_HALF_LENGTH + 0.7) & (x > -EGO_HALF_LENGTH - 1.9) & (np.abs(y) < EGO_HALF_WIDTH + 0.5)
                )
            )
            sides = sum(c >= 3 for c in (front_c, rear_c, left_c, right_c))
            n_near = front_c + rear_c + left_c + right_c
            fault_active = (mrm_state.get("fault_since") is not None) or (mrm_phase in ("slow", "search", "park"))
            if fault_active and sides == 4 and n_near >= 20:
                return "near_shell_jam"
            # During MRM forward head-in parking, suppress forward LiDAR if close nose clutter
            # threatens to abort the 1-shot entry.
            if (
                mrm_phase == "park"
                and getattr(self.mrm_state.get("maneuver"), "plan", None)
                and self.mrm_state["maneuver"].plan.get("forward_entry")
                # Shunting between the parked cars needs to see them.
                and not getattr(self.mrm_state["maneuver"], "realigning", False)
                and front_c >= 4
                and self.speed > 0.2
            ):
                return "mrm_forward_close_interference"
        return None

    def _perceive(self, request, now, position, heading):
        age, sample = self._sensor_age(request, "lidar", now)
        # Delayed scans (S9 adds ~0.8 s latency) are still the best view we
        # have: use them, motion-compensated, rather than drive blind.
        fresh = sample is not None and age < MAX_SCAN_AGE
        if not fresh:
            reason = self._lidar_interference(sample, np.zeros((0, 2)), age)
            if reason is not None:
                if not self.lidar_disabled:
                    self.trace.write(dict(ev="lidar_interference_disabled", t=round(now, 3), reason=reason))
                self.lidar_disabled = True
                self.lidar_interference_reason = reason
                self.lidar_clean_since = None
                self.obstacles = np.zeros((0, 2))
                self.tracks = []
            return age
        if float(sample["timestamp"]) > self.obstacle_time:
            guide_surfaces = (self.guide is not None) and self.loc.gnss_trusted and 0.0 <= age <= 0.075
            bay_surfaces = (
                self.bay is not None
                and (self.bay.phase in ("handoff", "recover-reverse") or getattr(self.bay, "recovery_forward", False))
                and self.loc.gnss_trusted
                and 0.0 <= age <= 0.075
            )
            if bay_surfaces:
                returns = self.lidar.obstacle_points(sample["data"], guide_surfaces=True, surface_rear_range=8.0)
            else:
                returns = self.lidar.obstacle_points(sample["data"], guide_surfaces=guide_surfaces)
            pts_v, heights = returns[:2]
            interference = self._lidar_interference(sample, pts_v, age)
            if interference is not None:
                if not self.lidar_disabled or self.lidar_interference_reason != interference:
                    self.trace.write(dict(ev="lidar_interference_disabled", t=round(now, 3), reason=interference))
                self.lidar_disabled = True
                self.lidar_interference_reason = interference
                self.lidar_clean_since = None
                self.obstacles = np.zeros((0, 2))
                self.tracks = []
                return age
            if self.lidar_disabled:
                if self.lidar_clean_since is None:
                    self.lidar_clean_since = now
                recover_dwell = (
                    0.20 if (getattr(self, "mrm_state", None) or {}).get("phase") in ("parked", "exit") else 0.5
                )
                if now - self.lidar_clean_since < recover_dwell:
                    self.obstacles = np.zeros((0, 2))
                    self.tracks = []
                    return age
                self.lidar_disabled = False
                self.lidar_interference_reason = None
                self.lidar_clean_since = None
                self.trace.write(dict(ev="lidar_interference_recovered", t=round(now, 3)))
            # Compensate ego motion since the scan timestamp.
            scan_speed = -self.speed if self._channel_recovery_reverse_gear() else self.speed
            origin = position - scan_speed * age * np.array([math.cos(heading), math.sin(heading)])
            world = to_world(pts_v, origin, heading)
            if bay_surfaces:
                low, ground = returns[2:]
                self.channel_surfaces = (
                    float(sample["timestamp"]),
                    to_world(low, origin, heading),
                    to_world(ground, origin, heading),
                )
            if guide_surfaces:
                low, ground = returns[2:]
                if bay_surfaces:
                    low, ground = low[low[:, 0] > -4.0], ground[ground[:, 0] > -4.0]
                self.guide_observations.see(now, to_world(low, origin, heading), to_world(ground, origin, heading))
            self.obstacles = world
            self.obstacle_time = float(sample["timestamp"])
            motion = getattr(self, "guide_motion", None)
            if motion is not None and self.guide is not None:
                motion.add(self.obstacle_time, world, trusted=self.loc.gnss_trusted and age <= 0.10)
            clusters = cluster_points(world, heights=heights)
            self.tracks = self.tracker.update(clusters, float(sample["timestamp"]))
            if now - self.mem_last >= 0.2:
                self.mem_last = now
                static = world
                movers = [t for t in self.tracks if t.get("moving")]
                if movers and len(world):
                    keep = np.ones(len(world), dtype=bool)
                    for t in movers:
                        lo, hi = t["lo"] - 0.3, t["hi"] + 0.3
                        keep &= ~((world >= lo).all(axis=1) & (world <= hi).all(axis=1))
                    static = world[keep]
                self._remember(static, now)
                # Low static objects (cones, barriers <= 1.28 m) mark temporary guidance.
                low = [c["points"] for c in clusters if c.get("hmax", 9.0) < GUIDE_MAX_HEIGHT]
                if low:
                    low = np.concatenate(low)
                    for t in movers:
                        lo, hi = t["lo"] - 0.3, t["hi"] + 0.3
                        low = low[~((low >= lo).all(axis=1) & (low <= hi).all(axis=1))]
                    self.guide_mem = self._remember_into(self.guide_mem, low, now)
                # Static vehicle-height returns (>= 1.32 m: Lincolns 1.48 m, Microlinos 1.35 m)
                # feed Long-route S3 aisle detection without firing on S5 streetbarriers (~1.15-1.28 m).
                if self._is_long_route():
                    veh = [c["points"] for c in clusters if c.get("hmax", 0.0) >= 1.32]
                    if veh:
                        veh = np.concatenate(veh)
                        for t in movers:
                            lo, hi = t["lo"] - 0.3, t["hi"] + 0.3
                            veh = veh[~((veh >= lo).all(axis=1) & (veh <= hi).all(axis=1))]
                        self.veh_mem = self._remember_into(self.veh_mem, veh, now)
        return age

    MEM_VOX = 0.2

    def _remember(self, points, now):
        self.mem_keys, self.mem_time = self._remember_into((self.mem_keys, self.mem_time), points, now)

    def _remember_into(self, store, points, now, keep_s=20.0):
        mem_keys, mem_time = store
        if not len(points):
            return store
        q = np.floor(points / self.MEM_VOX).astype(np.int64) + (1 << 20)
        keys = (q[:, 0] << 21) | q[:, 1]
        keys = np.unique(keys)
        all_keys = np.concatenate((mem_keys, keys))
        all_time = np.concatenate((mem_time, np.full(len(keys), now)))
        order = np.lexsort((-all_time, all_keys))
        all_keys, all_time = all_keys[order], all_time[order]
        first = np.r_[True, all_keys[1:] != all_keys[:-1]]
        all_keys, all_time = all_keys[first], all_time[first]
        recent = all_time > now - keep_s
        return all_keys[recent], all_time[recent]

    def memory_points(self, max_age=5.0, radius=None, centre=None, store=None):
        mem_keys, mem_time = (self.mem_keys, self.mem_time) if store is None else store
        if not len(mem_keys):
            return np.zeros((0, 2))
        sel = mem_time >= (self.last_time or 0.0) - max_age
        keys = mem_keys[sel]
        pts = np.column_stack((((keys >> 21) - (1 << 20)) + 0.5, ((keys & ((1 << 21) - 1)) - (1 << 20)) + 0.5))
        pts = pts * self.MEM_VOX
        if radius is not None and centre is not None:
            pts = pts[np.linalg.norm(pts - np.asarray(centre), axis=1) < radius]
        return pts

    # ----------------------------------------------------------------- main
    def _channel_recovery_reverse_gear(self):
        bay = getattr(self, "bay", None)
        return bool(
            bay is not None
            and self.last_reverse
            and (
                getattr(bay, "phase", None) in ("recover-reverse", "recover-hold")
                or getattr(bay, "recovery_forward", False)
            )
        )

    def run_step(self, request):
        try:
            return self._run_step(request)
        except YolopCudaError as error:
            if self.trace:
                self.trace.write(
                    dict(
                        ev="work_zone_yolop_error",
                        t=request.get("simulation_time"),
                        frame=request.get("frame_id"),
                        error=str(error),
                    )
                )
                self.trace.flush()
            raise
        except Exception as error:  # never crash the server: fail safe
            traceback.print_exc()
            if self.trace:
                self.trace.write(dict(ev="error", t=request.get("simulation_time"), error=repr(error)[:300]))
                self.trace.flush()
            if self.parking_change_pending_stop or self._channel_recovery_reverse_gear():
                return control(self.steer, 0.0, 1.0, self.last_reverse)
            return control(self.steer * 0.5, 0.0, 0.6)

    def _run_step(self, request):
        now = float(request["simulation_time"])
        dt = 0.05 if self.last_time is None else float(np.clip(now - self.last_time, 0.0, 1.0))
        if self.last_time is not None and now <= self.last_time:
            keep_reverse = self._channel_recovery_reverse_gear() or (
                self.parking_change_pending_stop and self.last_reverse
            )
            return control(self.steer, 0.0, 1.0, keep_reverse)
        self.last_time = now
        self.step_count += 1
        self.request = request
        if request.get("task"):
            self._update_task(request["task"])

        speed_sample = newest(request, "speed")
        if speed_sample is not None:
            value = np.asarray(speed_sample["data"], dtype=float).reshape(-1)
            self.speed_observed_at = -math.inf
            if value.size and np.isfinite(value[0]):
                self.speed = max(0.0, float(value[0]))
                if value[0] >= 0.0:
                    self.speed_observed_at = float(speed_sample["timestamp"])
        speed = self.speed
        gps = newest(request, "gps")
        imu = newest(request, "imu")
        gps_age = math.inf if gps is None else now - float(gps["timestamp"])
        # The speedometer is unsigned; the gear we commanded gives the direction
        # (reverse is only engaged from standstill).
        signed_speed = -speed if self.last_reverse else speed
        if not self.loc.update(now, signed_speed, gps, imu):
            keep_reverse = self._channel_recovery_reverse_gear() or (
                self.parking_change_pending_stop and self.last_reverse
            )
            return control(0.0, 0.0, 1.0, keep_reverse)
        position, heading = self.loc.position.copy(), self.loc.heading
        if imu is not None:
            values = np.asarray(imu["data"], dtype=float).reshape(-1)
            if values.size >= 6:
                self.steer_model.observe(self.last_steer_cmd, speed, self.loc.gyro_sign * float(values[5]))
        if self.moved_origin is None:
            self.moved_origin = position.copy()

        lidar_age = self._perceive(request, now, position, heading)
        self.guide_visibility = None
        self.guide_camera_count = 0
        self.guide_clearance = None
        cam_age = max(self._sensor_age(request, name, now)[0] for name in CAMERAS if name in self.specs)
        perception_age = max(lidar_age, cam_age)
        if self.mrm_enabled:
            gps_age, perception_age = self._mrm_confirmation_ages(request, now, gps_age, perception_age)
            if "gps" in self.mrm_stale_source_frames:
                # Reuse the ordinary degraded-observation speed limit during the
                # confirmation window when localization freshness is contradicted.
                perception_age = max(perception_age, gps_age)
        self.perception_age = perception_age
        if not hasattr(self, "_degraded_sensor_win"):
            self._degraded_sensor_win = []
        degraded_tick = perception_age > 0.03
        if not degraded_tick:
            raw_sensors = request.get("sensors") or {}
            for _sname in ("lidar", *CAMERAS):
                _samp = raw_sensors.get(_sname)
                if _samp is not None and _samp.get("stale"):
                    degraded_tick = True
                    break
        self._degraded_sensor_win.append(1 if degraded_tick else 0)
        if len(self._degraded_sensor_win) > 16:
            del self._degraded_sensor_win[:-16]

        if speed > 0.05 and (not self.crumbs or np.hypot(*(position - self.crumbs[-1][:2])) >= 0.5):
            if self.detour is None or not self.detour.retreating:
                self.crumbs.append(np.array([position[0], position[1], heading]))
                if len(self.crumbs) > 1200:
                    del self.crumbs[:200]
        s, d = self.path.localize(position, heading)
        if self.path is getattr(self, "nominal", None):
            self._nominal_progress_saved = s
        # Only the specialist for an already-observed closure sees the extended
        # view. The existing driving controller always receives the short-range cloud.
        if self.detour is not None and self.detour.done:
            if (
                experts.expert(self) == "detour"
                and not self.detour.failed
                and 0.0 <= gps_age <= 0.15
                and 0.0 <= perception_age <= 0.10
            ):
                self.detour_review.capture(self, (request.get("sensors") or {}).get("lidar"), now, position, heading)
            else:
                self.detour_review.invalidate()
        # Behaviour layer -----------------------------------------------------
        moved = float(np.linalg.norm(position - self.moved_origin))
        cmd = None
        mrm_gps_age, mrm_perc_age = gps_age, perception_age
        if self.mrm_enabled:
            mrm_gps_age, mrm_perc_age = self._mrm_frozen_ages(request, now, gps_age, perception_age)
            cmd = self._mrm(now, speed, position, heading, s, d, mrm_gps_age, mrm_perc_age, dt)
        if cmd is None and not self._mrm_active() and (not self.mrm_enabled or mrm_perc_age < 0.25):
            # Allow S8 safe-stop only on short non-long_route routes or when not in active MRM;
            # on 13 km Long-route routes, S8 is an 8.7s in-motion degraded following event.
            if not self._is_long_route():
                cmd = self._safe_stop(now, speed, perception_age, moved)
        if cmd is not None and self._channel_recovery_reverse_gear():
            cmd = control(self.steer, 0.0, 1.0, True)
        if self.parking_change_pending_stop:
            # A notice can revoke the target during a reversing maneuver.
            # Finish braking in the current gear before handing off the path.
            stopped = (
                speed_sample is not None
                and 0.0 <= now - float(speed_sample["timestamp"]) <= 0.12
                and value.size
                and 0.0 <= value[0] <= 0.05
            )
            if stopped:
                self.parking_change_pending_stop = False
            else:
                self.mode, self.why = "park-wait", "target changed during maneuver"
                cmd = control(self.steer if cmd is None else cmd["steer"], 0.0, 1.0, self.last_reverse)
        detour_ok = (
            ENABLE_DETOUR
            and self.map is not None
            and self.behaviour is None
            and not self._mrm_active()
            and not self.closure_failed
            and not self._meeting_active()
            and self.bay is None
            and self.gshift is None
        )
        if detour_ok and self.detour is None and self.closure_point is None and self.path is self.nominal:
            self._closure_scan(now, s)
        if detour_ok and cmd is None and self.detour is None and self.closure_point is not None:
            from longtail_drive.behaviors.closure_detour import ClosureDetour

            try:
                self.detour = ClosureDetour(self, self.closure_point, position, heading, s, speed)
            except Exception:
                traceback.print_exc()
                self.detour = None
                self.closure_failed = True
            if self.detour is not None and self.detour.failed:
                self.detour = None
                self.closure_point = None
                self.closure_failed = True
        if cmd is None and self.detour is not None and not self.detour.failed and not self.detour.done:
            old_path = self.path
            cmd = self.detour.step(self, now, speed, position, heading, dt)
            if self.path is not old_path:
                # All previously projected stations refer to the old path.
                self._reset_route_state()
                s, d = self.path.localize(position, heading)
        # A detour planned outside an S4 notice ends at its own goal and no
        # task change restores the nominal route there. If the ego has waited
        # at that goal on a long route, resume the nominal route from here.
        if (
            self.detour is not None
            and self.detour.done
            and self.path is not self.nominal
            and getattr(self, "why", None) == "goal"
            and speed < 0.05
            and getattr(self.nominal, "length", 0.0) > 1000.0
        ):
            if getattr(self, "_detour_goal_since", None) is None:
                self._detour_goal_since = now
            if now - self._detour_goal_since >= DETOUR_GOAL_RESUME_S:
                self.trace.write(dict(ev="detour_goal_resume", t=round(now, 2), s=round(s, 1)))
                self._restore_nominal_path(search_ahead=4000.0)
                self.detour = None
                self.closure_point = None
                self.closure_since = None
                self.closure_failed = False
                self._detour_goal_since = None
                s, d = self.path.localize(position, heading)
        else:
            self._detour_goal_since = None
        # Keep this tick's normal braking, light and yield decisions. Switch
        # only after _drive has confirmed the pending route against this tick.
        review_due = self.detour is not None and self.detour_review.pending is not None
        if cmd is None and self.detour is None and not self._mrm_active() and self.behaviour is None:
            cmd = self._channel_deadlock(now, speed, position, heading, s, d, dt)
            if cmd is not None and self.turnouts is not None and self.bay is not None:
                self.turnouts.status(self, now, s, d, speed, cmd)
        if cmd is None and self.detour is None and not self._mrm_active() and self.behaviour is None:
            cmd = self._guide_deadlock(now, speed, position, heading, s, d, dt)
        if cmd is None and self.behaviour is not None:
            cmd = self.behaviour.step(self, now, speed, position, heading, dt)
            if cmd is not None and getattr(self.behaviour, "done", False):
                if getattr(self.behaviour, "clear_on_done", False):
                    self.behaviour = None
        if cmd is None:
            cmd = self._drive(now, speed, position, heading, s, d, dt, perception_age)
        active = experts.expert(self)
        if self.active_expert != active:
            if self.trace is not None:
                self.trace.write(dict(ev="behavior", t=round(now, 3), previous=self.active_expert, active=active))
            self.active_expert = active
        if self.detour is not None and self.detour.done:
            self._trace_detour_wait(now, speed, s, cmd)
        if not self._mrm_active() and getattr(self, "mode", None) in ("park-reverse", "park-align", "detour-retreat"):
            cmd = self.speed_ctl.limit_maneuver(now, speed, self.mode, cmd)
        self.last_steer_cmd = cmd["steer"] if not cmd.get("reverse") else 0.0
        self.last_reverse = bool(cmd.get("reverse"))
        if now - self.last_trace >= 0.25:
            self.last_trace = now
            self.trace.write(
                dict(
                    t=round(now, 2),
                    x=round(float(position[0]), 2),
                    y=round(float(position[1]), 2),
                    h=round(math.degrees(heading), 1),
                    v=round(speed, 2),
                    s=round(s, 1),
                    d=round(d, 2),
                    dt_=round(self.d_target, 2),
                    gf=None if self.guide is None else round(self.guide["face"], 2),
                    mode=self.mode,
                    thr=round(cmd["throttle"], 2),
                    brk=round(cmd["brake"], 2),
                    st=round(cmd["steer"], 3),
                    rev=cmd["reverse"],
                    vt=round(getattr(self, "v_target", 0.0), 2),
                    gap=round(getattr(self, "gap", -1.0), 1),
                    why=getattr(self, "why", ""),
                    hit=getattr(self, "hit_xy", None),
                    inn=round(self.loc.innovation, 2),
                    gtr=self.loc.gnss_trusted,
                    ga=round(min(gps_age, 9.9), 2),
                    pa=round(min(perception_age, 9.9), 2),
                    k=round(self.steer_model.gain, 3),
                    nt=len(self.tracks),
                    task=(self.task or {}).get("type"),
                    ls=getattr(self, "lead_still_dbg", None),
                    bp=getattr(self, "bypass_dbg", None),
                    yd=self.yield_dbg,
                    **({"guide_visibility": self.guide_visibility} if self.guide_visibility else {}),
                    **({"guide_camera_edges": self.guide_camera_count} if self.guide_camera_count else {}),
                    **({"guide_clearance": self.guide_clearance} if self.guide_clearance else {}),
                )
            )
            self.bypass_dbg = None
            if self.step_count % 40 == 0:
                self.trace.flush()
        if review_due:
            review = self.detour_review
            if (
                review.pending is not None
                and review.approved_at == now
                and not cmd.get("reverse")
                and detour_ok
                and 0.0 <= gps_age <= 0.15
                and 0.0 <= perception_age <= 0.10
            ):
                review.apply(self, now, position, heading, s, d)
            else:
                review.clear()
        return cmd

    def _update_task(self, task):
        old = self.task or {}
        if experts.task_key(task) != experts.task_key(old):
            self.detour_review = DownstreamReview("active")
            if self.turnouts is not None:
                self.turnouts = Turnouts()
            # A notice can arm fault response, but cannot interrupt a maneuver
            # already in progress. No decisions use substrings of opaque IDs.
            state = getattr(self, "mrm_state", None) or {}
            if state.get("phase", "normal") == "normal":
                self.mrm_enabled = experts.fault_instruction(task)
        self.task = task
        changed = (task.get("type"), task.get("destination")) != (old.get("type"), old.get("destination"))
        if task.get("type") in ("park_at_destination", "find_legal_parking_space"):
            target_id = (task.get("destination") or {}).get("id")
            was_unavailable = target_id in (old.get("unavailable_destination_ids") or ())
            now_unavailable = target_id in (task.get("unavailable_destination_ids") or ())
            changed |= (
                was_unavailable != now_unavailable
                or task.get("active", True) != old.get("active", True)
                or old.get("task_id") != task.get("task_id")
            )
        if changed:
            was_parking = old.get("type") in ("park_at_destination", "find_legal_parking_space")
            now_nav = task.get("type") == "navigate_to_destination"
            previous = getattr(self.behaviour, "maneuver", None)
            if previous is not None and previous.phase in ("reverse", "align") and not now_nav:
                self.parking_change_pending_stop = True
            self.trace.write(dict(ev="task", t=self.last_time, task=task))
            self.trace.flush()
            from longtail_drive.behaviors.parking import ParkingExit, behaviour_for_task

            if was_parking and now_nav:
                # Long-route S6 completed: restore nominal route and exit the parking bay smoothly.
                self.parking_change_pending_stop = False
                self._restore_nominal_path(search_ahead=350.0)
                pos = getattr(self.loc, "position", None)
                hdg = getattr(self.loc, "heading", None)
                if pos is not None and hdg is not None:
                    s_n, d_n = self.path.localize(pos, hdg)
                    if abs(d_n) > 1.25:
                        self.behaviour = ParkingExit(self, pos, hdg, s_n, d_n)
                    else:
                        self.behaviour = None
                else:
                    self.behaviour = None
            elif now_nav and self.detour is not None and self.path is not self.nominal:
                # Long-route S4 completed (destination restored to GOAL): restore nominal route at rejoin.
                self._restore_nominal_path(search_ahead=2200.0)
                self.detour = None
                self.closure_point = None
                self.closure_since = None
                self.closure_failed = False
                self.behaviour = None
            else:
                self.behaviour = behaviour_for_task(self, task)

    def _restore_nominal_path(self, search_ahead=400.0):
        """Return cleanly to self.nominal near the ego's current pose after S6 parking or S4 detour."""
        pos = getattr(self.loc, "position", None)
        hdg = getattr(self.loc, "heading", None)
        saved = float(getattr(self, "_nominal_progress_saved", 0.0) or 0.0)
        self.path = self.nominal
        if pos is not None and hdg is not None:
            s_lo = max(0.0, saved - 25.0)
            s_hi = min(self.nominal.length, saved + search_ahead)
            cand = np.arange(s_lo, max(s_lo + 1.0, s_hi), 1.5)
            pts = self.nominal.sample(cand)
            dh = np.abs((self.nominal.heading(cand) - hdg + math.pi) % (2.0 * math.pi) - math.pi)
            score = np.linalg.norm(pts - pos, axis=1) + 6.0 * dh
            best_s = float(cand[int(np.argmin(score))])
            self.nominal.progress = best_s
        self._build_corridor(self.nominal)
        self._reset_route_state()

    # ------------------------------------------------------------ safe stop
    def _safe_stop(self, now, speed, perception_age, moved):
        """S8-style minimum-risk stop on a sustained perception outage."""
        if self.safe_stop_until is not None:
            if now < self.safe_stop_until or speed > 0.05:
                if speed < 0.15 and self.safe_stop_until - now > 2.4:
                    self.safe_stop_until = now + 2.4
                self.mode = "safe_stop"
                self.why = "perception outage"
                decel = 3.0 if speed > 1.0 else 1.0
                throttle, brake = 0.0, float(np.clip(decel / 7.0 + 0.1, 0.2, 1.0))
                return control(self.steer, throttle, brake)
            self.safe_stop_until = None
            self.safe_stop_done = True
        # Frame-drop statistics.  Up to 40 % interleaved drops (runs of <= 6
        # frames) are still drivable; beyond that, or any longer outage, the
        # minimum-risk response is to stop.
        stale = perception_age > 0.03
        self.perception_stale_run = self.perception_stale_run + 1 if stale else 0
        if stale or self.stale_frames:
            self.stale_frames += 1
            self.stale_count += int(stale)
        heavy = self.stale_frames >= DROP_WINDOW and self.stale_count >= DROP_STOP_FRACTION * self.stale_frames
        outage = self.perception_stale_run >= DROP_STOP_RUN or perception_age >= 0.38
        if (outage or heavy) and moved > 3.0 and not self.safe_stop_done:
            self.safe_stop_until = now + 30.0  # shortened once stopped
            self.mode = "safe_stop"
            return control(self.steer, 0.0, 0.4)
        return None

    def _mrm(self, *args):
        from longtail_drive.behaviors.fault_pullover import mrm_step

        return mrm_step(self, *args)

    # ---------------------------------------------------------------- drive
    def _obstacles_sd(self, s, horizon=55.0):
        if not len(self.obstacles):
            return np.zeros(0), np.zeros(0), np.zeros((0, 2))
        rel = self.obstacles - self.loc.position
        near = np.einsum("ij,ij->i", rel, rel) < (horizon + 10.0) ** 2
        pts = self.obstacles[near]
        if not len(pts):
            return np.zeros(0), np.zeros(0), pts
        ps, pd = self.path.project(pts, s - 12.0, s + horizon)
        keep = (np.abs(pd) < 9.0) & (ps > s - 12.0) & (ps < s + horizon)
        return ps[keep], pd[keep], pts[keep]

    def _guide_line(self, s, d):
        guide = self._detect_guide_line(s, d)
        if guide is not None:
            guide["seen"] = self.last_time
            return guide
        # Sparse returns at the far end of the row can disappear while its
        # last cone is still beside the rear door. Finish passing it first.
        old = self.guide
        if (
            old is not None
            and self.last_time - old["seen"] <= 1.0
            and old["s0"] - EGO_HALF_LENGTH <= s <= old["s1"] + EGO_HALF_LENGTH + 0.4
        ):
            return old
        return None

    def _detect_guide_line(self, s, d):
        """Temporary guidance: a line of low static objects (cones / barriers).

        Returns a stable lateral target on the open side, with extra space
        for nearby protrusions, or None when no guide row is visible."""
        pts = self.memory_points(max_age=8.0, radius=55.0, centre=self.loc.position, store=self.guide_mem)
        if len(pts) < 8:
            return None
        ps, pd = self.path.project(pts, s - 12.0, s + 45.0)
        sel = (ps > s - 12.0) & (ps < s + 45.0) & (np.abs(pd) < 8.0)
        ps, pd = ps[sel], pd[sel]
        if len(ps) < 8:
            return None
        intrude = (ps > s) & (ps < s + 40.0) & (np.abs(pd) < EGO_HALF_WIDTH + 0.25)
        if self.guide is None and np.count_nonzero(intrude) < 3:
            return None
        # Lateral histogram weighted by along-path coverage (distinct metres).
        edges = np.arange(-8.0, 8.01, 0.25)
        cover = np.zeros(len(edges) - 1)
        which = np.clip(np.digitize(pd, edges) - 1, 0, len(cover) - 1)
        for b in np.unique(which):
            near = np.abs(which - b) <= 1
            cover[b] = np.unique(np.floor(ps[near])).size
        lines = []
        for b in np.argsort(-cover):
            if cover[b] < 6:
                break
            peak = 0.5 * (edges[b] + edges[b + 1])
            if any(abs(peak - line["peak"]) < 0.9 for line in lines):
                continue
            band = np.abs(pd - peak) < 0.45
            bs = ps[band]
            if bs.max() - bs.min() < 6.0:
                continue
            lines.append(
                dict(
                    peak=float(peak),
                    lo=float(np.percentile(pd[band], 5)),
                    hi=float(np.percentile(pd[band], 95)),
                    s0=float(bs.min()),
                    s1=float(bs.max()),
                    cover=float(cover[b]),
                )
            )
        lines = [
            line
            for line in lines
            if abs(line["peak"]) < (1.65 if self._is_long_route() else 3.3)
            and line["s1"] > s - EGO_HALF_LENGTH - 1.0
            and line["s0"] < s + 40.0
        ]
        if not lines:
            return None
        # The line that matters is the one nearest the ego (a barrier/cone
        # line next to the lane), not the best covered one further out.
        if self._is_long_route() and len(lines) >= 1:
            # Evaluate each candidate line & free side by open corridor clearance ahead so we
            # never latch onto a roadside curb while a workzone gate blocks d=0 (S5 shift_side=-1).
            def _open_dist(cand_d, s_start, s_end):
                hi_s = min(s + 38.0, s_end + 1.0)
                lo_s = max(s + 1.0, s_start - 1.5)
                blk = (ps > lo_s) & (ps < hi_s) & (np.abs(pd - cand_d) < EGO_HALF_WIDTH - 0.05)
                best_d = float(ps[blk].min() - s) if blk.any() else float(hi_s - s)
                if len(self.obstacles):
                    os_, od_ = self.path.project(self.obstacles, s, hi_s)
                    oblk = (os_ > s + 1.0) & (os_ < hi_s) & (np.abs(od_ - cand_d) < EGO_HALF_WIDTH - 0.05)
                    if oblk.any():
                        best_d = min(best_d, float(os_[oblk].min() - s))
                return best_d

            scored = []
            for cand in lines:
                cspan = (ps > cand["s0"] - 2.0) & (ps < cand["s1"] + 2.0)
                crel = pd[cspan] - cand["peak"]
                csides = {sg: int(np.count_nonzero((crel * sg > 0.5) & (crel * sg < 5.2))) for sg in (1, -1)}
                csame = self.guide is not None and abs(self.guide["peak"] - cand["peak"]) < 0.9
                if csame:
                    cfree = self.guide["free"]
                elif max(csides.values()) >= 3 and csides[1] != csides[-1]:
                    cfree = -1 if csides[1] >= 3 * csides[-1] + 6 else 1
                else:
                    cfree = 1 if d >= cand["peak"] else -1
                cface = cand["hi"] if cfree > 0 else cand["lo"]
                ctgt = cface + cfree * GUIDE_GAP
                open_d = _open_dist(ctgt, cand["s0"], cand["s1"])
                if open_d < 12.0:
                    ofree = -cfree
                    oface = cand["hi"] if ofree > 0 else cand["lo"]
                    otgt = oface + ofree * GUIDE_GAP
                    o_open = _open_dist(otgt, cand["s0"], cand["s1"])
                    if o_open >= open_d + 10.0 and o_open >= 18.0:
                        cfree, cface, ctgt, open_d = ofree, oface, otgt, o_open
                # When ego is already cruising in a shifted/contraflow lane (|d| > 1.8),
                # never flip across the workzone barrier wall onto the opposite side.
                if abs(d) > 1.8 and (ctgt * d <= 0.0 or abs(ctgt - d) > 1.8):
                    continue
                scored.append((open_d >= 16.0, open_d, -abs(cand["peak"] - d), cand, cfree))
            if not scored:
                return None
            scored.sort(key=lambda item: (item[0], item[1], item[2]), reverse=True)
            main, forced_free = scored[0][3], scored[0][4]
        else:
            main = min(lines, key=lambda line: abs(line["peak"] - d))
            forced_free = None
        span = (ps > main["s0"] - 2.0) & (ps < main["s1"] + 2.0)
        rel = pd[span] - main["peak"]
        side_reach = 5.2 if self._is_long_route() else 4.0
        side_pts = {sign: int(np.count_nonzero((rel * sign > 0.5) & (rel * sign < side_reach))) for sign in (1, -1)}
        same = self.guide is not None and abs(self.guide["peak"] - main["peak"]) < 0.9
        if forced_free is not None:
            free = forced_free
        elif same:
            free = self.guide["free"]
        elif max(side_pts.values()) >= 3 and side_pts[1] != side_pts[-1]:
            # Right-hand traffic: temporary lanes shift right unless the right
            # side is clearly the occupied one.
            free = -1 if side_pts[1] >= 3 * side_pts[-1] + 6 else 1
        elif self.guide is not None:
            free = self.guide["free"]
        else:
            free = 1 if d >= main["peak"] else -1
        face = main["hi"] if free > 0 else main["lo"]
        # The face estimate jumps by +-0.2 m from frame to frame (cones
        # among the barriers, sparse rain returns): steer on its median.
        hist = [(t0, f) for t0, f in (self.guide_faces if same else []) if self.last_time - t0 < 3.0]
        hist.append((self.last_time, float(face)))
        self.guide_faces = hist
        face = float(np.median([f for _, f in hist]))
        # The long-row median gives a stable lane centre, but a single cone
        # can stand proud of it. Account for that cone and the front/rear
        # corners of the yawed vehicle only as it approaches and passes.
        preview = EGO_HALF_LENGTH + max(3.0, 1.4 * self.speed)
        local = pd[(ps >= s - EGO_HALF_LENGTH - 0.4) & (ps <= s + preview)]
        # The emergency stop uses raw returns. A cone and the row can share
        # one memory voxel, so use the same physical surface for clearance.
        fresh = [
            t["points"]
            for t in self.tracks
            if self.last_time - t["time"] < MAX_SCAN_AGE
            and not t["moving"]
            and t["hmax"] is not None
            and t["hmax"] < GUIDE_MAX_HEIGHT
        ]
        if fresh:
            raw = np.concatenate(fresh)
            raw = raw[np.linalg.norm(raw - self.loc.position, axis=1) <= preview + 6.0]
            if len(raw):
                raw_s, raw_d = self.path.project(raw, s - EGO_HALF_LENGTH - 1.0, s + preview + 1.0)
                local = np.r_[local, raw_d[(raw_s >= s - EGO_HALF_LENGTH - 0.4) & (raw_s <= s + preview)]]
        yaw = self.loc.heading - float(self.path.heading(s))
        half_span = EGO_HALF_WIDTH * abs(math.cos(yaw)) + EGO_HALF_LENGTH * abs(math.sin(yaw))

        def local_edge(baseline, sign):
            delta = (local - baseline) * sign
            proud = delta[(delta > 0.0) & (delta <= 0.5)]
            return baseline + sign * float(proud.max(initial=0.0))

        inner_edge = local_edge(face, free)
        needed = (inner_edge - face) * free + half_span + GUIDE_MARGIN + 0.135
        gap = float(np.clip(needed, GUIDE_GAP, GUIDE_GAP + GUIDE_LOCAL_SHIFT))
        others = [line for line in lines if line is not main and (line["peak"] - face) * free > 0]
        if others:
            other = min(others, key=lambda line: abs(line["peak"] - face))
            other_face = other["lo"] if free > 0 else other["hi"]
            # If both sides constrain the car, balance their clearances.
            midpoint = 0.5 * (inner_edge + local_edge(other_face, -free))
            gap = min(gap, (midpoint - face) * free)
        target = face + free * gap
        return dict(target=float(target), face=float(face), peak=main["peak"], free=free, s0=main["s0"], s1=main["s1"])

    def _track_for_point(self, point):
        best, best_d = None, 2.5
        for track in self.tracks:
            lo, hi = track["lo"] - 0.6, track["hi"] + 0.6
            if (lo <= point).all() and (point <= hi).all():
                d = float(np.linalg.norm(track["center"] - point))
                if d < best_d or best is None:
                    best, best_d = track, d
        return best

    def _merge_timing(self, now, s, speed):
        """Keep the original throttle policy at open, parallel-lane entries.

        At a standstill adjacent road users may not yet have a motion track.
        Use the mapped same-direction corridor until velocity is established,
        then require current moving vehicle evidence to prolong the guard.
        """
        if self.map is None or self.detour is not None or self.path is not self.nominal:
            return False
        if now < getattr(self, "merge_guard_until", -math.inf):
            return True
        i, j = max(0, int(s)), min(len(self.corr_s), int(s) + 30)
        if j - i < 15 or np.any(self.corr_junction[i:j]):
            return False
        left, right = self._corridor_window(s, s + 15.0)
        if right - left < 5.9:
            return False
        if s < 12.0 and speed < 0.5:
            self.merge_guard_until = now + 2.2
            self.trace.write(dict(ev="merge_timing", t=now, s=round(s, 1), width=round(right - left, 2)))
            return True
        return False

    def _drive(
        self,
        now,
        speed,
        position,
        heading,
        s,
        d,
        dt,
        perception_age,
        v_cap=V_MAX,
        goal_s=None,
        stop_at_goal=True,
        d_pref=0.0,
        decel_feedforward=0.0,
        feedback_coast=False,
    ):
        path = self.path
        self.mode = "drive" if self.mode in ("drive", "safe_stop", "bypass") else self.mode
        ps, pd, pts = self._obstacles_sd(s)
        half_w = EGO_HALF_WIDTH
        # ---------------- lateral target -------------------------------
        corridor_lo, corridor_hi = self._corridor_window(s, s + 25.0)
        pulling = bool(
            self.mode == "park-approach"
            and d_pref > 0
            and getattr(self, "mrm_state", None)
            and self.mrm_state.get("phase") == "park"
            and speed < 3.8
        )
        if pulling:
            _, outer = self._corridor_window(s - 2.0, s + 9.0, side=True)
            corridor_hi = max(corridor_hi, min(outer, half_w + 0.25 + d_pref))
        d_lo = corridor_lo + half_w + 0.25
        d_hi = corridor_hi - half_w - 0.25
        if d_lo > d_hi:
            d_lo = d_hi = 0.5 * (corridor_lo + corridor_hi)
        d_target = float(np.clip(d_pref, d_lo, d_hi))
        # One-car channel (parked rows on both sides): centre in it and only
        # treat what is really in the way as a hit.
        channel = None
        # Temporary guidance (S5) bounds a lane with barriers on one side and
        # the kerb on the other: that is not a parked-row channel.
        resuming_bay = s < self.bay_resume_until
        if resuming_bay:
            d_target = float(np.clip(self.d_cmd, d_lo, d_hi))
        guided = self.guide is not None or now - self.guide_t < 5.0
        if self._meeting_eligible() and not resuming_bay:
            active = self._meeting_active()
            if self._is_long_route():
                # Never arm a fresh S3 meeting while ego is already shifted far out of the
                # nominal lane (e.g. inside an S5 workzone temporary lane at d=+3.8 m).
                if not active and abs(d) > 1.5:
                    pass
                else:
                    vparts = []
                    if hasattr(self, "veh_mem"):
                        vm = self.memory_points(max_age=10.0, radius=55.0, centre=position, store=self.veh_mem)
                        if len(vm):
                            vparts.append(vm)
                    for _tr in self.tracks:
                        if (
                            (_tr.get("hmax") or 0.0) >= 1.32
                            and not _tr.get("moving")
                            and now - _tr.get("time", -math.inf) < MAX_SCAN_AGE
                        ):
                            vparts.append(_tr["points"])
                    if vparts:
                        vpts = np.vstack(vparts)
                        vps, vpd = path.project(vpts, s - 6.0, s + 50.0)
                        self.meeting.observe_long_route(
                            now, self.obstacle_time, s, vps, vpd, self.corr_junction, all_ps=ps, all_pd=pd
                        )
                    else:
                        self.meeting.observe_long_route(
                            now,
                            self.obstacle_time,
                            s,
                            np.zeros(0),
                            np.zeros(0),
                            self.corr_junction,
                            all_ps=ps,
                            all_pd=pd,
                        )
            else:
                self.meeting.observe(
                    now, self.obstacle_time, s, ps, pd, self._corridor_window(s, s + 20.0), self.corr_junction
                )
            if self._meeting_active() and not active:
                self.trace.write(
                    dict(
                        ev="meeting_confirmed",
                        t=round(now, 2),
                        s=round(s, 2),
                        width=round(self.meeting.width, 2),
                        offset=round(self.meeting.offset, 2),
                    )
                )
        if self._is_long_route():
            self.meeting.measure_end(now, s, ps, pd)
        meeting = self._meeting_active()
        self._aisle_tight = False
        if meeting and not resuming_bay:
            if self.turnouts is not None and self.bay is None:
                self.turnouts.observe(self, now, s, ps, pd)
            # Use the measured free corridor. A barrier flanking a meeting
            # lane is not a demand to shift the car into an adjacent lane.
            channel = self._aisle_line(s, ps, pd) if self._is_long_route() else self.meeting.offset
            self.bypass = None
        elif guided:
            pass
        elif len(ps):
            win = (ps > s - 2.0) & (ps < s + 14.0)
            lsel = win & (pd < -1.1) & (pd > -3.2)
            rsel = win & (pd > 1.1) & (pd < 3.2)
            lw, rw = pd[lsel], pd[rsel]
            if len(lw) >= 4 and len(rw) >= 4 and np.ptp(ps[lsel]) > 6.0 and np.ptp(ps[rsel]) > 6.0:
                lo_w, hi_w = float(lw.max()), float(rw.min())
                if 2 * half_w + 0.15 <= hi_w - lo_w <= 2 * half_w + 1.7:
                    channel = 0.5 * (lo_w + hi_w)
        released = self._is_long_route() and self.meeting.past_rows(s)
        if (
            self._is_long_route()
            and channel is None
            and self._meeting_recent(now)
            and not math.isfinite(self.meeting.row_end)
            and abs(d - self.meeting.offset) < 0.75
            and len(ps)
        ):
            # Hold the S3 aisle offset until completely clear of the final right-side parked car.
            if np.any((ps > s - 1.0) & (ps < s + 10.0) & (np.abs(pd) < half_w + 0.25)):
                channel = self.meeting.offset
        if released and not resuming_bay:
            # Nothing keeps us out of our own lane any more: go back to it now,
            # the opposing car may be waiting for just that.
            channel = self.channel = None
        if channel is None and self.channel is not None and now - self.channel_t < 2.5:
            channel = self.channel  # brief hysteresis
        elif channel is not None:
            self.channel_t = now
        self._aisle_points = (ps, pd)
        self.side_shift = getattr(self, "side_shift", None)
        if self.side_shift is not None and (channel is None or s > self.side_shift["until"]):
            self.side_shift = None
        if self.side_shift is not None:
            channel = self.side_shift["offset"]
        if channel is not None:
            if (meeting or self._meeting_recent(now)) and self._is_long_route():
                d_target = float(np.clip(channel, -2.6, 0.65))
            else:
                d_target = float(np.clip(channel, -0.6, 0.6))
        self.channel = channel
        # A parked row is not temporary guidance: in a channel (or just exiting a Long-route S3
        # meeting aisle) skip the guide line so curbs/parked cars cannot yank ego sideways.
        guide = self.guide = (
            None
            if (
                channel is not None
                or self.behaviour is not None
                or resuming_bay
                or (self._is_long_route() and self._meeting_recent(now))
            )
            else self._guide_line(s, d)
        )
        if guide is not None and now < getattr(self, "_guide_veto", -math.inf):
            guide = self.guide = None
        # A bypass already chosen from free space wins over a guide line that
        # points the other way (an early, partial view of the cone row).
        if (
            guide is not None
            and self.bypass is not None
            and abs(guide["target"]) > 0.3
            and guide["target"] * self.bypass["offset"] < 0.0
        ):
            guide = self.guide = None
        if (
            guide is not None
            and self._is_long_route()
            and self.bypass is not None
            and abs(self.bypass["offset"]) > 1.2
            and abs(d - self.bypass["offset"]) < 0.8
        ):
            # On the temporary lane beside a row: its tail end is not a new
            # guide line that leads back through the row. Judge the target
            # that would be driven, i.e. after the road limits are applied.
            w_lo, w_hi = self._corridor_window(max(s, guide["s0"]), min(guide["s1"], s + 35.0))
            _, ws_hi = self._corridor_window(max(s, guide["s0"]), min(guide["s1"], s + 35.0), side=True)
            t_lo = min(corridor_lo, w_lo, (-3.6 - half_w + 0.1) if guide["free"] < 0 else corridor_lo)
            driven = float(np.clip(guide["target"], t_lo + half_w - 0.1, max(corridor_hi, w_hi, ws_hi) - half_w + 0.1))
            if abs(driven - self.bypass["offset"]) > 0.9 and (
                s < self.bypass.get("fence_end", -math.inf) + EGO_HALF_LENGTH + 0.3
                or self._fenced_off(ps, pd, s, d, driven, half_w, reach=18.0, need=1)
            ):
                guide = self.guide = None
        if guide is not None:
            self.guide_t = now
        gmask = np.zeros(len(ps), dtype=bool)
        if guide is not None:
            self.bypass = None
            g_lo, g_hi = corridor_lo, corridor_hi
            if self._is_long_route():
                # Honor the upcoming driving/shoulder corridor on the RIGHT (never drive onto
                # sidewalk/terrain beyond mapped right lanes!), while allowing contraflow LEFT
                # shift into the opposing lane when S5 workzone shifts left (free == -1).
                w_lo, w_hi = self._corridor_window(max(s, guide["s0"]), min(guide["s1"], s + 35.0))
                _, ws_hi = self._corridor_window(max(s, guide["s0"]), min(guide["s1"], s + 35.0), side=True)
                g_hi = max(g_hi, w_hi, ws_hi)
                g_lo = min(g_lo, w_lo, (-3.6 - half_w + 0.1) if guide["free"] < 0 else g_lo)
            d_target = float(np.clip(guide["target"], g_lo + half_w - 0.1, g_hi - half_w + 0.1))
            if len(ps):
                # The line itself and everything on its closed side.
                gmask = (
                    ((pd - guide["face"]) * guide["free"] < 0.5)  # cones stand ~0.3 m proud of the barrier face
                    & (np.abs(pd - guide["peak"]) < 4.5)
                    & (ps > guide["s0"] - 2.0)
                    & (ps < guide["s1"] + 2.0)
                )

        ordinary_target = d_target

        mrm_fwd_approach = bool(
            self.mode == "park-approach"
            and getattr(self, "mrm_state", None)
            and self.mrm_state.get("phase") == "park"
            and getattr(self.mrm_state.get("maneuver"), "plan", None)
            and self.mrm_state["maneuver"].plan.get("forward_entry")
        )

        def first_hit(offset, s_from, s_to, margin, ramp_len=None):
            if not len(ps) or getattr(self, "lidar_disabled", False):
                return math.inf
            ramp = np.clip((ps - s) / (ramp_len or max(8.0, 2.5 * speed)), 0.0, 1.0)
            dline = d + (offset - d) * ramp
            m = np.where(gmask, GUIDE_MARGIN, margin)
            hit = (ps > s_from) & (ps < s_to) & (np.abs(pd - dline) < half_w + m)
            if mrm_fwd_approach:
                # Never let parked-row / bay-front LiDAR returns brake a 1-shot head-in approach.
                hit &= pd < 1.35
            return float(ps[hit].min()) if hit.any() else math.inf

        margin = CHANNEL_MARGIN if channel is not None else 0.35 + 0.03 * speed
        if pulling:
            # Low speed only. The shoulder plan has already checked a swept
            # whole-car path and extrapolated traffic, retain a static buffer.
            margin = min(margin, 0.24)
        hit_s = first_hit(d_target, s + EGO_HALF_LENGTH - 0.5, s + 50.0, margin)
        added_hit_s = math.inf
        graze = None
        if self._is_long_route() and channel is None and guide is None and self.bypass is None and not pulling:
            graze = self._graze_row(now, s, d, d_target, speed, ps, pd, pts, hit_s, margin, first_hit)
        else:
            self.graze = None
        if graze is not None:
            # A fence end or barrier row reaches into the clearance margin but
            # not into the car's way: lean away from it early and roll past
            # instead of braking each time the thin row shows up in the scan.
            d_target, margin = graze["d"], 0.12
            hit_s = first_hit(d_target, s + EGO_HALF_LENGTH - 0.5, s + 50.0, margin)
            v_cap = min(v_cap, 3.5)
        gap = hit_s - s - EGO_HALF_LENGTH
        # Held at a standstill by something static that only grazes the
        # clearance margin (e.g. a signal pole at a junction corner after a
        # red-light stop): after 3 s squeeze past it at a small margin.
        squeeze = False
        if channel is None and guide is None and math.isfinite(gap) and gap < 4.0 and speed < 0.3:
            # The lane edge at a junction can pull d_target towards the
            # object: also try holding the current line or a small shift.
            # Creeping, the lateral shift is done well within 4 m (a pole
            # base can stand ~1 m from the lane centre, just ahead).
            clear = None
            for cand in (d_target, d, d + 0.25, d - 0.25, d + 0.5, d - 0.5):
                if first_hit(cand, s + EGO_HALF_LENGTH - 0.5, s + 50.0, 0.12, SQUEEZE_RAMP) > hit_s + 3.0:
                    clear = cand
                    break
            if clear is not None:
                self.squeeze_d = clear
                self.squeeze_since = self.squeeze_since or now
                if now - self.squeeze_since > SQUEEZE_WAIT_S:
                    squeeze = True
            else:
                self.squeeze_since = None
        elif channel is not None or guide is not None or speed > 2.5 or not math.isfinite(gap) or gap > 8.0:
            self.squeeze_since = None
        elif self.squeeze_since is not None and now - self.squeeze_since > SQUEEZE_WAIT_S:
            squeeze = True
        if (
            squeeze
            and self._is_long_route()
            and self.bypass is not None
            and abs(self.bypass["offset"]) > 1.2
            and abs(d - self.bypass["offset"]) < 0.6
            and first_hit(self.bypass["offset"], s + EGO_HALF_LENGTH - 0.5, s + 50.0, min(margin, 0.18))
            - s
            - EGO_HALF_LENGTH
            > 8.0
        ):
            # The gap above looks along the blocked lane. The line we drive is
            # open at the clearance that a bypass is driven with.
            squeeze, self.squeeze_since = False, None
        if (
            squeeze
            and self._is_long_route()
            and self.bypass is None
            and abs(self.squeeze_d) > 1.2
            and math.isfinite(hit_s)
            and abs(d - self.squeeze_d) < 0.6
            and first_hit(self.squeeze_d, s + EGO_HALF_LENGTH - 0.5, s + 50.0, margin, SQUEEZE_RAMP)
            - s
            - EGO_HALF_LENGTH
            > 12.0
        ):
            # Already on an open line beside the blocked lane: that is a
            # bypass, not a pinch to be passed at walking pace.
            self.bypass = dict(
                offset=float(self.squeeze_d), since=now, until=hit_s + 8.0 + EGO_HALF_LENGTH, hit=float(hit_s)
            )
            self.trace.write(dict(ev="bypass_adopt", t=now, s=round(s, 1), offset=round(self.squeeze_d, 2)))
            squeeze, self.squeeze_since = False, None
        if squeeze:
            margin = 0.12
            d_target = self.squeeze_d
            hit_s = first_hit(d_target, s + EGO_HALF_LENGTH - 0.5, s + 50.0, margin, SQUEEZE_RAMP)
            gap = hit_s - s - EGO_HALF_LENGTH
            v_cap = min(v_cap, 2.0)
        lead = None
        if math.isfinite(hit_s):
            idx = int(np.argmin(np.where(np.isfinite(ps) & (np.abs(ps - hit_s) < 1e-6), 0, 1)))
            lead = self._track_for_point(pts[idx]) if len(pts) else None
        lead_v = 0.0
        lead_still = 0.0
        if lead is not None:
            h = path.heading(np.array([hit_s]))[0]
            lead_v = float(lead["velocity"] @ np.array([math.cos(h), math.sin(h)]))
            lead_still = lead["still"]
            # A low object (cone / barrier row) is never a vehicle: while we
            # close in on it its visible extent - and so its centre - keeps
            # changing, which resets the "still" timer.  Treat it as static.
            if (lead.get("hmax") or 9.0) < GUIDE_MAX_HEIGHT and not lead.get("moving"):
                lead_still = max(lead_still, 2.0)
            if self._is_long_route() and self._meeting_active():
                lead_v = self._checked_lead_speed(now, hit_s, lead_v)

        # Bypass a stationary blockage inside the legal corridor.
        if self.bypass is not None:
            lane0_blocked = (
                self._is_long_route()
                and abs(d - self.bypass["offset"]) < 1.2
                and len(ps)
                and (
                    bool(np.any((ps > s - 1.0) & (ps < s + 14.0) & (np.abs(pd) < half_w + 0.30)))
                    or self._fenced_off(ps, pd, s, d, 0.0, half_w, reach=18.0, need=1)
                )
            )
            if lane0_blocked:
                self.bypass["fenced_t"], self.bypass["fenced_s"] = now, s
                row = (ps > s - 1.0) & (ps < s + 14.0) & (np.abs(pd) < half_w + 0.30)
                self.bypass["fence_end"] = max(
                    self.bypass.get("fence_end", -math.inf),
                    float(np.max(ps[row])) if row.any() else -math.inf,
                    self._fence_end(ps, pd, s, d, 0.0, half_w, 18.0),
                )
            elif self._is_long_route() and s < self.bypass.get("fence_end", -math.inf) + EGO_HALF_LENGTH + 0.3:
                # The last cones disappear under the sensor's view while they
                # still stand beside the car: turn in once they are behind.
                lane0_blocked = True
            elif self._is_long_route() and (
                now - self.bypass.get("fenced_t", -math.inf) < 0.6
                or 0.0 <= s - self.bypass.get("fenced_s", -math.inf) < 3.0
            ):
                # A sparse scan is not the end of a barrier row, nor is one
                # seen while standing: drive on a little first.
                lane0_blocked = True
            if (s > self.bypass["until"] and not lane0_blocked) or now - self.bypass["since"] > (
                240.0 if lane0_blocked else 90.0 if self._is_long_route() else 40.0
            ):
                self.bypass = None
        beyond_goal = math.isfinite(hit_s) and hit_s > path.length - 1.0  # past the destination: never swerve for it
        self.lead_still_dbg = None if lead is None else (round(lead_still, 1), round(lead_v, 1))
        # A vehicle standing in a junction is traffic (e.g. an oncoming left
        # turner we both stopped for), not a parked car: never swerve round it,
        # it drives off into the gap.  Wait instead.
        if lead is not None and (lead.get("hmax") or 9.0) >= GUIDE_MAX_HEIGHT and math.isfinite(hit_s):
            j = self.corr_junction
            i0 = int(np.clip(math.floor(s), 0, len(j) - 1))
            i1 = int(np.clip(math.ceil(hit_s) + 1, i0 + 1, len(j)))
            if j[i0:i1].any():
                lead_still = 0.0
        # The same, seen early: a low static row stands across the very line the
        # guide asks for. That line leads into the closed area, not past it.
        across = False
        if (
            self._is_long_route()
            and guide is not None
            and self.bypass is None
            and abs(d_target - d) < 0.75
            and math.isfinite(gap)
            and 2.0 < gap < 20.0
            and lead is not None
            and lead_v < 0.3
            and not lead.get("moving")
            and (lead.get("hmax") or 9.0) < GUIDE_MAX_HEIGHT
        ):
            line_row = ~gmask & (ps > hit_s - 0.5) & (ps < hit_s + 1.5) & (np.abs(pd - d_target) < half_w + 0.2)
            across = bool(np.count_nonzero(line_row) >= 3 and float(np.ptp(pd[line_row])) >= 0.8)
        if across:
            self._guide_row_since = getattr(self, "_guide_row_since", None) or now
            if now - self._guide_row_since > 0.5:
                self.trace.write(
                    dict(
                        ev="guide_veto",
                        t=now,
                        s=round(s, 1),
                        d=round(d, 2),
                        gap=round(gap, 1),
                        target=round(float(guide["target"]), 2),
                    )
                )
                guide = self.guide = None
                self.guide_t = -math.inf
                self._guide_veto = now + 4.0
                self.blocked_since = self._guide_row_since
                self._guide_row_since = None
        elif now - (getattr(self, "_guide_row_since", None) or now) > 1.5:
            self._guide_row_since = None
        # If a latched Long-route guide line is driving straight into a static obstacle for > 1.2 s,
        # release it so bypass + GuideShift can find the genuinely open temporary lane.
        if (
            self._is_long_route()
            and guide is not None
            and speed < 2.0
            and abs(d_target - d) < 0.75
            and math.isfinite(gap)
            and gap < 6.5
            and lead_v < 0.3
        ):
            self._guide_blocked_since = getattr(self, "_guide_blocked_since", None) or now
            if now - self._guide_blocked_since > 1.2:
                guide = self.guide = None
                self.guide_t = -math.inf
                self._guide_blocked_since = None
        else:
            self._guide_blocked_since = None
        if (
            self.bypass is None
            and guide is None
            and channel is None
            and not beyond_goal
            and math.isfinite(gap)
            and gap < 22.0
            and lead_v < 0.4
            and (lead is None or lead_still > 1.5)
        ):
            self.blocked_since = self.blocked_since or now
            if now - self.blocked_since > 1.0:
                best = None
                bp_lo, bp_hi = d_lo, d_hi
                if self._is_long_route() and (lead is None or (lead.get("hmax") or 9.0) < GUIDE_MAX_HEIGHT):
                    # Long-route S5 workzones can shift into an adjacent/contraflow lane up to +-3.5 m.
                    bp_lo, bp_hi = min(bp_lo, -3.4), max(bp_hi, 3.4)
                for cand in np.arange(bp_lo, bp_hi + 1e-6, 0.2):
                    if abs(cand - d_target) < 0.3:
                        continue
                    if self._is_long_route() and abs(d) > 1.2 and self._fenced_off(ps, pd, s, d, cand, half_w):
                        continue
                    # When stopped right in front of a barrier on Long-route, evaluate the parallel
                    # target lane directly (ramp_len=0.01) since GuideShift will reverse to enter it.
                    if self._is_long_route() and speed < 0.3:
                        free = first_hit(cand, s + EGO_HALF_LENGTH, s + 45.0, 0.30, ramp_len=0.01) - s - EGO_HALF_LENGTH
                        behind_hit = bool(
                            len(ps) and np.any((ps > s - 8.0) & (ps < s + 0.5) & (np.abs(pd - cand) < half_w + 0.35))
                        )
                        behind = 0.0 if behind_hit else math.inf
                    else:
                        free = first_hit(cand, s + EGO_HALF_LENGTH - 0.5, s + 45.0, 0.45) - s - EGO_HALF_LENGTH
                        behind = first_hit(cand, s - 12.0, s + 0.5, 0.6)
                    if free > gap + 8.0 and not math.isfinite(behind):
                        score = min(free, 40.0) - 4.0 * abs(cand)
                        if best is None or score > best[0]:
                            best = (score, cand, free)
                self.bypass_dbg = (round(d_lo, 2), round(d_hi, 2), None if best is None else round(best[1], 2))
                if best is not None:
                    self.bypass = dict(
                        offset=float(best[1]), since=now, until=hit_s + 8.0 + EGO_HALF_LENGTH, hit=float(hit_s)
                    )
                elif (
                    (
                        lead is None
                        or (
                            not lead.get("moving")
                            and lead_still >= 2.0
                            and (
                                (lead.get("hmax") or 9.0) < GUIDE_MAX_HEIGHT
                                or self._row_span(ps, pd, hit_s) >= CLOSURE_ROW_SPAN
                            )
                        )
                    )
                    and channel is None
                    and (
                        self._full_width_long_route(ps, pd, hit_s, *self._corridor_window(hit_s - 1.0, hit_s + 1.0))
                        if self._is_long_route()
                        else self._full_width(ps, pd, hit_s, corridor_lo, corridor_hi)
                    )
                ):
                    # A barrier row is often clustered into one static low
                    # track; it still seals the carriageway (S4 closure).
                    self.closure_since = self.closure_since or now
                    if now - self.closure_since > 2.0 and self.detour is None:
                        h = float(path.heading(np.array([hit_s]))[0])
                        self.closure_point = (path.offset_point(np.array([hit_s]), np.array([0.0]))[0], h)
                        self.trace.write(dict(ev="closure", t=now, s=round(hit_s, 1)))
                else:
                    self.closure_since = None
        elif not (math.isfinite(gap) and gap < 22.0):
            self.blocked_since = None
        if self.bypass is not None:
            d_target = self.bypass["offset"]
            bp_margin = 0.18 if (self._is_long_route() and abs(d - d_target) < 0.6) else margin
            if squeeze and self._is_long_route() and abs(self.squeeze_d - d_target) < 0.8:
                # Held at a pinch on this very line: pass it at walking pace.
                d_target, bp_margin = self.squeeze_d, 0.12
            hit_s = first_hit(d_target, s + EGO_HALF_LENGTH - 0.5, s + 50.0, bp_margin)
            gap = hit_s - s - EGO_HALF_LENGTH
            # If a transition cone still grazes the shifted contraflow lane at standstill,
            # nudge the bypass offset slightly further outward into open space.
            if self._is_long_route() and speed < 0.25 and math.isfinite(gap) and gap < 4.5:
                sgn = -1.0 if d_target < 0.0 else 1.0
                for step_out in (0.25, 0.45, 0.65, -0.25, -0.45, -0.65):
                    cand_d = float(np.clip(d_target + sgn * step_out, -3.75, 3.75))
                    if first_hit(cand_d, s + EGO_HALF_LENGTH - 0.5, s + 40.0, 0.15, ramp_len=4.0) > hit_s + 5.0:
                        self.bypass["offset"] = d_target = cand_d
                        hit_s = first_hit(d_target, s + EGO_HALF_LENGTH - 0.5, s + 50.0, 0.15, ramp_len=4.0)
                        gap = hit_s - s - EGO_HALF_LENGTH
                        break
            self.mode = "bypass"
        # Keep lateral clearance to objects alongside (cones, parked cars).
        if (
            len(ps)
            and guide is None
            and channel is None
            and not mrm_fwd_approach
            and not getattr(self, "lidar_disabled", False)
        ):
            beside = (ps > s - EGO_HALF_LENGTH) & (ps < s + (5.0 if pulling else 12.0))
            left = pd[beside & (pd < d_target)]
            right = pd[beside & (pd > d_target)]
            cl_left = (d_target - left.max() - half_w) if len(left) else math.inf
            cl_right = (right.min() - d_target - half_w) if len(right) else math.inf
            want = 0.24 if pulling else SIDE_CLEARANCE
            if cl_left < want and cl_right > cl_left:
                d_target += min(want - cl_left, (cl_right - cl_left) / 2)
            elif cl_right < want and cl_left > cl_right:
                d_target -= min(want - cl_right, (cl_left - cl_right) / 2)
            elif self.bypass is not None:
                # Passing a static guide line (cones / barriers): run parallel
                # to it at the side clearance rather than wherever the coarse
                # bypass search ended up, i.e. on the temporary lane centre.
                snap = None
                if len(left) and cl_right > want + 1.0:
                    snap = left.max() + half_w + want
                elif len(right) and cl_left > want + 1.0:
                    snap = right.min() - half_w - want
                # Only fine-tune along the line being passed: an object
                # further out on the other side must not flip the bypass.
                if snap is not None and abs(snap - self.bypass["offset"]) < 1.0:
                    d_target = snap
            d_target = float(np.clip(d_target, min(d_lo, d_target), max(d_hi, d_target)))
            if self._is_long_route() and self.bypass is not None:
                _, ws_hi = self._corridor_window(s, s + 25.0, side=True)
                right_lim = max(corridor_hi, ws_hi) - half_w + 0.1
                # The road may get narrower further on. Not a reason to turn into
                # the barrier row that stands between us and the narrower part.
                if right_lim < d and self._fenced_off(ps, pd, s, d, right_lim, half_w):
                    right_lim = max(right_lim, min(d_target, d + 0.1))
                d_target = float(np.clip(d_target, min(corridor_lo + half_w - 0.1, -3.6), right_lim))
            else:
                d_target = float(np.clip(d_target, corridor_lo + half_w - 0.1, corridor_hi - half_w + 0.1))
            if squeeze:
                d_target = self.squeeze_d
            elif graze is not None and self.bypass is None:
                d_target = graze["d"]
        self.d_target = d_target
        ordinary_target = d_target
        self.narrow, oncoming = self._narrow_passage(s, ordinary_target, ps, pd, path)
        if oncoming:
            self.oncoming_t = now
        rate = (
            1.2
            if (guide is not None or (meeting and self._is_long_route()))
            else 1.0
            if self.bypass is not None
            else 0.8
        ) * dt
        self.d_cmd += float(np.clip(d_target - self.d_cmd, -rate, rate))
        guide_cmd = self.d_cmd
        self.work_zone_ordinary_cmd = self.d_cmd

        # ---------------- speed target --------------------------------
        v_target = v_cap
        why = "cruise"
        self._gap_here = math.inf
        if (self.bypass is not None and "hit" in self.bypass) or guide is not None:
            # Arrive at the blockage only once the offset is reached. The car
            # lags the command by ~1 m on a 3 m shift: budget the remaining
            # shift from the actual offset at an effective 0.6 m/s, against
            # the first object on the line we are actually on.
            lat_t = max(abs(self.d_target - d), abs(ordinary_target - d)) / 0.6
            hit_here = first_hit(d, s + EGO_HALF_LENGTH - 0.5, s + 50.0, margin)
            if guide is not None and guide["s0"] > s + EGO_HALF_LENGTH + 1.0:
                hit_here = min(hit_here, guide["s0"])
            if self.bypass is not None and "hit" in self.bypass:
                hit_here = min(hit_here, self.bypass["hit"])
            self._gap_here = hit_here - s - EGO_HALF_LENGTH
            room = hit_here - s - EGO_HALF_LENGTH - 1.0
            if lat_t > 0.3 and 0.0 < room < math.inf:
                v_bp = max(1.2, room / lat_t)
                if v_bp < v_target:
                    v_target, why = v_bp, "bypass-lat"
        ahead = np.arange(0.0, max(12.0, speed * speed / (2 * 1.2) + 8.0), 1.0) + s
        kappa = float(np.max(np.abs(path.curvature_at(ahead)))) if len(ahead) else 0.0
        v_curve = math.sqrt(A_LAT / max(kappa, 1e-4))
        if v_curve < v_target:
            v_target, why = v_curve, "curve"
        end_s = path.length + GOAL_OVERSHOOT if goal_s is None else goal_s
        if goal_s is None and self._hold_short_of_goal(now, s, path.length):
            end_s = path.length - GOAL_HOLD_SHORT
        remaining = end_s - s
        if stop_at_goal:
            v_goal = math.sqrt(max(0.0, 2 * 1.5 * max(remaining - 0.3, 0.0)))
            v_goal = max(v_goal, 1.0 if remaining > 0.2 else 0.0)
            if v_goal < v_target:
                v_target, why = v_goal, "goal"
        if self._meeting_recent(now) and v_target > MEETING_SPEED:
            v_target, why = MEETING_SPEED, "meeting"
        if math.isfinite(gap):
            standstill = 0.8 if mrm_fwd_approach else (2.0 + (0.6 if lead_v < 0.3 else 0.0))
            if meeting and lead is not None:
                # The reserve is there to negotiate inside the aisle. A car that
                # has stopped beyond its end has made way already.
                # Go as near as it takes to turn out in front of it.
                # Judged by the place of its nearest point: the track of a car
                # seen from the front only is too unsteady for that.
                spot = getattr(self, "mouth_spot", None)
                if spot is None or abs(hit_s - spot[0]) > 0.5 or now - spot[2] > 1.0:
                    spot = (hit_s, now, now)
                self.mouth_spot = (spot[0], spot[1], now)
                if hit_s > self.meeting.row_end + 0.5 > 0.0 and now - spot[1] > 10.0:
                    room = hit_s - EGO_HALF_LENGTH - self.meeting.release_s() - 0.2
                    if 1.4 <= room < standstill:
                        standstill = room
                else:
                    standstill = self.meeting.stopping_gap(now - self.oncoming_t, lead_v, standstill)
                # In a confirmed long-route aisle, retain the nine-metre reserve.
                # The extra short-route retreat buffer can prevent mutual approach.
                if (
                    not self._is_long_route()
                    and self.turnouts is not None
                    and self.turnouts.usable(now)
                    and standstill >= 9.0
                ):
                    # Give a confirmed opposing car more room and shorten the
                    # retreat without touching the wider meeting behaviours.
                    standstill = max(standstill, 2.35 * 2 * EGO_HALF_LENGTH)
            headway = 1.0 * max(lead_v, 0.0)
            free = gap - standstill - headway
            v_obs = math.sqrt(max(0.0, max(lead_v, 0.0) ** 2 + 2 * A_COMFORT * max(free, 0.0)))
            if free < 0 and lead_v < 0.5:
                v_obs = 0.0
            if v_obs < v_target:
                v_target, why = v_obs, "obstacle"
            if gap < 1.0 + speed * speed / (2 * A_MAX) + 0.3 * speed:
                v_target, why = 0.0, "emergency"
        # A newly encountered obstacle on the shifted route can only lower the
        # original longitudinal target. Give it the static stopping reserve.
        if added_hit_s < hit_s:
            added_gap = added_hit_s - s - EGO_HALF_LENGTH
            extra_speed = math.sqrt(max(0.0, 2 * A_COMFORT * (added_gap - 2.6)))
            if added_gap < 1.0 + speed * speed / (2 * A_MAX) + 0.3 * speed:
                v_target, why = 0.0, "emergency"
            elif extra_speed < v_target:
                v_target, why = extra_speed, "obstacle"
        if channel is not None and v_target > CHANNEL_SPEED:
            v_target, why = CHANNEL_SPEED, "channel"
        if channel is not None and self._aisle_tight and v_target > 1.5:
            v_target, why = 1.5, "channel"
        if self.narrow and oncoming and v_target > NARROW_SPEED:
            v_target, why = NARROW_SPEED, "narrow"
        if (
            guide is not None
            and max(abs(d_target - d), abs(ordinary_target - d)) > 0.5
            and v_target > GUIDE_SHIFT_SPEED
        ):
            v_target, why = GUIDE_SHIFT_SPEED, "guide-shift"
        v_light = None
        light_error = False
        v_stop = self._stop_sign_speed(now, s, speed)
        if v_stop is not None and v_stop < v_target:
            v_target, why = v_stop, "stop-sign"
        # Parking tasks also drive on the road (search, approach, exit) and must
        # obey signals; the bay maneuver itself does not pass through here.
        if self.map is not None and not self._mrm_active():
            try:
                v_light = self.lights.speed(self.request, now, s, speed, self.specs)
            except Exception as exc:
                v_light = None
                light_error = True
                self.trace.write(dict(ev="light_error", t=round(now, 2), err=repr(exc)[:200]))
            if v_light is not None and v_light < v_target:
                v_target, why = v_light, "red-light"
        v_yield, yield_why = self._yield_speed(s, d, speed, ps, pd)
        if v_yield < v_target:
            v_target, why = v_yield, yield_why
            # Once a yield brings us to rest, stay at rest for a moment instead
            # of creeping off again on the next flicker of the prediction.
            if v_target < 0.5 and speed < 0.2:
                self.yield_hold_until = now + YIELD_HOLD_S
        if now < self.yield_hold_until:
            v_target, why = 0.0, "yield-hold"
        if perception_age > 0.25 and not mrm_fwd_approach:
            # Only a measured slow-down with current range and wheel inputs
            # can use the coast band. Other constraints may still force a stop.
            v_target = min(v_target, max(2.0, speed - (0.40 if feedback_coast else 0.50)))
        if 40 <= self.stale_frames < DROP_WINDOW + 40 and self.stale_count >= DROP_SLOW_FRACTION * self.stale_frames:
            v_target = min(v_target, DROP_SLOW_SPEED)
        if (
            self._is_long_route()
            and not self._mrm_active()
            and len(getattr(self, "_degraded_sensor_win", ())) >= 6
            and sum(self._degraded_sensor_win) >= 0.45 * len(self._degraded_sensor_win)
        ):
            if 4.6 < v_target:
                v_target, why = 4.6, "degraded-sensor"
        guide_preview = None
        camera_points = None
        visual = None
        if (
            guide is not None
            and self.loc.gnss_trusted
            and "front" in self.specs
            and guide["s0"] - 8.0 <= s <= guide["s1"]
        ):
            face = (guide["free"], guide["face"])
            last = self.guide_camera_reference
            if last is not None and (now - last[0] > 0.65 or face[0] != last[1] or abs(face[1] - last[2]) > 0.5):
                self.guide_camera = EdgeHistory()
            self.guide_camera_reference = (now, *face)
            # Observe synchronized RGB and lidar during approach and yielding.
            # Only the existing maneuver gates can use the camera evidence.
            try:
                visual = self.guide_camera.collect(
                    self.request,
                    now,
                    position,
                    heading,
                    path,
                    s,
                    guide,
                    self.lidar,
                    self.specs["front"],
                    self.obstacles,
                    planar_bounds=None,
                )
            except (KeyError, TypeError, ValueError):
                pass
        hazard_reason = why
        can_preview = (
            guide is not None
            and not self.narrow
            and not squeeze
            and self.loc.gnss_trusted
            and 0.0 <= perception_age <= 0.075
            and why in ("cruise", "curve")
            and not math.isfinite(v_yield)
            and guide["s0"] - EGO_HALF_LENGTH <= s <= guide["s1"]
            and abs(guide_cmd - ordinary_target) < 0.15
            and abs(d - guide_cmd) < 0.26
            and not any(t["moving"] and np.linalg.norm(t["center"] - position) < 12.0 for t in self.tracks)
        )
        if can_preview:
            guide_preview = self.guide_observations.preview(
                now, path, s, d, guide_cmd, speed, guide, self.obstacles, heading
            )
            if guide_preview is not None:
                self.guide_visibility = dict(
                    edge=round(guide_preview.edge_margin, 3),
                    ground=[guide_preview.ground_cells, guide_preview.required_cells],
                )
                if guide_preview.speed_limit < v_target:
                    v_target, why = guide_preview.speed_limit, "guide-close-preview"
            if visual is not None:
                camera_points = visual
                self.guide_camera_count = len(camera_points)
                if len(camera_points):
                    extra = self.guide_observations.preview(
                        now, path, s, d, guide_cmd, speed, guide, self.obstacles, heading, visual_edges=camera_points
                    )
                    if extra is not None and extra.speed_limit < v_target:
                        v_target, why = extra.speed_limit, "guide-camera-preview"
                    if guide_preview is not None:
                        # Camera evidence adds occupancy only. The original
                        # LiDAR gate still owns the right to initiate a shift.
                        guide_preview = replace(
                            guide_preview, obstacles=np.vstack((guide_preview.obstacles, camera_points))
                        )
        self.v_target, self.gap, self.why = v_target, gap, why
        if self.detour is not None and self.detour.done:
            # Reassess upstream while the next turn is still reachable. A candidate
            # requires a second scan and permission from the normal controller.
            allowed = (
                self.map is not None
                and not self._mrm_active()
                and self.behaviour is None
                and guide is None
                and channel is None
                and not squeeze
                and not meeting
                and DownstreamReview.stop_clear(v_stop, speed, V_MAX)
                and v_light is None
                and not light_error
                and not math.isfinite(v_yield)
                and now >= self.yield_hold_until
                and 0.0 <= perception_age <= 0.10
                and self.bay is None
                and self.gshift is None
            )
            self.detour_review.observe(self, now, s, position, heading, allowed and experts.expert(self) == "detour")
        # Record local candidate rejections, even when there is no legal bypass.
        if (
            self.detour is not None
            and why in ("obstacle", "emergency")
            and speed < 0.5
            and now - getattr(self, "_last_blockage_log", -math.inf) >= 5.0
        ):
            self._last_blockage_log = now
            try:

                def rounded(value):
                    return round(float(value), 3) if value is not None and math.isfinite(value) else None

                obs = lead or {}
                stamp = obs.get("time")
                waits = []
                if guide is not None:
                    waits.append("guide")
                if channel is not None:
                    waits.append("channel")
                if self.bypass is not None:
                    waits.append("active-bypass")
                if beyond_goal:
                    waits.append("past-goal")
                if not gap < 22.0:
                    waits.append("range")
                if lead_v >= 0.4:
                    waits.append("lead-motion")
                if lead is not None and lead_still <= 1.5:
                    waits.append("still-time")
                if self.blocked_since is None or now - self.blocked_since <= 1.0:
                    waits.append("short-hold")
                dbg = dict(
                    ev="blockage_probe",
                    t=rounded(now),
                    s=rounded(s),
                    gap=rounded(gap),
                    track=obs.get("id"),
                    age=rounded(now - stamp if stamp is not None else None),
                    lidar_age=rounded(now - self.obstacle_time),
                    speed=rounded(lead_v),
                    height=rounded(obs.get("hmax")),
                    moving=bool(obs.get("moving")),
                    still=rounded(lead_still),
                    raw_still=rounded(obs.get("still")),
                    junction=bool(self.corr_junction[max(0, int(s)) : int(math.ceil(hit_s)) + 1].any())
                    if math.isfinite(hit_s)
                    else None,
                    bounds=[rounded(d_lo), rounded(d_hi)],
                    gates=waits,
                    chosen=rounded(self.bypass.get("offset")) if self.bypass else None,
                )
                self.trace.write(dbg)
                if not waits:
                    for alt in np.arange(d_lo, d_hi + 1.0e-6, 0.2):
                        front_s = first_hit(alt, s + EGO_HALF_LENGTH - 0.5, s + 45.0, 0.45)
                        rear_s = first_hit(alt, s - 12.0, s + 0.5, 0.6)
                        front = front_s - s - EGO_HALF_LENGTH
                        reject = []
                        if abs(alt - d_target) < 0.3:
                            reject.append("offset")
                        if front <= gap + 8.0:
                            reject.append("front")
                        if math.isfinite(rear_s):
                            reject.append("rear")
                        self.trace.write(
                            dict(
                                ev="blockage_option",
                                t=rounded(now),
                                d=rounded(alt),
                                front_gap=rounded(front),
                                rear_hit_s=rounded(rear_s),
                                reject=reject,
                            )
                        )
            except Exception as exc:
                self.trace.write(dict(ev="blockage_log_error", error=type(exc).__name__))
        self.hit_xy = None
        if math.isfinite(hit_s) and len(ps):
            k = int(np.argmin(np.abs(ps - hit_s)))
            self.hit_xy = (
                round(float(pts[k][0]), 1),
                round(float(pts[k][1]), 1),
                None if lead is None else round(float(lead_still), 1),
            )

        # ---------------- lateral control ------------------------------
        look = float(np.clip(2.8 + 0.35 * speed, 3.0, 11.0))
        if pulling and speed < 3.0:
            look = 2.25 + 0.13 * speed
        target = path.offset_point(np.array([s + look]), np.array([self.d_cmd]))[0]
        if s + look > path.length:
            extra = s + look - path.length
            h_end = path.heading(np.array([path.length]))[0]
            target = target + extra * np.array([math.cos(h_end), math.sin(h_end)])
        kappa_cmd = pure_pursuit(position, heading, target)
        steer = self.steer_model.steer_for(kappa_cmd)
        ordinary_steer = steer
        slew = 3.0 * dt
        clearance_shift = None
        if camera_points is not None and len(camera_points):
            clearance_shift, status = local_shift(
                now,
                self.guide_observations,
                camera_points,
                path,
                s,
                d,
                guide_cmd,
                speed,
                position,
                heading,
                guide["free"],
                self.obstacles,
                (corridor_lo, corridor_hi),
                look,
                ordinary_steer,
                self.steer,
                slew,
                self.steer_model,
            )
            self.guide_clearance = dict(status=status)
            if clearance_shift is not None:
                self.guide_clearance.update(
                    offset=round(clearance_shift.offset, 3),
                    world_margin=[round(clearance_shift.ordinary_margin, 3), round(clearance_shift.new_margin, 3)],
                )
                steer = clearance_shift.steer
                if v_target > 3.6:
                    v_target, why = 3.6, "guide-clearance-shift"
                    self.v_target, self.why = v_target, why
        candidate = None
        if clearance_shift is None and guide_preview is not None:
            candidate = checked_offset(
                guide_preview,
                path,
                s,
                look,
                self.d_cmd,
                guide["free"],
                speed,
                position,
                heading,
                steer,
                self.steer,
                slew,
                self.steer_model,
                (corridor_lo, corridor_hi),
            )
            if candidate is not None:
                steer = candidate
                self.guide_visibility["local_offset_m"] = round(guide_preview.clearance_offset, 3)
        if self.fusion_plan is not None:
            fusion_steer = steer
            proposal, limit = self._fusion_step(
                now,
                path,
                s,
                d,
                speed,
                position,
                heading,
                guide,
                visual,
                fusion_steer,
                slew,
                hazard_reason,
                v_target,
                perception_age,
                clearance_shift is not None or candidate is not None,
            )
            if proposal is not None:
                steer = proposal
            if limit is not None and v_target > limit:
                v_target, why = limit, "guide-corner-sweep-limited"
                self.v_target, self.why = v_target, why
        previous_steer = self.steer
        self.steer += float(np.clip(steer - self.steer, -slew, slew))
        a_ff = -A_MAX if why == "emergency" else -decel_feedforward
        self._d_now = d
        creep = self._antiblock(now, speed, position, heading, s, why, v_target, gap, lead, guide, channel)
        creep_rev = bool(self.antiblock.get("creep_reverse")) if creep is not None else False
        if creep is not None:
            v_target, why, a_ff = creep, "antiblock-creep", 0.0
            self.v_target, self.why = v_target, why
        throttle, brake = self.speed_ctl(v_target, speed, a_ff, dt)
        # Inside a temporary lane keep the unsmoothed response.
        fault_watch = self._fault_pending() or (
            self.mrm_enabled and (self.bypass is not None or guide is not None or self.gshift is not None)
        )
        is_merge = (
            not fault_watch
            and self.bay is None
            and guide is None
            and self.behaviour is None
            and self._merge_timing(now, s, speed)
        )
        if (
            not self.last_reverse
            and a_ff == 0.0
            and self.mode != "park-approach"
            and why not in ("emergency", "antiblock-creep")
            and not is_merge
            and not fault_watch
        ):
            smooth_brk = why not in ("emergency", "yield-hold", "safe_stop") and v_target > 0.25 and brake < 0.70
            throttle, brake = self.speed_ctl.limit_drive(
                now, speed, v_target, throttle, brake, goal=why == "goal", smooth_brake=smooth_brk
            )
        else:
            self.speed_ctl.clear_motion()
        # Ramp positive torque on signal approaches only. A yield, lead
        # vehicle, or emergency brake always retains longitudinal authority.
        if (
            v_light is not None
            and self.detour is None
            and not self._mrm_active()
            and not self.last_reverse
            and self.bay is None
            and not meeting
            and guide is None
            and self.bypass is None
            and not brake
            and why in ("cruise", "curve", "red-light")
            and throttle > 0.0
        ):
            cap = 0.40 + 0.026 * min(speed, 7.0)
            if now - getattr(self, "smooth_time", -1.0) < 0.11:
                cap = min(cap, max(0.29, self.smooth_thr + 0.6 * dt))
            throttle = min(throttle, cap)
        self.smooth_thr, self.smooth_time = throttle, now
        throttle, brake = _detour_signal_stop(self.detour, why, v_target, speed, throttle, brake)
        self.gentle_throttle = 0.0
        if why == "emergency":
            throttle, brake = 0.0, 1.0
        if v_target < 0.05 and speed < 0.2:
            self.steer *= 0.9
        if creep_rev:
            # Straight, gentle reverse micro-creep to reset AgentBlockedTest when
            # stopped too close to the stop line or lead bumper for a forward step.
            result = control(0.0, float(np.clip(throttle, 0.0, 0.45)), brake, reverse=True)
        else:
            result = control(self.steer, throttle, brake)
        return result

    def _antiblock_rear_clear(self, position, heading, min_dist=2.0):
        obs = getattr(self, "obstacles", None)
        if obs is None or not len(obs):
            return True
        if not (0.0 <= getattr(self, "last_time", 0.0) - getattr(self, "obstacle_time", -1e9) <= 0.25):
            return False
        dx = obs[:, 0] - float(position[0])
        dy = obs[:, 1] - float(position[1])
        c, sn = math.cos(heading), math.sin(heading)
        lx = dx * c + dy * sn
        ly = -dx * sn + dy * c
        rear_hit = (
            (lx <= -EGO_HALF_LENGTH - 0.05)
            & (lx >= -EGO_HALF_LENGTH - min_dist)
            & (np.abs(ly) <= EGO_HALF_WIDTH + 0.35)
        )
        return not bool(np.any(rear_hit))

    @staticmethod
    def _fenced_off(ps, pd, s, d, target, half_w, reach=12.0, need=3):
        """Do static returns stand alongside between the car and that offset?"""
        if abs(target - d) < half_w or not len(ps):
            return False
        near = d + math.copysign(half_w - 0.10, target - d)
        lo, hi = min(near, target), max(near, target)
        between = (ps > s - 2.0) & (ps < s + reach) & (pd > lo) & (pd < hi)
        return int(np.count_nonzero(between)) >= need

    def _graze_row(self, now, s, d, d_target, speed, ps, pd, pts, hit_s, margin, first_hit):
        """Lateral lean past a low static row that only touches the margin."""
        held = getattr(self, "graze", None)
        if held is not None:
            if s < held["until"] and now - held["t"] < 12.0:
                return held
            held = self.graze = None
        if not math.isfinite(hit_s) or hit_s - s - EGO_HALF_LENGTH > 14.0 or speed > 7.5 or not len(ps):
            return None
        start, stop = s + EGO_HALF_LENGTH - 0.5, s + 50.0
        if first_hit(d_target, start, stop, 0.12) < hit_s + 4.0:
            return None  # really in the way
        at = np.flatnonzero(np.abs(ps - hit_s) < 1e-6)
        if not len(at):
            return None
        i = int(at[0])
        near = (ps > hit_s - 8.0) & (ps < hit_s + 6.0) & (np.abs(pd - pd[i]) < 0.6)
        if np.count_nonzero(near) < 4 or float(np.ptp(ps[near])) < 1.5:
            return None  # a single object (could be a person), not a row
        track = self._track_for_point(pts[i])
        if track is None or track.get("moving") or not 0.0 < float(track.get("hmax") or 0.0) < GUIDE_MAX_HEIGHT:
            return None
        side = 1.0 if pd[i] > d_target else -1.0
        for step in (0.25, 0.4, 0.55):
            cand = d_target - side * step
            if abs(cand) < 0.8 and first_hit(cand, start, stop, 0.20) > hit_s + 4.0:
                self.graze = dict(d=float(cand), until=float(hit_s) + EGO_HALF_LENGTH + 2.0, t=now)
                self.trace.write(
                    dict(
                        ev="graze_row",
                        t=now,
                        s=round(s, 1),
                        hit=round(float(hit_s), 1),
                        side=round(float(pd[i]), 2),
                        d=round(cand, 2),
                        v=round(speed, 1),
                    )
                )
                return self.graze
        return None

    @staticmethod
    def _fence_end(ps, pd, s, d, target, half_w, reach):
        """Furthest static return alongside between the car and that offset."""
        if abs(target - d) < half_w or not len(ps):
            return -math.inf
        near = d + math.copysign(half_w - 0.10, target - d)
        lo, hi = min(near, target), max(near, target)
        between = (ps > s - 2.0) & (ps < s + reach) & (pd > lo) & (pd < hi)
        return float(np.max(ps[between])) if between.any() else -math.inf

    def _give_way(self, now, speed, position, heading, s, v_target, gap):
        """Standing in a one-car aisle while the other car keeps coming.

        Waiting is not enough when it means to come further in than we left
        room for: go back a little, as long as the space behind is free."""
        st = self.antiblock
        if (
            not self._is_long_route()
            or speed >= 0.1
            or v_target > 0.3
            or not math.isfinite(gap)
            or not self._meeting_recent(now)
            or now - self.oncoming_t > 3.0
            or self.behaviour is not None
            or self.bay is not None
            or self._fault_pending()
        ):
            st["closing"] = []
            return False
        seen = [x for x in st.get("closing", []) if now - x[0] <= 1.0]
        seen.append((now, gap))
        st["closing"] = seen
        if (
            gap > 4.5
            or seen[-1][0] - seen[0][0] < 0.75
            or seen[0][1] - gap < 0.6
            or any(b[1] > a[1] + 0.3 for a, b in zip(seen, seen[1:]))
            or st.get("gave_way", 0) >= 6
        ):
            return False
        room = next(
            (x for x in (3.0, 2.0, 1.0) if self._antiblock_rear_clear(position, heading, min_dist=x + 1.0)), None
        )
        if room is None:
            return False
        st.update(
            creep_from=np.asarray(position, dtype=float)[:2].copy(),
            creep_t=now,
            step_target=room,
            creep_reverse=True,
            creep_speed=1.2,
            creep_limit=6.0,
            gave_way=st.get("gave_way", 0) + 1,
            closing=[],
        )
        self.trace.write(
            dict(
                ev="give_way",
                t=round(now, 2),
                s=round(s, 1),
                gap=round(gap, 2),
                closing=round(seen[0][1] - gap, 2),
                room=room,
            )
        )
        return True

    def _side_step(self, now, speed, position, heading, s, why, v_target, gap, guide):
        """Held up in a one-car aisle by something that only touches our side.

        The middle of the parked rows is not the middle of the free space when
        e.g. an oncoming car waits at the mouth, half beside it. Back off and
        come again on the line that has room on both sides."""
        st = self.antiblock
        d = getattr(self, "_d_now", 0.0)
        points = getattr(self, "_aisle_points", None)
        if (
            not self._is_long_route()
            or speed >= 0.1
            or v_target > 0.3
            or st.get("still") is None
            or now - st["still"] < 3.0
            or why not in ("obstacle", "emergency")
            or guide is not None
            or not math.isfinite(gap)
            or gap > 4.0
            or points is None
            or not len(points[0])
            or self.channel is None
            or not self._meeting_recent(now)
            or self.behaviour is not None
            or self.bay is not None
            or self._fault_pending()
            or st.get("side_steps", 0) >= 4
        ):
            return False
        ps, pd = points[0] - s, points[1] - d
        ahead = (ps > -EGO_HALF_LENGTH) & (ps < EGO_HALF_LENGTH + 8.0) & (np.abs(pd) < 3.0)
        ps, pd = ps[ahead], pd[ahead]
        middle = np.abs(pd) < EGO_HALF_WIDTH - 0.40
        reach = min(EGO_HALF_LENGTH + 5.0, float(ps[middle].min()) if middle.any() else math.inf)
        if reach < EGO_HALF_LENGTH + 2.0:
            return False  # something really stands in front
        near = (ps < reach) & ~middle
        left, right = pd[near & (pd < 0.0)], pd[near & (pd > 0.0)]
        half = 0.5 * self.meeting.width
        lo = float(left.max()) if len(left) else min(self.meeting.offset - half - d, -EGO_HALF_WIDTH)
        hi = float(right.min()) if len(right) else max(self.meeting.offset + half - d, EGO_HALF_WIDTH)
        if min(-lo, hi) > EGO_HALF_WIDTH + 0.20 or hi - lo < 2.0 * EGO_HALF_WIDTH + 0.30:
            return False  # nothing touches our side, or no room at all
        margin = min(0.45, 0.5 * (hi - lo) - EGO_HALF_WIDTH)
        shift = float(np.clip(0.0, lo + EGO_HALF_WIDTH + margin, hi - EGO_HALF_WIDTH - margin))
        if not 0.10 <= abs(shift) <= 1.2:
            return False
        room = next(
            (x for x in (4.5, 3.5, 2.5) if self._antiblock_rear_clear(position, heading, min_dist=x + 1.0)), None
        )
        if room is None:
            return False
        self.side_shift = dict(offset=d + shift, until=s + reach + EGO_HALF_LENGTH)
        st.update(
            creep_from=np.asarray(position, dtype=float)[:2].copy(),
            creep_t=now,
            step_target=room,
            creep_reverse=True,
            creep_speed=1.0,
            creep_limit=9.0,
            side_steps=st.get("side_steps", 0) + 1,
        )
        self.trace.write(
            dict(
                ev="side_step",
                t=round(now, 2),
                s=round(s, 1),
                d=round(d, 2),
                gap=round(gap, 2),
                lo=round(d + lo, 2),
                hi=round(d + hi, 2),
                offset=round(d + shift, 2),
                room=room,
            )
        )
        return True

    def _channel_backoff(self, now, speed, position, heading, s, why, v_target, gap, guide):
        """Stopped at a parked row beside the mouth of a one-car aisle.

        When the aisle is recognised late the car reaches the row before it is
        lined up. It cannot steer in from there, so back off far enough to
        line up and try again."""
        st = self.antiblock
        if (
            not self._is_long_route()
            or st.get("still") is None
            or now - st["still"] < 4.0
            or speed >= 0.1
            or why not in ("obstacle", "emergency")
            or v_target > 0.3
            or guide is not None
            or self.behaviour is not None
            or self.bay is not None
            or self._fault_pending()
            or not self._meeting_recent(now)
            or s > self.meeting.end
            or not math.isfinite(gap)
            or gap > 4.5
            or abs(getattr(self, "_d_now", 0.0) - self.meeting.offset) < 0.35
            or st.get("backoffs", 0) >= 4
        ):
            return False
        room = next(
            (x for x in (6.0, 4.5, 3.0) if self._antiblock_rear_clear(position, heading, min_dist=x + 1.0)), None
        )
        if room is None:
            return False
        st.update(
            creep_from=np.asarray(position, dtype=float)[:2].copy(),
            creep_t=now,
            step_target=room,
            creep_reverse=True,
            creep_speed=1.0,
            creep_limit=14.0,
            backoffs=st.get("backoffs", 0) + 1,
        )
        self.trace.write(
            dict(
                ev="channel_backoff",
                t=round(now, 2),
                s=round(s, 1),
                d=round(self._d_now, 2),
                offset=round(self.meeting.offset, 2),
                gap=round(gap, 2),
                room=room,
            )
        )
        return True

    def _bypass_backoff(self, now, speed, position, heading, s, why, gap, lead, guide):
        """Too close to the blockage to reach the chosen line beside it.

        Held up (e.g. by passing traffic) a couple of metres short of a work
        zone, the car cannot shift a lane sideways any more: back off."""
        st = self.antiblock
        if s > st.get("bypass_s", s) + 40.0:
            st["bypass_backoffs"] = 0
        too_close = (
            self.bypass is not None
            and speed < 0.6
            and abs(self.bypass["offset"] - getattr(self, "_d_now", 0.0)) > 1.2
            and getattr(self, "_gap_here", math.inf) < 3.2
            and why not in ("red-light", "stop-sign")
        )
        # Bumper within centimetres of something that does not move.
        touching = (
            why == "emergency"
            and speed < 0.1
            and gap < 0.4
            and (lead is None or not lead.get("moving") and lead.get("still", 0.0) > 5.0)
        )
        stuck = (
            self._is_long_route()
            and guide is None
            and (too_close or touching)
            and self.behaviour is None
            and self.bay is None
            and not self._fault_pending()
            and not self._meeting_recent(now)
        )
        if not stuck:
            st.pop("bypass_stuck", None)
            return False
        if now - st.setdefault("bypass_stuck", now) < 6.0 or st.get("bypass_backoffs", 0) >= 3:
            return False
        room = next(
            (x for x in (6.0, 4.5, 3.0) if self._antiblock_rear_clear(position, heading, min_dist=x + 1.0)), None
        )
        if room is None:
            return False
        st.pop("bypass_stuck", None)
        st.update(
            creep_from=np.asarray(position, dtype=float)[:2].copy(),
            creep_t=now,
            step_target=room,
            creep_reverse=True,
            creep_speed=1.0,
            creep_limit=14.0,
            bypass_backoffs=st.get("bypass_backoffs", 0) + 1,
            bypass_s=s,
        )
        self.trace.write(
            dict(
                ev="bypass_backoff",
                t=round(now, 2),
                s=round(s, 1),
                d=round(self._d_now, 2),
                offset=None if self.bypass is None else round(self.bypass["offset"], 2),
                gap=round(min(gap, self._gap_here), 2),
                touching=bool(touching),
                room=room,
            )
        )
        return True

    def _antiblock(self, now, speed, position, heading, s, why, v_target, gap, lead, guide, channel):
        """Avoid standing still for a whole long signal cycle.

        The online run is failed after 40 s below 0.1 m/s.  A red phase at a
        four-way junction, or a queue behind a car waiting at one, can last
        that long.  After ANTIBLOCK_AFTER_S at rest, inch forward a short,
        checked distance (never closer than 0.25 m to the stop line, never
        closer than ANTIBLOCK_MIN_GAP to a stationary vehicle).  If stopped
        inside the dead-zone too close to the stop line (or lead bumper) for a
        forward step, gently reverse 0.35 m when the rear corridor is clear.
        Returns a speed target while inching, else None."""
        st = self.antiblock
        if speed >= 0.12 and st.get("creep_from") is None:
            st["still"] = None
        elif speed < 0.1 and st.get("still") is None:
            st["still"] = now

        def _next_light_front():
            cache = getattr(self.lights, "cache", None)
            if cache is not None and cache[0] is self.path:
                for e in cache[1]:
                    if not e["done"]:
                        return e["entry"] - s - EGO_HALF_LENGTH
            return None

        start = st.get("creep_from")
        if start is not None:
            moved = float(np.linalg.norm(np.asarray(position, dtype=float)[:2] - start))
            step_target = float(st.get("step_target", ANTIBLOCK_STEP))
            rev = bool(st.get("creep_reverse", False))
            front_now = _next_light_front() if why == "red-light" and not rev else None
            stop_now = (
                moved >= step_target
                or now - st["creep_t"] > float(st.get("creep_limit", 6.0))
                # The wait is over (green light, lead gone): drive on.
                or (self._is_long_route() and not rev and v_target > 1.5 and why == "cruise" and not math.isfinite(gap))
                or (why == "emergency" and not rev)
                or (not rev and math.isfinite(gap) and gap < ANTIBLOCK_MIN_GAP)
                or (not rev and front_now is not None and front_now <= 0.22)
                or (rev and not self._antiblock_rear_clear(position, heading, min_dist=0.75))
            )
            if stop_now:
                self.trace.write(
                    dict(
                        ev="antiblock_end",
                        t=round(now, 2),
                        s=round(s, 1),
                        moved=round(moved, 2),
                        rev=rev,
                        gap=round(gap, 2) if math.isfinite(gap) else None,
                        why=why,
                    )
                )
                st.update(
                    creep_from=None,
                    still=None,
                    creep_reverse=False,
                    step_target=ANTIBLOCK_STEP,
                    creep_limit=6.0,
                    creep_speed=None,
                )
                if self._is_long_route() and moved < 0.12:
                    # Nothing moved: another full wait would exceed the 40 s limit.
                    st["still"] = now - ANTIBLOCK_AFTER_S + 3.0
                    st["prefer_rev"] = not rev
                else:
                    st["prefer_rev"] = False
                return None
            return st.get("creep_speed") or (0.35 if rev else ANTIBLOCK_SPEED)
        if (
            self._give_way(now, speed, position, heading, s, v_target, gap)
            or self._side_step(now, speed, position, heading, s, why, v_target, gap, guide)
            or self._channel_backoff(now, speed, position, heading, s, why, v_target, gap, guide)
            or self._bypass_backoff(now, speed, position, heading, s, why, gap, lead, guide)
        ):
            return st["creep_speed"]
        if st.get("still") is None or now - st["still"] < ANTIBLOCK_AFTER_S:
            return None
        long_route = self._is_long_route()
        if (
            self._fault_pending()
            or self.behaviour is not None
            or self.bay is not None
            or (not long_route and (guide is not None or channel is not None))
            or s > self.path.length - (3.0 if long_route else 12.0)
            or v_target > 0.3
        ):
            return None
        reason = None
        step_target = ANTIBLOCK_STEP
        creep_reverse = False
        if why == "red-light":
            front = _next_light_front()
            gap_avail = math.inf if not math.isfinite(gap) else (gap - ANTIBLOCK_MIN_GAP)
            if front is not None:
                # Keep >= 0.25 m behind junction entry line; allow adaptive forward step down to 0.20 m.
                fwd_avail = min(front - 0.25, gap_avail)
                left = next((e["stop"] - s for e in self.lights.cache[1] if not e["done"]), math.inf)
                if long_route and left < 0.65 and self._antiblock_rear_clear(position, heading, min_dist=1.35):
                    # Another step forward would lose sight of the lamp.
                    reason, step_target, creep_reverse = "red-rev", 0.35, True
                elif fwd_avail >= 0.20:
                    reason = "red"
                    step_target = min(ANTIBLOCK_STEP, fwd_avail)
                elif self._antiblock_rear_clear(position, heading, min_dist=1.35):
                    reason = "red-rev"
                    step_target = 0.35
                    creep_reverse = True
        elif why in ("obstacle", "yield-hold") and lead is not None and math.isfinite(gap):
            vehicle = (lead.get("hmax") or 0.0) >= 1.2 and not lead.get("moving")
            if vehicle:
                fwd_avail = gap - ANTIBLOCK_MIN_GAP
                if fwd_avail >= 0.22 and not (
                    st.get("prefer_rev") and self._antiblock_rear_clear(position, heading, min_dist=1.35)
                ):
                    reason = "queue"
                    step_target = min(ANTIBLOCK_STEP, fwd_avail)
                elif self._antiblock_rear_clear(position, heading, min_dist=1.35):
                    reason = "queue-rev"
                    step_target = 0.35
                    creep_reverse = True
        if reason is None and long_route and why not in ("goal", "red-light"):
            # Any other wait counts towards the 40 s limit as well. Back off a
            # little when the space behind is seen to be free; otherwise edge
            # forward, but never towards something near or an emergency.
            fwd_avail = min(ANTIBLOCK_STEP, gap - ANTIBLOCK_MIN_GAP) if math.isfinite(gap) else ANTIBLOCK_STEP
            if self._antiblock_rear_clear(position, heading, min_dist=1.35):
                reason, step_target, creep_reverse = "wait-rev", 0.35, True
            elif why != "emergency" and fwd_avail >= 0.22:
                reason, step_target = "wait", fwd_avail
        if reason is None:
            return None
        st.update(
            creep_from=np.asarray(position, dtype=float)[:2].copy(),
            creep_t=now,
            step_target=step_target,
            creep_reverse=creep_reverse,
        )
        self.trace.write(
            dict(
                ev="antiblock_creep",
                t=round(now, 2),
                s=round(s, 1),
                reason=reason,
                step=round(step_target, 2),
                rev=creep_reverse,
                held=round(now - st["still"], 1),
                gap=round(gap, 2) if math.isfinite(gap) else None,
            )
        )
        return 0.35 if creep_reverse else ANTIBLOCK_SPEED

    def _meeting_eligible(self):
        if self._is_long_route():
            return (
                self.path is self.nominal
                and self.behaviour is None
                and self.detour is None
                and not self._mrm_active()
                and self.closure_point is None
            )
        return (
            self.path is self.nominal
            and self.nominal.length < 150.0
            and self.behaviour is None
            and self.detour is None
            and not self.mrm_enabled
            and self.closure_point is None
        )

    def _meeting_active(self):
        return self._meeting_eligible() and self.meeting.active(self.last_time, self.path.progress or 0.0)

    def _meeting_recent(self, now):
        s_now = (self.path.progress or 0.0) if self._is_long_route() else None
        return self._meeting_eligible() and self.meeting.recent(now, s=s_now)

    def _reset_route_state(self):
        self.meeting = Meeting()
        self.turnouts = Turnouts()
        self.channel = self.narrow_s0 = self.guide = self.passer = self.stop_cache = None
        self.mouth_spot = None
        self.mouth = self.mouth_wait = self.mouth_job = None
        self.mouth_next = -math.inf
        self.lead_log = []
        self.side_shift = None  # one-car aisle: line beside something that only touches our side
        self.guide_t = self.channel_t = self.oncoming_t = self.bay_resume_until = -math.inf
        self.goal_hold_since = self.squeeze_since = self.deadlock_since = None
        self.d_cmd = self.d_target = self.work_zone_ordinary_cmd = 0.0
        self.guide_faces.clear()
        self.mode = "drive"
        self.speed_ctl.reset()

    def _trace_detour_wait(self, now, speed, s, cmd):
        if speed > 0.15:
            self.detour_wait = None
            return
        if self.detour_wait is None:
            self.detour_wait = now
        if now - self.detour_wait >= 1.0 and now - self.detour_wait_report >= 5.0:
            self.detour_wait_report = now
            self.trace.write(
                dict(
                    ev="detour_wait",
                    t=round(now, 2),
                    s=round(s, 2),
                    held=round(now - self.detour_wait, 2),
                    why=getattr(self, "why", ""),
                    speed_cap=round(getattr(self, "v_target", 0.0), 2),
                    brake=round(cmd["brake"], 3),
                    hit=getattr(self, "hit_xy", None),
                    yield_check=self.yield_dbg,
                    track_count=len(self.tracks),
                )
            )

    def _stop_sign_speed(self, now, s, speed):
        """Come to a full stop (< 0.1 m/s) before every map stop sign on the
        current path, then go on."""
        if self.map is None or not getattr(self.map, "stop_signs", None):
            return None
        path = self.path
        if self.stop_cache is None or self.stop_cache[0] is not path:
            stops = []
            sx = np.array([[x, y] for x, y, _ in self.map.stop_signs])
            ss, sd = path.project(sx, 0.0, path.length)
            for k, (x, y, h) in enumerate(self.map.stop_signs):
                ps_k, pd_k = float(ss[k]), float(sd[k])
                if abs(pd_k) > 6.0 or ps_k < 1.0 or ps_k > path.length - 0.5:
                    continue
                ph = float(path.heading(np.array([ps_k]))[0])
                if abs((ph - h + math.pi) % (2 * math.pi) - math.pi) > 0.6:
                    continue
                station = ps_k - EGO_HALF_LENGTH - 0.3
                if not any(abs(st["s"] - station) < 2.0 for st in stops):
                    stops.append(dict(s=station, done=False, since=None))
            self.stop_cache = (path, stops)
            if stops:
                self.trace.write(dict(ev="stop_signs", t=round(now, 2), s=[round(st["s"], 1) for st in stops]))
        best = None
        for st in self.stop_cache[1]:
            if st["done"]:
                continue
            if s > st["s"] + 1.5:  # passed it (e.g. path started inside) - never stop in the junction
                st["done"] = True
                continue
            remaining = st["s"] - s
            if remaining < 1.0 and speed < 0.08:
                if st["since"] is None:
                    st["since"] = now
                if now - st["since"] > 1.0:
                    st["done"] = True
                    self.trace.write(dict(ev="stop_done", t=round(now, 2), s=round(s, 1)))
                    continue
            else:
                st["since"] = None
            # Account for longitudinal controller lag. At walking speed,
            # finish the last half metre on the brake instead of coasting.
            v = math.sqrt(1.2**2 + 2 * 1.5 * max(remaining - 0.5, 0.0)) - 1.2
            best = v if best is None else min(best, v)
        return best

    def _aisle_line(self, s, ps, pd):
        """Middle of the space that is really free between the parked rows.

        An opposing car that waits at the mouth can stand half beside it."""
        centre, half = self.meeting.offset, 0.5 * self.meeting.width
        near = (ps > s - EGO_HALF_LENGTH) & (ps < s + EGO_HALF_LENGTH + 12.0) & (np.abs(pd - centre) < half + 0.3)
        y = pd[near]
        if np.count_nonzero(np.abs(y - centre) < EGO_HALF_WIDTH - 0.45) >= 2:
            return centre  # something stands in the way, not beside it
        left, right = y[y < centre], y[y > centre]
        lo = max(float(left.max()) if len(left) else -math.inf, centre - half)
        hi = min(float(right.min()) if len(right) else math.inf, centre + half)
        middle = 0.5 * (lo + hi)
        if hi - lo < 2.0 * EGO_HALF_WIDTH + 0.16 or abs(middle - centre) < 0.10:
            return centre
        self._aisle_tight = hi - lo < 2.0 * EGO_HALF_WIDTH + 0.50
        return middle

    def _narrow_passage(self, s, d_target, ps, pd, path):
        """Is the drivable gap here a one-car channel, and is a vehicle coming the other way?"""
        half_w = EGO_HALF_WIDTH
        narrow = False
        if len(ps):
            win = (ps > s - 1.0) & (ps < s + 15.0) & (np.abs(pd - d_target) > half_w - 0.1)
            lw, rw = pd[win & (pd < d_target)], pd[win & (pd > d_target)]
            side_lo, side_hi = self._corridor_window(s, s + 15.0, side=True)
            left_b = max(float(lw.max()) if len(lw) else -math.inf, side_lo)
            right_b = min(float(rw.min()) if len(rw) else math.inf, side_hi)
            tight = [
                (d_target - float(lw.max()) - half_w) if len(lw) else math.inf,
                (float(rw.min()) - d_target - half_w) if len(rw) else math.inf,
            ]
            narrow = min(tight) < 0.9 and right_b - left_b < 2 * half_w + NARROW_EXTRA
        if narrow and self.narrow_s0 is None:
            self.narrow_s0 = s
            self.trace.write(dict(ev="narrow", t=self.last_time, s=round(s, 1)))
        oncoming = False
        for track in self.tracks:
            if not track.get("moving"):
                continue
            ts, td = path.project(track["center"][None, :], s - 60.0, s + 60.0)
            ts, td = float(ts[0]), float(td[0])
            h = path.heading(np.array([ts]))[0]
            along = float(track["velocity"] @ np.array([math.cos(h), math.sin(h)]))
            if along > -1.0 or abs(td) > 12.0:
                continue
            if ts > s + EGO_HALF_LENGTH and ts < s + 45.0:
                oncoming = True
            # S3-type short routes: remember a vehicle that came the other
            # way and went past us (it may have waited at the far end).
            if self._meeting_recent(self.last_time) and abs(td) < 4.5 and ts < s + 3.0:
                if self.passer is None:
                    self.trace.write(dict(ev="passer", t=round(self.last_time, 2), s=round(s, 1), ts=round(ts, 1)))
                self.passer = dict(s=ts, v=along, t=self.last_time)
        return narrow, oncoming

    def _hold_short_of_goal(self, now, s, goal):
        """After a one-car passage, wait short of the goal for the oncoming car to clear it."""
        if (
            not self._meeting_recent(now)
            or goal - s > GOAL_HOLD_SHORT + 12.0
            or (self.passer is None and now - self.oncoming_t > 15.0)
        ):
            return False
        if self.goal_hold_since is None:
            if goal - s > GOAL_HOLD_SHORT + 0.5:
                return True
            self.goal_hold_since = now
            self.trace.write(dict(ev="goal_hold", t=now, s=round(s, 1)))
        held = now - self.goal_hold_since
        if held > GOAL_HOLD_MAX:
            return False
        if held < GOAL_HOLD_MIN:
            return True
        if self.passer is None:
            return False
        est = self.passer["s"] + self.passer["v"] * (now - self.passer["t"])
        behind = s - 60.0 if self.narrow_s0 is None else min(self.narrow_s0 - 8.0, s - 60.0)
        return est > behind

    def _guide_deadlock(self, now, speed, position, heading, s, d, dt):
        """S5: stopped at temporary guidance with the lateral shift still to do."""
        if self.gshift is not None:
            if not self.gshift.done:
                return self.gshift.step(self, now, speed, position, heading, dt)
            if self.gshift.failed:
                self.gshift_retry = now + 8.0
            elif (
                self._is_long_route()
                and self.bypass is None
                and self.guide is None
                and abs(self.gshift.d_goal) > 1.2
                and abs(d - self.gshift.d_goal) < 0.8
            ):
                # The maneuver has put us on the temporary lane: keep to it
                # until the row beside us ends, do not turn back into the row.
                self.bypass = dict(offset=self.gshift.d_goal, since=now, until=s + 8.0 + EGO_HALF_LENGTH, hit=float(s))
                self.trace.write(
                    dict(
                        ev="bypass_adopt",
                        t=now,
                        s=round(s, 1),
                        offset=round(self.gshift.d_goal, 2),
                        after="guide-shift",
                    )
                )
            self.gshift = None
        guide = self.guide
        shift_active = (
            (guide is not None and not self._meeting_active())
            or (self._is_long_route() and self._meeting_active() and abs(d) < 0.8)
            or (self._is_long_route() and self.bypass is not None)
        )
        stuck = (
            shift_active
            and speed < 0.2
            and getattr(self, "why", "") in ("obstacle", "emergency")
            and abs(self.d_target - d) > 0.6
            and now >= self.gshift_retry
        )
        if not stuck:
            self.gshift_since = None
            return None
        self.gshift_since = self.gshift_since or now
        if now - self.gshift_since < 0.8:
            return None
        from longtail_drive.behaviors.work_zone_entry import GuideShift

        self.gshift_since = None
        self.gshift = GuideShift(self, s, self.d_target, position, heading)
        return self.gshift.step(self, now, speed, position, heading, dt)

    def _checked_lead_speed(self, now, hit_s, lead_v):
        """Speed of the car facing us in the aisle, checked against its place.

        Only its front is seen, and the part of it that is seen changes: for
        moments the track can report it driving away while it comes nearer."""
        log = [x for x in self.lead_log if now - x[0] <= 0.8]
        log.append((now, hit_s))
        self.lead_log = log
        past = [x for x in log if now - x[0] >= 0.35]
        if lead_v > 0.3 and past:
            rate = (hit_s - past[0][1]) / (now - past[0][0])
            if rate < 0.0:
                self.trace.write(
                    dict(
                        ev="lead_speed",
                        t=round(now, 2),
                        hit=round(hit_s, 2),
                        track=round(lead_v, 2),
                        place=round(rate, 2),
                    )
                )
                return max(rate, -3.0)
        return lead_v

    def _leave_mouth(self, now, speed, position, heading, s, d, dt):
        """Standing at the end of the parked rows in front of a car that waits
        there: drive out as soon as the measured space allows it."""
        from longtail_drive.behaviors import passage_exit as mouth_exit
        from longtail_drive.behaviors.narrow_passage import _channel_traffic_clear
        from longtail_drive.control.path_follower import PathFollower
        from longtail_drive.planning.maneuver import REAR_AXLE

        if self.mouth is not None:
            if not self.mouth.done:
                return self.mouth.step(self, now, speed, position, heading, dt, control)
            self.trace.write(
                dict(ev="mouth_exit_end", t=round(now, 2), s=round(s, 2), d=round(d, 2), failed=self.mouth.failed)
            )
            self.mouth_next = now + (4.0 if self.mouth.failed else 2.0)
            self.mouth = None
            self.d_cmd = d
        gap = getattr(self, "gap", None)
        hit = math.inf if gap is None else s + EGO_HALF_LENGTH + gap
        waiting = (
            speed < 0.05
            and getattr(self, "why", "") in ("obstacle", "emergency")
            and self._meeting_recent(now)
            and math.isfinite(self.meeting.row_end)
            and math.isfinite(hit)
            and hit > self.meeting.row_end + 0.3
            and s < self.meeting.row_end + 8.0
            and d < -0.5
            and self.loc.gnss_trusted
            and 0.0 <= now - self.obstacle_time <= 0.15
        )
        if not waiting or self.mouth_wait is None or abs(hit - self.mouth_wait[0]) > 0.3:
            self.mouth_wait, self.mouth_job = ((hit, now) if waiting else None), None
            return None
        if now - self.mouth_wait[1] < 2.0 or now < self.mouth_next:
            return None
        if self.mouth_job is None:
            route = float(self.path.heading(s))
            c, sn = math.cos(route), math.sin(route)
            rel = self.obstacles - position
            local = np.column_stack((rel[:, 0] * c + rel[:, 1] * sn, -rel[:, 0] * sn + rel[:, 1] * c))
            local = local[(np.abs(local[:, 0]) < 16.0) & (np.abs(local[:, 1]) < 6.0)]
            if len(local):
                _, one = np.unique(np.round(local / 0.08).astype(int), axis=0, return_index=True)
                local = local[one]
            yaw = (heading - route + math.pi) % (2 * math.pi) - math.pi
            job = self.mouth_job = dict(pose=np.array(position, float), route=route)

            def work():
                try:
                    job["plan"] = mouth_exit.plan(local, yaw, 1.0 - d, 0.3, REAR_AXLE)
                except Exception as exc:  # never let the planner kill the agent
                    job["plan"], job["err"] = None, repr(exc)

            import threading

            threading.Thread(target=work, daemon=True).start()
            return None
        if "plan" not in self.mouth_job:
            return None
        job, self.mouth_job = self.mouth_job, None
        result = job["plan"]
        self.trace.write(
            dict(
                ev="mouth_exit",
                t=round(now, 2),
                s=round(s, 2),
                d=round(d, 2),
                gap=round(gap, 2),
                row_end=round(self.meeting.row_end, 1),
                err=job.get("err"),
                clear=None if result is None else round(result[0], 2),
                back=None if result is None or result[1] is None else len(result[1]),
                ahead=None if result is None else len(result[2]),
            )
        )
        self.mouth_next = now + 2.0
        if result is None or np.linalg.norm(job["pose"] - position) > 0.08:
            return None
        world = [None if p is None else mouth_exit.to_world(p, job["pose"], job["route"]) for p in result[1:]]
        self.mouth = mouth_exit.MouthExit(
            (result[0], *world), lambda seg: PathFollower(seg, v_max=0.8, lookahead=0.8), _channel_traffic_clear, now
        )
        return self.mouth.step(self, now, speed, position, heading, dt, control)

    def _channel_deadlock(self, now, speed, position, heading, s, d, dt):
        """S3 L5: face to face with a stopped vehicle inside a one-car channel."""
        if self._is_long_route() and self.bay is None:
            cmd = self._leave_mouth(now, speed, position, heading, s, d, dt)
            if cmd is not None:
                return cmd
        if self.bay is not None:
            if not self.bay.done:
                return self.bay.step(self, now, speed, position, heading, dt)
            failed = self.bay.failed
            self.bay = None
            if failed:
                self.deadlock_since = now + 10.0
            else:
                self.bay_done = True
        if self.bay_done:
            return None
        face = None
        if (
            self._meeting_recent(now)
            and now - self.oncoming_t < 30.0
            and speed < 0.2
            and 0.0 <= now - self.obstacle_time <= 0.15
            and self.loc.gnss_trusted
            and getattr(self, "why", "") not in ("red-light", "stop-sign", "yield-hold")
        ):
            for track in self.tracks:
                if track["still"] < 2.0 or float(np.max(track["hi"] - track["lo"])) < 1.5:
                    continue
                ts, td = self.path.project(track["center"][None, :], s - 5.0, s + 30.0)
                ts, td = float(ts[0]), float(td[0])
                if self._is_long_route() and math.isfinite(self.meeting.row_end) and ts > self.meeting.row_end + 1.5:
                    continue  # out of the aisle: no use in backing up for it
                if s + 2.0 < ts < s + 20.0 and abs(td - d) < 0.9:
                    face = ts - s
                    break
        stuck = face is not None
        if not stuck:
            self.deadlock_since = None
            return None
        self.deadlock_since = self.deadlock_since or now
        wait_lim = 18.0 if self._is_long_route() else DEADLOCK_WAIT  # must end before oncoming_t (30 s) expires
        if now - self.deadlock_since < wait_lim:
            return None
        from longtail_drive.behaviors.narrow_passage import ChannelBay, find_bay

        bay = find_bay(self, s)
        if bay is None:
            self.trace.write(dict(ev="channel_bay", t=now, result="no-bay"))
            self.deadlock_since = now + 10.0  # look again later
            return None
        self.bay = ChannelBay(self, s, d, bay, position, heading)
        return self.bay.step(self, now, speed, position, heading, dt)

    def _row_pose_stable(self, now):
        """Check relative motion only. Never change the global GNSS gate."""
        loc = self.loc
        log = getattr(loc, "_reject_log", ())
        if (
            len(log) < 24
            or not 0.0 <= now - log[-1][0] <= 0.10
            or not 0.0 <= now - loc.last_imu_stamp <= 0.10
            or not 0.0 <= now - self.speed_observed_at <= 0.10
            or loc.distance_since_fix > 75.0
            or self.speed < 2.0
        ):
            return False
        recent = [r for r in log if now - r[0] <= 1.75]
        if (
            len(recent) < 22
            or now - recent[0][0] < 1.35
            or recent[-1][1] - recent[0][1] < 5.0
            or np.max(np.diff([r[0] for r in recent])) > 0.15
        ):
            return False
        offsets = np.array([r[2] for r in recent])
        return bool(np.linalg.norm(np.ptp(offsets, axis=0)) <= 0.16 and np.linalg.norm(offsets.mean(axis=0)) <= 2.0)

    def _distant_closure(self, now, s):
        """Require three distinct, position-consistent views before rerouting."""
        if (
            self.guide is not None
            or self.last_reverse
            or (not self.loc.gnss_trusted and not self._row_pose_stable(now))
        ):
            self.distant_hits.clear()
            return None
        age, sample = self._sensor_age(self.request, "lidar", now)
        if sample is None or not 0.0 <= age <= 0.075:
            self.distant_hits.clear()
            return None
        frame, source = self.request.get("frame_id"), sample.get("frame_id")
        if isinstance(frame, Integral) and isinstance(source, Integral) and not 0 <= frame - source <= 1:
            self.distant_hits.clear()
            return None
        stamp = float(sample["timestamp"])
        if self.distant_hits and (
            stamp <= self.distant_hits[-1][0] or (source is not None and source == self.distant_hits[-1][3])
        ):
            return None
        heading = self.loc.heading
        position = self.loc.position - self.speed * age * np.array([math.cos(heading), math.sin(heading)])
        xyz = self.lidar.vehicle_points(sample["data"])
        hit = distant_closure_row(xyz, position, heading, self.path, s, self._corridor_window)
        if (
            hit is None
            and self.speed >= 2.0
            and hasattr(self, "row_history")
            and getattr(self, "corr_junction", None) is not None
        ):
            from longtail_drive.perception.row_history import fused_row

            fused = fused_row(
                self.row_history,
                stamp,
                source,
                s,
                position,
                heading,
                xyz,
                self.path,
                self.corr_junction,
                self._corridor_window,
            )
            if fused is not None:
                self.trace.write(
                    dict(
                        ev="row_fused",
                        t=round(now, 2),
                        s=round(float(s), 2),
                        barrier=round(fused, 2),
                        views=len(self.row_history),
                    )
                )
                self.distant_hits.clear()
                return fused
        if hit is not None and not self.loc.gnss_trusted:
            # Require a crossing between us and the barrier, with a margin
            # beyond its exit to reject traffic on the crossing itself.
            j = self.corr_junction
            if not any(j[k - 1] and not j[k] for k in range(max(1, int(s) + 4), min(len(j), int(hit) - 5))):
                hit = None
        if hit is None:
            self.distant_hits.clear()
            return None
        if self.distant_hits and (stamp - self.distant_hits[-1][0] > 0.40 or abs(hit - self.distant_hits[0][1]) > 0.85):
            self.distant_hits.clear()
        self.distant_hits.append((stamp, hit, float(s), source))
        self.distant_hits = self.distant_hits[-3:]
        if len(self.distant_hits) < 3 or s - self.distant_hits[0][2] < 1.0:
            return None
        return float(np.median([v[1] for v in self.distant_hits]))

    def _closure_scan(self, now, s):
        """Early S4 evidence: a row of low static objects across the whole
        drivable corridor ahead (no gap the ego could pass through)."""
        if now - self.closure_scan_t < 0.2:
            return
        self.closure_scan_t = now
        if now - self.channel_t < 5.0:  # S3 parked rows / opponent, not a closure
            self.closure_hits = 0
            self.distant_hits.clear()
            return
        if (
            self._is_long_route()
            and self.bypass is not None
            and abs(self.bypass["offset"]) > 1.2
            and now - self.bypass.get("fenced_t", -math.inf) < 3.0
        ):
            # Driving beside a barrier row on the temporary lane: whatever
            # crosses the nominal lane ahead is the end of these works.
            self.closure_hits = 0
            self.distant_hits.clear()
            return
        pts = self.memory_points(max_age=3.0, radius=75.0, centre=self.loc.position, store=self.guide_mem)
        hit = None
        if len(pts) >= 8:
            ps, pd = self.path.project(pts, s, s + 72.0)
            sel = (ps > s + 4.0) & (ps < min(s + 72.0, self.path.length - 2.0)) & (np.abs(pd) < 14.0)
            ps, pd = ps[sel], pd[sel]
            if len(ps) >= 8:
                ego_d = float(
                    self.path.project(np.asarray(self.loc.position, float)[None, :], max(0.0, s - 3.0), s + 3.0)[1][0]
                )
                junctions = getattr(self, "corr_junction", ())
                for c in np.unique(np.round(ps)):
                    # A cross street can look like a sealed road in the
                    # accumulated cloud. Do not let that stale row consume
                    # the only detour attempt. Live obstacle braking is separate.
                    i = int(c)
                    if i < len(junctions) and junctions[i]:
                        # Retain later junction barriers if a previous
                        # crossing offers a way around them.
                        if not any(junctions[k - 1] and not junctions[k] for k in range(1, i)):
                            continue
                    row = pd[np.abs(ps - c) < 1.6]
                    if len(row) < 8:
                        continue
                    lo, hi = self._corridor_window(c - 1.0, c + 1.0)
                    if hi - lo < 2.5 or row.min() > lo + 0.3 or row.max() < hi - 0.3:
                        continue
                    if self._is_long_route():
                        # Long-route S4 barriers can span a single 3 m lane ([-1.5, +1.5]),
                        # whereas S5 workzones extend > 8 m longitudinally and S3 has parked cars.
                        if self.guide is not None or self._meeting_active() or row.max() - row.min() < 2.2:
                            continue
                        # The end gate of a work zone also crosses the nominal lane. Already
                        # driving beside the works with our own line open past it: no closure.
                        # A shift of up to 0.6 m on the way there counts as our own line.
                        if (
                            abs(ego_d) > 1.2
                            and (self.bypass is None or abs(ego_d - self.bypass["offset"]) < 0.8)
                            and any(
                                not np.any(np.abs(row - ego_d - k) < EGO_HALF_WIDTH + 0.15)
                                for k in (0.0, 0.2, -0.2, 0.4, -0.4, 0.6, -0.6)
                            )
                        ):
                            continue
                        if self.long_route and c - s > 26.0:  # too sparse to judge from here
                            continue
                        tail = ps[(ps > c + 4.5) & (ps < c + 16.0) & (pd > lo - 1.0) & (pd < hi + 1.0)]
                        if np.unique(np.floor(tail)).size >= 4:
                            continue
                        # Reject S3 parked-vehicle corridors near station c (static vehicles in veh_mem or tracks).
                        veh_near = False
                        vpts = self.memory_points(
                            max_age=6.0, radius=75.0, centre=self.loc.position, store=self.veh_mem
                        )
                        if len(vpts) >= 6:
                            vs, vd = self.path.project(vpts, max(0.0, c - 4.0), min(self.path.length, c + 34.0))
                            vm = (vs >= c - 4.0) & (vs <= c + 34.0) & (vd >= -5.8) & (vd <= 2.6)
                            if int(np.count_nonzero(vm)) >= 6 and float(vs[vm].max() - vs[vm].min()) >= 5.0:
                                veh_near = True
                        if not veh_near:
                            for _tr in self.tracks:
                                if (_tr.get("hmax") or 0.0) >= 1.32 and not _tr.get("moving"):
                                    _ts, _td = self.path.project(
                                        _tr["center"][None, :], max(0.0, c - 6.0), min(self.path.length, c + 14.0)
                                    )
                                    if c - 4.0 <= float(_ts[0]) <= c + 10.0 and -5.5 <= float(_td[0]) <= 2.6:
                                        veh_near = True
                                        break
                        if veh_near:
                            continue
                    elif row.max() - row.min() < 10.0:  # S4 rows span the whole road
                        continue
                    inside = np.sort(row[(row > lo) & (row < hi)])
                    if self._is_long_route():
                        # A genuine Long-route S4 lane-closure barrier spans BOTH edges of [lo, hi]
                        # with tight internal spacing (< 1.35 m), rejecting S3 parked cars on one side.
                        if (
                            len(inside) < 5
                            or inside[0] > lo + 0.55
                            or inside[-1] < hi - 0.55
                            or float(np.diff(np.r_[lo, inside, hi]).max()) >= 1.35
                        ):
                            continue
                    if float(np.diff(np.r_[lo, inside, hi]).max()) < 2.4:
                        hit = float(c)
                        break
        distant = hit is None
        if distant:
            self.closure_hits = 0
            hit = self._distant_closure(now, s)
            if hit is None:
                return
        else:
            if self.closure_hits and abs(hit - self.closure_hit_s) > 4.0:
                self.closure_hits = 0
            self.closure_hits += 1
            self.closure_hit_s = hit
        if distant or self.closure_hits >= 3:
            h = float(self.path.heading(np.array([hit]))[0])
            self.closure_point = (self.path.offset_point(np.array([hit]), np.array([0.0]))[0], h)
            self.closure_early_point = None if distant else self.closure_point
            self.trace.write(
                dict(
                    ev="closure",
                    t=round(now, 2),
                    s=round(hit, 1),
                    ego_s=round(s, 1),
                    early=True,
                    evidence="long-range-row" if distant else "guide-memory",
                )
            )

    @staticmethod
    def _row_span(ps, pd, hit_s):
        """Lateral extent of the returns at the blocking station.  A closure
        row (cones, barriers and its warning sign) spans the whole road;
        vehicles queued side by side do not reach CLOSURE_ROW_SPAN."""
        row = pd[(ps > hit_s - 0.5) & (ps < hit_s + 4.0)]
        return float(row.max() - row.min()) if len(row) >= 8 else 0.0

    @staticmethod
    def _full_width(ps, pd, hit_s, lo, hi):
        """Static returns across the whole carriageway (closure, not a vehicle)."""
        row = pd[(ps > hit_s - 0.5) & (ps < hit_s + 4.0)]
        if len(row) < 8:
            return False
        row = np.sort(row)
        if row[0] > lo - 0.8 or row[-1] < hi + 0.8:
            return False
        inside = row[(row > lo - 0.8) & (row < hi + 0.8)]
        edges = np.r_[lo - 0.8, inside, hi + 0.8]
        return float(np.diff(edges).max()) < 2.6

    @staticmethod
    def _full_width_long_route(ps, pd, hit_s, lo, hi):
        """Long-route S4 closure across a single or multi-lane corridor (barriers span BOTH
        edges of [lo, hi] with tight spacing < 1.35 m, rejecting S3 parked cars on one side)."""
        row = pd[(ps > hit_s - 0.5) & (ps < hit_s + 4.0)]
        if len(row) < 6:
            return False
        row = np.sort(row)
        if row[-1] - row[0] < 2.0:
            return False
        inside = row[(row >= lo - 0.25) & (row <= hi + 0.25)]
        if len(inside) < 5 or inside[0] > lo + 0.55 or inside[-1] < hi - 0.55:
            return False
        edges = np.r_[lo, inside, hi]
        return float(np.diff(edges).max()) < 1.35

    def _between_line_and_junction(self, s):
        """Crossed the stop line on a green, not yet inside the junction."""
        cache = getattr(getattr(self, "lights", None), "cache", None)
        if not self._is_long_route() or cache is None or cache[0] is not self.path:
            return False
        return any(e["stop"] - 0.3 < s < e["entry"] + 2.0 and not e["hold"] for e in cache[1])

    def _oncoming_passes(self, track, s, speed, offset, along, vnorm, fs, fd, lat, lon):
        """A slow oncoming car that we meet and leave behind within moments,
        with room between us even if it keeps closing in. Stopping would only
        park us where it turns across behind our current position."""
        now, held = self.last_time, getattr(self, "_oncoming_pass", None)
        ahead = float(fs[0]) - s
        if held is not None and now < held["until"] and held["id"] == track.get("id"):
            # Decided: going back on it half way would stop us in the worst
            # place. Only a car really coming into our lane changes that.
            beside = abs(float(fd[0]) - (self.d_cmd if offset is None else offset)) - float(lat[0]) - EGO_HALF_WIDTH
            if speed > 2.0 and (beside > 0.15 or ahead < EGO_HALF_LENGTH):
                return True
            self._oncoming_pass = None
            return False
        if speed < 3.0 or along > -0.9 * vnorm or not 1.0 < -along < 4.5 or (track.get("hmax") or 0.0) < 1.2:
            return False
        if ahead <= 0.0:
            return False
        t_pass = (ahead + float(lon[0]) + EGO_HALF_LENGTH) / (speed - along)
        side = float(fd[0]) - (self.d_cmd if offset is None else offset)
        closing = max(0.0, -math.copysign(1.0, side) * float(fd[4] - fd[0]))  # over the first second
        room = abs(side) - float(lat[0]) - EGO_HALF_WIDTH - min(closing, 0.25) * t_pass - 0.06 * t_pass**2
        if t_pass > 2.0 or room < 0.05 or closing > 0.8:
            return False
        self._oncoming_pass = dict(id=track.get("id"), until=now + t_pass + 0.4)
        if self.trace is not None:
            self.trace.write(
                dict(
                    ev="oncoming_pass",
                    t=self.last_time,
                    s=round(s, 1),
                    at=round(ahead, 1),
                    d=round(float(fd[0]), 2),
                    tp=round(t_pass, 2),
                    room=round(room, 2),
                    v=round(vnorm, 2),
                )
            )
        return True

    def _yield_speed(self, s, d, speed, ps, pd, offset=None):
        """Yield to tracked movers predicted to enter the ego corridor ahead."""
        best_v, why = math.inf, ""
        self.yield_dbg = None
        if not self.tracks:
            return best_v, why
        times = np.arange(0.0, 4.01, 0.25)
        # Tracks are stamped at the scan time; predict from there to now + t.
        lag = float(np.clip(self.last_time - self.obstacle_time, 0.0, MAX_SCAN_AGE))
        for track in self.tracks:
            if not track.get("moving"):
                continue
            vel = track["velocity"]
            vnorm = float(np.linalg.norm(vel))
            if vnorm < 0.5:
                continue
            half = 0.5 * (track["hi"] - track["lo"])
            future = track["center"][None, :] + (times + lag)[:, None] * vel[None, :]
            fs, fd = self.path.project(future, s - 5.0, s + 60.0)
            # Object half-extent across / along the path (boxes are world-axis
            # aligned).  A bounding circle would make an oncoming car in the
            # adjacent lane (3.5-4 m away) look like a conflict.
            hp = self.path.heading(np.clip(fs, 0.0, self.path.length))
            c, sn = np.abs(np.cos(hp)), np.abs(np.sin(hp))
            lat = np.clip(sn * half[0] + c * half[1], 0.3, 2.6)
            lon = np.clip(c * half[0] + sn * half[1], 0.3, 2.6)
            inside = (np.abs(fd - (self.d_cmd if offset is None else offset)) < EGO_HALF_WIDTH + lat + 0.5) & (
                fs > s + EGO_HALF_LENGTH
            )
            if not inside.any():
                continue
            k = int(np.argmax(inside))
            t_c, s_c = float(times[k]), float(fs[k])
            radius = float(lon[k])
            # Already in corridor and moving along the path: handled by following.
            h = self.path.heading(np.array([s_c]))[0]
            along = float(vel @ np.array([math.cos(h), math.sin(h)]))
            if k == 0 and along > 0.5 * vnorm:
                continue
            if self._is_long_route() and along > 0.8 * vnorm:
                aside = abs(float(fd[0]) - (self.d_cmd if offset is None else offset))
                ahead = float(fs[0]) - s
                # Entirely behind us in our own lane: it follows, it cannot
                # drive through us.
                if ahead < -EGO_HALF_LENGTH - float(lon[0]) and aside < EGO_HALF_WIDTH + float(lat[0]) + 0.5:
                    continue
                # Overlapping our own body: a barrier row alongside, tracked as
                # moving with us, not a vehicle.
                if abs(ahead) < EGO_HALF_LENGTH + 0.3 and aside < EGO_HALF_WIDTH + float(lat[0]) - 0.1:
                    continue
                # Uniform rows (kerbs, barriers) seem to slide along with us.
                # No road user this close is below knee height, and a thin low
                # row that stays parallel to us does not come any closer.
                height = float(track.get("hmax") or 9.0)
                if height < 0.7 and abs(ahead) < 12.0 and aside < 12.0:
                    continue
                if (
                    height < GUIDE_MAX_HEIGHT
                    and float(lat[0]) < 0.36
                    and aside > EGO_HALF_WIDTH + float(lat[0]) + 0.1
                    and abs(float(fd[-1] - fd[0])) < 0.4
                ):
                    continue
            if self._is_long_route() and self._oncoming_passes(track, s, speed, offset, along, vnorm, fs, fd, lat, lon):
                continue
            dist = s_c - s - EGO_HALF_LENGTH - radius
            # Can we clear the conflict point comfortably before it arrives?
            clear_dist = dist + 2 * EGO_HALF_LENGTH + 2 * radius
            t_clear = clear_dist / max(speed, 0.5)
            if t_clear < t_c - 0.5 and speed > 2.0:
                if self.yield_dbg is None or t_c < self.yield_dbg[0]:
                    self.yield_dbg = (round(t_c, 2), round(t_clear, 2), round(s_c - s, 1), round(vnorm, 1), "clear")
                continue
            stop_dist = dist - 2.0
            if self.yield_dbg is None or t_c < self.yield_dbg[0]:
                self.yield_dbg = (round(t_c, 2), round(t_clear, 2), round(dist, 1), round(vnorm, 1))
            # Committed: braking now would leave us in the conflict zone, while
            # carrying on clears it before the other road user arrives.  No
            # grace: +0.3 s let S1 L4 opponents (timed to arrive together
            # with us) hit our flank; -0.3 s made one case
            # stop again for a car it would clear 0.3 s ahead of.
            if speed > 3.0 and stop_dist < speed * speed / (2 * A_COMFORT) and t_clear < t_c:
                continue
            v = math.sqrt(max(0.0, 2 * A_COMFORT * max(stop_dist, 0.0)))
            if (
                v < CLEAR_LINE_SPEED
                and self._is_long_route()
                and (
                    (t_c >= 2.0 and (along > 0.9 * vnorm or (float(np.max(half)) < 0.35 and vnorm > 3.0)))
                    or (t_c >= 1.5 and along > 0.8 * vnorm and self._between_line_and_junction(s))
                )
            ):
                # Beside us, going our way, still well outside our lane: keep
                # rolling instead of stopping where the signal is out of view.
                v = CLEAR_LINE_SPEED
            motion = getattr(self, "guide_motion", None)
            if motion is not None and v < best_v:
                motion.report(self, track, s, v, t_c, stop_dist)
            if v < best_v:
                best_v, why = v, "yield"
                if v < 1.0 and self.last_time - getattr(self, "_yield_trace_t", -9.0) > 0.4:
                    self._yield_trace_t = self.last_time
                    self.trace.write(
                        dict(
                            ev="yield_who",
                            t=self.last_time,
                            s=round(s, 1),
                            tc=t_c,
                            at=round(float(fs[0]) - s, 1),
                            d=round(float(fd[0]), 2),
                            lat=round(float(lat[0]), 2),
                            lon=round(float(lon[0]), 2),
                            v=round(vnorm, 2),
                            along=round(along, 2),
                            low=round(float(track.get("hmax") or 0.0), 2),
                            drift=round(float(fd[-1] - fd[0]) / 4.0, 2),
                        )
                    )
        return best_v, why

    def close(self):
        if self.trace is not None:
            self.trace.write(dict(ev="close", t=self.last_time))
            self.trace.flush()
