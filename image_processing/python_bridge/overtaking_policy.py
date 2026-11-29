"""Standalone overtaking safety policy (pure Python, ROS-independent).

Safety invariant:
    Confirmed dashed road markings are a *necessary* condition, NEVER a
    sufficient one.  Overtaking is permitted only when ALL of the following
    hold simultaneously with fresh timestamps:
      1. Sustained confirmed ``Dashed`` marking (``dashed_streak >= min_dashed_frames``).
      2. Explicit, fresh adjacent-lane clearance evidence (``clearance_ok is True``).
      3. Environmental / geometric safety checks pass (acceptable visibility,
         sufficient curve radius, vehicle centered within lane).
"""
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class OvertakingDecision:
    state: str
    overtake_allowed: bool
    reason: str
    lane_type: str
    dashed_streak: int
    clearance_ok: bool
    safety_ok: bool

    def to_dict(self):
        return asdict(self)


class OvertakingPolicy:
    """Fail-safe decision gate for future overtaking manoeuvres."""

    def __init__(
        self,
        min_dashed_frames=10,
        max_marking_age_s=0.5,
        max_clearance_age_s=0.5,
        min_curve_radius_m=120.0,
        max_lateral_offset_m=0.60,
        allow_fog=False,
    ):
        self.min_dashed_frames = int(min_dashed_frames)
        self.max_marking_age_s = float(max_marking_age_s)
        self.max_clearance_age_s = float(max_clearance_age_s)
        self.min_curve_radius_m = float(min_curve_radius_m)
        self.max_lateral_offset_m = float(max_lateral_offset_m)
        self.allow_fog = bool(allow_fog)
        self.reset()

    def reset(self):
        self.lane_type = "Unknown"
        self.dashed_streak = 0
        self.last_marking_time = None
        self.condition = "day"
        self.radius = 1e4
        self.offset = 0.0

        self.clearance_ok = False
        self.last_clearance_time = None
        self.obstacle_ahead = False

    def update_marking(self, lane_type, now_s, condition="day", radius=1e4, offset=0.0):
        """Record a new lane-marking observation from perception."""
        self.lane_type = str(lane_type)
        self.last_marking_time = float(now_s)
        self.condition = str(condition)
        self.radius = float(radius)
        self.offset = float(offset)

        if self.lane_type == "Dashed":
            self.dashed_streak += 1
        else:
            self.dashed_streak = 0

    def update_clearance(self, clearance_ok, now_s, obstacle_ahead=None):
        """Record explicit adjacent-lane clearance evidence from safety sensors."""
        self.clearance_ok = bool(clearance_ok)
        self.last_clearance_time = float(now_s)
        if obstacle_ahead is not None:
            self.obstacle_ahead = bool(obstacle_ahead)

    def update_obstacle_ahead(self, obstacle_ahead):
        """Record whether a slower obstacle ahead motivates an overtake."""
        self.obstacle_ahead = bool(obstacle_ahead)

    def _is_fresh(self, stamp, now_s, max_age_s):
        if stamp is None:
            return False
        age = float(now_s) - stamp
        return 0.0 <= age <= max_age_s

    def evaluate(self, now_s):
        """Evaluate whether overtaking is currently permitted (fail-safe)."""
        now_s = float(now_s)
        marking_fresh = self._is_fresh(self.last_marking_time, now_s, self.max_marking_age_s)
        clearance_fresh = self._is_fresh(self.last_clearance_time, now_s, self.max_clearance_age_s)

        effective_lane = self.lane_type if marking_fresh else "Unknown"
        effective_clearance = self.clearance_ok and clearance_fresh

        safety_reasons = []
        if not self.allow_fog and self.condition == "fog":
            safety_reasons.append("fog_visibility")
        if self.radius < self.min_curve_radius_m:
            safety_reasons.append("tight_curve")
        if abs(self.offset) > self.max_lateral_offset_m:
            safety_reasons.append("high_lateral_offset")
        safety_ok = len(safety_reasons) == 0

        if not marking_fresh:
            return OvertakingDecision(
                state="KEEP_LANE",
                overtake_allowed=False,
                reason="stale_or_missing_marking_data",
                lane_type=effective_lane,
                dashed_streak=0,
                clearance_ok=effective_clearance,
                safety_ok=safety_ok,
            )

        if effective_lane != "Dashed":
            return OvertakingDecision(
                state="KEEP_LANE",
                overtake_allowed=False,
                reason=f"marking_{effective_lane.lower()}_no_overtaking",
                lane_type=effective_lane,
                dashed_streak=self.dashed_streak,
                clearance_ok=effective_clearance,
                safety_ok=safety_ok,
            )

        if self.dashed_streak < self.min_dashed_frames:
            return OvertakingDecision(
                state="KEEP_LANE",
                overtake_allowed=False,
                reason=f"confirming_dashed_{self.dashed_streak}_of_{self.min_dashed_frames}",
                lane_type=effective_lane,
                dashed_streak=self.dashed_streak,
                clearance_ok=effective_clearance,
                safety_ok=safety_ok,
            )

        if not clearance_fresh:
            return OvertakingDecision(
                state="CANDIDATE_WAIT_CLEARANCE",
                overtake_allowed=False,
                reason="missing_or_stale_clearance_evidence",
                lane_type=effective_lane,
                dashed_streak=self.dashed_streak,
                clearance_ok=False,
                safety_ok=safety_ok,
            )

        if not self.clearance_ok:
            return OvertakingDecision(
                state="CANDIDATE_WAIT_CLEARANCE",
                overtake_allowed=False,
                reason="adjacent_lane_not_clear",
                lane_type=effective_lane,
                dashed_streak=self.dashed_streak,
                clearance_ok=False,
                safety_ok=safety_ok,
            )

        if not safety_ok:
            return OvertakingDecision(
                state="KEEP_LANE",
                overtake_allowed=False,
                reason="safety_check_failed:" + ",".join(safety_reasons),
                lane_type=effective_lane,
                dashed_streak=self.dashed_streak,
                clearance_ok=True,
                safety_ok=False,
            )

        return OvertakingDecision(
            state="OVERTAKE_PERMITTED",
            overtake_allowed=True,
            reason="confirmed_dashed_and_clearance_verified",
            lane_type=effective_lane,
            dashed_streak=self.dashed_streak,
            clearance_ok=True,
            safety_ok=True,
        )
