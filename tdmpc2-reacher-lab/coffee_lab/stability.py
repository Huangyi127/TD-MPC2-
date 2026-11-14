"""Physical placement metrics and an opt-in reward; never changes robot actions."""

import numpy as np


TOPPLE_TILT_DEG = 75.0

DEFAULTS = {
    "goal_radius_m": 0.025,
    "height_tolerance_m": 0.015,
    "max_tilt_deg": 15.0,
    "max_speed_mps": 0.03,
    "max_angular_speed_radps": 0.5,
    "hold_steps": 50,
    "near_radius_m": 0.08,
    "velocity_filter_tau_s": 0.05,
    "original_weight": 0.15,
    "progress_weight": 10.0,
    "position_weight": 1.0,
    "hold_weight": 3.0,
    "speed_weight": 0.5,
    "overshoot_weight": 0.8,
    "tilt_weight": 0.5,
    "height_weight": 0.5,
    "action_weight": 0.01,
    "smoothness_weight": 0.03,
}


def parameters(settings):
    return {**DEFAULTS, **settings.get("stability", {})}


def placement_metrics(cup, target, linear_velocity, angular_velocity, tilt_deg,
                      initial_cup, push_axis, config):
    cup, target = np.asarray(cup), np.asarray(target)
    distance = float(np.linalg.norm(cup[:2] - target[:2]))
    height = abs(float(cup[2] - initial_cup[2]))
    speed = float(np.linalg.norm(linear_velocity))
    angular_speed = float(np.linalg.norm(angular_velocity))
    in_goal = distance <= config["goal_radius_m"]
    placed = in_goal and height <= config["height_tolerance_m"] and tilt_deg <= config["max_tilt_deg"]
    stable = placed and speed <= config["max_speed_mps"] and angular_speed <= config["max_angular_speed_radps"]
    # Positive projection means past the target plane along the ORIGINAL push direction.
    overshoot = max(0.0, float(np.dot(cup[:2] - target[:2], push_axis)))
    offset = cup[:2] - target[:2]
    lateral = abs(float(push_axis[0] * offset[1] - push_axis[1] * offset[0]))
    return {
        "goal_distance_xy_m": distance, "height_error_m": height,
        "cross_track_error_m": lateral,
        "cup_speed_mps": speed, "cup_angular_speed_radps": angular_speed,
        "cup_tilt_deg": float(tilt_deg), "overshoot_m": overshoot,
        "upright": int(tilt_deg <= config["max_tilt_deg"]),
        "in_goal": int(in_goal), "placed": int(placed), "stable": int(stable),
    }


def shaped_reward(original, metrics, previous_distance, action, previous_action, config):
    """Stationary reward: per-step dwell, no hidden phase switch or success termination."""
    distance = metrics["goal_distance_xy_m"]
    near = float(np.exp(-0.5 * (distance / config["near_radius_m"]) ** 2))
    terms = {
        "original": config["original_weight"] * float(original),
        "progress": config["progress_weight"] * (previous_distance - distance),
        "position": config["position_weight"] * float(np.exp(-0.5 * (distance / 0.06) ** 2)),
        "hold": config["hold_weight"] * metrics["stable"],
        "speed": -config["speed_weight"] * near * min(metrics["cup_speed_mps"] / 0.15, 2.0) ** 2,
        "overshoot": -config["overshoot_weight"] * min(max(0., metrics["overshoot_m"] - config["goal_radius_m"]) / 0.05, 2.) ** 2,
        "tilt": -config["tilt_weight"] * min(metrics["cup_tilt_deg"] / config["max_tilt_deg"], 3.) ** 2,
        "height": -config["height_weight"] * min(metrics["height_error_m"] / config["height_tolerance_m"], 3.) ** 2,
        "action": -config["action_weight"] * float(np.mean(np.square(action[:3]))),
        "smoothness": -config["smoothness_weight"] * float(np.mean(np.square(action - previous_action))),
    }
    return float(sum(terms.values())), terms


class PlacementEpisode:
    """Distinguish ever reaching, ever holding, and holding at the END of the episode."""
    def __init__(self, hold_steps):
        self.required = hold_steps
        self.count = self.longest = self.steps = self.goal_exits = 0
        self.was_in_goal = False
        self.first_hold = None
        self.max_overshoot = 0.0
        self.closest_upright = None
        self.min_distance = float("inf")
        self.max_tilt = 0.0
        self.placed_any = False
        self.tail = []
        self.last = None

    def add(self, metrics):
        self.steps += 1
        self.count = self.count + 1 if metrics["stable"] else 0
        self.longest = max(self.longest, self.count)
        self.goal_exits += int(self.was_in_goal and not metrics["in_goal"])
        self.was_in_goal = bool(metrics["in_goal"])
        self.max_overshoot = max(self.max_overshoot, metrics["overshoot_m"])
        distance = metrics["goal_distance_xy_m"]
        self.min_distance = min(self.min_distance, distance)
        self.max_tilt = max(self.max_tilt, metrics["cup_tilt_deg"])
        self.placed_any = self.placed_any or bool(metrics["placed"])
        if metrics["upright"] and (self.closest_upright is None or distance < self.closest_upright):
            self.closest_upright = distance
        if self.first_hold is None and self.count >= self.required:
            self.first_hold = self.steps
        self.tail = (self.tail + [int(metrics["stable"])])[-self.required:]
        self.last = metrics

    def summary(self):
        if self.last is None:
            return {}
        return {
            "stable_success_any": int(self.longest >= self.required),
            "stable_success_final": int(self.count >= self.required),
            "stable_tail_fraction": float(np.mean(self.tail)),
            "longest_stable_steps": self.longest,
            "first_stable_hold_step": self.first_hold,
            "goal_exits": self.goal_exits, "max_overshoot_m": self.max_overshoot,
            "closest_upright_distance_xy_m": self.closest_upright,
            "min_distance_xy_m": self.min_distance,
            "max_tilt_deg": self.max_tilt,
            "toppled_any": int(self.max_tilt >= TOPPLE_TILT_DEG),
            "placed_any": int(self.placed_any),
            "final_distance_xy_m": self.last["goal_distance_xy_m"],
            "final_speed_mps": self.last["cup_speed_mps"],
            "final_angular_speed_radps": self.last["cup_angular_speed_radps"],
            "final_tilt_deg": self.last["cup_tilt_deg"],
        }
