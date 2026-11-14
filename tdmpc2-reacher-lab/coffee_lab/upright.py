"""Reward variant for making directed progress before training a dwell behavior."""

import math

import numpy as np


DEFAULTS = {
    "progress_weight": 20.0,
    "position_weight": 1.25,
    "position_deadband_m": 0.005,
    "lateral_weight": 0.5,
    "lateral_deadband_m": 0.015,
    "lateral_scale_m": 0.06,
    "tilt_weight": 0.65,
    "zero_credit_tilt_deg": 60.0,
    "placed_bonus": 0.5,
}


def parameters(settings, upright_limit):
    overrides = settings.get("upright_reward", {})
    if not isinstance(overrides, dict) or set(overrides) - set(DEFAULTS):
        raise ValueError("Unknown upright_reward settings.")
    cfg = {**DEFAULTS, **overrides}
    for key, value in cfg.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
            raise ValueError(f"Invalid upright_reward parameter: {key}")
    if cfg["lateral_scale_m"] <= 0 or not upright_limit < cfg["zero_credit_tilt_deg"] <= 180:
        raise ValueError("Upright reward needs a positive lateral scale and a cutoff above the upright limit.")
    return cfg


def directed_reward(original, metrics, previous_cup, cup, target, push_axis,
                    initial_distance, upright_limit, config):
    """Keep the native reach signal upright and do not reward a fallen cup near the goal."""
    before = np.asarray(previous_cup)[:2] - np.asarray(target)[:2]
    after = np.asarray(cup)[:2] - np.asarray(target)[:2]
    distance = metrics["goal_distance_xy_m"]
    radial_gain = float(np.linalg.norm(before)) - distance
    axial_gain = abs(float(np.dot(before, push_axis))) - abs(float(np.dot(after, push_axis)))
    progress = 0.5 * (radial_gain + axial_gain)
    upright = 1.0 - float(np.clip(
        (metrics["cup_tilt_deg"] - upright_limit) /
        (config["zero_credit_tilt_deg"] - upright_limit), 0., 1.))
    deadband = config["position_deadband_m"]
    position = float(np.clip((initial_distance - distance - deadband) /
                             max(initial_distance - deadband, 1e-8), 0., 1.))
    lateral = min(1., max(0., metrics["cross_track_error_m"] - config["lateral_deadband_m"]) /
                  config["lateral_scale_m"])
    terms = {
        "original": upright * float(original),
        "progress": config["progress_weight"] * (min(0., progress) + upright * max(0., progress)),
        "position": config["position_weight"] * upright * position,
        "lateral": -config["lateral_weight"] * lateral,
        "tilt": -config["tilt_weight"] * (1. - upright),
        "placed": config["placed_bonus"] * metrics["placed"],
    }
    return float(sum(terms.values())), terms
