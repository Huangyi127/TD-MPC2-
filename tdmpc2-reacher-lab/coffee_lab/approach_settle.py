"""Reward the approach, directed push, and braking without overriding actions."""

import numpy as np


def behind_error(cup, tcp, direction):
    reference = np.asarray(cup, dtype=float).copy()
    reference[:2] -= .05 * direction
    reference[2] += .02
    return float(np.linalg.norm(np.asarray(tcp) - reference))


def extra_terms(metrics, previous_cup, previous_tcp, cup, tcp, target, push_axis,
                stability):
    # Follow the current goal direction outside the target zone; use the
    # reset direction at the goal to avoid a singularity and a reversal there.
    toward = np.asarray(target)[:2] - np.asarray(previous_cup)[:2]
    norm = float(np.linalg.norm(toward))
    direction = toward / norm if norm > stability["goal_radius_m"] else push_axis
    before = behind_error(previous_cup, previous_tcp, direction)
    after = behind_error(cup, tcp, direction)
    after_fixed = behind_error(previous_cup, tcp, direction)
    distance = metrics["goal_distance_xy_m"]
    radius = stability["goal_radius_m"]
    # Fade out approach when nearly positioned, and when the cup is at the goal.
    approach_gate = float(np.clip((before - .02) / .04, 0., 1.))
    approach_gate *= float(np.clip((norm - radius) / (.08 - radius), 0., 1.))
    # Smooth speed envelope: 0.25 m/s at 8 cm, 0.06 m/s at 2.5 cm.
    proximity = float(np.clip((.08 - distance) / (.08 - radius), 0., 1.))
    speed_limit = .25 - .19 * proximity
    excess = max(0., metrics["cup_speed_mps"] - speed_limit)
    return {
        "behind_approach": 12. * approach_gate * float(np.clip(before - after_fixed, -.025, .025)),
        "near_goal_braking": -.65 * proximity * min(excess / .20, 1.) ** 2,
        "settled_placement": .75 * metrics["stable"],
    }, after, speed_limit
