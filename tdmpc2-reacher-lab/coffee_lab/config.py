"""Project configuration, with the upstream network/loss defaults retained."""

from pathlib import Path
import math
import yaml

from coffee_lab.upstream import ROOT, activate_source


def load_settings(path, seen=None):
    path = Path(path).resolve()
    seen = set() if seen is None else set(seen)
    if path in seen:
        raise ValueError(f"Circular config inheritance: {path}")
    seen.add(path)
    with path.open(encoding="utf-8") as handle:
        settings = yaml.safe_load(handle)
    if not isinstance(settings, dict):
        raise ValueError("Config must be a mapping.")
    parent = settings.pop("extends", None)
    merged = load_settings(path.parent / parent, seen) if parent else {}
    merged.update(settings)
    return merged


def validate(settings):
    for key in ("steps", "batch_size", "buffer_size", "max_episode_steps", "seed_steps",
                "warmup_updates", "eval_freq", "eval_episodes", "checkpoint_freq", "log_freq",
                "horizon", "iterations", "num_samples", "num_elites"):
        value = settings[key]
        if type(value) is not int or value <= 0:
            raise ValueError(f"{key} must be a positive integer.")
    if settings["task"] != "coffee-push-v3":
        raise ValueError("This first version only supports coffee-push-v3.")
    if settings["steps"] <= settings["seed_steps"]:
        raise ValueError("steps must exceed seed_steps so an actual update is possible.")
    if settings["seed_steps"] < settings["max_episode_steps"]:
        raise ValueError("seed_steps must allow a completed episode to enter replay.")
    if min(settings["buffer_size"], settings["steps"]) < settings["max_episode_steps"] + 1:
        raise ValueError("Replay capacity must retain a complete episode including its reset row.")
    if settings["max_episode_steps"] < settings["horizon"]:
        raise ValueError("Episode is too short for the model learning horizon.")
    if not 0 < settings["num_elites"] <= settings["num_samples"]:
        raise ValueError("Invalid elite/sample counts.")
    if not 0 <= settings["num_pi_trajs"] <= settings["num_samples"]:
        raise ValueError("Invalid policy trajectory count.")
    if settings.get("episodic"):
        raise ValueError("Coffee Push baseline uses time truncation, not success termination.")
    from coffee_lab.stability import DEFAULTS, parameters
    mode = settings.get("reward_mode", "original")
    observation = settings.get("observation_mode", "original")
    if mode not in {"original", "stable", "upright", "approach_settle"} or observation not in {"original", "kinematics"}:
        raise ValueError("Invalid reward_mode or observation_mode.")
    if mode != "original" and observation != "kinematics":
        raise ValueError("Shaped rewards require observation_mode: kinematics.")
    overrides = settings.get("stability", {})
    if not isinstance(overrides, dict) or set(overrides) - set(DEFAULTS):
        raise ValueError("Unknown stability settings.")
    p = parameters(settings)
    for key, value in p.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
            raise ValueError(f"Invalid stability parameter: {key}")
        if key in {"goal_radius_m", "height_tolerance_m", "max_tilt_deg", "max_speed_mps",
                   "max_angular_speed_radps", "near_radius_m", "velocity_filter_tau_s"} and value == 0:
            raise ValueError(f"{key} must be positive")
    if type(p["hold_steps"]) is not int or not 1 <= p["hold_steps"] <= settings["max_episode_steps"]:
        raise ValueError("hold_steps must fit within an episode.")
    if mode in {"upright", "approach_settle"}:
        from coffee_lab.upright import parameters as upright_parameters
        upright_parameters(settings, p["max_tilt_deg"])
    if mode == "approach_settle" and p["goal_radius_m"] >= .08:
        raise ValueError("The goal radius must be smaller than the 8 cm braking radius.")
    return settings


def agent_config(settings, env, run_dir):
    source = activate_source()
    from common import MODEL_SIZE
    from common.parser import cfg_to_dataclass
    from omegaconf import OmegaConf

    # Match upstream Hydra parsing: PyYAML treats literals such as 3e-4 and
    # 1e-4 as strings, breaking optimizer construction and entropy updates.
    base = OmegaConf.to_container(OmegaConf.load(source / "tdmpc2/config.yaml"))
    base.pop("defaults", None)
    base = {key: (None if value == "???" else value) for key, value in base.items()}
    base.update(settings)
    if base["model_size"] not in MODEL_SIZE:
        raise ValueError("Unknown upstream model_size.")
    base.update(MODEL_SIZE[base["model_size"]])
    base.update(
        obs="state", task_dim=0, multitask=False, tasks=[settings["task"]],
        obs_shape={"state": list(env.observation_space.shape)},
        action_dim=env.action_space.shape[0], episode_length=settings["max_episode_steps"],
        episode_lengths=[settings["max_episode_steps"]],
        action_dims=[env.action_space.shape[0]],
        work_dir=str(Path(run_dir).resolve()), enable_wandb=False,
        task_title="Coffee Push V3", checkpoint=None,
    )
    base["bin_size"] = (base["vmax"] - base["vmin"]) / (base["num_bins"] - 1)
    return cfg_to_dataclass(OmegaConf.create(base))
