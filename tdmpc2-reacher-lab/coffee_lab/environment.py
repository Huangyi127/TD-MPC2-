"""Native Gymnasium interface; never treat a time limit as a true termination."""

import os
import numpy as np

from coffee_lab.stability import parameters, placement_metrics, shaped_reward
from coffee_lab.upright import directed_reward, parameters as upright_parameters
from coffee_lab.approach_settle import extra_terms


class CoffeePushEnv:
    def __init__(self, settings, seed, render=False):
        import gymnasium as gym
        import metaworld  # Registers the Meta-World/MT1 factory.

        self.raw = gym.make(
            "Meta-World/MT1", env_name=settings["task"], seed=seed,
            max_episode_steps=settings["max_episode_steps"],
            terminate_on_success=False,
            reward_function_version=settings["reward_function_version"],
            reward_normalization_method=None, normalize_observations=False,
            render_mode="rgb_array" if render else None,
            camera_name=settings.get("camera_name", "corner4"),
            width=settings["video_width"], height=settings["video_height"],
        )
        self.observation_space = self.raw.observation_space
        self.action_space = self.raw.action_space
        self.settings = settings
        self.stability_config = parameters(settings)
        self.reward_mode = settings.get("reward_mode", "original")
        self.kinematics = settings.get("observation_mode", "original") == "kinematics"
        if self.reward_mode not in {"original", "stable", "upright", "approach_settle"}:
            raise ValueError("Unknown reward_mode.")
        if self.reward_mode != "original" and not self.kinematics:
            raise ValueError("Shaped rewards require kinematics observations.")
        if self.reward_mode in {"upright", "approach_settle"}:
            self.upright_config = upright_parameters(settings, self.stability_config["max_tilt_deg"])
        if self.kinematics:
            # 39 native features + linear/angular cup velocity + TCP velocity
            # + previous action + original XY push direction = 54 features.
            from gymnasium.spaces import Box
            self.observation_space = Box(
                np.concatenate([self.observation_space.low, np.full(15, -np.inf)]).astype(np.float32),
                np.concatenate([self.observation_space.high, np.full(15, np.inf)]).astype(np.float32),
                dtype=np.float32,
            )
        self._seed = seed
        self.action_space.seed(seed)

    @staticmethod
    def _obs(value):
        value = np.asarray(value, dtype=np.float32)
        if value.ndim != 1 or not np.isfinite(value).all():
            raise ValueError("Expected a finite one-dimensional state observation.")
        return value.copy()

    def reset(self):
        obs, info = self.raw.reset()
        self._steps = 0
        scene = self.scene()
        self._initial_cup = np.asarray(scene["cup"])
        direction = np.asarray(scene["target"])[:2] - self._initial_cup[:2]
        self._push_axis = direction / max(float(np.linalg.norm(direction)), 1e-8)
        self._previous_tcp = np.asarray(scene["tcp"])
        self._previous_action = np.zeros(self.action_space.shape, dtype=np.float32)
        self._previous_distance = float(np.linalg.norm(direction))
        self._initial_distance = self._previous_distance
        self._previous_time = float(self.raw.unwrapped.data.time)
        self._previous_cup = self._initial_cup.copy()
        self._previous_rotation = self.raw.unwrapped.data.body("obj").xmat.reshape(3, 3).copy()
        _, _, self._tilt = self._physics()
        self._linear, self._angular = np.zeros(3), np.zeros(3)
        self._tcp_velocity = np.zeros(3)
        return self._observation(obs), info

    def _physics(self):
        import mujoco
        base = self.raw.unwrapped
        spatial_velocity = np.zeros(6)
        # MuJoCo returns [angular, linear], in world coordinates with flg_local=0.
        mujoco.mj_objectVelocity(base.model, base.data, mujoco.mjtObj.mjOBJ_BODY,
                                base.model.body("obj").id, spatial_velocity, 0)
        up_z = float(base.data.body("obj").xmat.reshape(3, 3)[2, 2])
        tilt = float(np.degrees(np.arccos(np.clip(up_z, -1., 1.))))
        if not np.isfinite(spatial_velocity).all() or not np.isfinite(tilt):
            raise FloatingPointError("Invalid MuJoCo cup kinematics.")
        return spatial_velocity[3:].copy(), spatial_velocity[:3].copy(), tilt

    def _observation(self, obs):
        if self.kinematics:
            obs = np.concatenate([obs, self._linear, self._angular, self._tcp_velocity,
                                  self._previous_action, self._push_axis])
        return self._obs(obs)

    def step(self, action):
        action = np.asarray(action, dtype=np.float32)
        if action.shape != self.action_space.shape or not np.isfinite(action).all():
            raise ValueError("Invalid action shape or non-finite action.")
        if np.any(action < self.action_space.low - 1e-5) or np.any(action > self.action_space.high + 1e-5):
            raise ValueError("Action is outside environment bounds.")
        obs, reward, terminated, truncated, info = self.raw.step(action)
        self._steps += 1
        if not np.isfinite(reward):
            raise ValueError("Non-finite reward.")
        if "success" not in info:
            raise KeyError("Meta-World did not provide an explicit success flag.")
        if self.raw.unwrapped._did_see_sim_exception:
            raise FloatingPointError("Meta-World reported a simulation exception.")
        scene = self.scene()
        instant_linear, instant_angular, self._tilt = self._physics()
        now = float(self.raw.unwrapped.data.time)
        dt = now - self._previous_time
        if dt <= 0:
            raise FloatingPointError("MuJoCo simulation time did not advance.")
        # Contact solver velocities oscillate at physics-substep frequency even
        # for a visibly resting mug. Use actual pose change over ONE control
        # interval (not video FPS), and retain instantaneous diagnostics below.
        from scipy.spatial.transform import Rotation
        rotation = self.raw.unwrapped.data.body("obj").xmat.reshape(3, 3).copy()
        control_linear = (np.asarray(scene["cup"]) - self._previous_cup) / dt
        control_angular = Rotation.from_matrix(rotation @ self._previous_rotation.T).as_rotvec() / dt
        alpha = -np.expm1(-dt / self.stability_config["velocity_filter_tau_s"])
        # Filter state is included in the observation; history resets per episode.
        self._linear += alpha * (control_linear - self._linear)
        self._angular += alpha * (control_angular - self._angular)
        self._tcp_velocity = (np.asarray(scene["tcp"]) - self._previous_tcp) / dt
        metrics = placement_metrics(scene["cup"], scene["target"], self._linear,
                                    self._angular, self._tilt, self._initial_cup,
                                    self._push_axis, self.stability_config)
        metrics.update(cup_instant_speed_mps=float(np.linalg.norm(instant_linear)),
                       cup_instant_angular_speed_radps=float(np.linalg.norm(instant_angular)),
                       cup_control_speed_mps=float(np.linalg.norm(control_linear)),
                       cup_control_angular_speed_radps=float(np.linalg.norm(control_angular)))
        info = {**info, "original_reward": float(reward), "placement": metrics, "control_dt_s": dt}
        if self.reward_mode == "stable":
            reward, terms = shaped_reward(reward, metrics, self._previous_distance,
                                          action, self._previous_action, self.stability_config)
            info["reward_terms"] = terms
        elif self.reward_mode in {"upright", "approach_settle"}:
            reward, terms = directed_reward(
                reward, metrics, self._previous_cup, scene["cup"], scene["target"],
                self._push_axis, self._initial_distance, self.stability_config["max_tilt_deg"],
                self.upright_config)
            if self.reward_mode == "approach_settle":
                extras, behind, speed_limit = extra_terms(
                    metrics, self._previous_cup, self._previous_tcp, scene["cup"], scene["tcp"],
                    scene["target"], self._push_axis, self.stability_config)
                terms.update(extras)
                reward += sum(extras.values())
                metrics.update(behind_reference_error_m=behind, training_speed_envelope_mps=speed_limit)
            info["reward_terms"] = terms
        self._previous_action = action.copy()
        self._previous_distance = metrics["goal_distance_xy_m"]
        self._previous_tcp = np.asarray(scene["tcp"])
        self._previous_time = now
        self._previous_cup = np.asarray(scene["cup"])
        self._previous_rotation = rotation
        if not np.isfinite(reward):
            raise FloatingPointError("Non-finite shaped reward.")
        return self._observation(obs), float(reward), bool(terminated), bool(truncated), info

    def scene(self):
        base = self.raw.unwrapped
        return {
            "cup": np.asarray(base._get_pos_objects(), dtype=float).copy().tolist(),
            "target": np.asarray(base._target_pos, dtype=float).copy().tolist(),
            "tcp": np.asarray(base.tcp_center, dtype=float).copy().tolist(),
        }

    def render(self):
        frame = self.raw.render()
        # Opt in for upside-down video output; leave physics and observations unchanged.
        if os.environ.get("COFFEE_VIDEO_FLIP_VERTICAL") == "1":
            frame = np.ascontiguousarray(frame[::-1])
        return frame

    def close(self):
        self.raw.close()
