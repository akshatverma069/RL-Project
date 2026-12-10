"""Target environment factory for Meta-World, ManiSkill2, and Robosuite v1.5 tasks.

Supports:
- Meta-World: mw-*
- ManiSkill2: stack-cube, pick-cube, lift-cube, pick-ycb, turn-faucet
- Robosuite v1.5 unseen target tasks:
  PickPlaceCan, PickPlaceBread, PickPlaceCereal, PickPlaceMilk, PickPlaceSingle,
  NutAssemblySquare, NutAssemblyRound, NutAssemblySingle, ToolHang, TwoArmTransport
"""
import importlib.util
import sys
from pathlib import Path

import gymnasium as gym
import numpy as np

from envs.wrappers.tensor import TensorWrapper
from envs.wrappers.timeout import Timeout


MANISKILL_TASKS = {
    "lift-cube": dict(env="LiftCube-v0", control_mode="pd_ee_delta_pos"),
    "pick-cube": dict(env="PickCube-v0", control_mode="pd_ee_delta_pos"),
    "stack-cube": dict(env="StackCube-v0", control_mode="pd_ee_delta_pos"),
    "pick-ycb": dict(env="PickSingleYCB-v0", control_mode="pd_ee_delta_pose"),
    "turn-faucet": dict(env="TurnFaucet-v0", control_mode="pd_ee_delta_pose"),
}

ROBOSUITE_TARGET_TASKS = (
    "PickPlaceCan",
    "PickPlaceBread",
    "PickPlaceCereal",
    "PickPlaceMilk",
    "PickPlaceSingle",
    "NutAssemblySquare",
    "NutAssemblyRound",
    "NutAssemblySingle",
    "ToolHang",
    "TwoArmTransport",
)


def _load_robosuite_tasks_module():
    path = (
        Path(__file__).resolve().parent.parent
        / "tdmpc2-upstream" / "tdmpc2" / "envs" / "robosuite_tasks.py"
    )
    spec = importlib.util.spec_from_file_location("robosuite_tasks", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class RobosuiteTargetWrapper(gym.Env):
    """Gymnasium-compatible wrapper for an unseen Robosuite v1.5 target task."""

    def __init__(self, task: str, seed: int = 1, horizon: int = 500, episodic: bool = False):
        super().__init__()
        rt = _load_robosuite_tasks_module()
        suite, load_composite_controller_config = rt._robosuite()
        robots = ["Panda", "Panda"] if task.startswith("TwoArm") else ["Panda"]
        controller = load_composite_controller_config(controller=rt.CONTROLLER)

        np.random.seed(seed)
        self._env = suite.make(
            env_name=task,
            robots=robots,
            controller_configs=controller,
            has_renderer=False,
            has_offscreen_renderer=False,
            use_camera_obs=False,
            use_object_obs=True,
            reward_shaping=True,
            horizon=horizon,
            ignore_done=False,
            hard_reset=True,
        )
        self._rt = rt
        self._horizon = horizon
        self._episodic = episodic
        self._t = 0

        obs0 = self._env.reset()
        state0, self._obs_keys = rt.observation_vector(obs0)
        act_dim = int(np.asarray(self._env.action_spec[0]).size)

        self.observation_space = gym.spaces.Box(
            low=-np.inf, high=np.inf, shape=(state0.size,), dtype=np.float32
        )
        self.action_space = gym.spaces.Box(
            low=-1.0, high=1.0, shape=(act_dim,), dtype=np.float32
        )

    def reset(self, **kwargs):
        obs = self._env.reset()
        state, _ = self._rt.observation_vector(obs, self._obs_keys)
        self._t = 0
        return np.asarray(state, dtype=np.float32)

    def step(self, action):
        native_act = self._rt.native_action(self._env, action)
        obs, reward, done, _ = self._env.step(native_act)
        state, _ = self._rt.observation_vector(obs, self._obs_keys)
        self._t += 1
        timeout = self._t >= self._horizon
        terminated = bool(done) and not timeout
        done = bool(done) or timeout
        info = {
            "success": float(self._env._check_success()),
            "terminated": bool(terminated) if self._episodic else False,
        }
        return np.asarray(state, dtype=np.float32), float(reward), done, info

    def render(self, *args, **kwargs):
        return np.zeros((64, 64, 3), dtype=np.uint8)

    def close(self):
        self._env.close()


class SafeManiSkillWrapper(gym.Wrapper):
    """Gymnasium-compatible ManiSkill2 wrapper with action repeat 2."""

    def __init__(self, env, cfg):
        super().__init__(env)
        self.env = env
        self.cfg = cfg
        self.observation_space = self.env.observation_space
        self.action_space = gym.spaces.Box(
            low=np.full(self.env.action_space.shape, self.env.action_space.low.min(), dtype=np.float32),
            high=np.full(self.env.action_space.shape, self.env.action_space.high.max(), dtype=np.float32),
            dtype=np.float32,
        )

    def reset(self, **kwargs):
        res = self.env.reset()
        obs = res[0] if isinstance(res, tuple) else res
        return np.asarray(obs, dtype=np.float32)

    def step(self, action):
        reward = 0.0
        terminated = False
        truncated = False
        info = {}
        for _ in range(2):
            res = self.env.step(action)
            if len(res) == 5:
                obs, r, term, trunc, info = res
                terminated = bool(term)
                truncated = bool(trunc)
            else:
                obs, r, done, info = res
                truncated = bool(info.get("TimeLimit.truncated", False))
                terminated = bool(done) and not truncated
            reward += float(r)
            if terminated or truncated:
                break
        info = dict(info)
        info["terminated"] = bool(terminated) if getattr(self.cfg, "episodic", False) else False
        return np.asarray(obs, dtype=np.float32), reward, bool(terminated or truncated), info

    @property
    def unwrapped(self):
        return self.env.unwrapped

    def render(self, *args, **kwargs):
        try:
            return self.env.render(mode="cameras")
        except TypeError:
            return self.env.render()


def make_target_env(cfg):
    """Create a single-task Meta-World, ManiSkill2, or Robosuite v1.5 environment."""
    assert cfg.obs == "state", "Target environments only support state observations."

    if cfg.task in ROBOSUITE_TARGET_TASKS:
        horizon = getattr(cfg, "robosuite_horizon", 500)
        env = RobosuiteTargetWrapper(
            task=cfg.task,
            seed=cfg.seed,
            horizon=horizon,
            episodic=getattr(cfg, "episodic", False),
        )
        env = Timeout(env, max_episode_steps=horizon)
        return TensorWrapper(env)

    if cfg.task.startswith("mw-"):
        from envs.metaworld import ALL_V2_ENVIRONMENTS_GOAL_OBSERVABLE, MetaWorldWrapper

        env_id = cfg.task.split("-", 1)[-1] + "-v2-goal-observable"
        if env_id not in ALL_V2_ENVIRONMENTS_GOAL_OBSERVABLE:
            raise ValueError(f"Unknown Meta-World task: {cfg.task}")
        env = ALL_V2_ENVIRONMENTS_GOAL_OBSERVABLE[env_id](seed=cfg.seed)
        env = MetaWorldWrapper(env, cfg)
        env = Timeout(env, max_episode_steps=100)
        return TensorWrapper(env)

    if cfg.task in MANISKILL_TASKS:
        import gym as legacy_gym
        import mani_skill2.envs  # noqa: F401

        task_cfg = MANISKILL_TASKS[cfg.task]
        env_id = task_cfg["env"]
        in_legacy = env_id in getattr(legacy_gym.envs.registry, "env_specs", {})
        if in_legacy:
            env = legacy_gym.make(
                env_id,
                obs_mode="state",
                control_mode=task_cfg["control_mode"],
                render_camera_cfgs=dict(width=384, height=384),
            )
        else:
            env = gym.make(
                env_id,
                obs_mode="state",
                control_mode=task_cfg["control_mode"],
            )
        if hasattr(env, "seed"):
            try:
                env.seed(cfg.seed)
            except Exception:
                pass
        env = SafeManiSkillWrapper(env, cfg)
        env = Timeout(env, max_episode_steps=100)
        return TensorWrapper(env)

    raise ValueError(
        f"Unsupported target task {cfg.task!r}. Expected 'mw-*', {tuple(MANISKILL_TASKS)}, "
        f"or {ROBOSUITE_TARGET_TASKS}."
    )
