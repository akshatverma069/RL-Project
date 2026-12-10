"""Multi-task environment wrapper for the 9 Robosuite source tasks.

Creates a MultitaskWrapper-compatible environment for evaluating
during or after offline pretraining on the 9 Robosuite tasks.
"""
import importlib.util
import sys
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch


ROBOSUITE_TASKS = (
    "Lift", "Stack", "PickPlace", "NutAssembly", "Door",
    "Wipe", "TwoArmLift", "TwoArmPegInHole", "TwoArmHandover",
)


def _load_robosuite_tasks():
    tasks_path = (
        Path(__file__).resolve().parent.parent
        / "tdmpc2-upstream" / "tdmpc2" / "envs" / "robosuite_tasks.py"
    )
    spec = importlib.util.spec_from_file_location("robosuite_tasks", tasks_path)
    rt = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = rt
    spec.loader.exec_module(rt)
    return rt


class RobosuiteTaskWrapper(gym.Wrapper):
    """Thin wrapper around a single Robosuite v1.5 environment."""

    def __init__(self, task: str, seed: int = 1, horizon: int = 500):
        rt = _load_robosuite_tasks()
        self._rt = rt
        self._task = task
        self._horizon = horizon
        self._env = rt.make_env(task, seed, horizon)
        super().__init__(self._env)

        obs0 = self._env.reset()
        state, self._obs_keys = rt.observation_vector(obs0)
        self._obs_dim = state.shape[0]
        self._action_dim = int(np.asarray(self._env.action_spec[0]).size)

        self.observation_space = gym.spaces.Box(
            low=-np.inf, high=np.inf, shape=(self._obs_dim,), dtype=np.float32
        )
        self.action_space = gym.spaces.Box(
            low=-1.0, high=1.0, shape=(self._action_dim,), dtype=np.float32
        )
        self.max_episode_steps = horizon
        self._t = 0

    def reset(self, **kwargs):
        obs = self._env.reset()
        state, _ = self._rt.observation_vector(obs, self._obs_keys)
        self._t = 0
        return torch.from_numpy(state)

    def step(self, action):
        if isinstance(action, torch.Tensor):
            action = action.numpy()
        native_act = self._rt.native_action(self._env, action)
        obs, reward, done, info = self._env.step(native_act)
        state, _ = self._rt.observation_vector(obs, self._obs_keys)
        self._t += 1
        timeout = self._t >= self._horizon
        terminated = bool(done) and not timeout
        done = bool(done) or timeout
        success = bool(self._env._check_success())
        return (
            torch.from_numpy(state),
            float(reward),
            done,
            {"success": float(success), "terminated": float(terminated)},
        )

    def render(self, **kwargs):
        return np.zeros((64, 64, 3), dtype=np.uint8)

    def close(self):
        self._env.close()


class RobosuiteMultitaskEnv:
    """Multi-task environment wrapping the 9 Robosuite tasks."""

    def __init__(self, tasks: list[str] | None = None, seed: int = 1, horizon: int = 500):
        self.tasks = list(tasks) if tasks is not None else list(ROBOSUITE_TASKS)
        self.envs = [RobosuiteTaskWrapper(t, seed + i * 100, horizon) for i, t in enumerate(self.tasks)]

        self._obs_dims = [e.observation_space.shape[0] for e in self.envs]
        self._action_dims = [e.action_space.shape[0] for e in self.envs]
        self._episode_lengths = [e.max_episode_steps for e in self.envs]
        self._max_obs_dim = max(self._obs_dims)
        self._max_action_dim = max(self._action_dims)

        self.observation_space = gym.spaces.Box(
            low=-np.inf, high=np.inf, shape=(self._max_obs_dim,), dtype=np.float32
        )
        self.action_space = gym.spaces.Box(
            low=-1.0, high=1.0, shape=(self._max_action_dim,), dtype=np.float32
        )

        self._task_idx = 0
        self._env = self.envs[0]
        self.max_episode_steps = max(self._episode_lengths)

    def _pad_obs(self, obs: torch.Tensor) -> torch.Tensor:
        if obs.shape[0] < self._max_obs_dim:
            pad = torch.zeros(self._max_obs_dim - obs.shape[0], dtype=obs.dtype)
            return torch.cat([obs, pad])
        return obs

    def reset(self, task_idx: int = 0):
        self._task_idx = task_idx
        self._env = self.envs[task_idx]
        return self._pad_obs(self._env.reset())

    def step(self, action):
        act_dim = self._action_dims[self._task_idx]
        obs, reward, done, info = self._env.step(action[:act_dim])
        return self._pad_obs(obs), reward, done, info

    def rand_act(self):
        return torch.from_numpy(self.action_space.sample().astype(np.float32))

    def render(self, **kwargs):
        return self._env.render(**kwargs)

    def close(self):
        for env in self.envs:
            env.close()
