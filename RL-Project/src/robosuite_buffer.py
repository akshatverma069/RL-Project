"""Offline replay buffer for Robosuite multi-task pretraining.

Loads converted flat episode-indexed .pt TensorDict files and provides
a sampling interface compatible with the TD-MPC2 training loop.
"""
import json
from pathlib import Path

import torch
from torchrl.data.replay_buffers import ReplayBuffer, LazyTensorStorage
from torchrl.data.replay_buffers.samplers import SliceSampler


class RobosuiteOfflineBuffer:
    """Offline replay buffer that loads pre-collected Robosuite data."""

    def __init__(self, cfg, data_dir: str):
        self.cfg = cfg
        self._device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self._data_dir = Path(data_dir)
        self._num_eps = 0

        info_path = self._data_dir / "task_info.json"
        with open(info_path) as f:
            self._task_info = json.load(f)

        self._tasks = self._task_info["tasks"]
        self._max_obs_dim = self._task_info["max_obs_dim"]
        self._max_action_dim = self._task_info["max_action_dim"]

        self._sampler = SliceSampler(
            num_slices=cfg.batch_size,
            end_key=None,
            traj_key="episode",
            truncated_key=None,
            strict_length=True,
            cache_values=True,
        )
        self._batch_size = cfg.batch_size * (cfg.horizon + 1)

    def load(self):
        """Load all task datasets into a single replay buffer."""
        print(f"Loading Robosuite offline data from {self._data_dir}...")
        all_tds = []
        episode_offset = 0

        for task_name in self._tasks:
            pt_path = self._data_dir / f"{task_name}.pt"
            if not pt_path.exists():
                raise FileNotFoundError(f"Missing converted dataset: {pt_path}")

            td = torch.load(pt_path, weights_only=False)
            if td.ndim == 2:
                # Backwards-compatible support for (num_eps, ep_len) tensors
                num_eps = td.shape[0]
                ep_ids = torch.arange(episode_offset, episode_offset + num_eps, dtype=torch.int64)
                td["episode"] = ep_ids.unsqueeze(-1).expand(-1, td.shape[1])
                td = td.reshape(num_eps * td.shape[1])
            else:
                # Flat 1D trajectory tensor with local "episode" IDs
                num_eps = int(td["episode"].max().item()) + 1
                td["episode"] = td["episode"] + episode_offset

            episode_offset += num_eps
            print(f"  {task_name}: {num_eps} episodes, {td.shape[0]:,} steps")
            all_tds.append(td)

        combined_flat = torch.cat(all_tds, dim=0)
        self._num_eps = episode_offset

        total_bytes = sum(v.numel() * v.element_size() for v in combined_flat.values())
        mem_free = torch.cuda.mem_get_info()[0] if torch.cuda.is_available() else 0
        storage_device = "cuda:0" if 2.5 * total_bytes < mem_free else "cpu"
        print(
            f"  Buffer: {self._num_eps} episodes, {len(combined_flat):,} transitions, "
            f"{total_bytes / 1e9:.2f} GB -> {storage_device.upper()}"
        )
        self._storage_device = torch.device(storage_device)

        storage = LazyTensorStorage(len(combined_flat), device=self._storage_device)
        self._buffer = ReplayBuffer(
            storage=storage,
            sampler=self._sampler,
            pin_memory=False,
            prefetch=0,
            batch_size=self._batch_size,
        )
        self._buffer.extend(combined_flat)
        print(f"  Loaded {self._num_eps} total episodes into buffer")
        return self._num_eps

    @property
    def num_eps(self):
        return self._num_eps

    def _prepare_batch(self, td):
        td = td.select("obs", "action", "reward", "terminated", "task", strict=False)
        td = td.to(self._device, non_blocking=True)
        obs = td.get("obs").contiguous()
        action = td.get("action")[1:].contiguous()
        reward = td.get("reward")[1:].unsqueeze(-1).contiguous()
        terminated = td.get("terminated", None)
        if terminated is not None:
            terminated = terminated[1:].unsqueeze(-1).contiguous()
        else:
            terminated = torch.zeros_like(reward)
        task = td.get("task", None)
        if task is not None:
            task = task[0].contiguous()
        return obs, action, reward, terminated, task

    def sample(self):
        td = self._buffer.sample().view(-1, self.cfg.horizon + 1).permute(1, 0)
        return self._prepare_batch(td)
