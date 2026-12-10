#!/usr/bin/env python3
"""Convert Robosuite HDF5 datasets to TD-MPC2 TensorDict .pt format.

Reads per-task HDF5 files produced by tdmpc2-upstream/tdmpc2/collect_robosuite.py
and converts them into the shifted (T+1) episode format expected by TD-MPC2's
Buffer._prepare_batch:
    index 0:   (obs = s_0,   action = nan,   reward = nan,   terminated = nan)
    index t+1: (obs = s_{t+1}, action = a_t, reward = r_t,   terminated = term_t)

This ensures that when Buffer._prepare_batch slices (H+1) steps and takes
action[1:], reward[1:], terminated[1:], obs[t] pairs directly with action[t],
reward[t], terminated[t], and obs[t+1].

Usage:
    python scripts/convert_h5_to_pt.py \
        --input data/robosuite \
        --output data/robosuite_pt \
        --tasks Lift Stack PickPlace NutAssembly Door Wipe TwoArmLift TwoArmPegInHole TwoArmHandover
"""
import argparse
import json
from pathlib import Path

import h5py
import numpy as np
import torch
from tensordict.tensordict import TensorDict


def _pad_last_dim(arr: np.ndarray, target_dim: int) -> np.ndarray:
    if arr.shape[1] >= target_dim:
        return arr
    pad = np.zeros((arr.shape[0], target_dim - arr.shape[1]), dtype=arr.dtype)
    return np.concatenate([arr, pad], axis=1)


def load_h5_task(
    filepath: Path,
    task_idx: int,
    max_obs_dim: int,
    max_action_dim: int,
    min_episode_length: int = 4,
):
    """Load a single HDF5 task file into a flat episode-indexed TensorDict."""
    with h5py.File(filepath, "r") as f:
        metadata = json.loads(f.attrs["metadata"])
        obs_dim = metadata["observation_dim"]
        act_dim = metadata["action_dim"]
        horizon = metadata["horizon"]

        episode_keys = sorted(k for k in f.keys() if k.startswith("episode_"))
        print(
            f"  Task {metadata['environment']}: {len(episode_keys)} episodes, "
            f"obs_dim={obs_dim}, act_dim={act_dim}, horizon={horizon}"
        )

        ep_tds = []
        valid_ep_idx = 0
        for ep_key in episode_keys:
            ep = f[ep_key]
            obs = np.asarray(ep["obs"], dtype=np.float32)
            next_obs = np.asarray(ep["next_obs"], dtype=np.float32)
            action = np.asarray(ep["action"], dtype=np.float32)
            reward = np.asarray(ep["reward"], dtype=np.float32)
            terminated = np.asarray(ep["terminated"], dtype=np.float32)

            ep_len = len(action)
            if ep_len < min_episode_length:
                continue

            obs = _pad_last_dim(obs, max_obs_dim)
            next_obs = _pad_last_dim(next_obs, max_obs_dim)
            action = _pad_last_dim(action, max_action_dim)

            # Build (ep_len + 1) trajectory matching OnlineTrainer / Buffer._prepare_batch
            traj_obs = np.concatenate([obs[:1], next_obs], axis=0)
            traj_act = np.concatenate(
                [np.full((1, max_action_dim), np.nan, dtype=np.float32), action], axis=0
            )
            traj_rew = np.concatenate([np.array([np.nan], dtype=np.float32), reward], axis=0)
            traj_term = np.concatenate([np.array([np.nan], dtype=np.float32), terminated], axis=0)

            td = TensorDict(
                {
                    "obs": torch.from_numpy(traj_obs),
                    "action": torch.from_numpy(traj_act),
                    "reward": torch.from_numpy(traj_rew),
                    "terminated": torch.from_numpy(traj_term),
                    "task": torch.full((ep_len + 1,), task_idx, dtype=torch.int64),
                    "episode": torch.full((ep_len + 1,), valid_ep_idx, dtype=torch.int64),
                },
                batch_size=[ep_len + 1],
            )
            ep_tds.append(td)
            valid_ep_idx += 1

        if not ep_tds:
            raise ValueError(f"No valid episodes (>= {min_episode_length} steps) in {filepath}")

        task_td = torch.cat(ep_tds, dim=0)
        return task_td, valid_ep_idx, metadata


def main():
    parser = argparse.ArgumentParser(description="Convert Robosuite HDF5 to TD-MPC2 .pt")
    parser.add_argument("--input", type=Path, required=True, help="Directory with .h5 files")
    parser.add_argument("--output", type=Path, required=True, help="Output directory for .pt files")
    parser.add_argument("--tasks", nargs="+", required=True, help="Task names to convert")
    parser.add_argument("--min-ep-len", type=int, default=4, help="Minimum episode length to keep")
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)

    print("Scanning task dimensions...")
    task_metadata = {}
    present_tasks = []
    for task in args.tasks:
        h5_path = args.input / f"{task}.h5"
        if not h5_path.exists():
            raise FileNotFoundError(f"Missing required HDF5 dataset: {h5_path}")
        with h5py.File(h5_path, "r") as f:
            task_metadata[task] = json.loads(f.attrs["metadata"])
        present_tasks.append(task)

    max_obs_dim = max(m["observation_dim"] for m in task_metadata.values())
    max_action_dim = max(m["action_dim"] for m in task_metadata.values())
    print(f"Max obs dim: {max_obs_dim}, Max action dim: {max_action_dim}")

    task_info = {}
    for task_idx, task in enumerate(present_tasks):
        h5_path = args.input / f"{task}.h5"
        td, num_eps, meta = load_h5_task(
            h5_path, task_idx, max_obs_dim, max_action_dim, min_episode_length=args.min_ep_len
        )
        out_path = args.output / f"{task}.pt"
        torch.save(td, out_path)
        print(f"  Saved {out_path} (steps={td.shape[0]}, episodes={num_eps})")
        task_info[task] = {
            "task_idx": task_idx,
            "obs_dim": meta["observation_dim"],
            "action_dim": meta["action_dim"],
            "horizon": meta["horizon"],
            "num_episodes": num_eps,
        }

    with open(args.output / "task_info.json", "w") as f:
        json.dump(
            {
                "tasks": present_tasks,
                "task_info": task_info,
                "max_obs_dim": max_obs_dim,
                "max_action_dim": max_action_dim,
            },
            f,
            indent=2,
        )
    print(f"Saved {args.output / 'task_info.json'}")


if __name__ == "__main__":
    main()
