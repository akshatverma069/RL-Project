
#!/usr/bin/env python3
"""
Online TD-MPC2 fine-tuning of pretrained MT70 on Meta-World Door Lock.

Door Lock is task index 70.
Its task embedding is initialized from Door Open, task index 36.

Run from the TD-MPC2 repository root.
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

# EGL for headless rendering on the GPU cluster.
os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("LAZY_LEGACY_OP", "0")
os.environ.setdefault("TORCHDYNAMO_INLINE_INBUILT_NN_MODULES", "1")

ROOT = Path(__file__).resolve().parent
SOURCE_DIR = ROOT / "tdmpc2"
CHECKPOINT_PATH = ROOT / "checkpoints" / "mt70-19M.pt"

if str(SOURCE_DIR) not in sys.path:
    sys.path.insert(0, str(SOURCE_DIR))

import numpy as np
import torch
from omegaconf import OmegaConf
from tensordict import TensorDict

from common import MODEL_SIZE, TASK_SET
from common.buffer import Buffer
from common.parser import cfg_to_dataclass
from common.seed import set_seed
from envs import make_env
from tdmpc2 import TDMPC2


HELD_OUT_TASKS = {
    "cheetah-run",
    "hopper-hop",
    "pendulum-swingup",
    "reacher-hard",
    "walker-run",
    "mw-bin-picking",
    "mw-box-close",
    "mw-door-lock",
    "mw-door-unlock",
    "mw-hand-insert",
}

TARGET_TASK = "mw-door-lock"
SOURCE_TASK = "mw-door-open"

TARGET_TASK_IDX = 70
SOURCE_TASK_IDX = 36

MODEL_ACTION_DIM = 6
ENV_ACTION_DIM = 4
OBS_DIM = 39


def parse_args():
    parser = argparse.ArgumentParser(
        description="Fine-tune MT70 TD-MPC2 on Meta-World Door Lock."
    )

    parser.add_argument("--steps", type=int, default=40000)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--seed-steps", type=int, default=1000)
    parser.add_argument("--initial-updates", type=int, default=None)

    parser.add_argument("--eval-freq", type=int, default=2000)
    parser.add_argument("--eval-episodes", type=int, default=10)

    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--buffer-size", type=int, default=1000000)

    parser.add_argument("--save-freq", type=int, default=10000)
    parser.add_argument("--torch-threads", type=int, default=4)

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "runs" / "door_lock_finetune",
    )

    return parser.parse_args()


def build_task_lists():
    mt80 = list(TASK_SET["mt80"])

    mt70 = [
        task for task in mt80
        if task not in HELD_OUT_TASKS
    ]

    if len(mt80) != 80 or len(mt70) != 70:
        raise RuntimeError("Unexpected MT70/MT80 task-list sizes.")

    if set(mt80) - set(mt70) != HELD_OUT_TASKS:
        raise RuntimeError("MT70 task filtering does not match expected held-out tasks.")

    if mt70.index(SOURCE_TASK) != SOURCE_TASK_IDX:
        raise RuntimeError("Door Open embedding index is not 36.")

    if TARGET_TASK in mt70:
        raise RuntimeError("Door Lock must be held out of the pretrained task list.")

    return mt70, mt70 + [TARGET_TASK]


def build_agent_config(args, tasks):
    cfg = OmegaConf.load(SOURCE_DIR / "config.yaml")

    cfg.task = "mt80"
    cfg.model_size = 19

    # Use the 19M architecture.
    for key, value in MODEL_SIZE[19].items():
        cfg[key] = value

    cfg.multitask = True
    cfg.tasks = tasks

    # Verified from the actual checkpoint tensors.
    cfg.task_dim = 96
    cfg.obs = "state"
    cfg.obs_shape = {"state": [OBS_DIM]}
    cfg.action_dim = MODEL_ACTION_DIM

    # The first 70 masks are placeholders.
    # Only task index 70 is used during this experiment.
    cfg.action_dims = [6] * 70 + [ENV_ACTION_DIM]

    # Original MT70 has 25 DMControl and 45 Meta-World tasks.
    # The additional Door Lock task is a 100-step Meta-World task.
    cfg.episode_lengths = [500] * 25 + [100] * 46
    cfg.episode_length = 100

    cfg.seed_steps = args.seed_steps
    cfg.steps = args.steps
    cfg.batch_size = args.batch_size
    cfg.buffer_size = args.buffer_size
    cfg.eval_freq = args.eval_freq
    cfg.eval_episodes = args.eval_episodes
    cfg.seed = args.seed

    # Eager mode for a predictable first experiment.
    cfg.compile = False
    cfg.save_video = False
    cfg.enable_wandb = False
    cfg.save_agent = False

    cfg.exp_name = "door_lock_finetune"
    cfg.task_title = "MT70 + Door Lock"

    cfg.bin_size = (
        (cfg.vmax - cfg.vmin) / (cfg.num_bins - 1)
    )

    assert len(cfg.tasks) == 71
    assert len(cfg.action_dims) == 71
    assert len(cfg.episode_lengths) == 71

    return cfg_to_dataclass(cfg)


def load_extended_agent(cfg, device):
    if not CHECKPOINT_PATH.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found: {CHECKPOINT_PATH}"
        )

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location="cpu",
        weights_only=True,
    )

    if "model" not in checkpoint:
        raise RuntimeError("Checkpoint does not contain model weights.")

    source_state = {
        key: value.clone() if isinstance(value, torch.Tensor)
        else copy.deepcopy(value)
        for key, value in checkpoint["model"].items()
    }

    old_embeddings = source_state.get("_task_emb.weight")

    if old_embeddings is None or tuple(old_embeddings.shape) != (70, 96):
        raise RuntimeError(
            "Expected pretrained task embedding shape (70, 96)."
        )

    # Copy Door Open embedding into the new Door Lock row.
    new_embedding = old_embeddings[
        SOURCE_TASK_IDX:SOURCE_TASK_IDX + 1
    ].clone()

    source_state["_task_emb.weight"] = torch.cat(
        [old_embeddings, new_embedding],
        dim=0,
    )

    print(
        "Constructing 19M model with 71 task embeddings...",
        flush=True,
    )

    agent = TDMPC2(cfg)
    agent.load({"model": source_state})
    agent.model.eval()

    if tuple(agent.model._task_emb.weight.shape) != (71, 96):
        raise RuntimeError("Incorrect extended embedding shape.")

    if agent.model._encoder["state"][0].in_features != OBS_DIM + 96:
        raise RuntimeError("Unexpected encoder input dimension.")

    if agent.model._pi[-1].out_features != 2 * MODEL_ACTION_DIM:
        raise RuntimeError("Unexpected policy output dimension.")

    torch.testing.assert_close(
        agent.model._task_emb.weight[TARGET_TASK_IDX].detach().cpu(),
        agent.model._task_emb.weight[SOURCE_TASK_IDX].detach().cpu(),
        rtol=0,
        atol=0,
    )

    expected_mask = torch.tensor(
        [1., 1., 1., 1., 0., 0.],
        device=device,
    )

    torch.testing.assert_close(
        agent.model._action_masks[TARGET_TASK_IDX],
        expected_mask,
    )

    print("Pretrained checkpoint loaded successfully.")
    print("Door Open embedding index:", SOURCE_TASK_IDX)
    print("Door Lock embedding index:", TARGET_TASK_IDX)
    print("Door Lock action mask:", expected_mask.tolist())

    return agent


def make_env_for_door_lock(cfg):
    env_cfg = copy.deepcopy(cfg)

    env_cfg.task = TARGET_TASK
    env_cfg.multitask = False
    env_cfg.tasks = [TARGET_TASK]

    env = make_env(env_cfg)

    if tuple(env.observation_space.shape) != (OBS_DIM,):
        env.close()
        raise RuntimeError("Unexpected Door Lock observation shape.")

    if tuple(env.action_space.shape) != (ENV_ACTION_DIM,):
        env.close()
        raise RuntimeError("Unexpected Door Lock action shape.")

    return env


def to_transition_tensordict(
    obs,
    task_idx,
    action=None,
    reward=None,
    terminated=None,
):
    obs = torch.as_tensor(
        obs, dtype=torch.float32
    ).detach().cpu().reshape(1, OBS_DIM)

    if action is None:
        action_tensor = torch.full(
            (1, MODEL_ACTION_DIM),
            float("nan"),
            dtype=torch.float32,
        )
    else:
        action_tensor = torch.as_tensor(
            action, dtype=torch.float32
        ).detach().cpu().reshape(1, MODEL_ACTION_DIM)

    reward_tensor = torch.tensor(
        [float("nan") if reward is None
         else float(torch.as_tensor(reward).item())],
        dtype=torch.float32,
    )

    terminated_tensor = torch.tensor(
        [float("nan") if terminated is None
         else float(torch.as_tensor(terminated).item())],
        dtype=torch.float32,
    )

    task_tensor = torch.tensor(
        [task_idx], dtype=torch.int64
    )

    return TensorDict(
        {
            "obs": obs,
            "action": action_tensor,
            "reward": reward_tensor,
            "terminated": terminated_tensor,
            "task": task_tensor,
        },
        batch_size=[1],
    )


def random_padded_action(env):
    env_action = env.rand_act().detach().cpu().float()

    if env_action.numel() != ENV_ACTION_DIM:
        raise RuntimeError("Unexpected random action dimension.")

    padded = torch.zeros(MODEL_ACTION_DIM, dtype=torch.float32)
    padded[:ENV_ACTION_DIM] = env_action

    return padded


def env_step(env, model_action):
    action = (
        model_action.detach().cpu().float()
        .reshape(MODEL_ACTION_DIM)
    )

    # The last two action dimensions are unused by Door Lock.
    action[ENV_ACTION_DIM:] = 0.0

    return env.step(action[:ENV_ACTION_DIM].contiguous())


def evaluate(agent, env, eval_episodes, step, start_time):
    rewards = []
    successes = []
    lengths = []

    for _ in range(eval_episodes):
        obs = env.reset()

        done = False
        episode_reward = 0.0
        episode_length = 0
        info = {}

        while not done:
            action = agent.act(
                obs,
                t0=(episode_length == 0),
                eval_mode=True,
                task=TARGET_TASK_IDX,
            )

            obs, reward, done, info = env_step(env, action)

            episode_reward += float(
                torch.as_tensor(reward).item()
            )

            episode_length += 1

            if episode_length > 100:
                raise RuntimeError(
                    "Evaluation episode exceeded 100 steps."
                )

        rewards.append(episode_reward)
        successes.append(float(info.get("success", 0.0)))
        lengths.append(episode_length)

    return {
        "step": float(step),
        "episode_reward": float(np.mean(rewards)),
        "episode_success": float(np.mean(successes)),
        "episode_length": float(np.mean(lengths)),
        "elapsed_time_sec": float(time.time() - start_time),
    }


def append_csv(path, fieldnames, row):
    path.parent.mkdir(parents=True, exist_ok=True)
    new_file = not path.exists()

    with path.open("a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)

        if new_file:
            writer.writeheader()

        writer.writerow({
            key: row.get(key, "")
            for key in fieldnames
        })


def save_latest(agent, output_dir, step):
    final_path = output_dir / "agent_latest.pt"
    temp_path = output_dir / "agent_latest.tmp.pt"

    agent.save(str(temp_path))
    os.replace(temp_path, final_path)

    print(
        f"Saved checkpoint at step {step}: {final_path}",
        flush=True,
    )


def train(args):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available.")

    if args.steps <= args.seed_steps:
        raise ValueError("--steps must be greater than --seed-steps.")

    if args.seed_steps < 1 or args.eval_freq < 1 or args.eval_episodes < 1:
        raise ValueError("Step and evaluation arguments must be positive.")

    if args.batch_size < 1 or args.buffer_size < args.batch_size:
        raise ValueError("Invalid batch size or buffer size.")

    if args.save_freq < 0:
        raise ValueError("--save-freq cannot be negative.")

    if args.initial_updates is not None and args.initial_updates < 1:
        raise ValueError("--initial-updates must be positive.")

    torch.set_num_threads(args.torch_threads)
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.benchmark = True

    set_seed(args.seed)

    mt70_tasks, all_tasks = build_task_lists()

    cfg = build_agent_config(args, all_tasks)

    output_dir = (
        args.output_dir.expanduser().resolve()
        / f"seed_{args.seed}"
    )

    output_dir.mkdir(parents=True, exist_ok=True)

    run_config = {
        "target_task": TARGET_TASK,
        "source_embedding_task": SOURCE_TASK,
        "source_embedding_index": SOURCE_TASK_IDX,
        "target_task_index": TARGET_TASK_IDX,
        "pretrained_checkpoint": str(CHECKPOINT_PATH),
        "steps": args.steps,
        "seed": args.seed,
        "seed_steps": args.seed_steps,
        "initial_updates": (
            args.seed_steps if args.initial_updates is None
            else args.initial_updates
        ),
        "eval_freq": args.eval_freq,
        "eval_episodes": args.eval_episodes,
        "batch_size": args.batch_size,
        "buffer_size": args.buffer_size,
        "horizon": cfg.horizon,
        "model_size": 19,
        "task_count": len(all_tasks),
        "task_order": all_tasks,
        "action_dims": cfg.action_dims,
        "episode_lengths": cfg.episode_lengths,
    }

    (output_dir / "run_config.json").write_text(
        json.dumps(run_config, indent=2),
        encoding="utf-8",
    )

    print("====================================================", flush=True)
    print("TD-MPC2 ONLINE FINE-TUNING: META-WORLD DOOR LOCK", flush=True)
    print("GPU:", torch.cuda.get_device_name(0), flush=True)
    print("Pretrained checkpoint:", CHECKPOINT_PATH, flush=True)
    print("Environment steps:", args.steps, flush=True)
    print("Seed:", args.seed, flush=True)
    print("Output directory:", output_dir, flush=True)
    print("====================================================", flush=True)

    device = torch.device("cuda:0")

    agent = load_extended_agent(cfg, device)
    env = make_env_for_door_lock(cfg)
    buffer = Buffer(cfg)

    eval_fields = [
        "step",
        "episode_reward",
        "episode_success",
        "episode_length",
        "elapsed_time_sec",
    ]

    train_fields = [
        "step",
        "episode",
        "episode_reward",
        "episode_success",
        "episode_length",
    ]

    eval_path = output_dir / "eval.csv"
    train_path = output_dir / "train_episodes.csv"

    start_time = time.time()

    step = 0
    episode_index = 0
    done = True
    eval_next = False

    obs = None
    episode_tds = []
    episode_reward = 0.0
    last_info = {}
    last_update_metrics = {}

    try:
        # Online collection and fine-tuning loop.
        while step <= args.steps:

            if step % args.eval_freq == 0:
                eval_next = True

            if done:

                if eval_next:
                    metrics = evaluate(
                        agent,
                        env,
                        args.eval_episodes,
                        step,
                        start_time,
                    )

                    append_csv(eval_path, eval_fields, metrics)

                    print(
                        "[EVAL] step={step:.0f} "
                        "reward={episode_reward:.3f} "
                        "success={episode_success:.3f} "
                        "length={episode_length:.1f}".format(**metrics),
                        flush=True,
                    )

                    eval_next = False

                # Store completed episode.
                if step > 0 and episode_tds:

                    buffer.add(torch.cat(episode_tds, dim=0))
                    episode_index += 1

                    episode_metrics = {
                        "step": step,
                        "episode": episode_index,
                        "episode_reward": episode_reward,
                        "episode_success": float(
                            last_info.get("success", 0.0)
                        ),
                        "episode_length": len(episode_tds) - 1,
                    }

                    append_csv(
                        train_path,
                        train_fields,
                        episode_metrics,
                    )

                    if episode_index == 1 or episode_index % 10 == 0:
                        print(
                            f"[TRAIN] step={step} "
                            f"episode={episode_index} "
                            f"reward={episode_reward:.3f} "
                            f"success={episode_metrics['episode_success']:.3f} "
                            f"replay_episodes={buffer.num_eps}",
                            flush=True,
                        )

                obs = env.reset()

                episode_tds = [
                    to_transition_tensordict(
                        obs, TARGET_TASK_IDX
                    )
                ]

                episode_reward = 0.0
                last_info = {}

            assert obs is not None

            # Collect random seed experience, then use the policy.
            if step > args.seed_steps:
                action = agent.act(
                    obs,
                    t0=(len(episode_tds) == 1),
                    eval_mode=False,
                    task=TARGET_TASK_IDX,
                ).detach().cpu().float()
            else:
                action = random_padded_action(env)

            next_obs, reward, done, info = env_step(env, action)

            terminated = info.get("terminated", 0.0)

            episode_tds.append(
                to_transition_tensordict(
                    next_obs,
                    TARGET_TASK_IDX,
                    action=action,
                    reward=reward,
                    terminated=terminated,
                )
            )

            episode_reward += float(
                torch.as_tensor(reward).item()
            )

            last_info = info
            obs = next_obs

            # Match the official TD-MPC2 online training schedule.
            if step >= args.seed_steps:

                if step == args.seed_steps:
                    num_updates = (
                        args.seed_steps
                        if args.initial_updates is None
                        else args.initial_updates
                    )

                    if buffer.num_eps == 0:
                        raise RuntimeError(
                            "Replay buffer is empty at the first update."
                        )

                    print(
                        f"Starting initial replay updates: {num_updates}",
                        flush=True,
                    )

                else:
                    num_updates = 1

                for _ in range(num_updates):
                    last_update_metrics = agent.update(buffer)

            if args.save_freq and step > 0 and step % args.save_freq == 0:
                save_latest(agent, output_dir, step)

            if step % 100 == 0 and step > 0:
                print(
                    f"[PROGRESS] step={step}/{args.steps} "
                    f"buffer_episodes={buffer.num_eps}",
                    flush=True,
                )

            step += 1

        # Save the final episode if it ended at the step boundary.
        if done and episode_tds and len(episode_tds) > 1:

            buffer.add(torch.cat(episode_tds, dim=0))
            episode_index += 1

            episode_metrics = {
                "step": step,
                "episode": episode_index,
                "episode_reward": episode_reward,
                "episode_success": float(
                    last_info.get("success", 0.0)
                ),
                "episode_length": len(episode_tds) - 1,
            }

            append_csv(
                train_path,
                train_fields,
                episode_metrics,
            )

        if eval_next:
            metrics = evaluate(
                agent,
                env,
                args.eval_episodes,
                step,
                start_time,
            )

            append_csv(eval_path, eval_fields, metrics)

            print(
                "[EVAL] step={step:.0f} "
                "reward={episode_reward:.3f} "
                "success={episode_success:.3f} "
                "length={episode_length:.1f}".format(**metrics),
                flush=True,
            )

        # Save final model.
        save_latest(agent, output_dir, step)

        final_path = output_dir / "agent_final.pt"
        temp_final = output_dir / "agent_final.tmp.pt"

        agent.save(str(temp_final))
        os.replace(temp_final, final_path)

        summary = {
            "completed_steps_loop_counter": step,
            "completed_training_episodes": episode_index,
            "replay_episodes": buffer.num_eps,
            "last_update_metrics": {
                key: (
                    float(value.detach().cpu().item())
                    if isinstance(value, torch.Tensor)
                    else float(value)
                )
                for key, value in last_update_metrics.items()
            },
            "final_checkpoint": str(final_path),
            "eval_csv": str(eval_path),
            "train_episodes_csv": str(train_path),
            "elapsed_time_sec": time.time() - start_time,
        }

        (output_dir / "summary.json").write_text(
            json.dumps(summary, indent=2),
            encoding="utf-8",
        )

        print("====================================================", flush=True)
        print("DOOR LOCK FINE-TUNING RUN COMPLETED", flush=True)
        print("Final model:", final_path, flush=True)
        print("Evaluation results:", eval_path, flush=True)
        print("Training episodes:", train_path, flush=True)
        print("====================================================", flush=True)

    finally:
        env.close()


def main():
    args = parse_args()
    train(args)


if __name__ == "__main__":
    main()
