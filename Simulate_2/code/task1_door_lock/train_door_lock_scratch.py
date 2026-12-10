
#!/usr/bin/env python3

"""
Train TD-MPC2 from scratch on Meta-World Door Lock.

Architecture: 19M model
Task: mw-door-lock
Initialization: Random (no pretrained checkpoint)
Observation dimension: 39
Action dimension: 4

Results are saved separately for each seed.
"""

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

# Headless GPU rendering configuration.
os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("LAZY_LEGACY_OP", "0")
os.environ.setdefault(
    "TORCHDYNAMO_INLINE_INBUILT_NN_MODULES", "1"
)

ROOT = Path(__file__).resolve().parent
SOURCE_DIR = ROOT / "tdmpc2"

if str(SOURCE_DIR) not in sys.path:
    sys.path.insert(0, str(SOURCE_DIR))

import numpy as np
import torch
from omegaconf import OmegaConf
from tensordict import TensorDict

from common import MODEL_SIZE
from common.buffer import Buffer
from common.parser import cfg_to_dataclass
from common.seed import set_seed
from envs import make_env
from tdmpc2 import TDMPC2


TARGET_TASK = "mw-door-lock"
OBS_DIM = 39
ACTION_DIM = 4


def parse_args():

    parser = argparse.ArgumentParser(
        description="Train TD-MPC2 from scratch on Door Lock."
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
        default=ROOT / "runs" / "door_lock_scratch",
    )

    return parser.parse_args()


def build_config_and_env(args):

    cfg = OmegaConf.load(SOURCE_DIR / "config.yaml")

    # Target environment.
    cfg.task = TARGET_TASK
    cfg.obs = "state"
    cfg.seed = args.seed

    # 19M TD-MPC2 architecture.
    cfg.model_size = 19

    for key, value in MODEL_SIZE[19].items():
        cfg[key] = value

    # Single-task training from scratch.
    # No task embedding and no pretrained weights.
    cfg.multitask = False
    cfg.tasks = [TARGET_TASK]
    cfg.task_dim = 0

    # Training configuration.
    cfg.steps = args.steps
    cfg.batch_size = args.batch_size
    cfg.buffer_size = args.buffer_size
    cfg.eval_freq = args.eval_freq
    cfg.eval_episodes = args.eval_episodes

    # Disable compilation and video for the first experiments.
    cfg.compile = False
    cfg.save_video = False
    cfg.enable_wandb = False
    cfg.save_agent = False

    cfg.exp_name = "door_lock_scratch"
    cfg.task_title = "Door Lock Scratch"

    # These fields are not used for training, but are populated
    # to avoid unresolved mandatory values in the base config.
    cfg.checkpoint = "none"
    cfg.data_dir = str(ROOT / "data")
    cfg.wandb_project = "none"
    cfg.wandb_entity = "none"
    cfg.work_dir = str(args.output_dir.expanduser().resolve())

    # Create the standard single-task Door Lock environment.
    # This automatically sets obs_shape, action_dim,
    # episode_length and seed_steps.
    env = make_env(cfg)

    if tuple(env.observation_space.shape) != (OBS_DIM,):
        env.close()
        raise RuntimeError(
            f"Expected observation shape {(OBS_DIM,)}, "
            f"got {tuple(env.observation_space.shape)}"
        )

    if tuple(env.action_space.shape) != (ACTION_DIM,):
        env.close()
        raise RuntimeError(
            f"Expected action shape {(ACTION_DIM,)}, "
            f"got {tuple(env.action_space.shape)}"
        )

    # Override seed steps after make_env, since make_env sets
    # its own default based on episode length.
    cfg.seed_steps = args.seed_steps

    cfg.bin_size = (
        (cfg.vmax - cfg.vmin) / (cfg.num_bins - 1)
    )

    cfg.obs_shapes = {"state": [OBS_DIM]}
    cfg.action_dims = [ACTION_DIM]
    cfg.episode_lengths = [cfg.episode_length]

    return cfg_to_dataclass(cfg), env


def make_transition(
    obs,
    action=None,
    reward=None,
    terminated=None,
):
    """Convert one environment transition into a TensorDict."""

    obs_tensor = torch.as_tensor(
        obs, dtype=torch.float32
    ).detach().cpu().reshape(OBS_DIM)

    if action is None:
        action_tensor = torch.full(
            (ACTION_DIM,),
            float("nan"),
            dtype=torch.float32,
        )
    else:
        action_tensor = torch.as_tensor(
            action, dtype=torch.float32
        ).detach().cpu().reshape(ACTION_DIM)

    reward_value = (
        float("nan")
        if reward is None
        else float(torch.as_tensor(reward).detach().cpu().item())
    )

    terminated_value = (
        float("nan")
        if terminated is None
        else float(torch.as_tensor(terminated).detach().cpu().item())
    )

    return TensorDict(
        {
            "obs": obs_tensor.unsqueeze(0),
            "action": action_tensor.unsqueeze(0),
            "reward": torch.tensor(
                [reward_value], dtype=torch.float32
            ),
            "terminated": torch.tensor(
                [terminated_value], dtype=torch.float32
            ),
        },
        batch_size=[1],
    )


def evaluate(agent, env, num_episodes, step, start_time):

    rewards = []
    successes = []
    lengths = []

    for _ in range(num_episodes):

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
            )

            obs, reward, done, info = env.step(action)

            episode_reward += float(
                torch.as_tensor(reward).item()
            )

            episode_length += 1

            if episode_length > 100:
                raise RuntimeError(
                    "Door Lock evaluation exceeded 100 steps."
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

    write_header = not path.exists()

    with path.open(
        "a", newline="", encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file, fieldnames=fieldnames
        )

        if write_header:
            writer.writeheader()

        writer.writerow({
            key: row.get(key, "")
            for key in fieldnames
        })


def save_checkpoint(agent, output_dir, filename, step):

    final_path = output_dir / filename
    temp_path = output_dir / (filename + ".tmp")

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
        raise ValueError(
            "--steps must be greater than --seed-steps."
        )

    if min(
        args.seed_steps,
        args.eval_freq,
        args.eval_episodes,
        args.batch_size,
        args.buffer_size,
    ) < 1:
        raise ValueError(
            "Training and evaluation parameters must be positive."
        )

    if args.buffer_size < args.batch_size:
        raise ValueError(
            "--buffer-size must be at least --batch-size."
        )

    if args.save_freq < 0:
        raise ValueError("--save-freq cannot be negative.")

    if (
        args.initial_updates is not None
        and args.initial_updates < 1
    ):
        raise ValueError(
            "--initial-updates must be positive."
        )

    torch.set_num_threads(args.torch_threads)

    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.benchmark = True

    set_seed(args.seed)

    cfg, env = build_config_and_env(args)

    output_dir = (
        args.output_dir.expanduser().resolve()
        / f"seed_{args.seed}"
    )

    output_dir.mkdir(parents=True, exist_ok=True)

    run_config = {
        "experiment": "scratch",
        "target_task": TARGET_TASK,
        "initialization": "random",
        "pretrained_checkpoint": None,
        "model_size": 19,
        "multitask": False,
        "task_dim": 0,
        "steps": args.steps,
        "seed": args.seed,
        "seed_steps": args.seed_steps,
        "initial_updates": (
            args.seed_steps
            if args.initial_updates is None
            else args.initial_updates
        ),
        "eval_freq": args.eval_freq,
        "eval_episodes": args.eval_episodes,
        "batch_size": args.batch_size,
        "buffer_size": args.buffer_size,
        "horizon": cfg.horizon,
        "observation_dim": OBS_DIM,
        "action_dim": ACTION_DIM,
        "episode_length": cfg.episode_length,
    }

    (output_dir / "run_config.json").write_text(
        json.dumps(run_config, indent=2),
        encoding="utf-8",
    )

    start_time = time.time()

    agent = None

    try:

        print("====================================================")
        print(
            "TD-MPC2 FROM-SCRATCH TRAINING: META-WORLD DOOR LOCK",
            flush=True,
        )

        print("GPU:", torch.cuda.get_device_name(0))
        print("Model size: 19M")
        print("Task embedding: disabled (single-task baseline)")
        print("No pretrained checkpoint will be loaded.")
        print("Environment steps:", args.steps)
        print("Seed:", args.seed)
        print("Output directory:", output_dir)
        print("====================================================")

        # --------------------------------------------------
        # 1. Initialize a completely new TD-MPC2 model
        # --------------------------------------------------

        print(
            "\nConstructing randomly initialized 19M TD-MPC2 model...",
            flush=True,
        )

        agent = TDMPC2(cfg)

        print(
            "Model parameters:",
            f"{agent.model.total_params:,}",
            flush=True,
        )

        print("Observation shape:", cfg.obs_shape)
        print("Action dimension:", cfg.action_dim)
        print("Episode length:", cfg.episode_length)

        # --------------------------------------------------
        # 2. Create replay buffer
        # --------------------------------------------------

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

        # --------------------------------------------------
        # 3. Online training loop
        # --------------------------------------------------

        step = 0
        episode_index = 0

        done = True
        eval_next = False

        obs = None
        episode_tds = []

        episode_reward = 0.0
        last_info = {}
        last_update_metrics = {}

        # Same step/update schedule as the fine-tuning script.
        while step <= args.steps:

            if step % args.eval_freq == 0:
                eval_next = True

            # ----------------------------------------------
            # End previous episode and start a new episode
            # ----------------------------------------------

            if done:

                if eval_next:

                    metrics = evaluate(
                        agent,
                        env,
                        args.eval_episodes,
                        step,
                        start_time,
                    )

                    append_csv(
                        eval_path,
                        eval_fields,
                        metrics,
                    )

                    print(
                        "[EVAL] step={step:.0f} "
                        "reward={episode_reward:.3f} "
                        "success={episode_success:.3f} "
                        "length={episode_length:.1f}".format(
                            **metrics
                        ),
                        flush=True,
                    )

                    eval_next = False

                # Store the completed episode.
                if step > 0 and episode_tds:

                    buffer.add(
                        torch.cat(episode_tds, dim=0)
                    )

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

                    if (
                        episode_index == 1
                        or episode_index % 10 == 0
                    ):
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
                    make_transition(obs)
                ]

                episode_reward = 0.0
                last_info = {}

            if obs is None:
                raise RuntimeError(
                    "Environment observation was not initialized."
                )

            # ----------------------------------------------
            # Random actions during seed collection
            # ----------------------------------------------

            if step > args.seed_steps:

                action = agent.act(
                    obs,
                    t0=(len(episode_tds) == 1),
                    eval_mode=False,
                ).detach().cpu().float()

            else:

                action = env.rand_act().detach().cpu().float()

            # ----------------------------------------------
            # Interact with Door Lock
            # ----------------------------------------------

            next_obs, reward, done, info = env.step(action)

            terminated = info.get("terminated", 0.0)

            episode_tds.append(
                make_transition(
                    next_obs,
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

            # ----------------------------------------------
            # Update TD-MPC2
            # ----------------------------------------------

            if step >= args.seed_steps:

                if step == args.seed_steps:

                    num_updates = (
                        args.seed_steps
                        if args.initial_updates is None
                        else args.initial_updates
                    )

                    if buffer.num_eps == 0:
                        raise RuntimeError(
                            "Replay buffer is empty at first update."
                        )

                    print(
                        f"Starting initial replay updates: {num_updates}",
                        flush=True,
                    )

                else:

                    num_updates = 1

                for _ in range(num_updates):
                    last_update_metrics = agent.update(buffer)

            # ----------------------------------------------
            # Save periodic checkpoints
            # ----------------------------------------------

            if (
                args.save_freq
                and step > 0
                and step % args.save_freq == 0
            ):

                save_checkpoint(
                    agent,
                    output_dir,
                    "agent_latest.pt",
                    step,
                )

            if step > 0 and step % 100 == 0:

                print(
                    f"[PROGRESS] step={step}/{args.steps} "
                    f"buffer_episodes={buffer.num_eps}",
                    flush=True,
                )

            step += 1

        # --------------------------------------------------
        # 4. Save final episode if it ended at the boundary
        # --------------------------------------------------

        if done and episode_tds and len(episode_tds) > 1:

            buffer.add(
                torch.cat(episode_tds, dim=0)
            )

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

        # Final evaluation if due.
        if eval_next:

            metrics = evaluate(
                agent,
                env,
                args.eval_episodes,
                step,
                start_time,
            )

            append_csv(
                eval_path,
                eval_fields,
                metrics,
            )

            print(
                "[EVAL] step={step:.0f} "
                "reward={episode_reward:.3f} "
                "success={episode_success:.3f} "
                "length={episode_length:.1f}".format(
                    **metrics
                ),
                flush=True,
            )

        # --------------------------------------------------
        # 5. Save final model and summary
        # --------------------------------------------------

        save_checkpoint(
            agent,
            output_dir,
            "agent_latest.pt",
            step,
        )

        save_checkpoint(
            agent,
            output_dir,
            "agent_final.pt",
            step,
        )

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
            "final_checkpoint": str(
                output_dir / "agent_final.pt"
            ),
            "eval_csv": str(eval_path),
            "train_episodes_csv": str(train_path),
            "elapsed_time_sec": time.time() - start_time,
        }

        (output_dir / "summary.json").write_text(
            json.dumps(summary, indent=2),
            encoding="utf-8",
        )

        print("\n====================================================")
        print("DOOR LOCK SCRATCH TRAINING COMPLETED")
        print("Final model:", output_dir / "agent_final.pt")
        print("Evaluation results:", eval_path)
        print("Training episodes:", train_path)
        print("====================================================")

    finally:
        env.close()


def main():

    args = parse_args()
    train(args)


if __name__ == "__main__":
    main()
