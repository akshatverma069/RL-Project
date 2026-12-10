
import argparse
import csv
import json
import random
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from tensordict import TensorDict

from common.buffer import Buffer
from tdmpc2.tdmpc2 import TDMPC2
from envs.maniskill import make_env as make_maniskill_env
from envs.wrappers.tensor import TensorWrapper


CHECKPOINT = "checkpoints/mt70-19M-pickcube-adapted-39d.pt"


class Config(SimpleNamespace):
    def get(self, key, default=None):
        return getattr(self, key, default)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Fine-tune MT70 TD-MPC2 on ManiSkill2 PickCube."
    )

    # Main experiment: one seed and 50,000 environment actions.
    parser.add_argument("--steps", type=int, default=50_000)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--seed-steps", type=int, default=1_000)

    # Evaluation and saving.
    parser.add_argument("--eval-freq", type=int, default=5_000)
    parser.add_argument("--eval-episodes", type=int, default=10)
    parser.add_argument("--save-every", type=int, default=10_000)

    # Training.
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--buffer-size", type=int, default=1_000_000)

    # MPC.
    parser.add_argument("--iterations", type=int, default=6)
    parser.add_argument("--num-samples", type=int, default=512)
    parser.add_argument("--num-elites", type=int, default=64)
    parser.add_argument("--num-pi-trajs", type=int, default=24)

    parser.add_argument("--checkpoint", default=CHECKPOINT)
    parser.add_argument(
        "--output-dir",
        default="runs/pickcube_mt70_50k_seed1"
    )

    args = parser.parse_args()

    if args.steps <= args.seed_steps:
        parser.error("steps must be greater than seed-steps")
    if args.eval_freq <= 0 or args.eval_episodes <= 0:
        parser.error("Evaluation settings must be positive")
    if args.save_every <= 0:
        parser.error("save-every must be positive")
    if args.num_elites > args.num_samples:
        parser.error("num-elites cannot exceed num-samples")
    if args.num_pi_trajs > args.num_samples:
        parser.error("num-pi-trajs cannot exceed num-samples")

    return args


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def make_config(args):
    # Exact MT70 19M architecture.
    return Config(
        task="pick-cube",
        tasks=["pick-cube"],
        multitask=True,

        obs="state",
        obs_shape={"state": (39,)},

        # Retain the pretrained six-dimensional action representation.
        # Only the first four dimensions are used by PickCube.
        action_dim=6,
        action_dims=[4],
        task_dim=96,

        episode_length=100,
        episode_lengths=[100],

        enc_dim=1024,
        mlp_dim=1024,
        latent_dim=768,
        num_enc_layers=3,
        num_channels=32,
        num_q=5,
        simnorm_dim=8,
        dropout=0.01,

        num_bins=101,
        vmin=-10,
        vmax=10,
        bin_size=0.2,

        episodic=False,
        log_std_min=-10,
        log_std_max=2,

        lr=3e-4,
        enc_lr_scale=0.3,
        tau=0.01,

        discount_denom=5,
        discount_min=0.95,
        discount_max=0.995,

        mpc=True,
        iterations=args.iterations,
        horizon=3,
        num_samples=args.num_samples,
        num_elites=args.num_elites,
        num_pi_trajs=args.num_pi_trajs,

        min_std=0.05,
        max_std=2.0,
        temperature=0.5,

        rho=0.5,
        consistency_coef=20.0,
        reward_coef=0.1,
        value_coef=0.1,
        termination_coef=1.0,
        entropy_coef=1e-4,
        grad_clip_norm=20.0,

        batch_size=args.batch_size,
        buffer_size=args.buffer_size,
        steps=args.steps,
        seed_steps=args.seed_steps,
        seed=args.seed,
        compile=False,
    )


def make_transition(obs, action=None, reward=None, terminated=None):
    """Create one task-conditioned replay transition."""

    if action is None:
        action = torch.full((6,), float("nan"))

    if reward is None:
        reward = torch.tensor(float("nan"))

    if terminated is None:
        terminated = torch.tensor(float("nan"))

    return TensorDict(
        {
            "obs": obs.detach().cpu().float().unsqueeze(0),
            "action": action.detach().cpu().float().reshape(1, 6),
            "reward": torch.as_tensor(
                reward, dtype=torch.float32
            ).detach().cpu().reshape(1),
            "terminated": torch.as_tensor(
                terminated, dtype=torch.float32
            ).detach().cpu().reshape(1),
            # PickCube is the only task in this adapted model.
            "task": torch.tensor([0], dtype=torch.int64),
        },
        batch_size=[1],
    )


def append_csv(path, row):
    path = Path(path)
    exists = path.exists()

    with path.open("a", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(row.keys()))

        if not exists:
            writer.writeheader()

        writer.writerow(row)


@torch.no_grad()
def evaluate(env, agent, args, step, start_time):
    """Evaluate the current policy on independent episodes."""

    rewards = []
    successes = []
    lengths = []

    for episode in range(args.eval_episodes):
        obs = env.reset()
        done = False
        episode_reward = 0.0
        episode_length = 0
        info = {}

        while not done:
            torch.compiler.cudagraph_mark_step_begin()

            action6 = agent.act(
                obs,
                t0=(episode_length == 0),
                eval_mode=True,
                task=0,
            )

            # Convert six model action dimensions to four environment actions.
            obs, reward, done, info = env.step(action6[:4])

            episode_reward += reward.item()
            episode_length += 1

        rewards.append(episode_reward)
        successes.append(float(info.get("success", 0.0)))
        lengths.append(episode_length)

    return {
        "step": step,
        "mean_episode_reward": float(np.mean(rewards)),
        "success_rate": float(np.mean(successes)),
        "mean_episode_length": float(np.mean(lengths)),
        "eval_episodes": args.eval_episodes,
        "elapsed_time": time.time() - start_time,
    }


def main():
    args = parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this experiment.")

    if not Path(args.checkpoint).is_file():
        raise FileNotFoundError(args.checkpoint)

    output_dir = Path(args.output_dir)

    # Never overwrite the results of an earlier run.
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(
            f"Output directory is not empty: {output_dir}. "
            "Choose a new output directory."
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    models_dir = output_dir / "models"
    models_dir.mkdir(exist_ok=True)

    torch.cuda.set_device(0)
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")

    seed_everything(args.seed)
    cfg = make_config(args)

    with (output_dir / "config.json").open("w") as file:
        json.dump(vars(cfg), file, indent=2)

    print("\n========== PICKCUBE FINE-TUNING ==========")
    print("Training steps:", args.steps)
    print("Seed:", args.seed)
    print("Number of seeds: 1")
    print("Random exploration steps:", args.seed_steps)
    print("Evaluation frequency:", args.eval_freq)
    print("Evaluation episodes:", args.eval_episodes)
    print("Checkpoint:", args.checkpoint)
    print("Output directory:", output_dir)

    print("\n========== BUILD AGENT ==========")
    agent = TDMPC2(cfg)
    agent.load(args.checkpoint)
    print("Adapted MT70 checkpoint loaded.")

    print("\n========== BUILD PICKCUBE ENVIRONMENT ==========")
    raw_env = make_maniskill_env(
        SimpleNamespace(task="pick-cube", obs="state")
    )
    env = TensorWrapper(raw_env)

    # Set the environment and action-space seeds.
    base_env = env.unwrapped
    seed_fn = getattr(base_env, "seed", None)

    if callable(seed_fn):
        seed_fn(args.seed)

    if hasattr(env.action_space, "seed"):
        env.action_space.seed(args.seed)

    buffer = Buffer(cfg)

    train_csv = output_dir / "train.csv"
    eval_csv = output_dir / "eval.csv"
    updates_csv = output_dir / "updates.csv"

    start_time = time.time()

    step = 0
    episode_idx = 0
    done = True
    obs = None
    info = {}
    transitions = None
    episode_reward = 0.0
    episode_length = 0
    last_eval_step = None
    last_update_metrics = None

    def save_model(identifier):
        path = models_dir / f"{identifier}.pt"
        agent.save(path)
        print("Saved model:", path)

    def finish_episode():
        nonlocal episode_idx

        terminated = float(
            torch.as_tensor(info["terminated"]).item()
        )

        success = float(
            torch.as_tensor(info.get("success", 0.0)).item()
        )

        if terminated > 0.5 and success < 0.5:
            raise RuntimeError(
                "PickCube terminated without reporting success. "
                "Inspect environment termination handling."
            )

        if terminated > 0.5:
            print(
                f"Successful PickCube terminal in episode "
                f"{episode_idx + 1}; storing terminal transition."
            )

        # Add the completed episode to replay.
        episode_td = torch.cat(transitions, dim=0)
        buffer.add(episode_td)
        episode_idx += 1

        row = {
            "step": step,
            "episode": episode_idx,
            "episode_reward": episode_reward,
            "episode_success": float(info.get("success", 0.0)),
            "episode_length": episode_length,
            "elapsed_time": time.time() - start_time,
        }

        append_csv(train_csv, row)

        print(
            f"Episode {episode_idx} | Step {step} | "
            f"Reward {episode_reward:.3f} | "
            f"Success {row['episode_success']:.1f} | "
            f"Length {episode_length}"
        )

    def run_evaluation():
        nonlocal last_eval_step

        metrics = evaluate(env, agent, args, step, start_time)
        append_csv(eval_csv, metrics)
        last_eval_step = step

        print(
            f"\nEVALUATION | Step {step} | "
            f"Mean reward {metrics['mean_episode_reward']:.3f} | "
            f"Success rate {metrics['success_rate']:.3f} | "
            f"Mean length {metrics['mean_episode_length']:.1f}\n"
        )

        if step > 0 and step % args.save_every == 0:
            save_model(f"step_{step}")

    try:
        print("\n========== STARTING TRAINING ==========")

        while step < args.steps:

            # Evaluate at the beginning of an episode.
            if done:
                if step % args.eval_freq == 0 and last_eval_step != step:
                    run_evaluation()

                if step > 0 and transitions is not None:
                    finish_episode()

                obs = env.reset()
                transitions = [make_transition(obs)]

                episode_reward = 0.0
                episode_length = 0

            current_step = step

            # Random exploration, followed by task-conditioned MPC.
            if current_step > args.seed_steps:
                torch.compiler.cudagraph_mark_step_begin()

                action6 = agent.act(
                    obs,
                    t0=(episode_length == 0),
                    eval_mode=False,
                    task=0,
                )
            else:
                action4_native = env.rand_act()

                action6 = torch.zeros(6, dtype=torch.float32)
                action6[:4] = action4_native

                # Store random actions in the model's Meta-World convention.
                # ManiSkillWrapper flips action[3] before sending it to the
                # environment, so invert it here before replay storage.
                action6[3] *= -1.0

            # Only the first four dimensions go to the environment.
            obs, reward, done, info = env.step(action6[:4])

            transitions.append(
                make_transition(
                    obs,
                    action6,
                    reward,
                    info["terminated"],
                )
            )

            episode_reward += reward.item()
            episode_length += 1
            step += 1

            # Match the original TD-MPC2 seed-data update schedule.
            if current_step >= args.seed_steps:

                if current_step == args.seed_steps:
                    num_updates = args.seed_steps

                    print(
                        "\nPretraining on collected seed data:",
                        num_updates,
                        "gradient updates..."
                    )
                else:
                    num_updates = 1

                for _ in range(num_updates):
                    last_update_metrics = agent.update(buffer)

                # Log the last update of the current training step.
                if step == args.seed_steps + 1 or step % 1000 == 0:
                    row = {"step": step}

                    for key, value in last_update_metrics.items():
                        row[key] = float(value.detach().item())

                    append_csv(updates_csv, row)

            if step % 1000 == 0:
                elapsed = time.time() - start_time
                speed = step / max(elapsed, 1.0)

                print(
                    f"Progress: {step:,}/{args.steps:,} | "
                    f"Episodes: {episode_idx} | "
                    f"Speed: {speed:.1f} actions/sec"
                )

        # Store the final episode if the budget ended exactly at
        # its episode boundary.
        if done and transitions is not None and episode_length > 0:
            finish_episode()

        # Always perform a final evaluation.
        if last_eval_step != step:
            run_evaluation()

        save_model("final")

        print("\n========== TRAINING COMPLETED ==========")
        print("Environment actions:", step)
        print("Seed:", args.seed)
        print("Training CSV:", train_csv)
        print("Evaluation CSV:", eval_csv)
        print("Update metrics CSV:", updates_csv)
        print("Final checkpoint:", models_dir / "final.pt")

    except KeyboardInterrupt:
        print("\nTraining interrupted. Saving current model...")
        save_model("interrupted")
        raise

    except Exception:
        print("\nTraining failed. Saving current model...")
        save_model("interrupted")
        raise

    finally:
        env.close()


if __name__ == "__main__":
    main()
