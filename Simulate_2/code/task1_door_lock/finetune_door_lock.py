
import os
import sys
from pathlib import Path

# --------------------------------------------------
# Paths and environment
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent
SOURCE_DIR = ROOT / "tdmpc2"
CHECKPOINT_PATH = ROOT / "checkpoints" / "mt70-19M.pt"

sys.path.insert(0, str(SOURCE_DIR))

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("LAZY_LEGACY_OP", "0")

import torch
from omegaconf import OmegaConf

from common import MODEL_SIZE, TASK_SET
from common.parser import cfg_to_dataclass
from tdmpc2 import TDMPC2


def main():

    assert CHECKPOINT_PATH.exists(), (
        f"Checkpoint not found: {CHECKPOINT_PATH}"
    )

    assert torch.cuda.is_available(), "CUDA is not available."

    torch.set_float32_matmul_precision("high")

    print("Checkpoint:", CHECKPOINT_PATH)
    print("GPU:", torch.cuda.get_device_name(0))

    # --------------------------------------------------
    # 1. Reconstruct the original MT70 task ordering
    # --------------------------------------------------

    held_out = {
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

    mt80 = TASK_SET["mt80"]
    mt70 = [task for task in mt80 if task not in held_out]

    assert len(mt80) == 80
    assert len(mt70) == 70

    door_open_idx = mt70.index("mw-door-open")
    door_lock_idx = len(mt70)

    assert door_open_idx == 36
    assert door_lock_idx == 70

    tasks = mt70 + ["mw-door-lock"]

    print("\nOriginal MT70 tasks:", len(mt70))
    print("Door Open embedding index:", door_open_idx)
    print("New Door Lock index:", door_lock_idx)

    # --------------------------------------------------
    # 2. Build the extended model configuration
    # --------------------------------------------------

    cfg = OmegaConf.load(ROOT / "tdmpc2" / "config.yaml")

    cfg.task = "mt80"
    cfg.model_size = 19

    # Use the 19M architecture.
    for key, value in MODEL_SIZE[19].items():
        cfg[key] = value

    cfg.multitask = True
    cfg.task_dim = 96
    cfg.tasks = tasks

    # Door Lock observation has 39 dimensions.
    cfg.obs = "state"
    cfg.obs_shape = {"state": [39]}

    # The pretrained policy has 6 action dimensions.
    # Door Lock itself uses only 4.
    cfg.action_dim = 6
    cfg.action_dims = [6] * 70 + [4]

    # 25 DMControl tasks and 45 Meta-World tasks
    # in MT70; append the new Door Lock task.
    cfg.episode_lengths = [500] * 25 + [100] * 46
    cfg.episode_length = 100
    cfg.seed_steps = 1000

    cfg.bin_size = (
        (cfg.vmax - cfg.vmin) / (cfg.num_bins - 1)
    )

    # Initial model-loading test settings.
    cfg.compile = False
    cfg.save_video = False
    cfg.enable_wandb = False
    cfg.save_agent = False
    cfg.seed = 1
    cfg.exp_name = "door_lock_initialization"

    assert len(cfg.tasks) == 71
    assert len(cfg.action_dims) == 71
    assert len(cfg.episode_lengths) == 71

    cfg = cfg_to_dataclass(cfg)

    # --------------------------------------------------
    # 3. Construct the extended TD-MPC2 model
    # --------------------------------------------------

    print("\nConstructing 19M TD-MPC2 model...")

    agent = TDMPC2(cfg)

    print("Model constructed.")
    print(
        "Task embedding shape:",
        tuple(agent.model._task_emb.weight.shape)
    )

    # --------------------------------------------------
    # 4. Load the original MT70 checkpoint
    # --------------------------------------------------

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location="cpu",
        weights_only=True
    )

    source = {
        key: value.clone()
        for key, value in checkpoint["model"].items()
    }

    old_embeddings = source["_task_emb.weight"]

    assert tuple(old_embeddings.shape) == (70, 96)

    # Initialize Door Lock from Door Open.
    new_embedding = old_embeddings[
        door_open_idx:door_open_idx + 1
    ].clone()

    source["_task_emb.weight"] = torch.cat(
        [old_embeddings, new_embedding],
        dim=0
    )

    assert tuple(source["_task_emb.weight"].shape) == (71, 96)

    print("\nLoading pretrained MT70 weights...")

    agent.load({"model": source})

    # --------------------------------------------------
    # 5. Verify the initialization
    # --------------------------------------------------

    embeddings = agent.model._task_emb.weight.detach().cpu()

    torch.testing.assert_close(
        embeddings[door_lock_idx],
        embeddings[door_open_idx],
        rtol=0,
        atol=0
    )

    expected_mask = torch.tensor(
        [1., 1., 1., 1., 0., 0.]
    )

    actual_mask = (
        agent.model._action_masks[door_lock_idx]
        .detach()
        .cpu()
    )

    torch.testing.assert_close(actual_mask, expected_mask)

    # Verify pretrained encoder weights are unchanged.
    torch.testing.assert_close(
        agent.model._encoder["state"][0].weight.detach().cpu(),
        checkpoint["model"]["_encoder.state.0.weight"]
    )

    print("\n========== MODEL VALIDATION ==========")
    print("Task embeddings:", tuple(embeddings.shape))
    print("Door Open index:", door_open_idx)
    print("Door Lock index:", door_lock_idx)
    print("Door Lock action mask:", actual_mask.tolist())
    print(
        "Encoder input dimension:",
        agent.model._encoder["state"][0].in_features
    )
    print(
        "Policy output dimension:",
        agent.model._pi[-1].out_features
    )

    # --------------------------------------------------
    # 6. Test action generation for Door Lock
    # --------------------------------------------------

    test_obs = torch.zeros(39)

    action = agent.act(
        test_obs,
        t0=True,
        eval_mode=True,
        task=door_lock_idx
    )

    assert action.shape == (6,)
    assert torch.allclose(action[4:], torch.zeros(2))

    print("\nTest action:", action.tolist())
    print("Test action shape:", tuple(action.shape))

    print("\n======================================")
    print("MODEL PREFLIGHT PASSED")
    print("Pretrained MT70 checkpoint loaded.")
    print("Door Lock initialized from Door Open.")
    print("No training has been performed.")
    print("======================================")


if __name__ == "__main__":
    main()
