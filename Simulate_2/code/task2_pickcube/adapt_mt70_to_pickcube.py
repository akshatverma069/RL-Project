import os
from copy import deepcopy
from types import SimpleNamespace

import torch

from common import MODEL_SIZE, TASK_SET
from common.layers import api_model_conversion
from common.world_model import WorldModel


SOURCE = "checkpoints/mt70-19M.pt"
OUTPUT = "checkpoints/mt70-19M-pickcube-adapted-39d.pt"

SOURCE_OBS_DIM = 39
TARGET_OBS_DIM = 39
TASK_DIM = 96
SOURCE_TASK = "mw-pick-place"
SOURCE_TASK_INDEX = 51
INTERNAL_ACTION_DIM = 6
TARGET_ACTION_DIM = 4


def main():
    if not os.path.isfile(SOURCE):
        raise FileNotFoundError(SOURCE)

    if os.path.exists(OUTPUT):
        raise FileExistsError(
            f"{OUTPUT} already exists. Refusing to overwrite it."
        )

    print("Loading original MT70 checkpoint...")
    checkpoint = torch.load(
        SOURCE, map_location="cpu", weights_only=False
    )

    original_state = checkpoint["model"]
    original_metadata = checkpoint.get("metadata", {})

    # Reconstruct the exact 19M architecture from the model-size
    # configuration. Do not trust the inconsistent checkpoint metadata.
    arch = MODEL_SIZE[19]

    cfg = SimpleNamespace(
        multitask=True,
        tasks=["pick-cube"],
        task_dim=TASK_DIM,
        action_dim=INTERNAL_ACTION_DIM,
        action_dims=[TARGET_ACTION_DIM],
        obs_shape={"state": (TARGET_OBS_DIM,)},
        obs="state",
        episodic=False,
        num_bins=101,
        dropout=0.01,
        num_q=5,
        log_std_min=-10,
        log_std_max=2,
        simnorm_dim=8,
        **arch,
    )

    print("Building target PickCube model...")
    target_model = WorldModel(cfg)
    target_state = target_model.state_dict()

    # Work on a copy because the legacy Q-network conversion mutates
    # its input state dictionary.
    adapted_state = {
        key: value.detach().cpu().clone()
        if torch.is_tensor(value) else deepcopy(value)
        for key, value in original_state.items()
    }

    print("Converting checkpoint state-dict format if required...")
    api_model_conversion(target_state, adapted_state)

    # 1. Preserve the pretrained encoder exactly.
    encoder_key = "_encoder.state.0.weight"

    old_encoder = adapted_state[encoder_key]
    expected_shape = (arch["enc_dim"], SOURCE_OBS_DIM + TASK_DIM)

    assert SOURCE_OBS_DIM == TARGET_OBS_DIM
    assert tuple(old_encoder.shape) == expected_shape, (
        f"Unexpected source encoder shape: {tuple(old_encoder.shape)}; "
        f"expected {expected_shape}"
    )

    # Both tasks use the same 39-dimensional observation representation.
    # Therefore, do not expand, truncate, pad, or reinitialize the encoder.
    # The pretrained encoder tensor remains unchanged.

    # 2. Verify task ordering before selecting the embedding.
    held_out = {
        "walker-run",
        "cheetah-run",
        "hopper-hop",
        "pendulum-swingup",
        "reacher-hard",
        "mw-bin-picking",
        "mw-box-close",
        "mw-door-lock",
        "mw-door-unlock",
        "mw-hand-insert",
    }

    mt70_tasks = [
        task for task in TASK_SET["mt80"]
        if task not in held_out
    ]

    assert len(mt70_tasks) == 70
    assert mt70_tasks[SOURCE_TASK_INDEX] == SOURCE_TASK

    old_embedding = adapted_state["_task_emb.weight"]
    assert tuple(old_embedding.shape) == (70, TASK_DIM)

    adapted_state["_task_emb.weight"] = (
        old_embedding[SOURCE_TASK_INDEX:SOURCE_TASK_INDEX + 1].clone()
    )

    # 3. Enable only the four PickCube action dimensions.
    action_mask = torch.zeros(1, INTERNAL_ACTION_DIM)
    action_mask[:, :TARGET_ACTION_DIM] = 1.0
    adapted_state["_action_masks"] = action_mask

    # 4. Check every source/target key and tensor shape.
    missing = sorted(set(target_state) - set(adapted_state))
    unexpected = sorted(set(adapted_state) - set(target_state))

    shape_mismatches = []
    for key in set(target_state).intersection(adapted_state):
        source_shape = getattr(adapted_state[key], "shape", None)
        target_shape = getattr(target_state[key], "shape", None)
        if source_shape != target_shape:
            shape_mismatches.append(
                (key, tuple(source_shape), tuple(target_shape))
            )

    print("\n========== STATE DICTIONARY VALIDATION ==========")
    print("Missing keys:", missing)
    print("Unexpected keys:", unexpected)
    print("Shape mismatches:", shape_mismatches)

    if missing or unexpected or shape_mismatches:
        raise RuntimeError(
            "Checkpoint adaptation failed strict state-dict validation."
        )

    # 5. Strictly load into the target architecture.
    print("\nStrictly loading adapted state into target model...")
    result = target_model.load_state_dict(adapted_state, strict=True)
    print(result)

    # 6. Verify that the pretrained encoder is unchanged.
    loaded = target_model.state_dict()

    assert torch.equal(
        loaded[encoder_key],
        old_encoder,
    ), "The pretrained encoder changed during adaptation."

    assert tuple(loaded[encoder_key].shape) == (
        arch["enc_dim"],
        SOURCE_OBS_DIM + TASK_DIM,
    )

    # 7. Save a new checkpoint; original remains untouched.
    metadata = deepcopy(original_metadata)
    metadata.update({
        "task": "pick-cube",
        "model_size": 19,
        "latent_dim": 768,
        "task_dim": TASK_DIM,
        "enc_dim": arch["enc_dim"],
        "mlp_dim": arch["mlp_dim"],
        "num_enc_layers": arch["num_enc_layers"],
        "source_checkpoint": SOURCE,
        "source_task_embedding": SOURCE_TASK,
        "source_task_index": SOURCE_TASK_INDEX,
        "source_observation_dim": SOURCE_OBS_DIM,
        "target_observation_dim": TARGET_OBS_DIM,
        "internal_action_dim": INTERNAL_ACTION_DIM,
        "target_action_dim": TARGET_ACTION_DIM,
        "transfer_type": "MT70 PickPlace to ManiSkill2 PickCube, 39D state",
    })

    torch.save(
        {
            "model": loaded,
            "metadata": metadata,
        },
        OUTPUT
    )

    print("\n========== ADAPTATION SUCCESSFUL ==========")
    print("Output:", OUTPUT)
    print("Encoder:", tuple(loaded[encoder_key].shape))
    print("Task embedding:", tuple(loaded["_task_emb.weight"].shape))
    print("Action mask:", loaded["_action_masks"].tolist())
    print("Latent dimension:", arch["latent_dim"])
    print("All state-dict tensors loaded strictly.")
    print("\nOriginal checkpoint was not modified.")


if __name__ == "__main__":
    main()
