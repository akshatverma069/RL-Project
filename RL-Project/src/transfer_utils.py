"""Utilities for transferring a pretrained TD-MPC2 model to a new task.

Supports both custom Robosuite checkpoints and official TD-MPC2 multi-task
checkpoints (e.g., mt70-5M.pt, mt70-19M.pt, mt80-*.pt), including:
- Automatic conversion of legacy `_Qs.params.<idx>` checkpoint keys
- Automatic detection of source obs/action/task dimensions from checkpoint weights
- Exact [z, task_emb, a] -> [z, a] column alignment
- Optional folding of average Meta-World task embedding into layer-0 biases
- Splitting [mean, log_std] in policy output layer
"""
import torch
import torch.nn as nn


def _convert_legacy_q_keys(source_state: dict) -> dict:
    """Convert older TD-MPC2 `_Qs.params.<idx>` keys to `_Qs.params.<layer>.<name>`."""
    if "_detach_Qs_params.0.weight" in source_state or "_Qs.params.0.weight" in source_state:
        return source_state

    name_map = ["weight", "bias", "ln.weight", "ln.bias"]
    converted = {}
    for key, val in source_state.items():
        if key.startswith("_Qs.params."):
            suffix = key[len("_Qs.params.") :]
            if suffix.isdigit():
                idx = int(suffix)
                new_key = f"{idx // 4}.{name_map[idx % 4]}"
                converted[f"_Qs.params.{new_key}"] = val
                converted[f"_detach_Qs_params.{new_key}"] = val
                continue
        elif key.startswith("_target_Qs.params."):
            suffix = key[len("_target_Qs.params.") :]
            if suffix.isdigit():
                idx = int(suffix)
                new_key = f"{idx // 4}.{name_map[idx % 4]}"
                converted[f"_target_Qs_params.{new_key}"] = val
                continue
        converted[key] = val
    return converted


def load_pretrained_for_transfer(
    agent,
    checkpoint_path: str,
    source_obs_dim: int = 0,
    source_action_dim: int = 0,
    target_obs_dim: int = 0,
    target_action_dim: int = 0,
    source_task_dim: int = 96,
    source_num_tasks: int = 9,
    freeze_encoder: bool = False,
    freeze_dynamics: bool = False,
    fold_task_emb: bool = True,
):
    """Load a pretrained multi-task checkpoint and adapt it for a single target task."""
    print(f"Loading pretrained checkpoint from {checkpoint_path}")
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    source_state = ckpt["model"] if "model" in ckpt else ckpt
    source_state = _convert_legacy_q_keys(dict(source_state))

    # Infer exact source dimensions directly from checkpoint tensors when available
    mean_task_emb = None
    if "_task_emb.weight" in source_state and isinstance(source_state["_task_emb.weight"], torch.Tensor):
        task_emb_w = source_state["_task_emb.weight"]
        source_num_tasks, source_task_dim = task_emb_w.shape
        if fold_task_emb:
            # For MT70 (25 DMControl + 45 Meta-World) or MT80 (30 DMControl + 50 Meta-World),
            # average over the Meta-World subset; otherwise average all tasks.
            if source_num_tasks == 70:
                mean_task_emb = task_emb_w[25:].mean(dim=0)
            elif source_num_tasks == 80:
                mean_task_emb = task_emb_w[30:].mean(dim=0)
            else:
                mean_task_emb = task_emb_w.mean(dim=0)
    else:
        source_task_dim = 0

    if "_encoder.state.0.weight" in source_state:
        source_obs_dim = source_state["_encoder.state.0.weight"].shape[1] - source_task_dim
    if "_pi.2.weight" in source_state:
        source_action_dim = source_state["_pi.2.weight"].shape[0] // 2

    print(
        f"  Detected source dims: tasks={source_num_tasks}, task_dim={source_task_dim}, "
        f"obs_dim={source_obs_dim}, action_dim={source_action_dim}"
    )

    model = agent.model
    target_state = model.state_dict()
    latent_dim = agent.cfg.latent_dim

    transferred, adapted, skipped = [], [], []

    for key, target_param in target_state.items():
        if not isinstance(target_param, torch.Tensor):
            continue
        if key not in source_state or not isinstance(source_state[key], torch.Tensor):
            skipped.append(key)
            continue

        source_param = source_state[key]
        if source_param.shape == target_param.shape:
            target_state[key] = source_param.clone()
            transferred.append(key)
        else:
            adapted.append(key)
            target_state[key] = _adapt_parameter(
                key=key,
                source_param=source_param,
                target_param=target_param,
                latent_dim=latent_dim,
                source_task_dim=source_task_dim,
                source_obs_dim=source_obs_dim,
                target_obs_dim=target_obs_dim,
                source_action_dim=source_action_dim,
                target_action_dim=target_action_dim,
            )

    if mean_task_emb is not None:
        _fold_task_emb_into_biases(
            target_state=target_state,
            source_state=source_state,
            mean_task_emb=mean_task_emb,
            latent_dim=latent_dim,
            source_obs_dim=source_obs_dim,
            source_task_dim=source_task_dim,
        )

    model.load_state_dict(target_state, strict=False)

    if freeze_encoder:
        print("Freezing encoder parameters")
        for param in model._encoder.parameters():
            param.requires_grad = False

    if freeze_dynamics:
        print("Freezing dynamics model parameters")
        for param in model._dynamics.parameters():
            param.requires_grad = False

    print("\nTransfer summary:")
    print(f"  Transferred directly: {len(transferred)} parameters")
    print(f"  Adapted (shape mismatch): {len(adapted)} parameters")
    print(f"  Skipped (not in source): {len(skipped)} parameters")
    if adapted:
        print(f"  Adapted keys: {adapted}")

    return agent


def _fold_task_emb_into_biases(
    target_state: dict,
    source_state: dict,
    mean_task_emb: torch.Tensor,
    latent_dim: int,
    source_obs_dim: int,
    source_task_dim: int,
):
    """Fold W_task @ mean_task_emb into layer-0 biases to eliminate task-emb removal shift."""
    if source_task_dim <= 0:
        return

    # Encoder: input is [obs (source_obs_dim), task_emb (source_task_dim)]
    if "_encoder.state.0.weight" in source_state and "_encoder.state.0.bias" in target_state:
        dev = target_state["_encoder.state.0.bias"].device
        w = source_state["_encoder.state.0.weight"].to(dev)
        w_task = w[:, source_obs_dim : source_obs_dim + source_task_dim]
        target_state["_encoder.state.0.bias"] = target_state["_encoder.state.0.bias"] + w_task @ mean_task_emb.to(dev)

    # Policy prior: input is [z (latent_dim), task_emb (source_task_dim)]
    if "_pi.0.weight" in source_state and "_pi.0.bias" in target_state:
        dev = target_state["_pi.0.bias"].device
        w = source_state["_pi.0.weight"].to(dev)
        w_task = w[:, latent_dim : latent_dim + source_task_dim]
        target_state["_pi.0.bias"] = target_state["_pi.0.bias"] + w_task @ mean_task_emb.to(dev)

    # Dynamics & Reward: input is [z (latent_dim), task_emb (source_task_dim), a]
    for prefix in ("_dynamics.0", "_reward.0"):
        w_key, b_key = f"{prefix}.weight", f"{prefix}.bias"
        if w_key in source_state and b_key in target_state:
            dev = target_state[b_key].device
            w = source_state[w_key].to(dev)
            w_task = w[:, latent_dim : latent_dim + source_task_dim]
            target_state[b_key] = target_state[b_key] + w_task @ mean_task_emb.to(dev)

    # Q-ensembles: shape (num_q, mlp_dim, latent_dim + source_task_dim + act_dim)
    for prefix in ("_Qs.params.0", "_detach_Qs_params.0", "_target_Qs_params.0"):
        w_key, b_key = f"{prefix}.weight", f"{prefix}.bias"
        if w_key in source_state and b_key in target_state:
            dev = target_state[b_key].device
            w = source_state[w_key].to(dev)
            w_task = w[:, :, latent_dim : latent_dim + source_task_dim]
            target_state[b_key] = target_state[b_key] + torch.einsum("qoi,i->qo", w_task, mean_task_emb.to(dev))


def _init_like(target_param: torch.Tensor) -> torch.Tensor:
    new_param = torch.zeros_like(target_param)
    if target_param.ndim >= 2:
        nn.init.trunc_normal_(new_param, std=0.02)
    return new_param


def _copy_z_and_action_cols(
    source_param: torch.Tensor,
    target_param: torch.Tensor,
    latent_dim: int,
    source_task_dim: int,
    source_action_dim: int,
    target_action_dim: int,
) -> torch.Tensor:
    """Align [z, task_emb, a] (source) -> [z, a] (target) along the last dimension."""
    new_param = _init_like(target_param)
    min_act = min(source_action_dim, target_action_dim)
    new_param[..., :latent_dim] = source_param[..., :latent_dim]
    src_a_start = latent_dim + source_task_dim
    new_param[..., latent_dim : latent_dim + min_act] = source_param[
        ..., src_a_start : src_a_start + min_act
    ]
    return new_param


def _adapt_parameter(
    key: str,
    source_param: torch.Tensor,
    target_param: torch.Tensor,
    latent_dim: int,
    source_task_dim: int,
    source_obs_dim: int,
    target_obs_dim: int,
    source_action_dim: int,
    target_action_dim: int,
) -> torch.Tensor:
    """Adapt a parameter tensor with shape mismatch between source and target models."""
    if key == "_encoder.state.0.weight":
        new_param = _init_like(target_param)
        min_obs = min(source_obs_dim if source_obs_dim > 0 else source_param.shape[1] - source_task_dim, target_obs_dim)
        new_param[:, :min_obs] = source_param[:, :min_obs]
        return new_param

    if (
        key in {"_dynamics.0.weight", "_reward.0.weight"}
        or key.endswith("Qs.params.0.weight")
        or key.endswith("Qs_params.0.weight")
    ):
        return _copy_z_and_action_cols(
            source_param, target_param, latent_dim, source_task_dim, source_action_dim, target_action_dim
        )

    if key == "_pi.0.weight":
        new_param = _init_like(target_param)
        new_param[:, :latent_dim] = source_param[:, :latent_dim]
        return new_param

    if key in {"_pi.2.weight", "_pi.2.bias"}:
        new_param = _init_like(target_param)
        src_act = source_param.shape[0] // 2
        tgt_act = target_param.shape[0] // 2
        min_act = min(src_act, tgt_act)
        new_param[:min_act] = source_param[:min_act]
        new_param[tgt_act : tgt_act + min_act] = source_param[src_act : src_act + min_act]
        return new_param

    new_param = _init_like(target_param)
    slices = tuple(slice(0, min(s, t)) for s, t in zip(source_param.shape, target_param.shape))
    new_param[slices] = source_param[slices]
    return new_param


def build_finetune_optimizer(model, cfg):
    """Build optimizer with differentiated learning rates for fine-tuning."""
    finetune_lr = cfg.lr * getattr(cfg, "finetune_lr_scale", 0.1)

    param_groups = [
        {"params": model._encoder.parameters(), "lr": finetune_lr * cfg.enc_lr_scale},
        {"params": model._dynamics.parameters(), "lr": finetune_lr},
        {"params": model._reward.parameters(), "lr": finetune_lr},
        {"params": model._termination.parameters() if cfg.episodic else [], "lr": cfg.lr},
        {"params": model._Qs.parameters(), "lr": cfg.lr},
    ]
    if cfg.multitask:
        param_groups.append({"params": model._task_emb.parameters(), "lr": cfg.lr})

    model_optim = torch.optim.Adam(param_groups, lr=cfg.lr, capturable=True)
    pi_optim = torch.optim.Adam(model._pi.parameters(), lr=cfg.lr, eps=1e-5, capturable=True)
    return model_optim, pi_optim


class GradualUnfreezer:
    """Gradually unfreezes encoder during fine-tuning."""

    def __init__(self, model, optimizer, warmup_steps: int, target_lr: float, ramp_steps: int = 10000):
        self.model = model
        self.optimizer = optimizer
        self.warmup_steps = warmup_steps
        self.target_lr = target_lr
        self.ramp_steps = ramp_steps
        self._unfrozen = False

    def step(self, current_step: int):
        if current_step < self.warmup_steps:
            return
        if not self._unfrozen:
            print(f"\n[Step {current_step}] Unfreezing encoder parameters")
            for param in self.model._encoder.parameters():
                param.requires_grad = True
            self._unfrozen = True
        if self.ramp_steps <= 1:
            if len(self.optimizer.param_groups) > 0:
                self.optimizer.param_groups[0]["lr"] = self.target_lr
            return
        ramp_progress = min(1.0, (current_step - self.warmup_steps) / self.ramp_steps)
        if len(self.optimizer.param_groups) > 0:
            self.optimizer.param_groups[0]["lr"] = self.target_lr * ramp_progress
