r"""### 3.11 Losses, validation and training.

**Loss.** For a batch, the model predicts the normalized targets. The
loss terms are:

- *Data loss:* weighted RMSE between the normalized prediction and the
  normalized target, $L_\mathrm{data} = \sqrt{\overline{w_c\,(\hat y_c -
  y_c)^2}}$, with the output weights $w$ of `u`, `v`, `h` scaled to a
  mean of 1 (`normalized_output_weights`). Lower velocity weights keep
  the year-to-year velocity jumps of the simulations from dominating the
  loss.
- *Physics loss* (`lambda_phys > 0`): RMSE of the continuity residual of
  section 3.5, scaled by `std(dh/dt)`.
- *Rollout loss* (`lambda_rollout > 0`): weighted RMSE of the scaled
  state errors over `rollout_steps` autoregressive steps (section 3.6).

$$ L_\mathrm{total} = L_\mathrm{data}
+ \lambda_\mathrm{phys}\,L_\mathrm{physics}
+ \lambda_\mathrm{rollout}\,L_\mathrm{rollout} $$

All three terms are backpropagated when their weight is positive.

**Training loop** (`train`), per epoch:

1. Stop before the epoch when another epoch of the previous duration
   would exceed `max_train_time`, so that every logged epoch is
   complete.
2. Draw new start times (`start_time_stride`).
3. For every batch: add training noise (`sigma_noise > 0`), compute the
   loss terms, backpropagate, clip the gradient norm (`grad_clip_norm`)
   and update the weights. Squared errors are accumulated over the epoch
   (`LossAccumulator`), so the epoch losses are RMSE values over all
   nodes, not means of batch values.
4. Validate (`validate`): data, physics and rollout loss over the
   complete validation split without noise. The physics and rollout
   losses are always computed for monitoring; the validation total loss
   uses the same weights as the training loss.
5. When the validation total loss improves, save the weights
   (`<name>.pt`) and the metadata file.
6. Print the epoch summary and step the learning-rate scheduler (the
   plateau scheduler uses the validation total loss).

Before the first epoch, the physics loss floor of the training and
validation data is printed (section 3.5). After training, the metadata
file is updated with the final training information and the loss
histories are written to `<name>_training_results.npz`:

| Key | Content |
|---|---|
| `train_*_losses`, `val_*_losses` (`*` = data, physics, rollout, total)
| loss per epoch |
| `train_data_losses_per_channel`, `val_data_losses_per_channel` |
unweighted data RMSE per output [epochs, 3] |
| `mse` | training total loss per epoch (same as `train_total_losses`) |
| `learning_rates` | learning rate per epoch |
| `best_validation_loss`, `best_epoch` | lowest validation total loss
and its epoch (1-based; -1 if none) |
| `physics_floor_train`, `physics_floor_val` | physics loss of the true
targets |
"""

import copy
import time
from pathlib import Path
import numpy as np
import torch
from torch_geometric.loader import DataLoader
from tqdm import tqdm
from icemesh.nb_checkpoints import _checkpoint_name
from icemesh.nb_configuration import RUN_MODE
from icemesh.nb_configuration import TRAINING_RESULTS_DIR
from icemesh.nb_constants import STATE_CHANNELS
from icemesh.nb_mesh_operators import _continuity_residual
from icemesh.nb_mesh_operators import _physics_loss_floor
from icemesh.nb_metadata import _describe_dataset
from icemesh.nb_metadata import _input_feature_names
from icemesh.nb_metadata import _model_metadata_path
from icemesh.nb_metadata import _save_model_metadata
from icemesh.nb_model_architecture import _choose_model
from icemesh.nb_normalization import _compute_stats
from icemesh.nb_normalization import _normalize
from icemesh.nb_normalization import _stats_to_device
from icemesh.nb_normalization import _unnormalize
from icemesh.nb_optimizer import _build_optimizer
from icemesh.nb_targets import _add_training_noise
from icemesh.nb_targets import _next_state_from_prediction
from icemesh.nb_targets import _predict
from icemesh.nb_targets import _rollout_squared_errors
from icemesh.nb_targets import _velocity_step_std
from icemesh.nb_targets import _velocity_target_mode


def _normalized_output_weights(args, device):
    """Give the normalized output weights.

    Return the weights of u, v and h in the data and rollout loss
    (args.output_weights, default equal weights), scaled to a mean of 1
    so that the loss stays on the scale of the unweighted loss.

    Used by: train.
    """
    weights = torch.as_tensor(
        getattr(args, "output_weights", None) or [1.0, 1.0, 1.0],
        dtype=torch.float32,
        device=device,
    )

    if weights.numel() != 3 or torch.any(weights < 0) or weights.sum() <= 0:
        raise ValueError(
            f"output_weights must be three non-negative values, received {weights.tolist()}"
        )

    return weights * 3.0 / weights.sum()


def _compute_training_stats(train_dataset, args):
    """Compute the normalization statistics of the training split.

    Returns:
        [mean_x, std_x, mean_edge, std_edge, mean_y, std_y, counts].

    Used by: section 4.4.
    """
    stats_list = list(_compute_stats(data_list=train_dataset))

    if len(stats_list) != 7:
        raise ValueError(
            f"Expected seven statistics objects but received {len(stats_list)}"
        )

    return stats_list


def _loss_terms(
    model,
    data,
    stats,
    dt,
    velocity_target,
    output_weights,
    compute_physics,
    rollout_steps,
    use_amp=False,
):
    """Compute the loss terms of one batch.

    The loss is the squared errors (for the epoch accumulation) and the
    RMSE losses (for backpropagation).

    The terms are built in the order data, physics, rollout, the same
    order as in the original training loop.

    Args:
        model: Model to evaluate.
        data: Batch on the model device.
        stats: Statistics dictionary from stats_to_device.
        dt: Time step.
        velocity_target: "tendency" or "state".
        output_weights: [3] weights of u, v and h
            (normalized_output_weights).
        compute_physics: Compute the continuity residual.
        rollout_steps: Number of rollout steps; 0 skips the rollout.
        use_amp: Enable bf16 autocast.

    Returns:
        Dictionary with
        - se_data: squared data errors [N, 3] in normalized target
          space,
        - data_loss: weighted RMSE of se_data,
        - physics_sq, physics_loss: squared scaled residuals [N] and
          their RMSE, or None,
        - se_rollout, rollout_loss: squared scaled rollout errors [N,
          steps, 3] and their weighted RMSE, or None.

    Used by: train, validate.
    """
    normalized_prediction = _predict(model, data, stats, use_amp)
    se_data = (
        normalized_prediction - _normalize(data.y, stats["mean_y"], stats["std_y"])
    ) ** 2

    terms = {
        "se_data": se_data,
        "data_loss": torch.sqrt(torch.mean(se_data * output_weights)),
        "physics_sq": None,
        "physics_loss": None,
        "se_rollout": None,
        "rollout_loss": None,
    }

    if compute_physics:
        # Predicted target in physical units and the predicted next
        # state
        prediction = _unnormalize(
            normalized_prediction, stats["mean_y"], stats["std_y"]
        )
        dhdt = prediction[:, -1]
        next_state = _next_state_from_prediction(
            data.x[:, -1, STATE_CHANNELS], prediction, dt, velocity_target
        )

        # Continuity residual with the flux of the predicted next state,
        # scaled by std(dh/dt)
        residual = (
            _continuity_residual(data, dhdt, next_state=next_state) / stats["std_y"][-1]
        )

        terms["physics_sq"] = residual**2
        terms["physics_loss"] = torch.sqrt(torch.mean(terms["physics_sq"]))

    if rollout_steps > 0:
        se_rollout = _rollout_squared_errors(
            model, data, stats, rollout_steps, dt, velocity_target, use_amp
        )

        terms["se_rollout"] = se_rollout
        terms["rollout_loss"] = torch.sqrt((se_rollout * output_weights).mean())

    return terms


class LossAccumulator:
    """Accumulate squared errors.

    Accumulate squared errors over all batches of an epoch and convert
    them to RMSE losses. The data and rollout errors are weighted with
    the output weights; the data loss per output channel is unweighted.

    Used by: train, validate.
    """

    def __init__(self):
        self.sse_data = 0.0
        self.data_count = 0
        self.sse_channels = None
        self.channel_count = 0
        self.sse_physics = 0.0
        self.physics_count = 0
        self.sse_rollout = 0.0
        self.rollout_count = 0

    def add(self, se_data, output_weights, physics_sq=None, se_rollout=None):
        """Add the (detached) squared errors of one batch.

        As returned by loss_terms.
        """
        self.sse_data += (se_data * output_weights).sum().item()
        self.data_count += se_data.numel()

        channel_sse = se_data.sum(dim=0).detach().cpu().double()
        self.sse_channels = (
            channel_sse
            if self.sse_channels is None
            else self.sse_channels + channel_sse
        )
        self.channel_count += se_data.shape[0]

        if physics_sq is not None:
            self.sse_physics += physics_sq.sum().item()
            self.physics_count += physics_sq.numel()

        if se_rollout is not None:
            self.sse_rollout += (se_rollout * output_weights).sum().item()
            self.rollout_count += se_rollout.numel()

    def losses(self, lambda_phys, lambda_rollout):
        """Get losses.

        Return (data loss, physics loss, rollout loss, total loss, data
        loss per output channel). Missing physics or rollout terms are
        0; the total loss only includes terms with a positive weight.
        """
        data_loss = (
            np.sqrt(self.sse_data / self.data_count) if self.data_count > 0 else np.nan
        )
        physics_loss = (
            np.sqrt(self.sse_physics / self.physics_count)
            if self.physics_count > 0
            else 0.0
        )
        rollout_loss = (
            np.sqrt(self.sse_rollout / self.rollout_count)
            if self.rollout_count > 0
            else 0.0
        )

        total_loss = data_loss

        if lambda_phys > 0:
            total_loss += lambda_phys * physics_loss

        if lambda_rollout > 0:
            total_loss += lambda_rollout * rollout_loss

        if self.channel_count > 0:
            data_loss_per_channel = (
                (self.sse_channels / self.channel_count).sqrt().numpy()
            )
        else:
            data_loss_per_channel = np.array([np.nan, np.nan, np.nan])

        return data_loss, physics_loss, rollout_loss, total_loss, data_loss_per_channel


def _validate(
    loader,
    model,
    stats,
    device,
    dt,
    lambda_phys,
    lambda_rollout,
    rollout_steps,
    use_amp=False,
    output_weights=None,
    velocity_target="tendency",
):
    """Evaluate the model on a validation loader.

    Data loss, physics loss and rollout loss over all batches, the total
    loss with the training weights, and the unweighted data loss per
    output. No noise is added and no gradients are computed.

    Args:
        loader: Validation DataLoader.
        model: Model to evaluate (set to eval mode here).
        stats: Statistics dictionary from stats_to_device.
        device: Compute device.
        dt: Time step.
        lambda_phys: Loss weights of the total loss.
        lambda_rollout: Loss weights of the total loss.
        rollout_steps: Number of rollout steps (>= 1).
        use_amp: Enable bf16 autocast.
        output_weights: Weights of u, v and h (None: equal weights).
        velocity_target: "tendency" or "state".

    Returns:
        (data loss, physics loss, rollout loss, total loss, data loss
        per output channel).

    Used by: train.
    """
    if lambda_phys < 0 or lambda_rollout < 0:
        raise ValueError("Loss weights must be non negative")

    if dt <= 0:
        raise ValueError("delta_t must be positive")

    if rollout_steps < 1:
        raise ValueError("rollout_steps must be at least 1")

    if output_weights is None:
        output_weights = torch.ones(3, device=device)

    accumulator = LossAccumulator()
    model.eval()

    with torch.no_grad():
        for data in loader:
            data = data.to(device)

            if getattr(data, "future_states", None) is None:
                raise ValueError("Validation data does not contain future_states")

            if getattr(data, "future_forcings", None) is None:
                raise ValueError("Validation data does not contain future_forcings")

            terms = _loss_terms(
                model,
                data,
                stats,
                dt,
                velocity_target,
                output_weights,
                compute_physics=True,
                rollout_steps=rollout_steps,
                use_amp=use_amp,
            )

            accumulator.add(
                terms["se_data"],
                output_weights,
                terms["physics_sq"],
                terms["se_rollout"],
            )

    return accumulator.losses(lambda_phys, lambda_rollout)


def _train(
    train_dataset,
    validation_dataset,
    device,
    stats_list,
    args,
    results_dir,
    test_dataset=None,
):
    """Train the model selected by `args` (see the description above).

    The best model according to the validation total loss is saved to
    args.checkpoint_dir as <name>.pt together with <name>_metadata.nc;
    the loss histories are written to
    results_dir/training_results/<name>_training_results.npz.

    Args:
        train_dataset: TrajectoryWindowDataset of the training split.
        validation_dataset: TrajectoryWindowDataset of the validation
            split.
        device: Compute device.
        stats_list: Normalization statistics from
            compute_training_stats.
        args: Settings.
        results_dir: Directory of the training results.
        test_dataset: Test split; only described in the metadata file.

    Returns:
        (validation total losses, training total losses, best model,
        best validation total loss, validation DataLoader).

    Used by: section 5.
    """
    # Checkpoint files: args.model_name, or the automatic name
    model_name = _checkpoint_name(args)
    checkpoint_dir = Path(args.checkpoint_dir)
    model_path = checkpoint_dir / f"{model_name}.pt"
    metadata_path = _model_metadata_path(checkpoint_dir, model_path.name)

    if model_path.exists():
        print(
            f"Note: {model_name}.pt already exists and will be overwritten by this run."
        )

    # Description of the datasets and input channels for the metadata
    # file
    dataset_description = {
        "train": _describe_dataset(train_dataset),
        "validation": _describe_dataset(validation_dataset),
        "test": _describe_dataset(test_dataset),
    }
    feature_names = _input_feature_names(train_dataset)

    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=args.shuffle
    )
    validation_loader = DataLoader(
        validation_dataset, batch_size=args.batch_size, shuffle=False
    )

    stats = _stats_to_device(stats_list, device)

    # Model dimensions from the first training sample
    sample = train_dataset[0]
    num_node_features = sample.x.shape[-1]
    num_edge_features = sample.edge_attr.shape[1]
    num_output_features = sample.y.shape[1]

    model = _choose_model(
        num_node_features, num_edge_features, num_output_features, args, device
    )
    scheduler, opt = _build_optimizer(args, model.parameters())

    use_amp = bool(getattr(args, "mixed_precision", False)) and str(device).startswith(
        "cuda"
    )
    dt = args.dt
    velocity_target = _velocity_target_mode(args)
    sigma_noise = getattr(args, "sigma_noise", 0.0)
    grad_clip_norm = getattr(args, "grad_clip_norm", 0.0)

    # Noise scale: typical one-step change of u, v and h
    noise_scale = stats["std_y"] * dt

    if velocity_target == "state":
        noise_scale = torch.cat(
            [_velocity_step_std(train_dataset, dt).to(device), stats["std_y"][2:3] * dt]
        )
        print(
            f"velocity_target = state: the model predicts u, v at t+1 and dh/dt "
            f"(noise scale of u, v: {noise_scale[0]:.3g}, {noise_scale[1]:.3g} m/yr per step)"
        )

    history = {
        name: []
        for name in (
            "train_data_losses",
            "train_physics_losses",
            "train_rollout_losses",
            "train_total_losses",
            "train_data_losses_per_channel",
            "val_data_losses",
            "val_physics_losses",
            "val_rollout_losses",
            "val_total_losses",
            "val_data_losses_per_channel",
            "learning_rates",
        )
    }

    # Physics loss of the true targets (constant, printed once)
    physics_floor_train = _physics_loss_floor(train_loader, device, stats["std_y"])
    physics_floor_val = _physics_loss_floor(validation_loader, device, stats["std_y"])

    print(
        f"Physics loss floor (true dh/dt): train={physics_floor_train:.4f}, val={physics_floor_val:.4f}"
    )

    output_weights = _normalized_output_weights(args, device)

    best_validation_loss = np.inf
    best_model = None
    best_epoch = None

    max_time_s = getattr(args, "max_train_time", None)
    start_time = time.monotonic()

    def training_summary(epoch):
        """Training information stored in the metadata file."""

        def last(name):
            return float(history[name][-1]) if history[name] else None

        return {
            "best_epoch": best_epoch,
            "best_validation_total_loss": float(best_validation_loss),
            "epochs_completed": int(epoch) + 1,
            "training_time_s": round(time.monotonic() - start_time, 1),
            "device": str(device),
            "torch_version": torch.__version__,
            "n_trainable_parameters": int(
                sum(p.numel() for p in model.parameters() if p.requires_grad)
            ),
            "physics_floor_train": float(physics_floor_train),
            "physics_floor_val": float(physics_floor_val),
            "last_epoch": {
                "train_data_loss": last("train_data_losses"),
                "val_data_loss": last("val_data_losses"),
                "val_physics_loss": last("val_physics_losses"),
                "val_rollout_loss": last("val_rollout_losses"),
                "val_data_loss_per_output": (
                    [float(v) for v in history["val_data_losses_per_channel"][-1]]
                    if history["val_data_losses_per_channel"]
                    else None
                ),
            },
        }

    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    # Duration of the previous epoch, to decide whether another epoch
    # fits in the time limit
    last_epoch_duration_s = 0.0

    for epoch in range(args.epochs):
        # Stop before an epoch that would exceed the time limit
        if max_time_s is not None and epoch > 0:
            elapsed_s = time.monotonic() - start_time

            if elapsed_s + last_epoch_duration_s > max_time_s:
                print(
                    f"Stopping before epoch {epoch}: another epoch (~{last_epoch_duration_s:.0f}s) "
                    f"would exceed the time limit of {max_time_s:.1f}s."
                )
                break

        epoch_start_time = time.monotonic()

        # New random start times for this epoch (start_time_stride > 1)
        if hasattr(train_dataset, "resample_start_times"):
            train_dataset.resample_start_times(epoch)

        accumulator = LossAccumulator()
        model.train()

        print(f"Training batches for epoch {epoch}:")
        tqdm_train_loader = tqdm(
            total=len(train_loader),
            desc=f"Epoch {epoch} train",
            unit="batch",
            leave=False,
        )
        for batch in train_loader:
            tqdm_train_loader.update()
            batch = batch.to(device)

            # Training noise on the current state (training only)
            if sigma_noise > 0:
                _add_training_noise(
                    batch, sigma_noise, noise_scale, dt, velocity_target
                )

            opt.zero_grad()

            terms = _loss_terms(
                model,
                batch,
                stats,
                dt,
                velocity_target,
                output_weights,
                compute_physics=args.lambda_phys > 0,
                rollout_steps=args.rollout_steps if args.lambda_rollout > 0 else 0,
                use_amp=use_amp,
            )

            # Composite batch loss
            batch_loss = terms["data_loss"]

            if terms["physics_loss"] is not None:
                batch_loss = batch_loss + args.lambda_phys * terms["physics_loss"]

            if terms["rollout_loss"] is not None:
                batch_loss = batch_loss + args.lambda_rollout * terms["rollout_loss"]

            batch_loss.backward()

            # Limit the norm of all gradients together, so that single
            # batches with large (noisy) errors cannot move the weights
            # far
            if grad_clip_norm and grad_clip_norm > 0:
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), max_norm=grad_clip_norm
                )

            opt.step()

            accumulator.add(
                terms["se_data"].detach(),
                output_weights,
                None if terms["physics_sq"] is None else terms["physics_sq"].detach(),
                None if terms["se_rollout"] is None else terms["se_rollout"].detach(),
            )
        tqdm_train_loader.close()

        if accumulator.data_count == 0:
            break

        train_losses = accumulator.losses(args.lambda_phys, args.lambda_rollout)

        # Validation after every epoch
        model.eval()
        val_losses = _validate(
            loader=validation_loader,
            model=model,
            stats=stats,
            device=device,
            dt=dt,
            lambda_phys=args.lambda_phys,
            lambda_rollout=args.lambda_rollout,
            rollout_steps=args.rollout_steps,
            use_amp=use_amp,
            output_weights=output_weights,
            velocity_target=velocity_target,
        )

        for prefix, losses in (("train", train_losses), ("val", val_losses)):
            data_loss, physics_loss, rollout_loss, total_loss, data_loss_per_channel = (
                losses
            )
            history[f"{prefix}_data_losses"].append(data_loss)
            history[f"{prefix}_physics_losses"].append(physics_loss)
            history[f"{prefix}_rollout_losses"].append(rollout_loss)
            history[f"{prefix}_total_losses"].append(total_loss)
            history[f"{prefix}_data_losses_per_channel"].append(data_loss_per_channel)

        val_total_loss = val_losses[3]

        # Save the best model according to the validation total loss
        is_new_best = val_total_loss < best_validation_loss

        if is_new_best:
            best_validation_loss = val_total_loss
            best_model = copy.deepcopy(model)
            best_epoch = epoch

            torch.save(best_model.state_dict(), model_path)

            _save_model_metadata(
                metadata_path,
                args,
                stats_list,
                feature_names=feature_names,
                datasets=dataset_description,
                training=training_summary(epoch),
            )

        history["learning_rates"].append(opt.param_groups[0]["lr"])

        # Epoch summary
        (train_data, train_physics, train_rollout, train_total, train_per_channel) = (
            train_losses
        )
        (val_data, val_physics, val_rollout, val_total, val_per_channel) = val_losses

        print(
            f"\nEpoch {epoch} | lr {opt.param_groups[0]['lr']:.1e} | "
            f"val total {val_total:.4f}{' (new best)' if is_new_best else ''}\n"
            f"  {'':16s}{'data':>9s}{'physics':>9s}{'rollout':>9s}{'total':>9s}\n"
            f"  {'train':16s}{train_data:9.4f}{train_physics:9.4f}{train_rollout:9.4f}{train_total:9.4f}\n"
            f"  {'val':16s}{val_data:9.4f}{val_physics:9.4f}{val_rollout:9.4f}{val_total:9.4f}\n"
            f"  {'data per output':16s}{'du/dt':>9s}{'dv/dt':>9s}{'dh/dt':>9s}\n"
            f"  {'train':16s}" + "".join(f"{v:9.4f}" for v in train_per_channel) + "\n"
            f"  {'val':16s}" + "".join(f"{v:9.4f}" for v in val_per_channel)
        )

        # The plateau scheduler follows the validation total loss
        if scheduler is not None:
            if args.opt_scheduler == "plateau":
                scheduler.step(val_total_loss)
            else:
                scheduler.step()

        last_epoch_duration_s = time.monotonic() - epoch_start_time

    # Final training information (last completed epoch)
    if best_epoch is not None:
        _save_model_metadata(
            metadata_path,
            args,
            stats_list,
            feature_names=feature_names,
            datasets=dataset_description,
            training=training_summary(len(history["train_total_losses"]) - 1),
        )

    # Loss histories
    output_dir = Path(results_dir) / "training_results"
    output_dir.mkdir(parents=True, exist_ok=True)

    np.savez(
        output_dir / f"{model_name}_training_results.npz",
        **{
            name: np.asarray(history[name], dtype=float)
            for name in (
                "train_data_losses",
                "train_physics_losses",
                "train_rollout_losses",
                "train_total_losses",
                "val_data_losses",
                "val_physics_losses",
                "val_rollout_losses",
                "val_total_losses",
                "learning_rates",
                "train_data_losses_per_channel",
                "val_data_losses_per_channel",
            )
        },
        mse=np.asarray(history["train_total_losses"], dtype=float),
        best_validation_loss=float(best_validation_loss),
        best_epoch=-1 if best_epoch is None else int(best_epoch) + 1,
        physics_floor_train=float(physics_floor_train),
        physics_floor_val=float(physics_floor_val),
    )

    return (
        history["val_total_losses"],
        history["train_total_losses"],
        best_model,
        best_validation_loss,
        validation_loader,
    )


def run_training(args, device, train_dataset, val_dataset, test_dataset, stats_list):
    """## 5. Training.

    Trains the configured model (section 3.11) in training mode and
    prints a summary per epoch. The best checkpoint is written to
    `MODEL_DIR/<model_name>.pt` with its metadata file, and the loss
    histories to
    `TRAINING_RESULTS_DIR/training_results/<model_name>_training_results.npz`.
    In test mode this cell does nothing.
    """
    if RUN_MODE == "train":
        _, train_losses, _, best_val_loss, _ = _train(
            train_dataset=train_dataset,
            validation_dataset=val_dataset,
            device=device,
            stats_list=stats_list,
            args=args,
            results_dir=TRAINING_RESULTS_DIR,
            test_dataset=test_dataset,
        )

        print(f"Best validation total loss: {best_val_loss:.6g}")
        print(f"Minimum training total loss: {min(train_losses):.6g}")
        print(
            f"Checkpoint: {Path(args.checkpoint_dir) / (_checkpoint_name(args) + '.pt')}"
        )
    else:
        print("RUN_MODE is 'test': training is skipped.")
