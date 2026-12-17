r"""### 3.6 Prediction targets, state updates and rollout.

**Prediction target** (`args.velocity_target`). The target `y` always
has three channels; channel 2 is always `dh/dt`.

| `velocity_target` | `y` | Next state |
|---|---|---|
| `"tendency"` (default) | `[du/dt, dv/dt, dh/dt]` | `x(t) + dt · y` 
(forward Euler) |
| `"state"` | `[u(t+1), v(t+1), dh/dt]` | velocities taken from `y`, 
`h(t) + dt · dh/dt` |

With `"state"` the velocity is treated as a diagnostic of the geometry,
as in Kori-ULB, while the thickness is still integrated in time.

**Next input snapshot.** After a predicted step, the input of the next
step is built from the last snapshot (`next_input_snapshot`):

1. `u`, `v` and `h` are replaced by the predicted next state.
2. The prescribed SMB and melt forcing of the next step are inserted
   from `future_forcings`.
3. The surface elevation and the height above flotation are recomputed
   from the predicted thickness (Kori-ULB): $s = \max\left(b + h,\
   z_{sl} + h\,(1 - \rho_i/\rho_w)\right)$ and $\mathrm{HAF} = b -
   z_{sl} + h\,\rho_i/\rho_w$.
4. The melt input is recomputed (section 3.4).
5. Bedrock and the categorical encodings stay unchanged.

**Training noise** (`add_training_noise`, MeshGraphNet training noise
after Pfaff et al., 2021). During a rollout the model receives its own
predictions, which contain small errors. During training only, Gaussian
noise is added to the current `u`, `v` and `h`, and the target is
corrected by `-noise / dt`, so that the model learns to steer back to
the true next state. The noise is scaled per channel to a typical
one-step change (`sigma_noise · std(y) · dt`) instead of the spread of
the state itself: the thickness changes by about 0.02 m per year, while
its spread is hundreds of metres. With `velocity_target = "state"` the
velocity noise is scaled by the typical one-step change of `u` and `v`
(`velocity_step_std`), and the velocity targets are not corrected
because `u(t+1)` and `v(t+1)` do not depend on the input noise. Surface
elevation, HAF and the melt input follow the noisy thickness.

**Rollout errors** (`rollout_squared_errors`). The model is applied
autoregressively for several steps. The state error at every step is
divided by the size of one target unit (`state_error_scale`, for
tendencies `std(y) · dt`), so the rollout loss has the same units as the
data loss: at the first step it equals the data loss, at later steps it
measures the accumulated error in typical one-step changes.
"""

import copy
import numpy as np
import torch
from icemesh.nb_basal_melt import _update_melt_input
from icemesh.nb_constants import BED_IDX
from icemesh.nb_constants import H_IDX
from icemesh.nb_constants import HAF_IDX
from icemesh.nb_constants import MELT_IDX
from icemesh.nb_constants import RHO_ICE
from icemesh.nb_constants import RHO_OCEAN
from icemesh.nb_constants import SEA_LEVEL
from icemesh.nb_constants import SMB_IDX
from icemesh.nb_constants import SURFACE_IDX
from icemesh.nb_constants import U_IDX
from icemesh.nb_constants import V_IDX
from icemesh.nb_normalization import _unnormalize

VELOCITY_TARGETS = ("tendency", "state")


def _velocity_target_mode(args):
    """Return the velocity target of a model.

    Return the velocity target of a model: "tendency" (default, also for
    older checkpoints without the setting) or "state".

    Used by: prepare_args, train, load_split, load_trajectory_for_model,
    evaluate_single_step_trajectory, evaluate_rollout_trajectory.
    """
    mode = (
        getattr(args, "velocity_target", "tendency") if args is not None else "tendency"
    )
    mode = mode or "tendency"

    if mode not in VELOCITY_TARGETS:
        raise ValueError(
            f"velocity_target must be one of {VELOCITY_TARGETS}, received {mode!r}"
        )

    return mode


def _next_state_from_prediction(current_state, prediction_y, dt, mode):
    """Compute the next state from the current state and the prediction.

    Compute the next [u, v, h] from the current state and the predicted
    y, both in physical units (see the table above).

    Used by: loss_terms, rollout_squared_errors,
    evaluate_single_step_trajectory, evaluate_rollout_trajectory.
    """
    if mode == "state":
        return torch.cat(
            [
                prediction_y[..., :2],
                current_state[..., 2:3] + dt * prediction_y[..., 2:3],
            ],
            dim=-1,
        )

    return current_state + dt * prediction_y


def _state_error_scale(std_vec_y, dt, mode):
    """Return the scale of state errors.

    Return the scale of state errors in the rollout loss, the size of
    one target unit per channel:
    - tendency: std(y) * dt (a typical one-step change) for u, v and h;
    - state: std(u), std(v) for the velocities and std(dh/dt) * dt for
      h.

    Used by: rollout_squared_errors.
    """
    if mode == "state":
        return torch.cat([std_vec_y[:2], std_vec_y[2:3] * dt])

    return std_vec_y * dt


def _velocity_step_std(dataset, dt, max_samples=200):
    """Estimate the typical one-step change.

    Estimate the typical one-step change of u and v ([2], physical units
    per step) from up to `max_samples` evenly spaced samples. Used as
    the noise scale of u and v when y holds u and v themselves
    (velocity_target "state"), because std(y) is then the spread of the
    velocity, not of its change.

    Used by: train.
    """
    n = len(dataset)
    indices = np.linspace(0, n - 1, min(n, max_samples)).round().astype(int)
    changes = []

    for index in indices:
        sample = dataset[int(index)]
        changes.append(sample.future_states[:, 0, :2] - sample.x[:, -1, :2])

    return torch.cat(changes, dim=0).std(dim=0)


def _ice_surface(bed, h):
    """Compute the surface elevation.

    Compute the surface elevation from bedrock and thickness as in
    Kori-ULB: the maximum of the grounded surface b + h and the floating
    surface sea level + h (1 - rho_ice / rho_ocean).

    Used by: add_training_noise, next_input_snapshot,
    evaluate_rollout_trajectory.
    """
    return torch.maximum(bed + h, SEA_LEVEL + h * (1.0 - RHO_ICE / RHO_OCEAN))


def _height_above_flotation(bed, h):
    """Compute the height above flotation.

    Compute the height above flotation as in Kori-ULB (Floatation.m):
    HAF = b - sea level + h rho_ice / rho_ocean. Negative values mark
    floating ice.

    Used by: add_training_noise, next_input_snapshot,
    centreline_grounding_line, integrated_ice_quantities,
    evaluation_region_masks.
    """
    return bed - SEA_LEVEL + h * RHO_ICE / RHO_OCEAN


def _next_input_snapshot(last_snapshot, next_state, forcing, data):
    """Build the input snapshot of the next time step.

    Build the input snapshot of the next time step from the last input
    snapshot and a predicted next state (steps 1 to 5 in the description
    above).

    Args:
        last_snapshot: Node features of the current time step [N, F].
        next_state: Predicted [u, v, h] at the next time step [N, 3].
        forcing: Prescribed [SMB, scaled melt forcing] of the next step
            [N, 2].
        data: Sample with the melt-input attributes (see
            update_melt_input).

    Returns:
        New snapshot [N, F]; `last_snapshot` is not modified.

    Used by: rollout_squared_errors, evaluate_rollout_trajectory.
    """
    snapshot = last_snapshot.clone()

    # Predicted state
    snapshot[:, U_IDX] = next_state[:, 0]
    snapshot[:, V_IDX] = next_state[:, 1]
    snapshot[:, H_IDX] = next_state[:, 2]

    h = next_state[:, 2]
    bed = snapshot[:, BED_IDX]  # bedrock stays constant

    # Prescribed forcing of the next step
    snapshot[:, SMB_IDX] = forcing[:, 0]
    snapshot[:, MELT_IDX] = forcing[:, 1]

    # Geometry derived from the predicted thickness
    snapshot[:, SURFACE_IDX] = _ice_surface(bed, h)
    snapshot[:, HAF_IDX] = _height_above_flotation(bed, h)

    # Melt input from the melt forcing and, for melt_input "field", the
    # geometry
    _update_melt_input(snapshot, data, forcing[:, 1])

    return snapshot


def _add_training_noise(batch, sigma_noise, noise_scale, dt, velocity_target):
    """Add Gaussian noise to the current training batch.

    Add Gaussian noise to the current u, v and h of a training batch and
    correct the targets (see the description above). Modifies `batch` in
    place.

    Args:
        batch: Training batch on the compute device.
        sigma_noise: Noise standard deviation as a fraction of
            `noise_scale`.
        noise_scale: [3] typical one-step change of u, v and h in
            physical units.
        dt: Time step.
        velocity_target: "tendency" or "state".

    Returns:
        The modified batch.

    Used by: train.
    """
    # One noise value per node for u, v and h, in physical units
    noise = torch.randn_like(batch.y) * (sigma_noise * noise_scale)

    noisy_x = batch.x.clone()
    noisy_x[:, -1, U_IDX] += noise[:, 0]
    noisy_x[:, -1, V_IDX] += noise[:, 1]
    noisy_x[:, -1, H_IDX] += noise[:, 2]

    # Keep the derived features consistent with the noisy thickness
    noisy_h = noisy_x[:, -1, H_IDX]
    noisy_bed = noisy_x[:, -1, BED_IDX]

    noisy_x[:, -1, SURFACE_IDX] = _ice_surface(noisy_bed, noisy_h)
    noisy_x[:, -1, HAF_IDX] = _height_above_flotation(noisy_bed, noisy_h)

    # The computed melt field (melt_input "field") depends on the
    # geometry
    if getattr(batch, "melt_parameter", None) is not None:
        _update_melt_input(noisy_x[:, -1, :], batch, batch.melt_parameter)

    batch.x = noisy_x

    # Target that steers back to the true next state: y = (x_true(t+1) -
    # x_noisy(t)) / dt = y_true - noise / dt
    if velocity_target == "state":
        # u(t+1) and v(t+1) do not depend on the input noise
        batch.y[:, 2] = batch.y[:, 2] - noise[:, 2] / dt
    else:
        batch.y = batch.y - noise / dt

    return batch


def _predict(model, data, stats, use_amp=False):
    """Run the model on one sample or batch.

    Run the model on one sample or batch and return the normalized
    prediction in float32.

    With `use_amp`, the forward pass runs under bf16 autocast on CUDA:
    the matrix products run in 16 bit, while LayerNorm, losses and
    weight updates stay in 32 bit. bf16 needs no gradient scaling.

    Args:
        model: MeshGraphNet or CNN.
        data: Sample or batch on the model device.
        stats: Statistics dictionary from stats_to_device.
        use_amp: Enable bf16 autocast.

    Used by: loss_terms, rollout_squared_errors,
    evaluate_single_step_trajectory, evaluate_rollout_trajectory.
    """
    if not use_amp:
        return model(
            data, stats["mean_x"], stats["std_x"], stats["mean_edge"], stats["std_edge"]
        ).float()

    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        prediction = model(
            data, stats["mean_x"], stats["std_x"], stats["mean_edge"], stats["std_edge"]
        )

    return prediction.float()


def _rollout_squared_errors(
    model, data, stats, num_steps, dt, velocity_target, use_amp=False
):
    """Apply the model autoregressively.

    Apply the model autoregressively for up to `num_steps` steps,
    starting from the input history of `data`, and return the scaled
    squared state errors of every step.

    The number of steps is limited by the stored future states and
    forcings. Gradients flow through the whole rollout when autograd is
    enabled.

    Args:
        model: Model to evaluate.
        data: Sample or batch with future_states and future_forcings.
        stats: Statistics dictionary from stats_to_device.
        num_steps: Requested number of rollout steps.
        dt: Time step.
        velocity_target: "tendency" or "state".
        use_amp: Enable bf16 autocast.

    Returns:
        Squared errors [N, steps, 3], scaled by state_error_scale.

    Used by: loss_terms.
    """
    num_steps = min(
        int(num_steps),
        int(data.future_states.shape[1]),
        int(data.future_forcings.shape[1]),
    )

    if num_steps < 1:
        raise ValueError("At least one future rollout step is required")

    error_scale = _state_error_scale(stats["std_y"], dt, velocity_target)

    rollout_x = data.x.clone()
    squared_errors = []

    for step in range(num_steps):
        # Shallow copy, so that only x is replaced
        rollout_data = copy.copy(data)
        rollout_data.x = rollout_x

        # Predicted target in physical units and the resulting next
        # state
        prediction_y = _unnormalize(
            _predict(model, rollout_data, stats, use_amp),
            stats["mean_y"],
            stats["std_y"],
        )
        predicted_next_state = _next_state_from_prediction(
            rollout_x[:, -1, :3], prediction_y, dt, velocity_target
        )

        # Error against the true state at t+1, t+2, ...
        error = (predicted_next_state - data.future_states[:, step, :]) / error_scale
        squared_errors.append(error**2)

        # Shift the history and append the predicted snapshot
        next_snapshot = _next_input_snapshot(
            rollout_x[:, -1, :],
            predicted_next_state,
            data.future_forcings[:, step, :],
            data,
        )
        rollout_x = torch.cat([rollout_x[:, 1:, :], next_snapshot.unsqueeze(1)], dim=1)

    return torch.stack(squared_errors, dim=1)
