r"""### 3.4 Basal-melt input.

Channel 6 of the stored fields holds the **melt forcing** of the step t
t+1: the quantity that drives the basal melt, for example a tuning
parameter (`meltfac`) or an ocean forcing (`T_deep`), scaled linearly to
[0, 1]. Its name and scaling are file attributes (`melt_forcing_name`,
`melt_forcing_scaling_json`; the older names `melt_parameter_name` and
`melt_parameter_scaling_json` are also read, `melt_forcing_attribute`).
`args.melt_input` decides what the model receives in this channel:

| `melt_input` | Model input in channel 6 | Melt law |
|---|---|---|
| `"forcing"` | the scaled melt forcing as stored | learned implicitly
by the model; works for every parameterization |
| `"field"` | the basal-melt field [m/yr], computed from the current
geometry and the melt forcing of the step | must be implemented (below)
|

The older name `"parameter"` is accepted for `"forcing"`
(`melt_input_mode`).

Implemented melt laws (`sequence_melt_law`), which reproduce the melt
stored by Kori-ULB to float32 rounding:

- **Quadratic local melt with T_deep forcing** (`SubShelfMelt.m`,
meltfunc 2): parameterization `quadratic`, melt forcing `T_deep`, fixed
`gammaT` (file attribute):
  $m = \gamma_T \left(\frac{\rho_w c_p}{\rho_i L}\right)^2
  \max(T - T_f, 0)^2$. The ocean temperature $T$ and salinity $S$ at the
   ice base vary linearly with depth, from the surface values to
   `T_deep` and $S_0 + \Delta S$ at `profile_depth`, and are constant
   below. The profile constants are read from the file attribute
   `ocean_profile_json`; missing entries take the values of the Kori-ULB
   T_deep experiments (`DEFAULT_OCEAN_PROFILE`: $T_0$ = -1.9 °C, $S_0$ =
   33.8 psu, $\Delta S$ = 0.9 psu, `profile_depth` = 720 m).
- **MISMIP+** (`SubShelfMelt.m`, meltfunc 10): parameterization
`mismip`, melt forcing `meltfac`:
  $m = 0.2 \tanh\left(\frac{z_b - b}{75}\right)
\max(-100 - z_b, 0)\,\mathrm{meltfac}$, with ice base $z_b$ and bed $b$.

Other parameterizations (for example linear local melt, PICO or plume
models) are not implemented; they are used with `melt_input =
"forcing"`, and the physics loss then uses the melt stored in the file.

The melt is zero on grounded ice (HAF ≥ 0). Because the melt field
depends on the geometry, it is recomputed whenever the thickness
changes: after the training noise and in every rollout step
(`update_melt_input`). The per-node attributes `data.melt_input_code`
(`MELT_LAW_CODES`), `data.melt_bounds`, `data.melt_gamma_t` and
`data.melt_ocean_profile` carry what is needed for this.
"""

import json
import torch
from icemesh.nb_constants import BED_IDX
from icemesh.nb_constants import DEFAULT_OCEAN_PROFILE
from icemesh.nb_constants import H_IDX
from icemesh.nb_constants import HAF_IDX
from icemesh.nb_constants import MELT_IDX
from icemesh.nb_constants import MELT_INPUT_ALIASES
from icemesh.nb_constants import MELT_INPUT_CODES
from icemesh.nb_constants import MELT_LAW_CODES
from icemesh.nb_constants import RHO_ICE
from icemesh.nb_constants import RHO_OCEAN
from icemesh.nb_constants import SEA_LEVEL


def _read_json_attribute(attributes, key, default):
    """Decode a JSON-valued NetCDF global attribute.

    Args:
        attributes: Global attributes of a NetCDF file (dict-like).
        key: Name of the attribute.
        default: Value returned when the attribute is absent or empty.

    Returns:
        The decoded Python object, or `default`.

    Used by: ocean_profile_from_attributes.
    """
    raw_value = attributes.get(key)

    if raw_value is None or raw_value == "":
        return default

    try:
        # NetCDF attributes are stored as text, so the JSON text is
        # decoded here
        return json.loads(str(raw_value))
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"NetCDF attribute '{key}' does not contain valid JSON"
        ) from exc


def _melt_input_mode(value):
    """Return the canonical melt input mode.

    Return the canonical melt input mode ("forcing" or "field") of a
    setting value. None means "forcing"; the older name "parameter" is
    accepted.

    Used by: prepare_args, set_sequence_melt_input.
    """
    mode = MELT_INPUT_ALIASES.get(value or "forcing", value or "forcing")

    if mode not in MELT_INPUT_CODES:
        raise ValueError(
            f"melt_input must be one of {list(MELT_INPUT_CODES)}, received {value!r}"
        )

    return mode


def _melt_forcing_attribute(attrs, key):
    """Return the global attribute melt_forcing_<key>.

    Return the global attribute melt_forcing_<key> of a trajectory file
    (key: "name" or "scaling_json"), or the older name
    melt_parameter_<key>; None when neither is present.

    Used by: trajectory_format_problems, load_trajectory_sequence,
    sequence_melt_law.
    """
    for prefix in ("melt_forcing_", "melt_parameter_"):
        value = attrs.get(prefix + key)

        if value is not None and value != "":
            return value

    return None


def _ocean_profile_from_attributes(attrs):
    """Return the ocean-profile constants of the quadratic T_deep law.

    Return the ocean-profile constants of the quadratic T_deep law as a
    tensor [4] in the key order of DEFAULT_OCEAN_PROFILE: the values in
    the file attribute ocean_profile_json where given, otherwise the
    defaults.

    Used by: load_trajectory_sequence.
    """
    profile = dict(DEFAULT_OCEAN_PROFILE)
    profile.update(_read_json_attribute(attrs, "ocean_profile_json", None) or {})

    return torch.tensor(
        [float(profile[key]) for key in DEFAULT_OCEAN_PROFILE], dtype=torch.float32
    )


def _mismip_melt(
    h, bed, haf, melt_factor, sea_level=SEA_LEVEL, rho_ice=RHO_ICE, rho_ocean=RHO_OCEAN
):
    """Compute the MISMIP+ basal melt [m/yr].

    Compute the MISMIP+ basal melt [m/yr] as in Kori-ULB
    (SubShelfMelt.m, meltfunc 10):
        melt = 0.2 tanh((HB - B) / 75) max(-100 - HB, 0) * meltfac

    with HB the ice base, B the bed and HB - B the water column under
    the shelf. Zero on grounded ice (HAF >= 0). The constants are those
    of the MISMIP+ protocol.

    Used by: melt_input_values, step_basal_melt.
    """
    floating = haf < 0
    base = torch.where(floating, sea_level - h * rho_ice / rho_ocean, bed)
    melt = (
        0.2
        * torch.tanh((base - bed) / 75.0)
        * torch.clamp(-100.0 - base, min=0.0)
        * melt_factor
    )

    return torch.where(floating, melt, torch.zeros_like(melt))


def _quadratic_tdeep_melt(
    h,
    bed,
    haf,
    t_deep,
    gamma_t,
    ocean_profile=None,
    sea_level=SEA_LEVEL,
    rho_ice=RHO_ICE,
    rho_ocean=RHO_OCEAN,
):
    """Compute the quadratic local basal melt.

    Compute the quadratic local basal melt [m/yr] as in Kori-ULB
    (SubShelfMelt.m, meltfunc 2) with an ocean profile that is linear
    in depth down to profile_depth D (KoriULB_tdeep_seeds.m):
        T(z) = T0 + (T_deep - T0) min(-z, D) / D
        S(z) = S0 + dS min(-z, D) / D
        Tf   = lambda1 S + lambda2 + lambda3 HB
        melt = gammaT (rho_w cp / (rho_i L))^2 max(T - Tf, 0)^2

    with T and S taken at the ice base HB, and T0, S0, dS, D the entries
    of the ocean profile. Zero on grounded ice (HAF >= 0).

    Args:
        h: Thickness [N].
        bed: bedrock [N].
        haf: height above flotation [N].
        sea_level: sea level [m]
        rho_ice: ice density [kg/m3]
        rho_ocean: ocean water density [kg/m3]
        t_deep: Deep ocean temperature of the step [N] (degC).
        gamma_t: Heat-exchange velocity [N] or scalar (m/s).
        ocean_profile: Profile constants [4] or [N, 4] in the key order
        of DEFAULT_OCEAN_PROFILE, or None for the defaults.

    Used by: melt_input_values, step_basal_melt.
    """
    floating = haf < 0
    base = torch.where(floating, sea_level - h * rho_ice / rho_ocean, bed)

    if ocean_profile is None:
        ocean_profile = torch.tensor(
            list(DEFAULT_OCEAN_PROFILE.values()), dtype=torch.float32
        )

    profile = ocean_profile.to(device=base.device, dtype=base.dtype)
    surface_temperature, surface_salinity, salinity_increase, profile_depth = (
        profile.unbind(dim=-1)
    )

    # Fraction of the profile depth at the ice base, 0 at sea level and
    # 1 below profile_depth
    depth_fraction = (
        -torch.minimum(torch.maximum(base, -profile_depth), torch.zeros_like(base))
        / profile_depth
    )

    temperature = surface_temperature + (t_deep - surface_temperature) * depth_fraction
    salinity = surface_salinity + salinity_increase * depth_fraction
    freezing_point = -5.73e-2 * salinity + 8.32e-2 + 7.61e-4 * base
    thermal_forcing = torch.clamp(temperature - freezing_point, min=0.0)

    latent_melt = rho_ocean * 3974.0 / (rho_ice * 3.35e5)
    melt = gamma_t * latent_melt**2 * thermal_forcing**2 * 31556926.0

    return torch.where(floating, melt, torch.zeros_like(melt))


def _melt_input_values(
    h,
    bed,
    haf,
    scaled_forcing,
    melt_bounds,
    melt_input_code,
    gamma_t=None,
    ocean_profile=None,
):
    """Compute the values of the melt input channel [N].

    For one snapshot.

    Args:
        h: Thickness [N].
        bed: bedrock [N].
        haf: height above flotation [N].
        scaled_forcing: Scaled melt forcing of the step, in [0, 1] [N].
        melt_bounds: [N, 2] bounds that map the scaled forcing linearly
        to the forcing itself (for example T_deep or meltfac).
        melt_input_code: [N] input per node (MELT_LAW_CODES).
        gamma_t: [N] gammaT of the quadratic T_deep law, or None.
        ocean_profile: [N, 4] ocean profile of the quadratic T_deep law,
        or None for DEFAULT_OCEAN_PROFILE.

    Returns:
        The scaled forcing, or the melt field of the law that
        melt_input_code selects.

    Used by: update_melt_input, build_window.
    """
    forcing = melt_bounds[:, 0] + scaled_forcing * (
        melt_bounds[:, 1] - melt_bounds[:, 0]
    )

    if gamma_t is None:
        gamma_t = torch.zeros_like(h)

    values = torch.where(
        melt_input_code == MELT_LAW_CODES["mismip"],
        _mismip_melt(h, bed, haf, forcing),
        scaled_forcing,
    )

    return torch.where(
        melt_input_code == MELT_LAW_CODES["quadratic_tdeep"],
        _quadratic_tdeep_melt(h, bed, haf, forcing, gamma_t, ocean_profile),
        values,
    )


def _update_melt_input(snapshot, data, scaled_forcing):
    """Set the melt input channel of a snapshot [N, F] in place.

    After its thickness and HAF have been updated (training noise,
    rollout step).

    Args:
        snapshot: Node features of one time step [N, F]; modified in
        place.
        data: Sample that carries melt_input_code, melt_bounds,
        melt_gamma_t and melt_ocean_profile (see build_window).
        scaled_forcing: Scaled melt forcing of the step [N].

    Returns:
        The modified snapshot.

    Used by: add_training_noise, next_input_snapshot.
    """
    snapshot[:, MELT_IDX] = _melt_input_values(
        snapshot[:, H_IDX],
        snapshot[:, BED_IDX],
        snapshot[:, HAF_IDX],
        scaled_forcing,
        data.melt_bounds,
        data.melt_input_code,
        getattr(data, "melt_gamma_t", None),
        getattr(data, "melt_ocean_profile", None),
    )

    return snapshot
