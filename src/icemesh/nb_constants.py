"""### 3.1.a Constants.

**Feature layout.** The first eight channels of a node feature vector
are the physical fields below, in this order. The same positions are
used in `data.x` and in the `fields` variable of the trajectory files.
The rollouts overwrite channels by position, so the order is fixed.
Categorical one-hot channels follow the physical fields (section 3.2).

| Index | Constant | Field | Unit |
|---|---|---|---|
| 0 | `U_IDX` | depth-averaged velocity in x | m/yr |
| 1 | `V_IDX` | depth-averaged velocity in y | m/yr |
| 2 | `H_IDX` | ice thickness | m |
| 3 | `BED_IDX` | bedrock elevation | m |
| 4 | `SURFACE_IDX` | surface elevation | m |
| 5 | `SMB_IDX` | surface mass balance of the step t → t+1 | m/yr |
| 6 | `MELT_IDX` | basal-melt input of the step t → t+1 (section 3.4) |
- or m/yr |
| 7 | `HAF_IDX` | height above flotation | m |

The physical constants are those of Kori-ULB (`par.rho`, `par.rhow`).
They are used to recompute the surface elevation and the height above
flotation from the thickness.
"""

# Channel positions of the physical fields in data.x and in the `fields`
# variable
U_IDX = 0  # depth-averaged velocity in x [m/yr]
V_IDX = 1  # depth-averaged velocity in y [m/yr]
H_IDX = 2  # ice thickness [m]
BED_IDX = 3  # bedrock elevation [m]
SURFACE_IDX = 4  # surface elevation [m]
SMB_IDX = 5  # surface mass balance of the step t -> t+1 [m/yr]
MELT_IDX = (
    6  # basal-melt input of the step t -> t+1 (scaled melt forcing or melt field)
)
HAF_IDX = 7  # height above flotation [m]

STATE_CHANNELS = [
    U_IDX,
    V_IDX,
    H_IDX,
]  # state advanced by the model (also the target channels)
FORCING_CHANNELS = [SMB_IDX, MELT_IDX]  # prescribed forcing, inserted during rollouts

#######################
# Kori-ULB constants. #
#######################

# Kori-ULB physical constants (par.rho, par.rhow) and sea level
RHO_ICE = 917.0  # ice density [kg/m3]
RHO_OCEAN = 1027.0  # ocean water density [kg/m3]
SEA_LEVEL = 0.0  # sea level [m]

#########################
# Basal melt constants. #
#########################

# Basal-melt input of the model (args.melt_input)
MELT_INPUT_CODES = {"forcing": 0, "field": 1}

# Older name of an input mode, still accepted in settings and
# checkpoints
MELT_INPUT_ALIASES = {"parameter": "forcing"}

# Input per node (data.melt_input_code): the melt forcing itself, or the
# field of one implemented melt law
MELT_LAW_CODES = {"forcing": 0, "mismip": 1, "quadratic_tdeep": 2}

# Ocean profile of the quadratic T_deep law: Kori-ULB values of
# KoriULB_tdeep_seeds.m. A file can override them with
# ocean_profile_json.
DEFAULT_OCEAN_PROFILE = {
    "surface_temperature": -1.9,  # ocean temperature at sea level [degC]
    "surface_salinity": 33.8,  # salinity at sea level [psu]
    "salinity_increase": 0.9,  # salinity increase from sea level to profile_depth [psu]
    "profile_depth": 720.0,  # depth below which T = T_deep and S is constant [m]
}
