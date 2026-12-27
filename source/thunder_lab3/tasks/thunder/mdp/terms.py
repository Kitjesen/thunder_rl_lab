"""Thunder rewards, restricted stair commands and command-aware terrain grading.

Ported from the frozen NEWPOSE mixed branch, using Lab 3 XYZW/ProxyArray APIs.
Newton contact terms explicitly use net normal forces; backend equivalence is not claimed.
"""
from dataclasses import dataclass, replace
import math
import torch
from isaaclab.envs import mdp as lab_mdp
from isaaclab.managers import SceneEntityCfg,ManagerTermBase
from isaaclab.utils import configclass
from isaaclab.utils.math import euler_xyz_from_quat,quat_apply_inverse,quat_from_euler_xyz,wrap_to_pi
from go2_rl_lab.utils.terrains import get_terrain_masks,get_assigned_terrain_masks
from go2_rl_lab.utils.terrains.terrain import get_terrain_position_lookup
from go2_rl_lab.tasks.mixed.mdp.events import reset_root_state_uniform as go2_reset_root_state_uniform
from ..config import (
    AIRBORNE_WHEEL_DESCENT_FLAT_SCALE,
    AIRBORNE_WHEEL_DESCENT_FLAT_THRESH_MPS,
    AIRBORNE_WHEEL_DESCENT_L1_SCALE,
    AIRBORNE_WHEEL_DESCENT_MAX_PENALTY,
    AIRBORNE_WHEEL_DESCENT_STAIRS_DOWN_SCALE,
    AIRBORNE_WHEEL_DESCENT_STAIRS_DOWN_THRESH_MPS,
    AIRBORNE_WHEEL_DESCENT_STAIRS_UP_SCALE,
    AIRBORNE_WHEEL_DESCENT_STAIR_TURN_SCALE,
    AIRBORNE_WHEEL_SPIN_MARGIN_MPS,
    AIRBORNE_WHEEL_SPIN_MAX_PENALTY,
    AIRBORNE_WHEEL_SPIN_STAIRS_UP_CAP_MPS,
    AIRBORNE_WHEEL_SPIN_YAW_LEVER_M,
    BASE_CONTACT_NON_PYRAMID_THRESHOLD_N,
    BASE_CONTACT_PYRAMID_THRESHOLD_N,
    BASE_CONTACT_UPRIGHT_MIN_GZ,
    DROP_RESET_HEIGHT_RANGE_M,
    DROP_RESET_PITCH_MAX_RAD,
    DROP_RESET_ROLL_MAX_RAD,
    DROP_RESET_VX_RANGE_MPS,
    DROP_RESET_VY_RANGE_MPS,
    FLAT_ARC_TURN_POSTURE_SCALE,
    FLAT_DIAG_ACTION_DEADBAND,
    FLAT_DIAG_ACTION_WEIGHT,
    FLAT_DIAG_BALANCE_MAX_PENALTY,
    FLAT_DIAG_FORCE_DEADBAND_N,
    FLAT_DIAG_FORCE_SCALE_N,
    FLAT_DIAG_MAX_CALF_RAD,
    FLAT_DIAG_MAX_CALF_WEIGHT,
    FLAT_DIAG_STAND_ANCHOR_DEADBAND_RAD,
    FLAT_DIAG_STAND_ANCHOR_LOAD_SLOPE,
    FLAT_DIAG_STAND_CALF_BOWL_WEIGHT,
    FLAT_DIAG_STAND_CREEP_VEL_WEIGHT,
    FLAT_DIAG_STAND_FORCE_KNEE,
    FLAT_DIAG_STAND_FORCE_SCALE,
    FLAT_DIAG_STAND_MAX_PENALTY,
    FLAT_DIAG_STAND_WHEEL_ACTION_WEIGHT,
    FLAT_ORIENTATION_STAND_LEVEL_SCALE,
    FLAT_STAND_ANCHOR_MAX_PENALTY,
    FLAT_STAND_ANCHOR_POS_EPS_M,
    FLAT_BRAKE_LOOKAHEAD_S,
    FLAT_BRAKE_POWER_CAP_W,
    FLAT_STAND_ANCHOR_POS_SCALE_M,
    FLAT_STAND_ANCHOR_SLOPE_POS_SCALE_M,
    FLAT_STAND_ANCHOR_SLOPE_SCALE,
    FLAT_STAND_ANCHOR_SLOPE_SHOVE_TILT_DEG,
    FLAT_STAND_ANCHOR_SETTLE_S,
    FLAT_STAND_ANCHOR_YAW_WEIGHT,
    FLAT_LATERAL_SMOOTHNESS_SCALE,
    FLAT_LEG_TORQUE_STRAIGHT_SCALE,
    FLAT_LEG_TORQUE_YAW_STD,
    FLAT_MOVE_HIP_FRONT_OUTWARD_SCALE,
    FLAT_OMNI_TOUCHDOWN_SCALE,
    FLAT_PURE_YAW_SMOOTHNESS_SCALE,
    FLAT_ROLLING_LOCK_MAX_VY_MPS,
    FLAT_ROLLING_LOCK_SHOVE_TILT_DEG,
    FLAT_STAND_WHEEL_AIR_SCALE,
    FLAT_STAND_WHEEL_AIR_VEL_STD,
    FLAT_STEADY_VEL_ERR_STD,
    FLAT_STRAIGHT_COURSE_SCALE,
    FLAT_VEL_STALL_MIN_VX_MPS,
    FLAT_VEL_STALL_MIN_VY_MPS,
    FLAT_VEL_STALL_VX_PROGRESS_RATIO,
    FLAT_VEL_STALL_VX_ULTRA_SCALE,
    FLAT_VEL_STALL_VX_WHEEL_BOOST_MARGIN_RAD_S,
    FLAT_VEL_STALL_VY_PROGRESS_RATIO,
    FLAT_WHEEL_TORQUE_FIGHT_YAW_STD,
    FLAT_WHEEL_TORQUE_STAND_FIGHT_SCALE,
    FLAT_WHEEL_TORQUE_STAND_MEAN_EPS_NM,
    FLAT_WHEEL_TORQUE_STAND_MEAN_HUBER_SCALE,
    FLAT_WHEEL_TORQUE_STAND_MEAN_SCALE,
    FRESH_ANG_VEL_XY_FLAT_ONLY_SCALE,
    FRESH_ANG_VEL_XY_FLAT_SCALE,
    FRESH_ANG_VEL_XY_STAIRS_DOWN_SCALE,
    FRESH_ANG_VEL_XY_STAIRS_UP_SCALE,
    FRESH_ANG_VEL_XY_STAIR_TURN_SCALE,
    FRESH_FLAT_ORIENTATION_DEADBAND_RAD,
    FRESH_FLAT_ORIENTATION_L1_SCALE,
    FRESH_HEIGHT_STAIR_YAW_UP_BONUS_M,
    FRESH_JOINT_NEG_POWER_SCALE,
    FRESH_LEG_JOINT_ACC_MAX_PENALTY,
    FRESH_SCREE_POSTURE_SCALE,
    FRESH_SCREE_SYMMETRY_SCALE,
    FRESH_STAIR_YAW_MAX_ROLL_DEG,
    FRESH_TOUCHDOWN_FLAT_SCALE,
    FRESH_TOUCHDOWN_STAIRS_UP_SCALE,
    FRESH_TOUCHDOWN_STAIR_TURN_SCALE,
    FRESH_TRACK_LIN_STD,
    FRESH_TRACK_LIN_WIDE_MIN_CMD_MPS,
    FRESH_TRACK_LIN_WIDE_STD,
    FRESH_TRACK_LIN_WIDE_WEIGHT,
    FRESH_TRACK_YAW_STD,
    FRESH_TRACK_YAW_WIDE_MIN_CMD_RAD_S,
    FRESH_TRACK_YAW_WIDE_STD,
    FRESH_TRACK_YAW_WIDE_WEIGHT,
    HIP_TORQUE_DEADBAND_MAX_PENALTY,
    HIP_TORQUE_DEADBAND_NM,
    HIP_TORQUE_FLAT_SCALE,
    HIP_TORQUE_NON_SMOOTH_DEADBAND_NM,
    HIP_TORQUE_NON_SMOOTH_SCALE,
    NOMINAL_ROBOT_TOTAL_MASS_KG,
    KNEE_COLLAPSE_LATERAL_MIN_CALF_RAD,
    KNEE_COLLAPSE_MAX_CALF_RAD,
    KNEE_COLLAPSE_MIN_CALF_RAD,
    KNEE_COLLAPSE_PURE_YAW_MIN_CALF_RAD,
    KNEE_COLLAPSE_SCREE_MIN_CALF_RAD,
    KNEE_COLLAPSE_SCREE_SCALE,
    LEG_ACTION_RATE_FLAT_SCALE,
    LEG_ACTION_RATE_MAX_PENALTY,
    LEG_ACTION_RATE_STAIRS_DOWN_SCALE,
    LEG_ACTION_RATE_STAIRS_UP_SCALE,
    LEG_ACTION_SMOOTHNESS_FLAT_SCALE,
    LEG_ACTION_SMOOTHNESS_MAX_PENALTY,
    LEG_ACTION_SMOOTHNESS_STAIRS_DOWN_SCALE,
    LEG_ACTION_SMOOTHNESS_STANCE_SCALE,
    LEG_ACTION_STAIRS_UP_SCALE,
    LEG_ACTION_STAIR_TURN_SCALE,
    LEG_JOINT_ACC_FLAT_SCALE,
    LEG_JOINT_ACC_STAIRS_DOWN_SCALE,
    LEG_JOINT_ACC_STAIRS_UP_SCALE,
    LEG_TORQUE_BARRIER_MAX_PENALTY,
    LEG_TORQUE_BARRIER_NM,
    LEG_TORQUE_BARRIER_SCALE_NM,
    LEG_TORQUE_RATE_FLAT_SCALE,
    LEG_TORQUE_RATE_MAX_PENALTY,
    LEG_TORQUE_RATE_STAIRS_DOWN_SCALE,
    LEG_TORQUE_RATE_STAIRS_UP_SCALE,
    LEG_TORQUE_RATE_STAIR_TURN_SCALE,
    LOCAL_FLAT_MAX_Z_SPAN_M,
    LOCAL_FLAT_SCAN_X_RANGE_M,
    LOCAL_FLAT_SCAN_Y_RANGE_M,
    OMNI_REF_TRACK_CONTACT_GRACE,
    OMNI_REF_TRACK_JOINT_STD_RAD,
    OMNI_REF_TRACK_LIFT_STD_M,
    OMNI_REF_TRACK_PLL_GAIN,
    OMNI_REF_TRACK_PLL_MAX_ERR,
    OMNI_TROT_LATERAL_SCALE,
    OMNI_TROT_LIFT_CAP_M,
    OMNI_TROT_MAX_DUTY,
    OMNI_TROT_MAX_FREQ_HZ,
    OMNI_TROT_MAX_LIFT_M,
    OMNI_TROT_MIN_DUTY,
    OMNI_TROT_MIN_FREQ_HZ,
    OMNI_TROT_MIN_LIFT_M,
    OMNI_TROT_MIN_VY_MPS,
    OMNI_TROT_OVER_FREQ_PENALTY,
    OMNI_TROT_PAIR_SYNC_MAX_S,
    OMNI_TROT_PERIOD_STD_FRAC,
    OMNI_TROT_PHASE_STD_FRAC,
    OMNI_VEL_HANDOFF_ACT_SCALE,
    PURE_YAW_AIR_TIME_HALF_WIDTH_S,
    compute_omni_gait_reference,
    PURE_YAW_MAX_LIN_CMD_MPS,
    PURE_YAW_MIN_CMD_RAD_S,
    PURE_YAW_SLOPE_SCALE,
    PURE_YAW_STAIR_MAX_LIFT_M,
    PURE_YAW_STAIR_MIN_WZ_RAD_S,
    PURE_YAW_STAIR_MOVING_SCALE,
    PURE_YAW_STAIR_SCALE,
    PURE_YAW_STAIR_TARGET_LIFT_M,
    PURE_YAW_TARGET_AIR_TIME_S,
    PURE_YAW_TARGET_LIFT_M,
    RAMP_AIR_PREFLEX_CALF_DELTA_RAD,
    RAMP_AIR_TILT_DEADBAND_DEG,
    RAMP_CREST_MAX_VZ_UP_MPS,
    RAMP_FLIGHT_CONTROL_MAX_PENALTY,
    RAMP_GAP_FRONT_PLUNGE_CALF_MARGIN_RAD,
    RAMP_GAP_FRONT_PLUNGE_WEIGHT,
    RAMP_LANDING_IMPACT_SCALE_N,
    RAMP_LANDING_IMPACT_THRESH_N,
    RAMP_LANDING_MIN_AIR_S,
    RAMP_LANDING_REBOUND_VZ_MPS,
    RAMP_LANDING_REGEN_BUS_THRESH_W,
    RAMP_LANDING_REGEN_JOINT_THRESH_W,
    RAMP_LANDING_REGEN_OVP_THRESH_W,
    RAMP_LANDING_REGEN_SCALE,
    RAMP_LANDING_STIFF_CALF_MAX_RAD,
    RAMP_LANDING_WINDOW_S,
    REGEN_BUS_POWER_SCALE_W,
    REGEN_BUS_POWER_THRESHOLD_W,
    REGEN_JOINT_POWER_SCALE_W,
    REGEN_JOINT_POWER_THRESHOLD_W,
    REGEN_OVP_BUS_SCALE_W,
    REGEN_OVP_BUS_THRESHOLD_W,
    REGEN_OVP_BUS_WEIGHT,
    REGEN_POWER_BARRIER_LINEAR_KNEE,
    REGEN_POWER_BARRIER_MAX_PENALTY,
    REGEN_STAIRS_DOWN_BUS_THRESHOLD_W,
    REGEN_STAIRS_DOWN_JOINT_THRESHOLD_W,
    REGEN_STAIRS_DOWN_TRANSIENT_SCALE,
    FLAT_ANTI_FLING_AXLE_DEADBAND_M,
    FLAT_ANTI_FLING_CALF_DEADBAND_RAD,
    FLAT_ANTI_FLING_CALF_LOAD_SLOPE,
    FLAT_ANTI_FLING_CALF_UP_DEADBAND_RAD,
    FLAT_ANTI_FLING_MAX_PENALTY,
    FLAT_ANTI_FLING_SCALE_RAD,
    FLAT_ANTI_FLING_SCISSOR_DEADBAND_M,
    FLAT_ANTI_FLING_SCISSOR_WEIGHT,
    FLAT_ANTI_FLING_SHEAR_DEADBAND_M,
    FLAT_ANTI_FLING_SHEAR_WEIGHT,
    FLAT_ANTI_FLING_THIGH_DEADBAND_RAD,
    FLAT_ANTI_FLING_WB_DEADBAND_M,
    FLAT_ANTI_FLING_WB_NOM_M,
    FLAT_ANTI_FLING_WB_SCALE_M,
    FLAT_ANTI_FLING_WB_WEIGHT,
    REGEN_STAIR_TURN_SCALE,
    SLOPE_STALL_MAX_TARGET_MPS,
    STAIR_STALL_LATERAL_MIN_VY_MPS,
    STAIR_STALL_LATERAL_TARGET_RATIO,
    STAIR_STALL_DOWN_MAX_TARGET_MPS,
    STAIR_STALL_MAX_TARGET_MPS,
    STAIR_STALL_UP_REVERSE_MAX_DEFICIT,
    SCREE_POSTURE_PITCH_COMP_FRONT,
    SCREE_POSTURE_PITCH_COMP_REAR,
    SCREE_STRAIGHT_COURSE_SCALE,
    STAIR_MISSTEP_AIR_TIME_SCALE_S,
    STAIR_MISSTEP_DOWN_PAIR_PENALTY,
    STAIR_MISSTEP_FRONT_PAIR_PENALTY,
    STAIR_MISSTEP_MAX_AIR_TIME_S,
    STAIR_MISSTEP_MAX_PENALTY,
    STAIRS_DOWN_ALT_MAX_AIR_S,
    STAIRS_DOWN_ALT_MAX_ROLL_DEG,
    STAIRS_DOWN_ALT_MIN_AIR_S,
    STAIRS_DOWN_ALT_MIN_DZ_M,
    STAIRS_DOWN_ALT_PAIR_AIR_COOLDOWN_STEPS,
    STAIRS_DOWN_ALT_TARGET_DZ_M,
    STAIR_NORMAL_REALIGN_PROB,
    STAIR_RISER_IMPACT_MAX_PENALTY,
    STAIR_RISER_IMPACT_SCALE_N,
    STAIR_RISER_IMPACT_THRESHOLD_N,
    STAIR_STALL_MIN_CMD_MPS,
    STAIR_STALL_RETREAT_MAX_DEFICIT,
    STAIR_STALL_SCREE_SCALE,
    STAIR_STALL_SLOPE_PROGRESS_RATIO,
    STAIR_STALL_SLOPE_UP_SCALE,
    STAIR_STALL_TARGET_PROGRESS_RATIO,
    STAIR_STANDSTILL_AIR_WHEEL_WEIGHT,
    STAIR_STANDSTILL_GRACE_S,
    STAIR_STANDSTILL_LEG_VEL_WEIGHT,
    STAIR_STANDSTILL_MAX_PENALTY,
    SLOPE_STANDSTILL_VEL_SCALE_MPS,
    STAIR_STANDSTILL_VEL_SCALE_MPS,
    STAIR_STRAIGHT_ALIGN_YAW_STD_RAD,
    STAIR_STRAIGHT_DOWN_ROLL_DEADBAND,
    STAIR_STRAIGHT_DOWN_ROLL_L1_WEIGHT,
    STAIR_STRAIGHT_DOWN_ROLL_WEIGHT,
    STAIR_STRAIGHT_DOWN_SCALE,
    STAIR_STRAIGHT_MAX_PENALTY,
    STAIR_STRAIGHT_ROLL_DEADBAND,
    STAIR_STRAIGHT_ROLL_L1_WEIGHT,
    STAIR_STRAIGHT_ROLL_WEIGHT,
    STAIR_STRAIGHT_VY_DEADBAND_MPS,
    STAIR_STRAIGHT_VY_L1_WEIGHT,
    STAIR_STRAIGHT_VY_WEIGHT,
    STAIR_STRAIGHT_WZ_DEADBAND_RAD_S,
    STAIR_STRAIGHT_WZ_WEIGHT,
    STAIR_STRAIGHT_YAW_DEADBAND_RAD,
    STAIR_STRAIGHT_YAW_L1_WEIGHT,
    STAIR_STRAIGHT_YAW_WEIGHT,
    STAIR_UPRIGHT_COS_FLOOR,
    STAIR_UPRIGHT_COS_STD,
    STAIR_UPRIGHT_DOWN_LEAD_MAX_LAG_M,
    STAIR_UPRIGHT_DOWN_LEAD_STD_M,
    STAIR_UPRIGHT_DOWN_MAX_LEAD_M,
    STAIR_UPRIGHT_DOWN_MIN_LEG_CALF_RAD,
    STAIR_UPRIGHT_DOWN_MIN_LEG_H_M,
    STAIR_UPRIGHT_DOWN_PITCH_STD_DEG,
    STAIR_UPRIGHT_DOWN_REAR_CALF_STD_RAD,
    STAIR_UPRIGHT_DOWN_REAR_H_STD_M,
    STAIR_UPRIGHT_DOWN_TARGET_FRONT_H_M,
    STAIR_UPRIGHT_DOWN_TARGET_PITCH_DEG,
    STAIR_UPRIGHT_DOWN_TARGET_REAR_CALF_RAD,
    STAIR_UPRIGHT_DOWN_TARGET_REAR_H_M,
    STAIR_UPRIGHT_LAG_SPAN_M,
    STAIR_UPRIGHT_LAG_STD_M,
    STAIR_UPRIGHT_PROGRESS_UP_SCALE,
    STAIR_UPRIGHT_ROLL_STD_DEG,
    STAIR_UPRIGHT_TARGET_DOWN_COS,
    STAIR_UPRIGHT_TARGET_LAG_M,
    STAIR_UPRIGHT_TARGET_ROLL_DEG,
    STAIR_UPRIGHT_UP_FRONT_H_STD_M,
    STAIR_POSTURE_DIRECT_DOWN_CALF_SCALE_RAD,
    STAIR_POSTURE_DIRECT_DOWN_LAG_SCALE_M,
    STAIR_POSTURE_DIRECT_DOWN_MIN_REAR_CALF_RAD,
    STAIR_POSTURE_DIRECT_DOWN_MIN_REAR_LAG_M,
    STAIR_POSTURE_DIRECT_DOWN_MIN_REAR_THIGH_RAD,
    STAIR_POSTURE_DIRECT_DOWN_THIGH_SCALE_RAD,
    STAIR_POSTURE_DIRECT_MAX_PENALTY,
    STAIR_POSTURE_DIRECT_UP_CALF_SCALE_RAD,
    STAIR_POSTURE_DIRECT_UP_MAX_REAR_CALF_RAD,
    STAIR_UPRIGHT_UP_MAX_REAR_CALF_RAD,
    STAIR_UPRIGHT_UP_REAR_CALF_STD_RAD,
    STAIR_UPRIGHT_UP_TARGET_FRONT_H_M,
    STAIR_WORLD_POSTURE_DOWN_COS_SCALE,
    STAIR_WORLD_POSTURE_LAG_SCALE_M,
    STAIR_WORLD_POSTURE_LEADING_MIN_DOWN_COS,
    STAIR_WORLD_POSTURE_MAX_PENALTY,
    STAIR_WORLD_POSTURE_MAX_TRAILING_LAG_M,
    STAIR_WORLD_POSTURE_TRAILING_MIN_DOWN_COS,
    STAIR_WORLD_POSTURE_UP_MIN_DOWN_COS,
    STAIRS_DOWN_EMERGENCY_PITCH_DEG,
    STAIRS_DOWN_ENDO_BRAKE_MAX_PENALTY,
    STAIRS_DOWN_ENDO_BRAKE_MIN_WHEEL_RAD_S,
    STAIRS_DOWN_ENDO_FLIP_TILT_DEG,
    STAIRS_DOWN_IMPACT_SCALE_N,
    STAIRS_DOWN_IMPACT_THRESHOLD_N,
    STAIRS_DOWN_LEG_VEL_SCALE_RAD_S,
    STAIRS_DOWN_MAX_LEG_VEL_RAD_S,
    STAIRS_DOWN_MAX_VZ_MPS,
    STAIRS_DOWN_SOFT_DESCENT_MAX_PENALTY,
    STEEP_SLOPE_MAX_FRONT_REACH_M,
    STEEP_SLOPE_MAX_REAR_REACH_M,
    STEEP_SLOPE_MIN_LEG_CLR_M,
    STEEP_SLOPE_SPRAWL_MAX_PENALTY,
    STEEP_SLOPE_SPRAWL_SCALE_M,
    THUNDER_WHEEL_RADIUS_M,
    TRACK_YAW_FLAT_ARC_SCALE,
    TRACK_YAW_STAIR_MOVING_MIN_CMD_RAD_S,
    TRACK_YAW_STAIR_MOVING_SCALE,
    TRACK_YAW_STAIR_PURE_SCALE,
    URDF_WHEEL_AXIS_SIGNS,
    WHEEL_IMPACT_RATE_FLAT_SCALE,
    WHEEL_IMPACT_RATE_L1_SCALE,
    WHEEL_IMPACT_RATE_MAX_PENALTY,
    WHEEL_IMPACT_RATE_SCALE_N,
    WHEEL_IMPACT_RATE_STAIRS_DOWN_SCALE,
    WHEEL_IMPACT_RATE_STAIRS_UP_SCALE,
    WHEEL_IMPACT_RATE_STAIR_TURN_SCALE,
    WHEEL_IMPACT_RATE_THRESHOLD_N,
    WHEEL_SLIP_DEADBAND_MPS,
    WHEEL_SLIP_STAIRS_UP_DEADBAND_MPS,
    WHEEL_SLIP_STAIRS_UP_SCALE,
    WHEEL_SLIP_SCREE_DEADBAND_MPS,
    WHEEL_SLIP_TURN_DEADBAND_MPS,
    YAW_STALL_FLAT_ARC_MAX_DEFICIT,
    YAW_STALL_FLAT_ARC_PROGRESS_RATIO,
    YAW_STALL_FLAT_ARC_SCALE,
    YAW_STALL_FLAT_ARC_WHEEL_DIFF_GAIN,
    YAW_STALL_FLAT_HIGH_YAW_SCALE,
    FLAT_TILE_EXIT_PROBE_MARGIN_M,
    FRESH_WHEEL_CONTACT_THRESHOLD_N,
    NON_CORRIDOR_TILE_EXIT_MARGIN_M,
    STAIRS_UP_BACKWARD_CORRIDOR_PROB,
    STAIRS_UP_BACKWARD_RAMP_END_ITER,
    STAIRS_UP_BACKWARD_RAMP_START_ITER,
    STAIRS_UP_TRACK_CAP_HIGH_MPS,
    STAIRS_UP_TRACK_CAP_LOW_MPS,
    STAIRS_UP_WHEELIE_AIR_PITCH_DEG,
    STAIRS_UP_WHEELIE_MAX_PENALTY,
    STAIRS_UP_WHEELIE_PITCH_DEG,
    WHEEL_TORQUE_SLOPE_STAND_SCALE,
    YAW_STALL_FLAT_PURE_SCALE,
    YAW_STALL_FLAT_PURE_WHEEL_DIFF_GAIN,
    YAW_STALL_FLAT_PURE_WHEEL_DIFF_MIN_RAD_S,
    YAW_STALL_FLAT_PURE_WHEEL_DIFF_WEIGHT,
    YAW_STALL_MAX_LIN_CMD_MPS,
    YAW_STALL_MIN_CMD_RAD_S,
    YAW_STALL_STAIR_MOVING_SCALE,
    YAW_STALL_STAIR_PROGRESS_RATIO,
    YAW_STALL_STAIR_SCALE,
    YAW_STALL_TARGET_PROGRESS_RATIO,
)
from .privileged import WHEEL_BODIES, tensor


@dataclass
class HeightOptions:
    # Lab 3 configclass recursively assigns fields while resolving config values.
    target_height: float
    tolerance: float
    max_reference_speed: float
    max_reference_lag: float
    min_valid_fraction: float = 1.0
    use_surface_normal: bool = False
    min_normal_cos: float = math.cos(math.radians(45.0))

    def __post_init__(self):
        if not isinstance(self.use_surface_normal, bool):
            raise ValueError("use_surface_normal must be a boolean")
        values = (self.target_height, self.tolerance, self.max_reference_speed,
                  self.max_reference_lag, self.min_valid_fraction, self.min_normal_cos)
        if not all(math.isfinite(x) for x in values):
            raise ValueError("height settings must be finite")
        if self.target_height <= 0 or not 0 <= self.tolerance < self.target_height:
            raise ValueError("require target_height > tolerance >= 0")
        if self.max_reference_speed <= 0 or self.max_reference_lag <= 0:
            raise ValueError("reference speed and lag must be positive")
        if not 0 < self.min_valid_fraction <= 1:
            raise ValueError("min_valid_fraction must be in (0, 1]")
        if not 0 < self.min_normal_cos <= 1:
            raise ValueError("min_normal_cos must be in (0, 1]")


def _surface_normal_cos(hits_w: torch.Tensor, min_cos: float) -> torch.Tensor:
    """Estimate terrain cos(slope_angle) by fitting z = a*x + b*y + c over finite crop rays."""
    finite = torch.isfinite(hits_w).all(dim=-1)
    fin_cnt = finite.sum(dim=1)
    pts = torch.where(finite.unsqueeze(-1), hits_w, 0.0)
    mean = pts.sum(dim=1, keepdim=True) / fin_cnt.clamp_min(1).view(-1, 1, 1)
    centered = torch.where(finite.unsqueeze(-1), pts - mean, 0.0)
    dx, dy, dz = centered[:, :, 0], centered[:, :, 1], centered[:, :, 2]
    sxx = (dx * dx).sum(dim=1)
    syy = (dy * dy).sum(dim=1)
    sxy = (dx * dy).sum(dim=1)
    sxz = (dx * dz).sum(dim=1)
    syz = (dy * dz).sum(dim=1)
    det = sxx * syy - sxy * sxy
    well_cond = (fin_cnt >= 3) & (det > 1.0e-6)
    safe_det = torch.where(well_cond, det, 1.0)
    a = torch.where(well_cond, (sxz * syy - syz * sxy) / safe_det, 0.0)
    b = torch.where(well_cond, (sxx * syz - sxy * sxz) / safe_det, 0.0)
    return torch.rsqrt(1.0 + a * a + b * b).clamp(min=float(min_cos), max=1.0)


class HeightReference:
    """Track a cropped ground estimate; return an unweighted squared height cost.

    When ``normal_cos`` is supplied (via ``use_surface_normal=True``), multiplies vertical
    ground clearance by the terrain plane normal cosine so 40-deg slopes measure true
    surface-normal clearance rather than squashing the chassis vertically.
    """
    def __init__(self, count, device, dtype, dt, options):
        if count <= 0 or not math.isfinite(dt) or dt <= 0:
            raise ValueError("count and dt must be positive")
        self.options = replace(options)  # Revalidate composed values and isolate runtime state.
        self.max_step = self.options.max_reference_speed * dt
        self.ground_z = torch.zeros(count, device=device, dtype=dtype)
        self.initialized = torch.zeros(count, device=device, dtype=torch.bool)
        self.active = torch.zeros_like(self.initialized)
        self.lag = torch.zeros_like(self.ground_z)
        self.relative_height = torch.zeros_like(self.ground_z)

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self.ground_z[ids] = 0
        self.initialized[ids] = False
        self.active[ids] = False
        self.lag[ids] = 0
        self.relative_height[ids] = 0

    def step(self, base_z, hits_z, normal_cos=None, up_bonus=None, down_bonus=None):
        if base_z.shape != self.ground_z.shape or hits_z.ndim != 2:
            raise ValueError("expected base_z [N], hits_z [N, rays]")
        if hits_z.shape[0] != len(base_z) or hits_z.shape[1] == 0:
            raise ValueError("height scan requires at least one ray per environment")
        if base_z.device != self.ground_z.device or hits_z.device != base_z.device:
            raise ValueError("state, base, and rays must use the same device")
        cos_val = 1.0
        if normal_cos is not None:
            if normal_cos.shape != self.ground_z.shape:
                raise ValueError("expected normal_cos [N]")
            if normal_cos.device != self.ground_z.device:
                raise ValueError("state, base, rays, and normal_cos must use the same device")
            cos_val = torch.where(
                torch.isfinite(normal_cos),
                normal_cos.clamp(min=self.options.min_normal_cos, max=1.0),
                1.0,
            )
        finite = torch.isfinite(hits_z)
        count = finite.sum(dim=1)
        enough = count >= math.ceil(hits_z.shape[1] * self.options.min_valid_fraction)
        valid = enough & torch.isfinite(base_z)
        raw = torch.where(finite, hits_z, 0).sum(dim=1) / count.clamp_min(1)
        first = valid & ~self.initialized
        previous = self.ground_z
        limited = previous + torch.clamp(raw - previous, -self.max_step, self.max_step)
        self.ground_z = torch.where(first, raw, torch.where(valid, limited, previous))
        self.initialized |= valid
        self.lag = torch.where(valid, torch.abs(raw - self.ground_z), 0)
        self.active = valid & (self.lag <= self.options.max_reference_lag)
        # Missing data never produces a fabricated height penalty.
        self.relative_height = torch.where(valid, (base_z - self.ground_z) * cos_val, 0)
        if up_bonus is None and down_bonus is None:
            error = (torch.abs(self.relative_height - self.options.target_height)
                     - self.options.tolerance).clamp_min(0)
        else:
            hi_tol = self.options.tolerance + (0.0 if up_bonus is None else up_bonus)
            lo_tol = self.options.tolerance + (0.0 if down_bonus is None else down_bonus)
            hi_err = (self.relative_height - self.options.target_height - hi_tol).clamp_min(0)
            lo_err = (self.options.target_height - self.relative_height - lo_tol).clamp_min(0)
            error = hi_err + lo_err
        return torch.where(self.active, error.square(), 0)


class CroppedGroundHeight(ManagerTermBase):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        p = cfg.params
        sensor = env.scene.sensors[p['sensor_cfg'].name]
        if getattr(sensor.cfg, 'ray_alignment', None) != 'yaw':
            raise ValueError('height candidate requires a yaw-aligned scanner')
        if sensor.cfg.update_period > env.step_dt + 1e-9:
            raise ValueError('height scanner must update at least once per policy step')
        # Crop the yaw-aligned ray pattern, not the variable hit positions.
        local = tensor(sensor.ray_starts)[0, :, :2]
        tolerance = max(1e-6, float(getattr(sensor.cfg.pattern_cfg, 'resolution', 0)) * 1e-5)
        x, y = p['x_range'], p['y_range']
        self.crop = ((local[:, 0] >= x[0] - tolerance) & (local[:, 0] <= x[1] + tolerance)
                     & (local[:, 1] >= y[0] - tolerance) & (local[:, 1] <= y[1] + tolerance))
        if not bool(self.crop.any()):
            raise ValueError('height reward crop contains no scanner rays')
        base = tensor(env.scene[p['asset_cfg'].name].data.root_pos_w)
        self.reference = HeightReference(env.num_envs, base.device, base.dtype,
                                         env.step_dt, p['options'])

    def reset(self, env_ids=None):
        self.reference.reset(env_ids)

    def __call__(self, env, options, asset_cfg, sensor_cfg, x_range, y_range,
                 stair_yaw_up_bonus_m: float = 0.0, slope_crouch_bonus_m: float = 0.0,
                 stair_crouch_bonus_m: float = 0.0, command_name: str = 'base_velocity'):
        robot_data = env.scene[asset_cfg.name].data
        base_z = tensor(robot_data.root_pos_w)[:, 2]
        hits_w = tensor(env.scene.sensors[sensor_cfg.name].data.ray_hits_w)[:, self.crop, :]
        hits_z = hits_w[:, :, 2]
        normal_cos = (
            _surface_normal_cos(hits_w, self.reference.options.min_normal_cos)
            if self.reference.options.use_surface_normal
            else None
        )
        up_bonus = None
        if (
            float(stair_yaw_up_bonus_m) > 0.0
            and getattr(env, 'command_manager', None) is not None
            and hasattr(env, 'num_envs')
            and hasattr(env, 'device')
        ):
            cmd_wz = env.command_manager.get_command(command_name)[:, 2].abs()
            on_stair_yaw = _terrain_type_mask(env, STAIRS_UP_TERRAINS + STAIRS_DOWN_TERRAINS) & (cmd_wz >= 0.25)
            up_bonus = torch.where(
                on_stair_yaw,
                torch.full_like(base_z, float(stair_yaw_up_bonus_m)),
                torch.zeros_like(base_z),
            )
        down_bonus = None
        if float(slope_crouch_bonus_m) > 0.0 and hasattr(env, 'num_envs') and hasattr(env, 'device'):
            grav_raw = getattr(robot_data, 'projected_gravity_b', None)
            if grav_raw is not None:
                g = tensor(grav_raw)
                pitch_abs = torch.atan2(g[:, 0].abs(), torch.hypot(g[:, 1], (-g[:, 2]).clamp_min(1.0e-6)))
                alpha_crouch = ((pitch_abs - math.radians(24.0)) / math.radians(14.0)).clamp(0.0, 1.0)
                on_steep_slp = _terrain_type_mask(env, SLOPE_TERRAINS) & (~_locally_flat_ground_mask(env))
                down_bonus = torch.where(
                    on_steep_slp,
                    float(slope_crouch_bonus_m) * alpha_crouch.to(dtype=base_z.dtype),
                    torch.zeros_like(base_z),
                )
        if float(stair_crouch_bonus_m) > 0.0 and hasattr(env, 'num_envs') and hasattr(env, 'device'):
            on_stairs_cr = _terrain_type_mask(env, STAIRS_UP_TERRAINS + STAIRS_DOWN_TERRAINS) & (~_locally_flat_ground_mask(env))
            stair_db = torch.where(
                on_stairs_cr,
                torch.full_like(base_z, float(stair_crouch_bonus_m)),
                torch.zeros_like(base_z),
            )
            down_bonus = stair_db if down_bonus is None else torch.maximum(down_bonus, stair_db)
        cost = self.reference.step(base_z, hits_z, normal_cos=normal_cos, up_bonus=up_bonus, down_bonus=down_bonus)
        exempt_any, _, _ = _airborne_landing_exempt_mask(env, command_name)
        if exempt_any is not None:
            cost = torch.where(exempt_any, torch.zeros_like(cost), cost)
        return cost


def follow_play_camera(env, env_ids, eye_offset=(2.,-2.,1.2)):
    """Point official visualizers at environment zero; never write robot or command state."""
    target=tuple(env.scene['robot'].data.root_pos_w.torch[0].detach().cpu().tolist())
    eye=tuple(position+offset for position,offset in zip(target,eye_offset))
    env.sim.set_camera_view(eye=eye,target=target)


def env_indices(env_ids,num_envs,device):
    """Normalize Lab 3 whole/partial reset selectors to explicit backend indices."""
    if env_ids is None:return torch.arange(num_envs,device=device,dtype=torch.long)
    if isinstance(env_ids,slice):
        return torch.tensor(list(range(*env_ids.indices(num_envs))),device=device,dtype=torch.long)
    ids=torch.as_tensor(env_ids,device=device)
    if ids.ndim!=1:raise ValueError('environment indices must be one-dimensional')
    if ids.dtype==torch.bool:
        if len(ids)!=num_envs:raise ValueError('environment mask length must match num_envs')
        return ids.nonzero().flatten()
    if ids.numel() and (ids.is_floating_point() or ids.is_complex()):
        raise TypeError('environment indices must be integral')
    ids=ids.long()
    if torch.any((ids<0)|(ids>=num_envs)):raise IndexError('environment index out of range')
    return ids


def stairs(env,assigned=False):
    masks=(get_assigned_terrain_masks if assigned else get_terrain_masks)(env)
    zero=torch.zeros(env.num_envs,device=env.device,dtype=torch.bool)
    return masks.get('pyramid_stairs',zero)|masks.get('pyramid_stairs_inv',zero)


def ramp_stairs(env,assigned=False):
    masks=(get_assigned_terrain_masks if assigned else get_terrain_masks)(env)
    zero=torch.zeros(env.num_envs,device=env.device,dtype=torch.bool)
    return masks.get('ramp_stair_split_up',zero)|masks.get('ramp_stair_split_down',zero)


def corridor_stairs(env,assigned=False):
    masks=(get_assigned_terrain_masks if assigned else get_terrain_masks)(env)
    zero=torch.zeros(env.num_envs,device=env.device,dtype=torch.bool)
    return (
        masks.get('long_stairs_up',zero)
        |masks.get('wide_stairs_up',zero)
        |masks.get('wide_stairs_down',zero)
        |masks.get('taishan_irregular_stairs',zero)
    )


def ramp_jump_drops(env,assigned=False):
    zero=torch.zeros(env.num_envs,device=env.device,dtype=torch.bool)
    scene=getattr(env, 'scene', None)
    terrain=getattr(scene, 'terrain', None) if scene is not None else None
    if terrain is None or not hasattr(getattr(terrain, 'cfg', None), 'terrain_type'):
        return zero
    masks=(get_assigned_terrain_masks if assigned else get_terrain_masks)(env)
    return masks.get('ramp_jump_drop',zero)|masks.get('mountain_platform_gap',zero)


def corridor_slopes(env,assigned=False):
    zero=torch.zeros(env.num_envs,device=env.device,dtype=torch.bool)
    scene=getattr(env, 'scene', None)
    terrain=getattr(scene, 'terrain', None) if scene is not None else None
    if terrain is None or not hasattr(getattr(terrain, 'cfg', None), 'terrain_type'):
        return zero
    masks=(get_assigned_terrain_masks if assigned else get_terrain_masks)(env)
    return masks.get('hf_pyramid_slope',zero)|masks.get('hf_pyramid_slope_inv',zero)


def one_way_mountains(env,assigned=False):
    zero=torch.zeros(env.num_envs,device=env.device,dtype=torch.bool)
    scene=getattr(env, 'scene', None)
    terrain=getattr(scene, 'terrain', None) if scene is not None else None
    if terrain is None or not hasattr(getattr(terrain, 'cfg', None), 'terrain_type'):
        return zero
    masks=(get_assigned_terrain_masks if assigned else get_terrain_masks)(env)
    return (
        masks.get('mountain_scree_slope',zero)
        |masks.get('mountain_boulder_log',zero)
        |masks.get('mountain_narrow_bridge',zero)
    )


def upright_scale(env):
    return (-env.scene['robot'].data.projected_gravity_b.torch[:,2]).clamp(0,.7)/.7


def moving_stairs(env):
    return stairs(env)&(env.command_manager.get_command('base_velocity')[:,0]>.1)


def track_xy(env,std=.5,command_name='base_velocity',stair_std=.25):
    err=(env.command_manager.get_command(command_name)[:,:2]-env.scene['robot'].data.root_lin_vel_b.torch[:,:2]).square().sum(1)
    variance=torch.where(moving_stairs(env),stair_std**2,std**2)
    return torch.exp(-err/variance)*upright_scale(env)


def track_yaw(env,std=.5,command_name='base_velocity'):
    return lab_mdp.track_ang_vel_z_exp(env,std,command_name)*upright_scale(env)


def track_lin_vel_xy_dual_exp(
    env,
    std: float = FRESH_TRACK_LIN_STD,
    wide_std: float = FRESH_TRACK_LIN_WIDE_STD,
    wide_weight: float = FRESH_TRACK_LIN_WIDE_WEIGHT,
    wide_min_cmd: float = FRESH_TRACK_LIN_WIDE_MIN_CMD_MPS,
    stairs_up_scale: float = 1.0,
    stairs_up_cap_low_mps: float = STAIRS_UP_TRACK_CAP_LOW_MPS,
    stairs_up_cap_high_mps: float = STAIRS_UP_TRACK_CAP_HIGH_MPS,
    flat_brake_power_cap_w: float = 0.0,
    flat_brake_lookahead_s: float = FLAT_BRAKE_LOOKAHEAD_S,
    command_name: str = "base_velocity",
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Dual-scale planar velocity tracking: sharp steady core plus wide launch basin.

    Optional ``flat_brake_power_cap_w`` (v0.0.19l) replaces instant 2.0/3.0->0 flat E-stop step targets
    with a constant-power deceleration lookahead target strictly on local flat deceleration so tracking
    and 200Hz regen barrier agree on smooth ~200-240 W braking (0% change on accel, cruise, stairs, slopes).
    """
    asset = env.scene[asset_cfg.name]
    cmd_xy = env.command_manager.get_command(command_name)[:, :2]
    act_xy = tensor(asset.data.root_lin_vel_b)[:, :2]
    eff_cmd_xy = cmd_xy
    if float(flat_brake_power_cap_w) > 0.0 and hasattr(env, 'num_envs') and hasattr(env, 'device'):
        on_flat_b = _locally_flat_ground_mask(env)
        v_spd = torch.linalg.vector_norm(act_xy, dim=1)
        v_dir = act_xy / v_spd.clamp_min(1.0e-5).unsqueeze(1)
        cmd_along = (cmd_xy * v_dir).sum(dim=1)
        is_decel = on_flat_b & (v_spd > 0.45) & (cmd_along < (v_spd - 0.35))
        if bool(is_decel.any()):
            load_m = _robot_load_scale(env, asset, v_spd.device, v_spd.dtype)
            mass_eff = 49.15 * (load_m if load_m is not None else 1.0)
            a_safe = (float(flat_brake_power_cap_w) / (mass_eff * v_spd.clamp_min(0.50))).clamp(max=3.2)
            v_ref_along = torch.maximum(cmd_along, v_spd - a_safe * float(flat_brake_lookahead_s))
            cmd_perp = cmd_xy - cmd_along.unsqueeze(1) * v_dir
            cmd_decel = cmd_perp + v_ref_along.unsqueeze(1) * v_dir
            eff_cmd_xy = torch.where(is_decel.unsqueeze(1), cmd_decel, cmd_xy)
    # v0.0.20a: On STAIRS_UP_TERRAINS ONLY, symmetrically cap the *reward target* eff_cmd_xy[:, 0] to
    # physical non-wheelie climbing speed (1.65 m/s @ L0-L4 tapering linearly to 1.12 m/s @ L9 24-25 cm)
    # while Student observations STILL receive raw cmd_vx in [-2.5, +2.5]. Flat & stairs_down stay 100% uncapped!
    if float(stairs_up_cap_low_mps) > 0.0 and hasattr(env, "num_envs") and hasattr(env, "device"):
        on_up_cap = _terrain_type_mask(env, STAIRS_UP_TERRAINS)
        if bool(on_up_cap.any()):
            terrain_obj = getattr(getattr(env, "scene", None), "terrain", None)
            lvls_raw = getattr(terrain_obj, "terrain_levels", None) if terrain_obj is not None else None
            if lvls_raw is not None:
                lvl_f = tensor(lvls_raw).to(device=eff_cmd_xy.device, dtype=eff_cmd_xy.dtype)
            else:
                lvl_f = torch.full((eff_cmd_xy.shape[0],), 5.0, device=eff_cmd_xy.device, dtype=eff_cmd_xy.dtype)
            alpha_lvl = ((lvl_f - 4.0) / 5.0).clamp(0.0, 1.0)
            cap_mps = float(stairs_up_cap_low_mps) + alpha_lvl * (
                float(stairs_up_cap_high_mps) - float(stairs_up_cap_low_mps)
            )
            capped_vx = eff_cmd_xy[:, 0].clamp(-cap_mps, cap_mps)
            eff_cmd_xy = torch.stack((torch.where(on_up_cap, capped_vx, eff_cmd_xy[:, 0]), eff_cmd_xy[:, 1]), dim=1)
    err_sq = torch.sum(torch.square(eff_cmd_xy - act_xy), dim=1)
    if float(wide_min_cmd) > 0.0:
        cmd_mag = torch.linalg.vector_norm(cmd_xy, dim=1)
        span = max(float(wide_min_cmd), 1.0e-6)
        ramp = ((cmd_mag - float(wide_min_cmd)) / span).clamp(0.0, 1.0)
        w_wide = float(wide_weight) * ramp
    else:
        w_wide = float(wide_weight)
    narrow = torch.exp(-err_sq / (float(std) ** 2))
    wide = torch.exp(-err_sq / (float(wide_std) ** 2))
    res = (1.0 - w_wide) * narrow + w_wide * wide
    if float(stairs_up_scale) != 1.0 and hasattr(env, "num_envs") and hasattr(env, "device"):
        on_up = _terrain_type_mask(env, STAIRS_UP_TERRAINS)
        res = torch.where(on_up, res * float(stairs_up_scale), res)
    return res


def track_ang_vel_z_dual_exp(
    env,
    std: float = FRESH_TRACK_YAW_STD,
    wide_std: float = FRESH_TRACK_YAW_WIDE_STD,
    wide_weight: float = FRESH_TRACK_YAW_WIDE_WEIGHT,
    wide_min_cmd: float = 0.0,
    stair_pure_yaw_scale: float = TRACK_YAW_STAIR_PURE_SCALE,
    stair_moving_yaw_scale: float = TRACK_YAW_STAIR_MOVING_SCALE,
    stair_moving_min_cmd: float = TRACK_YAW_STAIR_MOVING_MIN_CMD_RAD_S,
    flat_arc_yaw_scale: float = TRACK_YAW_FLAT_ARC_SCALE,
    flat_arc_min_cmd: float = 0.15,
    flat_arc_min_lin: float = 0.20,
    command_name: str = "base_velocity",
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Dual-scale yaw tracking: sharp steady-state core plus conditional wide step-jump startup basin.

    When ``wide_min_cmd > 0`` (e.g. 0.15 rad/s), straight walking/climbing (``cmd_wz == 0``) retains
    100% pure narrow Gaussian stiffness, while large step-jump yaw commands blend ``wide_weight``
    of the wide basin for instant 60-80 ms standstill launch. On stairs, multiplies tracking reward by
    ``stair_pure_yaw_scale`` (2.5x) during pure spot-yaw turns and by ``stair_moving_yaw_scale`` (2.0x)
    during moving stair turns (``|cmd_wz| >= stair_moving_min_cmd``). On flat/slopes, multiplies by
    ``flat_arc_yaw_scale`` (1.35x) strictly during moving arc turns (``|cmd_wz| >= 0.15`` and
    ``||cmd_xy|| >= 0.20``) so gentle navigation steering and fast curves track crisply.
    """
    asset = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)
    cmd_wz = cmd[:, 2]
    act_wz = tensor(asset.data.root_ang_vel_b)[:, 2]
    err_sq = torch.square(cmd_wz - act_wz)
    if float(wide_min_cmd) > 0.0:
        span = max(float(wide_min_cmd), 1.0e-6)
        ramp = ((cmd_wz.abs() - float(wide_min_cmd)) / span).clamp(0.0, 1.0)
        w_wide = float(wide_weight) * ramp
    else:
        w_wide = float(wide_weight)
    narrow = torch.exp(-err_sq / (float(std) ** 2))
    wide = torch.exp(-err_sq / (float(wide_std) ** 2))
    rew = (1.0 - w_wide) * narrow + w_wide * wide
    if (
        (
            float(stair_pure_yaw_scale) != 1.0
            or float(stair_moving_yaw_scale) != 1.0
            or float(flat_arc_yaw_scale) != 1.0
        )
        and hasattr(env, "num_envs")
        and hasattr(env, "device")
    ):
        on_stairs = _terrain_type_mask(env, STAIRS_UP_TERRAINS + STAIRS_DOWN_TERRAINS)
        pure_yaw = _pure_yaw_cmd_mask(env, command_name)
        on_stair_pure = on_stairs & pure_yaw
        on_stair_moving = on_stairs & (~pure_yaw) & (cmd_wz.abs() >= float(stair_moving_min_cmd))
        cmd_lin = torch.linalg.vector_norm(cmd[:, :2], dim=1) if cmd.shape[1] >= 2 else cmd[:, 0].abs()
        on_flat_arc = (
            (~on_stairs)
            & (~pure_yaw)
            & (cmd_wz.abs() >= float(flat_arc_min_cmd))
            & (cmd_lin >= float(flat_arc_min_lin))
        )
        scale = torch.where(
            on_stair_pure,
            float(stair_pure_yaw_scale),
            torch.where(
                on_stair_moving,
                float(stair_moving_yaw_scale),
                torch.where(on_flat_arc, float(flat_arc_yaw_scale), 1.0),
            ),
        )
        rew = rew * scale
    return rew


def vertical(env):
    cost=env.scene['robot'].data.root_lin_vel_b.torch[:,2].square()*upright_scale(env)
    return torch.where(moving_stairs(env),0.,cost)


def angular_xy(env):
    return env.scene['robot'].data.root_ang_vel_b.torch[:,:2].square().sum(1)*upright_scale(env)


def terrain_aware_ang_vel_xy_l2(
    env,
    command_name: str = "base_velocity",
    flat_scale: float = FRESH_ANG_VEL_XY_FLAT_SCALE,
    flat_only_scale: float | None = None,
    shove_tilt_deg: float = FLAT_ROLLING_LOCK_SHOVE_TILT_DEG,
    stairs_down_scale: float = FRESH_ANG_VEL_XY_STAIRS_DOWN_SCALE,
    stairs_up_scale: float = FRESH_ANG_VEL_XY_STAIRS_UP_SCALE,
    stair_turn_scale: float = FRESH_ANG_VEL_XY_STAIR_TURN_SCALE,
    stair_turn_min_cmd: float = 0.25,
    emergency_pitch_deg: float = STAIRS_DOWN_EMERGENCY_PITCH_DEG,
) -> torch.Tensor:
    """Terrain-gated chassis roll/pitch rate damping ("gimbal suspension" poise).

    Applies gimbal-level stabilization on local flat (``flat_only_scale``, auto-released above
    ``shove_tilt_deg``), smooth stabilization on slopes (2.8x) and stairs_down (1.65x), neutral
    1.0x on stairs_up, 0.35x on active stair turns, and attenuates above ``emergency_pitch_deg``.
    """
    data = env.scene["robot"].data
    cost = tensor(data.root_ang_vel_b)[:, :2].square().sum(dim=1)
    grav_raw = getattr(data, "projected_gravity_b", None)
    if grav_raw is not None:
        g = tensor(grav_raw)
        cost = cost * (-g[:, 2]).clamp(0.0, 0.7) / 0.7
    mult = torch.ones_like(cost)
    if hasattr(env, "num_envs") and hasattr(env, "device"):
        on_smooth = _terrain_type_mask(env, SMOOTH_ROLLING_TERRAINS) if float(flat_scale) != 1.0 else None
        on_sd = _terrain_type_mask(env, STAIRS_DOWN_TERRAINS) if float(stairs_down_scale) != 1.0 else None
        on_su = _terrain_type_mask(env, STAIRS_UP_TERRAINS) if float(stairs_up_scale) != 1.0 else None
        if on_smooth is not None:
            mult = torch.where(on_smooth, torch.full_like(mult, float(flat_scale)), mult)
        if on_sd is not None:
            mult = torch.where(on_sd, torch.full_like(mult, float(stairs_down_scale)), mult)
        if on_su is not None:
            su_mask = (~on_sd) & on_su if on_sd is not None else on_su
            mult = torch.where(su_mask, torch.full_like(mult, float(stairs_up_scale)), mult)
        if flat_only_scale is not None and float(flat_only_scale) != float(flat_scale):
            on_local_flat = _locally_flat_ground_mask(env)
            shove_gate = torch.ones_like(mult)
            if grav_raw is not None and float(shove_tilt_deg) > 0.0:
                g_s = tensor(grav_raw)
                tilt_s = torch.atan2(torch.hypot(g_s[:, 0], g_s[:, 1]), (-g_s[:, 2]).clamp_min(1.0e-6))
                shove_gate = (
                    1.0 - (tilt_s - math.radians(float(shove_tilt_deg))).clamp_min(0.0) / math.radians(10.0)
                ).clamp(0.0, 1.0).to(dtype=mult.dtype)
            flat_eff = float(flat_scale) + (float(flat_only_scale) - float(flat_scale)) * shove_gate
            mult = torch.where(on_local_flat, flat_eff, mult)
        on_turn = _stair_turn_scale_mask(env, command_name, stair_turn_scale, stair_turn_min_cmd)
        if on_turn is not None:
            mult = torch.where(on_turn, torch.minimum(mult, torch.full_like(mult, float(stair_turn_scale))), mult)
    cost = cost * mult
    exempt_any, _, _ = _airborne_landing_exempt_mask(env, command_name)
    if exempt_any is not None:
        # Avoid 5.5x flat gimbal over-reaction during airborne drop resets & landing absorption.
        cost = torch.where(exempt_any, cost / mult.clamp_min(1.0), cost)
    if grav_raw is not None and float(emergency_pitch_deg) > 0.0:
        g = tensor(grav_raw)
        down = (-g[:, 2]).clamp_min(1.0e-6)
        pitch = torch.atan2(g[:, 0].abs(), torch.hypot(g[:, 1], down))
        emerg_gate = (
            1.0 - (pitch - math.radians(float(emergency_pitch_deg))).clamp_min(0.0) / math.radians(14.0)
        ).clamp(0.0, 1.0)
        cost = cost * emerg_gate
    return cost


def _transient_active_mask(env, command_name: str = 'base_velocity') -> torch.Tensor | None:
    cmd_mgr = getattr(env, 'command_manager', None)
    if cmd_mgr is None:
        return None
    try:
        cmd_term = cmd_mgr.get_term(command_name)
    except Exception:
        cmd_term = None
    timer = getattr(cmd_term, 'transient_timer', None)
    return (timer > 0.0) if timer is not None else None


def _stand_settle_alpha(
    env,
    command_name: str = 'base_velocity',
    v_full: float = 0.10,
    v_zero: float = 0.35,
    shove_tilt_deg: float = 0.0,
    dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Return smooth [0, 1] standstill settle ramp (eliminating v=0.15 m/s mode-switch cliff) and is_stand bool."""
    cmd_mgr = getattr(env, 'command_manager', None)
    get_cmd = getattr(cmd_mgr, 'get_command', None) if cmd_mgr is not None else None
    if not callable(get_cmd):
        return None, None
    try:
        cmd = get_cmd(command_name)
    except Exception:
        return None, None
    if cmd is None:
        return None, None
    is_stand = torch.linalg.vector_norm(cmd, dim=1) < 0.05
    alpha = is_stand.to(dtype=dtype)
    scene = getattr(env, 'scene', None)
    robot = None
    if scene is not None:
        if isinstance(scene, dict):
            robot = scene.get('robot')
        else:
            try:
                robot = scene['robot']
            except Exception:
                robot = getattr(scene, 'robot', None)
    rdata = getattr(robot, 'data', None) if robot is not None else None
    lv_raw = getattr(rdata, 'root_lin_vel_b', None) if rdata is not None else None
    if lv_raw is not None:
        vxy = torch.linalg.vector_norm(tensor(lv_raw)[:, :2], dim=1)
        span = max(float(v_zero) - float(v_full), 1.0e-4)
        v_ramp = ((float(v_zero) - vxy) / span).clamp(0.0, 1.0).to(dtype=dtype)
        alpha = alpha * v_ramp
    if float(shove_tilt_deg) > 0.0 and rdata is not None:
        grav_raw = getattr(rdata, 'projected_gravity_b', None)
        if grav_raw is not None:
            g = tensor(grav_raw)
            tilt = torch.atan2(torch.hypot(g[:, 0], g[:, 1]), (-g[:, 2]).clamp_min(1.0e-6))
            shove_g = (1.0 - (tilt - math.radians(float(shove_tilt_deg))).clamp_min(0.0) / math.radians(10.0)).clamp(0.0, 1.0).to(dtype=dtype)
            alpha = alpha * shove_g
    return alpha, is_stand


def flat_lin_vel_z_l2(
    env,
    command_name: str = 'base_velocity',
    shove_tilt_deg: float = FLAT_ROLLING_LOCK_SHOVE_TILT_DEG,
    transient_scale: float = 1.0,
    max_penalty: float = 4.0,
) -> torch.Tensor:
    """Permanent flat-only vertical chassis bounce damper (kills stop pop-up & strafe bobbing).

    Strictly active on locally-flat ground and faded smoothly to zero above ``shove_tilt_deg``
    so stairs, slopes, boxes, rough terrain, and flat external shoves stay 100% unrestricted.
    """
    data = env.scene["robot"].data
    vz_sq = tensor(data.root_lin_vel_b)[:, 2].square().clamp(max=float(max_penalty))
    grav_raw = getattr(data, "projected_gravity_b", None)
    if grav_raw is not None:
        g = tensor(grav_raw)
        vz_sq = vz_sq * (-g[:, 2]).clamp(0.0, 0.7) / 0.7
        if float(shove_tilt_deg) > 0.0:
            tilt = torch.atan2(torch.hypot(g[:, 0], g[:, 1]), (-g[:, 2]).clamp_min(1.0e-6))
            shove_gate = (
                1.0 - (tilt - math.radians(float(shove_tilt_deg))).clamp_min(0.0) / math.radians(10.0)
            ).clamp(0.0, 1.0)
            vz_sq = vz_sq * shove_gate
    active = _locally_flat_ground_mask(env)
    exempt_any, _, _ = _airborne_landing_exempt_mask(env)
    if exempt_any is not None:
        active = active & (~exempt_any)
    if float(transient_scale) > 1.0:
        on_tr = _transient_active_mask(env, command_name)
        if on_tr is not None:
            vz_sq = torch.where(on_tr, vz_sq * float(transient_scale), vz_sq)
    return torch.where(active, vz_sq, 0.0)


def flat_anti_fling_l2(
    env,
    asset_cfg,
    wheel_asset_cfg=None,
    command_name: str = 'base_velocity',
    thigh_deadband_rad: float = FLAT_ANTI_FLING_THIGH_DEADBAND_RAD,
    calf_deadband_rad: float = FLAT_ANTI_FLING_CALF_DEADBAND_RAD,
    calf_up_deadband_rad: float = FLAT_ANTI_FLING_CALF_UP_DEADBAND_RAD,
    calf_load_slope: float = FLAT_ANTI_FLING_CALF_LOAD_SLOPE,
    scale_rad: float = FLAT_ANTI_FLING_SCALE_RAD,
    wheelbase_nom_m: float = FLAT_ANTI_FLING_WB_NOM_M,
    wheelbase_deadband_m: float = FLAT_ANTI_FLING_WB_DEADBAND_M,
    wheelbase_scale_m: float = FLAT_ANTI_FLING_WB_SCALE_M,
    axle_deadband_m: float = FLAT_ANTI_FLING_AXLE_DEADBAND_M,
    shear_deadband_m: float = FLAT_ANTI_FLING_SHEAR_DEADBAND_M,
    scissor_deadband_m: float = FLAT_ANTI_FLING_SCISSOR_DEADBAND_M,
    wheelbase_weight: float = FLAT_ANTI_FLING_WB_WEIGHT,
    shear_weight: float = FLAT_ANTI_FLING_SHEAR_WEIGHT,
    scissor_weight: float = FLAT_ANTI_FLING_SCISSOR_WEIGHT,
    flat_lateral_min_vy: float = FLAT_ROLLING_LOCK_MAX_VY_MPS,
    shove_tilt_deg: float = FLAT_ROLLING_LOCK_SHOVE_TILT_DEG,
    exempt_terrains: tuple[str, ...] = ('mountain_platform_gap', 'ramp_jump_drop', 'single_curb_step'),
    max_penalty: float = FLAT_ANTI_FLING_MAX_PENALTY,
) -> torch.Tensor:
    """v0.0.19k zero-shock C1-Huber flat-straight rigid leg & wheelbase lock.

    Combines +-4.0 deg thigh lock, asymmetric load-aware calf lock (+3.2 deg upward ceiling killing
    braking stand-up pop-up; -4.3..-7.6 deg load-scaled downward band), and direct physical wheelbase
    lock around 0.712 m (+-1.8 cm @ 0 kg, +-2.6 cm @ +20 kg) with C1 Huber linear tails preventing
    warmstart value shock. Strictly 0.0 on gaps, ramps, stairs, slopes, omni, turns, air, and shoves.
    """
    def _c1_huber(u: torch.Tensor) -> torch.Tensor:
        return torch.where(u <= 1.0, u.square(), 2.0 * u - 1.0)

    robot = env.scene[asset_cfg.name]
    data = robot.data
    ids = tuple(asset_cfg.joint_ids)
    q = data.joint_pos.torch[:, ids]
    q_def = data.default_joint_pos.torch[:, ids]
    dq = q - q_def
    jnames = getattr(robot, 'joint_names', None)
    cache = _robot_cache(robot)
    mkey = ('flat_anti_fling_meta_v3', ids, tuple(jnames) if jnames is not None else None, q.device, q.dtype)
    meta = cache.get(mkey)
    if meta is None:
        is_calf_list, calf_sign_list = [], []
        for k, idx in enumerate(ids):
            jn = jnames[idx] if jnames is not None else ''
            ic = jn.endswith('_calf_joint') if jnames is not None else (k % 2 == 1)
            is_calf_list.append(ic)
            if ic:
                if jn.startswith(('fr_', 'rl_')):
                    calf_sign_list.append(1.0)
                elif jn.startswith(('fl_', 'rr_')):
                    calf_sign_list.append(-1.0)
                else:
                    calf_sign_list.append([1.0, -1.0, -1.0, 1.0][(k // 2) % 4])
            else:
                calf_sign_list.append(1.0)
        meta = (
            torch.tensor(is_calf_list, device=q.device, dtype=torch.bool).unsqueeze(0),
            q.new_tensor(calf_sign_list).unsqueeze(0),
        )
        cache[mkey] = meta
    is_calf, calf_signs = meta
    load_scale = _robot_load_scale(env, robot, q.device, q.dtype)
    if load_scale is not None and float(calf_load_slope) > 0.0:
        bend_db = float(calf_deadband_rad) + float(calf_load_slope) * (load_scale - 1.0).clamp_min(0.0).unsqueeze(1)
    else:
        bend_db = torch.full((q.shape[0], 1), float(calf_deadband_rad), device=q.device, dtype=q.dtype)
    s_dq = dq * calf_signs
    calf_exc = torch.where(
        s_dq >= 0.0,
        (s_dq - float(calf_up_deadband_rad)).clamp_min(0.0),
        ((-s_dq) - bend_db).clamp_min(0.0),
    )
    thigh_exc = (dq.abs() - float(thigh_deadband_rad)).clamp_min(0.0)
    u_j = torch.where(is_calf, calf_exc, thigh_exc) / max(float(scale_rad), 0.02)
    cost = _c1_huber(u_j).sum(dim=1)

    if wheel_asset_cfg is not None and float(wheelbase_weight) > 0.0:
        pos_attr = getattr(data, 'body_pos_w', None)
        if pos_attr is None:
            pos_attr = getattr(data, 'body_link_pos_w', None)
        root_pos = getattr(data, 'root_pos_w', None)
        root_quat = getattr(data, 'root_quat_w', None)
        if pos_attr is not None and root_pos is not None and root_quat is not None:
            wpos_w = tensor(pos_attr)[:, wheel_asset_cfg.body_ids, :]
            if wpos_w.shape[1] == 4:
                rel_w = wpos_w - tensor(root_pos)[:, None, :]
                rq = tensor(root_quat)[:, None, :].expand(-1, 4, -1)
                wx_b = quat_apply_inverse(rq.reshape(-1, 4), rel_w.reshape(-1, 3)).reshape(rel_w.shape)[:, :, 0]
                w_fx = 0.5 * (wx_b[:, 0] + wx_b[:, 1])
                w_rx = 0.5 * (wx_b[:, 2] + wx_b[:, 3])
                wb = w_fx - w_rx
                half_nom = 0.5 * float(wheelbase_nom_m)
                sc_wb = max(float(wheelbase_scale_m), 0.005)
                load_exc = (load_scale - 1.0).clamp_min(0.0) if load_scale is not None else torch.zeros_like(wb)
                wb_db = float(wheelbase_deadband_m) + 0.020 * load_exc
                ax_db = float(axle_deadband_m) + 0.010 * load_exc
                u_wb = ((wb - float(wheelbase_nom_m)).abs() - wb_db).clamp_min(0.0) / sc_wb
                # v0.0.19o: Per-wheel individual fore-aft lock (closes L/R cancellation), 4-leg parallel shear,
                # and explicit L/R scissor lock (|x_FR - x_FL|, |x_RR - x_RL|).
                x_nom = wx_b.new_tensor([half_nom, half_nom, -half_nom, -half_nom]).unsqueeze(0)
                u_pw = ((wx_b - x_nom).abs() - ax_db.unsqueeze(1)).clamp_min(0.0) / sc_wb
                shear = 0.25 * wx_b.sum(dim=1)
                u_sh = (shear.abs() - float(shear_deadband_m)).clamp_min(0.0) / sc_wb
                sc_f = (wx_b[:, 0] - wx_b[:, 1]).abs()
                sc_r = (wx_b[:, 2] - wx_b[:, 3]).abs()
                u_scf = (sc_f - float(scissor_deadband_m)).clamp_min(0.0) / sc_wb
                u_scr = (sc_r - float(scissor_deadband_m)).clamp_min(0.0) / sc_wb
                cost = (
                    cost
                    + float(wheelbase_weight) * (_c1_huber(u_wb) + 0.5 * _c1_huber(u_pw).sum(dim=1))
                    + float(shear_weight) * _c1_huber(u_sh)
                    + float(scissor_weight) * (_c1_huber(u_scf) + _c1_huber(u_scr))
                )

    cost = cost.clamp(max=float(max_penalty))
    gate = _flat_rolling_lock_gate(
        env, command_name, max_vy_mps=flat_lateral_min_vy, shove_tilt_deg=shove_tilt_deg, dtype=cost.dtype
    )
    if gate is None:
        return torch.zeros_like(cost)
    if exempt_terrains:
        on_exempt = _terrain_type_mask(env, exempt_terrains)
        gate = torch.where(on_exempt, torch.zeros_like(gate), gate)
    # v0.0.19m: Fade flat_anti_fling smoothly to 0 at settled pure standstill (||cmd||<0.05 & ||v||<0.10)
    # so +20 kg static knee equilibrium has zero conflict with flat_straight_diag_balance_l2 while
    # keeping 100% full lock on accel, cruise, decel, and E-stop braking!
    settle_a_af, _ = _stand_settle_alpha(env, command_name, v_full=0.03, v_zero=0.08, dtype=cost.dtype)
    if settle_a_af is not None:
        gate = gate * (1.0 - settle_a_af)
    return gate * cost


def lateral_rate(env):
    cmd=env.command_manager.get_command('base_velocity')
    cost=env.scene['robot'].data.root_ang_vel_b.torch[:,:2].square().sum(1)
    return torch.where(cmd[:,1].abs()>=.2,cost,0.)


def upward(env):
    value=(1-env.scene['robot'].data.projected_gravity_b.torch[:,2]).square()
    return torch.where(moving_stairs(env),.25*value,value)


def power(env,asset_cfg):
    data=env.scene[asset_cfg.name].data;ids=asset_cfg.joint_ids
    return (data.joint_vel.torch[:,ids]*data.applied_torque.torch[:,ids]).abs().sum(1)


def stand_still(env,asset_cfg,command_name='base_velocity',command_threshold=.1):
    value=lab_mdp.joint_deviation_l1(env,asset_cfg)
    return value*(env.command_manager.get_command(command_name).norm(dim=1)<command_threshold)*upright_scale(env)


def posture(env,asset_cfg,stand_still_scale=5.,velocity_threshold=.5,command_threshold=.1,command_name='base_velocity'):
    data=env.scene[asset_cfg.name].data
    deviation=(data.joint_pos.torch[:,asset_cfg.joint_ids]-data.default_joint_pos.torch[:,asset_cfg.joint_ids]).norm(dim=1)
    moving=(env.command_manager.get_command(command_name).norm(dim=1)>command_threshold)|(data.root_lin_vel_b.torch[:,:2].norm(dim=1)>velocity_threshold)
    cost=torch.where(moving,deviation,stand_still_scale*deviation)*upright_scale(env)
    return torch.where(moving_stairs(env),.25*cost,cost)


def diagonal_mirror(env):
    robot=env.scene['robot'];data=robot.data
    q=data.joint_pos.torch-data.default_joint_pos.torch
    costs=[]
    for a,b in [('fr','rl'),('fl','rr')]:
        ai=[robot.joint_names.index(f'{a}_{kind}_joint') for kind in ('hip','thigh','calf')]
        bi=[robot.joint_names.index(f'{b}_{kind}_joint') for kind in ('hip','thigh','calf')]
        costs.append((q[:,ai]-q[:,bi]).square().sum(1))
    return .5*(costs[0]+costs[1])*upright_scale(env)


SMOOTH_ROLLING_TERRAINS = ('flat', 'hf_pyramid_slope', 'hf_pyramid_slope_inv')
CROSSFALL_TERRAINS = ('crossfall',)
SLOPE_TERRAINS = ('hf_pyramid_slope', 'hf_pyramid_slope_inv')
SCREE_SLOPE_TERRAINS = ('mountain_scree_slope',)
STEEP_SLOPE_TERRAINS = SLOPE_TERRAINS + SCREE_SLOPE_TERRAINS
STAIRS_UP_TERRAINS = ('pyramid_stairs_inv', 'long_stairs_up', 'wide_stairs_up', 'taishan_irregular_stairs', 'ramp_stair_split_up')
STAIRS_DOWN_TERRAINS = ('pyramid_stairs', 'wide_stairs_down', 'ramp_stair_split_down')
RAMP_STAIR_TERRAINS = ('ramp_stair_split_up', 'ramp_stair_split_down')
RAMP_JUMP_TERRAINS = ('ramp_jump_drop', 'mountain_platform_gap')
DROP_LANDING_TERRAINS = RAMP_JUMP_TERRAINS + ('single_curb_step',)
ONE_WAY_MOUNTAIN_TERRAINS = ('mountain_scree_slope', 'mountain_boulder_log', 'mountain_narrow_bridge')
CORRIDOR_STAIR_TERRAINS = ('long_stairs_up', 'wide_stairs_up', 'wide_stairs_down', 'taishan_irregular_stairs')
CLIMBING_OBSTACLE_TERRAINS = (
    'pyramid_stairs_inv',
    'long_stairs_up',
    'wide_stairs_up',
    'taishan_irregular_stairs',
    'ramp_stair_split_up',
    'single_curb_step',
    'mountain_scree_slope',
    'mountain_boulder_log',
    'boxes',
    'random_rough',
    'wave',
)


def _robot_cache(robot) -> dict:
    cache = getattr(robot, "_thunder_term_cache", None)
    if cache is None:
        cache = {}
        try:
            robot._thunder_term_cache = cache
        except Exception:
            pass
    return cache


def _terrain_masks_cached(env):
    """Cache get_terrain_masks(env) per (step, root_pos_w version) so 10+ rewards reuse one pass."""
    step = getattr(env, "common_step_counter", None)
    if step is None:
        return get_terrain_masks(env), None
    robot = env.scene["robot"] if isinstance(env.scene, dict) else env.scene["robot"]
    pos_attr = getattr(getattr(robot, "data", None), "root_pos_w", None)
    if pos_attr is None:
        return get_terrain_masks(env), None
    pos_t = tensor(pos_attr)
    key = (int(step), id(pos_t), getattr(pos_t, "_version", -1))
    cache = getattr(env, "_thunder_terrain_mask_step_cache", None)
    if cache is not None and cache[0] == key:
        return cache[1], cache[2]
    masks = get_terrain_masks(env)
    derived: dict[tuple[str, ...], torch.Tensor] = {}
    try:
        env._thunder_terrain_mask_step_cache = (key, masks, derived)
    except Exception:
        pass
    return masks, derived


def _terrain_type_mask(env, terrain_names):
    """Return a boolean mask for environments currently positioned on any named sub-terrain."""
    terrain = getattr(env.scene, 'terrain', None)
    if terrain is None or not hasattr(terrain, 'terrain_types'):
        fill = 'flat' in terrain_names
        return torch.full((env.num_envs,), fill, dtype=torch.bool, device=env.device)
    generator = terrain.cfg.terrain_generator
    if terrain.cfg.terrain_type != 'generator' or generator is None:
        fill = 'flat' in terrain_names
        return torch.full((env.num_envs,), fill, dtype=torch.bool, device=env.device)
    if generator.sub_terrains is None:
        return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    names_key = tuple(terrain_names)
    masks, derived = _terrain_masks_cached(env)
    if derived is not None and names_key in derived:
        return derived[names_key]
    result = None
    for name in names_key:
        mask = masks.get(name)
        if mask is not None:
            result = mask if result is None else (result | mask)
    if result is None:
        result = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    if derived is not None:
        derived[names_key] = result
    return result


def _pure_yaw_cmd_mask(env, command_name: str, max_lin_cmd: float = PURE_YAW_MAX_LIN_CMD_MPS,
                       min_yaw_cmd: float = PURE_YAW_MIN_CMD_RAD_S) -> torch.Tensor:
    cmd = env.command_manager.get_command(command_name)
    return (torch.linalg.vector_norm(cmd[:, :2], dim=1) < float(max_lin_cmd)) & (cmd[:, 2].abs() >= float(min_yaw_cmd))


def _effective_omni_motion(
    env,
    command_name: str,
    act_scale: float = OMNI_VEL_HANDOFF_ACT_SCALE,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return (cmd, eff_vy, eff_wz, eff_lin_xy) blending command with actual velocity for smooth stop handoff.

    When stopping from lateral strafe (vy 0.8 -> 0) or pure yaw (wz 2.0 -> 0), ``eff_vy`` and ``eff_wz``
    stay elevated while actual body lateral/yaw speed decelerates, preventing 1-frame 34x stiffness slams.
    Falls back cleanly to command-only magnitudes when ``root_lin_vel_b`` / ``root_ang_vel_b`` are absent.
    """
    cmd = env.command_manager.get_command(command_name)
    eff_vy = cmd[:, 1].abs() if cmd.shape[1] >= 2 else torch.zeros(cmd.shape[0], device=cmd.device, dtype=cmd.dtype)
    eff_wz = cmd[:, 2].abs() if cmd.shape[1] >= 3 else torch.zeros(cmd.shape[0], device=cmd.device, dtype=cmd.dtype)
    eff_lin_xy = torch.linalg.vector_norm(cmd[:, :2], dim=1) if cmd.shape[1] >= 2 else cmd[:, 0].abs()
    a_scale = float(act_scale)
    if a_scale > 0.0:
        scene = getattr(env, "scene", None)
        robot = None
        if scene is not None:
            if isinstance(scene, dict):
                robot = scene.get("robot")
            else:
                try:
                    robot = scene["robot"]
                except Exception:
                    robot = getattr(scene, "robot", None)
        rdata = getattr(robot, "data", None) if robot is not None else None
        if rdata is not None:
            lv_raw = getattr(rdata, "root_lin_vel_b", None)
            if lv_raw is not None:
                lv = tensor(lv_raw)
                if lv.shape[0] == cmd.shape[0] and lv.shape[1] >= 2:
                    eff_vy = torch.maximum(eff_vy, a_scale * lv[:, 1].abs().to(dtype=eff_vy.dtype))
                    eff_lin_xy = torch.maximum(
                        eff_lin_xy, a_scale * torch.linalg.vector_norm(lv[:, :2], dim=1).to(dtype=eff_lin_xy.dtype)
                    )
            av_raw = getattr(rdata, "root_ang_vel_b", None)
            if av_raw is not None:
                av = tensor(av_raw)
                if av.shape[0] == cmd.shape[0] and av.shape[1] >= 3:
                    eff_wz = torch.maximum(eff_wz, a_scale * av[:, 2].abs().to(dtype=eff_wz.dtype))
    return cmd, eff_vy, eff_wz, eff_lin_xy


def _omni_relax_alphas(
    env,
    command_name: str,
    lat_lo: float = 0.08,
    lat_hi: float = 0.20,
    yaw_lo: float = 0.10,
    yaw_hi: float = 0.20,
    max_lin_for_yaw: float = 0.25,
    act_scale: float = OMNI_VEL_HANDOFF_ACT_SCALE,
    dtype: torch.dtype | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return smooth [0, 1] lateral and pure-yaw relaxation ramps (alpha_lat, alpha_yaw, cmd, eff_vy, eff_wz)."""
    cmd, eff_vy, eff_wz, eff_lin_xy = _effective_omni_motion(env, command_name, act_scale=act_scale)
    out_dt = cmd.dtype if dtype is None else dtype
    lat_span = max(float(lat_hi) - float(lat_lo), 1.0e-3)
    alpha_lat = ((eff_vy - float(lat_lo)) / lat_span).clamp(0.0, 1.0).to(dtype=out_dt)
    yaw_span = max(float(yaw_hi) - float(yaw_lo), 1.0e-3)
    lin_gate = ((float(max_lin_for_yaw) - eff_lin_xy) / 0.05).clamp(0.0, 1.0)
    alpha_yaw = (((eff_wz - float(yaw_lo)) / yaw_span).clamp(0.0, 1.0) * lin_gate).to(dtype=out_dt)
    return alpha_lat, alpha_yaw, cmd, eff_vy, eff_wz


def _arc_turn_relax_alpha(
    env,
    command_name: str,
    yaw_lo: float = 0.10,
    yaw_hi: float = 0.25,
    lin_lo: float = 0.15,
    lin_hi: float = 0.25,
    act_scale: float = OMNI_VEL_HANDOFF_ACT_SCALE,
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Return smooth [0, 1] relaxation ramp strictly for moving arc turns (eff_lin_xy>=0.15 & eff_wz>=0.10).

    Strictly 0.0 on pure standstill, straight cruising (wz==0), and pure spot-yaw (lin_xy==0).
    """
    cmd, _, eff_wz, eff_lin_xy = _effective_omni_motion(env, command_name, act_scale=act_scale)
    out_dt = cmd.dtype if dtype is None else dtype
    if cmd.shape[1] < 3:
        return torch.zeros(cmd.shape[0], device=cmd.device, dtype=out_dt)
    yaw_span = max(float(yaw_hi) - float(yaw_lo), 1.0e-3)
    lin_span = max(float(lin_hi) - float(lin_lo), 1.0e-3)
    yaw_on = ((eff_wz - float(yaw_lo)) / yaw_span).clamp(0.0, 1.0)
    lin_on = ((eff_lin_xy - float(lin_lo)) / lin_span).clamp(0.0, 1.0)
    return (yaw_on * lin_on).to(dtype=out_dt)


def _locally_flat_ground_mask(
    env,
    x_range: tuple[float, float] = LOCAL_FLAT_SCAN_X_RANGE_M,
    y_range: tuple[float, float] = LOCAL_FLAT_SCAN_Y_RANGE_M,
    max_z_span_m: float = LOCAL_FLAT_MAX_Z_SPAN_M,
    sensor_name: str = "height_scanner",
) -> torch.Tensor:
    """Return True on flat terrain OR any locally flat ground patch (e.g. stair approach/exit pads >20 cm from steps).

    Eliminates the blind-Student 7:1 stair-approach pre-lift conflict at cmd_vx in [0.3, 1.2] m/s so flat
    0->1.0 starts never jack up +3.5 cm or whip thighs, while releasing ~12 control steps before Step 1.
    Gracefully falls back to ``_terrain_type_mask(env, ('flat',))`` when no height_scanner is present.
    """
    on_flat = _terrain_type_mask(env, ("flat",))
    scene = getattr(env, "scene", None)
    sensors = getattr(scene, "sensors", None) if scene is not None else None
    if not isinstance(sensors, dict) or sensor_name not in sensors:
        return on_flat
    sensor = sensors[sensor_name]
    sdata = getattr(sensor, "data", None)
    hits_raw = getattr(sdata, "ray_hits_w", None) if sdata is not None else None
    starts_raw = getattr(sensor, "ray_starts", None)
    if hits_raw is None or starts_raw is None:
        return on_flat
    hits_w = tensor(hits_raw)
    if hits_w.ndim != 3 or hits_w.shape[0] != on_flat.shape[0]:
        return on_flat
    step = getattr(env, "common_step_counter", None)
    ckey = (
        step,
        id(hits_w),
        getattr(hits_w, "_version", -1),
        tuple(x_range),
        tuple(y_range),
        float(max_z_span_m),
    )
    cached = getattr(env, "_thunder_local_flat_cache", None)
    if cached is not None and cached[0] == ckey:
        return cached[1]
    crop_key = (tuple(x_range), tuple(y_range), hits_w.device)
    crop_cache = getattr(sensor, "_thunder_local_flat_crop", None)
    if crop_cache is not None and crop_cache[0] == crop_key:
        crop = crop_cache[1]
    else:
        local = tensor(starts_raw)[0, :, :2].to(device=hits_w.device)
        tol = 1.0e-5
        crop = (
            (local[:, 0] >= float(x_range[0]) - tol)
            & (local[:, 0] <= float(x_range[1]) + tol)
            & (local[:, 1] >= float(y_range[0]) - tol)
            & (local[:, 1] <= float(y_range[1]) + tol)
        )
        try:
            sensor._thunder_local_flat_crop = (crop_key, crop)
        except Exception:
            pass
    if not bool(crop.any()):
        return on_flat
    hz = hits_w[:, crop, 2]
    finite = torch.isfinite(hz)
    n_rays = hz.shape[1]
    enough = finite.sum(dim=1) >= max(1, int(math.ceil(0.8 * n_rays)))
    z_hi = torch.where(finite, hz, torch.full_like(hz, -1.0e6)).amax(dim=1)
    z_lo = torch.where(finite, hz, torch.full_like(hz, +1.0e6)).amin(dim=1)
    is_local_flat = on_flat | (enough & ((z_hi - z_lo) < float(max_z_span_m)))
    try:
        env._thunder_local_flat_cache = (ckey, is_local_flat)
    except Exception:
        pass
    return is_local_flat


def _flat_rolling_lock_gate(
    env,
    command_name: str,
    max_vy_mps: float = FLAT_ROLLING_LOCK_MAX_VY_MPS,
    shove_tilt_deg: float = FLAT_ROLLING_LOCK_SHOVE_TILT_DEG,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor | None:
    """Return [0, 1] suspension-lock gate strictly on locally-flat rolling/standing/start/stop/braking.

    Zero on slopes, stair steps, rough/boxes/wave/crossfall, flat pure yaw, and lateral strafing
    (|cmd_vy| >= max_vy_mps), and fades linearly 1 -> 0 across [shove_tilt_deg, shove_tilt_deg + 10]
    so flat external shove recovery keeps full instant step-catch reflexes.
    """
    if not (hasattr(env, "num_envs") and hasattr(env, "device")):
        return None
    cmd_mgr = getattr(env, "command_manager", None)
    get_cmd = getattr(cmd_mgr, "get_command", None) if cmd_mgr is not None else None
    if not callable(get_cmd):
        return None
    try:
        cmd = get_cmd(command_name)
    except Exception:
        return None
    if cmd is None or cmd.shape[1] < 2:
        return None
    on_flat = _locally_flat_ground_mask(env)
    gate = on_flat.to(dtype=dtype)
    lat_hi = max(float(max_vy_mps), 0.15) if float(max_vy_mps) > 0.0 else 0.0
    lat_lo = max(0.05, lat_hi - 0.07) if lat_hi > 0.0 else 0.0
    alpha_lat, alpha_yaw, _, _, _ = _omni_relax_alphas(
        env, command_name, lat_lo=lat_lo, lat_hi=max(lat_hi, 0.15), dtype=dtype
    )
    if float(max_vy_mps) > 0.0:
        gate = gate * (1.0 - alpha_lat)
    if cmd.shape[1] >= 3:
        alpha_arc = _arc_turn_relax_alpha(env, command_name, dtype=dtype)
        gate = gate * (1.0 - alpha_yaw) * (1.0 - alpha_arc)
    if float(shove_tilt_deg) > 0.0:
        scene = getattr(env, "scene", None)
        robot = None
        if scene is not None:
            if isinstance(scene, dict):
                robot = scene.get("robot")
            else:
                try:
                    robot = scene["robot"]
                except Exception:
                    robot = getattr(scene, "robot", None)
        grav_raw = getattr(getattr(robot, "data", None), "projected_gravity_b", None) if robot is not None else None
        if grav_raw is not None:
            g = tensor(grav_raw)
            tilt = torch.atan2(torch.hypot(g[:, 0], g[:, 1]), (-g[:, 2]).clamp_min(1.0e-6))
            t_lo = math.radians(float(shove_tilt_deg))
            t_span = math.radians(10.0)
            shove_gate = (1.0 - (tilt - t_lo).clamp_min(0.0) / t_span).clamp(0.0, 1.0).to(dtype=dtype)
            gate = gate * shove_gate
    # Release flat suspension/standstill lock on mountain_boulder_log when commanded forward
    # but blocked by a sharp log/boulder (|vx| < 0.35 m/s) so blind Student lifts legs & drives torque.
    on_bl = _terrain_type_mask(env, ("mountain_boulder_log",))
    if bool(on_bl.any()) and cmd.shape[1] >= 1:
        scene = getattr(env, "scene", None)
        robot = (scene.get("robot") if isinstance(scene, dict) else getattr(scene, "robot", None)) if scene is not None else None
        if robot is None and scene is not None and not isinstance(scene, dict):
            try:
                robot = scene["robot"]
            except Exception:
                robot = None
        lv_raw = getattr(getattr(robot, "data", None), "root_lin_vel_b", None) if robot is not None else None
        if lv_raw is not None:
            blocked_bl = on_bl & (cmd[:, 0] >= 0.30) & (tensor(lv_raw)[:, 0].abs() < 0.35)
            gate = torch.where(blocked_bl, torch.zeros_like(gate), gate)
    exempt_any, _, _ = _airborne_landing_exempt_mask(env, command_name)
    if exempt_any is not None:
        gate = torch.where(exempt_any, torch.zeros_like(gate), gate)
    return gate


def _resolve_wheel_contact_ids(sensor) -> list[int] | None:
    cache_attr = "_thunder_wheel_contact_ids"
    cached = getattr(sensor, cache_attr, None)
    if cached is not None:
        return cached
    bnames = getattr(sensor, "body_names", None)
    if bnames is not None:
        name_to_idx = {n: i for i, n in enumerate(bnames)}
        if all(w in name_to_idx for w in WHEEL_BODIES):
            ids = [name_to_idx[w] for w in WHEEL_BODIES]
            try:
                setattr(sensor, cache_attr, ids)
            except Exception:
                pass
            return ids
        foot_ids = [i for i, n in enumerate(bnames) if str(n).endswith("_foot_Link")]
        if len(foot_ids) == 4:
            try:
                setattr(sensor, cache_attr, foot_ids)
            except Exception:
                pass
            return foot_ids
    return None


def _update_and_get_airborne_state(
    env,
    sensor_cfg=None,
    force_threshold: float = 10.0,
    min_air_s: float = RAMP_LANDING_MIN_AIR_S,
    landing_window_s: float = RAMP_LANDING_WINDOW_S,
) -> dict | None:
    """Track per-env 4-wheel flight duration and post-flight compliant landing window (shared once per step)."""
    if not (hasattr(env, "num_envs") and hasattr(env, "device")):
        return None
    scene = getattr(env, "scene", None)
    sensors = getattr(scene, "sensors", None) if scene is not None else None
    if sensors is None:
        return None
    sname = sensor_cfg.name if sensor_cfg is not None else "contact_forces"
    sensor = sensors.get(sname) if isinstance(sensors, dict) else getattr(sensors, sname, None)
    if sensor is None:
        return None
    sdata = getattr(sensor, "data", None)
    if sdata is None:
        return None
    raw_f = getattr(sdata, "net_normal_forces_w", None)
    if raw_f is None:
        raw_f = getattr(sdata, "net_forces_w", None)
    if raw_f is None:
        return None
    f_all = tensor(raw_f)
    if f_all.ndim < 3 or f_all.shape[0] != int(env.num_envs):
        return None
    if sensor_cfg is not None:
        w_ids = sensor_cfg.body_ids
    else:
        w_ids = _resolve_wheel_contact_ids(sensor)
        if w_ids is None:
            if f_all.shape[1] == 4:
                w_ids = [0, 1, 2, 3]
            else:
                return None
    forces = f_all[:, w_ids, :].norm(dim=-1)
    dev = forces.device
    dt_t = forces.dtype
    n = forces.shape[0]
    step = getattr(env, "common_step_counter", None)
    state = getattr(env, "_thunder_airborne_state", None)
    if state is None or state["air_time"].shape[0] != n or state["air_time"].device != dev:
        state = {
            "step": None,
            "air_time": torch.zeros(n, device=dev, dtype=dt_t),
            "landing_timer": torch.zeros(n, device=dev, dtype=dt_t),
            "all4_air": torch.zeros(n, device=dev, dtype=torch.bool),
            "in_landing": torch.zeros(n, device=dev, dtype=torch.bool),
            "n_gnd": torch.full((n,), 4, device=dev, dtype=torch.long),
            "forces": forces,
            "drop_active": torch.zeros(n, device=dev, dtype=torch.bool),
        }
        try:
            env._thunder_airborne_state = state
        except Exception:
            pass
    if step is not None and state["step"] == step:
        return state
    if step is None and sensor_cfg is None and state["step"] is not None:
        return state

    step_dt = float(getattr(env, "step_dt", 0.02))
    ep_len = getattr(env, "episode_length_buf", None)
    prev_air = state["air_time"]
    prev_land = state["landing_timer"]
    prev_n_gnd = state["n_gnd"]
    if ep_len is not None:
        just_reset = (ep_len <= 0).to(device=dev)
        if bool(just_reset.any()):
            prev_air = torch.where(just_reset, torch.zeros_like(prev_air), prev_air)
            prev_land = torch.where(just_reset, torch.zeros_like(prev_land), prev_land)
            prev_n_gnd = torch.where(just_reset, torch.full_like(prev_n_gnd, 4), prev_n_gnd)

    grounded = forces >= float(force_threshold)
    n_gnd = grounded.sum(dim=1)
    all4_air = n_gnd == 0

    drop_timer = getattr(env, "_thunder_drop_reset_timer", None)
    if drop_timer is not None and drop_timer.shape[0] == n:
        if drop_timer.device != dev:
            drop_timer = drop_timer.to(device=dev, dtype=dt_t)
            env._thunder_drop_reset_timer = drop_timer
        drop_active = drop_timer > 0.0
        drop_timer.sub_(step_dt).clamp_(min=0.0)
    else:
        drop_active = torch.zeros(n, device=dev, dtype=torch.bool)

    on_ramp_t = _terrain_type_mask(env, DROP_LANDING_TERRAINS)
    ramp_crest_drop = torch.zeros(n, device=dev, dtype=torch.bool)
    if bool(on_ramp_t.any()):
        robot = scene.get("robot") if isinstance(scene, dict) else getattr(scene, "robot", None)
        if robot is None:
            try:
                robot = scene["robot"]
            except Exception:
                robot = None
        rdata = getattr(robot, "data", None) if robot is not None else None
        lv_w_raw = getattr(rdata, "root_lin_vel_w", None) if rdata is not None else None
        vz_w = tensor(lv_w_raw)[:, 2].to(device=dev, dtype=dt_t) if lv_w_raw is not None else torch.zeros(n, device=dev, dtype=dt_t)
        # On ramp_jump_drop, rolling off a 20-56 cm ledge can drop the front axle before the rear axle leaves
        # (all4_air < 0.08 s); arm landing compliance on >=20 ms 4-wheel air OR axle-drop descent (n_gnd<=2 & vz<-0.55).
        ramp_crest_drop = on_ramp_t & (
            ((~all4_air) & (prev_air >= 0.02))
            | ((prev_n_gnd <= 2) & (n_gnd >= 2) & (vz_w < -0.55))
        )

    just_landed = ((~all4_air) & ((prev_air >= float(min_air_s)) | (drop_active & (prev_air > 0.0)))) | ramp_crest_drop
    new_land = torch.where(
        just_landed,
        torch.full_like(prev_land, float(landing_window_s)),
        torch.where(all4_air, torch.zeros_like(prev_land), (prev_land - step_dt).clamp_min(0.0)),
    )
    new_air = torch.where(all4_air, prev_air + step_dt, torch.zeros_like(prev_air))

    state["air_time"] = new_air
    state["landing_timer"] = new_land
    state["all4_air"] = all4_air
    state["in_landing"] = new_land > 0.0
    state["n_gnd"] = n_gnd
    state["forces"] = forces
    state["drop_active"] = drop_active
    state["step"] = step if step is not None else ("__mock_step__" if sensor_cfg is not None else "__mock_init__")
    return state


def _airborne_landing_exempt_mask(
    env,
    command_name: str = "base_velocity",
    slope_min_speed_mps: float = 1.20,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    """Return (exempt_any, exempt_air, exempt_land) for ramp launches, fast slopes, and drop landings.

    Strictly False on normal grounded flat cruising, omni strafing, pure yaw, and all stairs
    so there is zero flat bunny-hop loophole and zero stair interference.
    """
    state = _update_and_get_airborne_state(env)
    if state is None:
        return None, None, None
    all4_air = state["all4_air"]
    in_landing = state["in_landing"]
    drop_active = state["drop_active"]
    n_gnd = state["n_gnd"]
    if not (bool(all4_air.any()) or bool(in_landing.any()) or bool((n_gnd <= 2).any())):
        return None, None, None
    on_ramp = _terrain_type_mask(env, DROP_LANDING_TERRAINS)
    on_gap = _terrain_type_mask(env, ("mountain_platform_gap",))
    on_slope = _terrain_type_mask(env, SLOPE_TERRAINS)
    on_flat_t = _terrain_type_mask(env, ("flat",))
    forces_now = state["forces"]
    front_air_gap = (
        on_gap
        & (forces_now[:, 0] < 10.0)
        & (forces_now[:, 1] < 10.0)
        & ((forces_now[:, 2] >= 10.0) | (forces_now[:, 3] >= 10.0))
    ) if forces_now.shape[1] >= 4 else torch.zeros_like(all4_air)
    on_fast_slope = torch.zeros_like(on_slope)
    if bool(on_slope.any()):
        fast = torch.zeros_like(on_slope)
        cmd_mgr = getattr(env, "command_manager", None)
        get_cmd = getattr(cmd_mgr, "get_command", None) if cmd_mgr is not None else None
        if callable(get_cmd):
            try:
                cmd = get_cmd(command_name)
                if cmd is not None and cmd.shape[1] >= 1:
                    fast = fast | (cmd[:, 0].abs() >= float(slope_min_speed_mps))
            except Exception:
                pass
        scene = getattr(env, "scene", None)
        robot = scene.get("robot") if isinstance(scene, dict) else getattr(scene, "robot", None)
        if robot is None and scene is not None:
            try:
                robot = scene["robot"]
            except Exception:
                robot = None
        lv_raw = getattr(getattr(robot, "data", None), "root_lin_vel_b", None) if robot is not None else None
        if lv_raw is not None:
            fast = fast | (tensor(lv_raw)[:, 0].abs() >= float(slope_min_speed_mps))
        on_fast_slope = on_slope & fast
    exempt_air = (all4_air & (on_ramp | on_fast_slope | (on_flat_t & drop_active))) | front_air_gap
    exempt_land = in_landing & (on_ramp | on_slope | on_flat_t)
    exempt_any = exempt_air | exempt_land
    if not bool(exempt_any.any()):
        return None, None, None
    return exempt_any, exempt_air, exempt_land


def flat_rolling_posture_l1(env, asset_cfg, command_name='base_velocity', flat_moving_scale=8.0,
                            stand_still_scale=10.0, slope_scale=1.0, stairs_down_scale=1.0,
                            stairs_up_scale=1.0,
                            stand_cmd_idxs=(0, 1, 2), l2_scale=0.0, pure_yaw_scale=None,
                            flat_lateral_scale=None, flat_lateral_min_vy=0.20,
                            arc_turn_scale=None,
                            flat_shove_tilt_deg=0.0, flat_shove_floor_scale=16.0,
                            flat_highspeed_scale=0.0, flat_highspeed_min_mps=1.0,
                            flat_highspeed_full_mps=2.0,
                            stairs_pitch_comp_front=0.0, stairs_pitch_comp_rear=0.0,
                            stairs_pitch_clamp_rad=0.62,
                            scree_scale=1.0, scree_pitch_comp_front=0.0, scree_pitch_comp_rear=0.0,
                            slope_pitch_comp_front=0.0, slope_pitch_comp_rear=0.0,
                            slope_pitch_clamp_rad=0.72,
                            flat_transient_scale=1.0,
                            emergency_pitch_deg=STAIRS_DOWN_EMERGENCY_PITCH_DEG):
    """Hold tight POSE on locally-flat ground (including stair approach pads >20 cm from steps),
    gravity-aligned upright X-pose on stairs & steep scree slopes, and relax smoothly during pure yaw,
    lateral strafe, active stair turns, flat shoves, and >40 deg emergency nose-dives."""
    robot = env.scene[asset_cfg.name]
    data = robot.data
    ids = tuple(asset_cfg.joint_ids)
    q = data.joint_pos.torch[:, ids]
    target = data.default_joint_pos.torch[:, ids]
    full_cmd = env.command_manager.get_command(command_name)
    cmd = full_cmd[:, list(stand_cmd_idxs)]
    standing = torch.linalg.vector_norm(cmd, dim=1) < 1.0e-3
    on_flat = _locally_flat_ground_mask(env)
    on_slope = _terrain_type_mask(env, SLOPE_TERRAINS) & (~on_flat)
    on_scree = _terrain_type_mask(env, SCREE_SLOPE_TERRAINS) & (~on_flat)
    on_stairs_down = _terrain_type_mask(env, STAIRS_DOWN_TERRAINS) & (~on_flat)
    on_stairs_up = _terrain_type_mask(env, STAIRS_UP_TERRAINS) & (~on_flat)
    grav_raw = getattr(data, 'projected_gravity_b', None)
    pitch = None
    if grav_raw is not None:
        g = tensor(grav_raw)
        down = (-g[:, 2]).clamp_min(1.0e-6)
        pitch = torch.atan2(g[:, 0], torch.hypot(g[:, 1], down))
        p_clamped = pitch.clamp(-float(stairs_pitch_clamp_rad), float(stairs_pitch_clamp_rad))

        def _pitch_comp_vec(tag: str, f_comp: float, r_comp: float):
            joint_names = getattr(robot, 'joint_names', None)
            cache = _robot_cache(robot)
            ckey = (tag, ids, tuple(joint_names) if joint_names is not None else None,
                    float(f_comp), float(r_comp), q.device, q.dtype)
            cvec = cache.get(ckey)
            if cvec is None:
                vec = [0.0] * len(ids)
                if joint_names is not None:
                    for k, idx in enumerate(ids):
                        jn = joint_names[idx]
                        if jn == 'fr_thigh_joint':
                            vec[k] = -float(f_comp)
                        elif jn == 'fl_thigh_joint':
                            vec[k] = +float(f_comp)
                        elif jn == 'rr_thigh_joint':
                            vec[k] = -float(r_comp)
                        elif jn == 'rl_thigh_joint':
                            vec[k] = +float(r_comp)
                cvec = q.new_tensor(vec)
                cache[ckey] = cvec
            return cvec

        if float(stairs_pitch_comp_front) != 0.0 or float(stairs_pitch_comp_rear) != 0.0:
            comp_vec = _pitch_comp_vec('stair_pitch_comp_v1', stairs_pitch_comp_front, stairs_pitch_comp_rear)
            on_stairs = on_stairs_down | on_stairs_up
            stair_target = target + p_clamped.unsqueeze(1) * comp_vec.unsqueeze(0)
            target = torch.where(on_stairs.unsqueeze(1), stair_target, target)
        if float(scree_pitch_comp_front) != 0.0 or float(scree_pitch_comp_rear) != 0.0:
            scomp_vec = _pitch_comp_vec('scree_pitch_comp_v1', scree_pitch_comp_front, scree_pitch_comp_rear)
            scree_target = target + p_clamped.unsqueeze(1) * scomp_vec.unsqueeze(0)
            target = torch.where(on_scree.unsqueeze(1), scree_target, target)
        if float(slope_pitch_comp_front) != 0.0 or float(slope_pitch_comp_rear) != 0.0:
            slp_vec = _pitch_comp_vec('slope_pitch_comp_v1', slope_pitch_comp_front, slope_pitch_comp_rear)
            p_slp = pitch.clamp(-float(slope_pitch_clamp_rad), float(slope_pitch_clamp_rad))
            slope_target = target + p_slp.unsqueeze(1) * slp_vec.unsqueeze(0)
            target = torch.where(on_slope.unsqueeze(1), slope_target, target)
    diff = q - target
    dev = diff.abs().sum(dim=1)
    if float(l2_scale) != 0.0:
        dev = dev + float(l2_scale) * diff.square().sum(dim=1)
    flat_scale = float(flat_moving_scale)
    slope_s = float(slope_scale)
    if float(flat_highspeed_scale) > flat_scale and full_cmd.shape[1] >= 2:
        lin_spd = torch.linalg.vector_norm(full_cmd[:, :2], dim=1)
        span = max(float(flat_highspeed_full_mps) - float(flat_highspeed_min_mps), 1.0e-3)
        hs_t = ((lin_spd - float(flat_highspeed_min_mps)) / span).clamp(0.0, 1.0)
        flat_scale_base = flat_scale + (float(flat_highspeed_scale) - flat_scale) * hs_t
    else:
        flat_scale_base = torch.full_like(dev, flat_scale)
    alpha_lat, alpha_yaw, _, _, _ = _omni_relax_alphas(
        env, command_name, lat_lo=max(0.05, float(flat_lateral_min_vy) - 0.12),
        lat_hi=max(float(flat_lateral_min_vy), 0.12), dtype=dev.dtype
    )
    flat_scale_t = flat_scale_base
    slope_scale_t = torch.full_like(dev, slope_s)
    if pitch is not None and (float(slope_pitch_comp_front) != 0.0 or float(slope_pitch_comp_rear) != 0.0):
        p_fade = (1.0 - (pitch.abs() - math.radians(26.0)).clamp_min(0.0) / math.radians(12.0)).clamp(0.0, 1.0)
        slope_scale_t = slope_scale_t * (0.45 + 0.55 * p_fade)
    scree_scale_t = torch.full_like(dev, float(scree_scale))
    stand_scale_t = torch.full_like(dev, float(stand_still_scale))
    if pure_yaw_scale is not None:
        py_t = torch.full_like(flat_scale_t, float(pure_yaw_scale))
        flat_scale_t = flat_scale_t + alpha_yaw * (py_t - flat_scale_t)
        slope_scale_t = slope_scale_t + alpha_yaw * (py_t - slope_scale_t)
        scree_scale_t = scree_scale_t + alpha_yaw * (torch.minimum(scree_scale_t, py_t) - scree_scale_t)
        stand_scale_t = stand_scale_t + alpha_yaw * (py_t - stand_scale_t)
    if flat_lateral_scale is not None and full_cmd.shape[1] >= 2:
        lat_t = torch.full_like(flat_scale_t, float(flat_lateral_scale))
        flat_scale_t = flat_scale_t + alpha_lat * (torch.minimum(flat_scale_t, lat_t) - flat_scale_t)
        slope_scale_t = slope_scale_t + alpha_lat * (torch.minimum(slope_scale_t, lat_t) - slope_scale_t)
        scree_scale_t = scree_scale_t + alpha_lat * (torch.minimum(scree_scale_t, lat_t) - scree_scale_t)
        stand_scale_t = stand_scale_t + alpha_lat * (torch.minimum(stand_scale_t, lat_t) - stand_scale_t)
    if arc_turn_scale is not None and full_cmd.shape[1] >= 3:
        alpha_arc = _arc_turn_relax_alpha(env, command_name, dtype=dev.dtype)
        arc_t = torch.full_like(flat_scale_t, float(arc_turn_scale))
        flat_scale_t = flat_scale_t + alpha_arc * (torch.minimum(flat_scale_t, arc_t) - flat_scale_t)
    if float(flat_shove_tilt_deg) > 0.0 and grav_raw is not None:
        g_s = tensor(grav_raw)
        tilt_s = torch.atan2(torch.hypot(g_s[:, 0], g_s[:, 1]), (-g_s[:, 2]).clamp_min(1.0e-6))
        shove_g = (1.0 - (tilt_s - math.radians(float(flat_shove_tilt_deg))).clamp_min(0.0) / math.radians(10.0)).clamp(0.0, 1.0)
        flr = torch.minimum(flat_scale_t, torch.full_like(flat_scale_t, float(flat_shove_floor_scale)))
        flat_scale_t = flr + (flat_scale_t - flr) * shove_g
        s_flr = torch.minimum(stand_scale_t, torch.full_like(stand_scale_t, float(flat_shove_floor_scale)))
        stand_scale_t = s_flr + (stand_scale_t - s_flr) * shove_g
    sd_scale_val = float(stairs_down_scale)
    if sd_scale_val > 1.0 and full_cmd.shape[1] >= 3:
        sd_turning = full_cmd[:, 2].abs() >= 0.25
        sd_scale_t = torch.where(sd_turning, 1.0, sd_scale_val)
    else:
        sd_scale_t = torch.full_like(dev, sd_scale_val)
    if sd_scale_val > 1.0 and pitch is not None and float(emergency_pitch_deg) > 0.0:
        p_lo = math.radians(float(emergency_pitch_deg))
        emerg_gate = (1.0 - (pitch.abs() - p_lo).clamp_min(0.0) / math.radians(14.0)).clamp(0.0, 1.0)
        sd_scale_t = 1.0 + (sd_scale_t - 1.0) * emerg_gate
    su_scale_val = float(stairs_up_scale)
    if su_scale_val > 1.0 and full_cmd.shape[1] >= 3:
        su_turning = full_cmd[:, 2].abs() >= 0.25
        su_scale_t = torch.where(su_turning, 1.0, su_scale_val)
    else:
        su_scale_t = torch.full_like(dev, su_scale_val)
    scale = torch.where(
        on_flat & standing, stand_scale_t,
        torch.where(
            on_flat, flat_scale_t,
            torch.where(
                on_slope, slope_scale_t,
                torch.where(
                    on_scree, scree_scale_t,
                    torch.where(
                        on_stairs_down, sd_scale_t,
                        torch.where(on_stairs_up, su_scale_t, 1.0),
                    ),
                ),
            ),
        ),
    )
    if float(flat_transient_scale) > 1.0:
        on_tr = _transient_active_mask(env, command_name)
        if on_tr is not None:
            tr_gate = _flat_rolling_lock_gate(
                env, command_name, max_vy_mps=FLAT_ROLLING_LOCK_MAX_VY_MPS,
                shove_tilt_deg=flat_shove_tilt_deg, dtype=scale.dtype
            )
            if tr_gate is not None:
                tr_eff = tr_gate * on_tr.to(dtype=scale.dtype)
                tr_target = float(flat_moving_scale) * float(flat_transient_scale)
                scale = scale + tr_eff * (torch.maximum(scale, torch.full_like(scale, tr_target)) - scale)
    exempt_any, exempt_air, exempt_land = _airborne_landing_exempt_mask(env, command_name)
    if exempt_any is not None:
        scale = torch.where(exempt_any, torch.zeros_like(scale), scale)
    return scale * dev


def flat_orientation_l2(
    env,
    l1_scale: float = 0.0,
    deadband_rad: float = 0.0,
    shove_tilt_deg: float = 0.0,
    command_name: str = 'base_velocity',
    stand_level_scale: float = 1.0,
):
    """Penalize chassis pitch/roll (gx^2 + gy^2, plus optional L1 gimbal pull above deadband) strictly on local flat."""
    g = env.scene['robot'].data.projected_gravity_b.torch
    tilt_sq = g[:, 0].square() + g[:, 1].square()
    cost = tilt_sq
    tilt_norm = None
    tilt_ang = None
    if float(l1_scale) > 0.0:
        tilt_norm = torch.hypot(g[:, 0], g[:, 1])
        l1_exc = (tilt_norm - float(deadband_rad)).clamp_min(0.0)
        l1_term = float(l1_scale) * l1_exc
        if float(shove_tilt_deg) > 0.0:
            tilt_ang = torch.atan2(tilt_norm, (-g[:, 2]).clamp_min(1.0e-6))
            shove_gate = (
                1.0 - (tilt_ang - math.radians(float(shove_tilt_deg))).clamp_min(0.0) / math.radians(10.0)
            ).clamp(0.0, 1.0)
            l1_term = l1_term * shove_gate
        cost = cost + l1_term
    if float(stand_level_scale) > 1.0:
        settle_a, _ = _stand_settle_alpha(
            env, command_name, v_full=0.10, v_zero=0.35, shove_tilt_deg=shove_tilt_deg, dtype=cost.dtype
        )
        if settle_a is not None:
            cost = cost * (1.0 + (float(stand_level_scale) - 1.0) * settle_a)
    out = torch.where(_locally_flat_ground_mask(env), cost, 0.0)
    exempt_any, _, _ = _airborne_landing_exempt_mask(env)
    if exempt_any is not None:
        out = torch.where(exempt_any, 0.20 * out, out)
    return out


def smooth_terrain_leg_vel_l2(env, asset_cfg, smooth_scale=20.0,
                              smooth_terrains=SMOOTH_ROLLING_TERRAINS, max_penalty=500.0,
                              command_name='base_velocity', pure_yaw_scale=None,
                              flat_only_scale=None, flat_lateral_min_vy=FLAT_ROLLING_LOCK_MAX_VY_MPS,
                              flat_lateral_scale=None, flat_lateral_relax_min_vy=0.20,
                              flat_transient_scale=1.0,
                              shove_tilt_deg=FLAT_ROLLING_LOCK_SHOVE_TILT_DEG):
    """Damp oscillatory leg pumping strongly on flat/slopes while staying light on stairs/boxes, pure yaw, & lateral strafe.

    When ``flat_only_scale`` is set, applies an extra calm-suspension damping lock strictly on locally-flat
    standing/rolling/start/stop/braking (including stair approach pads >20 cm from steps; releasing on
    slopes, steps, pure yaw, lateral strafe, and shoves). When ``flat_lateral_scale`` is set, relaxes
    smooth-terrain leg-vel damping during active lateral/diagonal strafing (``|cmd_vy| >= flat_lateral_relax_min_vy``)
    so wheels can lift & sidestep freely at 0.6-1.0 m/s.
    """
    data = env.scene[asset_cfg.name].data
    vel_sq = data.joint_vel.torch[:, asset_cfg.joint_ids].square().sum(dim=1).clamp(max=float(max_penalty))
    on_smooth = _terrain_type_mask(env, smooth_terrains)
    s_scale = torch.full_like(vel_sq, float(smooth_scale))
    if flat_only_scale is not None and float(flat_only_scale) != float(smooth_scale):
        gate = _flat_rolling_lock_gate(
            env, command_name, max_vy_mps=flat_lateral_min_vy, shove_tilt_deg=shove_tilt_deg, dtype=vel_sq.dtype
        )
        if gate is not None:
            on_smooth = on_smooth | (gate > 0.0)
            eff_flat = torch.full_like(vel_sq, float(flat_only_scale))
            if float(flat_transient_scale) > 1.0:
                on_tr = _transient_active_mask(env, command_name)
                if on_tr is not None:
                    eff_flat = torch.where(on_tr, eff_flat * float(flat_transient_scale), eff_flat)
            s_scale = float(smooth_scale) + (eff_flat - float(smooth_scale)) * gate
    if (flat_lateral_scale is not None or pure_yaw_scale is not None) and getattr(env, 'command_manager', None) is not None:
        alpha_lat, alpha_yaw, cmd_lat, _, _ = _omni_relax_alphas(
            env, command_name,
            lat_lo=max(0.05, float(flat_lateral_relax_min_vy) - 0.12),
            lat_hi=max(float(flat_lateral_relax_min_vy), 0.12),
            dtype=s_scale.dtype,
        )
        if flat_lateral_scale is not None and cmd_lat is not None and cmd_lat.shape[1] >= 2:
            lat_eff = alpha_lat * on_smooth.to(dtype=s_scale.dtype)
            lat_tgt = torch.minimum(s_scale, torch.full_like(s_scale, float(flat_lateral_scale)))
            s_scale = s_scale + lat_eff * (lat_tgt - s_scale)
        if pure_yaw_scale is not None:
            py_tgt = torch.full_like(s_scale, float(pure_yaw_scale))
            s_scale = s_scale + alpha_yaw * (py_tgt - s_scale)
    exempt_any, _, _ = _airborne_landing_exempt_mask(env, command_name)
    if exempt_any is not None:
        s_scale = torch.where(exempt_any, torch.minimum(s_scale, torch.full_like(s_scale, 1.0)), s_scale)
    return torch.where(on_smooth, s_scale, torch.ones_like(s_scale)) * vel_sq


def smooth_leg_symmetry_l2(env, asset_cfg, command_name='base_velocity', lateral_cmd_idxs=(1, 2),
                           lateral_std=0.35, smooth_terrains=SMOOTH_ROLLING_TERRAINS,
                           slope_scale=1.0, stairs_down_scale=0.0, stairs_up_scale=0.0, scree_scale=0.0, max_penalty=4.0, pure_yaw_min_gate=0.0,
                           pure_yaw_diag_scale=0.0, lateral_diag_scale=0.0, lateral_diag_min_vy=0.20,
                           flat_highspeed_min_gate=0.0,
                           flat_highspeed_min_speed_mps=1.0, flat_highspeed_max_vy_mps=0.25,
                           l1_scale=0.0):
    """Penalize L/R sagittal asymmetry ((q_R + q_L)^2) on flat and smooth slopes.

    Relaxes smoothly (velocity-aware) during lateral strafing, pure yaw, and stopping transients,
    enforces diagonal-pair equality ``(q_FR - q_RL)^2 + (q_FL - q_RR)^2`` during pure yaw, and
    when ``lateral_diag_scale > 0`` enforces sign-correct lateral diagonal synchronization:
    ``(q_FR - q_RL)^2 + (q_FL - q_RR)^2`` on thigh/calf and ``(dq_FR_hip + dq_RL_hip)^2 + (dq_FL_hip + dq_RR_hip)^2``
    on hips (since FR/RL hips rotate with opposite URDF sign when both legs swing +Y together).
    """
    robot = env.scene[asset_cfg.name]
    data = robot.data
    ids = tuple(asset_cfg.joint_ids)
    q = data.joint_pos.torch
    joint_names = getattr(robot, 'joint_names', None)
    cache = _robot_cache(robot)
    ckey = ('sym_pairs_v3', ids, tuple(joint_names) if joint_names is not None else None, q.device)
    pair = cache.get(ckey)
    if pair is None:
        right_ids, left_ids = [], []
        diag_a_ids, diag_b_ids, diag_is_hip = [], [], []
        if joint_names is not None:
            by_name = {joint_names[idx]: idx for idx in ids}
            for idx in ids:
                name = joint_names[idx]
                if name.startswith('fr_'):
                    mate = by_name.get('fl_' + name[3:])
                    dmate = by_name.get('rl_' + name[3:])
                elif name.startswith('rr_'):
                    mate = by_name.get('rl_' + name[3:])
                    dmate = None
                elif name.startswith('fl_'):
                    mate = None
                    dmate = by_name.get('rr_' + name[3:])
                else:
                    mate = None
                    dmate = None
                if mate is not None:
                    right_ids.append(idx)
                    left_ids.append(mate)
                if dmate is not None:
                    diag_a_ids.append(idx)
                    diag_b_ids.append(dmate)
                    diag_is_hip.append(name.endswith('_hip_joint'))
        if not right_ids:
            if len(ids) == 12:
                right_ids = list(ids[0:3]) + list(ids[6:9])
                left_ids = list(ids[3:6]) + list(ids[9:12])
            elif len(ids) % 2 == 0:
                right_ids = list(ids[0::2])
                left_ids = list(ids[1::2])
        if not diag_a_ids and len(ids) == 12:
            diag_a_ids = list(ids[0:3]) + list(ids[3:6])
            diag_b_ids = list(ids[9:12]) + list(ids[6:9])
            diag_is_hip = [True, False, False, True, False, False]
        pair = (
            torch.tensor(right_ids, device=q.device, dtype=torch.long),
            torch.tensor(left_ids, device=q.device, dtype=torch.long),
            torch.tensor(diag_a_ids, device=q.device, dtype=torch.long),
            torch.tensor(diag_b_ids, device=q.device, dtype=torch.long),
            torch.tensor(diag_is_hip, device=q.device, dtype=torch.bool),
        )
        cache[ckey] = pair
    right_t, left_t, diag_a_t, diag_b_t, diag_hip_t = pair
    diff_lr = q.index_select(1, right_t) + q.index_select(1, left_t)
    asym_sq = diff_lr.square().sum(dim=1).clamp(max=float(max_penalty))
    if float(l1_scale) > 0.0:
        asym_smooth = (asym_sq + float(l1_scale) * diff_lr.abs().sum(dim=1)).clamp(max=float(max_penalty))
    else:
        asym_smooth = asym_sq
    full_cmd, eff_vy, eff_wz, _ = _effective_omni_motion(env, command_name)
    if tuple(lateral_cmd_idxs) == (1, 2) and full_cmd.shape[1] >= 3:
        lat_sq = eff_vy.square() + (0.5 * eff_wz).square()
    else:
        cmd = full_cmd[:, list(lateral_cmd_idxs)]
        lat_sq = (
            cmd[:, 0].square() + (0.5 * cmd[:, 1]).square()
            if cmd.shape[1] == 2
            else cmd.square().sum(dim=1)
        )
    lat_gate = torch.exp(-lat_sq / (float(lateral_std) ** 2))
    if full_cmd.shape[1] >= 3:
        alpha_arc = _arc_turn_relax_alpha(env, command_name, dtype=lat_gate.dtype)
        lat_gate = lat_gate * (1.0 - 0.85 * alpha_arc)
        _, alpha_yaw_sym, _, _, _ = _omni_relax_alphas(env, command_name, dtype=lat_gate.dtype)
        lat_gate = lat_gate * (1.0 - alpha_yaw_sym)
    if float(flat_highspeed_min_gate) > 0.0 and full_cmd.shape[1] >= 2:
        on_flat_sym = _terrain_type_mask(env, ('flat',))
        lin_spd = torch.linalg.vector_norm(full_cmd[:, :2], dim=1)
        hs_ramp = ((lin_spd - float(flat_highspeed_min_speed_mps) * 0.8) / max(float(flat_highspeed_min_speed_mps) * 0.6, 0.1)).clamp(0.0, 1.0)
        not_strafing = eff_vy < float(flat_highspeed_max_vy_mps)
        if full_cmd.shape[1] >= 3:
            not_strafing = not_strafing & (eff_wz < 0.15)
        hs_floor = torch.where(on_flat_sym & not_strafing, float(flat_highspeed_min_gate) * hs_ramp, 0.0)
        lat_gate = torch.maximum(lat_gate, hs_floor)
    pure_yaw = None
    if (float(pure_yaw_min_gate) > 0.0 or float(pure_yaw_diag_scale) > 0.0 or float(lateral_diag_scale) > 0.0) and full_cmd.shape[1] >= 3:
        pure_yaw = (torch.linalg.vector_norm(full_cmd[:, :2], dim=1) < 0.25) & (full_cmd[:, 2].abs() > 0.15)
        if float(pure_yaw_min_gate) > 0.0:
            lat_gate = torch.where(pure_yaw, lat_gate.clamp_min(float(pure_yaw_min_gate)), lat_gate)
    total_asym = lat_gate * asym_smooth
    if float(pure_yaw_diag_scale) > 0.0 and pure_yaw is not None and diag_a_t.numel() > 0:
        diag_sq = (q.index_select(1, diag_a_t) - q.index_select(1, diag_b_t)).square().sum(dim=1).clamp(max=float(max_penalty))
        total_asym = (total_asym + torch.where(pure_yaw, float(pure_yaw_diag_scale) * diag_sq, 0.0)).clamp(max=float(max_penalty))
    if float(lateral_diag_scale) > 0.0 and full_cmd.shape[1] >= 2 and diag_a_t.numel() > 0:
        is_lat_diag = full_cmd[:, 1].abs() >= float(lateral_diag_min_vy)
        if pure_yaw is not None:
            is_lat_diag = is_lat_diag & (~pure_yaw)
        q_a = q.index_select(1, diag_a_t)
        q_b = q.index_select(1, diag_b_t)
        def_attr = getattr(data, 'default_joint_pos', None)
        if def_attr is not None:
            q_def = tensor(def_attr)
            dq_a = q_a - q_def.index_select(1, diag_a_t)
            dq_b = q_b - q_def.index_select(1, diag_b_t)
        else:
            dq_a, dq_b = q_a, q_b
        # Thigh/calf move in same URDF sign (FR-RL == 0); hips move in opposite URDF sign when both swing +Y (dFR+dRL == 0).
        diff_tc = (q_a - q_b).square()
        diff_hip = (dq_a + dq_b).square()
        if full_cmd.shape[1] >= 3:
            wz_fade = torch.exp(-(full_cmd[:, 2] / 0.35).square()).unsqueeze(1)
            diff_hip = diff_hip * wz_fade
        lat_diag_sq = torch.where(diag_hip_t.unsqueeze(0), diff_hip, diff_tc).sum(dim=1).clamp(max=float(max_penalty))
        total_asym = (total_asym + torch.where(is_lat_diag, float(lateral_diag_scale) * lat_diag_sq, 0.0)).clamp(max=float(max_penalty))
    on_local_flat = _locally_flat_ground_mask(env)
    on_smooth = _terrain_type_mask(env, smooth_terrains) | on_local_flat
    if float(slope_scale) != 1.0:
        on_slope = on_smooth & (~on_local_flat) & _terrain_type_mask(env, SLOPE_TERRAINS)
        terrain_scale = torch.where(on_slope, float(slope_scale), torch.where(on_smooth, 1.0, 0.0))
    else:
        terrain_scale = on_smooth.float()
    out = terrain_scale * total_asym
    if float(stairs_down_scale) > 0.0:
        on_sd = (~on_smooth) & _terrain_type_mask(env, STAIRS_DOWN_TERRAINS)
        out = torch.where(on_sd, float(stairs_down_scale) * (lat_gate * asym_sq), out)
    if float(stairs_up_scale) > 0.0:
        on_su = (~on_smooth) & _terrain_type_mask(env, STAIRS_UP_TERRAINS)
        out = torch.where(on_su, float(stairs_up_scale) * (lat_gate * asym_sq), out)
    if float(scree_scale) > 0.0:
        on_sc = (~on_smooth) & _terrain_type_mask(env, SCREE_SLOPE_TERRAINS)
        out = torch.where(on_sc, float(scree_scale) * (lat_gate * asym_sq), out)
    return out


def smooth_terrain_wheel_airborne(env, sensor_cfg, force_threshold=10.0,
                                  smooth_terrains=SMOOTH_ROLLING_TERRAINS, slope_scale=1.0,
                                  stairs_down_scale=0.0, crossfall_scale=0.0,
                                  crossfall_terrains=CROSSFALL_TERRAINS,
                                  command_name='base_velocity', pure_yaw_allow_air_wheels=0.0,
                                  lateral_allow_air_wheels=0.0, lateral_min_vy=0.20,
                                  flat_arc_allow_air_wheels=0.0,
                                  flat_stand_scale=1.0,
                                  flat_stand_vel_std=FLAT_STAND_WHEEL_AIR_VEL_STD):
    """Count airborne wheels (< force_threshold) on flat (1x, or ``flat_stand_scale`` when stopped), slopes, crossfall, and stairs_down.

    When ``pure_yaw_allow_air_wheels > 0``, allows up to that many lifted wheels (e.g. 2 for diagonal trot)
    during flat/pitched pure-yaw spins while still penalizing 3-4 wheel hopping and keeping straight cruise pinned.
    When ``lateral_allow_air_wheels > 0``, likewise allows diagonal-trot wheel lifting during active lateral/diagonal
    strafing (``|cmd_vy| >= lateral_min_vy``) so wheeled-legged robots can step sideways cleanly at 0.6-1.0 m/s.
    When ``flat_stand_scale > 1.0``, smoothly ramps up to ``flat_stand_scale`` on flat standing commands
    (``||cmd|| < 0.05``) as ground speed approaches zero, forcing quiet wheel micro-roll stress relief
    instead of post-e-stop diagonal stepping.
    """
    forces = tensor(env.scene.sensors[sensor_cfg.name].data.net_normal_forces_w)[:, sensor_cfg.body_ids].norm(dim=-1)
    airborne = (forces < float(force_threshold)).float().sum(dim=1)
    on_local_flat = _locally_flat_ground_mask(env)
    on_smooth = _terrain_type_mask(env, smooth_terrains) | on_local_flat
    on_slope = _terrain_type_mask(env, SLOPE_TERRAINS) & (~on_local_flat)
    on_stairs_down = _terrain_type_mask(env, STAIRS_DOWN_TERRAINS) & (~on_local_flat)
    if float(crossfall_scale) != 0.0:
        on_crossfall = _terrain_type_mask(env, crossfall_terrains)
    else:
        on_crossfall = torch.zeros_like(on_smooth)
    omni_alpha_max = torch.zeros_like(airborne)
    if (
        (
            float(pure_yaw_allow_air_wheels) > 0.0
            or float(lateral_allow_air_wheels) > 0.0
            or float(flat_arc_allow_air_wheels) > 0.0
        )
        and getattr(env, 'command_manager', None) is not None
    ):
        alpha_lat, alpha_yaw, cmd_all, _, _ = _omni_relax_alphas(
            env, command_name,
            lat_lo=max(0.05, float(lateral_min_vy) - 0.12),
            lat_hi=max(float(lateral_min_vy), 0.12),
            dtype=airborne.dtype,
        )
        omni_alpha_max = torch.maximum(alpha_lat, alpha_yaw)
        allow_n = torch.zeros_like(airborne)
        if float(pure_yaw_allow_air_wheels) > 0.0:
            py_smooth_allow = torch.where(
                on_smooth | on_crossfall,
                float(pure_yaw_allow_air_wheels) * alpha_yaw,
                torch.zeros_like(allow_n),
            )
            py_sd_allowed = on_stairs_down & (_pure_yaw_cmd_mask(env, command_name) | (cmd_all[:, 2].abs() >= 0.35))
            allow_n = torch.where(py_sd_allowed, torch.full_like(allow_n, float(pure_yaw_allow_air_wheels)), py_smooth_allow)
        if float(lateral_allow_air_wheels) > 0.0 and cmd_all.shape[1] >= 2:
            lat_allow = torch.where(
                on_smooth | on_crossfall,
                float(lateral_allow_air_wheels) * alpha_lat,
                torch.zeros_like(allow_n),
            )
            allow_n = torch.maximum(allow_n, lat_allow)
        if float(flat_arc_allow_air_wheels) > 0.0 and cmd_all.shape[1] >= 3:
            alpha_arc = _arc_turn_relax_alpha(env, command_name, dtype=airborne.dtype)
            arc_allow = torch.where(
                on_smooth | on_crossfall,
                float(flat_arc_allow_air_wheels) * alpha_arc,
                torch.zeros_like(allow_n),
            )
            allow_n = torch.maximum(allow_n, arc_allow)
        airborne = (airborne - allow_n).clamp_min(0.0)
    flat_scale = torch.ones_like(airborne)
    if float(flat_stand_scale) != 1.0 and getattr(env, 'command_manager', None) is not None:
        on_flat = on_local_flat
        cmd = env.command_manager.get_command(command_name)
        standing = torch.linalg.vector_norm(cmd, dim=1) < 0.05
        v_gate = torch.ones_like(airborne)
        if float(flat_stand_vel_std) > 0.0:
            robot = env.scene["robot"] if isinstance(env.scene, dict) else getattr(env.scene, "robot", None)
            if robot is None:
                try:
                    robot = env.scene["robot"]
                except Exception:
                    robot = None
            rdata = getattr(robot, "data", None)
            if rdata is not None and getattr(rdata, "root_lin_vel_b", None) is not None:
                v_sq = tensor(rdata.root_lin_vel_b)[:, :2].square().sum(dim=1)
                v_gate = torch.exp(-v_sq / (float(flat_stand_vel_std) ** 2)).to(airborne.dtype)
        # Smoothly hand off flat_stand_scale after omni stop deceleration instead of slamming 5x on frame 1.
        stand_mult = 1.0 + (float(flat_stand_scale) - 1.0) * v_gate * (1.0 - omni_alpha_max)
        flat_scale = torch.where(on_flat & standing, stand_mult, flat_scale)
    scale = torch.where(
        on_slope,
        float(slope_scale),
        torch.where(
            on_smooth,
            flat_scale,
            torch.where(
                on_crossfall,
                float(crossfall_scale),
                torch.where(on_stairs_down, float(stairs_down_scale), 0.0),
            ),
        ),
    )
    exempt_any, _, _ = _airborne_landing_exempt_mask(env, command_name)
    if exempt_any is not None:
        scale = torch.where(exempt_any, torch.zeros_like(scale), scale)
    return scale * airborne


class PureYawTrotRhythm(ManagerTermBase):
    """Unified speed-coupled diagonal trot rhythm for flat/slope pure-yaw, lateral/diagonal strafe, and stair yaw.

    On flat & smooth slopes (``~on_stairs``), couples stride frequency ``f*(u) = 1.70 -> 2.90 Hz``,
    duty factor ``63% -> 51%`` (``T_air*(u) = (1-duty*)/f*``), and wheel lift ``3.5 -> 6.5 cm``
    (capped ``8.5 cm``) monotonically to normalized omni demand ``u = clip((max(|vy|/1.0, |wz|/2.0) - 0.20) / 0.80, 0, 1)``.
    Rewards:
      1. Exact full stride period ``dt_stride ~ 1/f*(u)`` (stops slow-speed 3.1 Hz micro-shuffling & high-speed >3 Hz jitter);
      2. Exact half-cycle diagonal alternation ``dt_opp ~ 0.5/f*(u)`` (locks FR+RL <-> FL+RR 180-deg phase);
      3. Diagonal pair landing sync (<= 40 ms between FR & RL or FL & RR touchdowns);
      4. Synchronized diagonal pair wheel lift ``h*(u)`` + 50:50 L/R balance EMA.
    Stair pure-yaw & moving-stair-turn behavior remains unchanged (14-22 cm riser clearance).
    """

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        n = int(env.num_envs)
        dev = env.device
        self.diag_ema = torch.full((n,), 0.5, device=dev, dtype=torch.float32)
        self.pair_lift_ema = torch.full((n, 2), 0.5, device=dev, dtype=torch.float32)
        self.peak_lift = torch.zeros((n, 4), device=dev, dtype=torch.float32)
        self.sim_time = torch.zeros(n, device=dev, dtype=torch.float32)
        self.last_td_time = torch.full((n, 4), -10.0, device=dev, dtype=torch.float32)
        self.last_pair_td_time = torch.full((n, 2), -10.0, device=dev, dtype=torch.float32)

    def reset(self, env_ids=None):
        ids = env_indices(env_ids, self.diag_ema.shape[0], self.diag_ema.device)
        self.diag_ema[ids] = 0.5
        self.pair_lift_ema[ids] = 0.5
        self.peak_lift[ids] = 0.0
        self.sim_time[ids] = 0.0
        self.last_td_time[ids] = -10.0
        self.last_pair_td_time[ids] = -10.0

    def __call__(
        self,
        env,
        asset_cfg,
        sensor_cfg,
        command_name: str = "base_velocity",
        force_threshold: float = 10.0,
        min_yaw_cmd: float = PURE_YAW_MIN_CMD_RAD_S,
        max_lin_cmd: float = PURE_YAW_MAX_LIN_CMD_MPS,
        target_air_time_s: float = PURE_YAW_TARGET_AIR_TIME_S,
        air_time_half_width_s: float = PURE_YAW_AIR_TIME_HALF_WIDTH_S,
        target_lift_m: float = PURE_YAW_TARGET_LIFT_M,
        smooth_terrains: tuple[str, ...] = ("flat",) + SLOPE_TERRAINS + CROSSFALL_TERRAINS + STAIRS_UP_TERRAINS + STAIRS_DOWN_TERRAINS,
        stair_min_wz: float = PURE_YAW_STAIR_MIN_WZ_RAD_S,
        stair_scale: float = PURE_YAW_STAIR_SCALE,
        slope_scale: float = PURE_YAW_SLOPE_SCALE,
        stair_target_lift_m: float = PURE_YAW_STAIR_TARGET_LIFT_M,
        stair_max_lift_m: float = PURE_YAW_STAIR_MAX_LIFT_M,
        stair_moving_scale: float = PURE_YAW_STAIR_MOVING_SCALE,
        stair_moving_min_cmd: float = 0.25,
        stair_lat_scale: float = 0.0,
        lateral_scale: float = 0.0,
        min_lat_cmd: float = OMNI_TROT_MIN_VY_MPS,
        min_freq_hz: float = OMNI_TROT_MIN_FREQ_HZ,
        max_freq_hz: float = OMNI_TROT_MAX_FREQ_HZ,
        min_duty: float = OMNI_TROT_MIN_DUTY,
        max_duty: float = OMNI_TROT_MAX_DUTY,
        min_lift_m: float = OMNI_TROT_MIN_LIFT_M,
        max_lift_m: float = OMNI_TROT_MAX_LIFT_M,
        lift_cap_m: float = OMNI_TROT_LIFT_CAP_M,
        period_std_frac: float = OMNI_TROT_PERIOD_STD_FRAC,
        phase_std_frac: float = OMNI_TROT_PHASE_STD_FRAC,
        pair_sync_max_s: float = OMNI_TROT_PAIR_SYNC_MAX_S,
        over_freq_penalty: float = 0.0,
    ) -> torch.Tensor:
        ep_len = getattr(env, "episode_length_buf", None)
        if ep_len is not None:
            just_reset = ep_len <= 1
            if bool(just_reset.any()):
                self.diag_ema = torch.where(just_reset, torch.full_like(self.diag_ema, 0.5), self.diag_ema)
                self.pair_lift_ema = torch.where(just_reset.unsqueeze(1), torch.full_like(self.pair_lift_ema, 0.5), self.pair_lift_ema)
                self.peak_lift = torch.where(just_reset.unsqueeze(1), torch.zeros_like(self.peak_lift), self.peak_lift)
                self.sim_time = torch.where(just_reset, torch.zeros_like(self.sim_time), self.sim_time)
                self.last_td_time = torch.where(just_reset.unsqueeze(1), torch.full_like(self.last_td_time, -10.0), self.last_td_time)
                self.last_pair_td_time = torch.where(just_reset.unsqueeze(1), torch.full_like(self.last_pair_td_time, -10.0), self.last_pair_td_time)

        step_dt = float(getattr(env, "step_dt", 0.02))
        self.sim_time = self.sim_time + step_dt

        cmd = env.command_manager.get_command(command_name)
        pure_yaw = _pure_yaw_cmd_mask(env, command_name, max_lin_cmd=max_lin_cmd, min_yaw_cmd=min_yaw_cmd)
        on_allowed = _terrain_type_mask(env, smooth_terrains)
        on_stairs = _terrain_type_mask(env, STAIRS_UP_TERRAINS + STAIRS_DOWN_TERRAINS)
        on_pitched_smooth = _terrain_type_mask(env, SLOPE_TERRAINS + CROSSFALL_TERRAINS) & (~on_stairs)
        robot_data = env.scene[asset_cfg.name].data
        wz = tensor(robot_data.root_ang_vel_b)[:, 2]
        cmd_mag = cmd[:, 2].abs()
        signed_wz = wz * torch.sign(cmd[:, 2])
        moving_stair_yaw = (
            on_stairs & (~pure_yaw) & (cmd_mag >= float(stair_moving_min_cmd)) & (float(stair_moving_scale) > 0.0)
        )
        high_yaw_flat = cmd_mag >= 1.75
        # v0.0.19u: Break the 0.3-0.6 rad/s standstill-vs-trot catch-22! Any non-wrong-sign flat pure-yaw
        # command (>=0.20 rad/s) earns a 0.18 bootstrap for lifting cleanly in diagonal cadence (0 if wrong-sign).
        spinning_flat = (signed_wz > -0.05) & (cmd_mag >= float(min_yaw_cmd))
        yaw_active = (on_allowed & pure_yaw & (on_stairs | on_pitched_smooth | spinning_flat)) | moving_stair_yaw

        raw_track = (signed_wz / cmd_mag.clamp_min(0.20)).clamp(0.0, 1.0)
        flat_track = torch.where(spinning_flat, 0.18 + 0.82 * raw_track, torch.zeros_like(raw_track))
        yaw_track_quality = torch.where(
            on_stairs,
            torch.where(moving_stair_yaw, 0.25 + 0.75 * raw_track, 0.35 + 0.65 * raw_track),
            torch.where(on_pitched_smooth, 0.25 + 0.75 * raw_track, flat_track),
        )

        # Unified flat/slope AND stair lateral & diagonal strafe activation
        lat_mode = torch.zeros_like(pure_yaw)
        stair_lat_mode = torch.zeros_like(pure_yaw)
        lat_track_quality = torch.zeros_like(yaw_track_quality)
        cmd_vy_mag = cmd[:, 1].abs() if cmd.shape[1] >= 2 else torch.zeros_like(cmd_mag)
        if (float(lateral_scale) > 0.0 or float(stair_lat_scale) > 0.0) and cmd.shape[1] >= 2:
            cmd_vy = cmd[:, 1]
            lv_raw = getattr(robot_data, "root_lin_vel_b", None)
            if lv_raw is not None:
                vy_b = tensor(lv_raw)[:, 1]
            else:
                vy_b = torch.zeros_like(cmd_vy)
            signed_vy = vy_b * torch.sign(cmd_vy)
            hi_lat = cmd_vy_mag >= 0.50
            moving_lat = (signed_vy > 0.08) | hi_lat
            flat_lat_mode = (
                on_allowed & (~on_stairs) & (~pure_yaw) & (cmd_vy_mag >= float(min_lat_cmd))
                & (on_pitched_smooth | moving_lat)
            ) if float(lateral_scale) > 0.0 else torch.zeros_like(pure_yaw)
            stair_lat_mode = (
                on_stairs & (~pure_yaw) & (~moving_stair_yaw)
                & (cmd_vy_mag >= float(min_lat_cmd)) & (float(stair_lat_scale) > 0.0)
            )
            lat_mode = flat_lat_mode | stair_lat_mode
            raw_lat_track = (signed_vy / cmd_vy_mag.clamp_min(0.20)).clamp(0.0, 1.0)
            lat_track_quality = torch.where(
                stair_lat_mode,
                0.25 + 0.75 * raw_lat_track,
                torch.where(hi_lat | on_pitched_smooth, 0.20 + 0.80 * raw_lat_track, raw_lat_track),
            )

        active = yaw_active | lat_mode
        track_quality = torch.where(lat_mode, lat_track_quality, yaw_track_quality)

        # Monotonic speed-coupled target cadence curve on flat/slopes: u in [0, 1] -> 1.70..2.90 Hz, 63%..51% duty, 3.5..6.5 cm lift
        vy_demand = cmd[:, 1].abs() / 1.0 if cmd.shape[1] >= 2 else torch.zeros_like(cmd_mag)
        wz_demand = cmd_mag / 2.0
        s_demand = torch.maximum(vy_demand, wz_demand)
        u_spd = ((s_demand - 0.10) / 0.90).clamp(0.0, 1.0)
        f_star = float(min_freq_hz) + (float(max_freq_hz) - float(min_freq_hz)) * u_spd
        t_stride_star = 1.0 / f_star.clamp_min(0.5)
        duty_star = float(max_duty) - (float(max_duty) - float(min_duty)) * u_spd
        t_air_flat = ((1.0 - duty_star) * t_stride_star).clamp(min=0.10, max=0.30)
        h_flat_star = float(min_lift_m) + (max(float(max_lift_m), float(min_lift_m)) - float(min_lift_m)) * u_spd

        sensor = env.scene.sensors[sensor_cfg.name]
        raw_forces = getattr(sensor.data, "net_normal_forces_w", None)
        if raw_forces is None:
            raw_forces = sensor.data.net_forces_w
        forces = tensor(raw_forces)[:, sensor_cfg.body_ids, :].norm(dim=-1)
        grounded = forces > float(force_threshold)
        # Canonical WHEEL_CONTACTS order [0:FR, 1:FL, 2:RR, 3:RL]: crisp 2-beat diagonal trot
        diag_a = grounded[:, 0] & grounded[:, 3] & (~grounded[:, 1]) & (~grounded[:, 2])  # FL+RR airborne
        diag_b = grounded[:, 1] & grounded[:, 2] & (~grounded[:, 0]) & (~grounded[:, 3])  # FR+RL airborne
        trot = diag_a | diag_b
        trot_f = trot.float()

        # Stateful EMA of diagonal duty-cycle share (0.5 = perfectly symmetric 50:50 stepping)
        self.diag_ema = torch.where(
            active & trot,
            0.96 * self.diag_ema + 0.04 * diag_a.float(),
            torch.where(active, self.diag_ema, 0.90 * self.diag_ema + 0.05),
        )
        balance = (1.0 - 2.0 * (self.diag_ema - 0.5).abs()).clamp(0.25, 1.0)

        stair_drive = torch.maximum(cmd_mag, 2.0 * cmd_vy_mag)
        stair_target_lift = (0.110 + 0.110 * stair_drive).clamp(min=0.140, max=max(float(stair_target_lift_m), 0.140))
        eff_target_lift = torch.where(on_stairs, stair_target_lift, h_flat_star)
        flat_cap = max(float(lift_cap_m), float(max_lift_m), 0.065)
        max_lift_cap = torch.where(
            on_stairs,
            torch.full_like(cmd_mag, max(float(stair_max_lift_m), 0.09)),
            torch.full_like(cmd_mag, flat_cap),
        ).unsqueeze(1)
        pos_attr = getattr(robot_data, "body_pos_w", None)
        if pos_attr is None:
            pos_attr = getattr(robot_data, "body_link_pos_w", None)
        if pos_attr is not None:
            wheel_pos_w = tensor(pos_attr)[:, asset_cfg.body_ids, :]
            root_pos = getattr(robot_data, "root_pos_w", None)
            root_quat = getattr(robot_data, "root_quat_w", None)
            if root_pos is not None and root_quat is not None:
                rel_w = wheel_pos_w - tensor(root_pos)[:, None, :]
                rq = tensor(root_quat)[:, None, :].expand(-1, wheel_pos_w.shape[1], -1)
                wheel_z = quat_apply_inverse(rq.reshape(-1, 4), rel_w.reshape(-1, 3)).reshape(rel_w.shape)[:, :, 2]
            else:
                wheel_z = wheel_pos_w[:, :, 2]
            z_gnd = torch.where(grounded, wheel_z, torch.full_like(wheel_z, 1.0e6)).amin(dim=1, keepdim=True)
            z_lift = (wheel_z - z_gnd).clamp(min=0.0).minimum(max_lift_cap)
            lift_norm = (z_lift / eff_target_lift.unsqueeze(1)).clamp(0.0, 1.0)
            lift_a = 0.60 * (0.5 * (lift_norm[:, 1] + lift_norm[:, 2])) + 0.40 * torch.minimum(lift_norm[:, 1], lift_norm[:, 2])
            lift_b = 0.60 * (0.5 * (lift_norm[:, 0] + lift_norm[:, 3])) + 0.40 * torch.minimum(lift_norm[:, 0], lift_norm[:, 3])
            n_air = (~grounded).sum(dim=1)
            stair_step_lift = torch.where(
                on_stairs & (n_air >= 1) & (n_air <= 2),
                0.40 * lift_norm.amax(dim=1),
                torch.zeros_like(trot_f),
            )
            lift_score = torch.where(diag_a, lift_a, torch.where(diag_b, lift_b, stair_step_lift))
            prev_peak = self.peak_lift
            self.peak_lift = torch.where(
                (~grounded) & active.unsqueeze(1),
                torch.maximum(self.peak_lift, lift_norm),
                torch.zeros_like(self.peak_lift),
            )
            td_lift_scale = 0.20 + 0.80 * torch.maximum(prev_peak, lift_norm)
            # v0.0.20b: Diagonal Pair-A (FL+RR) vs Pair-B (FR+RL) lift-height parity EMA curing 2x lift limp!
            ema_a = torch.where(active & diag_a & (~on_stairs), 0.90 * self.pair_lift_ema[:, 0] + 0.10 * lift_a, self.pair_lift_ema[:, 0])
            ema_b = torch.where(active & diag_b & (~on_stairs), 0.90 * self.pair_lift_ema[:, 1] + 0.10 * lift_b, self.pair_lift_ema[:, 1])
            ema_a = torch.where(active, ema_a, 0.90 * ema_a + 0.05)
            ema_b = torch.where(active, ema_b, 0.90 * ema_b + 0.05)
            self.pair_lift_ema = torch.stack((ema_a, ema_b), dim=1)
            lift_parity = (1.0 - (ema_a - ema_b).abs() / 0.30).clamp(0.20, 1.0)
            balance = torch.where(on_stairs, balance, balance * lift_parity)
        else:
            lift_score = torch.zeros_like(trot_f)
            td_lift_scale = torch.ones_like(forces)

        first_contact = tensor(sensor.compute_first_contact(env.step_dt))[:, sensor_cfg.body_ids].float()
        last_air = tensor(sensor.data.last_air_time)[:, sensor_cfg.body_ids]
        hw = max(float(air_time_half_width_s), 1.0e-3)
        eff_air_tgt = torch.where(on_stairs, torch.full_like(t_air_flat, float(target_air_time_s)), t_air_flat).unsqueeze(1)
        beat = (1.0 - (last_air - eff_air_tgt).abs() / hw).clamp_min(0.0)

        # Speed-coupled stride period, half-cycle diagonal alternation, and diagonal-pair landing sync on flat/slopes
        dt_stride = self.sim_time.unsqueeze(1) - self.last_td_time
        valid_td = (self.last_td_time > -1.0) & (dt_stride > 0.10) & (dt_stride < 1.50)
        per_std = (float(period_std_frac) * t_stride_star).clamp_min(0.03).unsqueeze(1)
        period_score = torch.where(valid_td, torch.exp(-((dt_stride - t_stride_star.unsqueeze(1)) / per_std).square()), 0.5)

        half_t = 0.5 * t_stride_star
        ph_std = (float(phase_std_frac) * half_t).clamp_min(0.02)
        # Pair A (FR=0, RL=3) compares against last Pair B TD; Pair B (FL=1, RR=2) compares against last Pair A TD.
        dt_a_from_b = self.sim_time - self.last_pair_td_time[:, 1]
        dt_b_from_a = self.sim_time - self.last_pair_td_time[:, 0]
        ph_a = torch.where(
            (self.last_pair_td_time[:, 1] > -1.0) & (dt_a_from_b > 0.05) & (dt_a_from_b < 1.0),
            torch.exp(-((dt_a_from_b - half_t) / ph_std).square()),
            0.5,
        )
        ph_b = torch.where(
            (self.last_pair_td_time[:, 0] > -1.0) & (dt_b_from_a > 0.05) & (dt_b_from_a < 1.0),
            torch.exp(-((dt_b_from_a - half_t) / ph_std).square()),
            0.5,
        )
        phase_score = torch.stack((ph_a, ph_b, ph_b, ph_a), dim=1)

        # Diagonal mate landing sync: mate indices for [FR(0), FL(1), RR(2), RL(3)] are [RL(3), RR(2), FL(1), FR(0)].
        mate_fc = first_contact[:, [3, 2, 1, 0]]
        mate_td = self.last_td_time[:, [3, 2, 1, 0]]
        mate_dt = (self.sim_time.unsqueeze(1) - mate_td).abs()
        pair_synced = (mate_fc > 0.5) | ((mate_td > -1.0) & (mate_dt <= float(pair_sync_max_s)))
        sync_mult = 0.55 + 0.45 * pair_synced.float()

        flat_td_q = beat * (0.15 + 0.50 * period_score + 0.35 * phase_score) * sync_mult
        rhythm_flat = 3.6 * (flat_td_q * td_lift_scale * first_contact).sum(dim=1)
        rhythm_stair = 2.5 * (beat * td_lift_scale * first_contact).sum(dim=1)
        over_freq_cost = torch.zeros_like(rhythm_flat)
        if float(over_freq_penalty) > 0.0:
            t_min_ok = 0.83 * t_stride_star.unsqueeze(1)
            short_exc = ((t_min_ok - dt_stride) / (0.25 * t_stride_star.unsqueeze(1)).clamp_min(0.05)).clamp(0.0, 2.5)
            over_freq_cost = float(over_freq_penalty) * (
                torch.where(valid_td, short_exc.square(), torch.zeros_like(short_exc)) * first_contact
            ).sum(dim=1)

        # Update touchdown timestamps after scoring current step (clear when inactive so re-entry starts fresh)
        fc_bool = (first_contact > 0.5) & active.unsqueeze(1)
        self.last_td_time = torch.where(
            active.unsqueeze(1),
            torch.where(fc_bool, self.sim_time.unsqueeze(1).expand_as(self.last_td_time), self.last_td_time),
            torch.full_like(self.last_td_time, -10.0),
        )
        pair_a_hit = (fc_bool[:, 0] | fc_bool[:, 3])
        pair_b_hit = (fc_bool[:, 1] | fc_bool[:, 2])
        new_p0 = torch.where(active, torch.where(pair_a_hit, self.sim_time, self.last_pair_td_time[:, 0]), -10.0)
        new_p1 = torch.where(active, torch.where(pair_b_hit, self.sim_time, self.last_pair_td_time[:, 1]), -10.0)
        self.last_pair_td_time = torch.stack((new_p0, new_p1), dim=1)

        flat_total = (0.15 * trot_f + 1.00 * lift_score + 0.75 * rhythm_flat) * balance * track_quality - over_freq_cost
        stair_total = (0.15 * trot_f + 1.00 * lift_score + 0.65 * rhythm_stair) * balance * track_quality
        total = torch.where(on_stairs, stair_total, flat_total)
        if float(lateral_scale) != 1.0 and float(lateral_scale) > 0.0:
            total = torch.where(lat_mode & (~stair_lat_mode), total * float(lateral_scale), total)
        stair_eff_scale = torch.where(
            moving_stair_yaw,
            torch.full_like(total, float(stair_moving_scale)),
            torch.where(
                stair_lat_mode,
                torch.full_like(total, float(stair_lat_scale)),
                torch.full_like(total, float(stair_scale)),
            ),
        )
        total = torch.where(on_stairs, total * stair_eff_scale, total)
        if float(slope_scale) != 1.0:
            total = torch.where(on_pitched_smooth, total * float(slope_scale), total)
        if getattr(robot_data, "projected_gravity_b", None) is not None:
            total = total * (-tensor(robot_data.projected_gravity_b)[:, 2]).clamp(0.0, 0.7) / 0.7
        return torch.where(active, total, 0.0)


def omni_bad_gait_penalty_l2(
    env,
    sensor_cfg,
    command_name: str = "base_velocity",
    force_threshold: float = 10.0,
    min_vy_mps: float = OMNI_TROT_MIN_VY_MPS,
    shove_tilt_deg: float = FLAT_ROLLING_LOCK_SHOVE_TILT_DEG,
) -> torch.Tensor:
    """Penalize 4-wheel flight, 3-wheel hopping, same-side pacing (1010/0101), and bounding (1100/0011) on flat omni.

    Strictly active on locally-flat ground during lateral/diagonal strafing (``|cmd_vy| >= min_vy_mps``)
    or pure yaw spins, and smoothly faded above ``shove_tilt_deg`` (0 on stairs, slopes, straight flat, standing).
    Clean 2-beat diagonal trot (1001/0110), 3-wheel transition, and 4-wheel double support pay exact 0.0.
    """
    sensor_data = env.scene.sensors[sensor_cfg.name].data
    raw_f = getattr(sensor_data, "net_normal_forces_w", None)
    if raw_f is None:
        raw_f = sensor_data.net_forces_w
    forces = tensor(raw_f)[:, sensor_cfg.body_ids, :].norm(dim=-1)
    grounded = forces >= float(force_threshold)
    n_gnd = grounded.sum(dim=1)
    # 0 grounded (full 4-wheel flight): 1.5; 1 grounded (3-wheel hop): 0.8; >=2 grounded: 0.0
    flight_cost = torch.where(n_gnd == 0, 1.5, torch.where(n_gnd == 1, 0.8, 0.0))
    # Canonical [0:FR, 1:FL, 2:RR, 3:RL]: same-side pace (1010/0101) & front-back bound (1100/0011)
    pace = (
        (grounded[:, 0] & grounded[:, 2] & (~grounded[:, 1]) & (~grounded[:, 3]))
        | (grounded[:, 1] & grounded[:, 3] & (~grounded[:, 0]) & (~grounded[:, 2]))
    )
    bound = (
        (grounded[:, 0] & grounded[:, 1] & (~grounded[:, 2]) & (~grounded[:, 3]))
        | (grounded[:, 2] & grounded[:, 3] & (~grounded[:, 0]) & (~grounded[:, 1]))
    )
    bad_pair = torch.where(pace | bound, 0.85, 0.0)
    cost = flight_cost + bad_pair

    cmd = env.command_manager.get_command(command_name)
    is_omni = (cmd[:, 1].abs() >= float(min_vy_mps)) | _pure_yaw_cmd_mask(env, command_name)
    on_local_flat = _locally_flat_ground_mask(env)
    active = on_local_flat & is_omni
    exempt_any, _, _ = _airborne_landing_exempt_mask(env, command_name)
    if exempt_any is not None:
        active = active & (~exempt_any)

    robot = env.scene.get("robot") if isinstance(env.scene, dict) else getattr(env.scene, "robot", None)
    if robot is None:
        try:
            robot = env.scene["robot"]
        except Exception:
            robot = None
    rdata = getattr(robot, "data", None)
    grav_raw = getattr(rdata, "projected_gravity_b", None) if rdata is not None else None
    if grav_raw is not None:
        g = tensor(grav_raw)
        cost = cost * (-g[:, 2]).clamp(0.0, 0.7) / 0.7
        if float(shove_tilt_deg) > 0.0:
            tilt = torch.atan2(torch.hypot(g[:, 0], g[:, 1]), (-g[:, 2]).clamp_min(1.0e-6))
            shove_gate = (
                1.0 - (tilt - math.radians(float(shove_tilt_deg))).clamp_min(0.0) / math.radians(10.0)
            ).clamp(0.0, 1.0)
            cost = cost * shove_gate
    return torch.where(active, cost, 0.0)


class OmniKinematicRefTrack(ManagerTermBase):
    """Scheme A: Flat-only soft-PLL kinematic reference tracking (1:1 with ideal gait preview).

    Uses Thunder V5 exact closed-form 3-DOF analytical IK (<0.01 mm FK error) to generate
    speed-coupled diagonal trot references (1.70 -> 2.90 Hz, 63% -> 51% duty, 3.5 -> 6.5 cm lift)
    strictly on locally-flat ground during lateral/diagonal strafing, pure yaw, and omni-to-stop
    velvet deceleration. A soft phase-locked loop (PLL) auto-locks the reference phase origin onto
    whichever diagonal pair the blind Student lifts first (zero observation contract change!) and
    applies a bounded gentle drift correction (``pll_gain`` inside ``+-pll_max_err``) so the
    metronome absorbs natural physical jitter without chasing wrong frequencies. Strictly zero on
    stairs, slopes, obstacles, straight flat cruise, settled standstill, and >16 deg shoves.
    """

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        n = int(env.num_envs)
        dev = env.device
        self.phi = torch.zeros(n, device=dev, dtype=torch.float32)
        self.phase_locked = torch.zeros(n, device=dev, dtype=torch.bool)
        self.unlock_ticks = torch.zeros(n, device=dev, dtype=torch.long)

    def reset(self, env_ids=None):
        ids = env_indices(env_ids, self.phi.shape[0], self.phi.device)
        self.phi[ids] = 0.0
        self.phase_locked[ids] = False
        self.unlock_ticks[ids] = 0

    def __call__(
        self,
        env,
        asset_cfg,
        sensor_cfg,
        command_name: str = "base_velocity",
        force_threshold: float = 10.0,
        min_vy_mps: float = OMNI_TROT_MIN_VY_MPS,
        min_yaw_cmd: float = PURE_YAW_MIN_CMD_RAD_S,
        max_lin_cmd: float = PURE_YAW_MAX_LIN_CMD_MPS,
        min_freq_hz: float = OMNI_TROT_MIN_FREQ_HZ,
        max_freq_hz: float = OMNI_TROT_MAX_FREQ_HZ,
        min_duty: float = OMNI_TROT_MIN_DUTY,
        max_duty: float = OMNI_TROT_MAX_DUTY,
        min_lift_m: float = OMNI_TROT_MIN_LIFT_M,
        max_lift_m: float = OMNI_TROT_MAX_LIFT_M,
        pll_gain: float = OMNI_REF_TRACK_PLL_GAIN,
        pll_max_err: float = OMNI_REF_TRACK_PLL_MAX_ERR,
        contact_grace: float = OMNI_REF_TRACK_CONTACT_GRACE,
        lift_std_m: float = OMNI_REF_TRACK_LIFT_STD_M,
        joint_std_rad: float = OMNI_REF_TRACK_JOINT_STD_RAD,
        shove_tilt_deg: float = FLAT_ROLLING_LOCK_SHOVE_TILT_DEG,
    ) -> torch.Tensor:
        robot_data = env.scene[asset_cfg.name].data
        q_leg = tensor(robot_data.joint_pos)[:, asset_cfg.joint_ids]
        dev, dt = q_leg.device, q_leg.dtype
        if self.phi.device != dev or self.phi.dtype != dt:
            self.phi = self.phi.to(device=dev, dtype=dt)
        if self.phase_locked.device != dev:
            self.phase_locked = self.phase_locked.to(device=dev)
        if self.unlock_ticks.device != dev:
            self.unlock_ticks = self.unlock_ticks.to(device=dev)

        ep_len = getattr(env, "episode_length_buf", None)
        if ep_len is not None:
            just_reset = ep_len <= 1
            if bool(just_reset.any()):
                self.phi = torch.where(just_reset, torch.zeros_like(self.phi), self.phi)
                self.phase_locked = self.phase_locked & (~just_reset)
                self.unlock_ticks = torch.where(just_reset, torch.zeros_like(self.unlock_ticks), self.unlock_ticks)

        cmd = env.command_manager.get_command(command_name)
        on_local_flat = _locally_flat_ground_mask(env)
        pure_yaw = _pure_yaw_cmd_mask(env, command_name, max_lin_cmd=max_lin_cmd, min_yaw_cmd=min_yaw_cmd)
        lat_cmd = (cmd[:, 1].abs() >= float(min_vy_mps)) & (~pure_yaw)
        active_cmd = on_local_flat & (pure_yaw | lat_cmd)

        lv_raw = getattr(robot_data, "root_lin_vel_b", None)
        av_raw = getattr(robot_data, "root_ang_vel_b", None)
        act_vx = tensor(lv_raw)[:, 0].to(dtype=dt) if lv_raw is not None else torch.zeros_like(self.phi)
        act_vy = tensor(lv_raw)[:, 1].to(dtype=dt) if lv_raw is not None else torch.zeros_like(self.phi)
        act_wz = tensor(av_raw)[:, 2].to(dtype=dt) if av_raw is not None else torch.zeros_like(self.phi)
        act_lin_xy = torch.hypot(act_vx, act_vy)

        cmd_standing = torch.linalg.vector_norm(cmd, dim=1) < 0.05
        is_stopping = (
            on_local_flat
            & (~active_cmd)
            & cmd_standing
            & self.phase_locked
            & ((act_vy.abs() >= 0.12) | ((act_lin_xy < 0.25) & (act_wz.abs() >= 0.22)))
        )
        active_any = active_cmd | is_stopping
        exempt_any, _, _ = _airborne_landing_exempt_mask(env, command_name)
        if exempt_any is not None:
            active_any = active_any & (~exempt_any)
            active_cmd = active_cmd & (~exempt_any)

        vy_ref = torch.where(is_stopping, act_vy, cmd[:, 1].to(dtype=dt))
        wz_ref = torch.where(is_stopping, act_wz, cmd[:, 2].to(dtype=dt))
        stop_s = torch.maximum(act_vy.abs() / 0.25, act_wz.abs() / 0.45)
        stop_amp = ((stop_s - 0.30) / 0.70).clamp(0.0, 1.0)
        amp_scale = torch.where(is_stopping, stop_amp, torch.ones_like(self.phi))

        # Precompute target freq & duty for phase advancement & initial lock
        s_dem = torch.maximum(vy_ref.abs() / 1.0, wz_ref.abs() / 2.0)
        u_dem = ((s_dem - 0.10) / 0.90).clamp(0.0, 1.0)
        freq_hz = float(min_freq_hz) + (float(max_freq_hz) - float(min_freq_hz)) * u_dem
        duty = float(max_duty) - (float(max_duty) - float(min_duty)) * u_dem

        sensor = env.scene.sensors[sensor_cfg.name]
        raw_f = getattr(sensor.data, "net_normal_forces_w", None)
        if raw_f is None:
            raw_f = sensor.data.net_forces_w
        forces = tensor(raw_f)[:, sensor_cfg.body_ids, :].norm(dim=-1)
        grounded = forces >= float(force_threshold)
        first_c = tensor(sensor.compute_first_contact(env.step_dt))[:, sensor_cfg.body_ids].bool()
        diag_a = grounded[:, 0] & grounded[:, 3] & (~grounded[:, 1]) & (~grounded[:, 2])
        diag_b = grounded[:, 1] & grounded[:, 2] & (~grounded[:, 0]) & (~grounded[:, 3])
        fc_a = first_c[:, 0] | first_c[:, 3]
        fc_b = first_c[:, 1] | first_c[:, 2]

        # Advance locked clocks first, then apply gentle in-window soft-PLL correction on diagonal touchdowns
        step_dt = float(getattr(env, "step_dt", 0.02))
        phi_adv = (self.phi + freq_hz * step_dt) % 1.0
        # Wrapped phase error in [-0.5, +0.5]
        err_a = ((0.0 - phi_adv + 0.5) % 1.0) - 0.5
        err_b = ((0.5 - phi_adv + 0.5) % 1.0) - 0.5
        pll_k = float(pll_gain)
        pll_lim = float(pll_max_err)
        nudge_a = torch.where(fc_a & (~fc_b) & (err_a.abs() <= pll_lim), pll_k * err_a, 0.0)
        nudge_b = torch.where(fc_b & (~fc_a) & (err_b.abs() <= pll_lim), pll_k * err_b, 0.0)
        phi_locked_next = (phi_adv + nudge_a + nudge_b) % 1.0

        # Auto-lock unlocked envs onto whichever diagonal pair lifts or lands first,
        # OR force mirror-symmetric bootstrap lock after 4 ticks (80 ms) of active pure-yaw/lateral
        # command from a 4-wheel grounded state so +4.20 IK lift reward breaks +-0.3 static scrub!
        unlock_act = active_cmd & (~self.phase_locked)
        self.unlock_ticks = torch.where(unlock_act, self.unlock_ticks + 1, torch.zeros_like(self.unlock_ticks))
        init_a = (duty - 0.5 + 0.15 * (1.0 - duty)) % 1.0
        init_b = (duty + 0.15 * (1.0 - duty)) % 1.0
        nat_lock = unlock_act & (diag_a | diag_b | fc_a | fc_b)
        force_lock = unlock_act & (~nat_lock) & (self.unlock_ticks >= 4)
        got_lock = nat_lock | force_lock
        # Mirror-symmetric bootstrap phase: +wz/-vy -> Pair A lift (init_a), -wz/+vy -> Pair B lift (init_b)
        sym_sign_neg = torch.where(pure_yaw, cmd[:, 2] < 0.0, cmd[:, 1] < 0.0)
        boot_phi = torch.where(sym_sign_neg, init_b, init_a)
        nat_phi = torch.where(
            diag_a, init_a,
            torch.where(diag_b, init_b, torch.where(fc_a, torch.zeros_like(self.phi), torch.full_like(self.phi, 0.5))),
        )
        init_phi = torch.where(nat_lock, nat_phi, boot_phi)
        self.phi = torch.where(
            ~active_any,
            torch.zeros_like(self.phi),
            torch.where(self.phase_locked, phi_locked_next, torch.where(got_lock, init_phi, self.phi)),
        )
        self.phase_locked = active_any & (self.phase_locked | got_lock)
        self.unlock_ticks = torch.where(self.phase_locked | (~active_any), torch.zeros_like(self.unlock_ticks), self.unlock_ticks)

        # Compute exact 1:1 analytical IK & lift reference at current phase
        q_ref, z_lift_ref, is_stance, ph_legs, _, _ = compute_omni_gait_reference(
            self.phi, vy_ref, wz_ref, amp_scale=amp_scale,
            min_freq_hz=min_freq_hz, max_freq_hz=max_freq_hz,
            min_duty=min_duty, max_duty=max_duty,
            min_lift_m=min_lift_m, max_lift_m=max_lift_m,
        )

        # 1. Contact phase match (with +-contact_grace boundary tolerance around liftoff/touchdown)
        gr = float(contact_grace)
        d_exp = duty.unsqueeze(1)
        in_grace = (ph_legs < gr) | (ph_legs > (1.0 - gr)) | ((ph_legs - d_exp).abs() < gr)
        contact_match = ((grounded == is_stance) | in_grace).to(dtype=dt).mean(dim=1)

        # 2. Wheel lift profile match (body-frame relative to grounded plane)
        pos_attr = getattr(robot_data, "body_pos_w", None)
        if pos_attr is None:
            pos_attr = getattr(robot_data, "body_link_pos_w", None)
        body_ids = getattr(asset_cfg, "body_ids", None)
        has_bodies = pos_attr is not None and body_ids is not None and not isinstance(body_ids, slice) and len(body_ids) == 4
        if has_bodies:
            wpos_w = tensor(pos_attr)[:, body_ids, :]
            rpos = getattr(robot_data, "root_pos_w", None)
            rquat = getattr(robot_data, "root_quat_w", None)
            if rpos is not None and rquat is not None:
                rel_w = wpos_w - tensor(rpos)[:, None, :]
                rq = tensor(rquat)[:, None, :].expand(-1, 4, -1)
                wz_body = quat_apply_inverse(rq.reshape(-1, 4), rel_w.reshape(-1, 3)).reshape(rel_w.shape)[:, :, 2]
            else:
                wz_body = wpos_w[:, :, 2]
            z_gnd = torch.where(grounded, wz_body, torch.full_like(wz_body, 1.0e6)).amin(dim=1, keepdim=True)
            any_gnd = grounded.any(dim=1, keepdim=True)
            z_act_lift = torch.where(any_gnd, (wz_body - z_gnd).clamp(0.0, 0.12), torch.full_like(wz_body, 0.12))
            lift_err = ((z_act_lift - z_lift_ref) / max(float(lift_std_m), 1.0e-3)).square().mean(dim=1)
            lift_match = torch.exp(-lift_err)
        else:
            lift_match = contact_match

        # 3. 12-DOF analytical IK joint tracking match
        q_err = ((q_leg - q_ref) / max(float(joint_std_rad), 0.02)).square().mean(dim=1)
        q_match = torch.exp(-q_err)

        # Gate by in-direction velocity tracking so frozen robots cannot farm reference mimicry
        signed_vy = act_vy * torch.sign(cmd[:, 1].to(dtype=dt))
        signed_wz = act_wz * torch.sign(cmd[:, 2].to(dtype=dt))
        raw_lat_q = (signed_vy / cmd[:, 1].abs().clamp_min(0.20)).clamp(0.0, 1.0)
        hi_lat = cmd[:, 1].abs() >= 0.50
        lat_q = torch.where(hi_lat, 0.20 + 0.80 * raw_lat_q, torch.where(signed_vy > 0.08, raw_lat_q, 0.0))
        raw_yaw_q = (signed_wz / cmd[:, 2].abs().clamp_min(0.20)).clamp(0.0, 1.0)
        # v0.0.20b: Remove signed_wz > 0.12 zero cliff that killed +-0.30 rad/s rhythm & lift reward from standstill!
        yaw_q = torch.where(signed_wz > -0.05, 0.25 + 0.75 * raw_yaw_q, torch.zeros_like(raw_yaw_q))
        vel_q = torch.where(is_stopping, torch.ones_like(self.phi), torch.where(pure_yaw, yaw_q, lat_q))

        score = (0.35 * contact_match + 0.35 * lift_match + 0.30 * q_match) * (0.50 + 0.50 * contact_match) * vel_q

        grav_raw = getattr(robot_data, "projected_gravity_b", None)
        if grav_raw is not None:
            g = tensor(grav_raw)
            score = score * (-g[:, 2]).clamp(0.0, 0.7) / 0.7
            if float(shove_tilt_deg) > 0.0:
                tilt = torch.atan2(torch.hypot(g[:, 0], g[:, 1]), (-g[:, 2]).clamp_min(1.0e-6))
                shove_gate = (
                    1.0 - (tilt - math.radians(float(shove_tilt_deg))).clamp_min(0.0) / math.radians(10.0)
                ).clamp(0.0, 1.0)
                score = score * shove_gate
        return torch.where(self.phase_locked & active_any, score, 0.0)


def obstacle_trot_cadence(env, sensor_cfg, command_name='base_velocity', force_threshold=10.0,
                          cmd_threshold=0.1, yaw_cmd_threshold=0.30, obstacle_terrains=CLIMBING_OBSTACLE_TERRAINS):
    """Reward crisp 2-beat diagonal trot contact (FR+RL vs FL+RR) on climbing obstacles and mid-stair spot yaw."""
    forces = tensor(env.scene.sensors[sensor_cfg.name].data.net_normal_forces_w)[:, sensor_cfg.body_ids].norm(dim=-1)
    grounded = forces > float(force_threshold)
    # Canonical WHEEL_CONTACTS order (preserve_order=True): [0:FR, 1:FL, 2:RR, 3:RL].
    trot = (grounded[:, 0] == grounded[:, 3]) & (grounded[:, 1] == grounded[:, 2]) & (grounded[:, 0] != grounded[:, 1])
    cmd = env.command_manager.get_command(command_name)
    moving_xy = torch.linalg.vector_norm(cmd[:, :2], dim=1) > float(cmd_threshold)
    turning_yaw = cmd[:, 2].abs() > float(yaw_cmd_threshold)
    on_local_flat = _locally_flat_ground_mask(env)
    on_obstacle = _terrain_type_mask(env, obstacle_terrains) & (~on_local_flat)
    on_stairs_down = _terrain_type_mask(env, STAIRS_DOWN_TERRAINS) & (~on_local_flat)
    active = (on_obstacle & (moving_xy | turning_yaw)) | (on_stairs_down & turning_yaw)
    return (trot & active).float()


def obstacle_stride_clearance(env, sensor_cfg, command_name='base_velocity', min_air_time=0.12,
                              max_air_time=0.32, cmd_threshold=0.1, yaw_cmd_threshold=0.30,
                              obstacle_terrains=CLIMBING_OBSTACLE_TERRAINS):
    """Reward deliberate stair/obstacle foot swing clearance (0.12-0.32 s) on climbing obstacles and mid-stair spot yaw."""
    sensor = env.scene.sensors[sensor_cfg.name]
    first_contact = tensor(sensor.compute_first_contact(env.step_dt))[:, sensor_cfg.body_ids].float()
    last_air = tensor(sensor.data.last_air_time)[:, sensor_cfg.body_ids]
    max_span = max(float(max_air_time) - float(min_air_time), 0.0)
    bonus = (last_air - float(min_air_time)).clamp(min=0.0, max=max_span)
    cmd = env.command_manager.get_command(command_name)
    moving_xy = torch.linalg.vector_norm(cmd[:, :2], dim=1) > float(cmd_threshold)
    turning_yaw = cmd[:, 2].abs() > float(yaw_cmd_threshold)
    on_local_flat = _locally_flat_ground_mask(env)
    on_obstacle = _terrain_type_mask(env, obstacle_terrains) & (~on_local_flat)
    on_stairs_down = _terrain_type_mask(env, STAIRS_DOWN_TERRAINS) & (~on_local_flat)
    active = (on_obstacle & (moving_xy | turning_yaw)) | (on_stairs_down & turning_yaw)
    return (bonus * first_contact).sum(dim=1) * active.float()


def hip_deviation_l1(env, asset_cfg, command_name='base_velocity', lateral_cmd_idxs=(1, 2),
                     straight_scale=4.0, lateral_threshold=0.05, target_pos=None,
                     lateral_std=None, inward_scale=1.0, inward_signs=(-1.0, 1.0, 1.0, -1.0),
                     tuck_target_rad=None, l2_scale=0.0, outward_l1_scale=1.0,
                     outward_l2_scale=0.0, over_inward_rad=None, over_inward_l2_scale=0.0,
                     deadband_rad=0.0, stair_yaw_wall_scale=1.0, stair_yaw_scale=1.0,
                     stair_yaw_min_cmd=0.25, flat_move_outward_l1_extra=0.0,
                     flat_move_outward_l2_extra=0.0, flat_move_min_speed_mps=0.60,
                     flat_move_outward_margin_rad=0.0, flat_move_front_outward_scale=1.0,
                     flat_move_rear_outward_scale=1.0,
                     flat_move_max_vy_mps=FLAT_ROLLING_LOCK_MAX_VY_MPS,
                     lateral_wall_scale=1.0, lateral_hip_scale=1.0,
                     lateral_relax_min_vy=0.15, lateral_relax_full_vy=0.35,
                     stair_up_outward_l1_extra=0.0, stair_up_outward_l2_extra=0.0,
                     stair_up_outward_margin_rad=0.0, stair_up_max_wz=0.20,
                     flat_highspeed_min_scale=0.0,
                     flat_pure_yaw_outward_scale=0.0,
                     flat_pure_yaw_outward_margin_rad=0.0):
    """Penalize hip abduction deviation across all terrains, with stronger inward anti-pinch.

    Defaults preserve historical behavior; setting ``stair_yaw_wall_scale`` (0.15) and
    ``stair_yaw_scale`` (0.35) unlocks +-0.40 rad hip abduction swing strictly during active
    stair turns (|cmd_wz| >= stair_yaw_min_cmd) while keeping flat and straight climbing crisp.
    """
    data = env.scene[asset_cfg.name].data
    ids = asset_cfg.joint_ids
    q = data.joint_pos.torch[:, ids]
    need_signs = (
        tuck_target_rad is not None
        or float(inward_scale) != 1.0
        or float(outward_l1_scale) != 1.0
        or float(outward_l2_scale) != 0.0
        or float(flat_move_outward_l1_extra) != 0.0
        or float(flat_move_outward_l2_extra) != 0.0
        or float(flat_pure_yaw_outward_scale) != 0.0
        or float(stair_up_outward_l1_extra) != 0.0
        or float(stair_up_outward_l2_extra) != 0.0
        or (over_inward_rad is not None and float(over_inward_l2_scale) != 0.0)
    )
    signs = None
    if need_signs:
        robot = env.scene[asset_cfg.name]
        joint_names = getattr(robot, 'joint_names', None)
        cache = _robot_cache(robot)
        skey = ('hip_signs', tuple(ids), tuple(joint_names) if joint_names is not None else None,
                tuple(inward_signs), q.device, q.dtype)
        signs = cache.get(skey)
        if signs is None:
            if joint_names is not None and all(joint_names[idx].startswith(('fr_', 'fl_', 'rr_', 'rl_')) for idx in ids):
                sign_list = [(-1.0 if joint_names[idx].startswith(('fr_', 'rl_')) else 1.0) for idx in ids]
            else:
                sign_list = list(inward_signs[:len(ids)])
            signs = torch.tensor(sign_list, device=q.device, dtype=q.dtype)
            cache[skey] = signs
    if tuck_target_rad is not None:
        ref = float(tuck_target_rad) * signs
    elif target_pos is None:
        ref = data.default_joint_pos.torch[:, ids]
    else:
        ref = float(target_pos)
    err = q - ref
    if float(deadband_rad) > 0.0:
        eff_abs = (err.abs() - float(deadband_rad)).clamp_min(0.0)
    else:
        eff_abs = err.abs()
    mag = eff_abs
    if float(inward_scale) != 1.0:
        inward = (q * signs) > 0.0
        mag = torch.where(inward, float(inward_scale) * mag, mag)
    per_joint = mag
    if float(l2_scale) != 0.0:
        per_joint = per_joint + float(l2_scale) * eff_abs.square()
    full_cmd, eff_vy, eff_wz, eff_lin_xy = _effective_omni_motion(env, command_name)
    on_stair_turn = None
    if (
        (float(stair_yaw_wall_scale) != 1.0 or float(stair_yaw_scale) != 1.0)
        and full_cmd.shape[1] >= 3
        and hasattr(env, 'num_envs')
        and hasattr(env, 'device')
    ):
        on_stair_turn = _terrain_type_mask(env, STAIRS_UP_TERRAINS + STAIRS_DOWN_TERRAINS) & (
            full_cmd[:, 2].abs() >= float(stair_yaw_min_cmd)
        )
    lat_strafe_ramp = None
    if (
        (float(lateral_wall_scale) != 1.0 or float(lateral_hip_scale) != 1.0)
        and full_cmd.shape[1] >= 2
    ):
        span_ly = max(float(lateral_relax_full_vy) - float(lateral_relax_min_vy), 1.0e-3)
        lat_strafe_ramp = ((eff_vy - float(lateral_relax_min_vy)) / span_ly).clamp(0.0, 1.0).to(dtype=q.dtype)
    if signs is not None:
        q_in = q * signs
        wall_mult = (
            torch.where(on_stair_turn, float(stair_yaw_wall_scale), 1.0).to(dtype=q.dtype).unsqueeze(1)
            if (on_stair_turn is not None and float(stair_yaw_wall_scale) != 1.0)
            else torch.ones((q.shape[0], 1), device=q.device, dtype=q.dtype)
        )
        if lat_strafe_ramp is not None and float(lateral_wall_scale) != 1.0:
            lat_w = (1.0 + (float(lateral_wall_scale) - 1.0) * lat_strafe_ramp).unsqueeze(1)
            wall_mult = torch.minimum(wall_mult, lat_w)
        if (
            float(outward_l1_scale) != 1.0
            or float(outward_l2_scale) != 0.0
            or float(flat_move_outward_l1_extra) != 0.0
            or float(flat_move_outward_l2_extra) != 0.0
            or float(flat_pure_yaw_outward_scale) != 0.0
            or float(stair_up_outward_l1_extra) != 0.0
            or float(stair_up_outward_l2_extra) != 0.0
        ):
            out = (-q_in).clamp(min=0.0)
            if float(outward_l1_scale) != 1.0:
                per_joint = per_joint + wall_mult * (float(outward_l1_scale) - 1.0) * out
            if float(outward_l2_scale) != 0.0:
                per_joint = per_joint + wall_mult * float(outward_l2_scale) * out.square()
            if (
                (
                    float(flat_move_outward_l1_extra) != 0.0
                    or float(flat_move_outward_l2_extra) != 0.0
                )
                and full_cmd.shape[1] >= 2
                and hasattr(env, 'num_envs')
                and hasattr(env, 'device')
            ):
                locally_flat = _locally_flat_ground_mask(env)
                lin_spd_xy = torch.linalg.vector_norm(full_cmd[:, :2], dim=1)
                on_flat_move = locally_flat & (
                    lin_spd_xy >= float(flat_move_min_speed_mps)
                )
                fm_mask = on_flat_move.to(dtype=q.dtype)
                vy_fade = None
                if float(flat_move_max_vy_mps) > 0.0:
                    vy_hi = max(float(flat_move_max_vy_mps), 0.15)
                    vy_lo = max(0.05, vy_hi - 0.07)
                    vy_fade = 1.0 - ((eff_vy - vy_lo) / max(vy_hi - vy_lo, 1.0e-3)).clamp(0.0, 1.0).to(dtype=q.dtype)
                    fm_mask = fm_mask * vy_fade
                py_weight = None
                if full_cmd.shape[1] >= 3:
                    py_lin_gate = ((0.25 - eff_lin_xy) / 0.05).clamp(0.0, 1.0)
                    py_weight = (((eff_wz - 0.10) / 0.15).clamp(0.0, 1.0) * py_lin_gate).to(dtype=q.dtype)
                    alpha_arc_h = _arc_turn_relax_alpha(env, command_name, dtype=q.dtype)
                    fm_mask = fm_mask * (1.0 - py_weight) * (1.0 - 0.65 * alpha_arc_h)
                fm_mask = fm_mask.unsqueeze(1)
                axle_mult = None
                if float(flat_move_rear_outward_scale) != 1.0 or float(flat_move_front_outward_scale) != 1.0:
                    robot = env.scene[asset_cfg.name]
                    jnames = getattr(robot, 'joint_names', None)
                    cache = _robot_cache(robot)
                    rkey = ('hip_axle_mult_v2', tuple(ids), tuple(jnames) if jnames is not None else None,
                            float(flat_move_front_outward_scale), float(flat_move_rear_outward_scale), q.device, q.dtype)
                    axle_mult = cache.get(rkey)
                    if axle_mult is None:
                        f_s = float(flat_move_front_outward_scale)
                        r_s = float(flat_move_rear_outward_scale)
                        if jnames is not None and all(jnames[idx].startswith(('fr_', 'fl_', 'rr_', 'rl_')) for idx in ids):
                            rlist = [(r_s if jnames[idx].startswith(('rr_', 'rl_')) else f_s) for idx in ids]
                        else:
                            rlist = [f_s, f_s, r_s, r_s][:len(ids)]
                        axle_mult = torch.tensor(rlist, device=q.device, dtype=q.dtype).unsqueeze(0)
                        cache[rkey] = axle_mult
                    fm_mask = fm_mask * axle_mult
                flat_out = (
                    (float(flat_move_outward_margin_rad) - q_in).clamp(min=0.0)
                    if float(flat_move_outward_margin_rad) != 0.0
                    else out
                )
                if float(flat_move_outward_l1_extra) != 0.0:
                    per_joint = per_joint + fm_mask * float(flat_move_outward_l1_extra) * flat_out
                if float(flat_move_outward_l2_extra) != 0.0:
                    per_joint = per_joint + fm_mask * float(flat_move_outward_l2_extra) * flat_out.square()
                if float(flat_pure_yaw_outward_scale) != 0.0 and py_weight is not None:
                    py_mask = locally_flat.to(dtype=q.dtype) * py_weight
                    if vy_fade is not None:
                        py_mask = py_mask * vy_fade
                    py_mask = py_mask.unsqueeze(1)
                    if axle_mult is not None:
                        py_mask = py_mask * axle_mult
                    py_out = (float(flat_pure_yaw_outward_margin_rad) - q_in).clamp(min=0.0)
                    py_pen = float(flat_move_outward_l1_extra) * py_out + float(flat_move_outward_l2_extra) * py_out.square()
                    per_joint = per_joint + py_mask * float(flat_pure_yaw_outward_scale) * py_pen
            if (
                (float(stair_up_outward_l1_extra) != 0.0 or float(stair_up_outward_l2_extra) != 0.0)
                and full_cmd.shape[1] >= 3
                and hasattr(env, 'num_envs')
                and hasattr(env, 'device')
            ):
                on_su_straight = _terrain_type_mask(env, STAIRS_UP_TERRAINS) & (
                    full_cmd[:, 2].abs() < float(stair_up_max_wz)
                )
                su_mask = on_su_straight.to(dtype=q.dtype).unsqueeze(1)
                su_out = (
                    (float(stair_up_outward_margin_rad) - q_in).clamp(min=0.0)
                    if float(stair_up_outward_margin_rad) != 0.0
                    else out
                )
                if float(stair_up_outward_l1_extra) != 0.0:
                    per_joint = per_joint + su_mask * float(stair_up_outward_l1_extra) * su_out
                if float(stair_up_outward_l2_extra) != 0.0:
                    per_joint = per_joint + su_mask * float(stair_up_outward_l2_extra) * su_out.square()
        if over_inward_rad is not None and float(over_inward_l2_scale) != 0.0:
            over_in = (q_in - float(over_inward_rad)).clamp(min=0.0)
            per_joint = per_joint + wall_mult * float(over_inward_l2_scale) * over_in.square()
    dev = per_joint.sum(dim=1)
    cmd = full_cmd[:, list(lateral_cmd_idxs)]
    if lateral_std is not None:
        if tuple(lateral_cmd_idxs) == (1, 2) and full_cmd.shape[1] >= 3:
            lat_sq = eff_vy.square() + (0.5 * eff_wz).square()
        else:
            lat_sq = (
                cmd[:, 0].square() + (0.5 * cmd[:, 1]).square()
                if cmd.shape[1] == 2
                else cmd.square().sum(dim=1)
            )
        yaw_rel_hip = 1.0
        if full_cmd.shape[1] >= 3:
            _, alpha_yaw_hip, _, _, _ = _omni_relax_alphas(env, command_name, dtype=dev.dtype)
            yaw_rel_hip = 1.0 - alpha_yaw_hip
        scale = 1.0 + (float(straight_scale) - 1.0) * torch.exp(-lat_sq / (float(lateral_std) ** 2)) * yaw_rel_hip
        if (
            float(flat_highspeed_min_scale) > 1.0
            and full_cmd.shape[1] >= 2
            and hasattr(env, 'num_envs')
            and hasattr(env, 'device')
        ):
            not_strafing_hs = (
                eff_vy < float(flat_move_max_vy_mps)
                if float(flat_move_max_vy_mps) > 0.0
                else torch.ones(q.shape[0], device=q.device, dtype=torch.bool)
            )
            if full_cmd.shape[1] >= 3:
                not_strafing_hs = not_strafing_hs & (eff_wz < 0.15)
            on_flat_hs = (
                _terrain_type_mask(env, ('flat',))
                & (torch.linalg.vector_norm(full_cmd[:, :2], dim=1) >= 1.2)
                & not_strafing_hs
            )
            scale = torch.where(on_flat_hs, scale.clamp_min(float(flat_highspeed_min_scale)), scale)
        out = scale * dev
    else:
        straight = torch.linalg.vector_norm(cmd, dim=1) < lateral_threshold
        out = torch.where(straight, straight_scale * dev, dev)
    if lat_strafe_ramp is not None and float(lateral_hip_scale) != 1.0:
        out = out * (1.0 + (float(lateral_hip_scale) - 1.0) * lat_strafe_ramp)
    if on_stair_turn is not None and float(stair_yaw_scale) != 1.0:
        out = torch.where(on_stair_turn, out * float(stair_yaw_scale), out)
    return out


def terrain_aware_undesired_contacts(
    env,
    threshold,
    sensor_cfg,
    smooth_threshold=10.0,
    smooth_scale=2.0,
    smooth_terrains=SMOOTH_ROLLING_TERRAINS,
    force_scale=0.0,
    max_force_penalty=4.0,
    max_total_penalty=None,
):
    """Penalize non-wheel contacts with tighter smooth thresholds and optional bounded impulse weighting."""
    forces = tensor(env.scene.sensors[sensor_cfg.name].data.net_normal_forces_w_history)
    peak = torch.linalg.norm(forces[:, :, sensor_cfg.body_ids], dim=-1).amax(dim=1)
    on_smooth = _terrain_type_mask(env, smooth_terrains)
    eff_thresh = torch.where(on_smooth, float(smooth_threshold), float(threshold)).unsqueeze(1)
    scale = torch.where(on_smooth, float(smooth_scale), 1.0)
    per_body = (peak > eff_thresh).float()
    if float(force_scale) > 0.0:
        excess = ((peak - eff_thresh).clamp_min(0.0) / float(force_scale)).clamp(max=float(max_force_penalty))
        per_body = per_body + excess
    total = per_body.sum(dim=1) * scale
    if max_total_penalty is not None:
        total = total.clamp(max=float(max_total_penalty))
    return total


def excess_tilt_l2(
    env,
    max_pitch_deg=42.0,
    max_roll_deg=10.0,
    stair_yaw_max_roll_deg: float | None = None,
    stair_lat_max_roll_deg: float | None = None,
    command_name: str = "base_velocity",
):
    """Quadratic penalty for pitch/roll exceeding comfortable stair/slope deadbands.

    Uses decoupled pitch/roll elevation angles from projected gravity so a 40-deg pitch
    slope never inflates lateral roll, leaves pitch <= max_pitch_deg and roll <= max_roll_deg
    unpenalized, and strongly penalizes 50-69 deg rearing. When ``stair_yaw_max_roll_deg`` is set,
    relaxes roll deadband on stairs during active yaw commands (|cmd_wz| > 0.25) so rotating 90 deg
    across a 31 deg staircase during mid-stair spot yaw (C3_05) does not hit an artificial 10 deg roll wall.
    """
    g = env.scene['robot'].data.projected_gravity_b.torch
    down = (-g[:, 2]).clamp_min(1.0e-6)
    pitch = torch.atan2(g[:, 0].abs(), torch.hypot(g[:, 1], down))
    roll = torch.atan2(g[:, 1].abs(), torch.hypot(g[:, 0], down))
    pitch_excess = (pitch - math.radians(max_pitch_deg)).clamp_min(0.0)
    eff_max_roll = torch.full_like(roll, math.radians(float(max_roll_deg)))
    if (
        getattr(env, "command_manager", None) is not None
        and hasattr(env, "num_envs")
        and hasattr(env, "device")
        and (
            (stair_yaw_max_roll_deg is not None and float(stair_yaw_max_roll_deg) > float(max_roll_deg))
            or (stair_lat_max_roll_deg is not None and float(stair_lat_max_roll_deg) > float(max_roll_deg))
        )
    ):
        cmd_et = env.command_manager.get_command(command_name)
        on_stairs_et = _terrain_type_mask(env, STAIRS_UP_TERRAINS + STAIRS_DOWN_TERRAINS)
        if stair_yaw_max_roll_deg is not None and float(stair_yaw_max_roll_deg) > float(max_roll_deg) and cmd_et.shape[1] >= 3:
            on_stair_yaw = on_stairs_et & (cmd_et[:, 2].abs() > 0.25)
            eff_max_roll = torch.where(on_stair_yaw, torch.maximum(eff_max_roll, torch.full_like(roll, math.radians(float(stair_yaw_max_roll_deg)))), eff_max_roll)
        if stair_lat_max_roll_deg is not None and float(stair_lat_max_roll_deg) > float(max_roll_deg) and cmd_et.shape[1] >= 2:
            on_stair_lat = on_stairs_et & (cmd_et[:, 1].abs() >= 0.20)
            eff_max_roll = torch.where(on_stair_lat, torch.maximum(eff_max_roll, torch.full_like(roll, math.radians(float(stair_lat_max_roll_deg)))), eff_max_roll)
    roll_excess = (roll - eff_max_roll).clamp_min(0.0)
    return pitch_excess.square() + roll_excess.square()


def nonwheel_contact_cost(env,threshold,sensor_cfg):
    forces=env.scene.sensors[sensor_cfg.name].data.net_normal_forces_w_history.torch
    peak=forces[:,:,sensor_cfg.body_ids].norm(dim=-1).amax(1)
    return 4.*(peak>threshold).float().sum(1)+(peak/100.).clamp(max=10.).sum(1)


def leg_contact_failure(env,sensor_cfg):
    if not hasattr(env,'_leg_contact'):
        env._leg_contact={'duration':torch.zeros(env.num_envs,device=env.device),
            'touched':torch.zeros(env.num_envs,device=env.device,dtype=torch.bool),
            'failed':torch.zeros(env.num_envs,device=env.device,dtype=torch.bool),'step':-1}
    state=env._leg_contact
    if state['step']!=env.common_step_counter:
        force=env.scene.sensors[sensor_cfg.name].data.net_normal_forces_w_history.torch
        peak=force[:,:,sensor_cfg.body_ids].norm(dim=-1).amax((1,2))
        state['duration']=torch.where(peak>20.,state['duration']+env.step_dt,0.)
        state['touched']|=peak>5.;state['failed']|=(peak>=500.)|(state['duration']>=.1)
        state['step']=env.common_step_counter
    return state['failed']


def fresh_leg_contact_failure(env, sensor_cfg):
    """Count consecutive physics samples, not whole windows containing one contact."""
    sensor = env.scene.sensors[sensor_cfg.name]
    if not hasattr(env, '_leg_contact'):
        sample_dt = float(sensor.cfg.update_period)
        history = sensor.data.net_normal_forces_w_history.torch
        if (not math.isfinite(sample_dt) or sample_dt <= 0
                or not math.isclose(sample_dt, env.physics_dt, rel_tol=1.e-6, abs_tol=1.e-9)
                or history.shape[1] != sensor.cfg.history_length
                or not math.isclose(history.shape[1] * sample_dt, env.step_dt, rel_tol=1.e-6, abs_tol=1.e-9)
                or env.cfg.scene.lazy_sensor_update
                or getattr(env, '_physics_handles_decimation', False)):
            raise ValueError('Fresh leg contact duration requires one eager sensor update per physics sample and one nonoverlapping control window')
        env._leg_contact = {
            'duration': torch.zeros(env.num_envs, device=env.device),
            'samples': torch.zeros(env.num_envs, device=env.device, dtype=torch.long),
            'touched': torch.zeros(env.num_envs, device=env.device, dtype=torch.bool),
            'failed': torch.zeros(env.num_envs, device=env.device, dtype=torch.bool),
            'step': -1,
            'sample_dt': sample_dt,
            'failure_samples': math.ceil(.1 / sample_dt - 1.e-9),
        }
    state = env._leg_contact
    if state['step'] != env.common_step_counter:
        history = sensor.data.net_normal_forces_w_history.torch
        peaks = history[:, :, sensor_cfg.body_ids].norm(dim=-1).amax(dim=2)
        state['touched'] |= peaks.amax(dim=1) > 5.
        state['failed'] |= peaks.amax(dim=1) >= 500.
        # Newton stores newest first; a below-threshold sample breaks continuity.
        for index in range(peaks.shape[1] - 1, -1, -1):
            state['samples'] = torch.where(peaks[:, index] > 20., state['samples'] + 1, 0)
            state['failed'] |= state['samples'] >= state['failure_samples']
        state['duration'].copy_((state['samples'].double() * state['sample_dt']).to(state['duration'].dtype))
        state['step'] = env.common_step_counter
    return state['failed']


def base_contact(
    env,
    sensor_cfg,
    threshold=BASE_CONTACT_PYRAMID_THRESHOLD_N,
    non_pyramid_threshold=BASE_CONTACT_NON_PYRAMID_THRESHOLD_N,
    upright_hold_steps: int = 1,
    upright_min_gz: float = BASE_CONTACT_UPRIGHT_MIN_GZ,
):
    """Terminate on real chassis belly crashes (>=300 N on pyramid stairs, >=340 N elsewhere).

    Tilted/fallen chassis impacts (-g_z < upright_min_gz) terminate immediately in 1 step.
    When ``upright_hold_steps > 1``, brief upright Step-1 bumper/belly taps (-g_z >= upright_min_gz)
    must persist for ``upright_hold_steps`` consecutive control steps (~80 ms at 4 steps) before
    terminating, preventing 1-tick false demotions while soft undesired_contacts (-2.5 @ 25 N +
    force-excess) still heavily penalizes every contact frame and true belly hangs still terminate.
    """
    on_pyramid = stairs(env)
    on_other_guarded = (
        corridor_stairs(env)
        | ramp_stairs(env)
        | _terrain_type_mask(
            env,
            (
                'flat', 'single_curb_step', 'crossfall', 'hf_pyramid_slope', 'hf_pyramid_slope_inv',
                'ramp_jump_drop', 'mountain_platform_gap', 'mountain_boulder_log',
                'mountain_scree_slope', 'mountain_narrow_bridge',
            ),
        )
    ) & (~on_pyramid)
    hit_pyramid = on_pyramid & lab_mdp.illegal_contact(env, float(threshold), sensor_cfg)
    hit_hard = on_other_guarded & lab_mdp.illegal_contact(env, float(non_pyramid_threshold), sensor_cfg)
    hit = hit_pyramid | hit_hard

    hold_n = int(upright_hold_steps)
    if hold_n <= 1:
        return hit

    scene = getattr(env, "scene", None)
    robot = None
    if scene is not None:
        if isinstance(scene, dict):
            robot = scene.get("robot")
        else:
            try:
                robot = scene["robot"]
            except Exception:
                robot = getattr(scene, "robot", None)
    grav_raw = getattr(getattr(robot, "data", None), "projected_gravity_b", None) if robot is not None else None
    if grav_raw is None:
        return hit
    upright = (-tensor(grav_raw)[:, 2]) >= float(upright_min_gz)

    state = getattr(env, "_thunder_base_contact_hold", None)
    step = getattr(env, "common_step_counter", None)
    if state is None or state["count"].shape != hit.shape or state["count"].device != hit.device:
        state = {
            "count": torch.zeros(hit.shape, device=hit.device, dtype=torch.long),
            "step": None,
            "result": torch.zeros_like(hit),
        }
        try:
            env._thunder_base_contact_hold = state
        except Exception:
            pass
    if step is None or state["step"] != step:
        ep_len = getattr(env, "episode_length_buf", None)
        prev_count = state["count"]
        if ep_len is not None:
            prev_count = torch.where(ep_len <= 1, torch.zeros_like(prev_count), prev_count)
        new_count = torch.where(hit & upright, prev_count + 1, torch.zeros_like(prev_count))
        state["count"] = new_count
        state["result"] = (hit & (~upright)) | (new_count >= hold_n)
        state["step"] = step
    return state["result"]


def feet_contact_without_cmd(env,sensor_cfg,command_name='base_velocity'):
    first=env.scene.sensors[sensor_cfg.name].compute_first_contact(env.step_dt)
    if not isinstance(first,torch.Tensor):first=first.torch
    return first[:,sensor_cfg.body_ids].sum(1).float()*(env.command_manager.get_command(command_name).norm(dim=1)<.1)*upright_scale(env)


class TouchdownVelocity(ManagerTermBase):
    def __init__(self,cfg,env):
        super().__init__(cfg,env)
        asset=cfg.params['asset_cfg'];sensor=cfg.params['sensor_cfg']
        asset_names=[env.scene[asset.name].body_names[i] for i in asset.body_ids]
        sensor_names=[env.scene.sensors[sensor.name].body_names[i] for i in sensor.body_ids]
        if asset_names!=sensor_names:raise ValueError('Touchdown robot/sensor body order differs')
        self.previous=torch.zeros((env.num_envs,len(asset.body_ids)),device=env.device)

    def reset(self,env_ids=None):
        self.previous[env_indices(env_ids,self.previous.shape[0],self.previous.device)]=0.

    def __call__(
        self,
        env,
        asset_cfg,
        sensor_cfg,
        velocity_threshold,
        stairs_down_scale=1.0,
        l1_scale=0.0,
        max_penalty=None,
        flat_scale=1.0,
        stairs_up_scale=1.0,
        stair_turn_scale=1.0,
        stair_turn_min_cmd=0.25,
        pure_yaw_scale=1.0,
        flat_lateral_scale=1.0,
        command_name="base_velocity",
        emergency_pitch_deg=0.0,
    ):
        first=env.scene.sensors[sensor_cfg.name].compute_first_contact(env.step_dt)
        if not isinstance(first,torch.Tensor):first=first.torch
        excess=(-self.previous-float(velocity_threshold)).clamp_min(0.)
        per_wheel=excess.square()
        if float(l1_scale)>0.:
            per_wheel=per_wheel+float(l1_scale)*excess
        cost=(first[:,sensor_cfg.body_ids].float()*per_wheel).sum(1)
        self.previous.copy_(env.scene[asset_cfg.name].data.body_lin_vel_w.torch[:,asset_cfg.body_ids,2])
        mult=torch.ones_like(cost)
        if float(flat_scale)!=1.0:
            on_smooth=_terrain_type_mask(env,SMOOTH_ROLLING_TERRAINS)
            mult=torch.where(on_smooth,torch.full_like(mult,float(flat_scale)),mult)
        on_sd=None
        if float(stairs_down_scale)!=1.0:
            on_sd=_terrain_type_mask(env,STAIRS_DOWN_TERRAINS)
            mult=torch.where(on_sd,torch.full_like(mult,float(stairs_down_scale)),mult)
        if float(stairs_up_scale)!=1.0:
            on_su=_terrain_type_mask(env,STAIRS_UP_TERRAINS)
            if on_sd is not None:
                on_su=on_su&(~on_sd)
            mult=torch.where(on_su,torch.full_like(mult,float(stairs_up_scale)),mult)
        if float(stair_turn_scale)!=1.0:
            on_turn=_stair_turn_scale_mask(env,command_name,stair_turn_scale,stair_turn_min_cmd)
            if on_turn is not None:
                mult=torch.where(on_turn,torch.minimum(mult,torch.full_like(mult,float(stair_turn_scale))),mult)
        if float(pure_yaw_scale)!=1.0:
            on_py=_flat_pure_yaw_scale_mask(env,command_name,pure_yaw_scale)
            mult=_blend_relax_scale(mult,on_py,pure_yaw_scale)
        if float(flat_lateral_scale)!=1.0:
            on_lat=_flat_lateral_scale_mask(env,command_name,flat_lateral_scale)
            mult=_blend_relax_scale(mult,on_lat,flat_lateral_scale)
        cost=cost*mult
        if float(emergency_pitch_deg)>0.0:
            rdata=getattr(env.scene[asset_cfg.name],'data',None)
            grav_raw=getattr(rdata,'projected_gravity_b',None) if rdata is not None else None
            if grav_raw is not None:
                g=tensor(grav_raw)
                down=(-g[:,2]).clamp_min(1.0e-6)
                pitch=torch.atan2(g[:,0].abs(),torch.hypot(g[:,1],down))
                emerg_gate=(1.0-(pitch-math.radians(float(emergency_pitch_deg))).clamp_min(0.0)/math.radians(14.0)).clamp(0.0,1.0)
                cost=cost*emerg_gate
        if max_penalty is not None:
            cost=cost.clamp(max=float(max_penalty))
        _, _, exempt_land = _airborne_landing_exempt_mask(env, command_name)
        if exempt_land is not None:
            cost = torch.where(exempt_land, torch.zeros_like(cost), cost)
        return cost


def terrain_aware_contact_forces(
    env,
    threshold: float,
    sensor_cfg,
    command_name: str = "base_velocity",
) -> torch.Tensor:
    """Standard wheel contact-force guard, delegated cleanly to RampFlightAndLandingControl during drop landings."""
    cost = lab_mdp.contact_forces(env, float(threshold), sensor_cfg)
    _, _, exempt_land = _airborne_landing_exempt_mask(env, command_name)
    if exempt_land is not None:
        cost = torch.where(exempt_land, torch.zeros_like(cost), cost)
    return cost


def airborne_wheel_descent_l2(
    env,
    asset_cfg,
    sensor_cfg,
    command_name: str = "base_velocity",
    force_threshold: float = 10.0,
    flat_vel_threshold: float = AIRBORNE_WHEEL_DESCENT_FLAT_THRESH_MPS,
    stairs_down_vel_threshold: float = AIRBORNE_WHEEL_DESCENT_STAIRS_DOWN_THRESH_MPS,
    l1_scale: float = AIRBORNE_WHEEL_DESCENT_L1_SCALE,
    flat_scale: float = AIRBORNE_WHEEL_DESCENT_FLAT_SCALE,
    stairs_down_scale: float = AIRBORNE_WHEEL_DESCENT_STAIRS_DOWN_SCALE,
    stairs_up_scale: float = AIRBORNE_WHEEL_DESCENT_STAIRS_UP_SCALE,
    stair_turn_scale: float = AIRBORNE_WHEEL_DESCENT_STAIR_TURN_SCALE,
    stair_turn_min_cmd: float = 0.25,
    pure_yaw_scale: float = 1.0,
    flat_lateral_scale: float = 1.0,
    emergency_pitch_deg: float = STAIRS_DOWN_EMERGENCY_PITCH_DEG,
    max_penalty: float = AIRBORNE_WHEEL_DESCENT_MAX_PENALTY,
) -> torch.Tensor:
    """Dense pre-touchdown probing descent cap solving blind-Student free-fall slams.

    Penalizes excessive downward world-Z velocity on airborne wheels BEFORE first contact, forcing
    both Teacher and blind Student to lower each wheel at a controlled cat-paw speed instead of
    free-falling at 2-3 m/s and relying on height-scan last-millisecond braking. Strictly terrain-gated:
    1.8x on stairs_down (deadband 0.78 m/s clears brisk descent), 1.2x on flat/slopes (0.45 m/s;
    exact 0.0 during 4-wheel rolling), 0.0x on stairs_up, 0.35x on stair turns, and 0.0 above 40 deg shove.
    """
    sensor_data = env.scene.sensors[sensor_cfg.name].data
    raw_f = getattr(sensor_data, "net_normal_forces_w", None)
    if raw_f is None:
        raw_f = sensor_data.net_forces_w
    forces = tensor(raw_f)[:, sensor_cfg.body_ids, :].norm(dim=-1)
    airborne = forces < float(force_threshold)

    rdata = env.scene[asset_cfg.name].data
    vz_w = tensor(rdata.body_lin_vel_w)[:, asset_cfg.body_ids, 2]

    n_envs = vz_w.shape[0]
    on_smooth = _terrain_type_mask(env, SMOOTH_ROLLING_TERRAINS) if (hasattr(env, "num_envs") and hasattr(env, "device")) else torch.zeros(n_envs, device=vz_w.device, dtype=torch.bool)
    on_sd = _terrain_type_mask(env, STAIRS_DOWN_TERRAINS) if (hasattr(env, "num_envs") and hasattr(env, "device")) else torch.zeros(n_envs, device=vz_w.device, dtype=torch.bool)
    on_su = (~on_sd) & (_terrain_type_mask(env, STAIRS_UP_TERRAINS) if (hasattr(env, "num_envs") and hasattr(env, "device")) else torch.zeros(n_envs, device=vz_w.device, dtype=torch.bool))

    thresh = torch.where(
        on_smooth,
        torch.full((n_envs,), float(flat_vel_threshold), device=vz_w.device, dtype=vz_w.dtype),
        torch.full((n_envs,), float(stairs_down_vel_threshold), device=vz_w.device, dtype=vz_w.dtype),
    ).unsqueeze(1)
    excess = (-vz_w - thresh).clamp_min(0.0)
    per_wheel = excess.square()
    if float(l1_scale) > 0.0:
        per_wheel = per_wheel + float(l1_scale) * excess
    cost = (airborne.to(dtype=vz_w.dtype) * per_wheel).sum(dim=1).clamp(max=float(max_penalty))

    mult = torch.ones_like(cost)
    if float(flat_scale) != 1.0:
        mult = torch.where(on_smooth, torch.full_like(mult, float(flat_scale)), mult)
    if float(stairs_down_scale) != 1.0:
        mult = torch.where(on_sd, torch.full_like(mult, float(stairs_down_scale)), mult)
    if float(stairs_up_scale) != 1.0:
        mult = torch.where(on_su, torch.full_like(mult, float(stairs_up_scale)), mult)
    on_turn = _stair_turn_scale_mask(env, command_name, stair_turn_scale, stair_turn_min_cmd)
    if on_turn is not None:
        mult = torch.where(on_turn, torch.minimum(mult, torch.full_like(mult, float(stair_turn_scale))), mult)
    on_py = _flat_pure_yaw_scale_mask(env, command_name, pure_yaw_scale)
    mult = _blend_relax_scale(mult, on_py, pure_yaw_scale)
    on_lat = _flat_lateral_scale_mask(env, command_name, flat_lateral_scale)
    mult = _blend_relax_scale(mult, on_lat, flat_lateral_scale)
    cost = cost * mult

    grav_raw = getattr(rdata, "projected_gravity_b", None)
    if grav_raw is not None:
        g = tensor(grav_raw)
        cost = cost * (-g[:, 2]).clamp(0.0, 0.7) / 0.7
        if float(emergency_pitch_deg) > 0.0:
            down = (-g[:, 2]).clamp_min(1.0e-6)
            pitch = torch.atan2(g[:, 0].abs(), torch.hypot(g[:, 1], down))
            emerg_gate = (
                1.0 - (pitch - math.radians(float(emergency_pitch_deg))).clamp_min(0.0) / math.radians(14.0)
            ).clamp(0.0, 1.0)
            cost = cost * emerg_gate

    ep_len = getattr(env, "episode_length_buf", None)
    if ep_len is not None:
        cost = torch.where(ep_len <= 1, 0.0, cost)
    exempt_any, _, _ = _airborne_landing_exempt_mask(env, command_name)
    if exempt_any is not None:
        cost = torch.where(exempt_any, torch.zeros_like(cost), cost)
    return cost


def stairs_down_soft_descent(
    env,
    sensor_cfg,
    force_threshold: float = 10.0,
    impact_threshold_n: float = STAIRS_DOWN_IMPACT_THRESHOLD_N,
    impact_scale_n: float = STAIRS_DOWN_IMPACT_SCALE_N,
    max_vz_mps: float = STAIRS_DOWN_MAX_VZ_MPS,
    max_penalty: float = STAIRS_DOWN_SOFT_DESCENT_MAX_PENALTY,
    asset_cfg=None,
    max_leg_vel_rad_s: float = STAIRS_DOWN_MAX_LEG_VEL_RAD_S,
    leg_vel_scale_rad_s: float = STAIRS_DOWN_LEG_VEL_SCALE_RAD_S,
    emergency_pitch_deg: float = STAIRS_DOWN_EMERGENCY_PITCH_DEG,
    wheel_asset_cfg=None,
    endo_min_wheel_rad_s: float = STAIRS_DOWN_ENDO_BRAKE_MIN_WHEEL_RAD_S,
    endo_max_penalty: float = STAIRS_DOWN_ENDO_BRAKE_MAX_PENALTY,
    wheel_axis_signs: tuple[float, ...] = URDF_WHEEL_AXIS_SIGNS,
) -> torch.Tensor:
    """Eliminate stiff skateboard-drop bouncing & single-calf landing snaps on stairs_down.

    Strictly zero on all non-stairs-down terrains. On ``STAIRS_DOWN_TERRAINS``, penalizes:
    (1) >=3 wheels launching airborne simultaneously (0 penalty for 1-2 wheel walk steps),
    (2) peak single-wheel impact forces above ``impact_threshold_n``,
    (3) sudden vertical plunges/bounces above ``max_vz_mps``,
    (4) pitch-rate whipping (``wy^2``), and
    (5) high-speed thigh/calf flexion snaps above ``max_leg_vel_rad_s`` (4.5 rad/s deadband:
        0 for smooth stepping, steep cost for 8-13.5 rad/s rear-calf touchdown regen spikes).
    """
    sensor_data = env.scene.sensors[sensor_cfg.name].data
    raw_forces = getattr(sensor_data, "net_normal_forces_w", None)
    if raw_forces is None:
        raw_forces = sensor_data.net_forces_w
    forces = tensor(raw_forces)[:, sensor_cfg.body_ids, :].norm(dim=-1)
    data = env.scene["robot"].data
    vz_b = tensor(data.root_lin_vel_b)[:, 2]
    # v0.0.19p: Speed-aware downhill headroom strictly for |cmd_vx| > 1.0 m/s (0% change at normal <=1.0 m/s!)
    cmd_vx_abs = torch.zeros_like(vz_b)
    cmd_mgr_sd = getattr(env, "command_manager", None)
    if cmd_mgr_sd is not None and callable(getattr(cmd_mgr_sd, "get_command", None)):
        try:
            cmd_sd = cmd_mgr_sd.get_command("base_velocity")
            if cmd_sd is not None and cmd_sd.shape[1] >= 1:
                cmd_vx_abs = cmd_sd[:, 0].abs().to(device=vz_b.device, dtype=vz_b.dtype)
        except Exception:
            pass
    fast_exc = (cmd_vx_abs - 0.85).clamp(0.0, 2.15)
    airborne_cnt = (forces < float(force_threshold)).float().sum(dim=1)
    air_scale_fast = 1.0 - 0.70 * (cmd_vx_abs - 1.05).clamp(0.0, 1.0)
    full_air_cost = air_scale_fast * (airborne_cnt - 2.0).clamp_min(0.0).square()

    # Check history peak if available so sub-step landing spikes are caught cleanly.
    raw_hist = getattr(sensor_data, "net_normal_forces_w_history", None)
    if raw_hist is not None:
        peak_f = tensor(raw_hist)[:, :, sensor_cfg.body_ids, :].norm(dim=-1).amax(dim=1)
    else:
        peak_f = forces
    robot_sd = env.scene["robot"] if isinstance(env.scene, dict) else getattr(env.scene, "robot", None)
    if robot_sd is None:
        try:
            robot_sd = env.scene["robot"]
        except Exception:
            robot_sd = None
    sd_load = _robot_load_scale(env, robot_sd, peak_f.device, peak_f.dtype) if robot_sd is not None else None
    imp_base = (float(impact_threshold_n) + 280.0 * fast_exc).unsqueeze(1)
    if sd_load is not None:
        sd_imp_thresh = imp_base * sd_load.unsqueeze(1)
        sd_imp_scale = float(impact_scale_n) * sd_load.unsqueeze(1)
    else:
        sd_imp_thresh = imp_base
        sd_imp_scale = float(impact_scale_n)
    impact_cost = ((peak_f - sd_imp_thresh).clamp_min(0.0) / sd_imp_scale).square().sum(dim=1)
    max_vz = float(max_vz_mps) + 0.45 * fast_exc
    # Allow steady downhill speed up to max_vz downward; curb ballistic plunges and upward rebounds (>0.4*max_vz).
    down_excess = (-vz_b - max_vz).clamp_min(0.0)
    up_excess = (vz_b - 0.4 * max_vz).clamp_min(0.0)
    vz_cost = down_excess.square() + up_excess.square()
    wy_cost = 0.25 * tensor(data.root_ang_vel_b)[:, 1].square()

    leg_vel_cost = torch.zeros_like(wy_cost)
    if (
        asset_cfg is not None
        and float(max_leg_vel_rad_s) > 0.0
        and getattr(data, "joint_vel", None) is not None
    ):
        leg_dq = tensor(data.joint_vel)[:, asset_cfg.joint_ids]
        eff_leg_vel_lim = (float(max_leg_vel_rad_s) + 2.5 * fast_exc).unsqueeze(1)
        dq_exc = (leg_dq.abs() - eff_leg_vel_lim).clamp_min(0.0) / max(float(leg_vel_scale_rad_s), 0.1)
        leg_vel_cost = dq_exc.square().sum(dim=1)

    # During extreme downhill nose-dive (>emergency_pitch_deg from a 200 N forward shove), attenuate
    # BOTH leg-vel AND vertical-descent damping linearly to 0 over 14 deg so front wheels can roll
    # forward/downward under the falling CG instead of slamming front brakes into a 70 deg endo flip.
    endo_brake_cost = torch.zeros_like(wy_cost)
    if getattr(data, "projected_gravity_b", None) is not None:
        g = tensor(data.projected_gravity_b)
        down = (-g[:, 2]).clamp_min(1.0e-6)
        pitch = torch.atan2(g[:, 0].abs(), torch.hypot(g[:, 1], down))
        if float(emergency_pitch_deg) > 0.0:
            p_lo = math.radians(float(emergency_pitch_deg))
            p_span = math.radians(14.0)
            emerg_gate = (1.0 - (pitch - p_lo).clamp_min(0.0) / p_span).clamp(0.0, 1.0)
            leg_vel_cost = leg_vel_cost * emerg_gate
            vz_cost = vz_cost * emerg_gate
        # Anti-endo front-wheel forward-catch guard: during a downhill nose-dive shove (nose pitching down
        # g_x > 0, pitch > 32 deg, wy > 0.55 rad/s, vx > 0.55 m/s; 0 false triggers on normal S2 <=31 deg),
        # penalize BOTH reverse-braking wheel commands (zero-lag gradient directly into FR/FL action heads)
        # AND slow/reverse wheel velocities while leaving rear wheels free to anchor the tail down.
        if wheel_asset_cfg is not None and getattr(data, "joint_vel", None) is not None:
            w_vel = tensor(data.joint_vel)[:, wheel_asset_cfg.joint_ids]
            nose_pitch = torch.atan2(g[:, 0], torch.hypot(g[:, 1], down))
            vx_b = tensor(data.root_lin_vel_b)[:, 0]
            wy_b = tensor(data.root_ang_vel_b)[:, 1]
            rear_pair_air = (forces[:, 2] < float(force_threshold)) & (forces[:, 3] < float(force_threshold))
            nose_diving = (
                ((nose_pitch > math.radians(31.5)) & rear_pair_air & (wy_b > 0.45) & (vx_b > 0.72))
                | ((nose_pitch > math.radians(36.5)) & (wy_b > 0.85) & (vx_b > 0.75))
                | ((nose_pitch > math.radians(41.0)) & (vx_b > 0.80))
                | ((nose_pitch > math.radians(42.0)) & (rear_pair_air | (wy_b > 0.35)))
                | (nose_pitch > math.radians(45.0))
            )
            fr_fwd = w_vel[:, 0] * float(wheel_axis_signs[0])
            fl_fwd = w_vel[:, 1] * float(wheel_axis_signs[1])
            min_w_cmd = torch.maximum(
                torch.full_like(vx_b, float(endo_min_wheel_rad_s)),
                vx_b / float(THUNDER_WHEEL_RADIUS_M) + 2.0,
            ).clamp(max=22.0)
            min_w_vel = (min_w_cmd - 1.5).clamp_min(2.0)
            def_fr = ((min_w_vel - fr_fwd).clamp_min(0.0) / 3.5).square()
            def_fl = ((min_w_vel - fl_fwd).clamp_min(0.0) / 3.5).square()
            cmd_def = torch.zeros_like(def_fr)
            act_mgr = getattr(env, "action_manager", None)
            if act_mgr is not None:
                w_cmd = None
                get_term = getattr(act_mgr, "get_term", None)
                if callable(get_term):
                    try:
                        w_term = get_term("joint_vel")
                        raw_w = getattr(w_term, "raw_actions", None)
                        if raw_w is not None and raw_w.shape[-1] >= 2:
                            scale = getattr(w_term, "_scale", 5.0)
                            w_cmd = tensor(raw_w)[:, :2] * (float(scale) if isinstance(scale, (int, float)) else 5.0)
                    except Exception:
                        w_cmd = None
                if w_cmd is None and getattr(act_mgr, "action", None) is not None:
                    act_t = tensor(act_mgr.action)
                    if act_t.shape[-1] >= 14:
                        w_cmd = act_t[:, 12:14] * 5.0
                if w_cmd is not None:
                    fr_cmd_fwd = w_cmd[:, 0] * float(wheel_axis_signs[0])
                    fl_cmd_fwd = w_cmd[:, 1] * float(wheel_axis_signs[1])
                    cmd_def = (
                        ((min_w_cmd - fr_cmd_fwd).clamp_min(0.0) / 3.0).square()
                        + ((min_w_cmd - fl_cmd_fwd).clamp_min(0.0) / 3.0).square()
                    )
            endo_brake_cost = torch.where(nose_diving, def_fr + def_fl + cmd_def, 0.0).clamp(max=float(endo_max_penalty))

    total = (full_air_cost + impact_cost + vz_cost + wy_cost + leg_vel_cost).clamp(max=float(max_penalty))
    if getattr(data, "projected_gravity_b", None) is not None:
        total = total * (-tensor(data.projected_gravity_b)[:, 2]).clamp(0.0, 0.7) / 0.7
    # Add unattenuated anti-endo catch cost AFTER max_penalty & tilt scaling so 45-65 deg nose-dives keep full gradient.
    total = total + endo_brake_cost
    on_sd = _terrain_type_mask(env, STAIRS_DOWN_TERRAINS)
    return torch.where(on_sd, total, 0.0)


class StairStraightCourse(ManagerTermBase):
    """Keep straight stair traversal aligned without penalizing forward climbing speed.

    Strictly active on stairs when commanded straight (``|cmd_vx| > min_vx_mps``, ``|cmd_vy| < max_vy_mps``,
    ``|cmd_wz| < max_wz_rad_s``). Snapshots ``ref_yaw`` upon entering each straight-stair segment and
    allows a ``+-yaw_deadband_rad`` (default +-3 deg) heading band so front wheels can freely stagger
    over risers. Deliberately omits integrated lateral position (``lat_err = integral(v*sin(dyaw))``)
    so slowing down at Step 1 or on steep stairs never lowers penalty; penalizes only excess heading
    error, body-frame lateral velocity ``vy``, and yaw-rate spikes ``wz``.
    """

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.ref_yaw = torch.zeros(env.num_envs, device=env.device)
        self.active_prev = torch.zeros(env.num_envs, device=env.device, dtype=torch.bool)
        self.is_square_stair = torch.zeros(env.num_envs, device=env.device, dtype=torch.bool)

    def reset(self, env_ids=None):
        ids = env_indices(env_ids, self.ref_yaw.shape[0], self.ref_yaw.device)
        self.active_prev[ids] = False
        if getattr(self, "is_square_stair", None) is not None:
            self.is_square_stair[ids] = False

    def __call__(
        self,
        env,
        command_name: str = "base_velocity",
        min_vx_mps: float = 0.10,
        max_vy_mps: float = 0.05,
        max_wz_rad_s: float = 0.05,
        yaw_deadband_rad: float = STAIR_STRAIGHT_YAW_DEADBAND_RAD,
        roll_deadband: float = STAIR_STRAIGHT_ROLL_DEADBAND,
        roll_l1_weight: float = STAIR_STRAIGHT_ROLL_L1_WEIGHT,
        roll_weight: float = STAIR_STRAIGHT_ROLL_WEIGHT,
        down_roll_deadband: float = STAIR_STRAIGHT_DOWN_ROLL_DEADBAND,
        down_roll_l1_weight: float = STAIR_STRAIGHT_DOWN_ROLL_L1_WEIGHT,
        down_roll_weight: float = STAIR_STRAIGHT_DOWN_ROLL_WEIGHT,
        emergency_pitch_deg: float = STAIRS_DOWN_EMERGENCY_PITCH_DEG,
        yaw_l1_weight: float = STAIR_STRAIGHT_YAW_L1_WEIGHT,
        yaw_weight: float = STAIR_STRAIGHT_YAW_WEIGHT,
        vy_deadband_mps: float = STAIR_STRAIGHT_VY_DEADBAND_MPS,
        vy_l1_weight: float = STAIR_STRAIGHT_VY_L1_WEIGHT,
        vy_weight: float = STAIR_STRAIGHT_VY_WEIGHT,
        wz_deadband_rad_s: float = STAIR_STRAIGHT_WZ_DEADBAND_RAD_S,
        wz_weight: float = STAIR_STRAIGHT_WZ_WEIGHT,
        normal_realign_prob: float = STAIR_NORMAL_REALIGN_PROB,
        stairs_down_scale: float = STAIR_STRAIGHT_DOWN_SCALE,
        flat_scale: float = FLAT_STRAIGHT_COURSE_SCALE,
        scree_scale: float = SCREE_STRAIGHT_COURSE_SCALE,
        max_penalty: float = STAIR_STRAIGHT_MAX_PENALTY,
        terrains: tuple[str, ...] = STAIRS_UP_TERRAINS + STAIRS_DOWN_TERRAINS + CROSSFALL_TERRAINS + STEEP_SLOPE_TERRAINS + ("flat",),
    ) -> torch.Tensor:
        cmd = env.command_manager.get_command(command_name)
        on_course = _terrain_type_mask(env, terrains)
        straight_cmd = (
            on_course
            & (cmd[:, 0].abs() > float(min_vx_mps))
            & (cmd[:, 1].abs() < float(max_vy_mps))
            & (cmd[:, 2].abs() < float(max_wz_rad_s))
        )
        data = env.scene["robot"].data
        _, _, yaw = euler_xyz_from_quat(tensor(data.root_quat_w))

        entered = straight_cmd & (~self.active_prev)
        ep_len = getattr(env, "episode_length_buf", None)
        if ep_len is not None:
            entered = entered | (straight_cmd & (ep_len <= 1))
        cardinal = torch.round(yaw / (math.pi / 2.0)) * (math.pi / 2.0)
        off_cardinal = wrap_to_pi(yaw - cardinal).abs()
        on_stairs_up = _terrain_type_mask(env, STAIRS_UP_TERRAINS)
        realign_prob = float(normal_realign_prob)
        if realign_prob > 0.0:
            # Snap mild oblique straight-up spawns (<=12.6 deg) back to true stair normal;
            # never snap steep 20-35 deg oblique climbs (C3_02) or stairs_down.
            realign_mask = (
                entered
                & on_stairs_up
                & (off_cardinal > 0.02)
                & (off_cardinal < 0.22)
                & (torch.rand_like(yaw) < realign_prob)
            )
            entry_ref = torch.where(realign_mask, cardinal, yaw)
        else:
            entry_ref = yaw
        self.ref_yaw = torch.where(entered, entry_ref, self.ref_yaw)
        if getattr(self, "is_square_stair", None) is None:
            self.is_square_stair = torch.zeros_like(self.active_prev)
        square_entry = wrap_to_pi(self.ref_yaw - cardinal).abs() < 0.09
        self.is_square_stair = torch.where(entered, square_entry, self.is_square_stair)
        self.active_prev = straight_cmd

        # Publish current straight-course reference so stair_straight_alignment_bonus shares exact ref_yaw.
        try:
            env._thunder_stair_straight_ref = (self.ref_yaw, straight_cmd)
        except Exception:
            pass

        dyaw = wrap_to_pi(yaw - self.ref_yaw)
        yaw_excess = (dyaw.abs() - float(yaw_deadband_rad)).clamp_min(0.0)
        if getattr(data, "root_lin_vel_b", None) is not None:
            vel_b = tensor(data.root_lin_vel_b)
            vx_b, vy_b = vel_b[:, 0], vel_b[:, 1]
            # Course-perpendicular drift velocity catches crooked walking (vx*sin(dyaw)) even when vy_b == 0.
            vy_course = vx_b * torch.sin(dyaw) + vy_b * torch.cos(dyaw)
        else:
            vy_course = torch.zeros_like(yaw)
        wz = tensor(data.root_ang_vel_b)[:, 2]
        wz_excess = (wz.abs() - float(wz_deadband_rad_s)).clamp_min(0.0)

        yaw_cost = float(yaw_l1_weight) * yaw_excess + float(yaw_weight) * yaw_excess.square()
        vy_excess = (vy_course.abs() - float(vy_deadband_mps)).clamp_min(0.0)
        lat_cost = (
            float(vy_l1_weight) * vy_excess
            + float(vy_weight) * vy_excess.square()
            + float(wz_weight) * wz_excess.square()
        )
        roll_cost = torch.zeros_like(yaw_cost)
        on_stairs_down = _terrain_type_mask(env, STAIRS_DOWN_TERRAINS)
        if getattr(data, "projected_gravity_b", None) is not None:
            g = tensor(data.projected_gravity_b)
            gy_excess = (g[:, 1].abs() - float(roll_deadband)).clamp_min(0.0)
            up_roll_cost = torch.where(
                on_stairs_up & self.is_square_stair,
                float(roll_l1_weight) * gy_excess + float(roll_weight) * gy_excess.square(),
                0.0,
            )
            dn_roll_cost = torch.zeros_like(up_roll_cost)
            if float(down_roll_l1_weight) > 0.0 or float(down_roll_weight) > 0.0:
                dn_gy_exc = (g[:, 1].abs() - float(down_roll_deadband)).clamp_min(0.0)
                dn_raw = float(down_roll_l1_weight) * dn_gy_exc + float(down_roll_weight) * dn_gy_exc.square()
                if float(emergency_pitch_deg) > 0.0:
                    down = (-g[:, 2]).clamp_min(1.0e-6)
                    pitch = torch.atan2(g[:, 0].abs(), torch.hypot(g[:, 1], down))
                    emerg_gate = (
                        1.0 - (pitch - math.radians(float(emergency_pitch_deg))).clamp_min(0.0) / math.radians(14.0)
                    ).clamp(0.0, 1.0)
                    dn_raw = dn_raw * emerg_gate
                dn_roll_cost = torch.where(on_stairs_down & (~on_stairs_up) & self.is_square_stair, dn_raw, 0.0)
            roll_cost = up_roll_cost + dn_roll_cost

        cost = (yaw_cost + lat_cost + roll_cost).clamp(max=float(max_penalty))
        if float(stairs_down_scale) != 1.0:
            cost = torch.where(on_stairs_down, cost * float(stairs_down_scale), cost)
        if float(flat_scale) != 1.0:
            on_flat = _terrain_type_mask(env, ("flat",)) & (
                ~_terrain_type_mask(
                    env,
                    STAIRS_UP_TERRAINS + STAIRS_DOWN_TERRAINS + CROSSFALL_TERRAINS + STEEP_SLOPE_TERRAINS,
                )
            )
            cost = torch.where(on_flat, cost * float(flat_scale), cost)
        if float(scree_scale) != 1.0:
            on_scree = _terrain_type_mask(env, SCREE_SLOPE_TERRAINS) & (~(on_stairs_up | on_stairs_down))
            cost = torch.where(on_scree, cost * float(scree_scale), cost)
        if getattr(data, "projected_gravity_b", None) is not None:
            cost = cost * (-tensor(data.projected_gravity_b)[:, 2]).clamp(0.0, 0.7) / 0.7
        return torch.where(straight_cmd, cost, 0.0)


class StairStraightAlignmentBonus(ManagerTermBase):
    """Positive speed x straightness reward on straight stairs: fast & dead-straight wins, crooked or slow loses.

    Shares ``ref_yaw`` with ``StairStraightCourse`` when active (or snapshots its own if standalone).
    At dyaw = 0 deg & full commanded speed returns +1.0; at +5.8 deg crooked returns ~0.0002; standing
    still returns 0.0 so the policy can never farm straightness by crawling.
    """

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.ref_yaw = torch.zeros(env.num_envs, device=env.device)
        self.active_prev = torch.zeros(env.num_envs, device=env.device, dtype=torch.bool)

    def reset(self, env_ids=None):
        ids = env_indices(env_ids, self.ref_yaw.shape[0], self.ref_yaw.device)
        self.active_prev[ids] = False

    def __call__(
        self,
        env,
        command_name: str = "base_velocity",
        min_vx_mps: float = 0.10,
        max_vy_mps: float = 0.05,
        max_wz_rad_s: float = 0.05,
        yaw_std_rad: float = STAIR_STRAIGHT_ALIGN_YAW_STD_RAD,
        terrains: tuple[str, ...] = STAIRS_UP_TERRAINS + STAIRS_DOWN_TERRAINS,
    ) -> torch.Tensor:
        cmd = env.command_manager.get_command(command_name)
        on_stairs = _terrain_type_mask(env, terrains)
        straight_cmd = (
            on_stairs
            & (cmd[:, 0].abs() > float(min_vx_mps))
            & (cmd[:, 1].abs() < float(max_vy_mps))
            & (cmd[:, 2].abs() < float(max_wz_rad_s))
        )
        data = env.scene["robot"].data
        _, _, yaw = euler_xyz_from_quat(tensor(data.root_quat_w))
        shared = getattr(env, "_thunder_stair_straight_ref", None)
        if shared is not None and shared[0].shape == yaw.shape:
            ref_yaw = shared[0]
        else:
            entered = straight_cmd & (~self.active_prev)
            ep_len = getattr(env, "episode_length_buf", None)
            if ep_len is not None:
                entered = entered | (straight_cmd & (ep_len <= 1))
            self.ref_yaw = torch.where(entered, yaw, self.ref_yaw)
            self.active_prev = straight_cmd
            ref_yaw = self.ref_yaw

        dyaw = wrap_to_pi(yaw - ref_yaw)
        align = torch.exp(-(dyaw / max(float(yaw_std_rad), 1.0e-4)).square())
        vel_b = tensor(data.root_lin_vel_b)
        v_along_ref = vel_b[:, 0] * torch.cos(dyaw) - vel_b[:, 1] * torch.sin(dyaw)
        signed_progress = v_along_ref * torch.sign(cmd[:, 0])
        cmd_abs = cmd[:, 0].abs().clamp_min(0.15)
        speed_frac = (signed_progress / cmd_abs).clamp(0.0, 1.0)
        # Gentle overspeed taper past 1.10x cmd_speed kills +15-27% slow-stair runaway without hurting normal stepping.
        overspeed = (signed_progress - 1.10 * cmd_abs).clamp_min(0.0)
        speed_frac = speed_frac * torch.exp(-(overspeed / 0.30).square())
        bonus = align * speed_frac
        if getattr(data, "projected_gravity_b", None) is not None:
            bonus = bonus * (-tensor(data.projected_gravity_b)[:, 2]).clamp(0.0, 0.7) / 0.7
        return torch.where(straight_cmd, bonus, 0.0)


def stair_riser_impact_l2(
    env,
    sensor_cfg,
    threshold_n: float = STAIR_RISER_IMPACT_THRESHOLD_N,
    scale_n: float = STAIR_RISER_IMPACT_SCALE_N,
    max_penalty: float = STAIR_RISER_IMPACT_MAX_PENALTY,
    terrains: tuple[str, ...] = STAIRS_UP_TERRAINS + ("single_curb_step",),
    command_name: str = "base_velocity",
) -> torch.Tensor:
    """Penalize violent horizontal wheel-into-riser impacts on upward stairs and wide-tread steps.

    Uses the horizontal component (Fx, Fy) of wheel contact normal forces across physics substeps:
    flat treads carry purely vertical (+Z) normal force (~0 horizontal), light blind Step-1 riser
    probing (<= threshold_n) is 100% free (zero stall risk), and pure spot-yaw turns on stairs are
    exempt so lateral wheel sweeping across risers during 180-deg turns (C3_05) is never damped.
    """
    sensor_data = env.scene.sensors[sensor_cfg.name].data
    raw_hist = getattr(sensor_data, "net_normal_forces_w_history", None)
    if raw_hist is not None:
        horiz_hist = tensor(raw_hist)[:, :, sensor_cfg.body_ids, :2]
        peak_fxy = torch.linalg.norm(horiz_hist, dim=-1).amax(dim=1)
    else:
        raw_forces = getattr(sensor_data, "net_normal_forces_w", None)
        if raw_forces is None:
            raw_forces = sensor_data.net_forces_w
        peak_fxy = torch.linalg.norm(tensor(raw_forces)[:, sensor_cfg.body_ids, :2], dim=-1)
    riser_fast = torch.zeros(peak_fxy.shape[0], device=peak_fxy.device, dtype=peak_fxy.dtype)
    cmd_mgr_ri = getattr(env, "command_manager", None)
    if cmd_mgr_ri is not None and callable(getattr(cmd_mgr_ri, "get_command", None)):
        try:
            cmd_ri = cmd_mgr_ri.get_command(command_name)
            if cmd_ri is not None and cmd_ri.shape[1] >= 1:
                riser_fast = (cmd_ri[:, 0].abs() - 1.0).clamp(0.0, 2.0).to(device=peak_fxy.device, dtype=peak_fxy.dtype)
        except Exception:
            pass
    eff_riser_thr = (float(threshold_n) + 180.0 * riser_fast).unsqueeze(1)
    excess = ((peak_fxy - eff_riser_thr).clamp_min(0.0) / max(float(scale_n), 1.0)).square()
    cost = excess.sum(dim=1).clamp(max=float(max_penalty))
    robot = env.scene.get("robot") if isinstance(env.scene, dict) else getattr(env.scene, "robot", None)
    if robot is None:
        try:
            robot = env.scene["robot"]
        except Exception:
            robot = None
    data = getattr(robot, "data", None)
    if data is not None and getattr(data, "projected_gravity_b", None) is not None:
        cost = cost * (-tensor(data.projected_gravity_b)[:, 2]).clamp(0.0, 0.7) / 0.7
    on_climb = _terrain_type_mask(env, terrains)
    if getattr(env, "command_manager", None) is not None:
        # Exempt both spot-yaw and active moving stair turns (|cmd_wz| >= 0.25) so oblique riser
        # step-overs during moving turns never incur horizontal contact drag.
        cmd_ri = env.command_manager.get_command(command_name)
        turning_cmd = (cmd_ri[:, 2].abs() >= 0.25) | (cmd_ri[:, 1].abs() >= 0.20)
        on_climb = on_climb & (~_pure_yaw_cmd_mask(env, command_name)) & (~turning_cmd)
    return torch.where(on_climb, cost, 0.0)


def tilt_flags(gravity):
    roll=torch.atan2(-gravity[:,1],-gravity[:,2]).abs()
    pitch=torch.atan2(gravity[:,0],gravity[:,1:].norm(dim=1)).abs()
    return (roll>math.radians(50))|(pitch>math.radians(60)),gravity[:,2]>=0


def reset_stair_aligned(
    env,
    env_ids,
    pose_range,
    velocity_range,
    asset_cfg=SceneEntityCfg('robot'),
    oblique_prob: float = 0.0,
    oblique_max_rad: float = 0.0,
    ramp_stair_oblique_max_rad: float = 0.0,
    cross_slope_prob: float = 0.0,
    drop_reset_flat_prob: float = 0.0,
    drop_reset_ramp_prob: float = 0.0,
    drop_height_range: tuple[float, float] = DROP_RESET_HEIGHT_RANGE_M,
    drop_vx_range: tuple[float, float] = DROP_RESET_VX_RANGE_MPS,
    drop_vy_range: tuple[float, float] = DROP_RESET_VY_RANGE_MPS,
    drop_roll_max_rad: float = DROP_RESET_ROLL_MAX_RAD,
    drop_pitch_max_rad: float = DROP_RESET_PITCH_MAX_RAD,
):
    ids=env_indices(env_ids,env.num_envs,env.device)
    # Lab 3's namesake is a manager class; Go2 supplies the reusable function.
    go2_reset_root_state_uniform(env,ids,pose_range,velocity_range,asset_cfg)
    stair_ids=ids[stairs(env,assigned=True)[ids]]
    robot=env.scene[asset_cfg.name]
    if len(stair_ids):
        pose=robot.data.root_pose_w.torch[stair_ids].clone()
        roll,pitch,yaw=euler_xyz_from_quat(pose[:,3:7])
        orig_yaw=yaw.clone()
        yaw=torch.round(yaw/(math.pi/2))*(math.pi/2)
        if float(oblique_prob) > 0.0 and float(oblique_max_rad) > 0.0:
            oblique_mask = torch.rand(len(stair_ids), device=env.device) < float(oblique_prob)
            if bool(oblique_mask.any()):
                jitter = torch.empty(len(stair_ids), device=env.device, dtype=yaw.dtype).uniform_(
                    -float(oblique_max_rad), float(oblique_max_rad)
                )
                yaw = torch.where(oblique_mask, yaw + jitter, yaw)
        if float(cross_slope_prob) > 0.0:
            cross_mask = torch.rand(len(stair_ids), device=env.device) < float(cross_slope_prob)
            if bool(cross_mask.any()):
                yaw = torch.where(cross_mask, orig_yaw, yaw)
        pose[:,3:7]=quat_from_euler_xyz(roll,pitch,yaw)
        robot.write_root_pose_to_sim_index(root_pose=pose,env_ids=stair_ids)
    # Ramp-stair split corridors run along +-X: align to 0 or pi with optional diagonal seam-crossing offset.
    if float(oblique_prob) > 0.0 or float(ramp_stair_oblique_max_rad) > 0.0:
        rs_ids = ids[ramp_stairs(env, assigned=True)[ids]]
        if len(rs_ids):
            pose = robot.data.root_pose_w.torch[rs_ids].clone()
            roll, pitch, yaw = euler_xyz_from_quat(pose[:, 3:7])
            yaw = torch.where(torch.cos(yaw) >= 0.0, torch.zeros_like(yaw), torch.full_like(yaw, math.pi))
            if float(oblique_prob) > 0.0 and float(ramp_stair_oblique_max_rad) > 0.0:
                oblique_mask = torch.rand(len(rs_ids), device=env.device) < float(oblique_prob)
                if bool(oblique_mask.any()):
                    jitter = torch.empty(len(rs_ids), device=env.device, dtype=yaw.dtype).uniform_(
                        -float(ramp_stair_oblique_max_rad), float(ramp_stair_oblique_max_rad)
                    )
                    yaw = torch.where(oblique_mask, yaw + jitter, yaw)
            pose[:, 3:7] = quat_from_euler_xyz(roll, pitch, yaw)
            robot.write_root_pose_to_sim_index(root_pose=pose, env_ids=rs_ids)
    # v0.0.20a: Track per-env backward corridor spawning (yaw=pi, -vx climbing +X stairs backward).
    bw_flag = getattr(env, "_thunder_corridor_backward_spawn", None)
    if bw_flag is None or len(bw_flag) != int(env.num_envs) or bw_flag.device != env.device:
        bw_flag = torch.zeros(int(env.num_envs), device=env.device, dtype=torch.bool)
        env._thunder_corridor_backward_spawn = bw_flag
    bw_flag[ids] = False

    # One-way corridor stairs (long_stairs_up / wide_stairs_up) climb along +X from a 1.6 m depressed approach pad.
    cs_ids = ids[corridor_stairs(env, assigned=True)[ids]]
    if len(cs_ids):
        pose = robot.data.root_pose_w.torch[cs_ids].clone()
        origins = getattr(env.scene, "env_origins", None)
        if origins is not None:
            ox = origins[cs_ids, 0]
            pose[:, 0] = pose[:, 0].clamp(ox - 0.25, ox + 0.25)
        roll, pitch, yaw = euler_xyz_from_quat(pose[:, 3:7])
        yaw = torch.zeros_like(yaw)
        assigned_c = get_assigned_terrain_masks(env)
        zero_bc = torch.zeros(env.num_envs, device=env.device, dtype=torch.bool)
        is_corr_up = (assigned_c.get("long_stairs_up", zero_bc) | assigned_c.get("wide_stairs_up", zero_bc))[cs_ids]
        bw_base = float(STAIRS_UP_BACKWARD_CORRIDOR_PROB)
        step_cnt = getattr(env, 'common_step_counter', None)
        if step_cnt is not None:
            local_it_bw = float(step_cnt) / 24.0
            bw_span = max(float(STAIRS_UP_BACKWARD_RAMP_END_ITER - STAIRS_UP_BACKWARD_RAMP_START_ITER), 1.0)
            bw_alpha = max(0.0, min(1.0, (local_it_bw - float(STAIRS_UP_BACKWARD_RAMP_START_ITER)) / bw_span))
            bw_prob = bw_base * bw_alpha
        else:
            bw_prob = bw_base
        if bw_prob > 0.0 and bool(is_corr_up.any()):
            bw_mask = is_corr_up & (torch.rand(len(cs_ids), device=env.device) < bw_prob)
            if bool(bw_mask.any()):
                yaw = torch.where(bw_mask, torch.full_like(yaw, math.pi), yaw)
                bw_flag[cs_ids[bw_mask]] = True
        if float(oblique_prob) > 0.0 and float(oblique_max_rad) > 0.0:
            oblique_mask = torch.rand(len(cs_ids), device=env.device) < float(oblique_prob)
            if bool(oblique_mask.any()):
                jitter = torch.empty(len(cs_ids), device=env.device, dtype=yaw.dtype).uniform_(
                    -float(oblique_max_rad), float(oblique_max_rad)
                )
                yaw = torch.where(oblique_mask, wrap_to_pi(yaw + jitter), yaw)
        pose[:, 3:7] = quat_from_euler_xyz(roll, pitch, yaw)
        robot.write_root_pose_to_sim_index(root_pose=pose, env_ids=cs_ids)
    # Ramp-launch, cliff-drop & platform-gap lanes run strictly along +X from a flat run-up / elevated plateau.
    rj_ids = ids[ramp_jump_drops(env, assigned=True)[ids]]
    if len(rj_ids):
        pose = robot.data.root_pose_w.torch[rj_ids].clone()
        origins = getattr(env.scene, "env_origins", None)
        if origins is not None:
            ox = origins[rj_ids, 0]
            oy = origins[rj_ids, 1]
            pose[:, 0] = pose[:, 0].clamp(ox - 0.20, ox + 0.20)
            pose[:, 1] = pose[:, 1].clamp(oy - 1.10, oy + 1.10)
        roll, pitch, yaw = euler_xyz_from_quat(pose[:, 3:7])
        yaw = torch.zeros_like(yaw)
        ob_mask = torch.rand(len(rj_ids), device=env.device) < 0.25
        if bool(ob_mask.any()):
            jitter = torch.empty(len(rj_ids), device=env.device, dtype=yaw.dtype).uniform_(
                -math.radians(8.0), math.radians(8.0)
            )
            yaw = torch.where(ob_mask, jitter, yaw)
        pose[:, 3:7] = quat_from_euler_xyz(roll, pitch, yaw)
        robot.write_root_pose_to_sim_index(root_pose=pose, env_ids=rj_ids)
    # One-way mountain challenge corridors (scree slope, boulder-log, narrow bridge) run along +X.
    mtn_ids = ids[one_way_mountains(env, assigned=True)[ids]]
    if len(mtn_ids):
        pose = robot.data.root_pose_w.torch[mtn_ids].clone()
        origins = getattr(env.scene, "env_origins", None)
        assigned_m = get_assigned_terrain_masks(env)
        zero_bm = torch.zeros(env.num_envs, device=env.device, dtype=torch.bool)
        is_bridge = assigned_m.get("mountain_narrow_bridge", zero_bm)[mtn_ids]
        if origins is not None:
            ox = origins[mtn_ids, 0]
            oy = origins[mtn_ids, 1]
            pose[:, 0] = pose[:, 0].clamp(ox - 0.20, ox + 0.20)
            lat_lim = torch.where(is_bridge, torch.full_like(oy, 0.12), torch.full_like(oy, 0.90))
            pose[:, 1] = torch.clamp(pose[:, 1], oy - lat_lim, oy + lat_lim)
        roll, pitch, yaw = euler_xyz_from_quat(pose[:, 3:7])
        yaw = torch.zeros_like(yaw)
        ob_mask = (~is_bridge) & (torch.rand(len(mtn_ids), device=env.device) < 0.25)
        if bool(ob_mask.any()):
            jitter = torch.empty(len(mtn_ids), device=env.device, dtype=yaw.dtype).uniform_(
                -math.radians(10.0), math.radians(10.0)
            )
            yaw = torch.where(ob_mask, jitter, yaw)
        pose[:, 3:7] = quat_from_euler_xyz(roll, pitch, yaw)
        robot.write_root_pose_to_sim_index(root_pose=pose, env_ids=mtn_ids)
    # One-way corridor slopes (hf_pyramid_slope downhill & hf_pyramid_slope_inv uphill) run along +X.
    slp_ids = ids[corridor_slopes(env, assigned=True)[ids]]
    if len(slp_ids):
        pose = robot.data.root_pose_w.torch[slp_ids].clone()
        origins = getattr(env.scene, "env_origins", None)
        if origins is not None:
            ox = origins[slp_ids, 0]
            oy = origins[slp_ids, 1]
            pose[:, 0] = pose[:, 0].clamp(ox - 0.25, ox + 0.25)
            pose[:, 1] = pose[:, 1].clamp(oy - 0.85, oy + 0.85)
        roll, pitch, yaw = euler_xyz_from_quat(pose[:, 3:7])
        yaw = torch.zeros_like(yaw)
        ob_mask = torch.rand(len(slp_ids), device=env.device) < 0.25
        if bool(ob_mask.any()):
            jitter = torch.empty(len(slp_ids), device=env.device, dtype=yaw.dtype).uniform_(
                -math.radians(15.0), math.radians(15.0)
            )
            yaw = torch.where(ob_mask, jitter, yaw)
        pose[:, 3:7] = quat_from_euler_xyz(roll, pitch, yaw)
        robot.write_root_pose_to_sim_index(root_pose=pose, env_ids=slp_ids)
    # Clear drop-reset timer for all reset envs, then inject mid-air drop landings on flat & ramp_jump_drop.
    drop_timer = getattr(env, "_thunder_drop_reset_timer", None)
    if drop_timer is not None and drop_timer.shape[0] == env.num_envs:
        drop_timer[ids] = 0.0
    if float(drop_reset_flat_prob) > 0.0 or float(drop_reset_ramp_prob) > 0.0:
        if drop_timer is None or drop_timer.shape[0] != env.num_envs or drop_timer.device != env.device:
            drop_timer = torch.zeros(env.num_envs, device=env.device, dtype=torch.float32)
            env._thunder_drop_reset_timer = drop_timer
        assigned_masks = get_assigned_terrain_masks(env)
        zero_m = torch.zeros(env.num_envs, device=env.device, dtype=torch.bool)
        is_flat_id = assigned_masks.get("flat", zero_m)[ids]
        is_ramp_id = assigned_masks.get("ramp_jump_drop", zero_m)[ids]
        u_drop = torch.rand(len(ids), device=env.device)
        drop_sel = (is_flat_id & (u_drop < float(drop_reset_flat_prob))) | (
            is_ramp_id & (u_drop < float(drop_reset_ramp_prob))
        )
        if bool(drop_sel.any()):
            drop_ids = ids[drop_sel]
            drop_is_ramp = is_ramp_id[drop_sel]
            pose = robot.data.root_pose_w.torch[drop_ids].clone()
            h_lo, h_hi = float(drop_height_range[0]), float(drop_height_range[1])
            dh = torch.empty(len(drop_ids), device=env.device, dtype=pose.dtype).uniform_(h_lo, h_hi)
            pose[:, 2] = pose[:, 2] + dh
            _, _, yaw = euler_xyz_from_quat(pose[:, 3:7])
            r_lim = max(0.0, float(drop_roll_max_rad))
            p_lim = max(0.0, float(drop_pitch_max_rad))
            roll = torch.empty(len(drop_ids), device=env.device, dtype=yaw.dtype).uniform_(-r_lim, r_lim)
            pitch = torch.empty(len(drop_ids), device=env.device, dtype=yaw.dtype).uniform_(-p_lim, p_lim)
            pose[:, 3:7] = quat_from_euler_xyz(roll, pitch, yaw)
            robot.write_root_pose_to_sim_index(root_pose=pose, env_ids=drop_ids)
            if hasattr(robot, "write_root_velocity_to_sim_index") and getattr(robot.data, "root_vel_w", None) is not None:
                vel_w = robot.data.root_vel_w.torch[drop_ids].clone()
                vx_lo, vx_hi = float(drop_vx_range[0]), float(drop_vx_range[1])
                vy_lo, vy_hi = float(drop_vy_range[0]), float(drop_vy_range[1])
                vx_flat = torch.empty(len(drop_ids), device=env.device, dtype=vel_w.dtype).uniform_(vx_lo, vx_hi)
                vx_ramp = torch.empty(len(drop_ids), device=env.device, dtype=vel_w.dtype).uniform_(
                    max(0.5, vx_lo), min(2.2, vx_hi)
                )
                vx_b = torch.where(drop_is_ramp, vx_ramp, vx_flat)
                vy_b = torch.empty(len(drop_ids), device=env.device, dtype=vel_w.dtype).uniform_(vy_lo, vy_hi)
                vy_b = torch.where(drop_is_ramp, 0.5 * vy_b, vy_b)
                cy, sy = torch.cos(yaw).to(vel_w.dtype), torch.sin(yaw).to(vel_w.dtype)
                vel_w[:, 0] = cy * vx_b - sy * vy_b
                vel_w[:, 1] = sy * vx_b + cy * vy_b
                vel_w[:, 2] = 0.0
                robot.write_root_velocity_to_sim_index(root_velocity=vel_w, env_ids=drop_ids)
            drop_timer[drop_ids] = 1.20


class TerrainProgress:
    """Shared tracking for the unchanged Thunder terrain-promotion gate."""

    def _init_travel_statistics(self):
        zeros=torch.zeros(self.num_envs,device=self.device)
        self.travel_expected=zeros.clone();self.travel_progress=zeros.clone()
        self.travel_peak=zeros.clone();self.travel_radius=zeros.clone()
        self.travel_failed=zeros.bool();self.tilt_duration=zeros.clone()
        self.travel_previous=self.robot.data.root_pos_w.torch[:,:2].clone()
        self.travel_yaw=euler_xyz_from_quat(self.robot.data.root_quat_w.torch)[2].clone()
        self.travel_axis=torch.zeros((self.num_envs,2),device=self.device)
        self.travel_step=torch.full((self.num_envs,),-1,device=self.device,dtype=torch.long)

    def _reset_travel_statistics(self,ids):
        state=getattr(self._env,'_leg_contact',None)
        if state is not None:
            for key in ('duration','touched','failed'):state[key][ids]=0
            if 'samples' in state:state['samples'][ids]=0
        for name in ('travel_expected','travel_progress','travel_peak','travel_radius','tilt_duration'):getattr(self,name)[ids]=0
        self.travel_failed[ids]=False;self.travel_previous[ids]=self.robot.data.root_pos_w.torch[ids,:2];self.travel_step[ids]=-1
        yaw=euler_xyz_from_quat(self.robot.data.root_quat_w.torch[ids])[2];self.travel_yaw[ids]=yaw
        yaw=torch.round(yaw/(math.pi/2))*(math.pi/2);self.travel_axis[ids]=torch.stack((yaw.cos(),yaw.sin()),1)

    def accumulate(self,ids):
        ids=env_indices(ids,self.num_envs,self.device)
        step=self._env.common_step_counter
        ids=ids[(self._env.episode_length_buf[ids]>0)&(self.travel_step[ids]!=step)]
        if not len(ids):return
        position=self.robot.data.root_pos_w.torch[ids,:2];delta=position-self.travel_previous[ids]
        command=self.command[ids,:2];speed=command.norm(dim=1);yaw=self.travel_yaw[ids]
        direction=torch.stack((yaw.cos()*command[:,0]-yaw.sin()*command[:,1],yaw.sin()*command[:,0]+yaw.cos()*command[:,1]),1)/speed.clamp_min(1e-6)[:,None]
        budget=speed*self._env.step_dt;self.travel_expected[ids]+=budget
        self.travel_progress[ids]+=torch.minimum((delta*direction).sum(1).clamp_min(0),budget)
        offset=position-self._env.scene.env_origins[ids,:2]
        self.travel_peak[ids]=torch.maximum(self.travel_peak[ids],(offset*self.travel_axis[ids]).sum(1))
        self.travel_radius[ids]=torch.maximum(self.travel_radius[ids],offset.abs().amax(1))
        bad,inverted=tilt_flags(self.robot.data.projected_gravity_b.torch[ids])
        self.tilt_duration[ids]=torch.where(bad,self.tilt_duration[ids]+self._env.step_dt,0.)
        self.travel_failed[ids]|=inverted|(self.tilt_duration[ids]>=.2)
        self.travel_previous[ids]=position;self.travel_yaw[ids]=euler_xyz_from_quat(self.robot.data.root_quat_w.torch[ids])[2]
        self.travel_step[ids]=step


class ThunderVelocityCommand(TerrainProgress,lab_mdp.UniformVelocityCommand):
    """Legacy command sampler retained for existing policy diagnostics."""

    def __init__(self,cfg,env):
        super().__init__(cfg,env)
        if cfg.rel_standing_envs+cfg.rel_pure_yaw_envs+cfg.rel_pure_lateral_envs>1:
            raise ValueError('command mode proportions exceed one')
        self.is_pure_yaw_env=torch.zeros(self.num_envs,device=self.device,dtype=torch.bool)
        self.is_pure_lateral_env=torch.zeros_like(self.is_pure_yaw_env)
        self.was_on_stairs=torch.zeros_like(self.is_pure_yaw_env)
        self.stair_heading=torch.zeros(self.num_envs,device=self.device)
        self._init_travel_statistics()

    def _set_stair_targets(self,ids):
        if not len(ids):return
        yaw=euler_xyz_from_quat(self.robot.data.root_quat_w.torch[ids])[2]
        self.stair_heading[ids]=torch.round(yaw/(math.pi/2))*(math.pi/2)+torch.empty(len(ids),device=self.device).uniform_(-math.pi/18,math.pi/18)
        self.vel_command_b[ids,0]=torch.empty(len(ids),device=self.device).uniform_(.25,.5)
        self.vel_command_b[ids,1]=0.;self.is_pure_yaw_env[ids]=False;self.is_pure_lateral_env[ids]=False;self.is_heading_env[ids]=False

    def _constrain_stairs(self,mask):
        ids=mask.nonzero().flatten()
        if not len(ids):return
        yaw=euler_xyz_from_quat(self.robot.data.root_quat_w.torch[ids])[2]
        self.vel_command_b[ids,0]=self.vel_command_b[ids,0].clamp(.25,.5)
        self.vel_command_b[ids,1]=0.
        self.vel_command_b[ids,2]=(.5*wrap_to_pi(self.stair_heading[ids]-yaw)).clamp(-.2,.2)
        self.vel_command_b[ids[self.is_standing_env[ids]]]=0.

    def _resample_command(self,env_ids):
        ids=env_indices(env_ids,self.num_envs,self.device)
        probability=self.cfg.rel_standing_envs;self.cfg.rel_standing_envs=0.
        try:super()._resample_command(ids)
        finally:self.cfg.rel_standing_envs=probability
        self.vel_command_b[ids,:2]*=(self.vel_command_b[ids,:2].norm(dim=1)>.2)[:,None]
        mode=torch.rand(len(ids),device=self.device);yaw_end=probability+self.cfg.rel_pure_yaw_envs
        standing=mode<probability;pure_yaw=(mode>=probability)&(mode<yaw_end)
        lateral=(mode>=yaw_end)&(mode<yaw_end+self.cfg.rel_pure_lateral_envs)
        self.is_standing_env[ids]=standing;self.is_pure_yaw_env[ids]=pure_yaw;self.is_pure_lateral_env[ids]=lateral
        self.is_heading_env[ids[standing|pure_yaw|lateral]]=False;self.vel_command_b[ids[standing]]=0.
        for mask,axis,limits in ((pure_yaw,2,self.cfg.ranges.ang_vel_z),(lateral,1,self.cfg.ranges.lin_vel_y)):
            selected=ids[mask]
            if len(selected):
                value=torch.empty(len(selected),device=self.device).uniform_(*limits)
                value=torch.where(value>=0,value.clamp(min=.2),value.clamp(max=-.2))
                self.vel_command_b[selected]=0.;self.vel_command_b[selected,axis]=value
        mask=stairs(self._env);self._set_stair_targets(ids[mask[ids]]);self._constrain_stairs(mask)

    def _update_command(self):
        super()._update_command();mask=stairs(self._env)
        leaving=self.was_on_stairs&~mask
        if leaving.any():self._resample_command(leaving.nonzero().flatten())
        self._set_stair_targets((mask&~self.was_on_stairs).nonzero().flatten())
        self._constrain_stairs(mask);self.was_on_stairs=mask

    def reset(self,env_ids=None):
        ids=env_indices(env_ids,self.num_envs,self.device)
        result=super().reset(ids)
        self._reset_travel_statistics(ids)
        return result

    def _update_metrics(self):
        super()._update_metrics();self.accumulate(torch.arange(self.num_envs,device=self.device))

@configclass
class ThunderVelocityCommandCfg(lab_mdp.UniformVelocityCommandCfg):
    class_type: type=ThunderVelocityCommand
    rel_pure_yaw_envs: float=.1
    rel_pure_lateral_envs: float=.1


def terrain_levels(env,env_ids):
    ids=env_indices(env_ids,env.num_envs,env.device)
    terrain=env.scene.terrain;robot=env.scene['robot'];term=env.command_manager.get_term('base_velocity')
    term.accumulate(ids);expected=term.travel_expected[ids]
    delta=robot.data.root_pos_w.torch[ids,:2]-env.scene.env_origins[ids,:2]
    forward=(delta*term.travel_axis[ids]).sum(1);lateral=delta[:,0]*term.travel_axis[ids,1]-delta[:,1]*term.travel_axis[ids,0]
    failed=term.travel_failed[ids]|env.termination_manager.terminated[ids]
    bad,inverted=tilt_flags(robot.data.projected_gravity_b.torch[ids]);stable=~bad&~inverted
    contacts=getattr(env,'_leg_contact',None)
    if contacts is not None:stable&=~contacts['touched'][ids]
    stair=stairs(env,assigned=True)[ids]
    crossed=torch.where(stair,torch.minimum(torch.maximum(forward,term.travel_peak[ids]),forward),term.travel_radius[ids])
    stable&=~stair|(lateral.abs()<1.5)
    moving=expected>.5;tracked=term.travel_progress[ids]>=expected*.5
    up=moving&~failed&stable&tracked&(crossed>terrain.cfg.terrain_generator.size[0]/2)
    down=~up&(failed|(moving&~tracked))
    terrain.update_env_origins(ids,up,down)
    return terrain.terrain_levels.float().mean()


def terrain_out_of_bounds(env,distance_buffer=3.):
    gen=env.scene.terrain.cfg.terrain_generator;xy=env.scene['robot'].data.root_pos_w.torch[:,:2]
    key=(gen.num_rows,gen.num_cols,tuple(gen.size),float(gen.border_width),float(distance_buffer),xy.device,xy.dtype)
    cache=getattr(env,'_thunder_oob_cache',None)
    if cache is None or cache[0]!=key:
        extent=torch.tensor([gen.num_rows*gen.size[0],gen.num_cols*gen.size[1]],device=xy.device,dtype=xy.dtype)/2+gen.border_width-distance_buffer
        try: env._thunder_oob_cache=(key,extent)
        except Exception: pass
    else:
        extent=cache[1]
    return (xy.abs()>extent).any(1)


def terrain_tile_exit(env):
    """End at the assigned tile boundary before neighbouring terrain affects its grade."""
    xy=env.scene['robot'].data.root_pos_w.torch[:,:2]
    sz_cfg=tuple(env.scene.terrain.cfg.terrain_generator.size)
    key=(sz_cfg,xy.device,xy.dtype)
    cache=getattr(env,'_thunder_tile_exit_cache',None)
    if cache is None or cache[0]!=key:
        half_size=torch.tensor(sz_cfg,device=xy.device,dtype=xy.dtype)/2
        try: env._thunder_tile_exit_cache=(key,half_size)
        except Exception: pass
    else:
        half_size=cache[1]
    offset=xy-env.scene.env_origins[:,:2]
    return (offset.abs()>half_size).any(1)


def corridor_tile_exit(env, exit_margin_m: float = 0.50, pad_origin_x_m: float = 1.20):
    """Gracefully conclude completed one-way corridor stair, ramp-jump & mountain runs on the flat exit landing (time_out=True).

    Prevents fast climbers (0.85 m/s finishing a 4.8 m corridor flight in 7.5 s), mountain trail runners,
    and fast ramp/gap sprinters (3.0 m/s) from driving off the +X tile border into the adjacent row's
    pit/ramp, while remaining strictly False on flat, slopes, pyramid stairs, curbs, etc.
    """
    on_corr = corridor_stairs(env, assigned=True)
    on_slp = corridor_slopes(env, assigned=True)
    on_ramp = ramp_jump_drops(env, assigned=True)
    on_mtn = one_way_mountains(env, assigned=True)
    on_any = on_corr | on_slp | on_ramp | on_mtn
    if not bool(on_any.any()):
        return on_any
    gen = env.scene.terrain.cfg.terrain_generator
    sz_x, sz_y = float(gen.size[0]), float(gen.size[1])
    corr_front_limit = sz_x - float(pad_origin_x_m) - float(exit_margin_m)
    ramp_front_limit = sz_x - 1.60 - float(exit_margin_m)
    front_limit = torch.where(on_ramp | on_mtn, ramp_front_limit, corr_front_limit)
    corr_back_limit = max(0.40, float(pad_origin_x_m) - 0.30)
    ramp_back_limit = max(0.60, 1.60 - 0.30)
    back_limit = torch.where(on_ramp | on_mtn, ramp_back_limit, corr_back_limit)
    base_lat_limit = 0.5 * sz_y - float(exit_margin_m)
    lat_limit = torch.where(on_slp, torch.full_like(front_limit, 3.05), base_lat_limit)
    xy = env.scene['robot'].data.root_pos_w.torch[:, :2]
    offset = xy - env.scene.env_origins[:, :2]
    exited = (offset[:, 0] >= front_limit) | (offset[:, 0] <= -back_limit) | (offset[:, 1].abs() >= lat_limit)
    return on_any & exited


def non_corridor_tile_exit(
    env,
    exit_margin_m: float = NON_CORRIDOR_TILE_EXIT_MARGIN_M,
    flat_probe_margin_m: float = FLAT_TILE_EXIT_PROBE_MARGIN_M,
) -> torch.Tensor:
    """v0.0.20d: Universal cross-tile crash prevention (time_out=True) for ALL non-corridor terrains.

    - Corridor terrains (``corridor_stairs | corridor_slopes | ramp_jump_drops | one_way_mountains``):
      always False here (handled by ``corridor_tile_exit``).
    - ``flat`` assigned tiles: allows uninterrupted 10-60 m high-speed (3.5-3.8 m/s) sprints & E-stops
      across the entire contiguous ``80 m x 32 m`` flat runway, exiting cleanly with ``time_out=True``
      the instant any 4-direction ``+-flat_probe_margin_m`` (0.50 m > 0.486 m front-tire reach) probe
      leaves ``flat`` (before touching adjacent column-4 pyramid stairs OR the 1.0 m outer border wall).
    - All other center-spawned non-corridor obstacle tiles (``pyramid_stairs``, ``pyramid_stairs_inv``,
      ``hf_pyramid_slope*``, ``single_curb_step``, ``ramp_stair_split_*``, ``boxes``, ``crossfall``,
      ``random_rough``, ``skew_threshold``, ``shallow_gutter``, ``offset_pavers``, ``wave``):
      exits cleanly with ``time_out=True`` at ``|offset_x| >= 0.5*sz_x - exit_margin_m`` (3.60 m) OR
      ``|offset_y| >= 0.5*sz_y - exit_margin_m`` (3.60 m) — after clearing the entire obstacle and
      40 cm BEFORE entering an adjacent column's cliff, pit, or staircase!
    """
    terrain = getattr(env.scene, "terrain", None)
    n_envs = int(env.num_envs)
    dev = env.device
    if terrain is None or getattr(terrain.cfg, "terrain_type", None) != "generator":
        return torch.zeros(n_envs, dtype=torch.bool, device=dev)
    gen = getattr(terrain.cfg, "terrain_generator", None)
    if gen is None:
        return torch.zeros(n_envs, dtype=torch.bool, device=dev)

    on_corr = (
        corridor_stairs(env, assigned=True)
        | corridor_slopes(env, assigned=True)
        | ramp_jump_drops(env, assigned=True)
        | one_way_mountains(env, assigned=True)
    )
    assigned_masks = get_assigned_terrain_masks(env)
    on_flat = assigned_masks.get("flat")
    if on_flat is None:
        on_flat = torch.zeros(n_envs, dtype=torch.bool, device=dev)
    on_non_corr_obs = (~on_corr) & (~on_flat)

    xy = tensor(env.scene["robot"].data.root_pos_w)[:, :2]
    result = torch.zeros(n_envs, dtype=torch.bool, device=xy.device)

    # 1. Center-spawned non-flat obstacle tiles: exit cleanly at 0.5*size - exit_margin_m (3.60 m on 8 m tile)
    if bool(on_non_corr_obs.any()):
        sz_x, sz_y = float(gen.size[0]), float(gen.size[1])
        lim_x = max(0.5, 0.5 * sz_x - float(exit_margin_m))
        lim_y = max(0.5, 0.5 * sz_y - float(exit_margin_m))
        offset = xy - env.scene.env_origins[:, :2].to(device=xy.device, dtype=xy.dtype)
        obs_exited = (offset[:, 0].abs() >= lim_x) | (offset[:, 1].abs() >= lim_y)
        result |= on_non_corr_obs.to(device=xy.device) & obs_exited

    # 2. Flat runway: allow full contiguous flat block (80 x 32 m), exit 0.50 m before any non-flat seam or border wall
    if bool(on_flat.any()):
        lookup = get_terrain_position_lookup(env)
        if lookup is not None and "flat" in lookup.names:
            flat_id = lookup.names.index("flat")
            f_ids = torch.nonzero(on_flat.to(device=xy.device), as_tuple=False).squeeze(-1)
            f_xy = xy[f_ids]
            m = float(flat_probe_margin_m)
            # Check center + 4 axis probes (x+m, x-m, y+m, y-m)
            leaving = lookup.query(f_xy) != flat_id
            for dx, dy in ((m, 0.0), (-m, 0.0), (0.0, m), (0.0, -m)):
                probe = f_xy.clone()
                if dx != 0.0:
                    probe[:, 0] += dx
                if dy != 0.0:
                    probe[:, 1] += dy
                leaving |= lookup.query(probe) != flat_id
            result[f_ids] = leaving

    return result


def body_inverted(env):
    """A body tilted past vertical is a failure; a normal 40-degree climb is not."""
    return env.scene['robot'].data.projected_gravity_b.torch[:,2]>=0


def stairs_down_endo_flip(env, max_tilt_deg: float = STAIRS_DOWN_ENDO_FLIP_TILT_DEG):
    """Terminate downhill nose-dive endo flips past ``max_tilt_deg`` (68 deg) matching MuJoCo 70 deg gate.

    Strictly restricted to ``STAIRS_DOWN_TERRAINS`` so uphill/flat/box climbs retain 90 deg headroom
    while preventing training policies from tolerating 72-80 deg shove recoveries that fail on hardware/MuJoCo.
    """
    on_sd = _terrain_type_mask(env, STAIRS_DOWN_TERRAINS)
    upright_cos = -tensor(env.scene["robot"].data.projected_gravity_b)[:, 2]
    min_cos = math.cos(math.radians(float(max_tilt_deg)))
    return on_sd & (upright_cos < min_cos)


def braking_pitch_roll_rate_l2(
    env,
    command_name: str = "base_velocity",
    transient_boost: float = 1.0,
    flat_only: bool = False,
    transient_only: bool = False,
    shove_tilt_deg: float = 0.0,
) -> torch.Tensor:
    """Penalize roll/pitch angular rate spikes, boosted or restricted to flat command transients."""
    robot = env.scene["robot"]
    data = robot.data
    ang_xy_sq = torch.sum(torch.square(tensor(data.root_ang_vel_b)[:, :2]), dim=1)
    cmd_manager = getattr(env, "command_manager", None)
    timer = None
    if cmd_manager is not None:
        try:
            cmd_term = cmd_manager.get_term(command_name)
        except Exception:
            cmd_term = None
        timer = getattr(cmd_term, "transient_timer", None)
    if transient_only:
        if timer is None:
            return torch.zeros_like(ang_xy_sq)
        ang_xy_sq = torch.where(timer > 0.0, ang_xy_sq, 0.0)
    else:
        boost = float(max(0.0, transient_boost))
        if boost > 0.0 and timer is not None:
            scale = 1.0 + boost * (timer > 0.0).to(dtype=ang_xy_sq.dtype)
            ang_xy_sq = ang_xy_sq * scale
    if flat_only:
        grav_raw = getattr(data, "projected_gravity_b", None)
        if grav_raw is not None:
            g = tensor(grav_raw)
            ang_xy_sq = ang_xy_sq * (-g[:, 2]).clamp(0.0, 0.7) / 0.7
            if float(shove_tilt_deg) > 0.0:
                tilt = torch.atan2(torch.hypot(g[:, 0], g[:, 1]), (-g[:, 2]).clamp_min(1.0e-6))
                shove_gate = (
                    1.0 - (tilt - math.radians(float(shove_tilt_deg))).clamp_min(0.0) / math.radians(10.0)
                ).clamp(0.0, 1.0)
                ang_xy_sq = ang_xy_sq * shove_gate
        ang_xy_sq = torch.where(_locally_flat_ground_mask(env), ang_xy_sq, 0.0)
    return ang_xy_sq


def wheel_slip_l2(
    env,
    asset_cfg,
    sensor_cfg,
    wheel_radius: float = THUNDER_WHEEL_RADIUS_M,
    axis_signs: tuple[float, ...] = URDF_WHEEL_AXIS_SIGNS,
    deadband: float = WHEEL_SLIP_DEADBAND_MPS,
    scree_deadband: float | None = None,
    turn_deadband: float | None = None,
    command_name: str = "base_velocity",
    force_threshold: float = 10.0,
) -> torch.Tensor:
    """Penalize grounded wheel rim speed vs hub ground speed excess beyond deadband."""
    robot = env.scene[asset_cfg.name]
    wheel_vel = tensor(robot.data.joint_vel)[:, asset_cfg.joint_ids]
    cache = _robot_cache(robot)
    skey = ('wheel_slip_signs', tuple(axis_signs), wheel_vel.device, wheel_vel.dtype)
    signs = cache.get(skey)
    if signs is None:
        signs = wheel_vel.new_tensor(axis_signs)
        cache[skey] = signs
    rim_vel_x = wheel_vel * signs * float(wheel_radius)
    body_ids = getattr(asset_cfg, "body_ids", None)
    has_body_ids = body_ids is not None and not isinstance(body_ids, slice) and len(body_ids) == wheel_vel.shape[1]
    if has_body_ids and hasattr(robot.data, "body_lin_vel_w") and hasattr(robot.data, "root_quat_w"):
        wheel_vel_w = tensor(robot.data.body_lin_vel_w)[:, body_ids, :]
        root_q = tensor(robot.data.root_quat_w)[:, None, :].expand(-1, wheel_vel_w.shape[1], -1)
        hub_vel_x = quat_apply_inverse(root_q.reshape(-1, 4), wheel_vel_w.reshape(-1, 3)).reshape(
            wheel_vel_w.shape
        )[:, :, 0]
    else:
        hub_vel_x = tensor(robot.data.root_lin_vel_b)[:, 0:1].expand_as(rim_vel_x)
    eff_deadband: float | torch.Tensor = float(deadband)
    if scree_deadband is not None and float(scree_deadband) > float(deadband) and hasattr(env, "num_envs") and hasattr(env, "device"):
        on_loose = _terrain_type_mask(
            env, ("mountain_scree_slope", "mountain_boulder_log", "hf_pyramid_slope", "hf_pyramid_slope_inv")
        )
        eff_deadband = torch.where(
            on_loose,
            torch.full((wheel_vel.shape[0],), float(scree_deadband), device=wheel_vel.device, dtype=wheel_vel.dtype),
            torch.full((wheel_vel.shape[0],), float(deadband), device=wheel_vel.device, dtype=wheel_vel.dtype),
        ).unsqueeze(1)
    if turn_deadband is not None and float(turn_deadband) > float(deadband):
        cmd_mgr = getattr(env, "command_manager", None)
        get_cmd = getattr(cmd_mgr, "get_command", None) if cmd_mgr is not None else None
        if callable(get_cmd):
            try:
                cmd_ws = get_cmd(command_name)
            except Exception:
                cmd_ws = None
            if cmd_ws is not None and cmd_ws.shape[1] >= 3:
                turning_ws = (cmd_ws[:, 2].abs() >= 0.20).unsqueeze(1)
                turn_t = torch.where(
                    turning_ws,
                    torch.full((wheel_vel.shape[0], 1), float(turn_deadband), device=wheel_vel.device, dtype=wheel_vel.dtype),
                    torch.full((wheel_vel.shape[0], 1), float(deadband), device=wheel_vel.device, dtype=wheel_vel.dtype),
                )
                eff_deadband = torch.maximum(eff_deadband, turn_t) if isinstance(eff_deadband, torch.Tensor) else turn_t
    on_up_ws = _terrain_type_mask(env, STAIRS_UP_TERRAINS) if (hasattr(env, "num_envs") and hasattr(env, "device")) else None
    if on_up_ws is not None and float(WHEEL_SLIP_STAIRS_UP_SCALE) > 1.0:
        up_db = torch.where(
            on_up_ws.unsqueeze(1),
            torch.full((wheel_vel.shape[0], 1), float(WHEEL_SLIP_STAIRS_UP_DEADBAND_MPS), device=wheel_vel.device, dtype=wheel_vel.dtype),
            eff_deadband if isinstance(eff_deadband, torch.Tensor) else torch.full((wheel_vel.shape[0], 1), float(eff_deadband), device=wheel_vel.device, dtype=wheel_vel.dtype),
        )
        eff_deadband = torch.maximum(eff_deadband, up_db) if isinstance(eff_deadband, torch.Tensor) else up_db
    slip = (rim_vel_x - hub_vel_x).abs() - eff_deadband
    excess_slip_sq = slip.clamp_min(0.0).square()
    sensor_data = env.scene.sensors[sensor_cfg.name].data
    raw_forces = getattr(sensor_data, "net_normal_forces_w", None)
    if raw_forces is None:
        raw_forces = sensor_data.net_forces_w
    forces = tensor(raw_forces)[:, sensor_cfg.body_ids, :].norm(dim=-1)
    in_contact = (forces > float(force_threshold)).to(excess_slip_sq.dtype)
    out_ws = torch.sum(excess_slip_sq * in_contact, dim=1)
    if on_up_ws is not None and float(WHEEL_SLIP_STAIRS_UP_SCALE) > 1.0:
        out_ws = torch.where(on_up_ws, (out_ws * float(WHEEL_SLIP_STAIRS_UP_SCALE)).clamp(max=28.0), out_ws)
    return out_ws


def wheel_action_rate_l2(env) -> torch.Tensor:
    """Penalize L2 rate of change of the 4 wheel velocity commands (`action[:, 12:]`)."""
    diff = env.action_manager.action[:, 12:] - env.action_manager.prev_action[:, 12:]
    return torch.sum(torch.square(diff), dim=1)


def airborne_wheel_spin_l2(
    env,
    asset_cfg,
    sensor_cfg,
    command_name: str = "base_velocity",
    wheel_radius: float = THUNDER_WHEEL_RADIUS_M,
    margin_mps: float = AIRBORNE_WHEEL_SPIN_MARGIN_MPS,
    yaw_lever_m: float = AIRBORNE_WHEEL_SPIN_YAW_LEVER_M,
    force_threshold: float = 10.0,
    max_penalty: float = AIRBORNE_WHEEL_SPIN_MAX_PENALTY,
) -> torch.Tensor:
    """Penalize runaway wheel free-spin while airborne beyond commanded rolling speed + margin.

    Prevents lifted wheels on stairs/obstacles from spinning to 20-37 rad/s (which pollutes
    blind-student velocity history and breaks ceramic-tile traction on touchdown), while allowing
    natural coasting near ``|cmd_xy| + yaw_lever_m * |wz| + margin_mps`` so landing never jolts.
    """
    robot = env.scene[asset_cfg.name]
    wheel_vel = tensor(robot.data.joint_vel)[:, asset_cfg.joint_ids]
    rim_speed = wheel_vel.abs() * float(wheel_radius)
    cmd = env.command_manager.get_command(command_name)
    allowed_mps = (
        torch.linalg.vector_norm(cmd[:, :2], dim=1)
        + cmd[:, 2].abs() * float(yaw_lever_m)
        + float(margin_mps)
    )
    if hasattr(env, "num_envs") and hasattr(env, "device") and float(AIRBORNE_WHEEL_SPIN_STAIRS_UP_CAP_MPS) > 0.0:
        on_up_air = _terrain_type_mask(env, STAIRS_UP_TERRAINS)
        allowed_mps = torch.where(on_up_air, allowed_mps.clamp(max=float(AIRBORNE_WHEEL_SPIN_STAIRS_UP_CAP_MPS)), allowed_mps)
    excess = (rim_speed - allowed_mps.unsqueeze(1)).clamp_min(0.0)
    sensor_data = env.scene.sensors[sensor_cfg.name].data
    raw_forces = getattr(sensor_data, "net_normal_forces_w", None)
    if raw_forces is None:
        raw_forces = sensor_data.net_forces_w
    forces = tensor(raw_forces)[:, sensor_cfg.body_ids, :].norm(dim=-1)
    airborne = (forces < float(force_threshold)).to(excess.dtype)
    return torch.sum(excess.square() * airborne, dim=1).clamp(max=float(max_penalty))


def _flat_steady_straight_gate(
    env,
    command_name: str,
    lateral_std: float,
    dtype: torch.dtype,
    vel_err_std: float = FLAT_STEADY_VEL_ERR_STD,
    exempt_standstill: bool = False,
    yaw_straight_std: float | None = None,
    transient_min_gate: float = 0.0,
) -> torch.Tensor:
    """Return [0, 1] gate active strictly on flat straight steady cruising (relaxes during launches/turns/braking).

    When ``exempt_standstill=True``, disables the gate on pure zero commands (``||cmd|| < 0.05``) so
    4x thigh/calf torque-savings penalties cannot push resting knees toward straight-leg buckling.
    When ``yaw_straight_std`` is provided, uses an independent tight yaw Gaussian ``(cmd_wz / yaw_straight_std)^2``
    so differential-steering turns (including gentle 0.2-0.5 rad/s navigation turns) pay zero straight-fight cost.
    """
    cmd = env.command_manager.get_command(command_name)
    if yaw_straight_std is not None and float(yaw_straight_std) > 0.0 and cmd.shape[1] >= 3:
        norm_lat_sq = (cmd[:, 1] / float(lateral_std)).square() + (cmd[:, 2] / float(yaw_straight_std)).square()
        straight_gate = torch.exp(-norm_lat_sq).to(dtype)
    else:
        lat_sq = cmd[:, 1].square() + (0.5 * cmd[:, 2]).square()
        straight_gate = torch.exp(-lat_sq / (float(lateral_std) ** 2)).to(dtype)
    on_flat = _terrain_type_mask(env, ('flat',)).to(dtype)
    not_transient = torch.ones_like(straight_gate)
    cmd_manager = getattr(env, "command_manager", None)
    if cmd_manager is not None:
        try:
            cmd_term = cmd_manager.get_term(command_name)
        except Exception:
            cmd_term = None
        timer = getattr(cmd_term, "transient_timer", None)
        if timer is not None:
            tr_floor = float(max(0.0, min(1.0, transient_min_gate)))
            not_transient = torch.where(timer <= 0.0, torch.ones_like(straight_gate), torch.full_like(straight_gate, tr_floor))
    vel_gate = torch.ones_like(straight_gate)
    standing_settled = torch.zeros(cmd.shape[0], dtype=torch.bool, device=cmd.device)
    robot = env.scene["robot"] if isinstance(env.scene, dict) else getattr(env.scene, "robot", None)
    if robot is None:
        try:
            robot = env.scene["robot"]
        except Exception:
            robot = None
    data = getattr(robot, "data", None)
    is_stand_cmd = torch.linalg.vector_norm(cmd, dim=1) < 0.05
    if data is not None and getattr(data, "root_lin_vel_b", None) is not None:
        vel_xy = tensor(data.root_lin_vel_b)[:, :2]
        if float(vel_err_std) > 0.0:
            vel_err_sq = torch.sum(torch.square(cmd[:, :2] - vel_xy), dim=1)
            vel_gate = torch.exp(-vel_err_sq / (float(vel_err_std) ** 2)).to(dtype)
        # Once an e-stop has already decelerated below 0.25 m/s, re-enable steady wheel/leg torque
        # discipline immediately instead of waiting out the full 1.5 s transient window.
        standing_settled = is_stand_cmd & (torch.linalg.vector_norm(vel_xy, dim=1) < 0.25)
    not_transient = torch.where(standing_settled, torch.ones_like(not_transient), not_transient)
    gate = on_flat * straight_gate * not_transient * vel_gate
    if exempt_standstill:
        gate = torch.where(is_stand_cmd, torch.zeros_like(gate), gate)
    return gate


def terrain_aware_leg_torques_l2(
    env,
    asset_cfg,
    command_name: str = "base_velocity",
    flat_straight_scale: float = FLAT_LEG_TORQUE_STRAIGHT_SCALE,
    lateral_std: float = 0.35,
    yaw_straight_std: float | None = FLAT_LEG_TORQUE_YAW_STD,
) -> torch.Tensor:
    """Squared thigh/calf torque with extra discipline strictly on steady straight flat cruising.

    Leaves standstill, stairs, slopes, cornering, pure-yaw spins, and hard braking at 1.0x baseline
    torque cost (preventing 4x gravity-torque savings from straightening resting knees into the
    119-125 deg relaxation-oscillation zone), while multiplying steady straight flat cruising by
    ``flat_straight_scale`` to keep 1.0/2.0/3.0 m/s copper heat low.
    """
    tau = tensor(env.scene[asset_cfg.name].data.applied_torque)[:, asset_cfg.joint_ids]
    raw = tau.square().sum(dim=1)
    if float(flat_straight_scale) <= 1.0:
        return raw
    gate = _flat_steady_straight_gate(
        env, command_name, lateral_std, raw.dtype, exempt_standstill=True, yaw_straight_std=yaw_straight_std
    )
    return raw * (1.0 + (float(flat_straight_scale) - 1.0) * gate)


def terrain_aware_wheel_torques_l2(
    env,
    asset_cfg,
    command_name: str = "base_velocity",
    slope_stand_scale: float = WHEEL_TORQUE_SLOPE_STAND_SCALE,
) -> torch.Tensor:
    """v0.0.20a: Wheel torque L2 that exempts static gravity-holding torque during slope parking.

    On steep slopes & crossfalls when ``||cmd|| < 0.05``, scales wheel torque penalty by
    ``slope_stand_scale`` (0.0) so the robot freely outputs the 4.5-6.4 Nm/wheel static holding
    torque needed to park 0/+20 kg on 15-22 deg inclines without creep. Flat & moving stay 1.0x.
    """
    tau = tensor(env.scene[asset_cfg.name].data.applied_torque)[:, asset_cfg.joint_ids]
    raw = tau.square().sum(dim=1)
    if float(slope_stand_scale) == 1.0:
        return raw
    cmd_mgr = getattr(env, "command_manager", None)
    if cmd_mgr is None or not hasattr(env, "num_envs") or not hasattr(env, "device"):
        return raw
    cmd = cmd_mgr.get_command(command_name)
    standing = torch.linalg.vector_norm(cmd, dim=1) < 0.05
    on_slope = _terrain_type_mask(env, SLOPE_TERRAINS + CROSSFALL_TERRAINS)
    return torch.where(on_slope & standing, raw * float(slope_stand_scale), raw)


def stairs_up_wheelie_guard_l2(
    env,
    asset_cfg,
    sensor_cfg,
    command_name: str = "base_velocity",
    force_threshold: float = FRESH_WHEEL_CONTACT_THRESHOLD_N,
    axis_signs: tuple[float, ...] = URDF_WHEEL_AXIS_SIGNS,
    min_cmd_vx: float = 0.25,
    max_wz_rad_s: float = 0.35,
    pitch_deg: float = STAIRS_UP_WHEELIE_PITCH_DEG,
    air_pitch_deg: float = STAIRS_UP_WHEELIE_AIR_PITCH_DEG,
    max_penalty: float = STAIRS_UP_WHEELIE_MAX_PENALTY,
) -> torch.Tensor:
    """v0.0.20a: Exact forward/backward symmetric anti-wheelie backflip guard strictly on STAIRS_UP_TERRAINS.

    In body frame (+X forward, +Y left, +Z up), forward nose-up climbing has g_x < 0 and wy < 0,
    while backward tail-up climbing (cmd_vx < 0) has g_x > 0 and wy > 0. Multiplying by travel_dir = sign(cmd_vx)
    yields exact forward/backward symmetry:
      - Penalizes nose-up pitch past ``pitch_deg`` (35 deg) unconditionally on stairs_up;
      - When BOTH leading wheels are airborne, fires earlier past ``air_pitch_deg`` (28 deg), penalizes
        positive nose-up pitch rate, and curbs excessive trailing-wheel forward-drive torque (>3.5 Nm)
        that launches the robot into a rear-wheelie backflip.
    Strictly 0.0 on flat, stairs_down, slopes, standing, and active turns.
    """
    robot = env.scene[asset_cfg.name]
    data = robot.data
    cmd_mgr = getattr(env, "command_manager", None)
    n_envs = int(env.num_envs)
    dev = env.device
    if cmd_mgr is None or getattr(data, "projected_gravity_b", None) is None:
        return torch.zeros(n_envs, device=dev, dtype=torch.float32)

    cmd = cmd_mgr.get_command(command_name)
    cmd_vx = cmd[:, 0]
    cmd_wz = cmd[:, 2] if cmd.shape[1] >= 3 else torch.zeros_like(cmd_vx)
    on_up = _terrain_type_mask(env, STAIRS_UP_TERRAINS)
    active = on_up & (cmd_vx.abs() >= float(min_cmd_vx)) & (cmd_wz.abs() < float(max_wz_rad_s))
    if not bool(active.any()):
        return torch.zeros(n_envs, device=dev, dtype=cmd.dtype)

    g_b = tensor(data.projected_gravity_b)
    dtype = g_b.dtype
    travel_dir = torch.where(cmd_vx < 0.0, -1.0, 1.0).to(device=g_b.device, dtype=dtype)
    going_back = cmd_vx < 0.0

    # Positive nose_up_rad = pitching UP in the direction of climb (forward: g_x < 0; backward: g_x > 0)
    nose_up_rad = torch.atan2(-travel_dir * g_b[:, 0], (-g_b[:, 2]).clamp_min(1.0e-6))

    # Leading-pair airborne detection (WHEEL_CONTACTS canonical order: [0:FR, 1:FL, 2:RR, 3:RL])
    sensor = env.scene.sensors[sensor_cfg.name]
    raw_f = getattr(sensor.data, "net_normal_forces_w", None)
    if raw_f is None:
        raw_f = sensor.data.net_forces_w
    forces = tensor(raw_f)[:, sensor_cfg.body_ids, :].norm(dim=-1)
    grounded = forces >= float(force_threshold)
    lead_gnd = torch.where(going_back.unsqueeze(1), grounded[:, 2:4], grounded[:, 0:2])
    lead_both_air = (~lead_gnd[:, 0]) & (~lead_gnd[:, 1])

    # 1. Unconditional steep nose-up pitch excess (>35 deg)
    u_pitch = (nose_up_rad - math.radians(float(pitch_deg))).clamp_min(0.0) / math.radians(12.0)
    cost_pitch = 0.40 * u_pitch + u_pitch.square()

    # 2. Early leading-wheels-airborne nose-up guard (>28 deg)
    u_air = (nose_up_rad - math.radians(float(air_pitch_deg))).clamp_min(0.0) / math.radians(10.0)
    cost_air = torch.where(lead_both_air, 0.50 * u_air + 1.50 * u_air.square(), torch.zeros_like(u_air))

    # 3. Positive nose-up pitch rate during airborne lead, steep pitch, OR mid-stair recoil launch (>20 deg & vx_prog < 0.05)
    cost_rate = torch.zeros_like(cost_pitch)
    if getattr(data, "root_ang_vel_b", None) is not None:
        wy = tensor(data.root_ang_vel_b)[:, 1]
        nose_up_rate = -travel_dir * wy
        u_rate = (nose_up_rate - 0.55).clamp_min(0.0) / 1.50
        recoil_launch = torch.zeros_like(lead_both_air)
        if getattr(data, "root_lin_vel_b", None) is not None:
            vx_prog_w = tensor(data.root_lin_vel_b)[:, 0] * travel_dir
            recoil_launch = (nose_up_rad > math.radians(20.0)) & (vx_prog_w < 0.05)
        rate_gate = lead_both_air | (nose_up_rad > math.radians(float(pitch_deg) - 2.0)) | recoil_launch
        cost_rate = torch.where(rate_gate, u_rate.square(), torch.zeros_like(u_rate))

    # 4. Excess trailing-wheel drive torque when leading pair is airborne & pitched up (>24 deg)
    cost_tau = torch.zeros_like(cost_pitch)
    if getattr(data, "applied_torque", None) is not None:
        w_tau = tensor(data.applied_torque)[:, asset_cfg.joint_ids]
        signs_t = w_tau.new_tensor(list(axis_signs)[: w_tau.shape[1]])
        tau_fwd = w_tau * signs_t
        trail_tau = torch.where(going_back.unsqueeze(1), tau_fwd[:, 0:2], tau_fwd[:, 2:4])
        trail_drive = (trail_tau * travel_dir.unsqueeze(1)).clamp_min(0.0)
        u_tau = (trail_drive - 2.5).clamp_min(0.0) / 4.5
        tau_gate = lead_both_air & (nose_up_rad > math.radians(float(air_pitch_deg)))
        cost_tau = torch.where(tau_gate, 0.75 * u_tau.square().mean(dim=1), torch.zeros_like(cost_pitch))

    total = (cost_pitch + cost_air + cost_rate + cost_tau).clamp(max=float(max_penalty))
    return torch.where(active, total, torch.zeros_like(total))


def stair_riser_snag_recovery_bonus(
    env,
    asset_cfg,
    sensor_cfg,
    command_name: str = "base_velocity",
    force_threshold: float = FRESH_WHEEL_CONTACT_THRESHOLD_N,
    min_cmd_vx: float = 0.45,
    max_wz_rad_s: float = 0.35,
    stall_vx_mps: float = 0.35,
    target_lift_m: float = 0.14,
    grace_steps: int = 20,
) -> torch.Tensor:
    """v0.0.20c: Bidirectional Step-1 riser-snag leading-wheel lift bonus strictly on STAIRS_UP_TERRAINS.

    When climbing stairs under ``|cmd_vx| >= min_cmd_vx`` and forward progress stalls (``vx_prog < 0.35 m/s``,
    e.g. one front wheel climbed Step 1 while the opposite front wheel jammed at 0 cm against the 17-24 cm riser),
    explicitly rewards lifting & retracting the lower/jammed leading wheel upward while keeping at least 2 wheels
    grounded and chassis nose-up pitch controlled (``< 34 deg``, zero wheelie incentive).
    Strictly 0.0 on flat, slopes, stairs_down, standing, turns, and all non-stalled climbs (``vx_prog >= 0.35 m/s``).
    """
    robot = env.scene[asset_cfg.name]
    data = robot.data
    cmd_mgr = getattr(env, "command_manager", None)
    n_envs = int(env.num_envs)
    dev = env.device
    if cmd_mgr is None or getattr(data, "projected_gravity_b", None) is None or getattr(data, "root_lin_vel_b", None) is None:
        return torch.zeros(n_envs, device=dev, dtype=torch.float32)

    cmd = cmd_mgr.get_command(command_name)
    cmd_vx = cmd[:, 0]
    cmd_wz = cmd[:, 2] if cmd.shape[1] >= 3 else torch.zeros_like(cmd_vx)
    on_up = _terrain_type_mask(env, STAIRS_UP_TERRAINS)
    ep_len = getattr(env, "episode_length_buf", None)
    ep_ok = (ep_len >= int(grace_steps)) if (ep_len is not None and int(grace_steps) > 0) else torch.ones(n_envs, device=dev, dtype=torch.bool)

    g_b = tensor(data.projected_gravity_b)
    dtype = g_b.dtype
    travel_dir = torch.where(cmd_vx < 0.0, -1.0, 1.0).to(device=g_b.device, dtype=dtype)
    going_back = cmd_vx < 0.0
    vx_prog = tensor(data.root_lin_vel_b)[:, 0] * travel_dir
    upright = (-g_b[:, 2]).clamp(0.0, 1.0)

    blocked = (
        on_up
        & ep_ok
        & (cmd_vx.abs() >= float(min_cmd_vx))
        & (cmd_wz.abs() < float(max_wz_rad_s))
        & (vx_prog < float(stall_vx_mps))
        & (upright >= 0.70)
    )
    if not bool(blocked.any()):
        return torch.zeros(n_envs, device=dev, dtype=dtype)

    pos_attr = getattr(data, "body_pos_w", None)
    if pos_attr is None:
        pos_attr = getattr(data, "body_link_pos_w", None)
    if pos_attr is None:
        return torch.zeros(n_envs, device=dev, dtype=dtype)

    wpos_w = tensor(pos_attr)[:, asset_cfg.body_ids, :]
    if wpos_w.shape[1] < 4:
        return torch.zeros(n_envs, device=dev, dtype=dtype)
    wz = wpos_w[:, :4, 2]
    z_base = wz.amin(dim=1, keepdim=True)
    wh = (wz - z_base).clamp(min=0.0)
    lead_h = torch.where(going_back.unsqueeze(1), wh[:, 2:4], wh[:, 0:2])
    trail_h = torch.where(going_back.unsqueeze(1), wh[:, 0:2], wh[:, 2:4])
    lead_min_h = torch.minimum(lead_h[:, 0], lead_h[:, 1])
    lead_max_h = torch.maximum(lead_h[:, 0], lead_h[:, 1])
    lead_low_is_0 = lead_h[:, 0] <= lead_h[:, 1]
    trail_low_is_0 = trail_h[:, 0] <= trail_h[:, 1]
    trail_min_h = torch.minimum(trail_h[:, 0], trail_h[:, 1])

    # Require >=2 grounded wheels and NEVER reward both leading wheels airborne simultaneously (wheelie!)
    sensor = env.scene.sensors[sensor_cfg.name]
    raw_f = getattr(sensor.data, "net_normal_forces_w", None)
    if raw_f is None:
        raw_f = sensor.data.net_forces_w
    forces = tensor(raw_f)[:, sensor_cfg.body_ids, :].norm(dim=-1)
    grounded = forces >= float(force_threshold)
    n_gnd = grounded.sum(dim=1)
    lead_gnd = torch.where(going_back.unsqueeze(1), grounded[:, 2:4], grounded[:, 0:2])
    trail_gnd = torch.where(going_back.unsqueeze(1), grounded[:, 0:2], grounded[:, 2:4])
    lead_air_0 = ~lead_gnd[:, 0]
    lead_air_1 = ~lead_gnd[:, 1]
    n_lead_air = lead_air_0.long() + lead_air_1.long()
    trail_air_0 = ~trail_gnd[:, 0]
    trail_air_1 = ~trail_gnd[:, 1]
    n_trail_air = trail_air_0.long() + trail_air_1.long()

    vel_attr = getattr(data, "body_lin_vel_w", None)
    if vel_attr is None:
        vel_attr = getattr(data, "body_link_lin_vel_w", None)
    if vel_attr is not None:
        wvz = tensor(vel_attr)[:, asset_cfg.body_ids, 2][:, :4]
        lead_vz = torch.where(going_back.unsqueeze(1), wvz[:, 2:4], wvz[:, 0:2])
        trail_vz = torch.where(going_back.unsqueeze(1), wvz[:, 0:2], wvz[:, 2:4])
    else:
        lead_vz = torch.zeros_like(lead_h)
        trail_vz = torch.zeros_like(trail_h)

    # Mode 1: Both leading wheels below Step 1 (lead_max_h < 0.14 m) -> reward clean 3-wheel single-leading-wheel lift!
    m1_single_lead = (lead_max_h < 0.14) & (n_lead_air == 1)
    m1_h = torch.where(lead_air_0, lead_h[:, 0], lead_h[:, 1])
    m1_vz = torch.where(lead_air_0, lead_vz[:, 0], lead_vz[:, 1])

    # Mode 2: One leading wheel mounted Step 1 (lead_max_h >= 0.14 m), opposite leading wheel jammed below -> lift lower leading wheel!
    m2_low_lead = (lead_max_h >= 0.14) & (lead_min_h < 0.16) & (n_lead_air < 2)
    m2_air = torch.where(lead_low_is_0, lead_air_0, lead_air_1)
    m2_h = lead_min_h
    m2_vz = torch.where(lead_low_is_0, lead_vz[:, 0], lead_vz[:, 1])

    # Mode 3: Both leading wheels already climbed (lead_min_h >= 0.10 m), trailing wheel jammed on Step 1 (UP17 -2.0!) -> lift lower trailing wheel!
    # Measure trailing wheel lift progress by closing vertical gap to the higher trailing wheel (since the jammed trailing wheel IS z_base!).
    trail_wz = torch.where(going_back.unsqueeze(1), wz[:, 0:2], wz[:, 2:4])
    trail_gap = (torch.maximum(trail_wz[:, 0], trail_wz[:, 1]) - torch.minimum(trail_wz[:, 0], trail_wz[:, 1])).clamp(min=0.0)
    m3_trail = (lead_min_h >= 0.10) & (~m2_low_lead) & (trail_min_h < 0.12) & (n_trail_air == 1) & (n_lead_air == 0)
    m3_air = torch.where(trail_low_is_0, trail_air_0, trail_air_1)
    m3_h = (float(target_lift_m) * (1.0 - (trail_gap / 0.17).clamp(0.0, 1.0))).clamp(min=0.0)
    m3_vz = torch.where(trail_low_is_0, trail_vz[:, 0], trail_vz[:, 1])

    tgt_l = max(float(target_lift_m), 0.04)
    sel_air = torch.where(m1_single_lead, torch.ones_like(m2_air), torch.where(m2_low_lead, m2_air, torch.where(m3_trail, m3_air, torch.zeros_like(m2_air))))
    sel_h = torch.where(m1_single_lead, m1_h, torch.where(m2_low_lead, m2_h, torch.where(m3_trail, m3_h, torch.zeros_like(m1_h))))
    sel_vz = torch.where(m1_single_lead, m1_vz, torch.where(m2_low_lead, m2_vz, torch.where(m3_trail, m3_vz, torch.zeros_like(m1_vz))))

    h_score = torch.where(sel_air, (sel_h / tgt_l).clamp(0.0, 1.0), torch.zeros_like(sel_h))
    vz_score = torch.where(sel_air, ((sel_vz - 0.08) / 0.60).clamp(0.0, 1.0), torch.zeros_like(sel_vz))

    # Anti-wheelie pitch gate: drops smoothly to 0 past 24->36 deg nose-up so recovery uses leg lift, not backflip!
    nose_up_deg = torch.rad2deg(torch.atan2(-travel_dir * g_b[:, 0], (-g_b[:, 2]).clamp_min(1.0e-6)))
    pitch_safe = (1.0 - ((nose_up_deg - 24.0) / 12.0).clamp(0.0, 1.0))
    stall_w = ((float(stall_vx_mps) - vx_prog) / max(float(stall_vx_mps), 0.10)).clamp(0.0, 1.0)
    bonus = stall_w * pitch_safe * (0.55 * h_score + 0.45 * vz_score)
    return torch.where(blocked & (n_gnd >= 2) & (n_lead_air < 2), bonus, torch.zeros_like(bonus))


def flat_wheel_torque_fight_l2(
    env,
    asset_cfg,
    command_name: str = "base_velocity",
    axis_signs: tuple[float, ...] = URDF_WHEEL_AXIS_SIGNS,
    lateral_std: float = 0.35,
    yaw_straight_std: float | None = FLAT_WHEEL_TORQUE_FIGHT_YAW_STD,
    max_penalty: float = 200.0,
    stand_fight_scale: float = FLAT_WHEEL_TORQUE_STAND_FIGHT_SCALE,
    stand_mean_torque_scale: float = FLAT_WHEEL_TORQUE_STAND_MEAN_SCALE,
    stand_mean_huber_scale: float = FLAT_WHEEL_TORQUE_STAND_MEAN_HUBER_SCALE,
    stand_mean_eps_nm: float = FLAT_WHEEL_TORQUE_STAND_MEAN_EPS_NM,
    transient_min_gate: float = 0.0,
) -> torch.Tensor:
    """Penalize opposing wheel torque fighting on straight steady flat cruise, and both fighting + DC mean torque at settled standstill.

    Transforms applied wheel torques into forward-drive signs ``tau_fwd = tau * axis_signs``.
    On moving straight flat cruise, penalizes only variance across the 4 wheels (equal drive pays 0).
    At settled pure standstill (``||cmd|| < 0.05`` and ``||v_xy|| < 0.15``), amplifies variance by
    ``stand_fight_scale`` and adds quadratic + C-inf pseudo-Huber DC mean torque penalties to kill
    0.005-0.04 m/s slow drift without 25 Hz chatter while keeping passive ``kd*w_dq`` damping intact.
    """
    robot = env.scene[asset_cfg.name]
    tau = tensor(robot.data.applied_torque)[:, asset_cfg.joint_ids]
    cache = _robot_cache(robot)
    skey = ('wheel_fight_signs', tuple(axis_signs), tau.device, tau.dtype)
    signs = cache.get(skey)
    if signs is None:
        signs = tau.new_tensor(axis_signs)
        cache[skey] = signs
    tau_fwd = tau * signs
    mean_fwd = tau_fwd.mean(dim=1, keepdim=True)
    var_cost = (tau_fwd - mean_fwd).square().sum(dim=1)
    if float(stand_fight_scale) > 1.0 or float(stand_mean_torque_scale) > 0.0 or float(stand_mean_huber_scale) > 0.0:
        cmd_mgr = getattr(env, "command_manager", None)
        get_cmd = getattr(cmd_mgr, "get_command", None) if cmd_mgr is not None else None
        cmd = None
        if callable(get_cmd):
            try:
                cmd = get_cmd(command_name)
            except Exception:
                cmd = None
        if cmd is not None:
            settle_a, _ = _stand_settle_alpha(
                env, command_name, v_full=0.10, v_zero=0.35, dtype=var_cost.dtype
            )
            if settle_a is not None and bool((settle_a > 0.0).any()):
                mean_sq = mean_fwd.squeeze(1).square()
                stand_cost = (
                    float(stand_fight_scale) * var_cost
                    + float(stand_mean_torque_scale) * (4.0 * mean_sq)
                )
                if float(stand_mean_huber_scale) > 0.0:
                    eps = max(float(stand_mean_eps_nm), 1.0e-5)
                    huber_dc = torch.sqrt(mean_sq + eps * eps) - eps
                    stand_cost = stand_cost + float(stand_mean_huber_scale) * (4.0 * huber_dc)
                var_cost = var_cost + settle_a * (stand_cost - var_cost)
    var_cost = var_cost.clamp(max=float(max_penalty))
    gate = _flat_steady_straight_gate(
        env, command_name, lateral_std, var_cost.dtype,
        yaw_straight_std=yaw_straight_std, transient_min_gate=transient_min_gate
    )
    return gate * var_cost


def flat_straight_diag_balance_l2(
    env,
    sensor_cfg,
    asset_cfg=None,
    wheel_asset_cfg=None,
    command_name: str = "base_velocity",
    force_threshold: float = 10.0,
    force_deadband_n: float = FLAT_DIAG_FORCE_DEADBAND_N,
    force_scale_n: float = FLAT_DIAG_FORCE_SCALE_N,
    action_deadband: float = FLAT_DIAG_ACTION_DEADBAND,
    action_weight: float = FLAT_DIAG_ACTION_WEIGHT,
    max_calf_rad: float | None = None,
    max_calf_weight: float = FLAT_DIAG_MAX_CALF_WEIGHT,
    stand_anchor_load_slope: float = FLAT_DIAG_STAND_ANCHOR_LOAD_SLOPE,
    stand_anchor_deadband_rad: float = FLAT_DIAG_STAND_ANCHOR_DEADBAND_RAD,
    stand_calf_bowl_weight: float = FLAT_DIAG_STAND_CALF_BOWL_WEIGHT,
    stand_wheel_action_weight: float = FLAT_DIAG_STAND_WHEEL_ACTION_WEIGHT,
    stand_wheel_mean_action_weight: float = 0.0,
    stand_creep_vel_weight: float = FLAT_DIAG_STAND_CREEP_VEL_WEIGHT,
    stand_creep_vel_scale_mps: float = 0.03,
    wheel_axis_signs: tuple[float, ...] = URDF_WHEEL_AXIS_SIGNS,
    stand_force_scale: float = FLAT_DIAG_STAND_FORCE_SCALE,
    stand_force_knee: float = FLAT_DIAG_STAND_FORCE_KNEE,
    stand_max_penalty: float = FLAT_DIAG_STAND_MAX_PENALTY,
    calf_signs: tuple[float, ...] = (1.0, -1.0, -1.0, 1.0),
    flat_lateral_min_vy: float = FLAT_ROLLING_LOCK_MAX_VY_MPS,
    shove_tilt_deg: float = FLAT_ROLLING_LOCK_SHOVE_TILT_DEG,
    max_penalty: float = FLAT_DIAG_BALANCE_MAX_PENALTY,
) -> torch.Tensor:
    """Close the 4-wheel static-indeterminacy diagonal pumping nullspace strictly on straight local flat.

    Penalizes (1) grounded diagonal normal-force imbalance ``|(F_FR + F_RL) - (F_FL + F_RR)|``
    (which is mathematically orthogonal to both fore-aft and left-right off-center cargo shifts!),
    (2) leg action-target L/R anti-symmetry ``(a_R + a_L)`` above a small deadband (clearing
    off-center cargo trim while crushing 15-deg 3.7 Hz diagonal TGT pumping and -2.5 deg static bias),
    and (3) straight-flat calf over-extension beyond ``max_calf_rad`` (2.08 rad / 119.2 deg), blocking
    the delayed heavy-load straight-leg stiffness singularity at ~122-125 deg while leaving 0 kg (112.3 deg)
    and loaded nominal (118.7 deg) completely untouched.
    Strictly 0.0 on stairs (releases 20 cm before Step 1), slopes, omni strafe/yaw, air/landing, and shoves.
    """
    sensor_data = env.scene.sensors[sensor_cfg.name].data
    raw_f = getattr(sensor_data, "net_normal_forces_w", None)
    if raw_f is None:
        raw_f = sensor_data.net_forces_w
    forces = tensor(raw_f)[:, sensor_cfg.body_ids, :].norm(dim=-1)
    dev, dt = forces.device, forces.dtype
    n_gnd = (forces >= float(force_threshold)).sum(dim=1)
    all4_gnd = n_gnd == forces.shape[1]

    robot = env.scene["robot"] if isinstance(env.scene, dict) else getattr(env.scene, "robot", None)
    if robot is None:
        try:
            robot = env.scene["robot"]
        except Exception:
            robot = None
    load_s = _robot_load_scale(env, robot, dev, dt) if robot is not None else None
    if load_s is not None:
        f_db = float(force_deadband_n) * load_s
        f_sc = (float(force_scale_n) * load_s).clamp_min(1.0)
    else:
        f_db = float(force_deadband_n)
        f_sc = max(float(force_scale_n), 1.0)

    # Canonical WHEEL_CONTACTS order [0:FR, 1:FL, 2:RR, 3:RL]
    diag_diff = ((forces[:, 0] + forces[:, 3]) - (forces[:, 1] + forces[:, 2])).abs()
    u_f = (diag_diff - f_db).clamp_min(0.0) / f_sc
    cost_f = 0.25 * u_f + u_f.square()

    cost_a = torch.zeros_like(cost_f)
    act_mgr = getattr(env, "action_manager", None)
    act_raw = getattr(act_mgr, "action", None) if act_mgr is not None else None
    if act_raw is not None and float(action_weight) > 0.0:
        act = tensor(act_raw)
        if act.shape[1] >= 12:
            # Canonical LEG_JOINTS order: FR(0,1,2), FL(3,4,5), RR(6,7,8), RL(9,10,11); mirror sum R + L == 0.
            right_a = torch.cat((act[:, 0:3], act[:, 6:9]), dim=1)
            left_a = torch.cat((act[:, 3:6], act[:, 9:12]), dim=1)
            exc_a = ((right_a + left_a).abs() - float(action_deadband)).clamp_min(0.0)
            cost_a = float(action_weight) * (0.25 * exc_a.sum(dim=1) + exc_a.square().sum(dim=1))

    cost_calf = torch.zeros_like(cost_f)
    if asset_cfg is not None and max_calf_rad is not None and float(max_calf_weight) > 0.0:
        c_robot = env.scene[asset_cfg.name]
        c_ids = tuple(asset_cfg.joint_ids)
        q_c = tensor(c_robot.data.joint_pos)[:, c_ids]
        joint_names = getattr(c_robot, "joint_names", None)
        cache = _robot_cache(c_robot)
        ckey = (
            "flat_diag_calf_signs_v1",
            c_ids,
            tuple(joint_names) if joint_names is not None else None,
            tuple(calf_signs),
            q_c.device,
            q_c.dtype,
        )
        signs = cache.get(ckey)
        if signs is None:
            if joint_names is not None and all(
                joint_names[idx].startswith(("fr_", "fl_", "rr_", "rl_")) for idx in c_ids
            ):
                sign_list = [(1.0 if joint_names[idx].startswith(("fr_", "rl_")) else -1.0) for idx in c_ids]
            else:
                sign_list = list(calf_signs[: len(c_ids)])
            signs = q_c.new_tensor(sign_list)
            cache[ckey] = signs
        u_c_move = (q_c * signs - float(max_calf_rad)).clamp_min(0.0) / 0.10
        cost_calf_move = float(max_calf_weight) * (0.25 * u_c_move.sum(dim=1) + u_c_move.square().sum(dim=1))
        # On pure standstill (||cmd|| < 0.05), replace the sharp 2.08 rad (119.2 deg) one-sided kink
        # with a smooth symmetric quadratic bowl centered at 1.96 + 0.10*(load_s-1) (0 kg: 112.3 deg,
        # +20 kg: 114.6 deg) plus a soft safety ceiling only above 2.14 rad (122.6 deg).
        # Paired with exempt_standstill=True in terrain_aware_leg_torques_l2, this gives a unique
        # asymptotically stable standstill equilibrium with zero t>20s relaxation oscillation.
        cmd_mgr_st = getattr(env, "command_manager", None)
        get_cmd_st = getattr(cmd_mgr_st, "get_command", None) if cmd_mgr_st is not None else None
        cmd_st = None
        if callable(get_cmd_st):
            try:
                cmd_st = get_cmd_st(command_name)
            except Exception:
                cmd_st = None
        if cmd_st is not None and float(stand_calf_bowl_weight) > 0.0:
            is_stand = torch.linalg.vector_norm(cmd_st, dim=1) < 0.05
            if bool(is_stand.any()):
                ls = load_s if load_s is not None else torch.ones_like(cost_f)
                anc = (1.96 + float(stand_anchor_load_slope) * (ls - 1.0).clamp_min(0.0)).clamp_max(2.02).unsqueeze(1)
                err_b = ((q_c * signs - anc).abs() - float(stand_anchor_deadband_rad)).clamp_min(0.0) / 0.10
                u_safe = (q_c * signs - 2.14).clamp_min(0.0) / 0.08
                c_bowl = float(stand_calf_bowl_weight) * err_b.square().sum(dim=1) + float(max_calf_weight) * u_safe.square().sum(dim=1)
                cost_calf = torch.where(is_stand, c_bowl, cost_calf_move)
            else:
                cost_calf = cost_calf_move
        elif cmd_st is not None and float(stand_anchor_load_slope) > 0.0:
            # Proven v0.0.18d load-adaptive pure-standstill upper calf anchor (zero oscillation in m2001/m2501).
            is_stand = torch.linalg.vector_norm(cmd_st, dim=1) < 0.05
            if bool(is_stand.any()):
                ls = load_s if load_s is not None else torch.ones_like(cost_f)
                anc = (1.96 + float(stand_anchor_load_slope) * (ls - 1.0).clamp_min(0.0)).clamp_max(2.035)
                ceil_st = (anc + float(stand_anchor_deadband_rad)).unsqueeze(1)
                u_st = (q_c * signs - ceil_st).clamp_min(0.0) / 0.08
                c_st = float(max_calf_weight) * (0.30 * u_st.sum(dim=1) + u_st.square().sum(dim=1))
                cost_calf = cost_calf_move + torch.where(is_stand, c_st, torch.zeros_like(c_st))
            else:
                cost_calf = cost_calf_move
        else:
            cost_calf = cost_calf_move

    # C2-smooth settled-standstill zero-drift lock (v0.0.18f):
    #   (a) purely quadratic normalized wheel-action penalty (aw/0.10)^2 capped at 3.0 per env —
    #       zero slope at aw==0 (eliminates 18e 25 Hz |aw| chatter), 32x stronger than raw aw^2 at 0.02-0.10!
    #   (b) purely quadratic velocity/wheel-vel anti-creep (0.002 m/s, 0.03 rad/s), individually capped at 6.0
    #       so braking/settling transients never saturate max_penalty and kill leg-balance gradients.
    # Both gated on ||vel_xy|| < 0.15 so hard braking (3.0 -> 0) keeps full wheel-brake authority.
    cost_creep = torch.zeros_like(cost_f)
    is_settled_stand = torch.zeros(forces.shape[0], dtype=torch.bool, device=dev)
    if robot is not None:
        cmd_mgr_cr = getattr(env, "command_manager", None)
        get_cmd_cr = getattr(cmd_mgr_cr, "get_command", None) if cmd_mgr_cr is not None else None
        if callable(get_cmd_cr):
            try:
                cmd_cr = get_cmd_cr(command_name)
            except Exception:
                cmd_cr = None
            if cmd_cr is not None:
                is_stand_cr = torch.linalg.vector_norm(cmd_cr, dim=1) < 0.05
                lv_cr = getattr(getattr(robot, "data", None), "root_lin_vel_b", None)
                if lv_cr is not None:
                    vxy_spd = torch.linalg.vector_norm(tensor(lv_cr)[:, :2], dim=1)
                    settle_a_cr = (is_stand_cr.to(dtype=dt) * ((0.35 - vxy_spd) / 0.25).clamp(0.0, 1.0))
                    is_settled = settle_a_cr > 0.0
                else:
                    vxy_spd = None
                    settle_a_cr = is_stand_cr.to(dtype=dt)
                    is_settled = is_stand_cr
                is_settled_stand = is_stand_cr & (vxy_spd < 0.15) if vxy_spd is not None else is_stand_cr
                if bool(is_settled.any()):
                    k_st = max(float(stand_force_knee), 0.1)
                    u_f_st = torch.where(u_f <= k_st, u_f.square(), 2.0 * k_st * u_f - k_st * k_st)
                    cost_f_st = (0.25 * u_f + u_f_st) * float(stand_force_scale)
                    cost_f = cost_f + settle_a_cr * (cost_f_st - cost_f)
                    c_v = torch.zeros_like(cost_f)
                    if float(stand_creep_vel_weight) > 0.0:
                        v_sc = max(float(stand_creep_vel_scale_mps), 1.0e-3)
                        v_ratio = v_sc / 0.03
                        v_eps = 0.003 * min(1.0, max(0.5, v_ratio))
                        if vxy_spd is not None:
                            u_v = (vxy_spd - 0.001).clamp_min(0.0) / v_sc
                            h_v = (torch.sqrt(vxy_spd.square() + v_eps * v_eps) - v_eps) / v_sc
                            c_v = c_v + u_v.square() + 0.50 * h_v
                        if wheel_asset_cfg is not None:
                            w_robot = env.scene[wheel_asset_cfg.name]
                            jv_cr = getattr(getattr(w_robot, "data", None), "joint_vel", None)
                            if jv_cr is not None:
                                wv = tensor(jv_cr)[:, wheel_asset_cfg.joint_ids].abs()
                                w_db = 0.03 * min(1.0, max(0.5, v_ratio))
                                w_sc = max(0.40 * v_ratio, 0.05)
                                u_w = (wv - w_db).clamp_min(0.0) / w_sc
                                c_v = c_v + u_w.square().mean(dim=1)
                        c_v_term = (float(stand_creep_vel_weight) * c_v).clamp(max=6.0)
                        cost_creep = cost_creep + settle_a_cr * c_v_term
                    if float(stand_wheel_action_weight) > 0.0 and act_raw is not None:
                        act_w = tensor(act_raw)
                        if act_w.shape[1] >= 16:
                            aw_scaled = (act_w[:, 12:16] / 0.10).square().mean(dim=1).clamp(max=3.0)
                            c_wa = float(stand_wheel_action_weight) * aw_scaled
                            cost_creep = cost_creep + torch.where(is_settled, c_wa, torch.zeros_like(c_wa))
                    if float(stand_wheel_mean_action_weight) > 0.0 and act_mgr is not None:
                        aw_raw = None
                        get_term = getattr(act_mgr, "get_term", None)
                        if callable(get_term):
                            try:
                                w_term = get_term("joint_vel")
                                rw = getattr(w_term, "raw_actions", None)
                                if rw is not None and rw.shape[-1] >= 4:
                                    aw_raw = tensor(rw)[:, :4]
                            except Exception:
                                aw_raw = None
                        if aw_raw is None and act_raw is not None:
                            act_w = tensor(act_raw)
                            if act_w.shape[1] >= 16:
                                aw_raw = act_w[:, 12:16]
                        if aw_raw is not None:
                            w_signs = aw_raw.new_tensor(wheel_axis_signs[:4])
                            aw_fwd = aw_raw * w_signs
                            # Common-mode forward/reverse bias & yaw-mode twist ONLY — orthogonal to
                            # front-vs-rear pitch balance so wheels keep full balancing compliance!
                            aw_mean = aw_fwd.mean(dim=1)
                            aw_yaw = 0.5 * (aw_fwd[:, 0] + aw_fwd[:, 2]) - 0.5 * (aw_fwd[:, 1] + aw_fwd[:, 3])
                            u_m = (torch.sqrt(aw_mean.square() + 0.003 * 0.003) - 0.003) / 0.015
                            c_wm = (u_m + 0.50 * (aw_mean / 0.015).square()).clamp(max=3.5)
                            u_y = (torch.sqrt(aw_yaw.square() + 0.006 * 0.006) - 0.006) / 0.030
                            c_wy = (0.50 * u_y).clamp(max=1.5)
                            c_wmean = float(stand_wheel_mean_action_weight) * (c_wm + c_wy)
                            cost_creep = cost_creep + torch.where(is_settled, c_wmean, torch.zeros_like(c_wmean))

    gate = _flat_rolling_lock_gate(
        env, command_name, max_vy_mps=flat_lateral_min_vy, shove_tilt_deg=shove_tilt_deg, dtype=dt
    )
    if gate is None:
        gate = torch.ones_like(cost_f)
    eff_max_pen = torch.where(
        is_settled_stand,
        torch.full_like(cost_f, float(stand_max_penalty)),
        torch.full_like(cost_f, float(max_penalty)),
    )
    # Close the +20 kg standstill diagonal-stomping loophole: unloading 1-2 wheels (<10 N) at settled
    # standstill must NOT zero out the balance guard, while moving cruise & mid-air drops keep all4_gnd.
    gnd_mask = all4_gnd | (is_settled_stand & (n_gnd >= 2))
    total = torch.minimum(cost_f + cost_a + cost_calf + cost_creep, eff_max_pen) * gate * gnd_mask.to(dtype=dt)
    ep_len = getattr(env, "episode_length_buf", None)
    if ep_len is not None:
        total = torch.where(ep_len >= 2, total, torch.zeros_like(total))
    return total


class FlatStandAnchorDrift(ManagerTermBase):
    """Low-pass world-frame standstill anchor drift penalty strictly on settled local flat.

    After ``||cmd|| < 0.05``, ``||v_xy|| < 0.10 m/s``, and ``|wz| < 0.15 rad/s`` hold for
    ``settle_s`` (0.50 s) on locally-flat ground without shove tilt, latches ``(x0, y0, yaw0)``
    and applies a C-inf pseudo-Huber penalty on cumulative XY displacement and yaw drift.
    Releases and resets immediately on any nonzero command, off-flat terrain, shove tilt, or
    external push (``||v_xy|| >= 0.25 m/s``). Zero high-frequency derivative, zero 25 Hz chatter.
    """

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        n = int(env.num_envs)
        dev = env.device
        self.anchor_xy = torch.zeros(n, 2, device=dev, dtype=torch.float32)
        self.anchor_yaw = torch.zeros(n, device=dev, dtype=torch.float32)
        self.settled_steps = torch.zeros(n, device=dev, dtype=torch.int32)
        self.anchored = torch.zeros(n, device=dev, dtype=torch.bool)

    def reset(self, env_ids=None):
        ids = env_indices(env_ids, self.anchored.shape[0], self.anchored.device)
        self.anchor_xy[ids] = 0.0
        self.anchor_yaw[ids] = 0.0
        self.settled_steps[ids] = 0
        self.anchored[ids] = False

    def __call__(
        self,
        env,
        command_name: str = "base_velocity",
        pos_eps_m: float = FLAT_STAND_ANCHOR_POS_EPS_M,
        pos_scale_m: float = FLAT_STAND_ANCHOR_POS_SCALE_M,
        yaw_weight: float = FLAT_STAND_ANCHOR_YAW_WEIGHT,
        yaw_eps_rad: float = 0.005,
        yaw_scale_rad: float = 0.08,
        settle_s: float = FLAT_STAND_ANCHOR_SETTLE_S,
        shove_tilt_deg: float = FLAT_ROLLING_LOCK_SHOVE_TILT_DEG,
        slope_shove_tilt_deg: float = FLAT_STAND_ANCHOR_SLOPE_SHOVE_TILT_DEG,
        slope_scale: float = FLAT_STAND_ANCHOR_SLOPE_SCALE,
        slope_pos_scale_m: float = FLAT_STAND_ANCHOR_SLOPE_POS_SCALE_M,
        max_penalty: float = FLAT_STAND_ANCHOR_MAX_PENALTY,
    ) -> torch.Tensor:
        cmd = env.command_manager.get_command(command_name)
        data = env.scene["robot"].data
        pos_xy = tensor(data.root_pos_w)[:, :2].to(dtype=torch.float32)
        _, _, yaw = euler_xyz_from_quat(tensor(data.root_quat_w))
        yaw = yaw.to(dtype=torch.float32)
        vxy_spd = torch.linalg.vector_norm(tensor(data.root_lin_vel_b)[:, :2], dim=1)
        wz_abs = tensor(data.root_ang_vel_b)[:, 2].abs()
        on_flat = _locally_flat_ground_mask(env)
        on_slope = _terrain_type_mask(env, STEEP_SLOPE_TERRAINS + CROSSFALL_TERRAINS)
        on_anchor = on_flat | on_slope
        is_stand = torch.linalg.vector_norm(cmd, dim=1) < 0.05

        not_shoved = torch.ones_like(is_stand)
        g_raw = getattr(data, "projected_gravity_b", None)
        if g_raw is not None and float(shove_tilt_deg) > 0.0:
            g = tensor(g_raw)
            tilt_ang = torch.atan2(torch.hypot(g[:, 0], g[:, 1]), (-g[:, 2]).clamp_min(1.0e-6))
            tilt_lim = torch.where(
                on_slope,
                torch.full_like(tilt_ang, math.radians(float(slope_shove_tilt_deg))),
                torch.full_like(tilt_ang, math.radians(float(shove_tilt_deg))),
            )
            not_shoved = tilt_ang < tilt_lim

        ep_len = getattr(env, "episode_length_buf", None)
        ep_ok = torch.ones_like(is_stand)
        if ep_len is not None:
            just_reset = ep_len <= 1
            if bool(just_reset.any()):
                self.settled_steps = torch.where(just_reset, torch.zeros_like(self.settled_steps), self.settled_steps)
                self.anchored = torch.where(just_reset, torch.zeros_like(self.anchored), self.anchored)
            ep_ok = ep_len >= 2

        qualify = on_anchor & is_stand & not_shoved & ep_ok & (vxy_spd < 0.28)
        quiet = qualify & (vxy_spd < 0.12) & (wz_abs < 0.15)
        step_dt = float(getattr(env, "step_dt", 0.02))
        settle_n = max(1, int(round(float(settle_s) / max(step_dt, 1.0e-4))))
        self.settled_steps = torch.where(
            quiet,
            (self.settled_steps + 1).clamp_max(settle_n),
            torch.where(qualify, self.settled_steps, torch.zeros_like(self.settled_steps)),
        )
        newly_anchored = qualify & (~self.anchored) & (self.settled_steps >= settle_n)
        if bool(newly_anchored.any()):
            self.anchor_xy = torch.where(newly_anchored.unsqueeze(1), pos_xy, self.anchor_xy)
            self.anchor_yaw = torch.where(newly_anchored, yaw, self.anchor_yaw)
        self.anchored = torch.where(qualify, self.anchored | newly_anchored, torch.zeros_like(self.anchored))

        d_pos = torch.linalg.vector_norm(pos_xy - self.anchor_xy, dim=1)
        ep_p = max(float(pos_eps_m), 1.0e-5)
        eff_pos_scale = torch.where(
            on_slope,
            torch.full_like(d_pos, max(float(slope_pos_scale_m), 1.0e-3)),
            torch.full_like(d_pos, max(float(pos_scale_m), 1.0e-3)),
        )
        pos_h = (torch.sqrt(d_pos.square() + ep_p * ep_p) - ep_p) / eff_pos_scale
        d_yaw = wrap_to_pi(yaw - self.anchor_yaw).abs()
        ep_y = max(float(yaw_eps_rad), 1.0e-5)
        yaw_h = (torch.sqrt(d_yaw.square() + ep_y * ep_y) - ep_y) / max(float(yaw_scale_rad), 1.0e-3)
        raw_cost = (pos_h + float(yaw_weight) * yaw_h).clamp(max=float(max_penalty))
        cost = torch.where(on_slope, raw_cost * float(slope_scale), raw_cost)
        return torch.where(self.anchored, cost, torch.zeros_like(cost))


def steep_slope_sprawl_guard_l2(
    env,
    asset_cfg,
    command_name: str = "base_velocity",
    max_front_reach_m: float = STEEP_SLOPE_MAX_FRONT_REACH_M,
    max_rear_reach_m: float = STEEP_SLOPE_MAX_REAR_REACH_M,
    min_leg_clr_m: float = STEEP_SLOPE_MIN_LEG_CLR_M,
    scale_m: float = STEEP_SLOPE_SPRAWL_SCALE_M,
    max_penalty: float = STEEP_SLOPE_SPRAWL_MAX_PENALTY,
    terrains: tuple[str, ...] = STEEP_SLOPE_TERRAINS,
    hf_slope_min_leg_clr_m: float | None = None,
) -> torch.Tensor:
    """Prevent fore-aft wheelbase sprawl (+34 cm split) and body-normal crouch on steep & scree slopes.

    Expects ``asset_cfg.body_ids`` in canonical 12-body ``STAIR_POSTURE_BODIES`` order:
    ``[0:4]`` hips ``(FR, FL, RR, RL)``, ``[4:8]`` calves, ``[8:12]`` feet ``(FR, FL, RR, RL)``.
    Strictly zero on locally-flat ground, stairs, active turns (``|cmd_wz| >= 0.25``), and air/landing.
    """
    robot = env.scene[asset_cfg.name]
    data = robot.data
    pos_attr = getattr(data, "body_link_pos_w", None)
    if pos_attr is None:
        pos_attr = getattr(data, "body_pos_w", None)
    if pos_attr is None:
        return torch.zeros(env.num_envs, device=env.device, dtype=torch.float32)
    body_pos = tensor(pos_attr)
    ids = tuple(asset_cfg.body_ids)
    if len(ids) != 12:
        raise ValueError(f"steep_slope_sprawl_guard_l2 requires 12 canonical [hips, calves, feet] body_ids, got {len(ids)}")
    n_envs = body_pos.shape[0]
    dev, dt = body_pos.device, body_pos.dtype

    hip_pos = body_pos[:, ids[0:4], :]
    foot_pos = body_pos[:, ids[8:12], :]
    rel_w = foot_pos - hip_pos
    root_quat = getattr(data, "root_quat_w", None)
    if root_quat is not None:
        rq = tensor(root_quat)[:, None, :].expand(-1, 4, -1)
        rel_b = quat_apply_inverse(rq.reshape(-1, 4), rel_w.reshape(-1, 3)).reshape(rel_w.shape)
    else:
        rel_b = rel_w

    sc = max(float(scale_m), 1.0e-3)
    u_f = (rel_b[:, 0:2, 0] - float(max_front_reach_m)).clamp_min(0.0) / sc
    u_r = (-rel_b[:, 2:4, 0] - float(max_rear_reach_m)).clamp_min(0.0) / sc
    eff_min_clr: float | torch.Tensor = float(min_leg_clr_m)
    on_hf_slp = _terrain_type_mask(env, SLOPE_TERRAINS) & (~_locally_flat_ground_mask(env))
    if hf_slope_min_leg_clr_m is not None:
        eff_min_clr = torch.where(
            on_hf_slp,
            torch.full((n_envs,), float(hf_slope_min_leg_clr_m), device=dev, dtype=dt),
            torch.full((n_envs,), float(min_leg_clr_m), device=dev, dtype=dt),
        ).unsqueeze(1)
    u_z = (eff_min_clr - (-rel_b[:, :, 2])).clamp_min(0.0) / sc
    cost = (
        (0.25 * u_f + u_f.square()).sum(dim=1)
        + (0.25 * u_r + u_r.square()).sum(dim=1)
        + (0.25 * u_z + u_z.square()).sum(dim=1)
    ).clamp(max=float(max_penalty))

    cmd_mgr = getattr(env, "command_manager", None)
    if cmd_mgr is not None:
        cmd = cmd_mgr.get_command(command_name)
        if cmd is not None and cmd.shape[1] >= 3:
            turning = cmd[:, 2].abs() >= 0.25
            cost = torch.where(turning, torch.zeros_like(cost), cost)

    grav_raw = getattr(data, "projected_gravity_b", None)
    if grav_raw is not None:
        g = tensor(grav_raw)
        cost = cost * (-g[:, 2]).clamp(0.0, 0.7) / 0.7
        if hf_slope_min_leg_clr_m is not None:
            p_sp = torch.atan2(g[:, 0].abs(), torch.hypot(g[:, 1], (-g[:, 2]).clamp_min(1.0e-6)))
            sp_fade = (1.0 - (p_sp - math.radians(24.0)).clamp_min(0.0) / math.radians(14.0)).clamp(0.0, 1.0)
            cost = torch.where(on_hf_slp, cost * (0.25 + 0.75 * sp_fade), cost)

    on_steep = _terrain_type_mask(env, terrains) & (~_locally_flat_ground_mask(env))
    exempt_any, _, _ = _airborne_landing_exempt_mask(env, command_name)
    if exempt_any is not None:
        on_steep = on_steep & (~exempt_any)
    return torch.where(on_steep, cost, torch.zeros_like(cost))


def _robot_load_scale(env, asset, device: torch.device, dtype: torch.dtype) -> torch.Tensor | None:
    """Return cached per-env gravitational load factor ``(total_mass / 49.152 kg).clamp(1.0, 1.60)``.

    Exact ``1.0`` on unloaded/light worlds (zero change to nominal 49 kg thresholds) and scales
    proportionally on heavy-cargo worlds (e.g. ``1.41x`` at +20 kg) so static upright hip support
    is never penalized as wasteful inward tire clamping. Returns ``None`` for mocks without masses.
    """
    cache_key = "_thunder_robot_load_scale"
    cached = getattr(env, cache_key, None)
    if isinstance(cached, torch.Tensor) and cached.device == device and cached.dtype == dtype:
        return cached
    data = getattr(asset, "data", None)
    raw_mass = getattr(data, "default_mass", None) if data is not None else None
    if raw_mass is None:
        return None
    try:
        m = tensor(raw_mass)
    except TypeError:
        return None
    if m.ndim != 2 or m.shape[1] < 1:
        return None
    total_mass = m.to(device=device, dtype=dtype).sum(dim=1)
    scale = (total_mass / float(NOMINAL_ROBOT_TOTAL_MASS_KG)).clamp(min=1.0, max=1.60)
    try:
        setattr(env, cache_key, scale)
    except Exception:
        pass
    return scale


def hip_torque_deadband_l2(
    env,
    asset_cfg,
    command_name: str = "base_velocity",
    deadband_nm: float = HIP_TORQUE_DEADBAND_NM,
    lateral_std: float = 0.35,
    smooth_terrains: tuple[str, ...] = SMOOTH_ROLLING_TERRAINS,
    flat_scale: float = HIP_TORQUE_FLAT_SCALE,
    non_smooth_scale: float = HIP_TORQUE_NON_SMOOTH_SCALE,
    non_smooth_deadband_nm: float = HIP_TORQUE_NON_SMOOTH_DEADBAND_NM,
    transient_scale: float = 1.0,
    max_penalty: float = HIP_TORQUE_DEADBAND_MAX_PENALTY,
) -> torch.Tensor:
    """Penalize wasteful inward hip squeezing on straight cruising & stairs without damping turns.

    Uses a tight ``deadband_nm`` (10.5 Nm) with ``flat_scale`` (3.20x) on straight flat cruising,
    relaxes smooth-terrain clamping by ``transient_scale`` (0.25x) during 1.5 s step-launch transients
    so high-speed sprint launches never collide with static tire-clamping cost, and keeps a gentler
    ``non_smooth_scale`` (0.25x) above ``non_smooth_deadband_nm`` (15.5 Nm) on straight stairs/obstacles.
    """
    asset = env.scene[asset_cfg.name]
    tau = tensor(asset.data.applied_torque)[:, asset_cfg.joint_ids]
    cmd = env.command_manager.get_command(command_name)
    lat_sq = cmd[:, 1].square() + (0.5 * cmd[:, 2]).square()
    straight_gate = torch.exp(-lat_sq / (float(lateral_std) ** 2))
    on_smooth = _terrain_type_mask(env, smooth_terrains)

    load_scale = _robot_load_scale(env, asset, tau.device, tau.dtype)
    if load_scale is not None and load_scale.shape[0] == tau.shape[0]:
        eff_deadband = float(deadband_nm) * load_scale[:, None]
        eff_ns_deadband = float(non_smooth_deadband_nm) * load_scale[:, None]
    else:
        eff_deadband = float(deadband_nm)
        eff_ns_deadband = float(non_smooth_deadband_nm)

    smooth_excess = (tau.abs() - eff_deadband).clamp_min(0.0)
    smooth_raw = smooth_excess.square().sum(dim=1).clamp(max=float(max_penalty))
    if float(flat_scale) != 1.0:
        on_flat = _terrain_type_mask(env, ('flat',))
        smooth_scale = torch.where(on_flat, float(flat_scale), 1.0)
    else:
        smooth_scale = torch.ones_like(smooth_raw)
    if float(transient_scale) != 1.0:
        timer = None
        try:
            cmd_term = env.command_manager.get_term(command_name)
            timer = getattr(cmd_term, "transient_timer", None)
        except Exception:
            timer = None
        if timer is not None:
            smooth_scale = torch.where(timer > 0.0, smooth_scale * float(transient_scale), smooth_scale)

    if float(non_smooth_scale) > 0.0:
        ns_excess = (tau.abs() - eff_ns_deadband).clamp_min(0.0)
        ns_raw = ns_excess.square().sum(dim=1).clamp(max=float(max_penalty))
        cost = torch.where(on_smooth, smooth_scale * smooth_raw, float(non_smooth_scale) * ns_raw)
    else:
        cost = torch.where(on_smooth, smooth_scale * smooth_raw, torch.zeros_like(smooth_raw))
    return straight_gate * cost


def asymmetric_joint_power(
    env,
    asset_cfg,
    neg_power_scale: float = FRESH_JOINT_NEG_POWER_SCALE,
) -> torch.Tensor:
    """Weighted mechanical power penalizing dissipative/fighting negative work more than positive drive.

    Relaxes to 0.10x during post-flight drop-landing shock absorption so active knee-flex yielding
    is never discouraged by dissipative negative-work penalties (0% change on stairs or grounded flat).
    """
    data = env.scene[asset_cfg.name].data
    tau = tensor(data.applied_torque)[:, asset_cfg.joint_ids]
    vel = tensor(data.joint_vel)[:, asset_cfg.joint_ids]
    p = tau * vel
    pos = p.clamp_min(0.0).sum(dim=1)
    neg = (-p).clamp_min(0.0).sum(dim=1)
    cost = pos + float(neg_power_scale) * neg
    _, _, exempt_land = _airborne_landing_exempt_mask(env)
    if exempt_land is not None:
        cost = torch.where(exempt_land, 0.10 * cost, cost)
    return cost


def leg_torque_barrier_l2(
    env,
    asset_cfg,
    torque_threshold_nm: float = LEG_TORQUE_BARRIER_NM,
    scale_nm: float = LEG_TORQUE_BARRIER_SCALE_NM,
    max_penalty: float = LEG_TORQUE_BARRIER_MAX_PENALTY,
) -> torch.Tensor:
    """Soft unilateral quadratic barrier on leg torques above ``torque_threshold_nm``.

    Zero penalty during normal 20-75 Nm locomotion/climbing; sharply penalizes 85-120 Nm stair
    slams and hard flat braking jolts so the policy uses wheel regen and compliant leg absorption.
    """
    tau = tensor(env.scene[asset_cfg.name].data.applied_torque)[:, asset_cfg.joint_ids]
    excess = (tau.abs() - float(torque_threshold_nm)).clamp_min(0.0) / float(scale_nm)
    return excess.square().sum(dim=1).clamp(max=float(max_penalty))


def regen_bus_power_barrier_l2(
    env,
    asset_cfg,
    total_threshold_w: float = REGEN_BUS_POWER_THRESHOLD_W,
    total_scale_w: float = REGEN_BUS_POWER_SCALE_W,
    joint_threshold_w: float = REGEN_JOINT_POWER_THRESHOLD_W,
    joint_scale_w: float = REGEN_JOINT_POWER_SCALE_W,
    stairs_down_total_threshold_w: float = REGEN_STAIRS_DOWN_BUS_THRESHOLD_W,
    stairs_down_joint_threshold_w: float = REGEN_STAIRS_DOWN_JOINT_THRESHOLD_W,
    linear_knee: float = REGEN_POWER_BARRIER_LINEAR_KNEE,
    max_penalty: float = REGEN_POWER_BARRIER_MAX_PENALTY,
    stairs_down_transient_scale: float = REGEN_STAIRS_DOWN_TRANSIENT_SCALE,
    stair_turn_scale: float = REGEN_STAIR_TURN_SCALE,
    ovp_bus_threshold_w: float = REGEN_OVP_BUS_THRESHOLD_W,
    ovp_bus_scale_w: float = REGEN_OVP_BUS_SCALE_W,
    ovp_bus_weight: float = REGEN_OVP_BUS_WEIGHT,
    emergency_pitch_deg: float = STAIRS_DOWN_EMERGENCY_PITCH_DEG,
    command_name: str = "base_velocity",
    slope_total_threshold_w: float | None = None,
    slope_joint_threshold_w: float | None = None,
    slope_ovp_threshold_w: float | None = None,
    stairs_down_ovp_threshold_w: float | None = None,
    stairs_down_terrain_scale: float | None = None,
    flat_total_threshold_w: float | None = None,
    flat_total_scale_w: float | None = None,
    flat_joint_threshold_w: float | None = None,
    flat_joint_scale_w: float | None = None,
    flat_ovp_threshold_w: float | None = None,
    flat_ovp_scale_w: float | None = None,
    flat_ovp_weight: float | None = None,
) -> torch.Tensor:
    """Unilateral C1 quadratic-to-linear DC-bus regenerative power barrier across all 16 motors.

    Uses physical gravitational descent headroom (420 W total / 160 W joint) on ``STAIRS_DOWN_TERRAINS``
    so brisk 0.65-0.95 m/s descent (m*g*vz = 200-420 W for 49.15 kg) pays zero crawl-inducing penalty,
    while slamming past 420 W (or >220 W elsewhere / on reversal transients) hits the steep C1 barrier.
    """
    asset = env.scene[asset_cfg.name]
    data = asset.data
    tau = tensor(data.applied_torque)[:, asset_cfg.joint_ids]
    vel = tensor(data.joint_vel)[:, asset_cfg.joint_ids]
    p_reg = (-tau * vel).clamp_min(0.0)
    p_tot = p_reg.sum(dim=1)
    on_sd = (
        _terrain_type_mask(env, STAIRS_DOWN_TERRAINS)
        if (hasattr(env, "num_envs") and hasattr(env, "device"))
        else None
    )
    sd_load = _robot_load_scale(env, asset, p_tot.device, p_tot.dtype)
    # v0.0.19p: Physical gravity-power speed headroom strictly for >1.0 m/s downhill stairs & >1.2 m/s slopes (0% change at normal <=1.0 m/s or flat!)
    cmd_reg_abs = torch.zeros_like(p_tot)
    cmd_mgr_rg = getattr(env, "command_manager", None)
    if cmd_mgr_rg is not None and callable(getattr(cmd_mgr_rg, "get_command", None)):
        try:
            cmd_rg = cmd_mgr_rg.get_command(command_name)
            if cmd_rg is not None and cmd_rg.shape[1] >= 1:
                cmd_reg_abs = cmd_rg[:, 0].abs().to(device=p_tot.device, dtype=p_tot.dtype)
        except Exception:
            pass
    sd_fast_w = (cmd_reg_abs - 0.85).clamp(0.0, 2.15)
    slp_fast_w = (cmd_reg_abs - 1.2).clamp(0.0, 1.8)
    load_mul = sd_load if sd_load is not None else 1.0
    if on_sd is not None and (
        float(stairs_down_total_threshold_w) != float(total_threshold_w)
        or float(stairs_down_joint_threshold_w) != float(joint_threshold_w)
        or sd_load is not None
        or bool((sd_fast_w > 0.0).any())
    ):
        sd_tot_th = (float(stairs_down_total_threshold_w) + 260.0 * sd_fast_w) * load_mul
        sd_jnt_th = (float(stairs_down_joint_threshold_w) + 95.0 * sd_fast_w) * load_mul
        eff_tot_th = torch.where(on_sd, sd_tot_th, torch.full_like(p_tot, float(total_threshold_w)))
        eff_jnt_th = torch.where(on_sd, sd_jnt_th, torch.full_like(p_tot, float(joint_threshold_w))).unsqueeze(1)
    else:
        eff_tot_th = torch.full_like(p_tot, float(total_threshold_w))
        eff_jnt_th = torch.full_like(p_reg, float(joint_threshold_w))
    sd_ovp_base = float(ovp_bus_threshold_w if stairs_down_ovp_threshold_w is None else stairs_down_ovp_threshold_w)
    if on_sd is not None:
        sd_ovp_th = (sd_ovp_base + 380.0 * sd_fast_w) * load_mul
        eff_ovp_th = torch.where(on_sd, sd_ovp_th, torch.full_like(p_tot, float(ovp_bus_threshold_w)))
    else:
        eff_ovp_th = torch.full_like(p_tot, float(ovp_bus_threshold_w))

    if (
        (slope_total_threshold_w is not None or slope_joint_threshold_w is not None or slope_ovp_threshold_w is not None)
        and hasattr(env, "num_envs")
        and hasattr(env, "device")
    ):
        on_slp_reg = _terrain_type_mask(env, SLOPE_TERRAINS) & (~_locally_flat_ground_mask(env))
        load_m = sd_load if sd_load is not None else 1.0
        if slope_total_threshold_w is not None:
            slp_tot = (float(slope_total_threshold_w) + 200.0 * slp_fast_w) * load_m
            eff_tot_th = torch.where(on_slp_reg, torch.maximum(eff_tot_th, torch.as_tensor(slp_tot, device=p_tot.device, dtype=p_tot.dtype)), eff_tot_th)
        if slope_joint_threshold_w is not None:
            slp_jnt = (float(slope_joint_threshold_w) + 70.0 * slp_fast_w) * load_m
            slp_jnt_t = torch.as_tensor(slp_jnt, device=p_tot.device, dtype=p_tot.dtype)
            if slp_jnt_t.ndim == 1:
                slp_jnt_t = slp_jnt_t.unsqueeze(1)
            eff_jnt_th = torch.where(on_slp_reg.unsqueeze(1), torch.maximum(eff_jnt_th, slp_jnt_t), eff_jnt_th)
        if slope_ovp_threshold_w is not None:
            slp_ovp = (float(slope_ovp_threshold_w) + 320.0 * slp_fast_w) * load_m
            eff_ovp_th = torch.where(on_slp_reg, torch.maximum(eff_ovp_th, torch.as_tensor(slp_ovp, device=p_tot.device, dtype=p_tot.dtype)), eff_ovp_th)

    exempt_any_r, _, exempt_land = _airborne_landing_exempt_mask(env, command_name)
    eff_tot_sc = torch.full_like(p_tot, max(float(total_scale_w), 1.0))
    eff_jnt_sc = torch.full_like(p_reg, max(float(joint_scale_w), 1.0))
    eff_ovp_sc = torch.full_like(p_tot, max(float(ovp_bus_scale_w), 1.0))
    eff_ovp_w = torch.full_like(p_tot, float(ovp_bus_weight))
    if (
        (
            flat_total_threshold_w is not None
            or flat_joint_threshold_w is not None
            or flat_ovp_threshold_w is not None
        )
        and hasattr(env, 'num_envs')
        and hasattr(env, 'device')
    ):
        on_flat_reg = _locally_flat_ground_mask(env)
        if on_sd is not None:
            on_flat_reg = on_flat_reg & (~on_sd)
        if exempt_any_r is not None:
            on_flat_reg = on_flat_reg & (~exempt_any_r)
        if flat_total_threshold_w is not None:
            eff_tot_th = torch.where(on_flat_reg, torch.full_like(eff_tot_th, float(flat_total_threshold_w)), eff_tot_th)
        if flat_total_scale_w is not None:
            eff_tot_sc = torch.where(on_flat_reg, torch.full_like(eff_tot_sc, max(float(flat_total_scale_w), 1.0)), eff_tot_sc)
        if flat_joint_threshold_w is not None:
            eff_jnt_th = torch.where(on_flat_reg.unsqueeze(1), torch.full_like(eff_jnt_th, float(flat_joint_threshold_w)), eff_jnt_th)
        if flat_joint_scale_w is not None:
            eff_jnt_sc = torch.where(on_flat_reg.unsqueeze(1), torch.full_like(eff_jnt_sc, max(float(flat_joint_scale_w), 1.0)), eff_jnt_sc)
        if flat_ovp_threshold_w is not None:
            eff_ovp_th = torch.where(on_flat_reg, torch.full_like(eff_ovp_th, float(flat_ovp_threshold_w)), eff_ovp_th)
        if flat_ovp_scale_w is not None:
            eff_ovp_sc = torch.where(on_flat_reg, torch.full_like(eff_ovp_sc, max(float(flat_ovp_scale_w), 1.0)), eff_ovp_sc)
        if flat_ovp_weight is not None:
            eff_ovp_w = torch.where(on_flat_reg, torch.full_like(eff_ovp_w, float(flat_ovp_weight)), eff_ovp_w)
    if exempt_land is not None:
        eff_tot_th = torch.where(exempt_land, torch.maximum(eff_tot_th, torch.full_like(eff_tot_th, float(RAMP_LANDING_REGEN_BUS_THRESH_W))), eff_tot_th)
        eff_jnt_th = torch.where(exempt_land.unsqueeze(1), torch.maximum(eff_jnt_th, torch.full_like(eff_jnt_th, float(RAMP_LANDING_REGEN_JOINT_THRESH_W))), eff_jnt_th)
        eff_ovp_th = torch.where(exempt_land, torch.maximum(eff_ovp_th, torch.full_like(eff_ovp_th, float(RAMP_LANDING_REGEN_OVP_THRESH_W))), eff_ovp_th)

    # v0.0.19l: Merge exact 200 Hz substep peak wheel regen strictly on local flat (closes substep-0 E-stop blind spot!)
    substep_pw = getattr(env, '_thunder_wheel_substep_peak_regen', None)
    if (
        substep_pw is not None
        and 'on_flat_reg' in locals()
        and substep_pw.shape[0] == p_reg.shape[0]
        and p_reg.shape[1] >= substep_pw.shape[1]
    ):
        ep_len_r = getattr(env, 'episode_length_buf', None)
        ep_ok_r = (ep_len_r >= 2) if ep_len_r is not None else torch.ones_like(on_flat_reg)
        use_sub = on_flat_reg & ep_ok_r
        if bool(use_sub.any()):
            jnames_r = getattr(asset, 'joint_names', None)
            ids_r = tuple(asset_cfg.joint_ids)
            if jnames_r is not None:
                w_local = [k for k, ji in enumerate(ids_r) if jnames_r[ji].endswith('_foot_joint')]
            else:
                w_local = list(range(p_reg.shape[1] - substep_pw.shape[1], p_reg.shape[1]))
            if len(w_local) == substep_pw.shape[1]:
                p_reg = p_reg.clone()
                pw_cur = p_reg[:, w_local]
                pw_max = torch.maximum(pw_cur, substep_pw.to(device=p_reg.device, dtype=p_reg.dtype))
                p_reg[:, w_local] = torch.where(use_sub.unsqueeze(1), pw_max, pw_cur)
                p_tot = p_reg.sum(dim=1)

    x_tot = (p_tot - eff_tot_th).clamp_min(0.0) / eff_tot_sc
    x_jnt = (p_reg - eff_jnt_th).clamp_min(0.0) / eff_jnt_sc
    k = float(linear_knee)
    if k > 0.0:
        tot_excess = torch.where(x_tot <= k, x_tot.square(), 2.0 * k * x_tot - k * k)
        jnt_excess = torch.where(x_jnt <= k, x_jnt.square(), 2.0 * k * x_jnt - k * k).sum(dim=1)
    else:
        tot_excess = x_tot.square()
        jnt_excess = x_jnt.square().sum(dim=1)
    raw = tot_excess + jnt_excess
    if (float(ovp_bus_weight) > 0.0 and float(ovp_bus_threshold_w) > 0.0) or (
        flat_ovp_weight is not None and float(flat_ovp_weight) > 0.0 and flat_ovp_threshold_w is not None
    ):
        # Soft 48V OVP bus-power ceiling (C1 quadratic-to-linear): 240 W on local flat (v0.0.19k), 480/680/780 W elsewhere.
        x_ovp = (p_tot - eff_ovp_th).clamp_min(0.0) / eff_ovp_sc
        ovp_exc = torch.where(x_ovp <= k, x_ovp.square(), 2.0 * k * x_ovp - k * k) if k > 0.0 else x_ovp.square()
        raw = raw + eff_ovp_w * ovp_exc
    if exempt_land is not None:
        raw = torch.where(exempt_land, raw * float(RAMP_LANDING_REGEN_SCALE), raw)
    if float(stairs_down_transient_scale) != 1.0 or stairs_down_terrain_scale is not None:
        on_tr = None
        cmd_manager = getattr(env, "command_manager", None)
        if cmd_manager is not None:
            try:
                cmd_term = cmd_manager.get_term(command_name)
            except Exception:
                cmd_term = None
            timer = getattr(cmd_term, "transient_timer", None)
            if timer is not None:
                on_tr = timer > 0.0
        boost_mask = on_sd if on_tr is None else (on_tr if on_sd is None else (on_sd | on_tr))
        if boost_mask is not None:
            sd_sc = float(stairs_down_transient_scale if stairs_down_terrain_scale is None else stairs_down_terrain_scale)
            if on_sd is not None and on_tr is not None:
                eff_scale = torch.where(on_sd & (~on_tr), torch.full_like(raw, sd_sc), torch.full_like(raw, float(stairs_down_transient_scale)))
            elif on_sd is not None:
                eff_scale = torch.full_like(raw, sd_sc)
            else:
                eff_scale = torch.full_like(raw, float(stairs_down_transient_scale))
            if on_sd is not None and getattr(data, "projected_gravity_b", None) is not None:
                # Release extra transient regen boost during extreme downhill nose-dive (>emergency_pitch_deg)
                # so emergency shove recovery keeps full base barrier without paralyzing anti-flip catch.
                g = tensor(data.projected_gravity_b)
                down = (-g[:, 2]).clamp_min(1.0e-6)
                pitch = torch.atan2(g[:, 0].abs(), torch.hypot(g[:, 1], down))
                p_lo = math.radians(float(emergency_pitch_deg))
                p_span = math.radians(14.0)
                emerg_gate = (1.0 - (pitch - p_lo).clamp_min(0.0) / p_span).clamp(0.0, 1.0)
                sd_scale = 1.0 + (float(stairs_down_transient_scale) - 1.0) * emerg_gate
                eff_scale = torch.where(on_sd, sd_scale, eff_scale)
            raw = torch.where(boost_mask, raw * eff_scale, raw)
    if float(stair_turn_scale) != 1.0 and hasattr(env, "num_envs") and hasattr(env, "device"):
        cmd_manager = getattr(env, "command_manager", None)
        get_cmd = getattr(cmd_manager, "get_command", None) if cmd_manager is not None else None
        if callable(get_cmd):
            try:
                cmd_rg = get_cmd(command_name)
            except Exception:
                cmd_rg = None
            if cmd_rg is not None and cmd_rg.shape[1] >= 3:
                on_stairs = _terrain_type_mask(env, STAIRS_UP_TERRAINS + STAIRS_DOWN_TERRAINS)
                on_stair_turn = on_stairs & ((cmd_rg[:, 2].abs() >= 0.25) | (cmd_rg[:, 1].abs() >= 0.20))
                raw = torch.where(on_stair_turn, raw * float(stair_turn_scale), raw)
    # v0.0.19l: Emergency push/snag release strictly off-flat (C8_01 220N lateral roll, C8_02/C8_04 pitch/backward snag)
    if hasattr(env, 'num_envs') and hasattr(env, 'device') and getattr(data, 'projected_gravity_b', None) is not None:
        g_em = tensor(data.projected_gravity_b)
        dn_em = (-g_em[:, 2]).clamp_min(1.0e-6)
        roll_em = torch.atan2(g_em[:, 1].abs(), dn_em)
        pitch_em = torch.atan2(g_em[:, 0].abs(), torch.hypot(g_em[:, 1], dn_em))
        roll_rel = ((roll_em - math.radians(16.0)) / math.radians(10.0)).clamp(0.0, 1.0)
        pitch_rel = ((pitch_em - math.radians(38.0)) / math.radians(12.0)).clamp(0.0, 1.0)
        snag_rel = torch.zeros_like(roll_rel)
        cm_em = getattr(env, 'command_manager', None)
        if cm_em is not None and getattr(data, 'root_lin_vel_b', None) is not None:
            try:
                c_em = cm_em.get_command(command_name)
                vx_em = tensor(data.root_lin_vel_b)[:, 0]
                snag_rel = torch.where((c_em[:, 0] > 0.20) & (vx_em < -0.20), (-vx_em - 0.20).clamp(0.0, 0.5) / 0.5, snag_rel)
            except Exception:
                pass
        em_level = torch.maximum(torch.maximum(roll_rel, pitch_rel), snag_rel)
        off_flat_em = ~_locally_flat_ground_mask(env)
        em_scale = torch.where(off_flat_em, 1.0 - 0.80 * em_level, torch.ones_like(em_level))
        raw = raw * em_scale
    return raw.clamp(max=float(max_penalty))


def stair_stall_penalty_l2(
    env,
    command_name: str = "base_velocity",
    min_cmd_mps: float = STAIR_STALL_MIN_CMD_MPS,
    target_progress_ratio: float = STAIR_STALL_TARGET_PROGRESS_RATIO,
    max_deficit: float = STAIR_STALL_RETREAT_MAX_DEFICIT,
    stair_terrains: tuple[str, ...] = STAIRS_UP_TERRAINS + STAIRS_DOWN_TERRAINS,
    stairs_up_scale: float = 1.0,
    stairs_down_scale: float = 1.0,
    scree_scale: float = 0.0,
    slope_up_scale: float = 0.0,
    boulder_log_scale: float = 0.0,
    ramp_drop_scale: float = 0.0,
    slope_target_progress_ratio: float = STAIR_STALL_SLOPE_PROGRESS_RATIO,
    grace_steps: int = 20,
    transient_grace_s: float = 0.40,
    lateral_min_vy_mps: float = STAIR_STALL_LATERAL_MIN_VY_MPS,
    lateral_target_ratio: float = STAIR_STALL_LATERAL_TARGET_RATIO,
    lateral_scale: float = 0.0,
) -> torch.Tensor:
    """Penalize freezing or retreating on stairs (and optionally steep uphill scree/slopes) when commanded to traverse.

    Returns zero on non-target terrains, zero during standing/e-stop (``||cmd_xy|| <= min_cmd_mps``),
    zero during post-reset or post-reversal turnaround grace windows, and zero whenever progress
    along ``cmd_xy`` meets ``target_progress_ratio * ||cmd_xy||``. Closes the v0.0.12b stairs_down
    cliff-refusal exploit, trains 0.12-0.25 m/s slow creep without stalls, and eliminates 0.2 m/s
    heavy-cargo crawling on 28-deg wet scree slopes.
    """
    cmd_xy = env.command_manager.get_command(command_name)[:, :2]
    cmd_speed = torch.linalg.vector_norm(cmd_xy, dim=1)
    active = cmd_speed > float(min_cmd_mps)
    cmd_dir = torch.where(
        active.unsqueeze(1),
        cmd_xy / cmd_speed.clamp_min(1.0e-6).unsqueeze(1),
        torch.zeros_like(cmd_xy),
    )
    data = env.scene["robot"].data
    vel_xy = tensor(data.root_lin_vel_b)[:, :2]
    progress = torch.sum(vel_xy * cmd_dir, dim=1)
    on_up = _terrain_type_mask(env, STAIRS_UP_TERRAINS)
    on_dn = _terrain_type_mask(env, STAIRS_DOWN_TERRAINS)
    tgt_cap = torch.where(
        on_dn,
        torch.full_like(cmd_speed, float(STAIR_STALL_DOWN_MAX_TARGET_MPS)),
        torch.full_like(cmd_speed, float(STAIR_STALL_MAX_TARGET_MPS)),
    )
    min_target = torch.minimum((float(target_progress_ratio) * cmd_speed).clamp_min(0.05), tgt_cap)
    up_surge_recoil = on_up & (cmd_xy[:, 0].abs() > 0.80) & (progress < -0.05)
    eff_max_def = torch.where(
        up_surge_recoil,
        torch.full_like(progress, max(float(max_deficit), float(STAIR_STALL_UP_REVERSE_MAX_DEFICIT))),
        torch.full_like(progress, float(max_deficit)),
    )
    deficit = torch.minimum(((min_target - progress) / min_target).clamp_min(0.0), eff_max_def)
    cost = deficit.square()
    upright = None
    if getattr(data, "projected_gravity_b", None) is not None:
        upright = (-tensor(data.projected_gravity_b)[:, 2]).clamp(0.0, 0.7) / 0.7
        cost = cost * upright
    ep_len = getattr(env, "episode_length_buf", None)
    if ep_len is not None and int(grace_steps) > 0:
        active = active & (ep_len >= int(grace_steps))
    if float(transient_grace_s) > 0.0:
        try:
            cmd_term = env.command_manager.get_term(command_name)
        except Exception:
            cmd_term = None
        timer = getattr(cmd_term, "transient_timer", None)
        if timer is not None:
            active = active & (timer <= (1.5 - float(transient_grace_s) + 1.0e-5))
    on_stairs = _terrain_type_mask(env, stair_terrains)
    if float(stairs_up_scale) != 1.0:
        cost = torch.where(on_up, cost * float(stairs_up_scale), cost)
    if float(stairs_down_scale) != 1.0:
        cost = torch.where(on_dn, cost * float(stairs_down_scale), cost)
    if float(lateral_scale) > 0.0 and cmd_xy.shape[1] >= 2:
        vy_abs = cmd_xy[:, 1].abs()
        lat_active = on_stairs & active & (vy_abs >= float(lateral_min_vy_mps))
        if bool(lat_active.any()):
            vy_prog = vel_xy[:, 1] * torch.sign(cmd_xy[:, 1])
            vy_tgt = (float(lateral_target_ratio) * vy_abs).clamp_min(0.05)
            vy_def = ((vy_tgt - vy_prog) / vy_tgt).clamp(0.0, float(max_deficit))
            vy_cost = float(lateral_scale) * vy_def.square()
            if upright is not None:
                vy_cost = vy_cost * upright
            cost = torch.where(lat_active, cost + vy_cost, cost)
    out = torch.where(on_stairs & active, cost, 0.0)
    if float(scree_scale) > 0.0 or float(slope_up_scale) > 0.0 or float(boulder_log_scale) > 0.0 or float(ramp_drop_scale) > 0.0:
        slp_target = (float(slope_target_progress_ratio) * cmd_speed).clamp(0.05, float(SLOPE_STALL_MAX_TARGET_MPS))
        slp_def = ((slp_target - progress) / slp_target).clamp(0.0, float(max_deficit))
        slp_cost = slp_def.square()
        if upright is not None:
            slp_cost = slp_cost * upright
        uphill_cmd = active & (~on_stairs) & (cmd_xy[:, 0] > float(min_cmd_mps))
        if float(scree_scale) > 0.0:
            on_sc = _terrain_type_mask(env, SCREE_SLOPE_TERRAINS) & uphill_cmd
            out = torch.where(on_sc, float(scree_scale) * slp_cost, out)
        if float(slope_up_scale) > 0.0:
            on_su_slp = _terrain_type_mask(env, ("hf_pyramid_slope_inv",)) & uphill_cmd
            out = torch.where(on_su_slp, float(slope_up_scale) * slp_cost, out)
        if float(boulder_log_scale) > 0.0:
            on_bl_st = _terrain_type_mask(env, ("mountain_boulder_log",)) & uphill_cmd
            out = torch.where(on_bl_st, float(boulder_log_scale) * slp_cost, out)
        if float(ramp_drop_scale) > 0.0:
            on_rd_st = _terrain_type_mask(env, ("ramp_jump_drop", "single_curb_step", "mountain_platform_gap")) & active & (~on_stairs)
            out = torch.where(on_rd_st, float(ramp_drop_scale) * slp_cost, out)
    return out


def stair_standstill_hold_l2(
    env,
    asset_cfg,
    sensor_cfg,
    command_name: str = "base_velocity",
    force_threshold: float = 10.0,
    max_cmd_norm: float = 0.05,
    vel_scale_mps: float = STAIR_STANDSTILL_VEL_SCALE_MPS,
    slope_vel_scale_mps: float = SLOPE_STANDSTILL_VEL_SCALE_MPS,
    air_wheel_weight: float = STAIR_STANDSTILL_AIR_WHEEL_WEIGHT,
    leg_vel_weight: float = STAIR_STANDSTILL_LEG_VEL_WEIGHT,
    grace_steps: int = 20,
    transient_grace_s: float = STAIR_STANDSTILL_GRACE_S,
    max_penalty: float = STAIR_STANDSTILL_MAX_PENALTY,
    stair_terrains: tuple[str, ...] = STAIRS_UP_TERRAINS + STAIRS_DOWN_TERRAINS + STEEP_SLOPE_TERRAINS + CROSSFALL_TERRAINS,
) -> torch.Tensor:
    """Stop continuous uphill creep and 2 s single-wheel hovering after mid-stair e-stops.

    Strictly active on stairs when commanded to standstill (``||cmd|| < max_cmd_norm``) after a
    ``transient_grace_s`` (0.45 s) braking & stabilizing-step window. Completely zero during all
    moving climbs, descents, slow 0.15 m/s creep, spot-yaw turns, and flat/slope terrains.
    """
    cmd = env.command_manager.get_command(command_name)
    active = torch.linalg.vector_norm(cmd, dim=1) < float(max_cmd_norm)
    ep_len = getattr(env, "episode_length_buf", None)
    if ep_len is not None and int(grace_steps) > 0:
        active = active & (ep_len >= int(grace_steps))
    if float(transient_grace_s) > 0.0:
        try:
            cmd_term = env.command_manager.get_term(command_name)
        except Exception:
            cmd_term = None
        timer = getattr(cmd_term, "transient_timer", None)
        if timer is not None:
            active = active & (timer <= (1.5 - float(transient_grace_s) + 1.0e-5))

    data = env.scene[asset_cfg.name].data
    vel_xy_sq = tensor(data.root_lin_vel_b)[:, :2].square().sum(dim=1)
    creep_stair = vel_xy_sq / (max(float(vel_scale_mps), 0.02) ** 2)
    # v0.0.19m: 4x sharper C-inf pseudo-Huber micro-creep lock strictly on slopes/crossfall
    # (kills both +2.7 cm/s uphill overshoot on 15 deg 0kg AND downhill slip on 22 deg / +20kg!)
    on_slope_hold = _terrain_type_mask(env, STEEP_SLOPE_TERRAINS + CROSSFALL_TERRAINS)
    v_eps_s = 0.004
    v_hub_s = (torch.sqrt(vel_xy_sq + v_eps_s * v_eps_s) - v_eps_s) / max(float(slope_vel_scale_mps), 0.01)
    creep_slope = 0.70 * v_hub_s + vel_xy_sq / (max(float(slope_vel_scale_mps), 0.01) ** 2)
    creep_cost = torch.where(on_slope_hold, creep_slope, creep_stair)

    sensor_data = env.scene.sensors[sensor_cfg.name].data
    raw_forces = getattr(sensor_data, "net_normal_forces_w", None)
    if raw_forces is None:
        raw_forces = sensor_data.net_forces_w
    forces = tensor(raw_forces)[:, sensor_cfg.body_ids, :].norm(dim=-1)
    air_cnt = (forces < float(force_threshold)).float().sum(dim=1)
    air_cost = float(air_wheel_weight) * air_cnt

    leg_dq_sq = tensor(data.joint_vel)[:, asset_cfg.joint_ids].square().sum(dim=1)
    dq_cost = float(leg_vel_weight) * leg_dq_sq

    eff_cap = torch.where(on_slope_hold, torch.full_like(creep_cost, max(float(max_penalty), 10.0)), torch.full_like(creep_cost, float(max_penalty)))
    cost = torch.minimum(creep_cost + air_cost + dq_cost, eff_cap)
    if getattr(data, "projected_gravity_b", None) is not None:
        cost = cost * (-tensor(data.projected_gravity_b)[:, 2]).clamp(0.0, 0.7) / 0.7
    on_stairs = _terrain_type_mask(env, stair_terrains)
    return torch.where(on_stairs & active, cost, 0.0)


def stair_misstep_guard_l2(
    env,
    sensor_cfg,
    command_name: str = "base_velocity",
    force_threshold: float = 10.0,
    min_cmd_norm: float = 0.05,
    max_air_time_s: float = STAIR_MISSTEP_MAX_AIR_TIME_S,
    air_time_scale_s: float = STAIR_MISSTEP_AIR_TIME_SCALE_S,
    front_pair_penalty: float = STAIR_MISSTEP_FRONT_PAIR_PENALTY,
    down_pair_penalty: float = STAIR_MISSTEP_DOWN_PAIR_PENALTY,
    emergency_pitch_deg: float = STAIRS_DOWN_EMERGENCY_PITCH_DEG,
    max_penalty: float = STAIR_MISSTEP_MAX_PENALTY,
) -> torch.Tensor:
    """Eliminate mid-air wheel dangling ('踩空悬脚'), >=3-wheel jumps, 0011 uphill nose-dives, and 1100/0011 downhill bunny-hops.

    Strictly zero on flat/slopes/boxes, zero at standstill (guarded by ``stair_standstill_hold_l2``),
    and zero during clean 1-wheel walk stepping (1110/1101/0111/1011) or 2-wheel diagonal trot (1001/0110)
    within ``max_air_time_s``.
    """
    cmd = env.command_manager.get_command(command_name)
    moving_or_turning = torch.linalg.vector_norm(cmd, dim=1) >= float(min_cmd_norm)
    on_stairs_up = _terrain_type_mask(env, STAIRS_UP_TERRAINS)
    on_stairs_down = _terrain_type_mask(env, STAIRS_DOWN_TERRAINS)
    on_stairs = on_stairs_up | on_stairs_down

    sensor_data = env.scene.sensors[sensor_cfg.name].data
    raw_forces = getattr(sensor_data, "net_normal_forces_w", None)
    if raw_forces is None:
        raw_forces = sensor_data.net_forces_w
    forces = tensor(raw_forces)[:, sensor_cfg.body_ids, :].norm(dim=-1)
    grounded = forces >= float(force_threshold)
    n_air = (~grounded).float().sum(dim=1)
    air3_cost = (n_air - 2.0).clamp_min(0.0).square()

    # Canonical WHEEL_CONTACTS order [0:FR, 1:FL, 2:RR, 3:RL]: block simultaneous FR+FL airborne nose-dive on
    # stairs_up climbs/moving turns (exempt pure spot-yaw pivots where both front wheels briefly swing over a riser).
    is_pure_yaw = _pure_yaw_cmd_mask(env, command_name)
    going_back_mg = cmd[:, 0] < -0.05
    lead_pair_air = torch.where(
        going_back_mg,
        (~grounded[:, 2]) & (~grounded[:, 3]),
        (~grounded[:, 0]) & (~grounded[:, 1]),
    )
    front_pair_air = on_stairs_up & (~is_pure_yaw) & lead_pair_air
    front_pair_cost = torch.where(front_pair_air, float(front_pair_penalty), 0.0)

    # Anti-bunny-hop guard on straight stairs_down: penalize BOTH rear (1100) OR BOTH front (0011) wheels
    # jumping airborne together, while keeping 3-wheel stepping & diagonal trot (1001/0110) 100% penalty-free.
    down_pair_cost = torch.zeros_like(air3_cost)
    if float(down_pair_penalty) > 0.0:
        on_local_flat = _locally_flat_ground_mask(env)
        turning = (cmd[:, 2].abs() >= 0.25) if cmd.shape[1] >= 3 else torch.zeros_like(on_stairs_down)
        straight_dn_steps = on_stairs_down & (~on_local_flat) & (~is_pure_yaw) & (~turning)
        rear_pair_air_dn = (~grounded[:, 2]) & (~grounded[:, 3])
        front_pair_air_dn = (~grounded[:, 0]) & (~grounded[:, 1])
        down_pair_cost = torch.where(
            straight_dn_steps & (rear_pair_air_dn | front_pair_air_dn),
            float(down_pair_penalty),
            0.0,
        )

    hover_cost = torch.zeros_like(air3_cost)
    raw_air_time = getattr(sensor_data, "current_air_time", None)
    if raw_air_time is not None and float(max_air_time_s) > 0.0:
        cur_air = tensor(raw_air_time)[:, sensor_cfg.body_ids]
        air_exc = (cur_air - float(max_air_time_s)).clamp_min(0.0) / max(float(air_time_scale_s), 0.02)
        hover_cost = torch.where(~grounded, air_exc.square(), 0.0).sum(dim=1)

    robot = env.scene.get("robot") if isinstance(env.scene, dict) else getattr(env.scene, "robot", None)
    if robot is None:
        try:
            robot = env.scene["robot"]
        except Exception:
            robot = None
    data = getattr(robot, "data", None)
    if data is not None and getattr(data, "projected_gravity_b", None) is not None and float(emergency_pitch_deg) > 0.0:
        g_e = tensor(data.projected_gravity_b)
        down_e = (-g_e[:, 2]).clamp_min(1.0e-6)
        pitch_e = torch.atan2(g_e[:, 0].abs(), torch.hypot(g_e[:, 1], down_e))
        emerg_gate = (
            1.0 - (pitch_e - math.radians(float(emergency_pitch_deg))).clamp_min(0.0) / math.radians(14.0)
        ).clamp(0.0, 1.0)
        down_pair_cost = down_pair_cost * emerg_gate

    cost = (air3_cost + front_pair_cost + down_pair_cost + hover_cost).clamp(max=float(max_penalty))
    if data is not None and getattr(data, "projected_gravity_b", None) is not None:
        cost = cost * (-tensor(data.projected_gravity_b)[:, 2]).clamp(0.0, 0.7) / 0.7
    return torch.where(on_stairs & moving_or_turning, cost, 0.0)


class StairsDownAlternatingStep(ManagerTermBase):
    """Positive alternating single-leg stepping cadence on straight stairs_down.

    Eliminates 1100 double-rear synchronous bunny-hopping AND closes the 20 ms same-tread micro-stagger
    and 5 deg sideways roll-cheat observed in v0.0.14w:
      - Credits clean solo alternating touchdowns (RR -> RL -> RR) where the opposite wheel on the axle
        remains solidly grounded and air time lies in [min_air_s, max_air_s];
      - When ``asset_cfg`` (wheel bodies) is supplied, requires real vertical 2-tread separation
        ``|z_R - z_L|`` (``min_dz_m -> target_dz_m``, default 4 -> 12 cm) during the solo swing, giving
        0.0 credit to 20 ms same-tread edge roll-offs;
      - Gates total reward by chassis level roll (full <= ``max_roll_deg`` = 3.0 deg, decaying to 0 at 6.0 deg);
      - Applies a pair-air cooldown after 1100/0011 pair hops and tracks L/R EMA against same-side limping.
    """

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        n = int(env.num_envs)
        dev = env.device
        self.last_rear_side = torch.zeros(n, device=dev, dtype=torch.int8)
        self.last_front_side = torch.zeros(n, device=dev, dtype=torch.int8)
        self.rear_alt_ema = torch.full((n,), 0.5, device=dev, dtype=torch.float32)
        self.rear_pair_air_cd = torch.zeros(n, device=dev, dtype=torch.int32)
        self.front_pair_air_cd = torch.zeros(n, device=dev, dtype=torch.int32)
        self.rear_peak_dz = torch.zeros(n, device=dev, dtype=torch.float32)
        self.front_peak_dz = torch.zeros(n, device=dev, dtype=torch.float32)

    def reset(self, env_ids=None):
        ids = env_indices(env_ids, self.last_rear_side.shape[0], self.last_rear_side.device)
        self.last_rear_side[ids] = 0
        self.last_front_side[ids] = 0
        self.rear_alt_ema[ids] = 0.5
        self.rear_pair_air_cd[ids] = 0
        self.front_pair_air_cd[ids] = 0
        self.rear_peak_dz[ids] = 0.0
        self.front_peak_dz[ids] = 0.0

    def __call__(
        self,
        env,
        sensor_cfg,
        asset_cfg=None,
        command_name: str = "base_velocity",
        force_threshold: float = 10.0,
        min_cmd_mps: float = 0.10,
        max_wz_rad_s: float = 0.25,
        min_air_s: float = STAIRS_DOWN_ALT_MIN_AIR_S,
        max_air_s: float = STAIRS_DOWN_ALT_MAX_AIR_S,
        pair_air_cooldown_steps: int = STAIRS_DOWN_ALT_PAIR_AIR_COOLDOWN_STEPS,
        min_dz_m: float = STAIRS_DOWN_ALT_MIN_DZ_M,
        target_dz_m: float = STAIRS_DOWN_ALT_TARGET_DZ_M,
        max_roll_deg: float = STAIRS_DOWN_ALT_MAX_ROLL_DEG,
    ) -> torch.Tensor:
        ep_len = getattr(env, "episode_length_buf", None)
        if ep_len is not None:
            just_reset = ep_len <= 1
            if bool(just_reset.any()):
                self.last_rear_side = torch.where(just_reset, torch.zeros_like(self.last_rear_side), self.last_rear_side)
                self.last_front_side = torch.where(just_reset, torch.zeros_like(self.last_front_side), self.last_front_side)
                self.rear_alt_ema = torch.where(just_reset, torch.full_like(self.rear_alt_ema, 0.5), self.rear_alt_ema)
                self.rear_pair_air_cd = torch.where(just_reset, torch.zeros_like(self.rear_pair_air_cd), self.rear_pair_air_cd)
                self.front_pair_air_cd = torch.where(just_reset, torch.zeros_like(self.front_pair_air_cd), self.front_pair_air_cd)
                self.rear_peak_dz = torch.where(just_reset, torch.zeros_like(self.rear_peak_dz), self.rear_peak_dz)
                self.front_peak_dz = torch.where(just_reset, torch.zeros_like(self.front_peak_dz), self.front_peak_dz)

        cmd = env.command_manager.get_command(command_name)
        cmd_xy = cmd[:, :2]
        cmd_speed = torch.linalg.vector_norm(cmd_xy, dim=1)
        turning = (cmd[:, 2].abs() >= float(max_wz_rad_s)) if cmd.shape[1] >= 3 else torch.zeros(cmd.shape[0], device=cmd.device, dtype=torch.bool)
        moving_straight = (cmd_speed > float(min_cmd_mps)) & (~turning)
        on_local_flat = _locally_flat_ground_mask(env)
        on_sd_steps = _terrain_type_mask(env, STAIRS_DOWN_TERRAINS) & (~on_local_flat)
        active = on_sd_steps & moving_straight

        robot = env.scene["robot"] if isinstance(env.scene, dict) else env.scene["robot"]
        rdata = robot.data
        vel_xy = tensor(rdata.root_lin_vel_b)[:, :2]
        cmd_dir = torch.where(
            moving_straight.unsqueeze(1),
            cmd_xy / cmd_speed.clamp_min(1.0e-6).unsqueeze(1),
            torch.zeros_like(cmd_xy),
        )
        v_prog = (vel_xy * cmd_dir).sum(dim=1)
        speed_frac = (v_prog / cmd_speed.clamp_min(0.15)).clamp(0.0, 1.0)

        sensor = env.scene.sensors[sensor_cfg.name]
        sdata = sensor.data
        raw_f = getattr(sdata, "net_normal_forces_w", None)
        if raw_f is None:
            raw_f = sdata.net_forces_w
        forces = tensor(raw_f)[:, sensor_cfg.body_ids, :].norm(dim=-1)
        grounded = forces >= float(force_threshold)
        first_contact = tensor(sensor.compute_first_contact(env.step_dt))[:, sensor_cfg.body_ids].bool()
        last_air = tensor(sdata.last_air_time)[:, sensor_cfg.body_ids]

        # Canonical WHEEL_CONTACTS order [0:FR, 1:FL, 2:RR, 3:RL].
        rear_pair_air = (~grounded[:, 2]) & (~grounded[:, 3])
        front_pair_air = (~grounded[:, 0]) & (~grounded[:, 1])
        cd_val = int(max(pair_air_cooldown_steps, 0))
        self.rear_pair_air_cd = torch.where(
            active & rear_pair_air,
            torch.full_like(self.rear_pair_air_cd, cd_val),
            torch.where(active, (self.rear_pair_air_cd - 1).clamp_min(0), torch.zeros_like(self.rear_pair_air_cd)),
        )
        self.front_pair_air_cd = torch.where(
            active & front_pair_air,
            torch.full_like(self.front_pair_air_cd, cd_val),
            torch.where(active, (self.front_pair_air_cd - 1).clamp_min(0), torch.zeros_like(self.front_pair_air_cd)),
        )
        rear_clean = active & (~rear_pair_air) & (self.rear_pair_air_cd == 0)
        front_clean = active & (~front_pair_air) & (self.front_pair_air_cd == 0)

        rear_xor_raw = rear_clean & (grounded[:, 2] ^ grounded[:, 3])
        front_xor_raw = front_clean & (grounded[:, 0] ^ grounded[:, 1])

        # Vertical 2-tread wheel separation gate: eliminates 20 ms same-tread edge roll-off loophole.
        pos_attr = None
        if asset_cfg is not None:
            pos_attr = getattr(rdata, "body_pos_w", None)
            if pos_attr is None:
                pos_attr = getattr(rdata, "body_link_pos_w", None)
        if pos_attr is not None and asset_cfg is not None:
            wheel_z = tensor(pos_attr)[:, asset_cfg.body_ids, 2]
            cur_rear_dz = (wheel_z[:, 2] - wheel_z[:, 3]).abs()
            cur_front_dz = (wheel_z[:, 0] - wheel_z[:, 1]).abs()
            eff_rear_dz = torch.maximum(self.rear_peak_dz, cur_rear_dz)
            eff_front_dz = torch.maximum(self.front_peak_dz, cur_front_dz)
            dz_span = max(float(target_dz_m) - float(min_dz_m), 1.0e-3)
            rear_dz_scale = ((eff_rear_dz - float(min_dz_m)) / dz_span).clamp(0.0, 1.0)
            front_dz_scale = ((eff_front_dz - float(min_dz_m)) / dz_span).clamp(0.0, 1.0)
            rear_xor_dz = ((cur_rear_dz - float(min_dz_m)) / dz_span).clamp(0.0, 1.0)
            front_xor_dz = ((cur_front_dz - float(min_dz_m)) / dz_span).clamp(0.0, 1.0)
            self.rear_peak_dz = torch.where(
                rear_xor_raw,
                eff_rear_dz,
                torch.zeros_like(self.rear_peak_dz),
            )
            self.front_peak_dz = torch.where(
                front_xor_raw,
                eff_front_dz,
                torch.zeros_like(self.front_peak_dz),
            )
        else:
            rear_dz_scale = torch.ones_like(speed_frac)
            front_dz_scale = torch.ones_like(speed_frac)
            rear_xor_dz = torch.ones_like(speed_frac)
            front_xor_dz = torch.ones_like(speed_frac)

        valid_air = (last_air >= float(min_air_s)) & (last_air <= float(max_air_s))
        rr_solo = rear_clean & first_contact[:, 2] & (~first_contact[:, 3]) & grounded[:, 3] & valid_air[:, 2]
        rl_solo = rear_clean & first_contact[:, 3] & (~first_contact[:, 2]) & grounded[:, 2] & valid_air[:, 3]
        rr_alt = rr_solo & (self.last_rear_side <= 0)
        rl_alt = rl_solo & (self.last_rear_side >= 0)

        self.last_rear_side = torch.where(
            ~active,
            torch.zeros_like(self.last_rear_side),
            torch.where(rr_solo, torch.ones_like(self.last_rear_side), torch.where(rl_solo, -torch.ones_like(self.last_rear_side), self.last_rear_side)),
        )
        self.rear_alt_ema = torch.where(
            ~active,
            0.90 * self.rear_alt_ema + 0.05,
            torch.where(rr_solo, 0.85 * self.rear_alt_ema + 0.15, torch.where(rl_solo, 0.85 * self.rear_alt_ema, self.rear_alt_ema)),
        )
        balance = (1.0 - 2.0 * (self.rear_alt_ema - 0.5).abs()).clamp(0.25, 1.0)

        fr_solo = front_clean & first_contact[:, 0] & (~first_contact[:, 1]) & grounded[:, 1] & valid_air[:, 0]
        fl_solo = front_clean & first_contact[:, 1] & (~first_contact[:, 0]) & grounded[:, 0] & valid_air[:, 1]
        fr_alt = fr_solo & (self.last_front_side <= 0)
        fl_alt = fl_solo & (self.last_front_side >= 0)
        self.last_front_side = torch.where(
            ~active,
            torch.zeros_like(self.last_front_side),
            torch.where(fr_solo, torch.ones_like(self.last_front_side), torch.where(fl_solo, -torch.ones_like(self.last_front_side), self.last_front_side)),
        )

        rear_xor = rear_xor_raw
        front_xor = front_xor_raw
        raw_cur_air = getattr(sdata, "current_air_time", None)
        if raw_cur_air is not None:
            cur_air = tensor(raw_cur_air)[:, sensor_cfg.body_ids]
            rear_air_ok = torch.where(~grounded[:, 2], cur_air[:, 2] <= float(max_air_s), cur_air[:, 3] <= float(max_air_s))
            front_air_ok = torch.where(~grounded[:, 0], cur_air[:, 0] <= float(max_air_s), cur_air[:, 1] <= float(max_air_s))
            rear_xor = rear_xor & rear_air_ok
            front_xor = front_xor & front_air_ok

        rear_score = (0.25 * rear_xor.float() * rear_xor_dz + 4.0 * (rr_alt | rl_alt).float() * rear_dz_scale) * balance
        front_score = 0.25 * front_xor.float() * front_xor_dz + 4.0 * (fr_alt | fl_alt).float() * front_dz_scale
        going_backward = cmd[:, 0] < -0.05
        bonus = torch.where(going_backward, front_score + 0.5 * rear_score, rear_score + 0.5 * front_score) * speed_frac

        grav_raw = getattr(rdata, "projected_gravity_b", None)
        if grav_raw is not None:
            g = tensor(grav_raw)
            bonus = bonus * (-g[:, 2]).clamp(0.0, 0.7) / 0.7
            if float(max_roll_deg) > 0.0:
                down = (-g[:, 2]).clamp_min(1.0e-6)
                roll_abs = torch.atan2(g[:, 1].abs(), torch.hypot(g[:, 0], down))
                r_lo = math.radians(float(max_roll_deg))
                roll_gate = (1.0 - (roll_abs - r_lo).clamp_min(0.0) / math.radians(3.0)).clamp(0.0, 1.0)
                bonus = bonus * roll_gate
        return torch.where(active, bonus, 0.0)


def yaw_stall_penalty_l2(
    env,
    command_name: str = "base_velocity",
    min_yaw_cmd: float = YAW_STALL_MIN_CMD_RAD_S,
    max_lin_cmd: float = YAW_STALL_MAX_LIN_CMD_MPS,
    target_progress_ratio: float = YAW_STALL_TARGET_PROGRESS_RATIO,
    flat_pure_scale: float = YAW_STALL_FLAT_PURE_SCALE,
    flat_pure_wheel_diff_weight: float = YAW_STALL_FLAT_PURE_WHEEL_DIFF_WEIGHT,
    flat_pure_wheel_diff_min: float = YAW_STALL_FLAT_PURE_WHEEL_DIFF_MIN_RAD_S,
    flat_pure_wheel_diff_gain: float = YAW_STALL_FLAT_PURE_WHEEL_DIFF_GAIN,
    flat_high_yaw_scale: float = YAW_STALL_FLAT_HIGH_YAW_SCALE,
    flat_high_yaw_min_cmd: float = 1.75,
    stair_scale: float = YAW_STALL_STAIR_SCALE,
    stair_target_progress_ratio: float = YAW_STALL_STAIR_PROGRESS_RATIO,
    stair_moving_scale: float = YAW_STALL_STAIR_MOVING_SCALE,
    flat_arc_scale: float = YAW_STALL_FLAT_ARC_SCALE,
    flat_arc_progress_ratio: float = YAW_STALL_FLAT_ARC_PROGRESS_RATIO,
    flat_arc_min_yaw: float = 0.20,
    flat_arc_max_deficit: float = YAW_STALL_FLAT_ARC_MAX_DEFICIT,
    flat_arc_wheel_diff_weight: float = 0.0,
    flat_arc_wheel_diff_gain: float = YAW_STALL_FLAT_ARC_WHEEL_DIFF_GAIN,
    wheel_axis_signs: tuple[float, ...] = URDF_WHEEL_AXIS_SIGNS,
    grace_steps: int = 10,
    transient_grace_s: float = 0.20,
) -> torch.Tensor:
    """Penalize freezing or wrong-sign twitching on pure yaw, moving stair turns, AND flat/slope moving arc turns.

    Uses full 1.0x weight on normal flat/slope pure yaw, ``flat_high_yaw_scale`` (1.5x) on flat high-rate
    pure yaw (``|cmd_wz| >= 1.75`` rad/s), ``flat_arc_scale`` (2.2x) on flat/slope moving arc turns
    (``|cmd_wz| >= 0.20``, ``||cmd_xy|| >= 0.25``, zero penalty once ``>= 68%`` tracking is reached),
    ``stair_scale`` (2.5x) on mid-stair pure spot yaw, and ``stair_moving_scale`` (1.5x) on moving stair turns.
    """
    cmd = env.command_manager.get_command(command_name)
    cmd_lin = torch.linalg.vector_norm(cmd[:, :2], dim=1)
    cmd_wz = cmd[:, 2]
    cmd_wz_abs = cmd_wz.abs()
    on_stairs = _terrain_type_mask(env, STAIRS_UP_TERRAINS + STAIRS_DOWN_TERRAINS)
    pure_active = (cmd_wz_abs > float(min_yaw_cmd)) & (cmd_lin < float(max_lin_cmd))
    moving_stair_active = (
        on_stairs & (cmd_wz_abs > float(min_yaw_cmd)) & (cmd_lin >= float(max_lin_cmd)) & (float(stair_moving_scale) > 0.0)
    )
    flat_arc_active = (
        (~on_stairs)
        & (cmd_wz_abs >= float(flat_arc_min_yaw))
        & (cmd_lin >= float(max_lin_cmd))
        & (float(flat_arc_scale) > 0.0)
    )
    active = pure_active | moving_stair_active | flat_arc_active

    eff_ratio = torch.where(
        on_stairs,
        torch.full_like(cmd_wz_abs, float(stair_target_progress_ratio)),
        torch.where(
            flat_arc_active,
            torch.full_like(cmd_wz_abs, float(flat_arc_progress_ratio)),
            torch.full_like(cmd_wz_abs, float(target_progress_ratio)),
        ),
    )
    data = env.scene["robot"].data
    act_wz = tensor(data.root_ang_vel_b)[:, 2]
    progress = act_wz * torch.sign(cmd_wz)
    min_target = (eff_ratio * cmd_wz_abs).clamp_min(0.08)
    raw_deficit = (min_target - progress) / min_target
    flat_pure_active = (~on_stairs) & pure_active
    def_cap = torch.where(
        flat_arc_active | flat_pure_active,
        torch.full_like(raw_deficit, max(1.0, float(flat_arc_max_deficit))),
        torch.ones_like(raw_deficit),
    )
    deficit = torch.minimum(raw_deficit.clamp_min(0.0), def_cap)
    cost = deficit.square()
    upright_g = None
    if getattr(data, "projected_gravity_b", None) is not None:
        upright_g = (-tensor(data.projected_gravity_b)[:, 2]).clamp(0.0, 0.7) / 0.7
        cost = cost * upright_g

    # Zero-lag direct wheel-differential bootstrap strictly when stalled on flat/slope moving arc turns:
    # breaks the 4-wheel static-scrub zero-gradient valley (wR-wL=-0.14 @ vx>=1.0) and vanishes to exact 0
    # once actual yaw rate reaches >= flat_arc_progress_ratio of cmd_wz.
    wd_cost = torch.zeros_like(cost)
    wd_any = (float(flat_arc_wheel_diff_weight) > 0.0 and bool(flat_arc_active.any())) or (
        float(flat_pure_wheel_diff_weight) > 0.0 and bool(flat_pure_active.any())
    )
    if wd_any:
        act_mgr = getattr(env, "action_manager", None)
        w_cmd = None
        if act_mgr is not None:
            get_term = getattr(act_mgr, "get_term", None)
            if callable(get_term):
                try:
                    w_term = get_term("joint_vel")
                    raw_w = getattr(w_term, "raw_actions", None)
                    if raw_w is not None and raw_w.shape[-1] >= 4:
                        scale = getattr(w_term, "_scale", 5.0)
                        w_cmd = tensor(raw_w)[:, :4] * (float(scale) if isinstance(scale, (int, float)) else 5.0)
                except Exception:
                    w_cmd = None
            if w_cmd is None and getattr(act_mgr, "action", None) is not None:
                act_t = tensor(act_mgr.action)
                if act_t.shape[-1] >= 16:
                    w_cmd = act_t[:, 12:16] * 5.0
        if w_cmd is not None:
            w_fr = w_cmd[:, 0] * float(wheel_axis_signs[0])
            w_fl = w_cmd[:, 1] * float(wheel_axis_signs[1])
            w_rr = w_cmd[:, 2] * float(wheel_axis_signs[2])
            w_rl = w_cmd[:, 3] * float(wheel_axis_signs[3])
            signed_w_diff = (0.5 * (w_fr + w_rr) - 0.5 * (w_fl + w_rl)) * torch.sign(cmd_wz)
            tgt_w_diff_arc = (float(flat_arc_wheel_diff_gain) * cmd_wz_abs).clamp(min=1.5, max=12.0)
            tgt_w_diff_pure = (float(flat_pure_wheel_diff_gain) * cmd_wz_abs).clamp(min=float(flat_pure_wheel_diff_min), max=10.5)
            tgt_w_diff = torch.where(flat_arc_active, tgt_w_diff_arc, tgt_w_diff_pure)
            u_wd = (tgt_w_diff - signed_w_diff).clamp_min(0.0) / 3.0
            stall_gate = deficit.clamp(0.0, 1.0)
            wd_w = torch.where(
                flat_arc_active,
                torch.full_like(cost, float(flat_arc_wheel_diff_weight)),
                torch.where(flat_pure_active, torch.full_like(cost, float(flat_pure_wheel_diff_weight)), torch.zeros_like(cost)),
            )
            wd_cost = wd_w * (0.35 * u_wd + u_wd.square()).clamp(max=4.0) * stall_gate
            if upright_g is not None:
                wd_cost = wd_cost * upright_g
            wd_cost = torch.where(flat_arc_active | flat_pure_active, wd_cost, 0.0)

    ep_len = getattr(env, "episode_length_buf", None)
    if ep_len is not None and int(grace_steps) > 0:
        active = active & (ep_len >= int(grace_steps))
    if float(transient_grace_s) > 0.0:
        try:
            cmd_term = env.command_manager.get_term(command_name)
        except Exception:
            cmd_term = None
        timer = getattr(cmd_term, "transient_timer", None)
        if timer is not None:
            # transient_timer starts at 1.5 s on step jumps; exempt only the first transient_grace_s.
            active = active & (timer <= (1.5 - float(transient_grace_s) + 1.0e-5))
    flat_hi_yaw = (
        (~on_stairs)
        & pure_active
        & (cmd_wz_abs >= float(flat_high_yaw_min_cmd))
        & _terrain_type_mask(env, ("flat",))
        & (float(flat_high_yaw_scale) != 1.0)
    )
    non_stair_scale = torch.where(
        flat_arc_active,
        float(flat_arc_scale),
        torch.where(
            flat_hi_yaw,
            max(float(flat_high_yaw_scale), float(flat_pure_scale)),
            torch.where(flat_pure_active, float(flat_pure_scale), 1.0),
        ),
    )
    terrain_scale = torch.where(
        moving_stair_active,
        float(stair_moving_scale),
        torch.where(on_stairs, float(stair_scale), non_stair_scale),
    )
    return torch.where(active, cost * terrain_scale + wd_cost, 0.0)


def flat_vel_stall_penalty_l2(
    env,
    command_name: str = "base_velocity",
    min_vy_mps: float = FLAT_VEL_STALL_MIN_VY_MPS,
    vy_progress_ratio: float = FLAT_VEL_STALL_VY_PROGRESS_RATIO,
    vy_transient_grace_s: float = 0.20,
    min_vx_mps: float = FLAT_VEL_STALL_MIN_VX_MPS,
    vx_progress_ratio: float = FLAT_VEL_STALL_VX_PROGRESS_RATIO,
    vx_transient_grace_s: float = 1.00,
    vx_scale: float = 1.0,
    vx_wheel_boost_weight: float = 0.0,
    vx_wheel_boost_margin_rad_s: float = FLAT_VEL_STALL_VX_WHEEL_BOOST_MARGIN_RAD_S,
    wheel_axis_signs: tuple[float, ...] = URDF_WHEEL_AXIS_SIGNS,
    grace_steps: int = 10,
    max_deficit: float = 1.35,
    max_penalty: float = 2.5,
) -> torch.Tensor:
    """Break flat omnidirectional lateral-strafe deadzones (|vy|>=0.25) & high-speed sprint plateaus (|vx|>=1.50).

    Strictly zero on stairs/boxes/rough/wave, zero at standstill, and zero on straight low/mid-speed flat
    cruise (|vx|<1.50, |vy|<0.25 -> 100% exempt on C5_01 slick tile). When ``vx_wheel_boost_weight > 0``,
    adds a zero-lag common-mode wheel-acceleration bootstrap gated by ``vx_def`` so 0->3.0/3.5 m/s step
    launches break out of sub-target sandbagging plateaus and vanish to exact 0 once >=78% progress is reached.
    """
    cmd = env.command_manager.get_command(command_name)
    data = env.scene["robot"].data
    vel_xy = tensor(data.root_lin_vel_b)[:, :2]
    on_smooth = _terrain_type_mask(env, SMOOTH_ROLLING_TERRAINS)
    on_flat = _terrain_type_mask(env, ("flat",))

    ep_len = getattr(env, "episode_length_buf", None)
    ep_ok = (ep_len >= int(grace_steps)) if (ep_len is not None and int(grace_steps) > 0) else torch.ones(cmd.shape[0], device=cmd.device, dtype=torch.bool)
    timer = None
    try:
        cmd_term = env.command_manager.get_term(command_name)
        timer = getattr(cmd_term, "transient_timer", None)
    except Exception:
        timer = None

    # Branch A: Omnidirectional lateral strafing (pure lateral & 4-quadrant diagonals) on flat/slopes.
    cmd_vy = cmd[:, 1]
    vy_abs = cmd_vy.abs()
    vy_active = on_smooth & ep_ok & (vy_abs >= float(min_vy_mps))
    if timer is not None and float(vy_transient_grace_s) > 0.0:
        vy_active = vy_active & (timer <= (1.5 - float(vy_transient_grace_s) + 1.0e-5))
    vy_prog = vel_xy[:, 1] * torch.sign(cmd_vy)
    vy_tgt = (float(vy_progress_ratio) * vy_abs).clamp_min(0.10)
    vy_def = ((vy_tgt - vy_prog) / vy_tgt).clamp(0.0, float(max_deficit))
    vy_cost = torch.where(vy_active, vy_def.square(), 0.0)

    # Branch B: High-speed flat sprint & ramp_jump_drop anti-sandbagging (closes ramp stop/rollback & 0->3.0/3.5 stall!).
    on_ramp_jump = _terrain_type_mask(env, RAMP_JUMP_TERRAINS)
    cmd_vx = cmd[:, 0]
    vx_abs = cmd_vx.abs()
    vx_active = (
        (on_flat & (vx_abs >= float(min_vx_mps)))
        | (on_ramp_jump & (vx_abs >= 1.20))
    ) & ep_ok
    if timer is not None and float(vx_transient_grace_s) > 0.0:
        vx_active = vx_active & (timer <= (1.5 - float(vx_transient_grace_s) + 1.0e-5))
    vx_prog = vel_xy[:, 0] * torch.sign(cmd_vx)
    robot_fs = env.scene["robot"]
    load_fs = _robot_load_scale(env, robot_fs, vx_abs.device, vx_abs.dtype)
    if load_fs is not None:
        flat_ratio_t = float(vx_progress_ratio) / (1.0 + 0.14 * (load_fs - 1.0).clamp_min(0.0))
    else:
        flat_ratio_t = torch.full_like(vx_abs, float(vx_progress_ratio))
    vx_ratio = torch.where(on_ramp_jump, torch.full_like(vx_abs, 0.72), flat_ratio_t)
    vx_tgt = (vx_ratio * vx_abs).clamp_min(0.25)
    vx_def = ((vx_tgt - vx_prog) / vx_tgt).clamp(0.0, float(max_deficit))

    # Zero-lag forward wheel-acceleration bootstrap strictly when stalled on high-speed flat/ramp sprints:
    # orthogonal to wR-wL arc steering and vanishes to exact 0 once vx_prog >= vx_tgt (78% of cmd_vx).
    wb_cost = torch.zeros_like(vx_def)
    if float(vx_wheel_boost_weight) > 0.0 and bool(vx_active.any()):
        act_mgr = getattr(env, "action_manager", None)
        w_cmd = None
        if act_mgr is not None:
            get_term = getattr(act_mgr, "get_term", None)
            if callable(get_term):
                try:
                    w_term = get_term("joint_vel")
                    raw_w = getattr(w_term, "raw_actions", None)
                    if raw_w is not None and raw_w.shape[-1] >= 4:
                        scale = getattr(w_term, "_scale", 5.0)
                        w_cmd = tensor(raw_w)[:, :4] * (float(scale) if isinstance(scale, (int, float)) else 5.0)
                except Exception:
                    w_cmd = None
            if w_cmd is None and getattr(act_mgr, "action", None) is not None:
                act_t = tensor(act_mgr.action)
                if act_t.shape[-1] >= 16:
                    w_cmd = act_t[:, 12:16] * 5.0
        if w_cmd is not None:
            signs = torch.tensor(wheel_axis_signs, device=w_cmd.device, dtype=w_cmd.dtype)
            signed_w_fwd = (w_cmd * signs).mean(dim=1) * torch.sign(cmd_vx)
            min_accel_w = torch.minimum(
                vx_abs / float(THUNDER_WHEEL_RADIUS_M),
                vx_prog.clamp_min(0.0) / float(THUNDER_WHEEL_RADIUS_M) + float(vx_wheel_boost_margin_rad_s),
            )
            u_wb = (min_accel_w - signed_w_fwd).clamp_min(0.0) / 3.0
            wb_cost = (
                float(vx_wheel_boost_weight)
                * (0.35 * u_wb + u_wb.square()).clamp(max=3.0)
                * vx_def.clamp(0.0, 1.0)
            )
    eff_vx_scale = torch.where(
        on_flat & (vx_abs >= 3.05),
        torch.full_like(vx_def, max(float(vx_scale), float(FLAT_VEL_STALL_VX_ULTRA_SCALE))),
        torch.full_like(vx_def, float(vx_scale)),
    )
    vx_cost = torch.where(vx_active, eff_vx_scale * vx_def.square() + wb_cost, 0.0)

    cost = (vy_cost + vx_cost).clamp(max=float(max_penalty))
    if getattr(data, "projected_gravity_b", None) is not None:
        cost = cost * (-tensor(data.projected_gravity_b)[:, 2]).clamp(0.0, 0.7) / 0.7
    return cost


def knee_collapse_guard_l2(
    env,
    asset_cfg,
    min_calf_rad: float = KNEE_COLLAPSE_MIN_CALF_RAD,
    max_calf_rad: float | None = None,
    smooth_terrains=SMOOTH_ROLLING_TERRAINS,
    calf_signs: tuple[float, ...] = (1.0, -1.0, -1.0, 1.0),
    max_penalty: float = 4.0,
    command_name: str = 'base_velocity',
    pure_yaw_min_calf_rad: float | None = None,
    lateral_min_calf_rad: float | None = None,
    lateral_min_vy: float = 0.20,
    thigh_asset_cfg=None,
    stairs_down_trailing_min_calf_rad: float | None = None,
    stairs_down_leading_min_calf_rad: float | None = None,
    stairs_down_trailing_thigh_margin_rad: float | None = None,
    stairs_down_scale: float = 0.0,
    stairs_down_crash_min_calf_rad: float | None = None,
    stairs_up_min_calf_rad: float | None = None,
    stairs_up_scale: float = 0.0,
    scree_min_calf_rad: float | None = None,
    scree_scale: float = 0.0,
    steep_slope_min_calf_rad: float | None = None,
    emergency_pitch_deg: float = STAIRS_DOWN_EMERGENCY_PITCH_DEG,
) -> torch.Tensor:
    """Unilateral quadratic penalty when any knee collapses below ``min_calf_rad`` on flat/slopes,
    drags behind gravity-aligned upright stance on straight ``stairs_down``, or crushes flat into
    the chassis on straight ``stairs_up``.

    Signed knee angle follows Thunder V5 URDF POSE (FR:+1.96, FL:-1.96, RR:-1.96, RL:+1.96),
    where smaller magnitude means collapsing/buckling toward the chassis (or trailing rear-leg drag
    on stairs_down). Signed thigh angle (FR:-1, FL:+1, RR:+1, RL:-1 -> +0.93 at X_POSE) increases
    when trailing legs swing backward behind the hips on stairs_down; penalizing excess beyond
    ``(0.93 - downhill_pitch + margin)`` forms an iron wall against horizontal rear-leg dragging.
    All stair guards exempt active turns (``|cmd_wz| >= 0.25``) and downhill guards linearly
    attenuate above ``emergency_pitch_deg`` so C8_02 shove catches remain unrestricted.
    """
    robot = env.scene[asset_cfg.name]
    data = robot.data
    ids = tuple(asset_cfg.joint_ids)
    q_all = tensor(data.joint_pos)
    q = q_all[:, ids]
    joint_names = getattr(robot, 'joint_names', None)
    cache = _robot_cache(robot)
    ckey = ('calf_signs_v2', ids, tuple(joint_names) if joint_names is not None else None,
            tuple(calf_signs), q.device, q.dtype)
    cached = cache.get(ckey)
    if cached is None:
        if joint_names is not None and all(joint_names[idx].startswith(('fr_', 'fl_', 'rr_', 'rl_')) for idx in ids):
            sign_list = [(1.0 if joint_names[idx].startswith(('fr_', 'rl_')) else -1.0) for idx in ids]
            front_list = [joint_names[idx].startswith(('fr_', 'fl_')) for idx in ids]
        else:
            sign_list = list(calf_signs[:len(ids)])
            half = len(ids) // 2
            front_list = [i < half for i in range(len(ids))]
        signs = q.new_tensor(sign_list)
        is_front = torch.tensor(front_list, device=q.device, dtype=torch.bool)
        cached = (signs, is_front)
        cache[ckey] = cached
    signs, is_front = cached
    signed_calf = q * signs
    cmd_mgr = getattr(env, 'command_manager', None)
    min_calf = torch.full((q.shape[0],), float(min_calf_rad), device=q.device, dtype=q.dtype)
    if cmd_mgr is not None and (pure_yaw_min_calf_rad is not None or lateral_min_calf_rad is not None):
        on_sm_k = _terrain_type_mask(env, smooth_terrains).to(dtype=q.dtype)
        alpha_lat, alpha_yaw, cmd_k, _, _ = _omni_relax_alphas(
            env, command_name,
            lat_lo=max(0.05, float(lateral_min_vy) - 0.12),
            lat_hi=max(float(lateral_min_vy), 0.12),
            dtype=q.dtype,
        )
        if pure_yaw_min_calf_rad is not None:
            py_a = on_sm_k * alpha_yaw
            py_tgt = torch.minimum(min_calf, torch.full_like(min_calf, float(pure_yaw_min_calf_rad)))
            min_calf = min_calf + py_a * (py_tgt - min_calf)
        if lateral_min_calf_rad is not None and cmd_k is not None and cmd_k.shape[1] >= 2:
            lat_a = on_sm_k * alpha_lat
            lat_tgt = torch.minimum(min_calf, torch.full_like(min_calf, float(lateral_min_calf_rad)))
            min_calf = min_calf + lat_a * (lat_tgt - min_calf)
    if steep_slope_min_calf_rad is not None and hasattr(env, 'num_envs') and hasattr(env, 'device'):
        grav_k = getattr(data, 'projected_gravity_b', None)
        if grav_k is not None:
            gk = tensor(grav_k)
            pk = torch.atan2(gk[:, 0].abs(), torch.hypot(gk[:, 1], (-gk[:, 2]).clamp_min(1.0e-6)))
            alpha_slp_k = ((pk - math.radians(22.0)) / math.radians(14.0)).clamp(0.0, 1.0)
            on_slp_k = _terrain_type_mask(env, SLOPE_TERRAINS) & (~_locally_flat_ground_mask(env))
            slp_tgt = torch.minimum(min_calf, torch.full_like(min_calf, float(steep_slope_min_calf_rad)))
            min_calf = torch.where(on_slp_k, min_calf + alpha_slp_k * (slp_tgt - min_calf), min_calf)
    exempt_any, _, _ = _airborne_landing_exempt_mask(env, command_name)
    if exempt_any is not None:
        min_calf = torch.where(exempt_any, torch.minimum(min_calf, torch.full_like(min_calf, 1.00)), min_calf)
    min_calf = min_calf.unsqueeze(1)
    deficit = (min_calf - signed_calf).clamp_min(0.0)
    hyper_exc = (
        (signed_calf - float(max_calf_rad)).clamp_min(0.0)
        if max_calf_rad is not None
        else torch.zeros_like(deficit)
    )
    cost = (deficit.square() + hyper_exc.square()).sum(dim=1).clamp(max=float(max_penalty))
    grav_raw = getattr(data, 'projected_gravity_b', None)
    upright_gate = None
    pitch_signed = None
    if grav_raw is not None:
        g = tensor(grav_raw)
        upright_gate = (-g[:, 2]).clamp(0.0, 0.7) / 0.7
        down = (-g[:, 2]).clamp_min(1.0e-6)
        pitch_signed = torch.atan2(g[:, 0], torch.hypot(g[:, 1], down))
        cost = cost * upright_gate
    on_smooth = _terrain_type_mask(env, smooth_terrains)
    out = torch.where(on_smooth, cost, 0.0)
    cmd = cmd_mgr.get_command(command_name) if cmd_mgr is not None else None
    turning = (
        (cmd[:, 2].abs() >= 0.25)
        if (cmd is not None and cmd.shape[1] >= 3)
        else torch.zeros(q.shape[0], device=q.device, dtype=torch.bool)
    )
    if float(stairs_down_scale) > 0.0 and stairs_down_trailing_min_calf_rad is not None:
        lead_min = (
            float(stairs_down_leading_min_calf_rad)
            if stairs_down_leading_min_calf_rad is not None
            else float(stairs_down_trailing_min_calf_rad)
        )
        trail_min = float(stairs_down_trailing_min_calf_rad)
        going_backward = (
            (cmd[:, 0] < -0.05)
            if cmd is not None
            else torch.zeros(q.shape[0], device=q.device, dtype=torch.bool)
        )
        is_trailing = torch.where(going_backward.unsqueeze(1), is_front.unsqueeze(0), ~is_front.unsqueeze(0))
        sd_min = torch.where(is_trailing, trail_min, lead_min)
        sd_raw = (sd_min - signed_calf).clamp_min(0.0).square().sum(dim=1) + hyper_exc.square().sum(dim=1)
        if thigh_asset_cfg is not None and stairs_down_trailing_thigh_margin_rad is not None:
            th_ids = tuple(thigh_asset_cfg.joint_ids)
            tkey = ('thigh_trail_v1', th_ids, tuple(joint_names) if joint_names is not None else None, q.device, q.dtype)
            th_cached = cache.get(tkey)
            if th_cached is None:
                if joint_names is not None and all(joint_names[idx].startswith(('fr_', 'fl_', 'rr_', 'rl_')) for idx in th_ids):
                    th_s = [(1.0 if joint_names[idx].startswith(('fl_', 'rr_')) else -1.0) for idx in th_ids]
                    th_f = [joint_names[idx].startswith(('fr_', 'fl_')) for idx in th_ids]
                else:
                    th_s = [-1.0, 1.0, 1.0, -1.0][:len(th_ids)]
                    half_t = len(th_ids) // 2
                    th_f = [i < half_t for i in range(len(th_ids))]
                th_cached = (q.new_tensor(th_s), torch.tensor(th_f, device=q.device, dtype=torch.bool))
                cache[tkey] = th_cached
            th_signs, th_is_front = th_cached
            signed_thigh = q_all[:, th_ids] * th_signs
            th_is_trailing = torch.where(going_backward.unsqueeze(1), th_is_front.unsqueeze(0), ~th_is_front.unsqueeze(0))
            if pitch_signed is not None:
                p_clamped = pitch_signed.clamp(-0.62, 0.62)
                downhill_pitch = torch.where(going_backward, -p_clamped, p_clamped).clamp_min(0.0)
            else:
                downhill_pitch = torch.zeros(q.shape[0], device=q.device, dtype=q.dtype)
            max_trail_thigh = (0.93 - downhill_pitch + float(stairs_down_trailing_thigh_margin_rad)).unsqueeze(1)
            trail_exc = torch.where(th_is_trailing, (signed_thigh - max_trail_thigh).clamp_min(0.0), 0.0)
            sd_raw = sd_raw + trail_exc.square().sum(dim=1)
        sd_cost = sd_raw.clamp(max=float(max_penalty))
        sd_cost = torch.where(turning, 0.0, sd_cost)
        if grav_raw is not None:
            if float(emergency_pitch_deg) > 0.0:
                p_lo = math.radians(float(emergency_pitch_deg))
                emerg_gate = (1.0 - (pitch_signed.abs() - p_lo).clamp_min(0.0) / math.radians(14.0)).clamp(0.0, 1.0)
                sd_cost = sd_cost * emerg_gate
            sd_cost = sd_cost * upright_gate
        on_sd = (~on_smooth) & _terrain_type_mask(env, STAIRS_DOWN_TERRAINS)
        out = torch.where(on_sd, float(stairs_down_scale) * sd_cost, out)
    elif max_calf_rad is not None or (stairs_down_crash_min_calf_rad is not None and float(stairs_down_crash_min_calf_rad) > 0.0):
        sd_hyper = hyper_exc.square().sum(dim=1).clamp(max=float(max_penalty)) if max_calf_rad is not None else torch.zeros_like(cost)
        sd_hyper = torch.where(turning, 0.0, sd_hyper)
        sd_pen = 0.25 * sd_hyper
        if stairs_down_crash_min_calf_rad is not None and float(stairs_down_crash_min_calf_rad) > 0.0:
            # Deep-collapse survival floor on stairs_down (unattenuated by emergency_pitch_deg):
            # 0 on normal >=60 deg alternating steps, guards C8_02 shove-landing 9 deg belly-tucks!
            sd_crash = (float(stairs_down_crash_min_calf_rad) - signed_calf).clamp_min(0.0).square().sum(dim=1).clamp(max=float(max_penalty))
            sd_crash = torch.where(turning, 0.0, sd_crash)
            sd_pen = sd_pen + 0.35 * sd_crash
        if upright_gate is not None:
            sd_pen = sd_pen * upright_gate
        on_sd = (~on_smooth) & _terrain_type_mask(env, STAIRS_DOWN_TERRAINS)
        out = torch.where(on_sd, sd_pen, out)
    if float(stairs_up_scale) > 0.0 and stairs_up_min_calf_rad is not None:
        su_cost = ((float(stairs_up_min_calf_rad) - signed_calf).clamp_min(0.0).square() + hyper_exc.square()).sum(dim=1).clamp(max=float(max_penalty))
        su_cost = torch.where(turning, 0.0, su_cost)
        if upright_gate is not None:
            su_cost = su_cost * upright_gate
        on_su = (~on_smooth) & _terrain_type_mask(env, STAIRS_UP_TERRAINS)
        out = torch.where(on_su, float(stairs_up_scale) * su_cost, out)
    if float(scree_scale) > 0.0 and scree_min_calf_rad is not None:
        sc_cost = ((float(scree_min_calf_rad) - signed_calf).clamp_min(0.0).square() + hyper_exc.square()).sum(dim=1).clamp(max=float(max_penalty))
        sc_cost = torch.where(turning, 0.0, sc_cost)
        if upright_gate is not None:
            sc_cost = sc_cost * upright_gate
        on_sc = (~on_smooth) & _terrain_type_mask(env, SCREE_SLOPE_TERRAINS)
        out = torch.where(on_sc, float(scree_scale) * sc_cost, out)
    return out


def stair_world_posture_l2(
    env,
    asset_cfg,
    command_name: str = "base_velocity",
    trailing_min_down_cos: float = STAIR_WORLD_POSTURE_TRAILING_MIN_DOWN_COS,
    leading_min_down_cos: float = STAIR_WORLD_POSTURE_LEADING_MIN_DOWN_COS,
    up_min_down_cos: float = STAIR_WORLD_POSTURE_UP_MIN_DOWN_COS,
    down_cos_scale: float = STAIR_WORLD_POSTURE_DOWN_COS_SCALE,
    max_trailing_lag_m: float = STAIR_WORLD_POSTURE_MAX_TRAILING_LAG_M,
    lag_scale_m: float = STAIR_WORLD_POSTURE_LAG_SCALE_M,
    max_penalty: float = STAIR_WORLD_POSTURE_MAX_PENALTY,
    emergency_pitch_deg: float = STAIRS_DOWN_EMERGENCY_PITCH_DEG,
) -> torch.Tensor:
    """Direct world-frame stair posture guard eliminating horizontal rear-leg drag & front calf fold.

    Operates strictly in world geometry with a full 1-DOF vertical leg-length nullspace so the robot
    can freely tuck on upper treads (|q_calf|~1.45-1.60) OR reach down to lower treads (|q_calf|~2.4-2.7)
    with ZERO penalty as long as:
      1. Every calf points predominantly downward in world coordinates (``-u_calf_z >= min_down_cos``), and
      2. Trailing wheels on ``stairs_down`` stay under their hips (world-horizontal lag <= ``max_trailing_lag_m``).

    Expects ``asset_cfg.body_ids`` in canonical 12-body order:
      ``[0:4]`` hips ``(FR, FL, RR, RL)``, ``[4:8]`` calves ``(FR, FL, RR, RL)``, ``[8:12]`` feet ``(FR, FL, RR, RL)``.
    Zero on non-stair terrains, zero during active stair turns (``|cmd_wz| >= 0.25``), direction-symmetric
    for backward descent (``cmd_vx < -0.05``), and linearly attenuated above ``emergency_pitch_deg``.
    """
    robot = env.scene[asset_cfg.name]
    data = robot.data
    pos_attr = getattr(data, "body_link_pos_w", None)
    if pos_attr is None:
        pos_attr = getattr(data, "body_pos_w", None)
    if pos_attr is None:
        return torch.zeros(env.num_envs, device=env.device, dtype=torch.float32)
    body_pos = tensor(pos_attr)
    ids = tuple(asset_cfg.body_ids)
    if len(ids) != 12:
        raise ValueError(f"stair_world_posture_l2 requires 12 canonical [hips, calves, feet] body_ids, got {len(ids)}")
    n_envs = body_pos.shape[0]
    device, dtype = body_pos.device, body_pos.dtype
    hip_pos = body_pos[:, ids[0:4], :]
    calf_pos = body_pos[:, ids[4:8], :]
    foot_pos = body_pos[:, ids[8:12], :]

    calf_vec = foot_pos - calf_pos
    calf_len = torch.linalg.vector_norm(calf_vec, dim=-1).clamp_min(1.0e-4)
    down_cos = -calf_vec[:, :, 2] / calf_len

    cmd_mgr = getattr(env, "command_manager", None)
    cmd = cmd_mgr.get_command(command_name) if cmd_mgr is not None else None
    going_backward = (
        (cmd[:, 0] < -0.05)
        if (cmd is not None and cmd.shape[1] >= 1)
        else torch.zeros(n_envs, device=device, dtype=torch.bool)
    )
    turning = (
        (cmd[:, 2].abs() >= 0.25)
        if (cmd is not None and cmd.shape[1] >= 3)
        else torch.zeros(n_envs, device=device, dtype=torch.bool)
    )

    root_quat = getattr(data, "root_quat_w", None)
    if root_quat is not None:
        _, _, yaw = euler_xyz_from_quat(tensor(root_quat))
        fwd_xy = torch.stack((torch.cos(yaw), torch.sin(yaw)), dim=-1).to(dtype)
    else:
        fwd_xy = torch.zeros((n_envs, 2), device=device, dtype=dtype)
        fwd_xy[:, 0] = 1.0
    dir_sign = torch.where(going_backward, -1.0, 1.0).to(dtype).unsqueeze(1)
    travel_xy = fwd_xy * dir_sign

    is_front = torch.tensor([True, True, False, False], device=device, dtype=torch.bool)
    is_trailing = torch.where(going_backward.unsqueeze(1), is_front.unsqueeze(0), ~is_front.unsqueeze(0))

    cos_scale = max(float(down_cos_scale), 1.0e-3)
    sd_min_cos = torch.where(is_trailing, float(trailing_min_down_cos), float(leading_min_down_cos))
    u_cos_sd = (sd_min_cos - down_cos).clamp_min(0.0) / cos_scale
    calf_cost_sd = (0.25 * u_cos_sd + u_cos_sd.square()).sum(dim=1)

    rel_xy = foot_pos[:, :, :2] - hip_pos[:, :, :2]
    lag = -(rel_xy * travel_xy.unsqueeze(1)).sum(dim=-1)
    u_lag = torch.where(
        is_trailing,
        (lag - float(max_trailing_lag_m)).clamp_min(0.0) / max(float(lag_scale_m), 1.0e-3),
        0.0,
    )
    lag_cost_sd = (0.25 * u_lag + u_lag.square()).sum(dim=1)
    sd_cost = (calf_cost_sd + lag_cost_sd).clamp(max=float(max_penalty))
    sd_cost = torch.where(turning, 0.0, sd_cost)

    u_cos_su = (float(up_min_down_cos) - down_cos).clamp_min(0.0) / cos_scale
    su_cost = (0.25 * u_cos_su + u_cos_su.square()).sum(dim=1).clamp(max=float(max_penalty))
    su_cost = torch.where(turning, 0.0, su_cost)

    grav_raw = getattr(data, "projected_gravity_b", None)
    if grav_raw is not None:
        g = tensor(grav_raw)
        upright_gate = (-g[:, 2]).clamp(0.0, 0.7) / 0.7
        if float(emergency_pitch_deg) > 0.0:
            down = (-g[:, 2]).clamp_min(1.0e-6)
            pitch_abs = torch.atan2(g[:, 0].abs(), torch.hypot(g[:, 1], down))
            p_lo = math.radians(float(emergency_pitch_deg))
            emerg_gate = (1.0 - (pitch_abs - p_lo).clamp_min(0.0) / math.radians(14.0)).clamp(0.0, 1.0)
            sd_cost = sd_cost * emerg_gate
        sd_cost = sd_cost * upright_gate
        su_cost = su_cost * upright_gate

    on_sd = _terrain_type_mask(env, STAIRS_DOWN_TERRAINS)
    on_su = (~on_sd) & _terrain_type_mask(env, STAIRS_UP_TERRAINS)
    return torch.where(on_sd, sd_cost, torch.where(on_su, su_cost, 0.0))


def stair_upright_progress_bonus(
    env,
    asset_cfg,
    command_name: str = "base_velocity",
    min_cmd_mps: float = 0.10,
    max_wz_rad_s: float = 0.25,
    up_scale: float = STAIR_UPRIGHT_PROGRESS_UP_SCALE,
    target_down_cos: float = STAIR_UPRIGHT_TARGET_DOWN_COS,
    cos_std: float = STAIR_UPRIGHT_COS_STD,
    cos_floor: float = STAIR_UPRIGHT_COS_FLOOR,
    target_lag_m: float = STAIR_UPRIGHT_TARGET_LAG_M,
    lag_std_m: float = STAIR_UPRIGHT_LAG_STD_M,
    lag_span_m: float = STAIR_UPRIGHT_LAG_SPAN_M,
    down_max_lead_m: float | None = STAIR_UPRIGHT_DOWN_MAX_LEAD_M,
    down_lead_std_m: float = STAIR_UPRIGHT_DOWN_LEAD_STD_M,
    down_lead_max_lag_m: float | None = STAIR_UPRIGHT_DOWN_LEAD_MAX_LAG_M,
    down_target_pitch_deg: float = STAIR_UPRIGHT_DOWN_TARGET_PITCH_DEG,
    down_pitch_std_deg: float = STAIR_UPRIGHT_DOWN_PITCH_STD_DEG,
    down_target_rear_h_m: float = STAIR_UPRIGHT_DOWN_TARGET_REAR_H_M,
    down_target_front_h_m: float = STAIR_UPRIGHT_DOWN_TARGET_FRONT_H_M,
    down_min_leg_h_m: float = STAIR_UPRIGHT_DOWN_MIN_LEG_H_M,
    down_min_front_h_m: float | None = None,
    down_rear_h_std_m: float = STAIR_UPRIGHT_DOWN_REAR_H_STD_M,
    calf_asset_cfg=None,
    down_target_rear_calf_rad: float = STAIR_UPRIGHT_DOWN_TARGET_REAR_CALF_RAD,
    down_min_leg_calf_rad: float = STAIR_UPRIGHT_DOWN_MIN_LEG_CALF_RAD,
    down_rear_calf_std_rad: float = STAIR_UPRIGHT_DOWN_REAR_CALF_STD_RAD,
    target_roll_deg: float = STAIR_UPRIGHT_TARGET_ROLL_DEG,
    roll_std_deg: float = STAIR_UPRIGHT_ROLL_STD_DEG,
    down_target_roll_deg: float | None = None,
    down_roll_std_deg: float | None = None,
    emergency_pitch_deg: float = STAIRS_DOWN_EMERGENCY_PITCH_DEG,
    up_target_front_h_m: float = STAIR_UPRIGHT_UP_TARGET_FRONT_H_M,
    up_front_h_std_m: float = STAIR_UPRIGHT_UP_FRONT_H_STD_M,
    up_max_rear_calf_rad: float = STAIR_UPRIGHT_UP_MAX_REAR_CALF_RAD,
    up_rear_calf_std_rad: float = STAIR_UPRIGHT_UP_REAR_CALF_STD_RAD,
) -> torch.Tensor:
    """Positive (speed_progress x world_upright_score) stair posture reward eliminating negative-cliff stalls.

    Zero when parked/stalled at step edges (progress <= 0 -> 0.0), near-zero with live non-vanishing
    linear+Gaussian gradient when dragging rear calves horizontally (-80..-98 deg, 30-42 cm lag),
    nose-diving steeply on stairs_down (>22 deg), or squatting the front chest on stairs_up (<25 cm),
    and full +1.0 when briskly traversing stairs with upright poised chassis and wheels neatly tucked
    under their hips. Strictly zero on non-stairs and during active turns (|cmd_wz| >= 0.25).
    """
    robot = env.scene[asset_cfg.name]
    data = robot.data
    pos_attr = getattr(data, "body_link_pos_w", None)
    if pos_attr is None:
        pos_attr = getattr(data, "body_pos_w", None)
    if pos_attr is None:
        return torch.zeros(env.num_envs, device=env.device, dtype=torch.float32)
    body_pos = tensor(pos_attr)
    ids = tuple(asset_cfg.body_ids)
    if len(ids) != 12:
        raise ValueError(f"stair_upright_progress_bonus requires 12 canonical [hips, calves, feet] body_ids, got {len(ids)}")
    n_envs = body_pos.shape[0]
    device, dtype = body_pos.device, body_pos.dtype

    cmd_mgr = getattr(env, "command_manager", None)
    if cmd_mgr is None:
        return torch.zeros(n_envs, device=device, dtype=dtype)
    cmd = cmd_mgr.get_command(command_name)
    cmd_xy = cmd[:, :2]
    cmd_speed = torch.linalg.vector_norm(cmd_xy, dim=1)
    turning = (cmd[:, 2].abs() >= float(max_wz_rad_s)) if cmd.shape[1] >= 3 else torch.zeros(n_envs, device=device, dtype=torch.bool)
    strafing = (cmd[:, 1].abs() >= 0.20) if cmd.shape[1] >= 2 else torch.zeros(n_envs, device=device, dtype=torch.bool)
    moving_straight = (cmd_speed > float(min_cmd_mps)) & (~turning) & (~strafing)

    vel_xy = tensor(data.root_lin_vel_b)[:, :2]
    cmd_dir = torch.where(
        moving_straight.unsqueeze(1),
        cmd_xy / cmd_speed.clamp_min(1.0e-6).unsqueeze(1),
        torch.zeros_like(cmd_xy),
    )
    v_prog = (vel_xy * cmd_dir).sum(dim=1)
    cmd_ref = cmd_speed.clamp_min(0.15)
    # v0.0.20e: Harmonize cmd_ref on STAIRS_UP_TERRAINS with track_lin_vel_xy_dual_exp STAIRS_UP_TRACK_CAP (1.65->1.12 m/s)
    # eliminating the +1.2 speed tug-of-war at cmd=2.0..2.5 that triggered mid-stair wheelie backflips!
    on_up_prog = _terrain_type_mask(env, STAIRS_UP_TERRAINS)
    if bool(on_up_prog.any()):
        terrain_obj_p = getattr(getattr(env, "scene", None), "terrain", None)
        lvls_p = getattr(terrain_obj_p, "terrain_levels", None) if terrain_obj_p is not None else None
        if lvls_p is not None:
            lvl_fp = tensor(lvls_p).to(device=cmd_ref.device, dtype=cmd_ref.dtype)
        else:
            lvl_fp = torch.full((n_envs,), 5.0, device=cmd_ref.device, dtype=cmd_ref.dtype)
        alpha_lp = ((lvl_fp - 4.0) / 5.0).clamp(0.0, 1.0)
        cap_up_p = float(STAIRS_UP_TRACK_CAP_LOW_MPS) + alpha_lp * (
            float(STAIRS_UP_TRACK_CAP_HIGH_MPS) - float(STAIRS_UP_TRACK_CAP_LOW_MPS)
        )
        cmd_ref = torch.where(on_up_prog, torch.minimum(cmd_ref, cap_up_p), cmd_ref)
    speed_frac = (v_prog / cmd_ref).clamp(0.0, 1.0)
    # Gentle overspeed taper past 1.10x cmd_speed eliminates slow-stair (+15-20%) speed creep while keeping 0..1.10x full reward.
    overspeed = (v_prog - 1.10 * cmd_ref).clamp_min(0.0)
    speed_frac = speed_frac * torch.exp(-(overspeed / 0.30).square())

    hip_pos = body_pos[:, ids[0:4], :]
    calf_pos = body_pos[:, ids[4:8], :]
    foot_pos = body_pos[:, ids[8:12], :]
    calf_vec = foot_pos - calf_pos
    calf_len = torch.linalg.vector_norm(calf_vec, dim=-1).clamp_min(1.0e-4)
    down_cos = -calf_vec[:, :, 2] / calf_len

    root_quat = getattr(data, "root_quat_w", None)
    if root_quat is not None:
        _, _, yaw = euler_xyz_from_quat(tensor(root_quat))
        fwd_xy = torch.stack((torch.cos(yaw), torch.sin(yaw)), dim=-1).to(dtype)
    else:
        fwd_xy = torch.zeros((n_envs, 2), device=device, dtype=dtype)
        fwd_xy[:, 0] = 1.0
    going_backward = cmd[:, 0] < -0.05
    dir_sign = torch.where(going_backward, -1.0, 1.0).to(dtype).unsqueeze(1)
    travel_xy = fwd_xy * dir_sign

    # Sharp multiplicative calf verticality & trailing-wheel lag scores: 0.90 Gaussian peak + 0.10
    # non-vanishing linear slope so dragging (-75..-98 deg, 25-42 cm lag) receives near-zero trophy (<0.02)
    # while keeping live uphill gradient everywhere, and upright descent (-39 deg, <=4 cm) scores 1.0.
    t_cos = float(target_down_cos)
    c_floor = float(cos_floor)
    cos_def = (t_cos - down_cos).clamp_min(0.0)
    s_cos_sharp = torch.exp(-(cos_def / max(float(cos_std), 1.0e-3)).square())
    s_cos_wide = ((down_cos - c_floor) / max(t_cos - c_floor, 1.0e-3)).clamp(0.0, 1.0)
    s_cos = 0.90 * s_cos_sharp + 0.10 * s_cos_wide

    rel_xy = foot_pos[:, :, :2] - hip_pos[:, :, :2]
    lag = -(rel_xy * travel_xy.unsqueeze(1)).sum(dim=-1)
    lag_def = (lag - float(target_lag_m)).clamp_min(0.0)
    s_lag_sharp = torch.exp(-(lag_def / max(float(lag_std_m), 1.0e-3)).square())
    s_lag_wide = (1.0 - lag_def / max(float(lag_span_m), 1.0e-3)).clamp(0.0, 1.0)
    s_lag = 0.90 * s_lag_sharp + 0.10 * s_lag_wide

    # Bilateral forward-tuck guard on stairs_down trailing legs: blocks cramming rear wheels forward under the belly.
    if down_max_lead_m is not None and float(down_lead_std_m) > 0.0:
        lead_def = (-lag - float(down_max_lead_m)).clamp_min(0.0)
        ld_std = max(float(down_lead_std_m), 1.0e-3)
        s_lead = 0.85 * torch.exp(-(lead_def / ld_std).square()) + 0.15 * (1.0 - lead_def / (3.0 * ld_std)).clamp(0.0, 1.0)
        leg_score = s_cos * s_lag * s_lead
    else:
        leg_score = s_cos * s_lag

    # Pure multiplicative per-leg score: BOTH upright calf AND wheel neatly under hip are required (zero loophole).
    front_pair = leg_score[:, 0:2]
    rear_pair = leg_score[:, 2:4]
    trail_pair = torch.where(going_backward.unsqueeze(1), front_pair, rear_pair)
    # 50% pair mean + 50% pair min ensures BOTH trailing calves stay upright & under hip (kills single-leg drag),
    # while axle-mean x floor on s_rh/s_fhd/s_kn below unlocks vertical height & knee offset during alternating stepping.
    sd_upright = 0.50 * trail_pair.mean(dim=1) + 0.50 * trail_pair.amin(dim=1)
    su_upright = 0.50 * s_cos.mean(dim=1) + 0.50 * s_cos.amin(dim=1)

    # Trailing-axle proud hip height factor on straight stairs_down: axle-mean target (34 cm) x per-leg collapse
    # floor (20 cm) unlocks 42/24 cm alternating 24 cm stair stepping (~98% full score) while still crushing
    # 25/25 cm double-squat frog hunching (<5% score) and single-leg belly tuck.
    if float(down_target_rear_h_m) > 0.0:
        trail_h = torch.where(
            going_backward.unsqueeze(1),
            hip_pos[:, 0:2, 2] - foot_pos[:, 0:2, 2],
            hip_pos[:, 2:4, 2] - foot_pos[:, 2:4, 2],
        )
        rh_std = max(float(down_rear_h_std_m), 1.0e-3)
        rh_def_m = (float(down_target_rear_h_m) - trail_h.mean(dim=1)).clamp_min(0.0)
        s_rh_mean = 0.85 * torch.exp(-(rh_def_m / rh_std).square()) + 0.15 * (1.0 - rh_def_m / (2.5 * rh_std)).clamp(0.0, 1.0)
        if float(down_min_leg_h_m) > 0.0:
            rh_def_f = (float(down_min_leg_h_m) - trail_h.amin(dim=1)).clamp_min(0.0)
            s_rh_flr = 0.85 * torch.exp(-(rh_def_f / rh_std).square()) + 0.15 * (1.0 - rh_def_f / (2.5 * rh_std)).clamp(0.0, 1.0)
            s_rh = s_rh_mean * s_rh_flr
        else:
            s_rh = s_rh_mean
        sd_upright = sd_upright * s_rh

    # Leading-axle proud hip height & anti-sweep under-hip placement on straight stairs_down:
    # axle-mean target x per-leg floor prevents nose-dive collapse while allowing alternating front steps.
    if float(down_target_front_h_m) > 0.0:
        lead_h_dn = torch.where(
            going_backward.unsqueeze(1),
            hip_pos[:, 2:4, 2] - foot_pos[:, 2:4, 2],
            hip_pos[:, 0:2, 2] - foot_pos[:, 0:2, 2],
        )
        fh_dn_std = max(float(down_rear_h_std_m), 1.0e-3)
        fh_def_m = (float(down_target_front_h_m) - lead_h_dn.mean(dim=1)).clamp_min(0.0)
        s_fhd_mean = 0.85 * torch.exp(-(fh_def_m / fh_dn_std).square()) + 0.15 * (1.0 - fh_def_m / (2.5 * fh_dn_std)).clamp(0.0, 1.0)
        front_min_h = float(down_min_leg_h_m if down_min_front_h_m is None else down_min_front_h_m)
        if front_min_h > 0.0:
            fh_def_f = (front_min_h - lead_h_dn.amin(dim=1)).clamp_min(0.0)
            s_fhd_flr = 0.85 * torch.exp(-(fh_def_f / fh_dn_std).square()) + 0.15 * (1.0 - fh_def_f / (2.5 * fh_dn_std)).clamp(0.0, 1.0)
            s_fhd = s_fhd_mean * s_fhd_flr
        else:
            s_fhd = s_fhd_mean
        sd_upright = sd_upright * s_fhd

    if down_lead_max_lag_m is not None and float(down_lead_std_m) > 0.0:
        lead_lag = torch.where(going_backward.unsqueeze(1), lag[:, 2:4], lag[:, 0:2])
        ll_def = (lead_lag - float(down_lead_max_lag_m)).clamp_min(0.0)
        ll_std = max(float(down_lead_std_m), 1.0e-3)
        s_ll_leg = 0.85 * torch.exp(-(ll_def / ll_std).square()) + 0.15 * (1.0 - ll_def / (3.0 * ll_std)).clamp(0.0, 1.0)
        s_ll = 0.50 * s_ll_leg.mean(dim=1) + 0.50 * s_ll_leg.amin(dim=1)
        sd_upright = sd_upright * s_ll

    # Trailing-knee open-stance factor on straight stairs_down: axle-mean >=1.50 rad x per-leg >=0.95 rad floor
    # unlocks natural 1.85/1.15 rad alternating stepping over 24 cm risers while crushing 0.77 rad double-toad fold.
    if (
        calf_asset_cfg is not None
        and (float(down_target_rear_calf_rad) > 0.0 or float(up_max_rear_calf_rad) > 0.0)
        and getattr(data, "joint_pos", None) is not None
    ):
        c_ids = tuple(calf_asset_cfg.joint_ids)
        calf_q = tensor(data.joint_pos)[:, c_ids]
        jnames = getattr(robot, "joint_names", None)
        cache = _robot_cache(robot)
        ckey = ("stair_upright_calf_signs_v1", c_ids, tuple(jnames) if jnames is not None else None, calf_q.device, calf_q.dtype)
        c_signs = cache.get(ckey)
        if c_signs is None:
            if jnames is not None and all(jnames[idx].startswith(("fr_", "fl_", "rr_", "rl_")) for idx in c_ids):
                cs_list = [(1.0 if jnames[idx].startswith(("fr_", "rl_")) else -1.0) for idx in c_ids]
            else:
                cs_list = [1.0, -1.0, -1.0, 1.0][:len(c_ids)]
            c_signs = calf_q.new_tensor(cs_list)
            cache[ckey] = c_signs
        signed_calf = calf_q * c_signs
        trail_calf = torch.where(going_backward.unsqueeze(1), signed_calf[:, 0:2], signed_calf[:, 2:4])
        if float(down_target_rear_calf_rad) > 0.0:
            kn_std = max(float(down_rear_calf_std_rad), 1.0e-3)
            kn_def_m = (float(down_target_rear_calf_rad) - trail_calf.mean(dim=1)).clamp_min(0.0)
            s_kn_mean = 0.85 * torch.exp(-(kn_def_m / kn_std).square()) + 0.15 * (1.0 - kn_def_m / (2.5 * kn_std)).clamp(0.0, 1.0)
            if float(down_min_leg_calf_rad) > 0.0:
                kn_def_f = (float(down_min_leg_calf_rad) - trail_calf.amin(dim=1)).clamp_min(0.0)
                s_kn_flr = 0.85 * torch.exp(-(kn_def_f / kn_std).square()) + 0.15 * (1.0 - kn_def_f / (2.5 * kn_std)).clamp(0.0, 1.0)
                s_kn = s_kn_mean * s_kn_flr
            else:
                s_kn = s_kn_mean
            sd_upright = sd_upright * s_kn
        # v0.0.19f: Uphill trailing-knee anti-stilt ceiling (<=116 deg full credit, smooth taper above; leaves front leg silky!)
        if float(up_max_rear_calf_rad) > 0.0:
            ur_std = max(float(up_rear_calf_std_rad), 1.0e-3)
            ur_exc = (trail_calf - float(up_max_rear_calf_rad)).clamp_min(0.0)
            s_ur_leg = 0.85 * torch.exp(-(ur_exc / ur_std).square()) + 0.15 * (1.0 - ur_exc / (2.5 * ur_std)).clamp(0.0, 1.0)
            s_ur = 0.50 * s_ur_leg.mean(dim=1) + 0.50 * s_ur_leg.amin(dim=1)
            su_upright = su_upright * s_ur

    # Leading-axle chest-lift height factor on straight stairs_up: cures 14-16 cm front squat without stall cliffs.
    if float(up_target_front_h_m) > 0.0:
        lead_h = torch.where(
            going_backward.unsqueeze(1),
            hip_pos[:, 2:4, 2] - foot_pos[:, 2:4, 2],
            hip_pos[:, 0:2, 2] - foot_pos[:, 0:2, 2],
        )
        fh_def = (float(up_target_front_h_m) - lead_h).clamp_min(0.0)
        fh_std = max(float(up_front_h_std_m), 1.0e-3)
        s_fh_leg = 0.90 * torch.exp(-(fh_def / fh_std).square()) + 0.10 * (1.0 - fh_def / (2.5 * fh_std)).clamp(0.0, 1.0)
        s_fh = 0.50 * s_fh_leg.mean(dim=1) + 0.50 * s_fh_leg.amin(dim=1)
        su_upright = su_upright * s_fh

    grav_raw = getattr(data, "projected_gravity_b", None)
    if grav_raw is not None:
        g = tensor(grav_raw)
        down = (-g[:, 2]).clamp_min(1.0e-6)
        # Monotone downhill chassis-pitch poise factor: 1.0 up to 22 deg, smoothly dropping on 29-33 deg nose-dives
        # (and vanishing smoothly above 43 deg so it never interferes with >40 deg emergency shove recovery).
        if float(down_target_pitch_deg) > 0.0:
            nose_pitch = torch.atan2(g[:, 0], torch.hypot(g[:, 1], down))
            downhill_pitch = torch.where(going_backward, -nose_pitch, nose_pitch).clamp_min(0.0)
            p_exc = (downhill_pitch - math.radians(float(down_target_pitch_deg))).clamp_min(0.0)
            p_std = max(math.radians(float(down_pitch_std_deg)), 1.0e-3)
            s_pitch = 0.90 * torch.exp(-(p_exc / p_std).square()) + 0.10 * (1.0 - p_exc / (3.0 * p_std)).clamp(0.0, 1.0)
            sd_upright = sd_upright * s_pitch
        # Level-chassis roll poise factor on square straight stairs (<=8 deg off cardinal):
        # supports separate upstairs vs downhill roll targets so downhill can tighten to <=3.5 deg
        # without ever pinching 24 cm / wet mu045 upstairs climbing reflexes (exempt on oblique/turns/shove).
        dn_r_tgt = float(target_roll_deg if down_target_roll_deg is None else down_target_roll_deg)
        dn_r_std = max(float(roll_std_deg if down_roll_std_deg is None else down_roll_std_deg), 1.0e-3)
        if float(target_roll_deg) > 0.0 or dn_r_tgt > 0.0:
            roll_abs = torch.atan2(g[:, 1].abs(), torch.hypot(g[:, 0], down))
            if root_quat is not None:
                cardinal = torch.round(yaw / (math.pi / 2.0)) * (math.pi / 2.0)
                is_square = wrap_to_pi(yaw - cardinal).abs() < 0.14
            else:
                is_square = torch.ones(n_envs, device=device, dtype=torch.bool)
            if float(emergency_pitch_deg) > 0.0:
                pitch_abs = torch.atan2(g[:, 0].abs(), torch.hypot(g[:, 1], down))
                is_square = is_square & (pitch_abs < math.radians(float(emergency_pitch_deg)))
            if float(target_roll_deg) > 0.0:
                r_exc_up = (roll_abs - math.radians(float(target_roll_deg))).clamp_min(0.0)
                r_std_up = max(math.radians(float(roll_std_deg)), 1.0e-3)
                s_roll_up_raw = 0.90 * torch.exp(-(r_exc_up / r_std_up).square()) + 0.10 * (1.0 - r_exc_up / (3.0 * r_std_up)).clamp(0.0, 1.0)
                su_upright = su_upright * torch.where(is_square, s_roll_up_raw, torch.ones_like(s_roll_up_raw))
            if dn_r_tgt > 0.0:
                r_exc_dn = (roll_abs - math.radians(dn_r_tgt)).clamp_min(0.0)
                r_std_dn = max(math.radians(dn_r_std), 1.0e-3)
                s_roll_dn_raw = 0.90 * torch.exp(-(r_exc_dn / r_std_dn).square()) + 0.10 * (1.0 - r_exc_dn / (3.0 * r_std_dn)).clamp(0.0, 1.0)
                sd_upright = sd_upright * torch.where(is_square, s_roll_dn_raw, torch.ones_like(s_roll_dn_raw))

    on_sd = _terrain_type_mask(env, STAIRS_DOWN_TERRAINS)
    on_su = (~on_sd) & _terrain_type_mask(env, STAIRS_UP_TERRAINS)
    bonus = torch.where(
        on_sd,
        sd_upright * speed_frac,
        torch.where(on_su, float(up_scale) * su_upright * speed_frac, 0.0),
    )
    if grav_raw is not None:
        g = tensor(grav_raw)
        bonus = bonus * (-g[:, 2]).clamp(0.0, 0.7) / 0.7
    return torch.where(moving_straight, bonus, 0.0)



def stair_posture_direct_l2(
    env,
    asset_cfg,
    thigh_asset_cfg,
    calf_asset_cfg,
    command_name: str = "base_velocity",
    min_cmd_mps: float = 0.10,
    max_wz_rad_s: float = 0.25,
    up_max_rear_calf_rad: float = STAIR_POSTURE_DIRECT_UP_MAX_REAR_CALF_RAD,
    up_calf_scale_rad: float = STAIR_POSTURE_DIRECT_UP_CALF_SCALE_RAD,
    down_min_rear_lag_m: float = STAIR_POSTURE_DIRECT_DOWN_MIN_REAR_LAG_M,
    down_lag_scale_m: float = STAIR_POSTURE_DIRECT_DOWN_LAG_SCALE_M,
    down_min_rear_thigh_rad: float = STAIR_POSTURE_DIRECT_DOWN_MIN_REAR_THIGH_RAD,
    down_thigh_scale_rad: float = STAIR_POSTURE_DIRECT_DOWN_THIGH_SCALE_RAD,
    down_min_rear_calf_rad: float = STAIR_POSTURE_DIRECT_DOWN_MIN_REAR_CALF_RAD,
    down_calf_scale_rad: float = STAIR_POSTURE_DIRECT_DOWN_CALF_SCALE_RAD,
    emergency_pitch_deg: float = STAIRS_DOWN_EMERGENCY_PITCH_DEG,
    max_penalty: float = STAIR_POSTURE_DIRECT_MAX_PENALTY,
) -> torch.Tensor:
    """v0.0.19g direct unilateral stair posture shaping penalty (undiluted gradient).

    - Straight stairs_up: penalizes ONLY trailing (rear) knee hyper-extension above ``up_max_rear_calf_rad`` (114 deg);
      ZERO penalty on front legs so front stair climbing stays silky smooth.
    - Straight stairs_down: penalizes trailing wheel forward belly-tuck (``lag < down_min_rear_lag_m``),
      flat/crushed trailing thigh (``mean s_thigh < down_min_rear_thigh_rad``), and collapsed trailing knee
      (``mean s_calf < down_min_rear_calf_rad``); smoothly faded to 0 across ``emergency_pitch_deg..+6 deg``
      so shove catches (F07/F08) remain 100% exempt.
    - Strictly zero on flat, slopes, obstacles, standing, and active turns (``|cmd_wz| >= max_wz_rad_s``).
    """
    robot = env.scene[asset_cfg.name]
    data = robot.data
    pos_attr = getattr(data, "body_link_pos_w", None)
    if pos_attr is None:
        pos_attr = getattr(data, "body_pos_w", None)
    if pos_attr is None or getattr(data, "joint_pos", None) is None:
        return torch.zeros(env.num_envs, device=env.device, dtype=torch.float32)

    body_pos = tensor(pos_attr)
    n_envs, device, dtype = body_pos.shape[0], body_pos.device, body_pos.dtype
    cmd_mgr = getattr(env, "command_manager", None)
    if cmd_mgr is None:
        return torch.zeros(n_envs, device=device, dtype=dtype)
    cmd = cmd_mgr.get_command(command_name)
    cmd_speed = torch.linalg.vector_norm(cmd[:, :2], dim=1)
    turning = (cmd[:, 2].abs() >= float(max_wz_rad_s)) if cmd.shape[1] >= 3 else torch.zeros(n_envs, device=device, dtype=torch.bool)
    strafing = (cmd[:, 1].abs() >= 0.20) if cmd.shape[1] >= 2 else torch.zeros(n_envs, device=device, dtype=torch.bool)
    moving_straight = (cmd_speed > float(min_cmd_mps)) & (~turning) & (~strafing)

    on_sd = _terrain_type_mask(env, STAIRS_DOWN_TERRAINS) & (~_locally_flat_ground_mask(env))
    on_su = (~on_sd) & _terrain_type_mask(env, STAIRS_UP_TERRAINS) & (~_locally_flat_ground_mask(env))
    active_any = moving_straight & (on_sd | on_su)
    if not bool(active_any.any()):
        return torch.zeros(n_envs, device=device, dtype=dtype)

    going_backward = cmd[:, 0] < -0.05
    q_all = tensor(data.joint_pos)
    jnames = getattr(robot, "joint_names", None)
    cache = _robot_cache(robot)

    # Signed calf magnitudes (X_POSE nominal +1.96 rad): [fr(+), fl(-), rr(-), rl(+)]
    c_ids = tuple(calf_asset_cfg.joint_ids)
    ckey = ("stair_direct_calf_signs_v1", c_ids, tuple(jnames) if jnames is not None else None, q_all.device, q_all.dtype)
    c_signs = cache.get(ckey)
    if c_signs is None:
        if jnames is not None and all(jnames[idx].startswith(("fr_", "fl_", "rr_", "rl_")) for idx in c_ids):
            cs = [(1.0 if jnames[idx].startswith(("fr_", "rl_")) else -1.0) for idx in c_ids]
        else:
            cs = [1.0, -1.0, -1.0, 1.0][: len(c_ids)]
        c_signs = q_all.new_tensor(cs)
        cache[ckey] = c_signs
    signed_calf = q_all[:, c_ids] * c_signs
    trail_calf = torch.where(going_backward.unsqueeze(1), signed_calf[:, 0:2], signed_calf[:, 2:4])

    # Signed thigh magnitudes (X_POSE nominal +0.93 rad): [fr(-), fl(+), rr(+), rl(-)]
    t_ids = tuple(thigh_asset_cfg.joint_ids)
    tkey = ("stair_direct_thigh_signs_v1", t_ids, tuple(jnames) if jnames is not None else None, q_all.device, q_all.dtype)
    t_signs = cache.get(tkey)
    if t_signs is None:
        if jnames is not None and all(jnames[idx].startswith(("fr_", "fl_", "rr_", "rl_")) for idx in t_ids):
            ts = [(-1.0 if jnames[idx].startswith(("fr_", "rl_")) else 1.0) for idx in t_ids]
        else:
            ts = [-1.0, 1.0, 1.0, -1.0][: len(t_ids)]
        t_signs = q_all.new_tensor(ts)
        cache[tkey] = t_signs
    signed_thigh = q_all[:, t_ids] * t_signs
    trail_thigh = torch.where(going_backward.unsqueeze(1), signed_thigh[:, 0:2], signed_thigh[:, 2:4])

    # World-frame trailing wheel lag behind trailing hip (positive = behind hip, negative = forward under belly)
    b_ids = tuple(asset_cfg.body_ids)
    hip_pos = body_pos[:, b_ids[0:4], :]
    foot_pos = body_pos[:, b_ids[8:12], :]
    root_quat = getattr(data, "root_quat_w", None)
    if root_quat is not None:
        _, _, yaw = euler_xyz_from_quat(tensor(root_quat))
        fwd_xy = torch.stack((torch.cos(yaw), torch.sin(yaw)), dim=-1).to(dtype)
    else:
        fwd_xy = torch.zeros((n_envs, 2), device=device, dtype=dtype)
        fwd_xy[:, 0] = 1.0
    dir_sign = torch.where(going_backward, -1.0, 1.0).to(dtype).unsqueeze(1)
    travel_xy = fwd_xy * dir_sign
    rel_xy = foot_pos[:, :, :2] - hip_pos[:, :, :2]
    lag = -(rel_xy * travel_xy.unsqueeze(1)).sum(dim=-1)
    trail_lag = torch.where(going_backward.unsqueeze(1), lag[:, 0:2], lag[:, 2:4])

    # 1. Uphill cost: ONLY trailing knee hyper-extension above 114 deg (ZERO front-leg touch!)
    up_exc = (trail_calf - float(up_max_rear_calf_rad)).clamp_min(0.0) / max(float(up_calf_scale_rad), 1.0e-3)
    up_cost = up_exc.square().mean(dim=1)

    # 2. Downhill cost: belly-tuck lag + flat thigh + collapsed knee (axle-mean for thigh/calf preserves alternating stride!)
    lag_def = (float(down_min_rear_lag_m) - trail_lag).clamp_min(0.0) / max(float(down_lag_scale_m), 1.0e-3)
    lag_cost = 0.50 * lag_def.square().mean(dim=1) + 0.50 * lag_def.square().amax(dim=1)
    th_def = (float(down_min_rear_thigh_rad) - trail_thigh.mean(dim=1)).clamp_min(0.0) / max(float(down_thigh_scale_rad), 1.0e-3)
    ca_def = (float(down_min_rear_calf_rad) - trail_calf.mean(dim=1)).clamp_min(0.0) / max(float(down_calf_scale_rad), 1.0e-3)
    dn_cost = 0.50 * lag_cost + 0.35 * th_def.square() + 0.25 * ca_def.square()

    # Smooth emergency shove pitch exemption on stairs_down (fades 1 -> 0 across emergency_pitch_deg .. +6 deg)
    grav_raw = getattr(data, "projected_gravity_b", None)
    if grav_raw is not None:
        g = tensor(grav_raw)
        down = (-g[:, 2]).clamp_min(1.0e-6)
        upright = down.clamp(0.0, 0.7) / 0.7
        up_cost = up_cost * upright
        dn_cost = dn_cost * upright
        if float(emergency_pitch_deg) > 0.0:
            pitch_abs = torch.atan2(g[:, 0].abs(), torch.hypot(g[:, 1], down))
            p0 = math.radians(float(emergency_pitch_deg))
            p_span = math.radians(6.0)
            em_fade = (1.0 - (pitch_abs - p0).clamp_min(0.0) / p_span).clamp(0.0, 1.0)
            dn_cost = dn_cost * em_fade

    out = torch.where(on_sd, dn_cost, torch.where(on_su, up_cost, torch.zeros_like(up_cost)))
    out = torch.where(active_any, out, torch.zeros_like(out))
    return out.clamp(max=float(max_penalty))


def _stair_turn_scale_mask(
    env,
    command_name: str,
    stair_turn_scale: float,
    stair_turn_min_cmd: float,
) -> torch.Tensor | None:
    """Return boolean mask for active stair turns (on_stairs & |cmd_wz| >= min_cmd) when relaxation is enabled."""
    if float(stair_turn_scale) == 1.0 or not (hasattr(env, "num_envs") and hasattr(env, "device")):
        return None
    cmd_mgr = getattr(env, "command_manager", None)
    get_cmd = getattr(cmd_mgr, "get_command", None) if cmd_mgr is not None else None
    if not callable(get_cmd):
        return None
    try:
        cmd = get_cmd(command_name)
    except Exception:
        return None
    if cmd is None or cmd.shape[1] < 3:
        return None
    on_stairs = _terrain_type_mask(env, STAIRS_UP_TERRAINS + STAIRS_DOWN_TERRAINS)
    return on_stairs & ((cmd[:, 2].abs() >= float(stair_turn_min_cmd)) | (cmd[:, 1].abs() >= 0.20))


def _blend_relax_scale(mult: torch.Tensor, alpha: torch.Tensor | None, target_scale: float) -> torch.Tensor:
    if alpha is None:
        return mult
    a = alpha.to(dtype=mult.dtype)
    tgt = torch.minimum(mult, torch.full_like(mult, float(target_scale)))
    return mult + a * (tgt - mult)


def _flat_pure_yaw_scale_mask(
    env,
    command_name: str,
    pure_yaw_scale: float,
) -> torch.Tensor | None:
    """Return smooth [0, 1] velocity-aware relaxation gate for flat/slope pure-yaw spins."""
    if float(pure_yaw_scale) == 1.0 or not (hasattr(env, "num_envs") and hasattr(env, "device")):
        return None
    cmd_mgr = getattr(env, "command_manager", None)
    get_cmd = getattr(cmd_mgr, "get_command", None) if cmd_mgr is not None else None
    if not callable(get_cmd):
        return None
    try:
        cmd = get_cmd(command_name)
    except Exception:
        return None
    if cmd is None or cmd.shape[1] < 3:
        return None
    on_smooth = _terrain_type_mask(env, SMOOTH_ROLLING_TERRAINS).to(dtype=cmd.dtype)
    _, alpha_yaw, _, _, _ = _omni_relax_alphas(env, command_name, dtype=cmd.dtype)
    return on_smooth * alpha_yaw


def _flat_lateral_scale_mask(
    env,
    command_name: str,
    flat_lateral_scale: float,
    min_vy: float = 0.20,
) -> torch.Tensor | None:
    """Return smooth [0, 1] velocity-aware relaxation gate for flat/slope lateral/diagonal strafing."""
    if float(flat_lateral_scale) == 1.0 or not (hasattr(env, "num_envs") and hasattr(env, "device")):
        return None
    cmd_mgr = getattr(env, "command_manager", None)
    get_cmd = getattr(cmd_mgr, "get_command", None) if cmd_mgr is not None else None
    if not callable(get_cmd):
        return None
    try:
        cmd = get_cmd(command_name)
    except Exception:
        return None
    if cmd is None or cmd.shape[1] < 2:
        return None
    on_smooth = _terrain_type_mask(env, SMOOTH_ROLLING_TERRAINS).to(dtype=cmd.dtype)
    alpha_lat, _, _, _, _ = _omni_relax_alphas(
        env, command_name,
        lat_lo=max(0.05, float(min_vy) - 0.12),
        lat_hi=max(float(min_vy), 0.12),
        dtype=cmd.dtype,
    )
    return on_smooth * alpha_lat


def _apply_leg_smoothness_scales(
    env,
    cost: torch.Tensor,
    command_name: str,
    stair_turn_scale: float,
    stair_turn_min_cmd: float,
    stairs_up_scale: float,
    flat_scale: float = 1.0,
    stairs_down_scale: float = 1.0,
    pure_yaw_scale: float = 1.0,
    flat_lateral_scale: float = 1.0,
    flat_only_scale: float | None = None,
    flat_lateral_min_vy: float = FLAT_ROLLING_LOCK_MAX_VY_MPS,
    shove_tilt_deg: float = FLAT_ROLLING_LOCK_SHOVE_TILT_DEG,
) -> torch.Tensor:
    """Apply 4-tier terrain scales (smooth flat/slopes, stairs_down, stairs_up) and turn/pure-yaw/lateral relaxation."""
    mult = torch.ones_like(cost)
    if hasattr(env, "num_envs") and hasattr(env, "device"):
        if float(flat_scale) != 1.0:
            on_smooth = _terrain_type_mask(env, SMOOTH_ROLLING_TERRAINS)
            mult = torch.where(on_smooth, torch.full_like(mult, float(flat_scale)), mult)
        on_sd = None
        if float(stairs_down_scale) != 1.0:
            on_sd = _terrain_type_mask(env, STAIRS_DOWN_TERRAINS)
            mult = torch.where(on_sd, torch.full_like(mult, float(stairs_down_scale)), mult)
        if float(stairs_up_scale) != 1.0:
            on_su = _terrain_type_mask(env, STAIRS_UP_TERRAINS)
            if on_sd is not None:
                on_su = on_su & (~on_sd)
            mult = torch.where(on_su, torch.minimum(mult, torch.full_like(mult, float(stairs_up_scale))), mult)
        if flat_only_scale is not None:
            gate = _flat_rolling_lock_gate(
                env, command_name, max_vy_mps=flat_lateral_min_vy, shove_tilt_deg=shove_tilt_deg, dtype=mult.dtype
            )
            if gate is not None:
                flat_mult = float(flat_scale) + (float(flat_only_scale) - float(flat_scale)) * gate
                mult = torch.where(gate > 0.0, flat_mult, mult)
    on_turn = _stair_turn_scale_mask(env, command_name, stair_turn_scale, stair_turn_min_cmd)
    if on_turn is not None:
        mult = torch.where(on_turn, torch.minimum(mult, torch.full_like(mult, float(stair_turn_scale))), mult)
    on_py = _flat_pure_yaw_scale_mask(env, command_name, pure_yaw_scale)
    mult = _blend_relax_scale(mult, on_py, pure_yaw_scale)
    on_lat = _flat_lateral_scale_mask(env, command_name, flat_lateral_scale)
    mult = _blend_relax_scale(mult, on_lat, flat_lateral_scale)
    return cost * mult


def leg_action_rate_l2(
    env,
    command_name: str = "base_velocity",
    num_leg_actions: int = 12,
    stair_turn_scale: float = LEG_ACTION_STAIR_TURN_SCALE,
    stair_turn_min_cmd: float = 0.25,
    stairs_up_scale: float = LEG_ACTION_RATE_STAIRS_UP_SCALE,
    flat_scale: float = LEG_ACTION_RATE_FLAT_SCALE,
    stairs_down_scale: float = LEG_ACTION_RATE_STAIRS_DOWN_SCALE,
    pure_yaw_scale: float = 1.0,
    flat_lateral_scale: float = 1.0,
    flat_only_scale: float | None = None,
    flat_lateral_min_vy: float = FLAT_ROLLING_LOCK_MAX_VY_MPS,
    shove_tilt_deg: float = FLAT_ROLLING_LOCK_SHOVE_TILT_DEG,
    max_penalty: float = LEG_ACTION_RATE_MAX_PENALTY,
) -> torch.Tensor:
    """Clipped 1st-order action-rate penalty strictly on the 12 leg actions (leaves 4 wheel actions snappy).

    Masks episode reset step (``episode_length_buf <= 1``), scales by terrain (flat/slopes, stairs_down,
    0.0x released on stairs_up to preserve explosive 24 cm touch-reflexes), and relaxes during stair turns,
    flat pure-yaw diagonal trot launches, and flat lateral/diagonal strafing.
    """
    n_legs = int(num_leg_actions)
    act = env.action_manager.action[:, :n_legs]
    prev = env.action_manager.prev_action[:, :n_legs]
    cost = (act - prev).square().sum(dim=1).clamp(max=float(max_penalty))
    cost = _apply_leg_smoothness_scales(
        env, cost, command_name, stair_turn_scale, stair_turn_min_cmd, stairs_up_scale,
        flat_scale=flat_scale, stairs_down_scale=stairs_down_scale, pure_yaw_scale=pure_yaw_scale,
        flat_lateral_scale=flat_lateral_scale,
        flat_only_scale=flat_only_scale, flat_lateral_min_vy=flat_lateral_min_vy, shove_tilt_deg=shove_tilt_deg,
    )
    ep_len = getattr(env, "episode_length_buf", None)
    if ep_len is not None:
        cost = torch.where(ep_len <= 1, 0.0, cost)
    exempt_any, _, _ = _airborne_landing_exempt_mask(env, command_name)
    if exempt_any is not None:
        cost = torch.where(exempt_any, torch.zeros_like(cost), cost)
    return cost


class LegActionSmoothnessL2(ManagerTermBase):
    """Stance-weighted 2nd-order action smoothness penalty strictly on the 12 leg actions.

    Penalizes ``||a_t - 2*a_{t-1} + a_{t-2}||^2`` grouped by leg ``[FR, FL, RR, RL] x 3``, applying
    ``stance_scale`` (1.55x) to grounded stance legs (``contact_force >= force_threshold``) and 1.0x
    to airborne swing legs, with 4-tier terrain scaling (flat/slopes, stairs_down, 0.18x on stairs_up).
    """

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.prev_prev_leg_action = torch.zeros((env.num_envs, 12), device=env.device, dtype=torch.float32)
        self._step_seen = torch.zeros(env.num_envs, device=env.device, dtype=torch.long)

    def reset(self, env_ids=None):
        ids = env_indices(env_ids, self.prev_prev_leg_action.shape[0], self.prev_prev_leg_action.device)
        self.prev_prev_leg_action[ids] = 0.0
        self._step_seen[ids] = 0

    def __call__(
        self,
        env,
        sensor_cfg=None,
        command_name: str = "base_velocity",
        force_threshold: float = 10.0,
        stance_scale: float = LEG_ACTION_SMOOTHNESS_STANCE_SCALE,
        stair_turn_scale: float = LEG_ACTION_STAIR_TURN_SCALE,
        stair_turn_min_cmd: float = 0.25,
        stairs_up_scale: float = LEG_ACTION_STAIRS_UP_SCALE,
        flat_scale: float = LEG_ACTION_SMOOTHNESS_FLAT_SCALE,
        stairs_down_scale: float = LEG_ACTION_SMOOTHNESS_STAIRS_DOWN_SCALE,
        pure_yaw_scale: float = 1.0,
        flat_lateral_scale: float = 1.0,
        flat_only_scale: float | None = None,
        flat_lateral_min_vy: float = FLAT_ROLLING_LOCK_MAX_VY_MPS,
        shove_tilt_deg: float = FLAT_ROLLING_LOCK_SHOVE_TILT_DEG,
        max_penalty: float = LEG_ACTION_SMOOTHNESS_MAX_PENALTY,
    ) -> torch.Tensor:
        a_t = env.action_manager.action[:, :12]
        a_prev = env.action_manager.prev_action[:, :12]
        if self.prev_prev_leg_action.device != a_t.device or self.prev_prev_leg_action.dtype != a_t.dtype:
            self.prev_prev_leg_action = self.prev_prev_leg_action.to(device=a_t.device, dtype=a_t.dtype)
        if self._step_seen.device != a_t.device:
            self._step_seen = self._step_seen.to(device=a_t.device)

        diff2 = a_t - 2.0 * a_prev + self.prev_prev_leg_action
        per_leg_sq = diff2.view(a_t.shape[0], 4, 3).square().sum(dim=-1)
        if sensor_cfg is not None and float(stance_scale) != 1.0:
            sensor_data = env.scene.sensors[sensor_cfg.name].data
            raw_forces = getattr(sensor_data, "net_normal_forces_w", None)
            if raw_forces is None:
                raw_forces = sensor_data.net_forces_w
            forces = tensor(raw_forces)[:, sensor_cfg.body_ids, :].norm(dim=-1)
            grounded = forces >= float(force_threshold)
            leg_weights = torch.where(grounded, float(stance_scale), 1.0).to(dtype=per_leg_sq.dtype)
            cost = (per_leg_sq * leg_weights).sum(dim=1)
        else:
            cost = per_leg_sq.sum(dim=1)

        cost = cost.clamp(max=float(max_penalty))
        cost = _apply_leg_smoothness_scales(
            env, cost, command_name, stair_turn_scale, stair_turn_min_cmd, stairs_up_scale,
            flat_scale=flat_scale, stairs_down_scale=stairs_down_scale, pure_yaw_scale=pure_yaw_scale,
            flat_lateral_scale=flat_lateral_scale,
            flat_only_scale=flat_only_scale, flat_lateral_min_vy=flat_lateral_min_vy, shove_tilt_deg=shove_tilt_deg,
        )

        valid = self._step_seen >= 2
        ep_len = getattr(env, "episode_length_buf", None)
        if ep_len is not None:
            valid = valid & (ep_len >= 3)
        self.prev_prev_leg_action.copy_(a_prev.detach())
        self._step_seen.add_(1)
        out = torch.where(valid, cost, 0.0)
        exempt_any, _, _ = _airborne_landing_exempt_mask(env, command_name)
        if exempt_any is not None:
            out = torch.where(exempt_any, torch.zeros_like(out), out)
        return out


def clipped_leg_joint_acc_l2(
    env,
    asset_cfg,
    command_name: str = "base_velocity",
    stair_turn_scale: float = LEG_ACTION_STAIR_TURN_SCALE,
    stair_turn_min_cmd: float = 0.25,
    stairs_up_scale: float = LEG_JOINT_ACC_STAIRS_UP_SCALE,
    flat_scale: float = LEG_JOINT_ACC_FLAT_SCALE,
    stairs_down_scale: float = LEG_JOINT_ACC_STAIRS_DOWN_SCALE,
    pure_yaw_scale: float = 1.0,
    flat_lateral_scale: float = 1.0,
    flat_only_scale: float | None = None,
    flat_lateral_min_vy: float = FLAT_ROLLING_LOCK_MAX_VY_MPS,
    shove_tilt_deg: float = FLAT_ROLLING_LOCK_SHOVE_TILT_DEG,
    max_penalty: float = FRESH_LEG_JOINT_ACC_MAX_PENALTY,
) -> torch.Tensor:
    """Clipped physical leg joint-acceleration L2 with 4-tier terrain scaling.

    Boosted on flat/slopes (1.40x) and stairs_down (1.40x) to eliminate swing whip and micro-vibration
    into soft graceful stepping, heavily relaxed on stairs_up (0.10x) so explosive 24 cm leg retraction
    stays free, and relaxed during active stair turns and flat pure yaw.
    """
    acc = tensor(env.scene[asset_cfg.name].data.joint_acc)[:, asset_cfg.joint_ids]
    cost = acc.square().sum(dim=1).clamp(max=float(max_penalty))
    cost = _apply_leg_smoothness_scales(
        env, cost, command_name, stair_turn_scale, stair_turn_min_cmd, stairs_up_scale,
        flat_scale=flat_scale, stairs_down_scale=stairs_down_scale, pure_yaw_scale=pure_yaw_scale,
        flat_lateral_scale=flat_lateral_scale,
        flat_only_scale=flat_only_scale, flat_lateral_min_vy=flat_lateral_min_vy, shove_tilt_deg=shove_tilt_deg,
    )
    ep_len = getattr(env, "episode_length_buf", None)
    if ep_len is not None:
        cost = torch.where(ep_len <= 1, 0.0, cost)
    exempt_any, _, _ = _airborne_landing_exempt_mask(env, command_name)
    if exempt_any is not None:
        cost = torch.where(exempt_any, torch.zeros_like(cost), cost)
    return cost


class WheelImpactRateL2(ManagerTermBase):
    """200 Hz substep positive contact force-jump (dF+/dt) guard suppressing loud landing thuds.

    Inspects the chronological sequence ``[prev_force, hist_oldest, ..., hist_newest]`` across all
    physics substeps within each control step and penalizes sudden positive wheel contact-force
    spikes above ``threshold_n`` per substep (e.g. 200 N / 5 ms = 40 kN/s). Smooth flat/slope
    rolling and cushioned landings pay zero cost; sharp 200-920 kN/s stair slams pay crisp L1+L2
    gradient. Attenuates linearly above ``emergency_pitch_deg`` so downhill shove recovery stays free.
    """

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        params = getattr(cfg, "params", None)
        scfg = params.get("sensor_cfg") if isinstance(params, dict) else None
        bids = getattr(scfg, "body_ids", None) if scfg is not None else None
        n_wheels = len(bids) if isinstance(bids, (list, tuple)) else 4
        self.prev_force = torch.zeros((env.num_envs, n_wheels), device=env.device, dtype=torch.float32)
        self._step_seen = torch.zeros(env.num_envs, device=env.device, dtype=torch.long)

    def reset(self, env_ids=None):
        ids = env_indices(env_ids, self.prev_force.shape[0], self.prev_force.device)
        self.prev_force[ids] = 0.0
        self._step_seen[ids] = 0

    def __call__(
        self,
        env,
        sensor_cfg,
        command_name: str = "base_velocity",
        threshold_n: float = WHEEL_IMPACT_RATE_THRESHOLD_N,
        scale_n: float = WHEEL_IMPACT_RATE_SCALE_N,
        l1_scale: float = WHEEL_IMPACT_RATE_L1_SCALE,
        flat_scale: float = WHEEL_IMPACT_RATE_FLAT_SCALE,
        stairs_down_scale: float = WHEEL_IMPACT_RATE_STAIRS_DOWN_SCALE,
        stairs_up_scale: float = WHEEL_IMPACT_RATE_STAIRS_UP_SCALE,
        stair_turn_scale: float = WHEEL_IMPACT_RATE_STAIR_TURN_SCALE,
        stair_turn_min_cmd: float = 0.25,
        pure_yaw_scale: float = 1.0,
        flat_lateral_scale: float = 1.0,
        emergency_pitch_deg: float = STAIRS_DOWN_EMERGENCY_PITCH_DEG,
        max_penalty: float = WHEEL_IMPACT_RATE_MAX_PENALTY,
    ) -> torch.Tensor:
        sensor_data = env.scene.sensors[sensor_cfg.name].data
        raw_hist = getattr(sensor_data, "net_normal_forces_w_history", None)
        if raw_hist is not None:
            # Newton stores contact history newest-first: flip along time dim for chronological transitions.
            f_hist = tensor(raw_hist)[:, :, sensor_cfg.body_ids, :].norm(dim=-1)
            latest_f = f_hist[:, 0, :]
            if self.prev_force.shape != latest_f.shape or self.prev_force.device != latest_f.device or self.prev_force.dtype != latest_f.dtype:
                self.prev_force = torch.zeros_like(latest_f)
            f_chrono = torch.flip(f_hist, dims=[1])
            seq = torch.cat((self.prev_force.unsqueeze(1), f_chrono), dim=1)
            peak_df = (seq[:, 1:, :] - seq[:, :-1, :]).clamp_min(0.0).amax(dim=1)
        else:
            raw_f = getattr(sensor_data, "net_normal_forces_w", None)
            if raw_f is None:
                raw_f = sensor_data.net_forces_w
            latest_f = tensor(raw_f)[:, sensor_cfg.body_ids, :].norm(dim=-1)
            if self.prev_force.shape != latest_f.shape or self.prev_force.device != latest_f.device or self.prev_force.dtype != latest_f.dtype:
                self.prev_force = torch.zeros_like(latest_f)
            peak_df = (latest_f - self.prev_force).clamp_min(0.0)

        if self._step_seen.device != latest_f.device:
            self._step_seen = self._step_seen.to(device=latest_f.device)

        u = (peak_df - float(threshold_n)).clamp_min(0.0) / max(float(scale_n), 1.0)
        per_wheel = u.square()
        if float(l1_scale) > 0.0:
            per_wheel = per_wheel + float(l1_scale) * u
        cost = per_wheel.sum(dim=1).clamp(max=float(max_penalty))

        mult = torch.ones_like(cost)
        if hasattr(env, "num_envs") and hasattr(env, "device"):
            if float(flat_scale) != 1.0:
                on_smooth = _terrain_type_mask(env, SMOOTH_ROLLING_TERRAINS)
                mult = torch.where(on_smooth, torch.full_like(mult, float(flat_scale)), mult)
            on_sd = _terrain_type_mask(env, STAIRS_DOWN_TERRAINS)
            on_su = (~on_sd) & _terrain_type_mask(env, STAIRS_UP_TERRAINS)
            if float(stairs_down_scale) != 1.0:
                mult = torch.where(on_sd, torch.full_like(mult, float(stairs_down_scale)), mult)
            if float(stairs_up_scale) != 1.0:
                mult = torch.where(on_su, torch.full_like(mult, float(stairs_up_scale)), mult)
            on_turn = _stair_turn_scale_mask(env, command_name, stair_turn_scale, stair_turn_min_cmd)
            if on_turn is not None:
                mult = torch.where(on_turn, torch.minimum(mult, torch.full_like(mult, float(stair_turn_scale))), mult)
            on_py = _flat_pure_yaw_scale_mask(env, command_name, pure_yaw_scale)
            mult = _blend_relax_scale(mult, on_py, pure_yaw_scale)
            on_lat = _flat_lateral_scale_mask(env, command_name, flat_lateral_scale)
            mult = _blend_relax_scale(mult, on_lat, flat_lateral_scale)
        cost = cost * mult

        robot = env.scene.get("robot") if isinstance(env.scene, dict) else getattr(env.scene, "robot", None)
        if robot is None:
            try:
                robot = env.scene["robot"]
            except Exception:
                robot = None
        rdata = getattr(robot, "data", None)
        grav_raw = getattr(rdata, "projected_gravity_b", None) if rdata is not None else None
        if grav_raw is not None:
            g = tensor(grav_raw)
            upright_gate = (-g[:, 2]).clamp(0.0, 0.7) / 0.7
            cost = cost * upright_gate
            if float(emergency_pitch_deg) > 0.0:
                down = (-g[:, 2]).clamp_min(1.0e-6)
                pitch = torch.atan2(g[:, 0].abs(), torch.hypot(g[:, 1], down))
                emerg_gate = (
                    1.0 - (pitch - math.radians(float(emergency_pitch_deg))).clamp_min(0.0) / math.radians(14.0)
                ).clamp(0.0, 1.0)
                cost = cost * emerg_gate

        valid = self._step_seen >= 1
        ep_len = getattr(env, "episode_length_buf", None)
        if ep_len is not None:
            valid = valid & (ep_len >= 2)
        self.prev_force.copy_(latest_f.detach())
        self._step_seen.add_(1)
        _, _, exempt_land = _airborne_landing_exempt_mask(env, command_name)
        if exempt_land is not None:
            cost = torch.where(exempt_land, torch.zeros_like(cost), cost)
        return torch.where(valid, cost, 0.0)


class LegTorqueRateL2(ManagerTermBase):
    """Active mechanical compliance penalty on leg actuator torque rate ``||tau_t - tau_{t-1}||^2``.

    Directly incentivizes active virtual-impedance yielding when wheels touch steps and melts
    high-frequency torque chopping (880-1200 Nm/s) into smooth suspension motion, while relaxing
    on upward stairs, active stair turns, spawn resets, and >40 deg downhill shove recoveries.
    """

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        params = getattr(cfg, "params", None)
        acfg = params.get("asset_cfg") if isinstance(params, dict) else None
        jids = getattr(acfg, "joint_ids", None) if acfg is not None else None
        n_jnt = len(jids) if isinstance(jids, (list, tuple)) else 12
        self.prev_torque = torch.zeros((env.num_envs, n_jnt), device=env.device, dtype=torch.float32)
        self._step_seen = torch.zeros(env.num_envs, device=env.device, dtype=torch.long)

    def reset(self, env_ids=None):
        ids = env_indices(env_ids, self.prev_torque.shape[0], self.prev_torque.device)
        self.prev_torque[ids] = 0.0
        self._step_seen[ids] = 0

    def __call__(
        self,
        env,
        asset_cfg,
        command_name: str = "base_velocity",
        stair_turn_scale: float = LEG_TORQUE_RATE_STAIR_TURN_SCALE,
        stair_turn_min_cmd: float = 0.25,
        stairs_up_scale: float = LEG_TORQUE_RATE_STAIRS_UP_SCALE,
        flat_scale: float = LEG_TORQUE_RATE_FLAT_SCALE,
        stairs_down_scale: float = LEG_TORQUE_RATE_STAIRS_DOWN_SCALE,
        pure_yaw_scale: float = 1.0,
        flat_lateral_scale: float = 1.0,
        flat_only_scale: float | None = None,
        flat_lateral_min_vy: float = FLAT_ROLLING_LOCK_MAX_VY_MPS,
        shove_tilt_deg: float = FLAT_ROLLING_LOCK_SHOVE_TILT_DEG,
        emergency_pitch_deg: float = STAIRS_DOWN_EMERGENCY_PITCH_DEG,
        max_penalty: float = LEG_TORQUE_RATE_MAX_PENALTY,
    ) -> torch.Tensor:
        data = env.scene[asset_cfg.name].data
        tau = tensor(data.applied_torque)[:, asset_cfg.joint_ids]
        if self.prev_torque.shape != tau.shape or self.prev_torque.device != tau.device or self.prev_torque.dtype != tau.dtype:
            self.prev_torque = torch.zeros_like(tau)
        if self._step_seen.device != tau.device:
            self._step_seen = self._step_seen.to(device=tau.device)

        cost = (tau - self.prev_torque).square().sum(dim=1).clamp(max=float(max_penalty))
        cost = _apply_leg_smoothness_scales(
            env, cost, command_name, stair_turn_scale, stair_turn_min_cmd, stairs_up_scale,
            flat_scale=flat_scale, stairs_down_scale=stairs_down_scale, pure_yaw_scale=pure_yaw_scale,
            flat_lateral_scale=flat_lateral_scale,
            flat_only_scale=flat_only_scale, flat_lateral_min_vy=flat_lateral_min_vy, shove_tilt_deg=shove_tilt_deg,
        )

        grav_raw = getattr(data, "projected_gravity_b", None)
        if grav_raw is not None and float(emergency_pitch_deg) > 0.0:
            g = tensor(grav_raw)
            down = (-g[:, 2]).clamp_min(1.0e-6)
            pitch = torch.atan2(g[:, 0].abs(), torch.hypot(g[:, 1], down))
            emerg_gate = (
                1.0 - (pitch - math.radians(float(emergency_pitch_deg))).clamp_min(0.0) / math.radians(14.0)
            ).clamp(0.0, 1.0)
            cost = cost * emerg_gate

        valid = self._step_seen >= 1
        ep_len = getattr(env, "episode_length_buf", None)
        if ep_len is not None:
            valid = valid & (ep_len >= 2)
        self.prev_torque.copy_(tau.detach())
        self._step_seen.add_(1)
        _, _, exempt_land = _airborne_landing_exempt_mask(env, command_name)
        if exempt_land is not None:
            cost = torch.where(exempt_land, 0.20 * cost, cost)
        return torch.where(valid, cost, 0.0)


class RampFlightAndLandingControl(ManagerTermBase):
    """Unified ramp-crest launch suppression ("飞坡压制"), mid-air stabilization, and drop-landing shock absorption.

    Active exclusively on:
      - ``ramp_jump_drop`` (launch ramps + crest drops + high-plateau cliff drops),
      - ``SLOPE_TERRAINS`` during high-speed cresting (``|cmd_vx| >= slope_min_speed_mps`` or ``|act_vx| >= slope_min_speed_mps``),
      - ``flat`` during mid-air drop-resets or post-flight (>=80 ms 4-wheel flight) landing absorption.
    Strictly 0.0 on all stairs, boxes, rough, wave, crossfall, and normal grounded flat cruising/omni/yaw/standing.
    """

    def __init__(self, cfg, env):
        super().__init__(cfg, env)

    def reset(self, env_ids=None):
        state = getattr(self._env, "_thunder_airborne_state", None)
        if state is not None:
            ids = env_indices(env_ids, state["air_time"].shape[0], state["air_time"].device)
            state["air_time"][ids] = 0.0
            state["landing_timer"][ids] = 0.0
            state["all4_air"][ids] = False
            state["in_landing"][ids] = False

    def __call__(
        self,
        env,
        asset_cfg,
        sensor_cfg,
        command_name: str = "base_velocity",
        force_threshold: float = 10.0,
        crest_max_vz_up_mps: float = RAMP_CREST_MAX_VZ_UP_MPS,
        air_tilt_deadband_deg: float = RAMP_AIR_TILT_DEADBAND_DEG,
        air_preflex_calf_delta_rad: float = RAMP_AIR_PREFLEX_CALF_DELTA_RAD,
        landing_window_s: float = RAMP_LANDING_WINDOW_S,
        landing_min_air_s: float = RAMP_LANDING_MIN_AIR_S,
        landing_impact_thresh_n: float = RAMP_LANDING_IMPACT_THRESH_N,
        landing_impact_scale_n: float = RAMP_LANDING_IMPACT_SCALE_N,
        landing_stiff_calf_max_rad: float = RAMP_LANDING_STIFF_CALF_MAX_RAD,
        gap_front_plunge_calf_margin_rad: float = RAMP_GAP_FRONT_PLUNGE_CALF_MARGIN_RAD,
        gap_front_plunge_weight: float = RAMP_GAP_FRONT_PLUNGE_WEIGHT,
        landing_rebound_vz_mps: float = RAMP_LANDING_REBOUND_VZ_MPS,
        slope_min_speed_mps: float = 1.50,
        max_penalty: float = RAMP_FLIGHT_CONTROL_MAX_PENALTY,
    ) -> torch.Tensor:
        state = _update_and_get_airborne_state(
            env,
            sensor_cfg=sensor_cfg,
            force_threshold=force_threshold,
            min_air_s=landing_min_air_s,
            landing_window_s=landing_window_s,
        )
        robot = env.scene[asset_cfg.name]
        rdata = robot.data
        q_leg = tensor(rdata.joint_pos)[:, asset_cfg.joint_ids]
        q_def = tensor(rdata.default_joint_pos)[:, asset_cfg.joint_ids]
        dev, dt = q_leg.device, q_leg.dtype
        n = q_leg.shape[0]
        if state is None:
            return torch.zeros(n, device=dev, dtype=dt)

        all4_air = state["all4_air"]
        in_landing = state["in_landing"]
        air_time = state["air_time"]
        land_timer = state["landing_timer"]
        n_gnd = state["n_gnd"]
        drop_active = state["drop_active"]
        forces_now = state["forces"].to(dtype=dt)
        gnd_w = forces_now >= float(force_threshold)

        on_ramp = _terrain_type_mask(env, RAMP_JUMP_TERRAINS)
        on_drop = _terrain_type_mask(env, DROP_LANDING_TERRAINS)
        on_slope = _terrain_type_mask(env, SLOPE_TERRAINS)
        on_flat_t = _terrain_type_mask(env, ("flat",))

        lv_b = tensor(rdata.root_lin_vel_b)
        act_vx = lv_b[:, 0].to(dtype=dt)
        lv_w_raw = getattr(rdata, "root_lin_vel_w", None)
        vz_w = tensor(lv_w_raw)[:, 2].to(dtype=dt) if lv_w_raw is not None else lv_b[:, 2].to(dtype=dt)
        wxy_sq = tensor(rdata.root_ang_vel_b)[:, :2].to(dtype=dt).square().sum(dim=1)

        fast = act_vx.abs() >= float(slope_min_speed_mps)
        cmd_mgr = getattr(env, "command_manager", None)
        if cmd_mgr is not None:
            cmd = cmd_mgr.get_command(command_name)
            if cmd is not None and cmd.shape[1] >= 1:
                fast = fast | (cmd[:, 0].abs() >= float(slope_min_speed_mps))
        fast_slope = on_slope & fast

        crest_domain = on_ramp | fast_slope
        flight_domain = on_drop | fast_slope | (on_flat_t & (drop_active | (air_time >= 0.06)))
        landing_domain = on_drop | on_slope | on_flat_t

        # Signed calf extension for canonical LEG_JOINTS order [fr, fl, rr, rl] x (hip, thigh, calf):
        # smaller signed calf = deeper knee flexion / wheel tuck; larger = straighter leg extension.
        has_calves = q_leg.shape[1] >= 12
        if has_calves:
            calf_idx = (2, 5, 8, 11)
            calf_signs = q_leg.new_tensor((1.0, -1.0, -1.0, 1.0))
            c_ext = q_leg[:, calf_idx] * calf_signs
            c_def_ext = q_def[:, calf_idx] * calf_signs
        else:
            c_ext = None
            c_def_ext = None

        # 1. Crest launch suppression ("飞坡压制"): STRICTLY active when <=2 wheels grounded (front wheels
        # unloading at ramp/slope crest!) so normal 4-wheel uphill climbing pays EXACTLY 0.0 penalty.
        vz_up_exc = (vz_w - float(crest_max_vz_up_mps)).clamp_min(0.0)
        crest_cost = torch.where(
            n_gnd <= 2,
            3.0 * vz_up_exc.square() + 0.80 * wxy_sq,
            torch.zeros_like(wxy_sq),
        )

        # 1b. Single-axle chasm-gap anti-plunge guard (ATEC 35-40 cm gap breakthrough):
        # Strictly on RAMP_JUMP_TERRAINS when front axle (FR & FL) goes airborne while rear axle (RR or RL)
        # is still driving at >=1.20 m/s: penalize front-calf downward extension past (c_def - margin) so
        # unloaded front wheels tuck lightly up above the far chasm lip instead of plunging into the void!
        if has_calves and gnd_w.shape[1] >= 4 and float(gap_front_plunge_calf_margin_rad) >= 0.0:
            front_air_rear_gnd = on_ramp & (~gnd_w[:, 0]) & (~gnd_w[:, 1]) & (gnd_w[:, 2] | gnd_w[:, 3]) & (act_vx >= 1.20)
            plunge_lim = c_def_ext[:, :2] - float(gap_front_plunge_calf_margin_rad)
            plunge_exc = (c_ext[:, :2] - plunge_lim).clamp_min(0.0)
            gap_plunge_cost = torch.where(
                front_air_rear_gnd,
                float(gap_front_plunge_weight) * plunge_exc.square().sum(dim=1),
                torch.zeros_like(wxy_sq),
            )
        else:
            gap_plunge_cost = torch.zeros_like(wxy_sq)

        # 2. Mid-air attitude & exact-IK pre-cushioned ready-to-absorb cat-crouch posture during 4-wheel flight.
        grav_raw = getattr(rdata, "projected_gravity_b", None)
        if grav_raw is not None:
            g = tensor(grav_raw)
            tilt = torch.atan2(torch.hypot(g[:, 0], g[:, 1]), (-g[:, 2]).clamp_min(1.0e-6))
            tilt_exc = (tilt - math.radians(float(air_tilt_deadband_deg))).clamp_min(0.0) / math.radians(20.0)
            air_tilt_cost = 7.0 * tilt_exc.square()
            land_tilt_exc = (tilt - math.radians(22.0)).clamp_min(0.0) / math.radians(20.0)
            land_tilt_cost = 4.0 * land_tilt_exc.square()
        else:
            air_tilt_cost = torch.zeros_like(wxy_sq)
            land_tilt_cost = torch.zeros_like(wxy_sq)
        if has_calves and float(air_preflex_calf_delta_rad) > 0.0:
            q_air_tgt = q_def.clone()
            falling = (vz_w < -0.60).unsqueeze(1)
            preflex_calf = float(air_preflex_calf_delta_rad) * calf_signs.unsqueeze(0)
            preflex_thigh = (0.45 * float(air_preflex_calf_delta_rad)) * calf_signs.unsqueeze(0)
            thigh_idx = (1, 4, 7, 10)
            q_air_tgt[:, calf_idx] = torch.where(falling, q_def[:, calf_idx] - preflex_calf, q_def[:, calf_idx])
            q_air_tgt[:, thigh_idx] = torch.where(falling, q_def[:, thigh_idx] + preflex_thigh, q_def[:, thigh_idx])
            air_pose_cost = 8.0 * (q_leg - q_air_tgt).square().mean(dim=1)
        else:
            air_pose_cost = 4.0 * (q_leg - q_def).square().mean(dim=1)
        air_cost = air_tilt_cost + air_pose_cost + 0.60 * wxy_sq

        # 3. Post-flight active deep-knee compliant landing shock absorption:
        # unsaturated C1 Huber peak wheel impact + active stiff-knee flexion guide + anti-rebound + nose-dive guard.
        sdata = env.scene.sensors[sensor_cfg.name].data
        raw_hist = getattr(sdata, "net_normal_forces_w_history", None)
        if raw_hist is not None:
            peak_f = tensor(raw_hist)[:, :, sensor_cfg.body_ids, :].norm(dim=-1).amax(dim=1).to(dtype=dt)
        else:
            peak_f = forces_now
        r_load = _robot_load_scale(env, robot, dev, dt)
        if r_load is not None:
            imp_thr = float(landing_impact_thresh_n) * r_load.unsqueeze(1)
            imp_sc = (float(landing_impact_scale_n) * r_load).clamp_min(1.0).unsqueeze(1)
            absorb_thr = 550.0 * r_load
        else:
            imp_thr = float(landing_impact_thresh_n)
            imp_sc = max(float(landing_impact_scale_n), 1.0)
            absorb_thr = 550.0
        u_imp = (peak_f - imp_thr).clamp_min(0.0) / imp_sc
        imp_huber = torch.where(u_imp <= 1.0, u_imp.square(), 2.0 * u_imp - 1.0).sum(dim=1)
        if has_calves and float(landing_stiff_calf_max_rad) > 0.0:
            # During initial impact absorption (first ~0.23 s of landing window OR any >550*load N wheel impact),
            # strongly penalize rigid straight knees (> landing_stiff_calf_max_rad) so PD target yields smoothly to absorb energy.
            in_absorb_phase = (peak_f.amax(dim=1) > absorb_thr) | ((land_timer > 0.22) & (drop_active | on_drop))
            stiff_exc = (c_ext - float(landing_stiff_calf_max_rad)).clamp_min(0.0)
            stiff_knee_cost = torch.where(in_absorb_phase, 24.0 * stiff_exc.square().mean(dim=1), torch.zeros_like(wxy_sq))
        else:
            stiff_knee_cost = torch.zeros_like(wxy_sq)
        reb_exc = ((vz_w - float(landing_rebound_vz_mps)).clamp_min(0.0) / 0.50).square()
        land_cost = imp_huber + stiff_knee_cost + 4.5 * reb_exc + 0.50 * wxy_sq + land_tilt_cost

        total = (
            torch.where(crest_domain, crest_cost, torch.zeros_like(wxy_sq))
            + gap_plunge_cost
            + torch.where(flight_domain & all4_air, air_cost, torch.zeros_like(wxy_sq))
            + torch.where(landing_domain & in_landing, land_cost, torch.zeros_like(wxy_sq))
        ).clamp(max=float(max_penalty))
        ep_len = getattr(env, "episode_length_buf", None)
        if ep_len is not None:
            total = torch.where(ep_len <= 0, torch.zeros_like(total), total)
        return total
