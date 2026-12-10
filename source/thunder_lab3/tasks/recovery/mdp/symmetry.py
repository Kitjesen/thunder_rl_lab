"""Exact sagittal mirror augmentation for Thunder-Recovery-v0 (num_aug=2, exact_equivariance=False).

CRITICAL: Fall recovery MUST keep exact_equivariance=False at inference so dead-center supine
states (roll = 180 deg, g_y = 0) can cleanly break left/right symmetry and roll over instead of
canceling left and right roll torques to zero (Buridan's-ass deadlock).
"""
from __future__ import annotations

import torch
try:
    from go2_rl_lab.utils.symmetry import Go2Symmetry
except ModuleNotFoundError:  # pragma: no cover - local CPU unit tests without upstream go2_rl_lab on sys.path
    class Go2Symmetry:  # type: ignore[no-redef]
        pass

from thunder_lab3.tasks.thunder.mdp.privileged import JOINTS, tensor
from ..config import (
    RECOVERY_ACTION_PERM_16,
    RECOVERY_ACTOR_OBS_DIM,
    RECOVERY_BODY_CONTACT_PERM_13,
    RECOVERY_CRITIC_DIM,
    RECOVERY_FOOT_PERM_4,
    RECOVERY_FRAME_DIM,
    RECOVERY_FRAME_PERM_50,
    RECOVERY_FRAME_SIGN_50,
    RECOVERY_GAIN_PERM_16,
    RECOVERY_HEIGHT_SCAN_DIM,
    RECOVERY_HISTORY_LEN,
)

_SYM_CACHE: dict[tuple, tuple[torch.Tensor, ...]] = {}


def build_critic_perm_and_sign(height_perm: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Build flat 335-D gather indices and sign multipliers for recovery critic reflection."""
    if height_perm.shape != (RECOVERY_HEIGHT_SCAN_DIM,):
        raise ValueError(f"Expected {RECOVERY_HEIGHT_SCAN_DIM} height ray indices, got {tuple(height_perm.shape)}")
    hp = [int(i) for i in height_perm.tolist()]
    perm_list = [
        0, 1, 2,                                                 # 0..3   root_lin_vel_b
        3, 4, 5,                                                 # 3..6   root_ang_vel_b
        6, 7, 8,                                                 # 6..9   projected_gravity_b
        *(9 + i for i in RECOVERY_ACTION_PERM_16[:12]),          # 9..21  leg_pos_rel (12)
        *(21 + i for i in RECOVERY_ACTION_PERM_16),              # 21..37 joint_vel (16)
        *(37 + i for i in RECOVERY_ACTION_PERM_16),              # 37..53 prev_actions (16)
        *(53 + i for i in hp),                                   # 53..240 height_scan (187)
        240,                                                     # 240..241 base_height_rel (1)
        241, 242, 243, 244,                                      # 241..245 body_mass_ratios (4)
        *(245 + i for i in RECOVERY_GAIN_PERM_16[:12]),          # 245..257 kp (12)
        *(257 + i for i in RECOVERY_GAIN_PERM_16),               # 257..273 kd (16)
        273, 274,                                                # 273..275 wheel_material (2)
        *(275 + i for i in RECOVERY_ACTION_PERM_16),             # 275..291 joint_acc (16)
        *(291 + i for i in RECOVERY_ACTION_PERM_16),             # 291..307 applied_torque (16)
        *(307 + i for i in RECOVERY_FOOT_PERM_4),                # 307..311 wheel_normal_force (4)
        *(311 + i for i in RECOVERY_FOOT_PERM_4),                # 311..315 wheel_contact_flags (4)
        *(315 + i for i in RECOVERY_BODY_CONTACT_PERM_13),       # 315..328 body_contact_flags (13)
        *(328 + i for i in RECOVERY_FOOT_PERM_4),                # 328..332 leg_horiz_shear (4)
        332, 333, 334,                                           # 332..335 base_contact_summary (3)
    ]
    sign_list = [
        1.0, -1.0, 1.0,                                          # root_lin_vel_b
        -1.0, 1.0, -1.0,                                         # root_ang_vel_b
        1.0, -1.0, 1.0,                                          # projected_gravity_b
        *((-1.0,) * 12),                                         # leg_pos_rel
        *((-1.0,) * 16),                                         # joint_vel
        *((-1.0,) * 16),                                         # prev_actions
        *((1.0,) * RECOVERY_HEIGHT_SCAN_DIM),                    # height_scan
        1.0,                                                     # base_height_rel
        1.0, 1.0, 1.0, 1.0,                                      # body_mass_ratios
        *((1.0,) * 12),                                          # kp
        *((1.0,) * 16),                                          # kd
        1.0, 1.0,                                                # wheel_material
        *((-1.0,) * 16),                                         # joint_acc
        *((-1.0,) * 16),                                         # applied_torque
        *((1.0,) * 4),                                           # wheel_normal_force
        *((1.0,) * 4),                                           # wheel_contact_flags
        *((1.0,) * 13),                                          # body_contact_flags
        *((1.0,) * 4),                                           # leg_horiz_shear
        1.0, 1.0, 1.0,                                           # base_contact_summary
    ]
    assert len(perm_list) == RECOVERY_CRITIC_DIM and len(sign_list) == RECOVERY_CRITIC_DIM
    dev = height_perm.device
    with torch.inference_mode(False):
        return (
            torch.tensor(perm_list, dtype=torch.long, device=dev),
            torch.tensor(sign_list, dtype=torch.float32, device=dev),
        )


def _cached_joint_perm(device: torch.device) -> torch.Tensor:
    key = ("rec_joint_perm", device)
    cached = _SYM_CACHE.get(key)
    if cached is None:
        with torch.inference_mode(False):
            cached = (torch.tensor(RECOVERY_ACTION_PERM_16, dtype=torch.long, device=device),)
        _SYM_CACHE[key] = cached
    return cached[0]


def _cached_frame_tables(device: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
    key = ("rec_frame_50", device, dtype)
    cached = _SYM_CACHE.get(key)
    if cached is None:
        with torch.inference_mode(False):
            cached = (
                torch.tensor(RECOVERY_FRAME_PERM_50, dtype=torch.long, device=device),
                torch.tensor(RECOVERY_FRAME_SIGN_50, dtype=dtype, device=device),
            )
        _SYM_CACHE[key] = cached
    return cached[0], cached[1]


class ThunderRecoverySymmetryMapper:
    def __init__(self, env):
        base = getattr(env, "unwrapped", env)
        robot = base.scene["robot"]
        ids = [robot.joint_names.index(name) for name in JOINTS]
        defaults = tensor(robot.data.default_joint_pos)[..., ids[:12]]
        if not torch.allclose(defaults, -defaults[..., list(RECOVERY_ACTION_PERM_16[:12])], atol=1e-7, rtol=0.0):
            raise ValueError("Signed Thunder recovery symmetry requires mirrored default leg angles")
        sensor = base.scene["height_scanner"]
        starts, directions = tensor(sensor.ray_starts), tensor(sensor.ray_directions)
        if starts.ndim == 3:
            starts, directions = starts[0], directions[0]
        if len(starts) != RECOVERY_HEIGHT_SCAN_DIM:
            raise ValueError(f"Recovery critic requires {RECOVERY_HEIGHT_SCAN_DIM} height rays, got {len(starts)}")
        from thunder_lab3.tasks.thunder.mdp.symmetry import reflected_ray_indices

        height_perm = reflected_ray_indices(starts, directions)
        self._critic_perm, self._critic_sign = build_critic_perm_and_sign(height_perm)

    @staticmethod
    def reverse_joints(value: torch.Tensor) -> torch.Tensor:
        if value.shape[-1] != 16:
            raise ValueError("Thunder requires 16 actions/joint vectors")
        return -value.index_select(-1, _cached_joint_perm(value.device))

    @staticmethod
    def permute_joints(value: torch.Tensor) -> torch.Tensor:
        if value.shape[-1] != 16:
            raise ValueError("Thunder requires 16 action standard deviations")
        return value.index_select(-1, _cached_joint_perm(value.device))

    def reverse_frame(self, value: torch.Tensor) -> torch.Tensor:
        if value.shape[-1] != RECOVERY_FRAME_DIM:
            raise ValueError(f"Recovery actor frame must contain {RECOVERY_FRAME_DIM} values")
        perm, sign = _cached_frame_tables(value.device, value.dtype)
        return value.index_select(-1, perm) * sign

    def reverse_policy_history(self, value: torch.Tensor) -> torch.Tensor:
        if value.shape[-1] != RECOVERY_ACTOR_OBS_DIM:
            raise ValueError(f"Recovery policy history must be {RECOVERY_ACTOR_OBS_DIM} values")
        return self.reverse_frame(
            value.reshape(*value.shape[:-1], RECOVERY_HISTORY_LEN, RECOVERY_FRAME_DIM)
        ).reshape_as(value)

    def reverse_critic(self, value: torch.Tensor) -> torch.Tensor:
        if value.shape[-1] != RECOVERY_CRITIC_DIM:
            raise ValueError(f"Recovery critic must contain {RECOVERY_CRITIC_DIM} values")
        perm = self._critic_perm.to(value.device)
        sign = self._critic_sign.to(device=value.device, dtype=value.dtype)
        return value.index_select(-1, perm) * sign

    def reverse_obs(self, obs):
        result = obs.clone()
        for key, value in obs.items():
            if key == "policy":
                result[key] = self.reverse_policy_history(value)
            elif key == "single_obs":
                result[key] = self.reverse_frame(value)
            elif key == "critic":
                result[key] = self.reverse_critic(value)
            else:
                raise ValueError("Unknown Thunder recovery observation group: " + key)
        return result

    def data_augmentation(self, obs, actions):
        return (
            torch.cat([obs, self.reverse_obs(obs)], dim=0),
            torch.cat([actions, self.reverse_joints(actions)], dim=0),
        )


def compute_conditional_mirror_mask(
    obs_batch,
    *,
    supine_gz_threshold: float = 0.35,
    supine_gy_deadband: float | None = None,
) -> torch.Tensor:
    """Return True for states safe to sagittal-mirror (side/bridge/prone/standing), False for supine (g_z > 0.35).

    Disabling mirroring across the entire supine back-shell band (>110 deg, incl. the +-158..167 deg resting ridge)
    eliminates mirror-averaged zero-torque deadlocks while keeping 100% L/R symmetry for side/bridge/prone/standing!
    """
    if "critic" in obs_batch:
        critic = obs_batch["critic"]
        g_y = critic[:, 7]
        g_z = critic[:, 8]
    elif "policy" in obs_batch:
        pol = obs_batch["policy"]
        g_y = pol[:, -RECOVERY_FRAME_DIM + 4]
        g_z = pol[:, -RECOVERY_FRAME_DIM + 5]
    else:
        single = obs_batch["single_obs"]
        g_y = single[:, 4]
        g_z = single[:, 5]
    supine_block = g_z > float(supine_gz_threshold)
    if supine_gy_deadband is not None:
        supine_block = supine_block & (g_y.abs() < float(supine_gy_deadband))
    return ~supine_block


class ThunderRecoverySymmetry(Go2Symmetry):
    """Conditional sagittal mirror augmentation (num_aug=2, exact_equivariance=False) for BOTH PPO & Student MoE.

    Mirrors side/bridge/prone/standing AND tilted/wedged supine (|g_y| >= 0.18, e.g. against stairs/curbs/boxes)
    so the policy fluently rolls BOTH left and right when blocked on either side, while keeping dead-center
    flat supine (g_z > 0.35 & |g_y| < 0.18, ~170..180 deg) un-mirrored to prevent Buridan's-ass deadlock.
    """

    def __init__(self, env, *, supine_gz_threshold: float = 0.35, supine_gy_deadband: float | None = 0.18):
        self.mapper = ThunderRecoverySymmetryMapper(env)
        self.num_aug = 2
        self.exact_equivariance = False
        self.supine_gz_threshold = float(supine_gz_threshold)
        cfg = getattr(getattr(env, "unwrapped", env), "cfg", None)
        if cfg is not None and hasattr(cfg, "recovery_supine_gy_deadband"):
            db = getattr(cfg, "recovery_supine_gy_deadband")
            self.supine_gy_deadband = None if db is None else float(db)
        else:
            self.supine_gy_deadband = None if supine_gy_deadband is None else float(supine_gy_deadband)

    def augment_student_pair(
        self,
        obs_batch,
        actor_raw: torch.Tensor,
        critic_raw: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply identical conditional supine mask to Student MoE latent distillation (no supine mirror leak!)."""
        mirror_mask = compute_conditional_mirror_mask(
            obs_batch,
            supine_gz_threshold=self.supine_gz_threshold,
            supine_gy_deadband=self.supine_gy_deadband,
        )
        m_col = mirror_mask.unsqueeze(-1)
        rev_actor = self.mapper.reverse_policy_history(actor_raw)
        rev_critic = self.mapper.reverse_critic(critic_raw)
        sel_actor = torch.where(m_col, rev_actor, actor_raw)
        sel_critic = torch.where(m_col, rev_critic, critic_raw)
        return (
            torch.cat((actor_raw, sel_actor), dim=0),
            torch.cat((critic_raw, sel_critic), dim=0),
        )

    def augment_segment(
        self,
        obs_batch,
        actions_batch: torch.Tensor,
        old_mu_batch: torch.Tensor,
        old_sigma_batch: torch.Tensor,
    ):
        mirror_mask = compute_conditional_mirror_mask(
            obs_batch,
            supine_gz_threshold=self.supine_gz_threshold,
            supine_gy_deadband=self.supine_gy_deadband,
        )
        m_col = mirror_mask.unsqueeze(-1)
        rev_obs = self.mapper.reverse_obs(obs_batch)
        sel_obs = obs_batch.clone()
        for key in obs_batch.keys():
            sel_obs[key] = torch.where(m_col, rev_obs[key], obs_batch[key])
        sel_act = torch.where(m_col, self.mapper.reverse_joints(actions_batch), actions_batch)
        sel_mu = torch.where(m_col, self.mapper.reverse_joints(old_mu_batch), old_mu_batch)
        sel_sigma = torch.where(m_col, self.mapper.permute_joints(old_sigma_batch), old_sigma_batch)
        return (
            torch.cat([obs_batch, sel_obs], dim=0),
            torch.cat([actions_batch, sel_act], dim=0),
            torch.cat([old_mu_batch, sel_mu], dim=0),
            torch.cat([old_sigma_batch, sel_sigma], dim=0),
        )
