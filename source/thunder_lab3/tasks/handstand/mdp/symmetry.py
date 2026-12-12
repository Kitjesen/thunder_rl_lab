"""Exact sagittal symmetry for Thunder-Handstand-Spin-v0 (v3.1: vectorized GPU lookup + exact equivariance).

Under Left <-> Right reflection:
  - v_fwd unchanged, v_lat negated, w_spin negated (CW <-> CCW), handstand_cmd unchanged
  - All 16 joints permuted via JOINT_PERM and negated (verified against thunder_v5.urdf axes)
"""
from __future__ import annotations

import torch
from go2_rl_lab.utils.symmetry import Go2Symmetry

from thunder_lab3.tasks.thunder.mdp.privileged import JOINTS, tensor
from thunder_lab3.tasks.thunder.mdp.symmetry import FOOT_PERM, GAIN_PERM, JOINT_PERM
from ..config import (
    HANDSTAND_ACTOR_OBS_DIM,
    HANDSTAND_CRITIC_DIM,
    HANDSTAND_FRAME_DIM,
    HANDSTAND_FRAME_PERM_54,
    HANDSTAND_FRAME_SIGN_54,
    HANDSTAND_HISTORY_LEN,
)

# Precomputed flat gather indices and sign multipliers for 54-D actor frame and 132-D critic frame.
# Eliminates 25+ slice/cat/new_tensor host-to-device allocations on every PPO minibatch and rollout step.
FRAME_PERM_54: tuple[int, ...] = HANDSTAND_FRAME_PERM_54
FRAME_SIGN_54: tuple[float, ...] = HANDSTAND_FRAME_SIGN_54
CRITIC_PERM_132: tuple[int, ...] = (
    0, 1, 2,                                  # root_lin_vel_b (3)
    3, 4, 5,                                  # root_ang_vel_b (3)
    6, 7, 8,                                  # projected_gravity_b (3)
    9, 10, 11, 12,                            # commands (4)
    *(13 + i for i in JOINT_PERM[:12]),       # leg_pos (12)
    *(25 + i for i in JOINT_PERM),            # joint_vel (16)
    *(41 + i for i in JOINT_PERM),            # prev_actions (16)
    57,                                       # base_height_w (1)
    58, 59,                                   # com_offset [fwd, lat] (2)
    61, 60,                                   # rear_wheel_heights [RR, RL] -> [RL, RR]
    *(62 + i for i in GAIN_PERM[:12]),        # kp (12)
    *(74 + i for i in GAIN_PERM),             # kd (16)
    90, 91,                                   # wheel_material (2)
    *(92 + i for i in JOINT_PERM),            # joint_acc (16)
    *(108 + i for i in JOINT_PERM),           # applied_torque (16)
    *(124 + i for i in FOOT_PERM),            # wheel_normal_force (4)
    *(128 + i for i in FOOT_PERM),            # wheel_contact_flags (4)
)
CRITIC_SIGN_132: tuple[float, ...] = (
    1.0, -1.0, 1.0,                           # root_lin_vel_b
    -1.0, 1.0, -1.0,                          # root_ang_vel_b
    1.0, -1.0, 1.0,                           # projected_gravity_b
    1.0, -1.0, -1.0, 1.0,                     # commands
    *((-1.0,) * 12),                          # leg_pos
    *((-1.0,) * 16),                          # joint_vel
    *((-1.0,) * 16),                          # prev_actions
    1.0,                                      # base_height_w
    1.0, -1.0,                                # com_offset [fwd, lat]
    1.0, 1.0,                                 # rear_wheel_heights
    *((1.0,) * 12),                           # kp
    *((1.0,) * 16),                           # kd
    1.0, 1.0,                                 # wheel_material
    *((-1.0,) * 16),                          # joint_acc
    *((-1.0,) * 16),                          # applied_torque
    *((1.0,) * 4),                            # wheel_normal_force
    *((1.0,) * 4),                            # wheel_contact_flags
)

_SYM_CACHE: dict[tuple, tuple[torch.Tensor, ...]] = {}


def _cached_joint_perm(device: torch.device) -> torch.Tensor:
    key = ("joint_perm", device)
    cached = _SYM_CACHE.get(key)
    if cached is None:
        with torch.inference_mode(False):
            cached = (torch.tensor(JOINT_PERM, dtype=torch.long, device=device),)
        _SYM_CACHE[key] = cached
    return cached[0]


def _cached_frame_tables(device: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
    key = ("frame_54", device, dtype)
    cached = _SYM_CACHE.get(key)
    if cached is None:
        with torch.inference_mode(False):
            cached = (
                torch.tensor(FRAME_PERM_54, dtype=torch.long, device=device),
                torch.tensor(FRAME_SIGN_54, dtype=dtype, device=device),
            )
        _SYM_CACHE[key] = cached
    return cached[0], cached[1]


def _cached_critic_tables(device: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
    key = ("critic_132", device, dtype)
    cached = _SYM_CACHE.get(key)
    if cached is None:
        with torch.inference_mode(False):
            cached = (
                torch.tensor(CRITIC_PERM_132, dtype=torch.long, device=device),
                torch.tensor(CRITIC_SIGN_132, dtype=dtype, device=device),
            )
        _SYM_CACHE[key] = cached
    return cached[0], cached[1]


class ThunderHandstandSymmetryMapper:
    def __init__(self, env):
        base = getattr(env, "unwrapped", env)
        robot = base.scene["robot"]
        ids = [robot.joint_names.index(name) for name in JOINTS]
        defaults = tensor(robot.data.default_joint_pos)[..., ids[:12]]
        if not torch.allclose(defaults, -defaults[..., list(JOINT_PERM[:12])], atol=1e-7, rtol=0.0):
            raise ValueError("Signed Thunder handstand symmetry requires mirrored default leg angles")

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
        if value.shape[-1] != HANDSTAND_FRAME_DIM:
            raise ValueError(f"Handstand actor frame must contain {HANDSTAND_FRAME_DIM} values")
        perm, sign = _cached_frame_tables(value.device, value.dtype)
        return value.index_select(-1, perm) * sign

    def reverse_policy_history(self, value: torch.Tensor) -> torch.Tensor:
        if value.shape[-1] != HANDSTAND_ACTOR_OBS_DIM:
            raise ValueError(f"Handstand policy history must be {HANDSTAND_ACTOR_OBS_DIM} values")
        return self.reverse_frame(
            value.reshape(*value.shape[:-1], HANDSTAND_HISTORY_LEN, HANDSTAND_FRAME_DIM)
        ).reshape_as(value)

    def reverse_critic(self, value: torch.Tensor) -> torch.Tensor:
        if value.shape[-1] != HANDSTAND_CRITIC_DIM:
            raise ValueError(f"Handstand critic must contain {HANDSTAND_CRITIC_DIM} values")
        perm, sign = _cached_critic_tables(value.device, value.dtype)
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
                raise ValueError("Unknown Thunder handstand observation group: " + key)
        return result

    def data_augmentation(self, obs, actions):
        return (
            torch.cat([obs, self.reverse_obs(obs)], dim=0),
            torch.cat([actions, self.reverse_joints(actions)], dim=0),
        )


class ThunderHandstandSymmetry(Go2Symmetry):
    """Exact 16-action sagittal symmetry wrapper with built-in exact policy equivariance for Handstand v3.1."""

    def __init__(self, env):
        self.mapper = ThunderHandstandSymmetryMapper(env)
        self.num_aug = 2
        self.exact_equivariance = True
