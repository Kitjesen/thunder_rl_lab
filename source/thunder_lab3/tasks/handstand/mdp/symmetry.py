"""Exact sagittal symmetry for Thunder-Handstand-Spin-v0 (v2: 54-D actor, 132-D critic, 16 actions).

Under Left <-> Right reflection:
  - v_fwd unchanged, v_lat negated, w_spin negated (CW <-> CCW), handstand_cmd unchanged
  - All 16 joints permuted via JOINT_PERM and negated (verified against thunder_v5.urdf axes)
"""
from __future__ import annotations

import torch
from go2_rl_lab.utils.symmetry import Go2Symmetry

from thunder_lab3.tasks.thunder.mdp.privileged import JOINTS, tensor
from thunder_lab3.tasks.thunder.mdp.symmetry import FOOT_PERM, GAIN_PERM, JOINT_PERM
from ..config import HANDSTAND_ACTOR_OBS_DIM, HANDSTAND_CRITIC_DIM, HANDSTAND_FRAME_DIM, HANDSTAND_HISTORY_LEN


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
        return -value[..., list(JOINT_PERM)]

    @staticmethod
    def permute_joints(value: torch.Tensor) -> torch.Tensor:
        if value.shape[-1] != 16:
            raise ValueError("Thunder requires 16 action standard deviations")
        return value[..., list(JOINT_PERM)]

    @staticmethod
    def _cmd_signs(ref: torch.Tensor) -> torch.Tensor:
        # [v_fwd, v_lat, w_spin, handstand_cmd]
        return ref.new_tensor([1.0, -1.0, -1.0, 1.0])

    def reverse_frame(self, value: torch.Tensor) -> torch.Tensor:
        if value.shape[-1] != HANDSTAND_FRAME_DIM:
            raise ValueError(f"Handstand actor frame must contain {HANDSTAND_FRAME_DIM} values")
        return torch.cat(
            (
                value[..., 0:3] * value.new_tensor([-1.0, 1.0, -1.0]),   # root_ang_vel_b (3)
                value[..., 3:6] * value.new_tensor([1.0, -1.0, 1.0]),    # projected_gravity_b (3)
                value[..., 6:10] * self._cmd_signs(value),               # commands (4)
                -value[..., 10:22][..., list(JOINT_PERM[:12])],          # leg_pos (12)
                self.reverse_joints(value[..., 22:38]),                  # joint_vel (16)
                self.reverse_joints(value[..., 38:54]),                  # prev_actions (16)
            ),
            dim=-1,
        )

    def reverse_critic(self, value: torch.Tensor) -> torch.Tensor:
        if value.shape[-1] != HANDSTAND_CRITIC_DIM:
            raise ValueError(f"Handstand critic must contain {HANDSTAND_CRITIC_DIM} values")
        return torch.cat(
            (
                value[..., 0:3] * value.new_tensor([1.0, -1.0, 1.0]),       # root_lin_vel_b (3)
                value[..., 3:6] * value.new_tensor([-1.0, 1.0, -1.0]),      # root_ang_vel_b (3)
                value[..., 6:9] * value.new_tensor([1.0, -1.0, 1.0]),       # projected_gravity_b (3)
                value[..., 9:13] * self._cmd_signs(value),                  # commands (4)
                -value[..., 13:25][..., list(JOINT_PERM[:12])],             # leg_pos (12)
                self.reverse_joints(value[..., 25:41]),                     # joint_vel (16)
                self.reverse_joints(value[..., 41:57]),                     # prev_actions (16)
                value[..., 57:58],                                          # base_height_w (1)
                value[..., 58:60] * value.new_tensor([1.0, -1.0]),          # com_offset [fwd, lat] (2)
                value[..., 60:62][..., [1, 0]],                             # rear_wheel_heights [RR, RL] -> [RL, RR]
                value[..., 62:74][..., list(GAIN_PERM[:12])],               # kp (12)
                value[..., 74:90][..., list(GAIN_PERM)],                    # kd (16)
                value[..., 90:92],                                          # wheel_material (2)
                self.reverse_joints(value[..., 92:108]),                    # joint_acc (16)
                self.reverse_joints(value[..., 108:124]),                   # applied_torque (16)
                value[..., 124:128][..., list(FOOT_PERM)],                  # wheel_normal_force (4)
                value[..., 128:132][..., list(FOOT_PERM)],                  # wheel_contact_flags (4)
            ),
            dim=-1,
        )

    def reverse_obs(self, obs):
        result = obs.clone()
        for key, value in obs.items():
            if key == "policy":
                if value.shape[-1] != HANDSTAND_ACTOR_OBS_DIM:
                    raise ValueError(f"Handstand policy history must be {HANDSTAND_ACTOR_OBS_DIM} values")
                result[key] = self.reverse_frame(
                    value.reshape(*value.shape[:-1], HANDSTAND_HISTORY_LEN, HANDSTAND_FRAME_DIM)
                ).reshape_as(value)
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
    """Exact 16-action sagittal symmetry wrapper for Thunder-Handstand-Spin-v0 MoE-CTS."""

    def __init__(self, env):
        self.mapper = ThunderHandstandSymmetryMapper(env)
        self.num_aug = 2
