"""Exact sagittal L/R mirror symmetry involution for Thunder V5 16-DoF AME-2 Vision policies.

Pure PyTorch (zero Isaac Lab dependencies) so involution and equivariance tests run offline.
"""
from __future__ import annotations

import torch
from tensordict import TensorDict

# Exact Thunder V5 signed joint/action permutation (FR<->FL, RR<->RL; all 16 signs negate under sagittal mirror)
JOINT_PERM = (3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8, 13, 12, 15, 14)
# Actuator gain layout: [fr_h, fl_h, rr_h, rl_h, fr_t, fl_t, rr_t, rl_t, fr_c, fl_c, rr_c, rl_c, fr_f, fl_f, rr_f, rl_f]
GAIN_PERM = (1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12, 15, 14)

# Canonical 17-body contact order for the AME-2 Asymmetric MoE Critic
CRITIC_CONTACT_BODIES: tuple[str, ...] = (
    "base_link",
    "fr_hip_link", "fr_thigh_Link", "fr_calf_Link", "fr_foot_Link",
    "fl_hip_Link", "fl_thigh_Link", "fl_calf_Link", "fl_foot_Link",
    "rr_hip_Link", "rr_thigh_Link", "rr_calf_Link", "rr_foot_Link",
    "rl_hip_Link", "rl_thigh_Link", "rl_calf_Link", "rl_foot_Link",
)
# Exact FR<->FL, RR<->RL permutation for CRITIC_CONTACT_BODIES
CONTACT_PERM = (0, 5, 6, 7, 8, 1, 2, 3, 4, 13, 14, 15, 16, 9, 10, 11, 12)


class ThunderVisionSymmetry:
    """Sagittal reflection augmentation for AME-2 Teacher PPO and Student PPO_IL."""

    def __init__(self, env=None) -> None:
        del env
        self.num_aug = 2

        # Teacher prop (56): lin_vel(3) + ang_vel(3) + grav(3) + cmd(3) + leg_q(12) + dq(16) + act(16)
        self._teacher_perm_cpu = torch.tensor(
            [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]
            + [12 + i for i in JOINT_PERM[:12]]
            + [24 + i for i in JOINT_PERM]
            + [40 + i for i in JOINT_PERM],
            dtype=torch.long,
        )
        self._teacher_sign_cpu = torch.tensor(
            [1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, 1.0, -1.0, -1.0] + [-1.0] * 44,
            dtype=torch.float32,
        )

        # Student per-step history (50): ang_vel(3) + grav(3) + leg_q(12) + dq(16) + act(16)
        self._hist_perm_cpu = torch.tensor(
            [0, 1, 2, 3, 4, 5]
            + [6 + i for i in JOINT_PERM[:12]]
            + [18 + i for i in JOINT_PERM]
            + [34 + i for i in JOINT_PERM],
            dtype=torch.long,
        )
        self._hist_sign_cpu = torch.tensor(
            [-1.0, 1.0, -1.0, 1.0, -1.0, 1.0] + [-1.0] * 44,
            dtype=torch.float32,
        )

        # Critic prop (118): teacher_prop(56) + kp(12) + kd(16) + wheel_mat(2) + acc(16) + torque(16)
        self._critic_perm_cpu = torch.tensor(
            self._teacher_perm_cpu.tolist()
            + [56 + i for i in GAIN_PERM[:12]]
            + [68 + i for i in GAIN_PERM]
            + [84, 85]
            + [86 + i for i in JOINT_PERM]
            + [102 + i for i in JOINT_PERM],
            dtype=torch.long,
        )
        self._critic_sign_cpu = torch.tensor(
            self._teacher_sign_cpu.tolist()
            + [1.0] * (12 + 16 + 2)
            + [-1.0] * 32,
            dtype=torch.float32,
        )
        self._joint_perm_cpu = torch.tensor(JOINT_PERM, dtype=torch.long)
        self._contact_perm_cpu = torch.tensor(CONTACT_PERM, dtype=torch.long)
        self._cmd_sign_cpu = torch.tensor([1.0, -1.0, -1.0], dtype=torch.float32)
        self._cache: dict[tuple, dict[str, torch.Tensor]] = {}

    def _dev(self, device: torch.device, dtype: torch.dtype) -> dict[str, torch.Tensor]:
        key = (device, dtype)
        cached = self._cache.get(key)
        if cached is None:
            cached = {
                "joint_perm": self._joint_perm_cpu.to(device=device),
                "contact_perm": self._contact_perm_cpu.to(device=device),
                "teacher_perm": self._teacher_perm_cpu.to(device=device),
                "teacher_sign": self._teacher_sign_cpu.to(device=device, dtype=dtype),
                "hist_perm": self._hist_perm_cpu.to(device=device),
                "hist_sign": self._hist_sign_cpu.to(device=device, dtype=dtype),
                "critic_perm": self._critic_perm_cpu.to(device=device),
                "critic_sign": self._critic_sign_cpu.to(device=device, dtype=dtype),
                "cmd_sign": self._cmd_sign_cpu.to(device=device, dtype=dtype),
            }
            self._cache[key] = cached
        return cached

    def flip_actions(self, actions: torch.Tensor) -> torch.Tensor:
        if actions.shape[-1] != 16:
            raise ValueError(f"Expected 16 Thunder actions, got {actions.shape[-1]}")
        perm = self._dev(actions.device, actions.dtype)["joint_perm"]
        return -actions.index_select(-1, perm)

    def permute_stds(self, stds: torch.Tensor) -> torch.Tensor:
        if stds.shape[-1] != 16:
            raise ValueError(f"Expected 16 action stds, got {stds.shape[-1]}")
        perm = self._dev(stds.device, stds.dtype)["joint_perm"]
        return stds.index_select(-1, perm)

    @staticmethod
    def flip_map(map_grid: torch.Tensor) -> torch.Tensor:
        """Mirror ``(B, L, W, C)`` elevation map across y=0: flip W axis and negate y channel [..., 1]."""
        if map_grid.ndim != 4 or map_grid.shape[-1] < 3:
            raise ValueError(f"Expected 4D elevation map (B, L, W, C>=3), got {tuple(map_grid.shape)}")
        flipped = torch.flip(map_grid, dims=(2,)).clone()
        flipped[..., 1].neg_()
        return flipped

    def flip_obs(self, obs: TensorDict, *, critic_only: bool = False) -> TensorDict:
        out = obs.clone()
        for key, val in obs.items():
            d = self._dev(val.device, val.dtype)
            if key == "critic_prop":
                out[key] = val.index_select(-1, d["critic_perm"]) * d["critic_sign"]
            elif key == "critic_contacts":
                out[key] = val.index_select(-1, d["contact_perm"])
            elif key == "critic_mapping":
                out[key] = self.flip_map(val)
            elif critic_only:
                continue
            elif key == "teacher_prop":
                out[key] = val.index_select(-1, d["teacher_perm"]) * d["teacher_sign"]
            elif key == "teacher_mapping":
                out[key] = self.flip_map(val)
            elif key == "neural_map":
                out[key] = self.flip_map(val)
            elif key == "student_prop_hist":
                out[key] = val.index_select(-1, d["hist_perm"]) * d["hist_sign"]
            elif key == "student_cmds":
                out[key] = val * d["cmd_sign"]
        return out

    def augment_critic_batch(
        self,
        obs: TensorDict,
        target_values: torch.Tensor,
        returns: torch.Tensor,
    ) -> tuple[TensorDict, torch.Tensor, torch.Tensor]:
        mirrored = self.flip_obs(obs, critic_only=True)
        return (
            torch.cat([obs, mirrored], dim=0),
            torch.cat([target_values, target_values], dim=0),
            torch.cat([returns, returns], dim=0),
        )

    def augment_batch(
        self,
        obs: TensorDict,
        actions: torch.Tensor,
        target_values: torch.Tensor,
        advantages: torch.Tensor,
        returns: torch.Tensor,
        old_log_prob: torch.Tensor,
        old_mu: torch.Tensor,
        old_sigma: torch.Tensor,
    ):
        mirrored_obs = self.flip_obs(obs, critic_only=False)
        return (
            torch.cat([obs, mirrored_obs], dim=0),
            torch.cat([actions, self.flip_actions(actions)], dim=0),
            torch.cat([target_values, target_values], dim=0),
            torch.cat([advantages, advantages], dim=0),
            torch.cat([returns, returns], dim=0),
            torch.cat([old_log_prob, old_log_prob], dim=0),
            torch.cat([old_mu, self.flip_actions(old_mu)], dim=0),
            torch.cat([old_sigma, self.permute_stds(old_sigma)], dim=0),
        )
