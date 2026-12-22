"""Sagittal Left <-> Right symmetry for Thunder-BodyHeight-v0 (54-D frame / 540-D policy / 310-D critic).

Under Left <-> Right reflection:
  - cmd_vel: (+vx, -vy, -wz)
  - cmd_height: (+h_cmd)  [invariant]
  - all 16 joints & actions: JOINT_PERM with sign -1.0 (verified against thunder_v5.urdf axes)
  - 187-ray height scan: reflected bijectively across y = 0
"""
from __future__ import annotations

import torch
from go2_rl_lab.utils.symmetry import Go2Symmetry

from thunder_lab3.tasks.thunder.config import SYMMETRY_MIRROR_PLANAR_TOL_M
from thunder_lab3.tasks.thunder.mdp.privileged import JOINTS, tensor
from thunder_lab3.tasks.thunder.mdp.symmetry import (
    FOOT_PERM,
    GAIN_PERM,
    JOINT_PERM,
    reflected_ray_indices,
)
from ..config import (
    BODYHEIGHT_ACTOR_OBS_DIM,
    BODYHEIGHT_CRITIC_DIM,
    BODYHEIGHT_FRAME_DIM,
    BODYHEIGHT_HISTORY_LEN,
)


class BodyHeightSymmetryMapper:
    critic_dim = BODYHEIGHT_CRITIC_DIM

    def __init__(self, env):
        base = getattr(env, "unwrapped", env)
        robot = base.scene["robot"]
        ids = [robot.joint_names.index(name) for name in JOINTS]
        defaults = tensor(robot.data.default_joint_pos)[..., ids[:12]]
        if not torch.allclose(defaults, -defaults[..., list(JOINT_PERM[:12])], atol=1e-7, rtol=0.0):
            raise ValueError("Signed Thunder body-height symmetry requires mirrored X-pose default leg angles")
        sensor = base.scene["height_scanner"]
        starts, directions = tensor(sensor.ray_starts), tensor(sensor.ray_directions)
        if starts.ndim == 3:
            starts, directions = starts[0], directions[0]
        if len(starts) != 187:
            raise ValueError("Thunder 310-value bodyheight critic requires its 187-ray height scan")
        self.height_perm = reflected_ray_indices(starts, directions)
        xy = starts[:, :2].detach().to("cpu", dtype=torch.float32)
        design = torch.cat([xy, torch.ones((xy.shape[0], 1), dtype=torch.float32)], dim=-1)
        self._plane_basis_cpu, _ = torch.linalg.qr(design, mode="reduced")

        # 54-D actor frame: omega(3), gravity(3), cmd_vel(3), cmd_height(1), leg_q(12), joint_dq(16), prev_act(16)
        self._frame_perm_cpu = torch.tensor(
            [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
            + [10 + i for i in JOINT_PERM[:12]]
            + [22 + i for i in JOINT_PERM]
            + [38 + i for i in JOINT_PERM],
            dtype=torch.long,
        )
        self._frame_sign_cpu = torch.tensor(
            [-1.0, 1.0, -1.0, 1.0, -1.0, 1.0, 1.0, -1.0, -1.0, 1.0] + [-1.0] * 44,
            dtype=torch.float32,
        )
        h_cpu = self.height_perm.detach().to("cpu", dtype=torch.long).tolist()
        # 310-D critic: core(57) + height(187) + kp(12) + kd(16) + mat(2) + acc(16) + tau(16) + fn(4)
        self._critic_perm_cpu = torch.tensor(
            [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
            + [13 + i for i in JOINT_PERM[:12]]
            + [25 + i for i in JOINT_PERM]
            + [41 + i for i in JOINT_PERM]
            + [57 + i for i in h_cpu]
            + [244 + i for i in GAIN_PERM[:12]]
            + [256 + i for i in GAIN_PERM]
            + [272, 273]
            + [274 + i for i in JOINT_PERM]
            + [290 + i for i in JOINT_PERM]
            + [306 + i for i in FOOT_PERM],
            dtype=torch.long,
        )
        self._critic_sign_cpu = torch.tensor(
            [1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, 1.0, -1.0, -1.0, 1.0]
            + [-1.0] * 44
            + [1.0] * (187 + 12 + 16 + 2)
            + [-1.0] * 32
            + [1.0] * 4,
            dtype=torch.float32,
        )
        self._cache: dict[tuple, tuple[torch.Tensor, ...]] = {}

    def _tensors(self, device, dtype):
        key = (device, dtype)
        cached = self._cache.get(key)
        if cached is None:
            cached = (
                torch.tensor(JOINT_PERM, device=device, dtype=torch.long),
                self._frame_perm_cpu.to(device=device),
                self._frame_sign_cpu.to(device=device, dtype=dtype),
                self._critic_perm_cpu.to(device=device),
                self._critic_sign_cpu.to(device=device, dtype=dtype),
                self._plane_basis_cpu.to(device=device, dtype=dtype),
            )
            self._cache[key] = cached
        return cached

    def planar_mask(self, critic_obs: torch.Tensor, tol_m: float = SYMMETRY_MIRROR_PLANAR_TOL_M) -> torch.Tensor:
        """Return 1.0 on planar terrain (flat/slopes/crossfall) and 0.0 on rough/waves/thresholds."""
        if critic_obs.shape[-1] != BODYHEIGHT_CRITIC_DIM:
            raise ValueError(f"BodyHeight planar_mask requires {BODYHEIGHT_CRITIC_DIM}-value critic observations")
        height = critic_obs[..., 57:244]
        q_basis = self._tensors(height.device, height.dtype)[5]
        residual = height - (height @ q_basis) @ q_basis.transpose(0, 1)
        return (residual.abs().max(dim=-1).values <= float(tol_m)).to(dtype=height.dtype)

    def reverse_joints(self, value: torch.Tensor) -> torch.Tensor:
        if value.shape[-1] != 16:
            raise ValueError("Thunder requires 16 actions/joint vectors")
        joint_perm = self._tensors(value.device, value.dtype)[0]
        return -value.index_select(-1, joint_perm)

    def permute_joints(self, value: torch.Tensor) -> torch.Tensor:
        if value.shape[-1] != 16:
            raise ValueError("Thunder requires 16 action standard deviations")
        joint_perm = self._tensors(value.device, value.dtype)[0]
        return value.index_select(-1, joint_perm)

    def reverse_frame(self, value: torch.Tensor) -> torch.Tensor:
        if value.shape[-1] != BODYHEIGHT_FRAME_DIM:
            raise ValueError(f"BodyHeight actor frame must contain {BODYHEIGHT_FRAME_DIM} values")
        _, f_perm, f_sign, _, _, _ = self._tensors(value.device, value.dtype)
        return value.index_select(-1, f_perm) * f_sign

    def reverse_critic(self, value: torch.Tensor) -> torch.Tensor:
        if value.shape[-1] != BODYHEIGHT_CRITIC_DIM:
            raise ValueError(f"BodyHeight critic must contain {BODYHEIGHT_CRITIC_DIM} values")
        _, _, _, c_perm, c_sign, _ = self._tensors(value.device, value.dtype)
        return value.index_select(-1, c_perm) * c_sign

    def reverse_obs(self, obs):
        result = obs.clone()
        for key, value in obs.items():
            if key == "policy":
                if value.shape[-1] != BODYHEIGHT_ACTOR_OBS_DIM:
                    raise ValueError(f"BodyHeight policy history must be {BODYHEIGHT_ACTOR_OBS_DIM} values")
                result[key] = self.reverse_frame(
                    value.reshape(*value.shape[:-1], BODYHEIGHT_HISTORY_LEN, BODYHEIGHT_FRAME_DIM)
                ).reshape_as(value)
            elif key == "single_obs":
                result[key] = self.reverse_frame(value)
            elif key == "critic":
                result[key] = self.reverse_critic(value)
            else:
                raise ValueError("Unknown BodyHeight observation group: " + key)
        return result

    def data_augmentation(self, obs, actions):
        return torch.cat([obs, self.reverse_obs(obs)], dim=0), torch.cat([actions, self.reverse_joints(actions)], dim=0)


class BodyHeightSymmetry(Go2Symmetry):
    """16-action sagittal symmetry wrapper for Thunder-BodyHeight-v0."""

    def __init__(self, env):
        self.mapper = BodyHeightSymmetryMapper(env)
        self.num_aug = 2
