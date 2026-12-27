"""Thunder-specific sagittal reflection for pinned RSL's segmented CTS batches.

The signed permutation follows this URDF's axes, including all four wheels.
It is an involution of observation/action coordinates, not proof of equal returns:
the shipped link origins, mass distribution and base inertia are not exactly
mirror-symmetric. Mirrored PPO samples therefore impose an approximate prior.
"""
import torch

from go2_rl_lab.utils.symmetry import Go2Symmetry
from ..config import (
    SYMMETRY_MIRROR_MIN_LAT_MPS,
    SYMMETRY_MIRROR_MIN_SPEED_MPS,
    SYMMETRY_MIRROR_MIN_YAW_RAD_S,
    SYMMETRY_MIRROR_PLANAR_TOL_M,
)
from .privileged import JOINTS, tensor


JOINT_PERM = (3,4,5,0,1,2,9,10,11,6,7,8,13,12,15,14)
FOOT_PERM = (1,0,3,2)
GAIN_PERM = (1,0,3,2,5,4,7,6,9,8,11,10,13,12,15,14)


def reflected_ray_indices(starts, directions=None, tolerance=1e-6):
    """Resolve the actual local scan coordinates rather than assuming grid ordering."""
    if starts.ndim != 2 or starts.shape[1] != 3 or not torch.isfinite(starts).all():
        raise ValueError("Expected finite local ray starts [rays,3]")
    reflected = starts*starts.new_tensor([1.,-1.,1.])
    distance = torch.cdist(reflected, starts, compute_mode="donot_use_mm_for_euclid_dist")
    error, indices = distance.min(dim=1)
    if (error > tolerance).any() or indices.unique().numel() != len(starts):
        raise ValueError("Height scan is not bijectively symmetric")
    if not torch.equal(indices[indices], torch.arange(len(starts), device=starts.device)):
        raise ValueError("Height scan reflection is not an involution")
    if directions is not None:
        if directions.shape != starts.shape or not torch.isfinite(directions).all():
            raise ValueError("Expected finite directions matching local ray starts")
        if not torch.allclose(directions[indices], directions*directions.new_tensor([1.,-1.,1.]), atol=tolerance, rtol=0.):
            raise ValueError("Height ray directions are not sagittally symmetric")
    return indices


class ThunderSymmetryMapper:
    def __init__(self, env):
        base = getattr(env, "unwrapped", env)
        robot = base.scene["robot"]
        ids = [robot.joint_names.index(name) for name in JOINTS]
        defaults = tensor(robot.data.default_joint_pos)[..., ids[:12]]
        if not torch.allclose(defaults, -defaults[...,list(JOINT_PERM[:12])], atol=1e-7, rtol=0.):
            raise ValueError("Signed Thunder symmetry requires mirrored default leg angles")
        sensor = base.scene["height_scanner"]
        starts, directions = tensor(sensor.ray_starts), tensor(sensor.ray_directions)
        if starts.ndim == 3:
            starts, directions = starts[0], directions[0]
        if len(starts) != 187:
            raise ValueError("Thunder 309-value critic requires its 187-ray height scan")
        self.height_perm = reflected_ray_indices(starts, directions)
        xy = starts[:, :2].detach().to("cpu", dtype=torch.float32)
        design = torch.cat([xy, torch.ones((xy.shape[0], 1), dtype=torch.float32)], dim=-1)
        self._plane_basis_cpu, _ = torch.linalg.qr(design, mode="reduced")
        self._frame_perm_cpu = torch.tensor(
            [0, 1, 2, 3, 4, 5, 6, 7, 8]
            + [9 + i for i in JOINT_PERM[:12]]
            + [21 + i for i in JOINT_PERM]
            + [37 + i for i in JOINT_PERM],
            dtype=torch.long,
        )
        self._frame_sign_cpu = torch.tensor(
            [-1., 1., -1., 1., -1., 1., 1., -1., -1.] + [-1.] * 44,
            dtype=torch.float32,
        )
        h_cpu = self.height_perm.detach().to("cpu", dtype=torch.long).tolist()
        self._critic_perm_cpu = torch.tensor(
            [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]
            + [12 + i for i in JOINT_PERM[:12]]
            + [24 + i for i in JOINT_PERM]
            + [40 + i for i in JOINT_PERM]
            + [56 + i for i in h_cpu]
            + [243 + i for i in GAIN_PERM[:12]]
            + [255 + i for i in GAIN_PERM]
            + [271, 272]
            + [273 + i for i in JOINT_PERM]
            + [289 + i for i in JOINT_PERM]
            + [305 + i for i in FOOT_PERM],
            dtype=torch.long,
        )
        self._critic_sign_cpu = torch.tensor(
            [1., -1., 1., -1., 1., -1., 1., -1., 1., 1., -1., -1.]
            + [-1.] * 44
            + [1.] * (187 + 12 + 16 + 2)
            + [-1.] * 32
            + [1.] * 4,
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

    def planar_mask(
        self,
        critic_obs: torch.Tensor,
        tol_m: float = SYMMETRY_MIRROR_PLANAR_TOL_M,
        min_speed_mps: float = SYMMETRY_MIRROR_MIN_SPEED_MPS,
        min_yaw_rad_s: float = SYMMETRY_MIRROR_MIN_YAW_RAD_S,
        min_lat_mps: float = SYMMETRY_MIRROR_MIN_LAT_MPS,
    ) -> torch.Tensor:
        """Return 1.0 on planar terrain with |cmd_vx|>=min_speed, |cmd_wz|>=min_yaw, or |cmd_vy|>=min_lat, and 0.0 on stairs."""
        if critic_obs.shape[-1] != 309:
            raise ValueError("Thunder planar_mask requires 309-value critic observations")
        height = critic_obs[..., 56:243]
        q_basis = self._tensors(height.device, height.dtype)[5]
        residual = height - (height @ q_basis) @ q_basis.transpose(0, 1)
        is_planar = residual.abs().max(dim=-1).values <= float(tol_m)
        if float(min_speed_mps) > 0.0:
            # critic_obs[..., 9:12] is unscaled (cmd_vx, cmd_vy, cmd_wz); all three magnitudes are
            # strictly invariant under sagittal reflection. Thresholds 1.15 m/s (> max stair 1.0),
            # 1.45 rad/s (> max stair 1.40), and 0.55 m/s (> max stair 0.50) give 0% stair leakage
            # while enforcing exact +-wz and +-vy symmetry across pure yaw, lateral strafe, & diagonals.
            cmd_pass = critic_obs[..., 9].abs() >= float(min_speed_mps)
            if float(min_yaw_rad_s) > 0.0:
                cmd_pass = cmd_pass | (critic_obs[..., 11].abs() >= float(min_yaw_rad_s))
                # v0.0.19u: Mirror pure spot-yaw (vx~0, vy~0, |wz|>=0.20) on planar ground so +-0.3..+-1.4 rad/s
                # has exact L/R symmetry (kills one-sided +0.3..+0.6 freeze & diagonal lift asymmetry, 0% stair-turn leakage!).
                pure_yaw_planar = (
                    (critic_obs[..., 9].abs() < 0.08)
                    & (critic_obs[..., 10].abs() < 0.08)
                    & (critic_obs[..., 11].abs() >= 0.20)
                )
                cmd_pass = cmd_pass | pure_yaw_planar
            if float(min_lat_mps) > 0.0:
                cmd_pass = cmd_pass | (critic_obs[..., 10].abs() >= float(min_lat_mps))
            is_planar = is_planar & cmd_pass
        return is_planar.to(dtype=height.dtype)

    def reverse_joints(self, value):
        if value.shape[-1] != 16:
            raise ValueError("Thunder requires 16 actions/joint vectors")
        # Axial velocity/torque reflection and opposite paired motor conventions
        # require a minus sign for hip, thigh, calf AND wheel joints.
        joint_perm = self._tensors(value.device, value.dtype)[0]
        return -value.index_select(-1, joint_perm)

    def permute_joints(self, value):
        if value.shape[-1] != 16:
            raise ValueError("Thunder requires 16 action standard deviations")
        joint_perm = self._tensors(value.device, value.dtype)[0]
        return value.index_select(-1, joint_perm)

    def reverse_frame(self, value):
        if value.shape[-1] != 53:
            raise ValueError("Thunder actor frame must contain 53 values")
        _, f_perm, f_sign, _, _, _ = self._tensors(value.device, value.dtype)
        return value.index_select(-1, f_perm) * f_sign

    def reverse_critic(self, value):
        if value.shape[-1] != 309:
            raise ValueError("Thunder critic must contain 309 values")
        _, _, _, c_perm, c_sign, _ = self._tensors(value.device, value.dtype)
        return value.index_select(-1, c_perm) * c_sign

    def reverse_obs(self, obs):
        result = obs.clone()
        for key,value in obs.items():
            if key == "policy":
                if value.shape[-1] != 530:
                    raise ValueError("Thunder policy history must be 10 frame-major frames")
                result[key] = self.reverse_frame(value.reshape(*value.shape[:-1],10,53)).reshape_as(value)
            elif key == "single_obs":
                result[key] = self.reverse_frame(value)
            elif key == "critic":
                result[key] = self.reverse_critic(value)
            else:
                raise ValueError("Unknown Thunder observation group: " + key)
        return result

    def data_augmentation(self, obs, actions):
        return torch.cat([obs,self.reverse_obs(obs)],dim=0),torch.cat([actions,self.reverse_joints(actions)],dim=0)


class ThunderSymmetry(Go2Symmetry):
    """Reuse only upstream batch ordering/duplication, never its 12-action mapping."""
    def __init__(self, env):
        self.mapper = ThunderSymmetryMapper(env)
        self.num_aug = 2
