"""Thunder-specific sagittal reflection for pinned RSL's segmented CTS batches.

The signed permutation follows this URDF's axes, including all four wheels.
It is an involution of observation/action coordinates, not proof of equal returns:
the shipped link origins, mass distribution and base inertia are not exactly
mirror-symmetric. Mirrored PPO samples therefore impose an approximate prior.
"""
import torch

from go2_rl_lab.utils.symmetry import Go2Symmetry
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

        hp = self.height_perm.tolist()
        self._joint_perm_cpu = torch.tensor(JOINT_PERM, dtype=torch.long)
        frame_idx = (
            [0, 1, 2, 3, 4, 5, 6, 7, 8]
            + [9 + p for p in JOINT_PERM[:12]]
            + [21 + p for p in JOINT_PERM]
            + [37 + p for p in JOINT_PERM]
        )
        frame_sgn = [-1., 1., -1., 1., -1., 1., 1., -1., -1.] + [-1.] * 44
        self._frame_perm_cpu = torch.tensor(frame_idx, dtype=torch.long)
        self._frame_sgn_cpu = torch.tensor(frame_sgn, dtype=torch.float32)

        policy_idx = []
        for f in range(10):
            base_off = f * 53
            policy_idx.extend([base_off + i for i in frame_idx])
        self._policy_perm_cpu = torch.tensor(policy_idx, dtype=torch.long)
        self._policy_sgn_cpu = self._frame_sgn_cpu.repeat(10)

        critic_idx = (
            list(range(12))
            + [12 + p for p in JOINT_PERM[:12]]
            + [24 + p for p in JOINT_PERM]
            + [40 + p for p in JOINT_PERM]
            + [56 + p for p in hp]
            + [243 + p for p in GAIN_PERM[:12]]
            + [255 + p for p in GAIN_PERM]
            + [271, 272]
            + [273 + p for p in JOINT_PERM]
            + [289 + p for p in JOINT_PERM]
            + [305 + p for p in FOOT_PERM]
        )
        critic_sgn = (
            [1., -1., 1., -1., 1., -1., 1., -1., 1., 1., -1., -1.]
            + [-1.] * 44
            + [1.] * 187
            + [1.] * 12
            + [1.] * 16
            + [1., 1.]
            + [-1.] * 32
            + [1.] * 4
        )
        self._critic_perm_cpu = torch.tensor(critic_idx, dtype=torch.long)
        self._critic_sgn_cpu = torch.tensor(critic_sgn, dtype=torch.float32)
        self._dev_tables: dict[tuple[torch.device, torch.dtype], dict[str, torch.Tensor]] = {}

    def _tables(self, device: torch.device, dtype: torch.dtype) -> dict[str, torch.Tensor]:
        key = (device, dtype)
        tbl = self._dev_tables.get(key)
        if tbl is None:
            tbl = {
                "joint_perm": self._joint_perm_cpu.to(device=device),
                "frame_perm": self._frame_perm_cpu.to(device=device),
                "frame_sgn": self._frame_sgn_cpu.to(device=device, dtype=dtype),
                "policy_perm": self._policy_perm_cpu.to(device=device),
                "policy_sgn": self._policy_sgn_cpu.to(device=device, dtype=dtype),
                "critic_perm": self._critic_perm_cpu.to(device=device),
                "critic_sgn": self._critic_sgn_cpu.to(device=device, dtype=dtype),
            }
            self._dev_tables[key] = tbl
        return tbl

    def reverse_joints(self, value):
        if value.shape[-1] != 16:
            raise ValueError("Thunder requires 16 actions/joint vectors")
        # Axial velocity/torque reflection and opposite paired motor conventions
        # require a minus sign for hip, thigh, calf AND wheel joints.
        return -value.index_select(-1, self._tables(value.device, value.dtype)["joint_perm"])

    def permute_joints(self, value):
        if value.shape[-1] != 16:
            raise ValueError("Thunder requires 16 action standard deviations")
        return value.index_select(-1, self._tables(value.device, value.dtype)["joint_perm"])

    def reverse_frame(self, value):
        if value.shape[-1] != 53:
            raise ValueError("Thunder actor frame must contain 53 values")
        tbl = self._tables(value.device, value.dtype)
        return value.index_select(-1, tbl["frame_perm"]) * tbl["frame_sgn"]

    def reverse_critic(self, value):
        if value.shape[-1] != 309:
            raise ValueError("Thunder critic must contain 309 values")
        tbl = self._tables(value.device, value.dtype)
        return value.index_select(-1, tbl["critic_perm"]) * tbl["critic_sgn"]

    def reverse_obs(self, obs):
        mapped = {}
        for key, value in obs.items():
            tbl = self._tables(value.device, value.dtype)
            if key == "policy":
                if value.shape[-1] != 530:
                    raise ValueError("Thunder policy history must be 10 frame-major frames")
                mapped[key] = value.index_select(-1, tbl["policy_perm"]) * tbl["policy_sgn"]
            elif key == "single_obs":
                if value.shape[-1] != 53:
                    raise ValueError("Thunder actor frame must contain 53 values")
                mapped[key] = value.index_select(-1, tbl["frame_perm"]) * tbl["frame_sgn"]
            elif key == "critic":
                if value.shape[-1] != 309:
                    raise ValueError("Thunder critic must contain 309 values")
                mapped[key] = value.index_select(-1, tbl["critic_perm"]) * tbl["critic_sgn"]
            else:
                raise ValueError("Unknown Thunder observation group: " + key)
        if hasattr(obs, "batch_size"):
            return type(obs)(mapped, batch_size=obs.batch_size, device=obs.device)
        return type(obs)(mapped)

    def data_augmentation(self, obs, actions):
        return torch.cat([obs,self.reverse_obs(obs)],dim=0),torch.cat([actions,self.reverse_joints(actions)],dim=0)


class ThunderSymmetry(Go2Symmetry):
    """Reuse only upstream batch ordering/duplication, never its 12-action mapping."""
    def __init__(self, env):
        self.mapper = ThunderSymmetryMapper(env)
        self.num_aug = 2
