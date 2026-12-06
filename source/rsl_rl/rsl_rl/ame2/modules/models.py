"""AME-2 Attention-Based Map Encoder, LSIO Student Encoder, Asymmetric MoE Critic & Actor-Critic.

Implements ETH Zurich RSL's full-spec AME-2 (Zhang et al., IEEE T-RO 2026) adapted to
Thunder V5 (16-DoF wheel-leg, joystick velocity commands ``(vx, vy, wz)``):
- Actor: parallel FC(coords+data) + 2x 5x5 CNN -> local_proj(96) + global_pool(64) ->
  full ``MLP_512`` prop_encoder / query_mlp / action_head + 32-head explicit cross-attention
  (immune to Blackwell sm_120 cuDNN bugs and bit-identical under TorchScript & ONNX opset 17).
- Critic: full spatial-preserving 16-expert ``MLP_512`` Mixture-of-Experts with ``MLP_512``
  router over ``[critic_height_flat, critic_prop, critic_contacts]`` (2D Linear matrices per
  expert so Muon orthogonalizes every expert & router weight cleanly).
"""
from __future__ import annotations

import math
from typing import Iterable, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from tensordict import TensorDict
from torch.distributions import Normal


def _make_mlp(in_dim: int, out_dim: int, hidden_dims: tuple[int, ...] = (512, 512)) -> nn.Sequential:
    """Build an ELU MLP matching official AME-2 ``MLP_512`` when ``hidden_dims=(512, 512)``."""
    layers: list[nn.Module] = []
    cur = int(in_dim)
    for h in hidden_dims:
        layers.append(nn.Linear(cur, int(h)))
        layers.append(nn.ELU())
        cur = int(h)
    layers.append(nn.Linear(cur, int(out_dim)))
    return nn.Sequential(*layers)


class ExplicitSingleQueryMHA(nn.Module):
    """Single-query multi-head cross-attention using explicit fp32/bf16 matmuls.

    Avoids Blackwell sm_120 fused-SDPA backward faults and exports cleanly to ONNX opset 17
    and TorchScript without ``sdpa_kernel`` context managers.
    """

    def __init__(self, embed_dim: int, num_heads: int) -> None:
        super().__init__()
        if embed_dim % num_heads != 0:
            raise ValueError(f"embed_dim ({embed_dim}) must be divisible by num_heads ({num_heads})")
        self.embed_dim = int(embed_dim)
        self.num_heads = int(num_heads)
        self.head_dim = self.embed_dim // self.num_heads
        self.scale = 1.0 / math.sqrt(float(self.head_dim))

        self.q_proj = nn.Linear(self.embed_dim, self.embed_dim)
        self.k_proj = nn.Linear(self.embed_dim, self.embed_dim)
        self.v_proj = nn.Linear(self.embed_dim, self.embed_dim)
        self.out_proj = nn.Linear(self.embed_dim, self.embed_dim)

    def forward(
        self,
        query: torch.Tensor,
        kv: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Cross-attend ``query: (B, 1, D)`` over ``kv: (B, N, D)``.

        Returns ``(attn_out: (B, D), mean_head_weights: (B, N))``.
        """
        b, n, _ = kv.shape
        q = self.q_proj(query).view(b, 1, self.num_heads, self.head_dim).transpose(1, 2)  # (B, H, 1, dh)
        k = self.k_proj(kv).view(b, n, self.num_heads, self.head_dim).transpose(1, 2)     # (B, H, N, dh)
        v = self.v_proj(kv).view(b, n, self.num_heads, self.head_dim).transpose(1, 2)     # (B, H, N, dh)

        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale                        # (B, H, 1, N)
        weights = F.softmax(scores, dim=-1)                                               # (B, H, 1, N)
        context = torch.matmul(weights, v)                                                # (B, H, 1, dh)
        merged = context.transpose(1, 2).reshape(b, self.embed_dim)                       # (B, D)
        out = self.out_proj(merged)
        mean_weights = weights.squeeze(2).mean(dim=1)                                     # (B, N)
        return out, mean_weights


class AME2MapEncoder(nn.Module):
    """Official AME-2 map encoder: parallel FC(coords+data) + 5x5 CNN(data) -> GlobalPool + 32-head MHA.

    Map layout: ``(B, L, W, d_map)`` where channels ``[0, 1]`` are normalized ``(x, y)``
    coordinates and channels ``[2:]`` are ``[z_rel]`` (teacher, ``d_map=3``) or
    ``[z_rel, uncertainty]`` (student, ``d_map=4``).
    """

    def __init__(
        self,
        d_map: int,
        d_prop_emb: int = 128,
        d_local: int = 96,
        d_global: int = 64,
        num_heads: int = 32,
        query_hidden_dims: tuple[int, ...] = (512, 512),
    ) -> None:
        super().__init__()
        if d_map < 3:
            raise ValueError(f"AME2MapEncoder requires d_map >= 3 ([x, y, z, ...]), got {d_map}")
        self.d_map = int(d_map)
        self.d_local = int(d_local)
        self.d_global = int(d_global)
        self.d_prop_emb = int(d_prop_emb)

        self.fc_part = nn.Sequential(
            nn.Linear(self.d_map, 16),
            nn.ELU(),
        )
        self.cnn_part = nn.Sequential(
            nn.Conv2d(self.d_map - 2, 8, kernel_size=5, padding=2, padding_mode="zeros"),
            nn.ELU(),
            nn.Conv2d(8, 48, kernel_size=5, padding=2, padding_mode="zeros"),
            nn.ELU(),
        )
        self.local_proj = nn.Sequential(
            nn.Linear(16 + 48, self.d_local),
            nn.ELU(),
        )
        self.global_pool_mlp = nn.Sequential(
            nn.Linear(self.d_local, self.d_global),
            nn.ELU(),
            nn.Linear(self.d_global, self.d_global),
        )
        self.query_mlp = _make_mlp(self.d_prop_emb + self.d_global, self.d_local, query_hidden_dims)
        self.mha = ExplicitSingleQueryMHA(embed_dim=self.d_local, num_heads=num_heads)

    def forward(
        self,
        map_grid: torch.Tensor,
        prop_emb: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode ``map_grid: (B, L, W, d_map)`` conditioned on ``prop_emb: (B, d_prop_emb)``.

        Returns ``(attn_out: (B, d_local), global_feat: (B, d_global), attn_weights: (B, L*W))``.
        """
        b, length, width, _ = map_grid.shape
        fc_out = self.fc_part(map_grid)
        cnn_in = map_grid[..., 2:].permute(0, 3, 1, 2).contiguous()
        cnn_out = self.cnn_part(cnn_in).permute(0, 2, 3, 1)
        local_feat = self.local_proj(torch.cat([fc_out, cnn_out], dim=-1)).reshape(b, length * width, self.d_local)

        global_pre = self.global_pool_mlp(local_feat)
        global_feat, _ = torch.max(global_pre, dim=1)

        query = self.query_mlp(torch.cat([prop_emb, global_feat], dim=-1)).unsqueeze(1)
        attn_out, attn_weights = self.mha(query, local_feat)
        return attn_out, global_feat, attn_weights


class LSIOPropEncoder(nn.Module):
    """Long-Short I/O student proprioception encoder (1D-CNN long history + 3-step recent + cmd -> MLP_512)."""

    def __init__(
        self,
        prop_dim: int,
        hist_len: int,
        cmd_dim: int,
        out_dim: int = 128,
        recent_steps: int = 3,
        hidden_dims: tuple[int, ...] = (512, 512),
    ) -> None:
        super().__init__()
        if hist_len < 5:
            raise ValueError(f"LSIO history length must be >= 5 for k=5 Conv1d, got {hist_len}")
        if recent_steps < 1 or recent_steps > hist_len:
            raise ValueError(f"recent_steps ({recent_steps}) must be in [1, {hist_len}]")
        self.prop_dim = int(prop_dim)
        self.hist_len = int(hist_len)
        self.cmd_dim = int(cmd_dim)
        self.recent_steps = int(recent_steps)

        conv_out_len = self.hist_len - 5 + 1
        self.hist_encoder = nn.Sequential(
            nn.Conv1d(self.prop_dim, 16, kernel_size=5, padding=0),
            nn.ELU(),
            nn.Flatten(),
            nn.Linear(16 * conv_out_len, 64),
            nn.ELU(),
        )
        self.recent_encoder = nn.Sequential(
            nn.Linear(self.recent_steps * self.prop_dim, 64),
            nn.ELU(),
        )
        self.fuse_mlp = _make_mlp(64 + 64 + self.cmd_dim, out_dim, hidden_dims)

    def forward(self, prop_hist: torch.Tensor, cmds: torch.Tensor) -> torch.Tensor:
        """Encode ``prop_hist: (B, T, prop_dim)`` and ``cmds: (B, cmd_dim)`` -> ``(B, out_dim)``."""
        b = prop_hist.shape[0]
        hist_in = prop_hist.permute(0, 2, 1).contiguous()
        emb_hist = self.hist_encoder(hist_in)
        recent_in = prop_hist[:, -self.recent_steps :, :].reshape(b, self.recent_steps * self.prop_dim)
        emb_recent = self.recent_encoder(recent_in)
        return self.fuse_mlp(torch.cat([emb_hist, emb_recent, cmds], dim=-1))


class AsymmetricMoECritic(nn.Module):
    """Official AME-2 spatial-preserving 16-expert ``MLP_512`` Multi-Head MoE Critic.

    Flattens spatial elevation channels ``critic_map[..., 2:]`` (preserving exact cell positions
    unlike global average pooling) and concatenates ``[height_flat, critic_prop, critic_contacts]``
    into a ``MLP_512`` router + ``num_experts`` independent 2D-Linear ``MLP_512`` experts
    outputting ``num_heads`` value heads (one per reward component under GCR-PPO multi-head critic).
    """

    def __init__(
        self,
        map_l: int,
        map_w: int,
        d_map: int,
        prop_dim: int,
        contact_dim: int,
        num_experts: int = 16,
        hidden_dims: tuple[int, ...] = (512, 512),
        num_heads: int = 1,
    ) -> None:
        super().__init__()
        if d_map < 3:
            raise ValueError(f"AsymmetricMoECritic requires d_map >= 3 ([x, y, z, ...]), got {d_map}")
        if num_heads < 1:
            raise ValueError(f"AsymmetricMoECritic requires num_heads >= 1, got {num_heads}")
        self.map_l = int(map_l)
        self.map_w = int(map_w)
        self.d_map = int(d_map)
        self.num_experts = int(num_experts)
        self.num_heads = int(num_heads)
        map_flat_dim = self.map_l * self.map_w * (self.d_map - 2)
        self.state_dim = map_flat_dim + int(prop_dim) + int(contact_dim)

        self.router = _make_mlp(self.state_dim, self.num_experts, hidden_dims)
        self.experts = nn.ModuleList(
            [_make_mlp(self.state_dim, self.num_heads, hidden_dims) for _ in range(self.num_experts)]
        )

    def forward(
        self,
        critic_map: torch.Tensor,
        critic_prop: torch.Tensor,
        critic_contacts: torch.Tensor,
    ) -> torch.Tensor:
        b = critic_prop.shape[0]
        height_flat = critic_map[..., 2:].reshape(b, -1)
        state = torch.cat([height_flat, critic_prop, critic_contacts], dim=-1)
        gate_weights = F.softmax(self.router(state), dim=-1)  # (B, E)
        expert_vals = torch.stack([expert(state) for expert in self.experts], dim=1)  # (B, E, K)
        return torch.sum(gate_weights.unsqueeze(-1) * expert_vals, dim=1)  # (B, K)


class TeacherJitWrapper(nn.Module):
    """Exportable Teacher module: ``(teacher_prop, teacher_mapping) -> (actions, attn_out, global_feat)``."""

    def __init__(self, policy: "AME2ActorCritic") -> None:
        super().__init__()
        if policy.is_student:
            raise ValueError("TeacherJitWrapper requires a Teacher AME2ActorCritic (is_student=False)")
        self.prop_encoder = policy.prop_encoder
        self.map_encoder = policy.map_encoder
        self.action_head = policy.action_head

    def forward(
        self,
        teacher_prop: torch.Tensor,
        teacher_mapping: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        prop_emb = self.prop_encoder(teacher_prop)
        attn_out, global_feat, _ = self.map_encoder(teacher_mapping, prop_emb)
        action_mean = self.action_head(torch.cat([attn_out, prop_emb, global_feat], dim=-1))
        return action_mean, attn_out, global_feat


class StudentDeployWrapper(nn.Module):
    """Exportable Student module: ``(student_prop_hist, student_cmds, neural_map) -> action_mean``."""

    def __init__(self, policy: "AME2ActorCritic") -> None:
        super().__init__()
        if not policy.is_student:
            raise ValueError("StudentDeployWrapper requires a Student AME2ActorCritic (is_student=True)")
        self.prop_encoder = policy.prop_encoder
        self.map_encoder = policy.map_encoder
        self.action_head = policy.action_head

    def forward(
        self,
        student_prop_hist: torch.Tensor,
        student_cmds: torch.Tensor,
        neural_map: torch.Tensor,
    ) -> torch.Tensor:
        prop_emb = self.prop_encoder(student_prop_hist, student_cmds)
        attn_out, global_feat, _ = self.map_encoder(neural_map, prop_emb)
        return self.action_head(torch.cat([attn_out, prop_emb, global_feat], dim=-1))


class AME2ActorCritic(nn.Module):
    """Unified full-spec AME-2 Actor-Critic supporting Phase 1 Teacher and Phase 2 LSIO Student."""

    is_recurrent: bool = False

    def __init__(
        self,
        obs: TensorDict,
        num_actions: int,
        *,
        is_student: bool = False,
        num_heads: int = 32,
        d_local: int = 96,
        d_global: int = 64,
        d_prop_emb: int = 128,
        prop_hidden_dims: tuple[int, ...] = (512, 512),
        query_hidden_dims: tuple[int, ...] = (512, 512),
        decoder_hidden_dims: tuple[int, ...] = (512, 512),
        critic_hidden_dims: tuple[int, ...] = (512, 512),
        critic_num_experts: int = 16,
        num_critic_heads: int = 1,
        init_noise_std: float = 1.0,
        noise_std_type: str = "log",
        min_noise_std: float = 0.05,
        max_noise_std: float = 1.25,
        recent_steps: int = 3,
    ) -> None:
        super().__init__()
        self.is_student = bool(is_student)
        self.num_actions = int(num_actions)
        self.d_local = int(d_local)
        self.d_global = int(d_global)
        self.d_prop_emb = int(d_prop_emb)
        self.noise_std_type = str(noise_std_type)
        self.min_noise_std = float(min_noise_std)
        self.max_noise_std = float(max_noise_std)

        if self.is_student:
            self.map_key = "neural_map"
            self.d_map_actor = int(obs["neural_map"].shape[-1])
            self.hist_len = int(obs["student_prop_hist"].shape[1])
            self.prop_dim = int(obs["student_prop_hist"].shape[2])
            self.cmd_dim = int(obs["student_cmds"].shape[-1])
            self.prop_encoder = LSIOPropEncoder(
                prop_dim=self.prop_dim,
                hist_len=self.hist_len,
                cmd_dim=self.cmd_dim,
                out_dim=self.d_prop_emb,
                recent_steps=recent_steps,
                hidden_dims=prop_hidden_dims,
            )
        else:
            self.map_key = "teacher_mapping"
            self.d_map_actor = int(obs["teacher_mapping"].shape[-1])
            self.prop_dim = int(obs["teacher_prop"].shape[-1])
            self.prop_encoder = _make_mlp(self.prop_dim, self.d_prop_emb, prop_hidden_dims)

        self.map_encoder = AME2MapEncoder(
            d_map=self.d_map_actor,
            d_prop_emb=self.d_prop_emb,
            d_local=self.d_local,
            d_global=self.d_global,
            num_heads=num_heads,
            query_hidden_dims=query_hidden_dims,
        )

        # Action decoder MLP: [attn_out, prop_emb, global_feat] -> num_actions
        self.action_head = _make_mlp(
            self.d_local + self.d_prop_emb + self.d_global,
            self.num_actions,
            decoder_hidden_dims,
        )

        # Privileged Asymmetric 16-expert Multi-Head MoE Critic (preserves full 36x17 spatial geometry)
        cmap = obs["critic_mapping"]
        map_l, map_w, d_map_critic = int(cmap.shape[1]), int(cmap.shape[2]), int(cmap.shape[3])
        critic_prop_dim = int(obs["critic_prop"].shape[-1])
        critic_contact_dim = int(obs["critic_contacts"].shape[-1])
        self.num_critic_heads = int(num_critic_heads)
        self.critic = AsymmetricMoECritic(
            map_l=map_l,
            map_w=map_w,
            d_map=d_map_critic,
            prop_dim=critic_prop_dim,
            contact_dim=critic_contact_dim,
            num_experts=critic_num_experts,
            hidden_dims=critic_hidden_dims,
            num_heads=self.num_critic_heads,
        )

        # Action distribution std parameter
        if self.noise_std_type == "scalar":
            self.std = nn.Parameter(float(init_noise_std) * torch.ones(self.num_actions))
        elif self.noise_std_type == "log":
            self.log_std = nn.Parameter(torch.log(float(init_noise_std) * torch.ones(self.num_actions)))
        else:
            raise ValueError(f"Unsupported noise_std_type={noise_std_type!r}; expected 'scalar' or 'log'")

        self.distribution: Normal | None = None
        Normal.set_default_validate_args(False)

    def actor_parameters(self) -> Iterable[nn.Parameter]:
        """Yield all actor-side parameters (for independent actor/critic gradient clipping)."""
        yield from self.prop_encoder.parameters()
        yield from self.map_encoder.parameters()
        yield from self.action_head.parameters()
        if self.noise_std_type == "scalar":
            yield self.std
        else:
            yield self.log_std

    def critic_parameters(self) -> Iterable[nn.Parameter]:
        """Yield all critic-side parameters."""
        return self.critic.parameters()

    def _actor_forward(
        self, obs: TensorDict
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.is_student:
            prop_emb = self.prop_encoder(obs["student_prop_hist"], obs["student_cmds"])
            map_grid = obs["neural_map"]
        else:
            prop_emb = self.prop_encoder(obs["teacher_prop"])
            map_grid = obs["teacher_mapping"]
        attn_out, global_feat, attn_weights = self.map_encoder(map_grid, prop_emb)
        action_mean = self.action_head(torch.cat([attn_out, prop_emb, global_feat], dim=-1))
        return action_mean, attn_out, global_feat, attn_weights

    def _current_std(self, mean: torch.Tensor) -> torch.Tensor:
        if self.noise_std_type == "scalar":
            std_1d = self.std.clamp(min=self.min_noise_std, max=self.max_noise_std)
        else:
            lo = math.log(max(self.min_noise_std, 1.0e-4))
            hi = math.log(max(self.max_noise_std, self.min_noise_std + 1.0e-4))
            std_1d = torch.exp(self.log_std.clamp(lo, hi))
        return std_1d.to(dtype=mean.dtype).expand_as(mean)

    def _update_distribution(self, mean: torch.Tensor) -> None:
        self.distribution = Normal(mean, self._current_std(mean))

    def act(self, obs: TensorDict) -> torch.Tensor:
        mean, _, _, _ = self._actor_forward(obs)
        self._update_distribution(mean)
        return self.distribution.sample()

    def act_with_latent(self, obs: TensorDict) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward actor, update action distribution, and return ``(mean, attn_out, global_feat)``."""
        mean, attn_out, global_feat, _ = self._actor_forward(obs)
        self._update_distribution(mean)
        return mean, attn_out, global_feat

    def act_inference(self, obs: TensorDict) -> torch.Tensor:
        mean, _, _, _ = self._actor_forward(obs)
        return mean

    def act_inference_with_attention(self, obs: TensorDict) -> Tuple[torch.Tensor, torch.Tensor]:
        mean, _, _, attn_weights = self._actor_forward(obs)
        return mean, attn_weights

    def evaluate(self, obs: TensorDict) -> torch.Tensor:
        return self.critic(obs["critic_mapping"], obs["critic_prop"], obs["critic_contacts"])

    def get_actions_log_prob(self, actions: torch.Tensor) -> torch.Tensor:
        return self.distribution.log_prob(actions).sum(dim=-1)

    def get_kl_divergence(self, old_mean: torch.Tensor, old_std: torch.Tensor) -> torch.Tensor:
        old_dist = Normal(old_mean, old_std.clamp_min(1e-6))
        return torch.distributions.kl_divergence(old_dist, self.distribution).sum(dim=-1)

    @property
    def action_mean(self) -> torch.Tensor:
        return self.distribution.mean

    @property
    def action_std(self) -> torch.Tensor:
        if self.distribution is not None:
            return self.distribution.stddev
        if self.noise_std_type == "scalar":
            return self.std.clamp_min(self.min_noise_std)
        return torch.exp(self.log_std.clamp(-5.0, 2.0)).clamp_min(self.min_noise_std)

    @property
    def entropy(self) -> torch.Tensor:
        return self.distribution.entropy().sum(dim=-1)

    def update_normalization(self, obs: TensorDict) -> None:
        del obs

    def reset(self, dones: torch.Tensor | None = None) -> None:
        del dones

    def as_teacher_jit(self) -> TeacherJitWrapper:
        return TeacherJitWrapper(self)

    def as_student_deploy(self) -> StudentDeployWrapper:
        return StudentDeployWrapper(self)
