"""AME-2 Attention-Based Map Encoder, LSIO Student Encoder, Asymmetric MoE Critic & Actor-Critic.

Implements ETH Zurich RSL's AME-2 (Zhang et al., IEEE T-RO 2026) adapted to Thunder V5
(16-DoF wheel-leg, joystick velocity commands ``(vx, vy, wz)``). Uses explicit batched
scaled-dot-product attention math instead of fused SDPA kernels so training is immune to
Blackwell (sm_120 / RTX 5090) cuDNN bugs AND exports bit-identically to TorchScript & ONNX.
"""
from __future__ import annotations

import math
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from tensordict import TensorDict
from torch.distributions import Normal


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
    """Official AME-2 map encoder: parallel FC(coords+data) + 5x5 CNN(data) -> GlobalPool + MHA.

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
        num_heads: int = 16,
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
        self.query_mlp = nn.Sequential(
            nn.Linear(self.d_prop_emb + self.d_global, 256),
            nn.ELU(),
            nn.Linear(256, self.d_local),
        )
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
    """Long-Short I/O student proprioception encoder (1D-CNN long history + 3-step recent + cmd)."""

    def __init__(
        self,
        prop_dim: int,
        hist_len: int,
        cmd_dim: int,
        out_dim: int = 128,
        recent_steps: int = 3,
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
        self.fuse_mlp = nn.Sequential(
            nn.Linear(64 + 64 + self.cmd_dim, 256),
            nn.ELU(),
            nn.Linear(256, out_dim),
            nn.ELU(),
        )

    def forward(self, prop_hist: torch.Tensor, cmds: torch.Tensor) -> torch.Tensor:
        """Encode ``prop_hist: (B, T, prop_dim)`` and ``cmds: (B, cmd_dim)`` -> ``(B, out_dim)``."""
        b = prop_hist.shape[0]
        hist_in = prop_hist.permute(0, 2, 1).contiguous()
        emb_hist = self.hist_encoder(hist_in)
        recent_in = prop_hist[:, -self.recent_steps :, :].reshape(b, self.recent_steps * self.prop_dim)
        emb_recent = self.recent_encoder(recent_in)
        return self.fuse_mlp(torch.cat([emb_hist, emb_recent, cmds], dim=-1))


class CriticMapEncoder(nn.Module):
    """Lightweight non-attention CNN map encoder for the asymmetric critic (AME-2 Sec. IV-B)."""

    def __init__(self, d_map: int, out_dim: int = 128) -> None:
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(d_map, 32, kernel_size=3, stride=2, padding=1),
            nn.ELU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.ELU(),
            nn.AdaptiveAvgPool2d(1),
        )
        self.proj = nn.Sequential(
            nn.Linear(64, out_dim),
            nn.ELU(),
        )

    def forward(self, map_grid: torch.Tensor) -> torch.Tensor:
        """Encode ``map_grid: (B, L, W, d_map)`` -> ``(B, out_dim)``."""
        x = map_grid.permute(0, 3, 1, 2).contiguous()
        return self.proj(self.cnn(x).flatten(1))


class _BatchedMoEValueHead(nn.Module):
    """Vectorized batched-bmm Mixture-of-Experts scalar value head (zero Python loop over experts)."""

    def __init__(self, state_dim: int, num_experts: int = 8, hidden_dims: tuple[int, int] = (256, 128)) -> None:
        super().__init__()
        h1, h2 = int(hidden_dims[0]), int(hidden_dims[1])
        e = int(num_experts)
        self.num_experts = e

        self.w1 = nn.Parameter(torch.empty(e, state_dim, h1))
        self.b1 = nn.Parameter(torch.zeros(e, 1, h1))
        self.w2 = nn.Parameter(torch.empty(e, h1, h2))
        self.b2 = nn.Parameter(torch.zeros(e, 1, h2))
        self.w3 = nn.Parameter(torch.empty(e, h2, 1))
        self.b3 = nn.Parameter(torch.zeros(e, 1, 1))
        for w in (self.w1, self.w2, self.w3):
            nn.init.kaiming_uniform_(w, a=math.sqrt(5.0))

    def forward(self, state: torch.Tensor, gate_weights: torch.Tensor) -> torch.Tensor:
        """Compute ``sum_e gate_e * expert_e(state)`` -> ``(B, 1)``."""
        # Expand state to (E, B, D) so one batched bmm evaluates every expert simultaneously
        x = state.unsqueeze(0).expand(self.num_experts, -1, -1)
        h = F.elu(torch.bmm(x, self.w1) + self.b1)
        h = F.elu(torch.bmm(h, self.w2) + self.b2)
        vals = (torch.bmm(h, self.w3) + self.b3).squeeze(-1).transpose(0, 1)  # (B, E)
        return (gate_weights * vals).sum(dim=-1, keepdim=True)


class AsymmetricMoECritic(nn.Module):
    """Privileged Asymmetric MoE Critic gated by all-link binary/soft contact states."""

    def __init__(
        self,
        d_map: int,
        prop_dim: int,
        contact_dim: int,
        map_emb_dim: int = 128,
        prop_emb_dim: int = 128,
        num_experts: int = 8,
        hidden_dims: tuple[int, int] = (256, 128),
    ) -> None:
        super().__init__()
        self.map_encoder = CriticMapEncoder(d_map=d_map, out_dim=map_emb_dim)
        self.prop_encoder = nn.Sequential(
            nn.Linear(prop_dim, 256),
            nn.ELU(),
            nn.Linear(256, prop_emb_dim),
            nn.ELU(),
        )
        self.gate = nn.Sequential(
            nn.Linear(contact_dim, 64),
            nn.ELU(),
            nn.Linear(64, num_experts),
        )
        self.moe_head = _BatchedMoEValueHead(
            state_dim=map_emb_dim + prop_emb_dim,
            num_experts=num_experts,
            hidden_dims=hidden_dims,
        )

    def forward(
        self,
        critic_map: torch.Tensor,
        critic_prop: torch.Tensor,
        critic_contacts: torch.Tensor,
    ) -> torch.Tensor:
        map_emb = self.map_encoder(critic_map)
        prop_emb = self.prop_encoder(critic_prop)
        state = torch.cat([map_emb, prop_emb], dim=-1)
        gate_weights = F.softmax(self.gate(critic_contacts), dim=-1)
        return self.moe_head(state, gate_weights)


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
    """Unified AME-2 Actor-Critic supporting Phase 1 Teacher and Phase 2 LSIO Student."""

    is_recurrent: bool = False

    def __init__(
        self,
        obs: TensorDict,
        num_actions: int,
        *,
        is_student: bool = False,
        num_heads: int = 16,
        d_local: int = 96,
        d_global: int = 64,
        d_prop_emb: int = 128,
        decoder_hidden_dims: tuple[int, ...] = (512, 256),
        critic_hidden_dims: tuple[int, int] = (256, 128),
        critic_num_experts: int = 8,
        init_noise_std: float = 1.0,
        noise_std_type: str = "scalar",
        min_noise_std: float = 0.05,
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
            )
        else:
            self.map_key = "teacher_mapping"
            self.d_map_actor = int(obs["teacher_mapping"].shape[-1])
            self.prop_dim = int(obs["teacher_prop"].shape[-1])
            self.prop_encoder = nn.Sequential(
                nn.Linear(self.prop_dim, 256),
                nn.ELU(),
                nn.Linear(256, self.d_prop_emb),
                nn.ELU(),
            )

        self.map_encoder = AME2MapEncoder(
            d_map=self.d_map_actor,
            d_prop_emb=self.d_prop_emb,
            d_local=self.d_local,
            d_global=self.d_global,
            num_heads=num_heads,
        )

        # Action decoder MLP: [attn_out, prop_emb, global_feat] -> num_actions
        dec_layers: list[nn.Module] = []
        in_dim = self.d_local + self.d_prop_emb + self.d_global
        for h in decoder_hidden_dims:
            dec_layers.append(nn.Linear(in_dim, int(h)))
            dec_layers.append(nn.ELU())
            in_dim = int(h)
        dec_layers.append(nn.Linear(in_dim, self.num_actions))
        self.action_head = nn.Sequential(*dec_layers)

        # Privileged Asymmetric MoE Critic
        d_map_critic = int(obs["critic_mapping"].shape[-1])
        critic_prop_dim = int(obs["critic_prop"].shape[-1])
        critic_contact_dim = int(obs["critic_contacts"].shape[-1])
        self.critic = AsymmetricMoECritic(
            d_map=d_map_critic,
            prop_dim=critic_prop_dim,
            contact_dim=critic_contact_dim,
            num_experts=critic_num_experts,
            hidden_dims=critic_hidden_dims,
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
            std_1d = self.std.clamp_min(self.min_noise_std)
        else:
            std_1d = torch.exp(self.log_std).clamp_min(self.min_noise_std)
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
        return torch.exp(self.log_std).clamp_min(self.min_noise_std)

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
