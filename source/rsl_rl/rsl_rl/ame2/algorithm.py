"""AME-2 PPO (Phase 1 Teacher) and PPO_IL (Phase 2 Student Distillation + RL) algorithm."""
from __future__ import annotations

import os
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from tensordict import TensorDict

from rsl_rl.base.base_algorithm import BaseAlgorithm
from rsl_rl.ame2.modules.models import AME2ActorCritic
from rsl_rl.ame2.muon import Muon
from rsl_rl.ame2.storage import Ame2RolloutStorage


class Ame2PPO(BaseAlgorithm):
    """Unified AME-2 optimizer supporting Teacher PPO and Student PPO_IL."""

    policy: AME2ActorCritic

    def __init__(
        self,
        policy: AME2ActorCritic,
        storage: Ame2RolloutStorage,
        *,
        num_learning_epochs: int = 5,
        num_mini_batches: int = 4,
        clip_param: float = 0.2,
        gamma: float = 0.99,
        lam: float = 0.95,
        value_loss_coef: float = 1.0,
        use_clipped_value_loss: bool = True,
        renorm_max_value_loss: float | None = 100.0,
        entropy_coef: float = 0.005,
        entropy_coef_final: float = 0.0015,
        entropy_anneal_start: int = 5000,
        entropy_anneal_end: int = 25000,
        optimizer: str = "muon",
        learning_rate: float = 1.0e-3,
        max_learning_rate: float = 1.0e-3,
        max_grad_norm: float = 1.0,
        schedule: str = "adaptive",
        desired_kl: float = 0.01,
        normalize_advantage_per_mini_batch: bool = False,
        use_bf16: bool = False,
        max_micro_batch_size: int = 12288,
        teacher_path: str | None = None,
        imitation_coef: float = 0.02,
        repr_coef: float = 0.20,
        rl_switch_point: int = 2500,
        switched_lr: float = 1.0e-4,
        symmetry: Any | None = None,
        symmetry_for_critic_only: bool = False,
        reward_manager: Any | None = None,
        step_dt: float = 1.0,
        device: str = "cpu",
        multi_gpu_cfg: dict[str, int] | None = None,
    ) -> None:
        super().__init__(policy, learning_rate, device, multi_gpu_cfg)
        if num_mini_batches < 1 or num_learning_epochs < 1:
            raise ValueError("num_mini_batches and num_learning_epochs must be positive")

        self.storage = storage
        self.transition = storage.Transition()
        self.num_critic_heads = int(getattr(storage, "num_reward_components", 1))
        self._reward_manager = reward_manager
        self._step_dt = float(step_dt)
        opt_name = str(optimizer).lower()
        self.optimizer_name = opt_name
        if opt_name == "muon":
            self.optimizer = Muon(self.policy.parameters(), lr=learning_rate)
        elif opt_name == "adam":
            self.optimizer = optim.Adam(self.policy.parameters(), lr=learning_rate)
        elif opt_name == "adamw":
            self.optimizer = optim.AdamW(self.policy.parameters(), lr=learning_rate)
        else:
            raise ValueError(f"Unsupported optimizer={optimizer!r}; expected 'muon', 'adam', or 'adamw'")

        self.num_learning_epochs = int(num_learning_epochs)
        self.num_mini_batches = int(num_mini_batches)
        self.clip_param = float(clip_param)
        self.gamma = float(gamma)
        self.lam = float(lam)
        self.value_loss_coef = float(value_loss_coef)
        self.use_clipped_value_loss = bool(use_clipped_value_loss)
        self.renorm_max_value_loss = float(renorm_max_value_loss) if renorm_max_value_loss is not None else None
        self.entropy_coef_init = float(entropy_coef)
        self.entropy_coef_final = float(entropy_coef_final)
        self.entropy_anneal_start = int(entropy_anneal_start)
        self.entropy_anneal_end = int(entropy_anneal_end)
        self.entropy_coef = float(entropy_coef)
        self.max_learning_rate = float(max_learning_rate)
        self.max_grad_norm = float(max_grad_norm)
        self.schedule = str(schedule)
        self.desired_kl = float(desired_kl) if desired_kl is not None else None
        self.normalize_advantage_per_mini_batch = bool(normalize_advantage_per_mini_batch)
        self.use_bf16 = bool(use_bf16)
        self.max_micro_batch_size = int(max_micro_batch_size)

        self.symmetry = symmetry
        self.symmetry_for_critic_only = bool(symmetry_for_critic_only)

        # Optional Phase 2 Teacher-Student PPO_IL distillation
        self.teacher_path = teacher_path
        self.imitation_coef = float(imitation_coef)
        self.repr_coef = float(repr_coef)
        self.rl_switch_point = int(rl_switch_point)
        self.switched_lr = float(switched_lr)
        self.update_cnt = 0

        self.teacher: nn.Module | None = None
        if self.teacher_path:
            if not os.path.isfile(self.teacher_path):
                raise FileNotFoundError(f"AME-2 teacher JIT not found: {self.teacher_path}")
            self.teacher = torch.jit.load(self.teacher_path, map_location=self.device)
            self.teacher.eval()
            for p in self.teacher.parameters():
                p.requires_grad_(False)

    def _current_entropy_coef(self) -> float:
        if self.entropy_anneal_end <= self.entropy_anneal_start:
            return self.entropy_coef_init
        alpha = max(
            0.0,
            min(
                1.0,
                (self.update_cnt - self.entropy_anneal_start)
                / float(self.entropy_anneal_end - self.entropy_anneal_start),
            ),
        )
        return self.entropy_coef_init + alpha * (self.entropy_coef_final - self.entropy_coef_init)

    def act(self, obs: TensorDict) -> torch.Tensor:
        self.transition.actions = self.policy.act(obs).detach()
        self.transition.values = self.policy.evaluate(obs).detach()
        self.transition.actions_log_prob = self.policy.get_actions_log_prob(self.transition.actions).detach()
        self.transition.action_mean = self.policy.action_mean.detach()
        self.transition.action_sigma = self.policy.action_std.detach()
        self.transition.observations = obs.clone()
        return self.transition.actions

    def process_env_step(
        self,
        obs: TensorDict,
        rewards: torch.Tensor,
        dones: torch.Tensor,
        extras: dict[str, Any],
    ) -> None:
        self.policy.update_normalization(obs)
        if self.num_critic_heads > 1:
            if "reward_components" in extras and extras["reward_components"] is not None:
                comp = extras["reward_components"].to(device=self.device, dtype=torch.float32)
            elif self._reward_manager is not None:
                comp = (self._reward_manager._step_reward * self._step_dt).to(device=self.device, dtype=torch.float32)
            else:
                raise RuntimeError(
                    f"Multi-head critic (K={self.num_critic_heads}) requires extras['reward_components'] or reward_manager"
                )
            self.transition.rewards = comp.clone()
        else:
            self.transition.rewards = rewards.view(-1, 1).clone()
        self.transition.dones = dones

        # Per-head bootstrapping on time-outs (supports final_obs when compute_final_obs=True)
        if "time_outs" in extras:
            time_outs = extras["time_outs"].to(device=self.device, dtype=self.transition.rewards.dtype).view(-1, 1)
            bootstrap_values = self.transition.values.view(-1, self.num_critic_heads)
            final_obs = extras.get("final_obs")
            if isinstance(final_obs, TensorDict) and bool(time_outs.any()):
                with torch.inference_mode():
                    bootstrap_values = self.policy.evaluate(final_obs.to(self.device)).view(-1, self.num_critic_heads)
            self.transition.rewards += self.gamma * bootstrap_values * time_outs

        self.storage.add_transition(self.transition)
        self.transition.clear()
        self.policy.reset(dones)

    def compute_returns(self, obs: TensorDict) -> None:
        st = self.storage
        last_values = self.policy.evaluate(obs).detach()  # (N, K)
        advantage = torch.zeros_like(last_values)
        for step in reversed(range(st.num_transitions_per_env)):
            next_values = last_values if step == st.num_transitions_per_env - 1 else st.values[step + 1]
            next_is_not_terminal = 1.0 - st.dones[step].float()  # (N, 1), broadcasts across K heads
            delta = st.rewards[step] + next_is_not_terminal * self.gamma * next_values - st.values[step]
            advantage = delta + next_is_not_terminal * self.gamma * self.lam * advantage
            st.returns[step] = advantage + st.values[step]
        # GCR-PPO multi-head critic: linear GAE sum across K heads -> exact scalar policy advantage (T, N, 1)
        st.advantages = (st.returns - st.values).sum(dim=-1, keepdim=True)
        if not self.normalize_advantage_per_mini_batch:
            st.advantages = (st.advantages - st.advantages.mean()) / (
                st.advantages.std(unbiased=st.advantages.numel() > 1) + 1.0e-8
            )

    def _adjust_learning_rate(self, kl_mean: torch.Tensor) -> None:
        if self.desired_kl is None or self.schedule != "adaptive":
            return
        kl_val = kl_mean.detach()
        if self.is_multi_gpu:
            torch.distributed.all_reduce(kl_val, op=torch.distributed.ReduceOp.SUM)
            kl_val /= self.gpu_world_size
        if self.gpu_global_rank == 0:
            if kl_val > self.desired_kl * 2.0:
                self.learning_rate = max(1.0e-5, self.learning_rate / 1.5)
            elif 0.0 < kl_val < self.desired_kl / 2.0:
                self.learning_rate = min(self.max_learning_rate, self.learning_rate * 1.5)
        if self.is_multi_gpu:
            lr_tensor = torch.tensor(self.learning_rate, device=self.device)
            torch.distributed.broadcast(lr_tensor, src=0)
            self.learning_rate = float(lr_tensor.item())
        for group in self.optimizer.param_groups:
            group["lr"] = self.learning_rate

    def update(self) -> dict[str, float]:
        self.update_cnt += 1
        self.entropy_coef = self._current_entropy_coef()

        use_distill = self.teacher is not None
        if use_distill and self.update_cnt == self.rl_switch_point:
            self.learning_rate = self.switched_lr
            for group in self.optimizer.param_groups:
                group["lr"] = self.learning_rate

        rl_coef = 0.0 if (use_distill and self.update_cnt < self.rl_switch_point) else 1.0

        mean_value_loss = 0.0
        mean_surrogate_loss = 0.0
        mean_entropy = 0.0
        mean_imit_loss = 0.0
        mean_repr_loss = 0.0
        mean_kl = 0.0
        non_finite_steps = 0

        device_type = torch.device(self.device).type
        amp_enabled = self.use_bf16 and device_type == "cuda"

        generator = self.storage.mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)
        num_updates = 0
        for batch in generator:
            num_updates += 1
            obs, actions, target_values, advantages, returns, old_log_prob, old_mu, old_sigma = batch

            if self.normalize_advantage_per_mini_batch:
                advantages = (advantages - advantages.mean()) / (
                    advantages.std(unbiased=advantages.numel() > 1) + 1.0e-8
                )

            critic_obs = obs
            critic_target_values = target_values
            critic_returns = returns

            if self.symmetry is not None:
                if self.symmetry_for_critic_only:
                    critic_obs, critic_target_values, critic_returns = self.symmetry.augment_critic_batch(
                        obs, target_values, returns
                    )
                else:
                    obs, actions, target_values, advantages, returns, old_log_prob, old_mu, old_sigma = (
                        self.symmetry.augment_batch(
                            obs, actions, target_values, advantages, returns, old_log_prob, old_mu, old_sigma
                        )
                    )
                    critic_obs = obs
                    critic_target_values = target_values
                    critic_returns = returns

            n_actor = int(actions.shape[0])
            n_critic = int(critic_returns.shape[0])
            mb_size = self.max_micro_batch_size if self.max_micro_batch_size > 0 else max(n_actor, n_critic)

            self.optimizer.zero_grad(set_to_none=True)
            batch_non_finite = False
            b_surr = 0.0
            b_ent = 0.0
            b_kl = 0.0
            b_imit = 0.0
            b_repr = 0.0
            b_val = 0.0

            # Separated actor/critic micro-batch gradient accumulation keeps exact full-minibatch
            # gradients while bounding 36x17 MHA peak VRAM to ~10-12 GiB even with 2x symmetry.
            for start in range(0, n_actor, mb_size):
                end = min(start + mb_size, n_actor)
                w = float(end - start) / float(n_actor)
                obs_mb = obs[start:end]
                act_mb = actions[start:end]
                adv_mb = advantages[start:end]
                old_lp_mb = old_log_prob[start:end]
                old_mu_mb = old_mu[start:end]
                old_sigma_mb = old_sigma[start:end]

                teacher_outputs = None
                if use_distill:
                    with torch.no_grad():
                        teacher_outputs = self.teacher(obs_mb["teacher_prop"], obs_mb["teacher_mapping"])

                with torch.amp.autocast(device_type=device_type, enabled=amp_enabled, dtype=torch.bfloat16):
                    _, attn_s, global_s = self.policy.act_with_latent(obs_mb)
                    log_prob = self.policy.get_actions_log_prob(act_mb)
                    entropy = self.policy.entropy.mean()

                    with torch.no_grad():
                        kl = self.policy.get_kl_divergence(old_mu_mb, old_sigma_mb).mean()

                    if rl_coef > 0.0:
                        log_ratio = torch.clamp(log_prob - old_lp_mb.squeeze(-1), -20.0, 20.0)
                        ratio = torch.exp(log_ratio)
                        adv = adv_mb.squeeze(-1)
                        surr1 = -adv * ratio
                        surr2 = -adv * torch.clamp(ratio, 1.0 - self.clip_param, 1.0 + self.clip_param)
                        surrogate_loss = torch.maximum(surr1, surr2).mean()
                    else:
                        surrogate_loss = torch.zeros((), device=self.device)

                    imit_loss = torch.zeros((), device=self.device)
                    repr_loss = torch.zeros((), device=self.device)
                    if use_distill and teacher_outputs is not None:
                        action_t, attn_t, global_t = teacher_outputs
                        imit_loss = -self.policy.get_actions_log_prob(action_t.detach()).mean()
                        repr_loss = F.mse_loss(attn_s, attn_t.detach()) + F.mse_loss(global_s, global_t.detach())

                    actor_loss = rl_coef * (surrogate_loss - self.entropy_coef * entropy) + (
                        self.imitation_coef * imit_loss + self.repr_coef * repr_loss if use_distill else 0.0
                    )

                if not torch.isfinite(actor_loss):
                    batch_non_finite = True
                    break
                if actor_loss.requires_grad:
                    (actor_loss * w).backward()

                b_surr += w * float(surrogate_loss.item())
                b_ent += w * float(entropy.item())
                b_kl += w * float(kl.item())
                if use_distill:
                    b_imit += w * float(imit_loss.item())
                    b_repr += w * float(repr_loss.item())

            if not batch_non_finite:
                for start in range(0, n_critic, mb_size):
                    end = min(start + mb_size, n_critic)
                    w = float(end - start) / float(n_critic)
                    c_obs_mb = critic_obs[start:end]
                    c_tgt_mb = critic_target_values[start:end]
                    c_ret_mb = critic_returns[start:end]

                    with torch.amp.autocast(device_type=device_type, enabled=amp_enabled, dtype=torch.bfloat16):
                        values = self.policy.evaluate(c_obs_mb)  # (mb, K)
                        tgt_v = c_tgt_mb
                        ret_v = c_ret_mb
                        if self.use_clipped_value_loss:
                            val_clipped = tgt_v + (values - tgt_v).clamp(-self.clip_param, self.clip_param)
                            value_loss = torch.maximum(
                                (values - ret_v).square(),
                                (val_clipped - ret_v).square(),
                            ).mean()
                        else:
                            value_loss = (ret_v - values).square().mean()
                        if self.renorm_max_value_loss is not None and value_loss.item() > self.renorm_max_value_loss:
                            value_loss = value_loss * (self.renorm_max_value_loss / value_loss.detach())

                    if not torch.isfinite(value_loss):
                        batch_non_finite = True
                        break
                    (value_loss * (self.value_loss_coef * w)).backward()
                    b_val += w * float(value_loss.item())

            if batch_non_finite:
                non_finite_steps += 1
                self.optimizer.zero_grad(set_to_none=True)
                continue

            if rl_coef > 0.0:
                self._adjust_learning_rate(torch.tensor(b_kl, device=self.device))

            if self.is_multi_gpu:
                self.reduce_parameters()
            # Separate actor/critic gradient clipping prevents one-shot summit value spikes from squashing actor grads
            nn.utils.clip_grad_norm_(self.policy.actor_parameters(), self.max_grad_norm)
            nn.utils.clip_grad_norm_(self.policy.critic_parameters(), self.max_grad_norm)
            self.optimizer.step()

            mean_value_loss += b_val
            mean_surrogate_loss += b_surr
            mean_entropy += b_ent
            mean_kl += b_kl
            if use_distill:
                mean_imit_loss += b_imit
                mean_repr_loss += b_repr

        self.policy.distribution = None
        self.storage.clear()
        denom = float(max(num_updates, 1))
        losses: dict[str, float] = {
            "value_function": mean_value_loss / denom,
            "surrogate": mean_surrogate_loss / denom,
            "entropy": mean_entropy / denom,
            "entropy_coef": self.entropy_coef,
            "kl": mean_kl / denom,
            "non_finite": float(non_finite_steps) / denom,
        }
        if use_distill:
            losses["imitation"] = mean_imit_loss / denom
            losses["representation"] = mean_repr_loss / denom
            losses["rl_coef"] = rl_coef
        return losses
