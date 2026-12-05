# Copyright (c) 2026 Tianyang Wu
# SPDX-License-Identifier: MIT

"""Concurrent teacher/student PPO with a mixture-of-experts student encoder."""

from __future__ import annotations

from collections.abc import Generator
from typing import Any

import torch
import torch.nn as nn
import torch.optim as optim
from tensordict import TensorDict

from rsl_rl.base.base_algorithm import BaseAlgorithm

from .modules import ActorCriticMoECTS
from .storage import MoeCtsRolloutStorage


class MoECTS(BaseAlgorithm):
    """Concurrent Teacher-Student algorithm with a mixture-of-experts student."""

    policy: ActorCriticMoECTS

    def __init__(
        self,
        policy: ActorCriticMoECTS,
        storage: MoeCtsRolloutStorage,
        num_envs: int,
        num_learning_epochs: int = 5,
        num_mini_batches: int = 4,
        clip_param: float = 0.2,
        gamma: float = 0.99,
        lam: float = 0.95,
        betas: tuple[float, float] = (0.9, 0.999),
        weight_decay: float = 0.0,
        value_loss_coef: float = 1.0,
        entropy_coef: float = 0.01,
        load_balance_coef: float = 0.01,
        learning_rate: float = 0.001,
        student_encoder_learning_rate: float = 0.001,
        max_grad_norm: float = 1.0,
        use_clipped_value_loss: bool = True,
        schedule: str = "adaptive",
        desired_kl: float = 0.01,
        teacher_env_ratio: float = 0.75,
        student_ppo_grad: bool = False,
        student_latent_loss_coef: float = 1.0,
        normalize_advantage_per_mini_batch: bool = False,
        device: str = "cpu",
        symmetry: Any | None = None,
        multi_gpu_cfg: dict[str, int] | None = None,
    ) -> None:
        if not isinstance(policy, ActorCriticMoECTS):
            raise TypeError(f"MoECTS requires ActorCriticMoECTS, got {type(policy).__name__}.")
        if not 0.0 <= teacher_env_ratio < 1.0:
            raise ValueError(f"teacher_env_ratio must be in [0, 1), got {teacher_env_ratio}.")

        super().__init__(policy, learning_rate, device, multi_gpu_cfg)
        self.storage = storage
        self.transition = MoeCtsRolloutStorage.Transition()
        self.symmetry = symmetry

        expected_teacher_envs = 0 if teacher_env_ratio == 0.0 else max(int(num_envs * teacher_env_ratio), 1)
        if storage.teacher_num_envs != expected_teacher_envs:
            raise ValueError(
                f"Storage has {storage.teacher_num_envs} teacher environments, expected {expected_teacher_envs}."
            )
        self.teacher_num_envs = expected_teacher_envs
        self.student_num_envs = int(num_envs - expected_teacher_envs)
        self.pure_blind_ppo = self.teacher_num_envs == 0
        if self.student_num_envs < 1:
            raise ValueError("MoE-CTS requires at least one student environment.")
        self.teacher_env_idxs, self.student_env_idxs = _split_environment_indices(
            num_envs,
            self.teacher_num_envs,
            self.device,
        )

        encoder_params = (
            self.policy.student_moe_encoder.parameters()
            if self.pure_blind_ppo
            else self.policy.teacher_encoder.parameters()
        )
        optimizer_groups: list[dict[str, Any]] = [
            {"params": encoder_params},
            {"params": self.policy.critic.parameters()},
            {"params": self.policy.actor.parameters()},
        ]
        if hasattr(self.policy, "std"):
            optimizer_groups.append({"params": [self.policy.std]})
        elif hasattr(self.policy, "log_std"):
            optimizer_groups.append({"params": [self.policy.log_std]})
        use_fused = torch.cuda.is_available() and str(device).startswith("cuda")
        self.optimizer = optim.Adam(
            optimizer_groups,
            lr=learning_rate,
            betas=betas,
            weight_decay=weight_decay,
            fused=use_fused,
        )
        self.optimizer_stu_enc = optim.Adam(
            self.policy.student_moe_encoder.parameters(),
            lr=student_encoder_learning_rate,
            betas=betas,
            weight_decay=weight_decay,
            fused=use_fused,
        )

        self.student_ppo_grad = bool(student_ppo_grad) and (not self.pure_blind_ppo)
        self.student_latent_loss_coef = float(student_latent_loss_coef)
        self.student_encoder_learning_rate = float(student_encoder_learning_rate)

        self.clip_param = clip_param
        self.num_learning_epochs = num_learning_epochs
        self.num_mini_batches = num_mini_batches
        self.value_loss_coef = value_loss_coef
        self.entropy_coef = entropy_coef
        self.load_balance_coef = load_balance_coef
        self.gamma = gamma
        self.lam = lam
        self.max_grad_norm = max_grad_norm
        self.use_clipped_value_loss = use_clipped_value_loss
        self.desired_kl = desired_kl
        self.schedule = schedule
        self.normalize_advantage_per_mini_batch = normalize_advantage_per_mini_batch
        self._force_cache_epochs: bool | None = None
        self.critic_only_update: bool = False

    def act(self, obs: TensorDict) -> torch.Tensor:
        if self.pure_blind_ppo:
            results = self._policy_results(obs, is_teacher=False)
            self.transition.actions = results[0]
            self.transition.values = results[1]
            self.transition.actions_log_prob = results[2]
            self.transition.action_mean = results[3]
            self.transition.action_sigma = results[4]
            self.transition.observations = obs
            return self.transition.actions

        teacher_results = self._policy_results(obs[self.teacher_env_idxs], is_teacher=True)
        student_results = self._policy_results(obs[self.student_env_idxs], is_teacher=False)
        results = [torch.cat([teacher, student], dim=0) for teacher, student in zip(teacher_results, student_results)]
        self.transition.actions = results[0]
        self.transition.values = results[1]
        self.transition.actions_log_prob = results[2]
        self.transition.action_mean = results[3]
        self.transition.action_sigma = results[4]
        self.transition.observations = torch.cat(
            [obs[self.teacher_env_idxs], obs[self.student_env_idxs]],
            dim=0,
        )

        reordered_actions = torch.zeros_like(self.transition.actions)
        reordered_actions[self.teacher_env_idxs] = self.transition.actions[: self.teacher_num_envs]
        reordered_actions[self.student_env_idxs] = self.transition.actions[self.teacher_num_envs :]
        return reordered_actions

    def _policy_results(self, obs: TensorDict, is_teacher: bool) -> tuple[torch.Tensor, ...]:
        actions = self.policy.act(obs, is_teacher)
        precomputed_latent = None if is_teacher else self.policy._last_student_latent
        return (
            actions.detach(),
            self.policy.evaluate(obs, is_teacher, precomputed_latent=precomputed_latent).detach(),
            self.policy.get_actions_log_prob(actions).detach(),
            self.policy.action_mean.detach(),
            self.policy.action_std.detach(),
        )

    def process_env_step(
        self,
        obs: TensorDict,
        rewards: torch.Tensor,
        dones: torch.Tensor,
        extras: dict[str, Any],
    ) -> None:
        self.policy.update_normalization(obs)
        rewards = rewards.clone()
        if self.pure_blind_ppo:
            self.transition.rewards = rewards
            self.transition.dones = dones
            if "time_outs" in extras:
                time_outs = extras["time_outs"].to(self.device)
                assert self.transition.values is not None
                assert self.transition.rewards is not None
                self.transition.rewards += self.gamma * torch.squeeze(
                    self.transition.values * time_outs.unsqueeze(1),
                    1,
                )
        else:
            teacher_indices = self.teacher_env_idxs
            student_indices = self.student_env_idxs
            self.transition.rewards = torch.cat([rewards[teacher_indices], rewards[student_indices]], dim=0)
            self.transition.dones = torch.cat([dones[teacher_indices], dones[student_indices]], dim=0)

            if "time_outs" in extras:
                time_outs = extras["time_outs"].to(self.device)
                reordered_time_outs = torch.cat([time_outs[teacher_indices], time_outs[student_indices]], dim=0)
                assert self.transition.values is not None
                assert self.transition.rewards is not None
                self.transition.rewards += self.gamma * torch.squeeze(
                    self.transition.values * reordered_time_outs.unsqueeze(1),
                    1,
                )

        self.storage.add_transition(self.transition)
        self.transition.clear()
        self.policy.reset(dones)

    def compute_returns(self, obs: TensorDict) -> None:
        storage = self.storage
        if self.pure_blind_ppo:
            last_values = self.policy.evaluate(obs, is_teacher=False).detach()
        else:
            last_values = torch.cat(
                [
                    self.policy.evaluate(obs[self.teacher_env_idxs], is_teacher=True).detach(),
                    self.policy.evaluate(obs[self.student_env_idxs], is_teacher=False).detach(),
                ],
                dim=0,
            )
        advantage: torch.Tensor | float = 0.0
        for step in reversed(range(storage.num_transitions_per_env)):
            next_values = last_values if step == storage.num_transitions_per_env - 1 else storage.values[step + 1]
            next_is_not_terminal = 1.0 - storage.dones[step].float()
            delta = storage.rewards[step] + next_is_not_terminal * self.gamma * next_values - storage.values[step]
            advantage = delta + next_is_not_terminal * self.gamma * self.lam * advantage
            storage.returns[step] = advantage + storage.values[step]
        storage.advantages = storage.returns - storage.values
        if not self.normalize_advantage_per_mini_batch:
            storage.advantages = (storage.advantages - storage.advantages.mean()) / (
                storage.advantages.std() + 1e-8
            )

    def update(self) -> dict[str, float]:
        teacher_samples = (
            self.teacher_num_envs * self.storage.num_transitions_per_env // self.num_mini_batches
        )
        student_samples = (
            self.student_num_envs * self.storage.num_transitions_per_env // self.num_mini_batches
        )
        batch_indices = self.storage.generate_mini_batch_indices()
        num_aug = 1
        original_mask: torch.Tensor | slice = torch.ones(
            teacher_samples + student_samples, dtype=torch.bool, device=self.device
        )
        if self.symmetry is not None:
            num_aug = int(self.symmetry.num_aug)
            original_mask = self.symmetry.get_original_mask(teacher_samples, student_samples, self.device)
            if self.pure_blind_ppo and num_aug > 0:
                total_batch = teacher_samples + student_samples
                orig_n = total_batch
                if original_mask.shape == (total_batch * num_aug,) and bool(original_mask[:orig_n].all()) and not bool(original_mask[orig_n:].any()):
                    original_mask = slice(0, orig_n)
        elif self.pure_blind_ppo:
            original_mask = slice(None)

        generator = self._mini_batch_generator(teacher_samples, batch_indices)
        augmented_teacher_samples = teacher_samples * num_aug
        augmented_student_samples = student_samples * num_aug
        totals, num_updates = self._update_ppo_batches(
            generator,
            augmented_teacher_samples,
            augmented_student_samples,
            original_mask,
        )
        if num_updates == 0:
            raise RuntimeError("MoE-CTS received no PPO mini-batches.")

        if (not self.critic_only_update) and (not self.pure_blind_ppo) and (not self.student_ppo_grad):
            # The distributed gradient reducer walks every policy parameter. Clear the
            # PPO gradients so the student-only pass cannot reduce stale actor/critic
            # gradients from the final PPO mini-batch.
            self.optimizer.zero_grad(set_to_none=True)
            student_totals, student_updates = self._update_student_batches(
                self._mini_batch_generator(teacher_samples, batch_indices),
                augmented_teacher_samples,
            )
            if student_updates != num_updates:
                raise RuntimeError(
                    f"MoE-CTS generated {num_updates} PPO mini-batches but {student_updates} student mini-batches."
                )

            totals.update(student_totals)
        self.storage.clear()
        return {name: value / num_updates for name, value in totals.items()}

    def _compute_value_loss(
        self,
        value_batch: torch.Tensor,
        target_values_batch: torch.Tensor,
        returns_batch: torch.Tensor,
    ) -> torch.Tensor:
        if self.use_clipped_value_loss:
            value_clipped = target_values_batch + (value_batch - target_values_batch).clamp(
                -self.clip_param,
                self.clip_param,
            )
            return torch.max(
                (value_batch - returns_batch).pow(2),
                (value_clipped - returns_batch).pow(2),
            ).mean()
        return (returns_batch - value_batch).pow(2).mean()

    def _update_ppo_batches(
        self,
        generator: Generator,
        teacher_samples: int,
        student_samples: int,
        original_mask: torch.Tensor | slice,
    ) -> tuple[dict[str, float], int]:
        zero_scalar = torch.zeros((), device=self.device)
        totals: dict[str, torch.Tensor] = {
            "value": zero_scalar.clone(),
            "surrogate": zero_scalar.clone(),
            "entropy": zero_scalar.clone(),
        }
        if self.pure_blind_ppo:
            totals["mean_load_balance_loss"] = zero_scalar.clone()
        elif self.student_ppo_grad:
            totals["mean_latent_loss"] = zero_scalar.clone()
            totals["mean_load_balance_loss"] = zero_scalar.clone()
        num_updates = 0

        est_bytes = int(teacher_samples + student_samples) * int(self.num_mini_batches) * 4096
        if self._force_cache_epochs is not None:
            cache_epochs = self.num_learning_epochs > 1 and bool(self._force_cache_epochs)
        else:
            cache_epochs = (
                self.num_learning_epochs > 1
                and str(self.device).startswith("cuda")
                and torch.cuda.is_available()
                and torch.cuda.mem_get_info(self.device)[0] > est_bytes + 4_000_000_000
            )
        cached_epoch: list[tuple[Any, ...]] | None = [] if cache_epochs else None

        def _iter_batches():
            if cached_epoch is None:
                yield from generator
                return
            batches_per_epoch = int(self.num_mini_batches)
            for idx, batch in enumerate(generator):
                if idx < batches_per_epoch:
                    cached_epoch.append(batch)
                yield batch
                if idx + 1 == batches_per_epoch:
                    break
            for _ in range(1, int(self.num_learning_epochs)):
                yield from cached_epoch

        for batch in _iter_batches():
            (
                obs_batch,
                actions_batch,
                target_values_batch,
                advantages_batch,
                returns_batch,
                old_actions_log_prob_batch,
                old_mu_batch,
                old_sigma_batch,
            ) = batch
            student_stop = teacher_samples + student_samples
            if self.critic_only_update:
                if self.pure_blind_ppo:
                    value_batch = self.policy.evaluate(obs_batch[:student_stop], is_teacher=False)
                else:
                    value_batch = torch.cat(
                        [
                            self.policy.evaluate(obs_batch[:teacher_samples], is_teacher=True),
                            self.policy.evaluate(obs_batch[teacher_samples:student_stop], is_teacher=False),
                        ],
                        dim=0,
                    )
                value_loss = self._compute_value_loss(value_batch, target_values_batch, returns_batch)
                loss = self.value_loss_coef * value_loss
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                if self.is_multi_gpu:
                    self.reduce_parameters()
                nn.utils.clip_grad_norm_(self.policy.critic.parameters(), self.max_grad_norm)
                self.optimizer.step()
                totals["value"].add_(value_loss.detach())
                num_updates += 1
                continue

            if self.normalize_advantage_per_mini_batch:
                with torch.no_grad():
                    advantages_batch = (advantages_batch - advantages_batch.mean()) / (
                        advantages_batch.std() + 1e-8
                    )
            if self.pure_blind_ppo:
                (
                    actions_log_prob_batch,
                    value_batch,
                    mu_batch,
                    sigma_batch,
                    entropy_batch,
                ) = self._batch_policy_results(
                    obs_batch[:student_stop],
                    actions_batch[:student_stop],
                    False,
                    student_grad=True,
                )
            else:
                teacher_results = self._batch_policy_results(
                    obs_batch[:teacher_samples], actions_batch[:teacher_samples], True
                )
                student_results = self._batch_policy_results(
                    obs_batch[teacher_samples:student_stop],
                    actions_batch[teacher_samples:student_stop],
                    False,
                    student_grad=self.student_ppo_grad,
                )
                actions_log_prob_batch, value_batch, mu_batch, sigma_batch, entropy_batch = [
                    torch.cat([teacher, student], dim=0)
                    for teacher, student in zip(teacher_results, student_results)
                ]

            self._adapt_learning_rate(mu_batch, sigma_batch, old_mu_batch, old_sigma_batch, original_mask)

            ratio = torch.exp(actions_log_prob_batch - torch.squeeze(old_actions_log_prob_batch))
            surrogate = -torch.squeeze(advantages_batch) * ratio
            surrogate_clipped = -torch.squeeze(advantages_batch) * torch.clamp(
                ratio,
                1.0 - self.clip_param,
                1.0 + self.clip_param,
            )
            surrogate_losses = torch.max(surrogate, surrogate_clipped)
            if self.pure_blind_ppo:
                surrogate_loss = surrogate_losses.mean()
            else:
                surrogate_loss = (
                    surrogate_losses[:teacher_samples].mean() + surrogate_losses[teacher_samples:student_stop].mean()
                )

            value_loss = self._compute_value_loss(value_batch, target_values_batch, returns_batch)

            loss = (
                surrogate_loss
                + self.value_loss_coef * value_loss
                - self.entropy_coef * entropy_batch[original_mask].mean()
            )
            if self.pure_blind_ppo or self.student_ppo_grad:
                gating_weights = self.policy._last_student_gating_weights
                if gating_weights is not None:
                    mean_usage = gating_weights.mean(dim=0)
                    target_usage = torch.full_like(mean_usage, 1.0 / gating_weights.shape[1])
                    load_balance_loss = (mean_usage - target_usage).pow(2).mean()
                else:
                    load_balance_loss = torch.zeros((), device=self.device)
                loss = loss + self.load_balance_coef * load_balance_loss
                totals["mean_load_balance_loss"].add_(load_balance_loss.detach())
            if self.student_ppo_grad:
                student_latent = self.policy._last_student_latent
                if student_latent is None:
                    raise RuntimeError("MoE-CTS student_ppo_grad requires student_latent from act().")
                with torch.no_grad():
                    critic_obs_s = self.policy.critic_obs_normalizer(
                        self.policy.get_critic_obs(obs_batch[teacher_samples:student_stop])
                    )
                    teacher_latent_s = self.policy.teacher_encoder(critic_obs_s)
                latent_loss = (teacher_latent_s - student_latent).pow(2).mean()
                if self.student_latent_loss_coef > 0.0:
                    loss = loss + self.student_latent_loss_coef * latent_loss
                totals["mean_latent_loss"].add_(latent_loss.detach())

            self.optimizer.zero_grad(set_to_none=True)
            if self.student_ppo_grad:
                self.optimizer_stu_enc.zero_grad(set_to_none=True)
            loss.backward()
            if self.is_multi_gpu:
                self.reduce_parameters()
            parameters = (parameter for group in self.optimizer.param_groups for parameter in group["params"])
            nn.utils.clip_grad_norm_(parameters, self.max_grad_norm)
            self.optimizer.step()
            if self.student_ppo_grad:
                nn.utils.clip_grad_norm_(self.policy.student_moe_encoder.parameters(), self.max_grad_norm)
                self.optimizer_stu_enc.step()

            totals["value"].add_(value_loss.detach())
            totals["surrogate"].add_(surrogate_loss.detach())
            totals["entropy"].add_(entropy_batch.detach().mean())
            num_updates += 1
        if cached_epoch is not None:
            cached_epoch.clear()
        del cached_epoch
        return {k: v.item() for k, v in totals.items()}, num_updates

    def _update_student_batches(
        self,
        generator: Generator,
        teacher_samples: int,
    ) -> tuple[dict[str, float], int]:
        zero_scalar = torch.zeros((), device=self.device)
        totals = {"mean_latent_loss": zero_scalar.clone(), "mean_load_balance_loss": zero_scalar.clone()}
        student_updates = 0
        for batch in generator:
            obs_batch = batch[0]
            actor_obs = self.policy.actor_obs_normalizer(self.policy.get_actor_obs(obs_batch))
            student_latent, gating_weights = self.policy.student_moe_encoder(actor_obs[teacher_samples:])
            with torch.no_grad():
                critic_obs = self.policy.critic_obs_normalizer(self.policy.get_critic_obs(obs_batch))
                teacher_latent = self.policy.teacher_encoder(critic_obs[teacher_samples:])
            latent_loss = (teacher_latent - student_latent).pow(2).mean()
            mean_usage = gating_weights.mean(dim=0)
            target_usage = torch.full_like(mean_usage, 1.0 / gating_weights.shape[1])
            load_balance_loss = (mean_usage - target_usage).pow(2).mean()
            student_loss = latent_loss + self.load_balance_coef * load_balance_loss

            self.optimizer_stu_enc.zero_grad(set_to_none=True)
            student_loss.backward()
            if self.is_multi_gpu:
                self.reduce_parameters()
            nn.utils.clip_grad_norm_(self.policy.student_moe_encoder.parameters(), self.max_grad_norm)
            self.optimizer_stu_enc.step()
            totals["mean_latent_loss"].add_(latent_loss.detach())
            totals["mean_load_balance_loss"].add_(load_balance_loss.detach())
            student_updates += 1
        return {k: v.item() for k, v in totals.items()}, student_updates

    def _mini_batch_generator(
        self,
        teacher_samples: int,
        batch_indices: tuple[torch.Tensor, torch.Tensor],
    ) -> Generator:
        generator = self.storage.mini_batch_generator(
            self.num_mini_batches,
            self.num_learning_epochs,
            batch_indices=batch_indices,
        )
        if self.symmetry is not None:
            generator = self.symmetry.augment_moe_cts_batch_generator(generator, teacher_samples)
        return generator

    def _batch_policy_results(
        self,
        obs: TensorDict,
        actions: torch.Tensor,
        is_teacher: bool,
        *,
        student_grad: bool = False,
    ) -> tuple[torch.Tensor, ...]:
        self.policy.act(obs, is_teacher, student_grad=student_grad, sample=False)
        precomputed_latent = None if is_teacher else self.policy._last_student_latent
        return (
            self.policy.get_actions_log_prob(actions),
            self.policy.evaluate(obs, is_teacher, precomputed_latent=precomputed_latent),
            self.policy.action_mean,
            self.policy.action_std,
            self.policy.entropy,
        )

    def _adapt_learning_rate(
        self,
        mu: torch.Tensor,
        sigma: torch.Tensor,
        old_mu: torch.Tensor,
        old_sigma: torch.Tensor,
        mask: torch.Tensor | slice,
    ) -> None:
        if self.desired_kl is None or self.schedule != "adaptive":
            return
        with torch.inference_mode():
            sig_m = sigma[mask]
            old_sig_m = old_sigma[mask]
            mu_m = mu[mask]
            old_mu_m = old_mu[mask]
            kl = torch.sum(
                torch.log(sig_m / old_sig_m + 1.0e-5)
                + (torch.square(old_sig_m) + torch.square(old_mu_m - mu_m))
                / (2.0 * torch.square(sig_m))
                - 0.5,
                dim=-1,
            )
            kl_mean = torch.mean(kl)
            if self.is_multi_gpu:
                torch.distributed.all_reduce(kl_mean, op=torch.distributed.ReduceOp.SUM)
                kl_mean /= self.gpu_world_size
            if self.gpu_global_rank == 0:
                kl_val = float(kl_mean.item())
                if kl_val > self.desired_kl * 2.0:
                    self.learning_rate = max(1.0e-5, self.learning_rate / 1.5)
                elif 0.0 < kl_val < self.desired_kl / 2.0:
                    self.learning_rate = min(1.0e-2, self.learning_rate * 1.5)
            if self.is_multi_gpu:
                learning_rate = torch.tensor(self.learning_rate, device=self.device)
                torch.distributed.broadcast(learning_rate, src=0)
                self.learning_rate = learning_rate.item()
            for param_group in self.optimizer.param_groups:
                param_group["lr"] = self.learning_rate
            if self.student_ppo_grad:
                stu_lr = min(self.student_encoder_learning_rate, self.learning_rate)
                for param_group in self.optimizer_stu_enc.param_groups:
                    param_group["lr"] = stu_lr


def _split_environment_indices(
    num_envs: int,
    teacher_num_envs: int,
    device: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Distribute student environments evenly while preserving the reference 3:1 split."""
    if teacher_num_envs == 0:
        return (
            torch.empty(0, dtype=torch.long, device=device),
            torch.arange(num_envs, dtype=torch.long, device=device),
        )
    student_num_envs = num_envs - teacher_num_envs
    student_indices = torch.div(
        torch.arange(student_num_envs, device=device) * num_envs,
        student_num_envs,
        rounding_mode="floor",
    )
    student_mask = torch.zeros(num_envs, dtype=torch.bool, device=device)
    student_mask[student_indices] = True
    teacher_indices = torch.arange(num_envs, device=device)[~student_mask]
    if teacher_indices.numel() != teacher_num_envs or student_indices.unique().numel() != student_num_envs:
        raise RuntimeError("Failed to construct the requested teacher/student environment split.")
    return teacher_indices, student_indices


__all__ = ["MoECTS"]
