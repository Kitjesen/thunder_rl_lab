# Copyright (c) 2026 Tianyang Wu
# SPDX-License-Identifier: MIT

"""Concurrent teacher/student PPO with a mixture-of-experts student encoder."""

from __future__ import annotations

from collections.abc import Generator
from contextlib import nullcontext
import math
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
        mirror_loss_coef: float = 0.0,
        mirror_loss_l1_scale: float = 0.0,
        student_ppo_grad_coef: float = 0.0,
        student_distill_teacher_ratio: float = 0.0,
        min_policy_std: float = 0.02,
        learning_rate: float = 0.001,
        student_encoder_learning_rate: float = 0.001,
        max_grad_norm: float = 1.0,
        use_clipped_value_loss: bool = True,
        schedule: str = "adaptive",
        desired_kl: float = 0.01,
        teacher_env_ratio: float = 0.75,
        normalize_advantage_per_mini_batch: bool = False,
        device: str = "cpu",
        symmetry: Any | None = None,
        multi_gpu_cfg: dict[str, int] | None = None,
    ) -> None:
        if not isinstance(policy, ActorCriticMoECTS):
            raise TypeError(f"MoECTS requires ActorCriticMoECTS, got {type(policy).__name__}.")
        if not 0.0 < teacher_env_ratio < 1.0:
            raise ValueError(f"teacher_env_ratio must be in (0, 1), got {teacher_env_ratio}.")

        super().__init__(policy, learning_rate, device, multi_gpu_cfg)
        self.storage = storage
        self.transition = MoeCtsRolloutStorage.Transition()
        self.symmetry = symmetry

        expected_teacher_envs = max(int(num_envs * teacher_env_ratio), 1)
        if storage.teacher_num_envs != expected_teacher_envs:
            raise ValueError(
                f"Storage has {storage.teacher_num_envs} teacher environments, expected {expected_teacher_envs}."
            )
        self.teacher_num_envs = expected_teacher_envs
        self.student_num_envs = int(num_envs - expected_teacher_envs)
        if self.student_num_envs < 1:
            raise ValueError("MoE-CTS requires at least one student environment.")
        self.teacher_env_idxs, self.student_env_idxs = _split_environment_indices(
            num_envs,
            self.teacher_num_envs,
            self.device,
        )

        optimizer_groups: list[dict[str, Any]] = [
            {"params": self.policy.teacher_encoder.parameters()},
            {"params": self.policy.critic.parameters()},
            {"params": self.policy.actor.parameters()},
        ]
        if hasattr(self.policy, "std"):
            optimizer_groups.append({"params": [self.policy.std]})
        elif hasattr(self.policy, "log_std"):
            optimizer_groups.append({"params": [self.policy.log_std]})
        dev = torch.device(device)
        self._use_bf16 = dev.type == "cuda" and torch.cuda.is_bf16_supported()
        self._use_fused_adam = dev.type == "cuda"
        adam_kwargs: dict[str, Any] = {"fused": True} if self._use_fused_adam else {}
        self.optimizer = optim.Adam(
            optimizer_groups,
            lr=learning_rate,
            betas=betas,
            weight_decay=weight_decay,
            **adam_kwargs,
        )
        self.optimizer_stu_enc = optim.Adam(
            self.policy.student_moe_encoder.parameters(),
            lr=student_encoder_learning_rate,
            betas=betas,
            weight_decay=weight_decay,
            **adam_kwargs,
        )

        self.clip_param = clip_param
        self.num_learning_epochs = num_learning_epochs
        self.num_mini_batches = num_mini_batches
        self.value_loss_coef = value_loss_coef
        self.entropy_coef = entropy_coef
        self.load_balance_coef = load_balance_coef
        if mirror_loss_coef < 0.0:
            raise ValueError(f"mirror_loss_coef must be non-negative, got {mirror_loss_coef}.")
        self.mirror_loss_coef = float(mirror_loss_coef)
        if mirror_loss_l1_scale < 0.0:
            raise ValueError(f"mirror_loss_l1_scale must be non-negative, got {mirror_loss_l1_scale}.")
        self.mirror_loss_l1_scale = float(mirror_loss_l1_scale)
        if student_ppo_grad_coef < 0.0:
            raise ValueError(f"student_ppo_grad_coef must be non-negative, got {student_ppo_grad_coef}.")
        self.student_ppo_grad_coef = float(student_ppo_grad_coef)
        if not 0.0 <= student_distill_teacher_ratio <= 1.0:
            raise ValueError(
                f"student_distill_teacher_ratio must be in [0, 1], got {student_distill_teacher_ratio}."
            )
        self.student_distill_teacher_ratio = float(student_distill_teacher_ratio)
        if not math.isfinite(min_policy_std) or min_policy_std <= 0.0:
            raise ValueError(f"min_policy_std must be finite and positive, got {min_policy_std}.")
        self.min_policy_std = float(min_policy_std)
        self.gamma = gamma
        self.lam = lam
        self.max_grad_norm = max_grad_norm
        self.use_clipped_value_loss = use_clipped_value_loss
        self.desired_kl = desired_kl
        self.schedule = schedule
        self.normalize_advantage_per_mini_batch = normalize_advantage_per_mini_batch

    def act(self, obs: TensorDict) -> torch.Tensor:
        teacher_obs = obs[self.teacher_env_idxs]
        student_obs = obs[self.student_env_idxs]
        teacher_results = self._policy_results(teacher_obs, is_teacher=True)
        student_results = self._policy_results(student_obs, is_teacher=False)
        results = [torch.cat([teacher, student], dim=0) for teacher, student in zip(teacher_results, student_results)]
        self.transition.actions = results[0]
        self.transition.values = results[1]
        self.transition.actions_log_prob = results[2]
        self.transition.action_mean = results[3]
        self.transition.action_sigma = results[4]
        self.transition.observations = torch.cat([teacher_obs, student_obs], dim=0)

        reordered_actions = torch.empty_like(self.transition.actions)
        reordered_actions[self.teacher_env_idxs] = self.transition.actions[: self.teacher_num_envs]
        reordered_actions[self.student_env_idxs] = self.transition.actions[self.teacher_num_envs :]
        return reordered_actions

    def _policy_results(self, obs: TensorDict, is_teacher: bool) -> tuple[torch.Tensor, ...]:
        with torch.no_grad():
            actions, values, log_prob, mean, std, _ = self.policy.act_and_evaluate(
                obs,
                is_teacher=is_teacher,
                use_bf16=self._use_bf16,
            )
        return (
            actions.detach(),
            values.detach(),
            log_prob.detach(),
            mean.detach(),
            std.detach(),
        )

    def process_env_step(
        self,
        obs: TensorDict,
        rewards: torch.Tensor,
        dones: torch.Tensor,
        extras: dict[str, Any],
    ) -> None:
        self.policy.update_normalization(obs)
        teacher_indices = self.teacher_env_idxs
        student_indices = self.student_env_idxs
        rewards = rewards.clone()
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
            t_adv = storage.advantages[:, : self.teacher_num_envs]
            s_adv = storage.advantages[:, self.teacher_num_envs :]
            storage.advantages[:, : self.teacher_num_envs] = (t_adv - t_adv.mean()) / (
                t_adv.std(unbiased=False) + 1e-8
            )
            storage.advantages[:, self.teacher_num_envs :] = (s_adv - s_adv.mean()) / (
                s_adv.std(unbiased=False) + 1e-8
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
        original_mask = torch.ones(teacher_samples + student_samples, dtype=torch.bool, device=self.device)
        if self.symmetry is not None:
            num_aug = int(self.symmetry.num_aug)
            original_mask = self.symmetry.get_original_mask(teacher_samples, student_samples, self.device)

        # Materialize the num_mini_batches augmented slices once and reuse them across all
        # PPO and student epochs (10x fewer gathers and symmetry reflections, bit-identical order).
        prepared_batches = list(
            self._mini_batch_generator(teacher_samples, batch_indices, num_epochs=1)
        )
        augmented_teacher_samples = teacher_samples * num_aug
        augmented_student_samples = student_samples * num_aug
        if self.symmetry is not None and num_aug > 1:
            prepared_batches = self._recompute_augmented_old_log_probs(
                prepared_batches,
                teacher_samples,
                student_samples,
                augmented_teacher_samples,
                augmented_student_samples,
            )
        totals, num_updates = self._update_ppo_batches(
            prepared_batches,
            augmented_teacher_samples,
            augmented_student_samples,
            original_mask,
        )
        if num_updates == 0:
            raise RuntimeError("MoE-CTS received no PPO mini-batches.")

        # The distributed gradient reducer walks every policy parameter. Clear the
        # PPO gradients so the student-only pass cannot reduce stale actor/critic
        # gradients from the final PPO mini-batch.
        self.optimizer.zero_grad(set_to_none=True)
        if self.student_ppo_grad_coef > 0.0:
            self.optimizer_stu_enc.zero_grad(set_to_none=True)
        student_totals, student_updates = self._update_student_batches(
            prepared_batches,
            augmented_teacher_samples,
        )
        if student_updates != num_updates:
            raise RuntimeError(
                f"MoE-CTS generated {num_updates} PPO mini-batches but {student_updates} student mini-batches."
            )

        totals.update(student_totals)
        del prepared_batches
        self.storage.clear()
        return {name: float(value.item()) / num_updates for name, value in totals.items()}

    def ensure_fused_optimizers(self) -> None:
        """Re-enable fused CUDA Adam after loading a checkpoint saved with non-fused Adam."""
        if not self._use_fused_adam:
            return
        for opt in (self.optimizer, self.optimizer_stu_enc):
            for group in opt.param_groups:
                params = group["params"]
                if not params or not all(p.is_cuda and p.is_floating_point() for p in params):
                    continue
                group["fused"] = True
                for param in params:
                    state = opt.state.get(param)
                    if state and "step" in state and torch.is_tensor(state["step"]):
                        state["step"] = state["step"].to(device=param.device, dtype=torch.float32)

    def _update_ppo_batches(
        self,
        prepared_batches: list[tuple[Any, ...]],
        teacher_samples: int,
        student_samples: int,
        original_mask: torch.Tensor,
    ) -> tuple[dict[str, torch.Tensor], int]:
        use_mirror_loss = self.symmetry is not None and self.mirror_loss_coef > 0.0
        use_student_ppo_grad = self.student_ppo_grad_coef > 0.0
        zero = torch.zeros((), device=self.device, dtype=torch.float32)
        totals: dict[str, torch.Tensor] = {"value": zero.clone(), "surrogate": zero.clone(), "entropy": zero.clone()}
        if use_mirror_loss:
            if int(self.symmetry.num_aug) != 2 or teacher_samples % 2 != 0 or student_samples % 2 != 0:
                raise ValueError("MoE-CTS mirror_loss requires num_aug == 2 with paired original/mirrored segments.")
            totals["mirror"] = zero.clone()
        ppo_params = [parameter for group in self.optimizer.param_groups for parameter in group["params"]]
        stu_params = list(self.policy.student_moe_encoder.parameters()) if use_student_ppo_grad else []
        num_updates = 0
        final_epoch_kls: list[torch.Tensor] = []
        mid_iter_damped = False
        for epoch_idx in range(self.num_learning_epochs):
            for mb_idx, batch in enumerate(prepared_batches):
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
                if self.normalize_advantage_per_mini_batch:
                    with torch.no_grad():
                        advantages_batch = advantages_batch.clone()
                        t_adv = advantages_batch[:teacher_samples]
                        s_adv = advantages_batch[teacher_samples:student_stop]
                        advantages_batch[:teacher_samples] = (t_adv - t_adv.mean()) / (
                            t_adv.std(unbiased=False) + 1e-8
                        )
                        advantages_batch[teacher_samples:student_stop] = (s_adv - s_adv.mean()) / (
                            s_adv.std(unbiased=False) + 1e-8
                        )

                teacher_results = self._batch_policy_results(
                    obs_batch[:teacher_samples], actions_batch[:teacher_samples], True
                )
                student_results = self._batch_policy_results(
                    obs_batch[teacher_samples:student_stop],
                    actions_batch[teacher_samples:student_stop],
                    False,
                    detach_student_encoder=not use_student_ppo_grad,
                )
                actions_log_prob_batch, value_batch, mu_batch, sigma_batch, entropy_batch = [
                    torch.cat([teacher, student], dim=0)
                    for teacher, student in zip(teacher_results, student_results)
                ]

                if self.desired_kl is not None and self.schedule == "adaptive" and not (epoch_idx == 0 and mb_idx == 0):
                    kl_mean = self._compute_kl_mean(mu_batch, sigma_batch, old_mu_batch, old_sigma_batch, original_mask)
                    if epoch_idx == self.num_learning_epochs - 1:
                        final_epoch_kls.append(kl_mean)
                    elif not mid_iter_damped and float(kl_mean.item()) > self.desired_kl * 4.0:
                        self._apply_adaptive_lr_step(kl_mean)
                        mid_iter_damped = True

                log_ratio = (actions_log_prob_batch - old_actions_log_prob_batch.squeeze(-1)).clamp(-20.0, 20.0)
                ratio = torch.exp(log_ratio)
                adv = advantages_batch.squeeze(-1)
                surrogate = -adv * ratio
                surrogate_clipped = -adv * torch.clamp(
                    ratio,
                    1.0 - self.clip_param,
                    1.0 + self.clip_param,
                )
                surrogate_losses = torch.max(surrogate, surrogate_clipped)
                # Dual-Clip PPO (Ye et al., AAAI 2020): cap negative-advantage tail outliers (ratio > 3.0)
                # so single-sample high-leverage spikes at converged std (~0.13) never explode gradients or NaN.
                surrogate_losses = torch.where(
                    adv < 0.0,
                    torch.minimum(surrogate_losses, -3.0 * adv),
                    surrogate_losses,
                )
                surrogate_loss = (
                    surrogate_losses[:teacher_samples].mean() + surrogate_losses[teacher_samples:student_stop].mean()
                )

                if self.use_clipped_value_loss:
                    value_clipped = target_values_batch + (value_batch - target_values_batch).clamp(
                        -self.clip_param,
                        self.clip_param,
                    )
                    value_loss = torch.max(
                        (value_batch - returns_batch).pow(2),
                        (value_clipped - returns_batch).pow(2),
                    ).mean()
                else:
                    value_loss = (returns_batch - value_batch).pow(2).mean()

                loss = (
                    surrogate_loss
                    + self.value_loss_coef * value_loss
                    - self.entropy_coef * entropy_batch[original_mask].mean()
                )
                if use_mirror_loss:
                    t_orig = teacher_samples // 2
                    s_orig = student_samples // 2
                    mu_orig = torch.cat([mu_batch[:t_orig], mu_batch[teacher_samples : teacher_samples + s_orig]], dim=0)
                    mu_mir = torch.cat(
                        [mu_batch[t_orig:teacher_samples], mu_batch[teacher_samples + s_orig : student_stop]], dim=0
                    )
                    sigma_orig = torch.cat(
                        [sigma_batch[:t_orig], sigma_batch[teacher_samples : teacher_samples + s_orig]], dim=0
                    )
                    sigma_mir = torch.cat(
                        [sigma_batch[t_orig:teacher_samples], sigma_batch[teacher_samples + s_orig : student_stop]], dim=0
                    )
                    mu_diff = mu_mir - self.symmetry.mapper.reverse_joints(mu_orig)
                    sigma_diff = sigma_mir - self.symmetry.mapper.permute_joints(sigma_orig)
                    mirror_loss = mu_diff.pow(2).mean() + sigma_diff.pow(2).mean()
                    if self.mirror_loss_l1_scale > 0.0:
                        eps = 1.0e-6
                        root_eps = 1.0e-3
                        # Apply gentle Charbonnier L1 strictly to deterministic action mean mu_diff
                        # so static L/R zero-offset bias is eliminated without crushing exploration std.
                        mirror_l1 = torch.sqrt(mu_diff.pow(2) + eps).mean() - root_eps
                        mirror_loss = mirror_loss + self.mirror_loss_l1_scale * mirror_l1
                    loss = loss + self.mirror_loss_coef * mirror_loss
                    totals["mirror"] += mirror_loss.detach()

                self.optimizer.zero_grad(set_to_none=True)
                if use_student_ppo_grad:
                    self.optimizer_stu_enc.zero_grad(set_to_none=True)
                loss.backward()
                if self.is_multi_gpu:
                    self.reduce_parameters()
                ppo_grad_norm = nn.utils.clip_grad_norm_(ppo_params, self.max_grad_norm)
                if torch.isfinite(loss) and torch.isfinite(ppo_grad_norm):
                    self.optimizer.step()
                    if not self.policy.state_dependent_std:
                        with torch.no_grad():
                            if self.policy.noise_std_type == "scalar" and hasattr(self.policy, "std"):
                                self.policy.std.clamp_(min=self.min_policy_std)
                            elif self.policy.noise_std_type == "log" and hasattr(self.policy, "log_std"):
                                self.policy.log_std.clamp_(min=math.log(self.min_policy_std))
                if use_student_ppo_grad:
                    stu_grad_norm = nn.utils.clip_grad_norm_(stu_params, self.max_grad_norm)
                    if torch.isfinite(loss) and torch.isfinite(stu_grad_norm):
                        base_lrs = [group["lr"] for group in self.optimizer_stu_enc.param_groups]
                        ppo_lr = self.student_ppo_grad_coef * float(self.learning_rate)
                        try:
                            for group, base_lr in zip(self.optimizer_stu_enc.param_groups, base_lrs):
                                group["lr"] = min(float(base_lr), ppo_lr)
                            self.optimizer_stu_enc.step()
                        finally:
                            for group, base_lr in zip(self.optimizer_stu_enc.param_groups, base_lrs):
                                group["lr"] = base_lr

                totals["value"] += value_loss.detach()
                totals["surrogate"] += surrogate_loss.detach()
                totals["entropy"] += entropy_batch.mean().detach()
                num_updates += 1
        if final_epoch_kls:
            self._apply_adaptive_lr_step(torch.stack(final_epoch_kls).mean())
        return totals, num_updates

    def _recompute_augmented_old_log_probs(
        self,
        prepared_batches: list[tuple[Any, ...]],
        teacher_orig: int,
        student_orig: int,
        augmented_teacher_samples: int,
        augmented_student_samples: int,
    ) -> list[tuple[Any, ...]]:
        """Evaluate true old-policy log_prob(a_mir | s_mir) on augmented slices before PPO step 0."""
        t_aug = slice(teacher_orig, augmented_teacher_samples)
        s_aug = slice(augmented_teacher_samples + student_orig, augmented_teacher_samples + augmented_student_samples)
        updated: list[tuple[Any, ...]] = []
        with torch.no_grad():
            for batch in prepared_batches:
                obs_batch = batch[0]
                actions_batch = batch[1]
                old_lp = batch[5].clone()
                if t_aug.stop > t_aug.start:
                    t_lp = self._batch_policy_results(obs_batch[t_aug], actions_batch[t_aug], True)[0]
                    old_lp[t_aug] = t_lp.view_as(old_lp[t_aug]).detach()
                if s_aug.stop > s_aug.start:
                    s_lp = self._batch_policy_results(
                        obs_batch[s_aug],
                        actions_batch[s_aug],
                        False,
                        detach_student_encoder=True,
                    )[0]
                    old_lp[s_aug] = s_lp.view_as(old_lp[s_aug]).detach()
                updated.append((*batch[:5], old_lp, *batch[6:]))
        return updated

    def _update_student_batches(
        self,
        prepared_batches: list[tuple[Any, ...]],
        teacher_samples: int,
    ) -> tuple[dict[str, torch.Tensor], int]:
        zero = torch.zeros((), device=self.device, dtype=torch.float32)
        totals: dict[str, torch.Tensor] = {"mean_latent_loss": zero.clone(), "mean_load_balance_loss": zero.clone()}
        amp_ctx = (
            torch.amp.autocast("cuda", dtype=torch.bfloat16)
            if self._use_bf16
            else nullcontext()
        )
        # Teacher encoder is frozen during student distillation: precompute its targets once per mini-batch.
        # Optionally mix a balanced L/R-paired slice of teacher rollouts so the blind student encoder
        # receives L7-L9 high-difficulty stair trajectories alongside on-policy student rollouts.
        cached_pairs: list[tuple[torch.Tensor, torch.Tensor]] = []
        num_aug = int(self.symmetry.num_aug) if self.symmetry is not None else 1
        t_orig = teacher_samples // num_aug if num_aug > 1 else teacher_samples
        n_t_mix = (
            min(t_orig, max(1, int(round(t_orig * self.student_distill_teacher_ratio))))
            if self.student_distill_teacher_ratio > 0.0 and t_orig > 0
            else 0
        )
        with torch.no_grad(), amp_ctx:
            for batch in prepared_batches:
                obs_batch = batch[0]
                all_actor_obs = self.policy.get_actor_obs(obs_batch)
                all_critic_obs = self.policy.get_critic_obs(obs_batch)
                if n_t_mix > 0:
                    if num_aug > 1:
                        t_parts_a = [all_actor_obs[k * t_orig : k * t_orig + n_t_mix] for k in range(num_aug)]
                        t_parts_c = [all_critic_obs[k * t_orig : k * t_orig + n_t_mix] for k in range(num_aug)]
                        actor_raw = torch.cat([*t_parts_a, all_actor_obs[teacher_samples:]], dim=0)
                        critic_raw = torch.cat([*t_parts_c, all_critic_obs[teacher_samples:]], dim=0)
                    else:
                        actor_raw = torch.cat([all_actor_obs[:n_t_mix], all_actor_obs[teacher_samples:]], dim=0)
                        critic_raw = torch.cat([all_critic_obs[:n_t_mix], all_critic_obs[teacher_samples:]], dim=0)
                else:
                    actor_raw = all_actor_obs[teacher_samples:]
                    critic_raw = all_critic_obs[teacher_samples:]
                actor_obs_s = self.policy.actor_obs_normalizer(actor_raw)
                critic_obs_s = self.policy.critic_obs_normalizer(critic_raw)
                teacher_latent = self.policy.encode_teacher(critic_obs_s).float()
                cached_pairs.append((actor_obs_s, teacher_latent))

        stu_params = list(self.policy.student_moe_encoder.parameters())
        student_updates = 0
        for _ in range(self.num_learning_epochs):
            for actor_obs_s, teacher_latent in cached_pairs:
                with amp_ctx:
                    student_latent, gating_weights = self.policy.student_moe_encoder(actor_obs_s)
                student_latent_f = student_latent.float()
                gating_weights_f = gating_weights.float()
                latent_loss = (teacher_latent - student_latent_f).pow(2).mean()
                mean_usage = gating_weights_f.mean(dim=0)
                target_usage = torch.full_like(mean_usage, 1.0 / gating_weights_f.shape[1])
                load_balance_loss = (mean_usage - target_usage).pow(2).mean()
                student_loss = latent_loss + self.load_balance_coef * load_balance_loss

                self.optimizer_stu_enc.zero_grad(set_to_none=True)
                student_loss.backward()
                if self.is_multi_gpu:
                    self.reduce_parameters()
                stu_distill_grad_norm = nn.utils.clip_grad_norm_(stu_params, self.max_grad_norm)
                if torch.isfinite(student_loss) and torch.isfinite(stu_distill_grad_norm):
                    self.optimizer_stu_enc.step()
                totals["mean_latent_loss"] += latent_loss.detach()
                totals["mean_load_balance_loss"] += load_balance_loss.detach()
                student_updates += 1
        return totals, student_updates

    def _mini_batch_generator(
        self,
        teacher_samples: int,
        batch_indices: tuple[torch.Tensor, torch.Tensor],
        num_epochs: int | None = None,
    ) -> Generator:
        generator = self.storage.mini_batch_generator(
            self.num_mini_batches,
            self.num_learning_epochs if num_epochs is None else num_epochs,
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
        detach_student_encoder: bool = True,
    ) -> tuple[torch.Tensor, ...]:
        _, values, log_prob, mean, std, entropy = self.policy.act_and_evaluate(
            obs,
            actions,
            is_teacher=is_teacher,
            detach_student_encoder=detach_student_encoder,
            use_bf16=self._use_bf16,
        )
        return (log_prob, values, mean, std, entropy)

    def _compute_kl_mean(
        self,
        mu: torch.Tensor,
        sigma: torch.Tensor,
        old_mu: torch.Tensor,
        old_sigma: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        with torch.inference_mode():
            sig = sigma[mask].clamp_min(1.0e-5)
            old_sig = old_sigma[mask].clamp_min(1.0e-5)
            kl = torch.sum(
                torch.log(sig / old_sig + 1.0e-5)
                + (torch.square(old_sig) + torch.square(old_mu[mask] - mu[mask]))
                / (2.0 * torch.square(sig))
                - 0.5,
                dim=-1,
            )
            kl_mean = torch.mean(kl)
            if self.is_multi_gpu:
                torch.distributed.all_reduce(kl_mean, op=torch.distributed.ReduceOp.SUM)
                kl_mean /= self.gpu_world_size
            return kl_mean

    def _apply_adaptive_lr_step(self, kl_mean: torch.Tensor) -> None:
        if self.desired_kl is None or self.schedule != "adaptive":
            return
        with torch.inference_mode():
            if self.gpu_global_rank == 0 and torch.isfinite(kl_mean):
                if kl_mean > self.desired_kl * 2.0:
                    self.learning_rate = max(1.0e-5, self.learning_rate / 1.5)
                elif 0.0 < kl_mean < self.desired_kl / 2.0:
                    self.learning_rate = min(1.0e-2, self.learning_rate * 1.5)
            if self.is_multi_gpu:
                learning_rate = torch.tensor(self.learning_rate, device=self.device)
                torch.distributed.broadcast(learning_rate, src=0)
                self.learning_rate = learning_rate.item()
            for param_group in self.optimizer.param_groups:
                param_group["lr"] = self.learning_rate

    def _adapt_learning_rate(
        self,
        mu: torch.Tensor,
        sigma: torch.Tensor,
        old_mu: torch.Tensor,
        old_sigma: torch.Tensor,
        mask: torch.Tensor,
    ) -> None:
        if self.desired_kl is None or self.schedule != "adaptive":
            return
        kl_mean = self._compute_kl_mean(mu, sigma, old_mu, old_sigma, mask)
        self._apply_adaptive_lr_step(kl_mean)


def _split_environment_indices(
    num_envs: int,
    teacher_num_envs: int,
    device: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Distribute student environments evenly while preserving the reference 3:1 split."""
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
