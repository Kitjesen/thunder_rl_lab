"""Rollout storage for AME-2 PPO and PPO_IL (supports single-head & GCR-PPO multi-head critics)."""
from __future__ import annotations

from collections.abc import Iterator

import torch
from tensordict import TensorDict

from rsl_rl.base.storage.rollout_storage import RolloutStorage


class Ame2RolloutStorage(RolloutStorage):
    """On-policy rollout buffer storing multi-group TensorDict observations and per-head PPO statistics."""

    class Transition(RolloutStorage.Transition):
        def __init__(self) -> None:
            super().__init__()
            self.values: torch.Tensor | None = None
            self.actions_log_prob: torch.Tensor | None = None
            self.action_mean: torch.Tensor | None = None
            self.action_sigma: torch.Tensor | None = None

    def __init__(
        self,
        num_envs: int,
        num_transitions_per_env: int,
        obs: TensorDict,
        actions_shape: tuple[int, ...] | list[int],
        device: str = "cpu",
        num_reward_components: int = 1,
    ) -> None:
        super().__init__(num_envs, num_transitions_per_env, obs, actions_shape, device=device)
        k = int(num_reward_components)
        if k < 1:
            raise ValueError(f"num_reward_components must be >= 1, got {k}")
        self.num_reward_components = k
        self.rewards = torch.zeros(num_transitions_per_env, num_envs, k, device=self.device)
        self.values = torch.zeros(num_transitions_per_env, num_envs, k, device=self.device)
        self.returns = torch.zeros(num_transitions_per_env, num_envs, k, device=self.device)
        self.advantages = torch.zeros(num_transitions_per_env, num_envs, 1, device=self.device)
        self.actions_log_prob = torch.zeros(num_transitions_per_env, num_envs, 1, device=self.device)
        self.mu = torch.zeros(num_transitions_per_env, num_envs, *actions_shape, device=self.device)
        self.sigma = torch.zeros(num_transitions_per_env, num_envs, *actions_shape, device=self.device)

    def add_transition(self, transition: Transition) -> None:
        if self.step >= self.num_transitions_per_env:
            raise OverflowError("Rollout buffer overflow! You should call clear() before adding new transitions.")
        if transition.observations is None:
            raise ValueError("Transition observations must be populated before storage.")
        if transition.actions is None:
            raise ValueError("Transition actions must be populated before storage.")
        if transition.rewards is None:
            raise ValueError("Transition rewards must be populated before storage.")
        if transition.dones is None:
            raise ValueError("Transition dones must be populated before storage.")

        self.observations[self.step].copy_(transition.observations)
        self.actions[self.step].copy_(transition.actions)
        self.rewards[self.step].copy_(transition.rewards.view(self.num_envs, self.num_reward_components))
        self.dones[self.step].copy_(transition.dones.view(self.num_envs, 1))
        self._add_algorithm_transition(transition)
        self.step += 1

    def _add_algorithm_transition(self, transition: Transition) -> None:
        assert transition.values is not None
        assert transition.actions_log_prob is not None
        assert transition.action_mean is not None
        assert transition.action_sigma is not None
        self.values[self.step].copy_(transition.values.view(self.num_envs, self.num_reward_components))
        self.actions_log_prob[self.step].copy_(transition.actions_log_prob.view(self.num_envs, 1))
        self.mu[self.step].copy_(transition.action_mean)
        self.sigma[self.step].copy_(transition.action_sigma)

    def mini_batch_generator(
        self,
        num_mini_batches: int,
        num_epochs: int = 5,
    ) -> Iterator[tuple[TensorDict, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
        batch_size = self.num_envs * self.num_transitions_per_env
        mini_batch_size = max(1, batch_size // num_mini_batches)
        indices = torch.randperm(num_mini_batches * mini_batch_size, requires_grad=False, device=self.device)

        observations = self.observations.flatten(0, 1)
        actions = self.actions.flatten(0, 1)
        values = self.values.flatten(0, 1)
        returns = self.returns.flatten(0, 1)
        old_actions_log_prob = self.actions_log_prob.flatten(0, 1)
        advantages = self.advantages.flatten(0, 1)
        old_mu = self.mu.flatten(0, 1)
        old_sigma = self.sigma.flatten(0, 1)

        for _ in range(num_epochs):
            for i in range(num_mini_batches):
                start = i * mini_batch_size
                end = (i + 1) * mini_batch_size
                batch_idx = indices[start:end]
                yield (
                    observations[batch_idx],
                    actions[batch_idx],
                    values[batch_idx],
                    advantages[batch_idx],
                    returns[batch_idx],
                    old_actions_log_prob[batch_idx],
                    old_mu[batch_idx],
                    old_sigma[batch_idx],
                )
