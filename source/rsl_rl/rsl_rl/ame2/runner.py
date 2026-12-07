"""RSL-RL BaseRunner adapter for AME-2 Teacher PPO and Student PPO_IL."""
from __future__ import annotations

import copy
import os
from typing import Any

import torch
from tensordict import TensorDict

from rsl_rl.ame2.algorithm import Ame2PPO
from rsl_rl.ame2.exporter import export_ame2_jit, export_ame2_onnx
from rsl_rl.ame2.modules.models import AME2ActorCritic
from rsl_rl.ame2.storage import Ame2RolloutStorage
from rsl_rl.base.base_runner import BaseRunner
from rsl_rl.utils import resolve_callable


class Ame2Runner(BaseRunner):
    """On-policy runner for AME-2 Teacher (Phase 1) and Student PPO_IL (Phase 2)."""

    alg: Ame2PPO

    def __init__(self, env, train_cfg: dict, log_dir: str | None = None, device: str = "cpu") -> None:
        self._obs_sample: TensorDict | None = None
        super().__init__(env, copy.deepcopy(train_cfg), log_dir=log_dir, device=device)

    def _get_default_obs_sets(self) -> list[str]:
        return ["critic"]

    def _construct_algorithm(self, obs: TensorDict) -> Ame2PPO:
        self._obs_sample = obs.detach().to("cpu")
        p_cfg = dict(self.policy_cfg)
        a_cfg = dict(self.alg_cfg)

        # Multi-head critic (official AME-2 / GCR-PPO): one value head per active reward term
        use_mh = bool(a_cfg.get("multi_head_critic", True))
        unwrapped_env = getattr(self.env, "unwrapped", self.env)
        reward_manager = getattr(unwrapped_env, "reward_manager", None)
        step_dt = float(getattr(unwrapped_env, "step_dt", 1.0))
        active_terms = list(getattr(reward_manager, "active_terms", []) or [])
        num_critic_heads = len(active_terms) if (use_mh and len(active_terms) > 1) else 1
        if num_critic_heads > 1:
            print(f"[AME-2] Multi-head critic enabled: {num_critic_heads} value heads -> {active_terms}", flush=True)

        policy = AME2ActorCritic(
            obs=obs,
            num_actions=self.env.num_actions,
            is_student=bool(p_cfg.get("is_student", False)),
            num_heads=int(p_cfg.get("num_heads", 32)),
            d_local=int(p_cfg.get("d_local", 96)),
            d_global=int(p_cfg.get("d_global", 64)),
            d_prop_emb=int(p_cfg.get("d_prop_emb", 128)),
            prop_hidden_dims=tuple(p_cfg.get("prop_hidden_dims", (512, 512))),
            query_hidden_dims=tuple(p_cfg.get("query_hidden_dims", (512, 512))),
            decoder_hidden_dims=tuple(p_cfg.get("decoder_hidden_dims", (512, 512))),
            critic_hidden_dims=tuple(p_cfg.get("critic_hidden_dims", (512, 512))),
            critic_num_experts=int(p_cfg.get("critic_num_experts", 16)),
            num_critic_heads=num_critic_heads,
            init_noise_std=float(p_cfg.get("init_noise_std", 1.0)),
            noise_std_type=str(p_cfg.get("noise_std_type", "log")),
            min_noise_std=float(p_cfg.get("min_noise_std", 0.05)),
            max_noise_std=float(p_cfg.get("max_noise_std", 1.25)),
            recent_steps=int(p_cfg.get("recent_steps", 3)),
        )

        storage = Ame2RolloutStorage(
            num_envs=self.env.num_envs,
            num_transitions_per_env=int(self.cfg["num_steps_per_env"]),
            obs=obs,
            actions_shape=(self.env.num_actions,),
            device=self.device,
            num_reward_components=num_critic_heads,
        )

        symmetry = None
        if a_cfg.get("use_symmetric_augmentation", False) and a_cfg.get("symmetry_class"):
            sym_cls = resolve_callable(a_cfg["symmetry_class"])
            symmetry = sym_cls(self.env)

        teacher_path = os.environ.get("THUNDER_VISION_TEACHER_JIT") or a_cfg.get("teacher_path")

        return Ame2PPO(
            policy=policy,
            storage=storage,
            num_learning_epochs=int(a_cfg.get("num_learning_epochs", 5)),
            num_mini_batches=int(a_cfg.get("num_mini_batches", 4)),
            clip_param=float(a_cfg.get("clip_param", 0.2)),
            gamma=float(a_cfg.get("gamma", 0.99)),
            lam=float(a_cfg.get("lam", 0.95)),
            value_loss_coef=float(a_cfg.get("value_loss_coef", 1.0)),
            use_clipped_value_loss=bool(a_cfg.get("use_clipped_value_loss", True)),
            renorm_max_value_loss=a_cfg.get("renorm_max_value_loss", 100.0),
            entropy_coef=float(a_cfg.get("entropy_coef", 0.005)),
            entropy_coef_final=float(a_cfg.get("entropy_coef_final", 0.0015)),
            entropy_anneal_start=int(a_cfg.get("entropy_anneal_start", 5000)),
            entropy_anneal_end=int(a_cfg.get("entropy_anneal_end", 25000)),
            optimizer=str(a_cfg.get("optimizer", "muon")),
            learning_rate=float(a_cfg.get("learning_rate", 1.0e-3)),
            max_learning_rate=float(a_cfg.get("max_learning_rate", 1.0e-3)),
            max_grad_norm=float(a_cfg.get("max_grad_norm", 1.0)),
            schedule=str(a_cfg.get("schedule", "adaptive")),
            desired_kl=a_cfg.get("desired_kl", 0.01),
            normalize_advantage_per_mini_batch=bool(a_cfg.get("normalize_advantage_per_mini_batch", False)),
            use_bf16=bool(a_cfg.get("use_bf16", False)),
            max_micro_batch_size=int(a_cfg.get("max_micro_batch_size", 12288)),
            teacher_path=teacher_path,
            imitation_coef=float(a_cfg.get("imitation_coef", 0.02)),
            repr_coef=float(a_cfg.get("repr_coef", 0.20)),
            rl_switch_point=int(a_cfg.get("rl_switch_point", 2500)),
            switched_lr=float(a_cfg.get("switched_lr", 1.0e-4)),
            symmetry=symmetry,
            symmetry_for_critic_only=bool(a_cfg.get("symmetry_for_critic_only", False)),
            reward_manager=reward_manager if num_critic_heads > 1 else None,
            step_dt=step_dt,
            device=self.device,
            multi_gpu_cfg=self.multi_gpu_cfg,
        )

    def _checkpoint_state(self, infos: dict | None) -> dict[str, Any]:
        state = super()._checkpoint_state(infos)
        state["update_cnt"] = int(self.alg.update_cnt)
        state["learning_rate"] = float(self.alg.learning_rate)
        state["is_student"] = bool(self.alg.policy.is_student)
        return state

    def _load_checkpoint_state(self, loaded_dict: dict[str, Any], load_optimizer: bool) -> dict | None:
        state_dict = loaded_dict["model_state_dict"]
        cur_sd = self.alg.policy.state_dict()
        mismatched = [
            k for k, v in state_dict.items() if k in cur_sd and tuple(v.shape) != tuple(cur_sd[k].shape)
        ]
        if mismatched and not load_optimizer:
            bad_non_critic = [k for k in mismatched if not k.startswith("critic.")]
            if bad_non_critic:
                raise RuntimeError(
                    f"[AME-2] Cannot warmstart with mismatched non-critic shapes: {bad_non_critic}"
                )
            filtered = {
                k: v for k, v in state_dict.items() if k in cur_sd and tuple(v.shape) == tuple(cur_sd[k].shape)
            }
            self.alg.policy.load_state_dict(filtered, strict=False)
            self.current_learning_iteration = loaded_dict["iter"]
            infos = loaded_dict.get("infos")
            print(
                f"[AME-2] Shape-safe warmstart loaded {len(filtered)}/{len(cur_sd)} tensors "
                f"(re-initialized {len(mismatched)} expanded critic head tensors).",
                flush=True,
            )
        else:
            infos = super()._load_checkpoint_state(loaded_dict, load_optimizer)
        if "update_cnt" in loaded_dict:
            self.alg.update_cnt = int(loaded_dict["update_cnt"])
        if load_optimizer and "learning_rate" in loaded_dict:
            self.alg.learning_rate = float(loaded_dict["learning_rate"])
            for group in self.alg.optimizer.param_groups:
                group["lr"] = self.alg.learning_rate
        # Keep resumed action noise within max_noise_std (or explicit THUNDER_RESUME_STD_CAP) and clear stale std momentum
        std_cap_env = os.environ.get("THUNDER_RESUME_STD_CAP")
        std_cap = float(std_cap_env) if std_cap_env is not None else float(self.alg.policy.max_noise_std)
        std_floor_env = os.environ.get("THUNDER_WARMSTART_STD_FLOOR") if not load_optimizer else None
        if self.alg.policy.noise_std_type == "log" and hasattr(self.alg.policy, "log_std"):
            import math
            log_cap = math.log(max(std_cap, self.alg.policy.min_noise_std))
            with torch.no_grad():
                clipped = bool((self.alg.policy.log_std > log_cap).any().item())
                self.alg.policy.log_std.clamp_(max=log_cap)
                if std_floor_env is not None:
                    std_floor = min(float(std_floor_env), std_cap)
                    log_floor = math.log(max(std_floor, self.alg.policy.min_noise_std))
                    raised = bool((self.alg.policy.log_std < log_floor).any().item())
                    self.alg.policy.log_std.clamp_(min=log_floor)
                    if raised:
                        print(f"[AME-2] Raised warmstart action noise std floor to >= {std_floor:.2f}.", flush=True)
            if clipped:
                self.alg.optimizer.state.pop(self.alg.policy.log_std, None)
                print(f"[AME-2] Clamped resumed action noise std to <= {std_cap:.2f} and cleared stale log_std optimizer state.", flush=True)
        return infos

    def _after_save(self, iteration: int, final: bool) -> None:
        # Automatically export Teacher JIT alongside final checkpoints so Phase 2 can load directly
        if final and self.logger.log_dir is not None and not self.logger.disable_logs and not self.alg.policy.is_student:
            try:
                export_ame2_jit(
                    self.alg.policy,
                    self._obs_sample if self._obs_sample is not None else self.env.get_observations(),
                    path=os.path.join(self.logger.log_dir, "exported"),
                    filename="teacher_policy.pt",
                )
            except Exception as exc:
                print(f"[WARNING] Failed to auto-export teacher JIT at iter {iteration}: {exc}", flush=True)

    def export_policy_as_jit(
        self,
        path: str,
        normalizer: object | None = None,
        filename: str = "policy.pt",
        **kwargs: Any,
    ) -> str:
        del normalizer, kwargs
        sample = self._obs_sample if self._obs_sample is not None else self.env.get_observations()
        return export_ame2_jit(self.alg.policy, sample, path=path, filename=filename)

    def export_policy_as_onnx(
        self,
        path: str,
        normalizer: object | None = None,
        filename: str = "policy.onnx",
        verbose: bool = False,
    ) -> str:
        del normalizer
        sample = self._obs_sample if self._obs_sample is not None else self.env.get_observations()
        return export_ame2_onnx(self.alg.policy, sample, path=path, filename=filename, verbose=verbose)
