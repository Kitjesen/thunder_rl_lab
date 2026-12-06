"""RSL-RL full-spec AME-2 runner configs for Thunder V5 Vision Teacher (Phase 1) and Student (Phase 2)."""
from __future__ import annotations

from isaaclab.utils import configclass
from rsl_rl.ame2.config import Ame2AlgorithmCfg, Ame2PolicyCfg, Ame2RunnerCfg

from .config import (
    VISION_ROLLOUT_STEPS,
    VISION_SAVE_INTERVAL,
    VISION_STUDENT_EXPERIMENT_NAME,
    VISION_STUDENT_MAX_ITERATIONS,
    VISION_TEACHER_EXPERIMENT_NAME,
    VISION_TEACHER_MAX_ITERATIONS,
)


@configclass
class ThunderVisionTeacherRunnerCfg(Ame2RunnerCfg):
    """Phase 1: Full-spec AME-2 Teacher (MLP_512 + 32-head MHA + 16-expert MoE Critic + Muon + L/R symmetry)."""

    experiment_name = VISION_TEACHER_EXPERIMENT_NAME
    num_steps_per_env = VISION_ROLLOUT_STEPS
    max_iterations = VISION_TEACHER_MAX_ITERATIONS
    save_interval = VISION_SAVE_INTERVAL
    log_interval = 5
    clip_rewards = 10.0
    obs_groups = {
        "policy": ["teacher_prop", "teacher_mapping"],
        "critic": ["critic_prop", "critic_contacts", "critic_mapping"],
    }
    policy = Ame2PolicyCfg(
        is_student=False,
        num_heads=32,
        d_local=96,
        d_global=64,
        d_prop_emb=128,
        prop_hidden_dims=(512, 512),
        query_hidden_dims=(512, 512),
        decoder_hidden_dims=(512, 512),
        critic_hidden_dims=(512, 512),
        critic_num_experts=16,
        init_noise_std=0.85,
        noise_std_type="log",
        min_noise_std=0.05,
        max_noise_std=1.25,
    )
    algorithm = Ame2AlgorithmCfg(
        num_learning_epochs=2,  # 2x exact L/R symmetry -> 4 effective passes/rollout
        num_mini_batches=4,
        clip_param=0.2,
        gamma=0.99,
        lam=0.95,
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        renorm_max_value_loss=100.0,
        multi_head_critic=True,
        entropy_coef=0.0005,
        entropy_coef_final=0.00015,
        entropy_anneal_start=3500,
        entropy_anneal_end=9000,
        optimizer="muon",
        learning_rate=1.0e-3,
        max_learning_rate=1.0e-3,
        max_grad_norm=1.0,
        schedule="adaptive",
        desired_kl=0.01,
        use_bf16=True,
        max_micro_batch_size=12288,
        teacher_path=None,
        symmetry_class="thunder_lab3.tasks.vision.mdp.symmetry:ThunderVisionSymmetry",
        use_symmetric_augmentation=True,
        symmetry_for_critic_only=False,
    )


@configclass
class ThunderVisionStudentRunnerCfg(Ame2RunnerCfg):
    """Phase 2: Full-spec AME-2 LSIO Student PPO_IL (distillation from frozen Teacher JIT -> RL fine-tuning)."""

    experiment_name = VISION_STUDENT_EXPERIMENT_NAME
    num_steps_per_env = VISION_ROLLOUT_STEPS
    max_iterations = VISION_STUDENT_MAX_ITERATIONS
    save_interval = VISION_SAVE_INTERVAL
    log_interval = 5
    clip_rewards = 10.0
    obs_groups = {
        "policy": ["student_prop_hist", "student_cmds", "neural_map"],
        "critic": ["critic_prop", "critic_contacts", "critic_mapping"],
    }
    policy = Ame2PolicyCfg(
        is_student=True,
        num_heads=32,
        d_local=96,
        d_global=64,
        d_prop_emb=128,
        prop_hidden_dims=(512, 512),
        query_hidden_dims=(512, 512),
        decoder_hidden_dims=(512, 512),
        critic_hidden_dims=(512, 512),
        critic_num_experts=16,
        init_noise_std=0.5,
        noise_std_type="log",
        min_noise_std=0.05,
        recent_steps=3,
    )
    algorithm = Ame2AlgorithmCfg(
        num_learning_epochs=2,  # 2x exact L/R symmetry -> 4 effective passes/rollout
        num_mini_batches=4,
        clip_param=0.2,
        gamma=0.99,
        lam=0.95,
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        renorm_max_value_loss=100.0,
        multi_head_critic=True,
        entropy_coef=0.003,
        entropy_coef_final=0.001,
        entropy_anneal_start=3000,
        entropy_anneal_end=7500,
        optimizer="muon",
        learning_rate=1.0e-3,
        max_learning_rate=1.0e-3,
        max_grad_norm=1.0,
        schedule="adaptive",
        desired_kl=0.008,
        use_bf16=True,
        max_micro_batch_size=12288,
        teacher_path=None,  # Pass via THUNDER_VISION_TEACHER_JIT or agent.algorithm.teacher_path=...
        imitation_coef=0.02,
        repr_coef=0.20,
        rl_switch_point=2500,
        switched_lr=1.0e-4,
        symmetry_class="thunder_lab3.tasks.vision.mdp.symmetry:ThunderVisionSymmetry",
        use_symmetric_augmentation=True,
        symmetry_for_critic_only=False,
    )
