"""Configuration dataclasses for the AME-2 Teacher PPO and Student PPO_IL runner."""
from __future__ import annotations

from dataclasses import MISSING, dataclass, field

try:
    from isaaclab.utils.configclass import configclass
    from rsl_rl.base.base_runner_config import RslRlBaseRunnerCfg
except ModuleNotFoundError:
    configclass = dataclass

    @dataclass
    class RslRlBaseRunnerCfg:  # type: ignore[no-redef]
        class_name: str = MISSING
        seed: int = 42
        device: str = "cuda:0"
        num_steps_per_env: int = 24
        max_iterations: int = 10000
        obs_groups: dict[str, list[str]] = field(default_factory=dict)
        clip_actions: float | None = None
        clip_rewards: float | None = None
        save_interval: int = 250
        log_interval: int = 10
        experiment_name: str = "thunder_vision_ame2"
        run_name: str = ""
        logger: str = "tensorboard"
        resume: bool = False
        load_run: str = ".*"
        load_checkpoint: str = "model_.*.pt"


@configclass
class Ame2PolicyCfg:
    """AME-2 Actor-Critic network architecture hyperparameters (full official ETH RSL spec)."""

    is_student: bool = False
    num_heads: int = 32
    d_local: int = 96
    d_global: int = 64
    d_prop_emb: int = 128
    prop_hidden_dims: tuple[int, ...] = (512, 512)
    query_hidden_dims: tuple[int, ...] = (512, 512)
    decoder_hidden_dims: tuple[int, ...] = (512, 512)
    critic_hidden_dims: tuple[int, ...] = (512, 512)
    critic_num_experts: int = 16
    init_noise_std: float = 1.0
    noise_std_type: str = "log"
    min_noise_std: float = 0.05
    max_noise_std: float = 1.25
    recent_steps: int = 3


@configclass
class Ame2AlgorithmCfg:
    """PPO + optional Teacher->Student PPO_IL distillation hyperparameters."""

    num_learning_epochs: int = 5
    num_mini_batches: int = 4
    clip_param: float = 0.2
    gamma: float = 0.99
    lam: float = 0.95
    value_loss_coef: float = 1.0
    use_clipped_value_loss: bool = True
    renorm_max_value_loss: float | None = 100.0
    multi_head_critic: bool = True
    entropy_coef: float = 0.005
    entropy_coef_final: float = 0.0015
    entropy_anneal_start: int = 5000
    entropy_anneal_end: int = 25000
    optimizer: str = "muon"
    learning_rate: float = 1.0e-3
    max_learning_rate: float = 1.0e-3
    max_grad_norm: float = 1.0
    schedule: str = "adaptive"
    desired_kl: float = 0.01
    normalize_advantage_per_mini_batch: bool = False
    use_bf16: bool = False
    max_micro_batch_size: int = 12288

    # Phase 2 Student PPO_IL distillation parameters (inactive when teacher_path is None)
    teacher_path: str | None = None
    imitation_coef: float = 0.02
    repr_coef: float = 0.20
    rl_switch_point: int = 2500
    switched_lr: float = 1.0e-4

    # Exact Thunder sagittal symmetry augmentation
    symmetry_class: str | None = None
    use_symmetric_augmentation: bool = False
    symmetry_for_critic_only: bool = False


@configclass
class Ame2RunnerCfg(RslRlBaseRunnerCfg):
    """RSL-RL runner config for AME-2 Teacher & Student tasks."""

    class_name: str = "rsl_rl.ame2.runner:Ame2Runner"
    num_steps_per_env: int = 24
    max_iterations: int = 15000
    save_interval: int = 250
    log_interval: int = 5
    clip_actions: float | None = None
    clip_rewards: float | None = 10.0
    experiment_name: str = "thunder_vision_ame2"
    obs_groups: dict[str, list[str]] = field(
        default_factory=lambda: {
            "policy": ["teacher_prop", "teacher_mapping"],
            "critic": ["critic_prop", "critic_contacts", "critic_mapping"],
        }
    )
    policy: Ame2PolicyCfg = field(default_factory=Ame2PolicyCfg)
    algorithm: Ame2AlgorithmCfg = field(default_factory=Ame2AlgorithmCfg)
