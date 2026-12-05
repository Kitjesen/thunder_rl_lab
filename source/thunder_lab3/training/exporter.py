"""Stateless NEWPOSE / Handstand deployment: frame-major history -> actions16 (optional ExactSym + fast export)."""

import copy
from pathlib import Path

import torch

from thunder_lab3.tasks.handstand.config import (
    HANDSTAND_ACTION_PERM_16,
    HANDSTAND_FRAME_PERM_54,
    HANDSTAND_FRAME_SIGN_54,
    HANDSTAND_HISTORY_LEN,
)


class ThunderHistoryPolicy(torch.nn.Module):
    def __init__(self, policy, *, exact_symmetry: bool | None = None):
        super().__init__()
        if (policy.num_actor_obs, policy.num_single_obs, policy.num_actions) not in ((500, 50, 16), (530, 53, 16), (540, 54, 16), (570, 57, 16)):
            raise ValueError("Unsupported Thunder observation/action shape")
        if policy.state_dependent_std:
            raise ValueError("The frozen NEWPOSE policy does not use state-dependent std")
        self.actor_obs_dim: int = int(policy.num_actor_obs)
        self.frame_dim: int = int(policy.num_single_obs)
        self.history_len: int = int(self.actor_obs_dim // self.frame_dim)
        auto_sym = getattr(policy, "_exact_symmetry_mapper", None) is not None and self.frame_dim == 54
        self.exact_symmetry: bool = bool(auto_sym if exact_symmetry is None else exact_symmetry)
        if self.exact_symmetry and self.frame_dim != 54:
            raise ValueError(f"exact_symmetry is currently defined for 54-D handstand frames, got {self.frame_dim}")
        self.encoder = copy.deepcopy(policy.student_moe_encoder).cpu().eval()
        self.actor = copy.deepcopy(policy.actor).cpu().eval()
        self.history_normalizer = copy.deepcopy(policy.actor_obs_normalizer).cpu().eval()
        self.frame_normalizer = copy.deepcopy(policy.single_obs_normalizer).cpu().eval()
        self.register_buffer("frame_perm", torch.tensor(HANDSTAND_FRAME_PERM_54, dtype=torch.long))
        self.register_buffer("frame_sign", torch.tensor(HANDSTAND_FRAME_SIGN_54, dtype=torch.float32))
        self.register_buffer("action_perm", torch.tensor(HANDSTAND_ACTION_PERM_16, dtype=torch.long))

    def _forward_raw(self, history: torch.Tensor) -> torch.Tensor:
        latent, _ = self.encoder(self.history_normalizer(history))
        return self.actor(torch.cat((latent, self.frame_normalizer(history[:, -self.frame_dim:])), dim=-1))

    def forward(self, history: torch.Tensor) -> torch.Tensor:
        if history.dim() != 2 or history.shape[-1] != self.actor_obs_dim:
            raise ValueError("Expected batch x history frame-major tensor, current frame last")
        if not self.exact_symmetry:
            return self._forward_raw(history)
        frames = history.reshape(-1, self.history_len, self.frame_dim)
        mir_hist = (frames.index_select(-1, self.frame_perm) * self.frame_sign).reshape(-1, self.actor_obs_dim)
        both = self._forward_raw(torch.cat((history, mir_hist), dim=0))
        orig, mir_raw = both.chunk(2, dim=0)
        mir = -mir_raw.index_select(-1, self.action_perm)
        return 0.5 * (orig + mir)


def export_jit(policy, path, filename="policy.pt", *, exact_symmetry: bool | None = None):
    destination = Path(path) / filename
    destination.parent.mkdir(parents=True, exist_ok=True)
    module = ThunderHistoryPolicy(policy, exact_symmetry=exact_symmetry).eval()
    torch.jit.script(module).save(str(destination))
    return destination


def export_onnx(policy, path, filename="policy.onnx", verbose=False, *, exact_symmetry: bool | None = None):
    # Reuse the upstream serializer, supplying Thunder's forward/extraction.
    from rsl_rl.moe_cts.exporter import OnnxMoeCtsExporter
    module = ThunderHistoryPolicy(policy, exact_symmetry=exact_symmetry).eval()
    module.num_actor_obs = module.actor_obs_dim
    module.verbose = verbose
    OnnxMoeCtsExporter.export(module, str(path), filename)
    return Path(path) / filename


def export_checkpoint_fast(
    checkpoint_path,
    out_dir,
    *,
    jit_filename: str = "policy.pt",
    onnx_filename: str | None = None,
    exact_symmetry: bool = False,
):
    """Bit-exact standalone checkpoint exporter without Isaac Sim startup (~200x faster than play.py)."""
    from tensordict import TensorDict
    from rsl_rl.moe_cts.modules.actor_critic import ActorCriticMoECTS

    ckpt = torch.load(str(checkpoint_path), map_location="cpu", weights_only=False)
    state = ckpt["model_state_dict"]
    contract = ckpt.get("training_contract") or {}
    net = contract.get("network") or {}
    actor_obs_dim = int(state["student_moe_encoder.moe.experts.backbone.network.0.weight"].shape[1])
    critic_dim = int(state["teacher_encoder.0.network.0.weight"].shape[1])
    latent_dim = int(state["teacher_encoder.0.network.4.weight"].shape[0])
    actor_in = int(state["actor.network.0.weight"].shape[1])
    frame_dim = actor_in - latent_dim
    num_actions = int(state["std"].shape[0]) if "std" in state else int(state["log_std"].shape[0])

    dummy_obs = TensorDict(
        {
            "policy": torch.zeros(1, actor_obs_dim),
            "critic": torch.zeros(1, critic_dim),
            "single_obs": torch.zeros(1, frame_dim),
        },
        batch_size=[1],
    )
    policy = ActorCriticMoECTS(
        dummy_obs,
        {"policy": ["policy"], "critic": ["critic"]},
        num_actions,
        actor_obs_normalization=bool(net.get("actor_obs_normalization", False)),
        critic_obs_normalization=bool(net.get("critic_obs_normalization", False)),
        actor_hidden_dims=list(net.get("actor_hidden_dims", [512, 256, 128])),
        critic_hidden_dims=list(net.get("critic_hidden_dims", [512, 256, 128])),
        teacher_encoder_hidden_dims=list(net.get("teacher_encoder_hidden_dims", [512, 256])),
        student_encoder_hidden_dims=list(net.get("student_encoder_hidden_dims", [512, 256, 256])),
        expert_num=int(net.get("expert_num", 8)),
        latent_dim=latent_dim,
        norm_type=str(net.get("norm_type", "l2norm")),
        activation=str(net.get("activation", "elu")),
        init_noise_std=float(net.get("init_noise_std", 1.0)),
        noise_std_type=str(net.get("noise_std_type", "scalar")),
    ).eval()
    policy.load_state_dict(state)

    outputs = {"jit": export_jit(policy, out_dir, filename=jit_filename, exact_symmetry=exact_symmetry)}
    if onnx_filename is not None:
        outputs["onnx"] = export_onnx(policy, out_dir, filename=onnx_filename, exact_symmetry=exact_symmetry)
    return outputs
