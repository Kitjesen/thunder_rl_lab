# MoE-CTS / Isaac Lab GPU 训练、导出与评测提速实战指南

本文档总结了 `Thunder-Handstand-Spin-v0`（16,384 并行环境，RTX 5090）从 `v3.0` 到 `v3.1` 实测有效的全链路提速经验，所有数据均来自同机同配置实测对比（零行为回退，142/142 单元测试通过）。

---

## 1. 实测总览（RTX 5090, 16,384 envs）

| 阶段 | 优化前 (`v3.0`) | 优化后 (`v3.1`, 含在线 `ExactSym`) | 实测提升 |
|---|---|---|---|
| **整轮训练吞吐** | `127,252 steps/s` (`3.090 s/iter`) | **`166,742 steps/s` (`2.359 s/iter`, 峰值 `169,619`)** | **+31.0%** |
| **PPO + 蒸馏 (`Learning`)** | `1.396 s/iter` | **`0.900 s/iter`** | **1.55× (`-35.5%`)** |
| **仿真采样 (`Collection`)** | `1.694 s/iter` | **`1.458 s/iter`** | **1.16× (`-13.9%`)** |
| **模型导出 (`.pt` / `.onnx`)** | `play.py ~60 s`（冷启 Isaac Sim） | **纯 JIT `~0.3 s` / `ExactSym` JIT+ONNX `2.54 s`** | **23–200×** |
| **CPU MuJoCo 评测** | PyTorch 默认多线程锁死 | 单线程 + 多进程并行 | **~15×** |

---

## 2. 六条最值钱的提速经验（按收益排序）

### 经验 1：干掉 `ActorCriticMoECTS` 的重复编码器前向 + 隐式废图
- **坑点**：
  1. `MoECTS._policy_results`（rollout 每步）与 `_batch_policy_results`（PPO 每个 minibatch）依次调用 `policy.act(obs)` 和 `policy.evaluate(obs)`，导致 `teacher_encoder` / 8-expert `student_moe_encoder` 在完全相同的 `obs` 上**跑了两遍**。
  2. `evaluate()` 在 student 分支**没加 `torch.no_grad()`**，先为 98K×540 的 8 专家 MoE 分配了数 GB autograd 中间激活，紧接着下一行直接 `latent.detach()` 全扔掉。
- **改法**（`rsl_rl/moe_cts/modules/actor_critic.py`, `algorithm.py`）：
  - 新增 `act_and_evaluate(obs, is_teacher)`，一次编码共享 `latent` 给 Actor 与 Critic；
  - `evaluate()` 的 student 分支强制包 `with torch.no_grad():`。

### 经验 2：把 `MoE` 分组 1×1 `Conv1d(groups=E)` 换成 `torch.bmm`
- **坑点**：`Experts` 用 `nn.Conv1d(..., kernel_size=1, groups=8)` 处理 `(98304, 2048, 1)`，走分组卷积调度，吃不满 Tensor Core。
- **改法**（`rsl_rl/moe_cts/modules/moe.py`）：
  - 直接 reshape 原 `self.experts.weight` 与 `bias`，用单次 `torch.bmm(x, w) + bias` 走 cuBLAS Tensor Core 批量 GEMM。
  - **权重 `state_dict` 100% 不变**，无缝加载老 checkpoint；注意 TorchScript 需要局部变量 `bias = self.experts.bias` 收窄 `Optional[Tensor]`。

### 经验 3：Student 蒸馏专用数据流 + 合并 Gather 索引
- **坑点**：`_update_student_batches` 原本重跑了整套 `mini_batch_generator` + `augment_moe_cts_batch_generator`，把 teacher 数据以及 `actions / values / advantages / returns / log_prob / mu / sigma` 7 张大表全索引、镜像、拼接完再丢弃（85% 纯浪费）。
- **改法**（`rsl_rl/moe_cts/storage.py`, `algorithm.py`）：
  - 新增 `student_obs_mini_batch_generator`，只抓 student 的 `policy` + `critic` 观测并做镜像；
  - `mini_batch_generator` 预先拼好 `combined_indices = cat([t_idx, s_idx])`，每张表由 2 次 gather + `cat` 缩成 1 次 gather。

### 经验 4：清除训练循环里的隐式 CUDA-CPU 同步（Stall 杀手）
每次同步都会打断 GPU 流水线，常见隐式同步陷阱：
1. **Per-minibatch `.item()`**：原代码每 minibatch 调 5 次 `.item()` × 20 = 100 次/iter → 改成 GPU 标量张量累加，`update()` 末尾统一 `.item()`。
2. **CUDA 布尔掩码索引 `tensor[bool_mask]`**：输出长度数据相关，PyTorch CUDA 必须 `cudaStreamSynchronize`（如 `entropy_batch[original_mask]`、`sigma[mask]`、`self.sample[refresh]`、`if bool(uninit.any())`）→ 改成预计算 `int64` 索引 `index_select`，或用无分支 `torch.where` + Python 脏标记 `_has_uninitialized` / `_bias_dirty`。
3. **重复 `torch.isfinite(...).all()`**：`NewtonWheelMaterial.read()`、`normalized_features()`、`critic_frame()` 连续做了 5 次全张量同步校验 → 内部传 `check_finite=False`，仅在最终 `critic` 输出做一次校验；`timeout.py` 把 `(timeouts & ~dones).any()` 挪到 `if not timeouts.any():` 之后。
4. **CUDA 融合优化器**：`optim.Adam(..., fused=(device.type == "cuda"))` + `zero_grad(set_to_none=True)`。

### 经验 5：向量化对称查表 + GPU 常量/索引缓存 + 同帧 Reward 共享缓存
- **对称镜像**（`tasks/handstand/mdp/symmetry.py`）：把 25+ 次切片/`new_tensor`/`torch.cat` 预编译为 `(54,)` / `(132,)` 静态 `perm` + `sign` 表，整帧镜像缩成 `x.index_select(-1, perm) * sign` 两个 kernel。
- **在线精确等变免除 PPO 冗余 2× Batch**：当策略内置 $\mu_{\text{sym}}(x)=\tfrac{1}{2}(\mu(x)+M_a\mu(M_o x))$ 且 $V_{\text{sym}}(x)=\tfrac{1}{2}(V(x)+V(M_o x))$ 时，$L_{\text{PPO}}(Mx, M_a a) \equiv L_{\text{PPO}}(x, a)$ 恒成立，PPO 自动关闭 2× 扩增，零额外算力获得精确对称且消除训练-推理分布偏移。
- **索引与常量缓存**：
  - 所有高频 Python list 索引（`[:, ids]`、`[:, [0,3,6,9]]`）改为缓存 GPU `torch.long` 张量，消除每步 H2D 小拷贝；
  - `rewards.py` 按 `env.common_step_counter` 同帧缓存 `ground_z`、`target_gravity_b`、`alignment_gate`、`high_spin_alpha`、`kickup_ramp`、`standstill_gate`、`wheel_pair_dists`（原本每步重复算 4–9 次）；
  - `NoisyHandstandFrame` 按 `(step, reset_gen, tensor._version...)` 缓存输出，消除 `policy` 与 `single_obs` 重复采样。
  - **关键避坑**：所有会被 autograd 读取的缓存张量（尤其是对称索引表）必须包在 `with torch.inference_mode(False):` 中创建，否则首次在 rollout `inference_mode` 创建后，PPO backward 会报 `Inference tensors cannot be saved for backward`。

### 经验 6：免 Isaac Sim 200× 导出 + 单线程 CPU 评测
- **导出**（`training/exporter.py`, `scripts/rsl_rl/export_fast.py`）：直接按 checkpoint `state_dict` 重建 `ActorCriticMoECTS` 导出 TorchScript 与 ONNX，无需拉起 Isaac Sim（`60 s → 0.3 s / 2.54 s`）。
- **CPU MuJoCo 评测**：batch=1/2 的小 MLP 在 CPU 上被 OpenMP/PyTorch 多线程锁争用拖慢 15×；评测脚本开头设 `OMP_NUM_THREADS=1`、`MKL_NUM_THREADS=1`、`torch.set_num_threads(1)`，再用 `ProcessPoolExecutor` 跨 checkpoint/场景并行。

---

## 3. 一键导出可部署 ONNX（BrainStem `OrtDynamicMultiBackend` 兼容）

```bash
python scripts/rsl_rl/export_fast.py \
  logs/rsl_rl/thunder_handstand_spin/<run>/model_2001.pt \
  deploy_out \
  --exact-symmetry \
  --jit policy_exactsym.pt \
  --onnx policy_exactsym.onnx \
  --verify-ort
```

已实测验证（`v3.0_2001 + ExactSym`）：
- **格式**：单文件自包含 ONNX（`6.67 MB`，无外部 `.data`），`ir_version=9`，`opset=18`，全标准 CPU 算子（无 `Conv1d`/自定义算子）。
- **I/O 契约**：输入 `obs: float32[1, 540]`（10 帧 × 54-D `frame_major`、`oldest_first`），输出 `actions: float32[1, 16]`（`thunder_leg_major`）。
- **精度与延迟**：ORT vs TorchScript 最大误差 **`9.54e-07`**，矢状面对称误差 **`0.00e+00`**，单线程 CPU 推理 **`1.61 ms/step`**（50 Hz 周期 20 ms 的 8%）。
