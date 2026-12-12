# Thunder-Handstand-Spin-v0 — 完整技术方案、实测数据与真机部署归档

- **代码分支**：`Kitjesen/thunder_rl_lab` (`feat/handstand-thomas-spin`, [PR #6](https://github.com/Kitjesen/thunder_rl_lab/pull/6))
- **真机运行时分支**：`Kitjesen/brainstem` (`feat/handstand-spin`, [PR #17](https://github.com/Kitjesen/brainstem/pull/17))
- **当前推荐真机部署冠军版本**：**`thunder_handstand_v3_0_2001_exactsym_wkd16_rl12`**（`v3.0 iter 2001 + ExactSym`，归档于 [Release `v0.3.2`](https://github.com/Kitjesen/thunder_rl_lab/releases/tag/v0.3.2)）

---

## 1. 四合一统一动作与运动学规格 (`4-D` Command: `[v_fwd, v_lat, w_spin, handstand_cmd]`)

| 动作模式 | 指令区间 | 运动学与静态特性 |
| :--- | :--- | :--- |
| **1. 四轮正常行驶与柔和落地** | `handstand=0`, `\|w_spin\| ≤ 2.0 rad/s` | 默认对称站姿 `base_z = 0.461 m`，常规四轮行驶与倒立落地恢复 |
| **2. T2 内收低蹲四轮小陀螺** | `handstand=0`, `\|w_spin\|` 至 `±9.5 rad/s` | 平滑过渡至 `SPIN4_TUCK_POSE`（轴距 `0.73 → 0.45 m`，轮距 `0.48 → 0.39 m`，`base_z = 0.312 m`）降低四轮旋转惯量 |
| **3. Pose B (84°) 倒立起立与行走** | `handstand=1`, `v_fwd` 至 `±1.2 m/s`, `\|w_spin\| ≤ 3.5` | 高姿两轮倒立（`fr=(0,-2.20,2.08)`, `rr=(0.08,-0.15,-1.10)`），`base_z = 0.841 m`，鼻端 LiDAR 离地 `45.3 cm`，后轮悬于躯干侧旁 `+11.2 cm` 净空，静态峰扭矩 `18.8 Nm` |
| **4. Pose D' (89°) 零外撇竖直大陀螺** | `handstand=1`, `\|w_spin\|` 至 `±12.0 rad/s` | 后腿竖直上举零外撇（`fr=(0,-2.53,2.36)`, `rr=(0.00,+2.85,-3.02)`），`base_z = 0.884 m`，`I_zz = 1.495 kg·m²`（`~1.9 rev/s` 极低惯量高速旋转） |

---

## 2. 策略架构、部署契约与训练提速

- **Student 观测**：`54-D × 10 帧 = 540-D`（`frame_major`, `oldest_first`, `repeat_first`），单帧构成：`ang_vel*0.25 (3) + gravity (3) + velocity_cmd*[1,1,0.25] (3) + cmd_handstand (1) + dof_pos_12 (12) + dof_vel_16*0.05 (16) + last_action (16)`；训练含传感器噪声与 `±0.03 rad` IMU 零偏。
- **Privileged Teacher / Critic**：`132-D`（真实线速度、高度、质心偏置、后轮高度、关节 `kp/kd`/摩擦、加速度、力矩、轮地接触力）。
- **精确矢状面等变 (`ExactSym`)**：在 `model.onnx` 内固化的矢状对称封装 $\mu_{\text{sym}}(x)=\frac{1}{2}(\mu(x)+M_a\mu(M_o x))$，左右对称误差 `0.00e+00`，彻底消除左右转偏心/不对称。
- **部署同构物理契约**（详见 [`deploy/thunder_handstand_v3_0_2001_exactsym_wkd16_rl12/policy.yaml`](../deploy/thunder_handstand_v3_0_2001_exactsym_wkd16_rl12/policy.yaml)）：
  - `step_dt_s = 0.02` (`50 Hz`)，`scale_per_group = [0.25, 0.5, 0.5, 8.0]`
  - 腿部目标速率限幅：`leg_rate_limit_rad_s = 12.0`
  - 关节增益：腿 `kp = 90.0, kd = 6.93`（限幅 `±120 Nm`）；轮 `kp = 0.0, kd = 1.6`（限幅 `±17 Nm`）
  - 指令限幅：`vx_max = 1.2 m/s`, `vy_max = 0.5 m/s`, `yaw_max = 9.5 rad/s`（`handstand` 模式右摇杆增益 `1.25 → ±11.875 rad/s`）
  - 倒立安全包络：`max_abs_gravity_y = 0.65`, `min_gravity_x = -0.55`, `max_gravity_z = 0.45`
- **RTX 5090 训练提速**（详见 [`PERFORMANCE_OPTIMIZATION_GUIDE.md`](PERFORMANCE_OPTIMIZATION_GUIDE.md)）：`127k → 167k steps/s (+31%)`，免 Isaac Sim `export_fast.py` 导出 `2.54 s`（`23–200×`）。

---

## 3. 版本演进、物理评测步长纠偏与 `v0.3.2` 停训复盘

### 3.1 关键根因发现：MuJoCo 评测显式步长 `dt = 5 ms → 1 ms`
前期独立 MuJoCo 评测曾使用 `dt = 5 ms`（4 substeps），导致 `wkd = 1.6`（配 `thunder_v5.urdf` 轮转动惯量 `I_yy = 0.003701 kg·m²`）超过显式欧拉稳定上限：
$$
\frac{K_d \Delta t}{I_w} = \frac{1.6 \times 0.005}{0.003701} = 2.16 > 2.0
$$
引发空中后轮数值震荡炸飞至 `11.8 rad/s` 并制造“静止漂移 41 cm / Nominal 120 Nm 尖峰”的假象。将全部 MuJoCo 评测切换至 **`dt = 1 ms`（20 substeps, 1 kHz）** 后假象彻底消除；且实测证实 Newton `MJWarp` 训练期正确同步了随机化轮阻尼 `wkd ∈ [1.15, 1.85]`。

### 3.2 版本对比结论（统一 `dt = 1 ms` 口径）

| 版本 | 状态 | 关键表现与结论 |
| :--- | :---: | :--- |
| `v2.13 (iter 3501)` | 历史真机基线 | 曾于 Thunder V5 (RDK S100P) 实机验证 29.9 s 连续倒立 + 6 s Pose D' `-7.5 rad/s` 旋转（`handstand-0.0.12-r2`）；旧 `wkd=2.2, rl=10` 规格 |
| `v2.22 (iter 1501)` | 历史高分 | 旧包络（`≤11.2 rad/s`）均衡，未纳入部署同构 `rl=12.0` 与全包络高速旋转 |
| **`v3.0_2001 + ExactSym`** | **当前部署冠军** | **全项最均衡**：`±12.0 rad/s` 零蹭胎画圆 `R=6.4–8.7 cm`，4 向 `±7.5` 直切 `77.3–82.3 Nm`，倒立前行 `+1.03 m/s`，零滤波满速启停无震荡，已通过全链路 ONNX 校验 |
| `v3.1` | 已终止 | 静止奖励过强导致 Pose B 前行退化（`+0.38/+0.27 m/s`），且早期课程未爬满高速旋转 |
| `v0.3.2` (`iter 3880+` 停训) | 已停训复盘 | 训练峰值 `iter 2001 (Student=420.17)`；在 `dt=1 ms` 同口径复测中未能超越 `v3.0_2001 + ExactSym`。根因：将轮摩擦 DR 拉高至 `(0.0, 1.0) Nm` 同时从 iter 0 开启高转速 `SPIN4 9.5–10.5`，导致 17 Nm 轮电机在四轮搓胎中力矩吃紧，策略被迫侧倾底盘 `10.5–15.1°` 卸荷，`4W ↔ HS ±7.5` 切换峰扭矩升至 `99–110 Nm` |

> **后续 `v0.3.3` 训练红线（如真机实测确需二次迭代）**：`HANDSTAND_JOINT_FRICTION_WHEEL_RANGE` 不得超过 `(0.0, 0.55) Nm`，且 `SPIN4` 高速段保持渐进课程爬坡。

---

## 4. `v3.0_2001 + ExactSym` 部署前全链路校验（`onnxruntime` + MuJoCo `dt = 1 ms`）

### 4.1 ONNX 完整性与推理性能
- **模型文件**：`thunder_handstand_v3_0_2001_exactsym_wkd16_rl12.onnx` (`6,833,949 bytes`, `opset=18`, `ir=9`)
- **SHA-256**：`e87af0ae7ef1741d1cb11192d84121b8dc616769bc78bb0ddfe657272df4b21c`（与 `policy.yaml` 一致）
- **`golden.json` 6 步一致性**：`max_raw_err = 0.00e+00`，`max_dec_err = 0.00e+00`（门禁 `< 1e-4`），`max_abs_raw = 4.971 < 25.0`
- **精确矢状对称误差**：`0.00e+00`
- **单线程 CPU 延迟**：`0.409 ms/step`（相对 `20 ms` 控制周期具备 `48.9×` 裕度）

### 4.2 BrainStem 同构闭环仿真（`dt=1 ms, wkd=1.6, rl=12.0, arm=0.05, delay=20 ms, 轮阻=0.5 Nm`）
- **标准演示 (`T2=6.5, B=0.9, D'=9.0`)**：**PASS** — `T2=+6.75`, `B_v=+0.79`, `B_z=0.818 m`, `D'=+9.04/-9.04 (rz=1.676 m)`, `min_gap=+8.2 cm`, `leg99/max=81.1/97.5 Nm`, `env_trip=False`
- **全包络极速 (`T2=9.5, B=1.2, D'=11.8`)**：**PASS** — `T2=+9.29`, `B_v=+1.03`, `B_z=0.822 m`, `D'=+11.05/-11.05 (rz=1.671 m)`, `min_gap=+7.1 cm`, `leg99/max=84.4/89.7 Nm`, `env_trip=False`
- **四向直切 (`4W ±7.5 ↔ HS ±7.5`)**：4/4 **PASS**，`77.3–82.3 Nm`，`qAsym = 3.3–5.8°`，`min_gap = +5.3..+6.7 cm`
- **Pose D' 高速定点画圆半径**：`+10.5 → +10.50 (R=5.7 cm)`，`+12.0 → +11.86 (R=8.7 cm)`，`-12.0 → -11.85 (R=6.4 cm)`
- **31 秒高清演示录屏**：`env_tripped=False`，`min_gap=+3.8 cm`，`leg99/max=86.4/90.9 Nm`，`2.8 s` 倒立静止漂移 `10.4 cm`

![v3.0_2001 + ExactSym 31s Demo Storyboard](https://github.com/Kitjesen/thunder_rl_lab/releases/download/v0.3.2/v3_0_2001_exactsym_demo_storyboard.png)

---

## 5. 高速零滤波阶跃启停与震荡审计

在**无任何摇杆平滑**（`0 ↔ 满速` 直接阶跃）条件下测试 4 类工况，全部无跌倒、无包络越界、无碰轮：

| 工况（直接阶跃） | 起步 `t_90%` / 超调 | 急停归零 `t_settle` / 反冲 | 停后姿态与震荡结论 | 启/停峰值力矩 | 最小轮距 |
| :--- | :--- | :--- | :--- | :---: | :---: |
| **T2 四轮小陀螺 (`0 ↔ +9.5 rad/s`)** | `0.80 s` / `+4.7%` (`+9.94`) | `0.72 s` / `-0.61 rad/s` | 单次轻回弹后 `1.0 s` 内完全拉平归零；旋转中有 `~2.8 Hz` 正常交替迈步纹波（`roll ±2.5°`） | `98.6 / 84.9 Nm` | `+5.8 cm` |
| **Pose D' 竖直大陀螺 (`0 ↔ +11.8 rad/s`)** | `0.88 s` / `0.0%` (稳态 `11.2`) | `0.58 s` / `-0.76 rad/s` | 单次微回弹后 `0.8 s` 归零；俯仰仅单次平滑回接 `6.6°`，无来回晃荡 | `75.3 / 84.7 Nm` | `+8.7 cm` |
| **Pose B 倒立前冲 (`0 ↔ +1.2 m/s`)** | `0.84 s` / `0.0%` (稳态 `1.1`) | `0.70 s` / `-0.13 m/s` | 无高频抖动；两轮倒立静立存在 `~0.35 Hz`、`±0.12 m/s` 慢速平衡轻晃（`pitch ±3°`），稳定不倒 | `35.4 / 50.3 Nm` | `+8.7 cm` |
| **紧急直落四轮 (`Pose D' +11.5 → 4W STOP`)** | — | `0.64 s` 刹停旋转，`1.20 s` 四轮着地 | 先空中刹停再柔和落轮，触地下压 `-3.6°`，`2.0–3.5 s` 俯仰峰峰值仅 `0.14°`、横滚 `0.25°` | `83.1 Nm` | `+8.7 cm` |

![v3.0_2001 + ExactSym Step Start/Stop & Power Trace](https://github.com/Kitjesen/thunder_rl_lab/releases/download/v0.3.2/v3_0_2001_startstop_power.png)

---

## 6. 31 秒全套动作功率与能耗分解

- **机械驱动功率**：1 kHz 物理仿真直接积分正功 $\sum \max(\tau \dot q, 0)$（含腿、轮、制动回馈功率）。
- **估算电池电功率**：按 85% 机电效率 + 绕组铜损（腿 `0.012 W/Nm²`，轮 `0.06 W/Nm²`）+ `45 W` 算力/航电保守估算（未扣减回馈回充）。

| 动作阶段 | 腿驱动 | 轮驱动 | 机械均值 / P95 / 峰值 | 回馈均值 | 估算电池均值 / 峰值 | 腿 RMS 力矩 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 1. 四轮正常行驶 | `50 W` | `62 W` | `113 / 216 / 292 W` | `62 W` | `224 / 498 W` | `17.3 Nm` |
| **2. T2 四轮小陀螺 (+8.5)** | `217 W` | `303 W` | **`521 / 879 / 1143 W`** | `313 W` | **`791 / 1553 W`** | `29.9 Nm` |
| 3. 直切竖直大陀螺 (+11.5) | `97 W` | `84 W` | `181 / 602 / 1002 W` | `71 W` | `303 / 1329 W` | `17.6 Nm` |
| 4. 大陀螺高速反转 (-11.5) | `48 W` | `82 W` | `130 / 433 / 639 W` | `69 W` | `235 / 872 W` | `15.8 Nm` |
| 5. Pose B 倒立静止定住 | `9 W` | `5 W` | `13 / 46 / 94 W` | `39 W` | `82 / 185 W` | `12.0 Nm` |
| 6. Pose B 倒立前行 (+1.0) | `15 W` | `25 W` | `39 / 152 / 228 W` | `23 W` | `112 / 350 W` | `11.8 Nm` |
| **7. 柔和落地接四轮小陀螺 (+7.5)** | `186 W` | `289 W` | **`475 / 818 / 1420 W`** | `334 W` | **`731 / 1950 W`** | `29.0 Nm` |
| 8. 回正刹停 | `42 W` | `51 W` | `94 / 380 / 532 W` | `69 W` | `189 / 770 W` | `15.3 Nm` |
| **全段 31 s 汇总** | **`84 W`** | **`112 W`** | **`196 / 754 / 1420 W`** | **`121 W`** | **`333 / 1950 W`** | **`19.6 Nm`** |

- **总能耗**：31 秒机械驱动功 **`1.69 Wh`**（净机械功 `0.65 Wh`），估算电池总耗电 **`2.87 Wh`**；平均电池功率 **`333 W`**（48 V 母线约 `6.9 A`，落地接小陀螺短时峰 `~41 A` `<50 ms`）。
- **核心规律**：功耗主力是**四轮小陀螺（T2 均电 `731–791 W`）**；竖直大陀螺绕竖轴惯量极小且无侧向搓胎，均电仅 **`235–303 W`**；倒立静止/前行仅 **`82–112 W`**。

---

## 7. Release `v0.3.2` 制品清单（ONNX、配置、视频、图表）

全部二进制模型、配置文件、演示视频与波形图统一归档于 [Kitjesen/thunder_rl_lab Release `v0.3.2`](https://github.com/Kitjesen/thunder_rl_lab/releases/tag/v0.3.2)，配置与 Golden 校验文件同时随代码提交于 [`deploy/thunder_handstand_v3_0_2001_exactsym_wkd16_rl12/`](../deploy/thunder_handstand_v3_0_2001_exactsym_wkd16_rl12/)：

| 文件 | 大小 | 用途 | SHA-256 |
| :--- | :---: | :--- | :--- |
| [`thunder_handstand_v3_0_2001_exactsym_wkd16_rl12-policy-pkg.tar.gz`](https://github.com/Kitjesen/thunder_rl_lab/releases/download/v0.3.2/thunder_handstand_v3_0_2001_exactsym_wkd16_rl12-policy-pkg.tar.gz) | `6.31 MB` | BrainStem 一键部署完整包（含 `model.onnx` + `policy.yaml` + `golden.json` + `SHA256SUMS`） | `c290e84f393e0d43cb35c8d708971c0847bfe8e6302903b740d335239c119aad` |
| [`thunder_handstand_v3_0_2001_exactsym_wkd16_rl12.onnx`](https://github.com/Kitjesen/thunder_rl_lab/releases/download/v0.3.2/thunder_handstand_v3_0_2001_exactsym_wkd16_rl12.onnx) | `6.83 MB` | 独立 ONNX 推理图（内嵌 `ExactSym`，`opset=18`, `ir=9`） | `e87af0ae7ef1741d1cb11192d84121b8dc616769bc78bb0ddfe657272df4b21c` |
| [`policy.yaml`](https://github.com/Kitjesen/thunder_rl_lab/releases/download/v0.3.2/policy.yaml) | `1.77 KB` | BrainStem PolicyPackage v2 声明式部署配置 | `3d70705c386360151c1089329e603a9433a0b9e98513f30907a8c968ff5ceb6f` |
| [`golden.json`](https://github.com/Kitjesen/thunder_rl_lab/releases/download/v0.3.2/golden.json) | `10.7 KB` | 6 步观测→动作 Golden 一致性校验向量（`tol=1e-4`, 实测 `0.00e+00`） | `27ba9cda5a0f57fad75ca9f461c8fb74ea13910ccc233fd36cee812860b9c7cd` |
| [`thunder_handstand_v3_0_2001_exactsym_wkd16_rl12.pt`](https://github.com/Kitjesen/thunder_rl_lab/releases/download/v0.3.2/thunder_handstand_v3_0_2001_exactsym_wkd16_rl12.pt) | `6.79 MB` | TorchScript `ExactSym` 策略（供本地 MuJoCo 仿真复测） | `8ef8eec5501ed85abc4d8fec7d2f0daa92ad2ee81eb7ca0685672c7ac1474698` |
| [`thunder_handstand_v3_0_2001_exactsym_demo.mp4`](https://github.com/Kitjesen/thunder_rl_lab/releases/download/v0.3.2/thunder_handstand_v3_0_2001_exactsym_demo.mp4) | `16.22 MB` | 31 秒 960×608 25fps 高清全套动作演示视频（BrainStem 同构 ONNX） | `070ab9aabb2b207fe8868bd327309868c2e6aa53b15cfd1e5077a648283385df` |
| [`v3_0_2001_exactsym_demo_storyboard.png`](https://github.com/Kitjesen/thunder_rl_lab/releases/download/v0.3.2/v3_0_2001_exactsym_demo_storyboard.png) | `906 KB` | 31 秒演示 8 帧关键画面总览图 | `b9428cd8f78d2a1d206dd40b810e0da50bfec4c207d1500b700a4211eeebfecd` |
| [`v3_0_2001_startstop_power.png`](https://github.com/Kitjesen/thunder_rl_lab/releases/download/v0.3.2/v3_0_2001_startstop_power.png) | `272 KB` | 高速阶跃启停、姿态收敛与 31 秒功率曲线四联图 | `eb0978828b94819aeab86a669480ea3cabd7a43cffb2e404ef5babf1fe770bb3` |

---

## 8. 训练、导出与真机部署命令

### 训练与免 Isaac Sim 极速导出
```bash
# 1. 训练 (RTX 5090, 16,384 envs)
python scripts/rsl_rl/launch.py train --task Thunder-Handstand-Spin-v0 --num-envs 16384 --updates 50000 --seed 42 --run-name thunder-handstand-v3 --execute

# 2. 免 Isaac Sim 极速导出自包含 ExactSym JIT + ONNX 并校验 ORT
python scripts/rsl_rl/export_fast.py <checkpoint>/model_2001.pt deploy_out \
  --exact-symmetry --jit policy_exactsym.pt --onnx policy_exactsym.onnx --verify-ort
```

### Thunder V5 真机热部署（BrainStem PR #17）
```bash
# 在机器狗（RDK S100P）上校验并热加载至 flat 槽位
tar -xzf thunder_handstand_v3_0_2001_exactsym_wkd16_rl12-policy-pkg.tar.gz -C /tmp
/opt/doso/current/bin/doso-cli validate /tmp/thunder_handstand_v3_0_2001_exactsym_wkd16_rl12
/opt/doso/current/bin/doso-cli push /tmp/thunder_handstand_v3_0_2001_exactsym_wkd16_rl12 --slot flat --activate
```
- **真机遥控操作**：`R2` 拨杆上升沿切换 `handstand_cmd` (`0 ↔ 1`)，左摇杆控制前行/侧移，右摇杆控制旋转（倒立态自动乘 `right_stick_yaw_gain = 1.25`）。
- **紧急回退**：`/opt/doso/current/bin/doso-cli rollback --slot flat` 秒级回滚至默认平地策略。
