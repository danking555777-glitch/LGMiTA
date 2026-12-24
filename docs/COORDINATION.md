# 多会话协调说明（2026-12-18 08:44 更新）

> **2026-12-21 12:43**：**P3S-A_1280_16e 已完成**（1280 / 20% COCO / 16ep / seed0 / AMP+EMA，训练 24:31:42）。最终：AP 40.99 / AP50 57.25 / AP75 44.39 / APs 27.18 / ARs 46.64 / AP_tiny 19.75；对比 640 P3S-A（AP 40.51 / APs 22.49 / AP_tiny 13.64），1280 明显提升小目标（APs +4.69，AP_tiny +6.11）但 APl 从 57.91 降到 52.08，整体 AP 仅 +0.48。后台 exit=1 仍为 PowerShell FutureWarning 误报，日志正常完成。GPU 空闲，无后续训练；其他会话不要自动续跑。
>
> 本仓库同时有多个 DSH 会话在操作同一块 GPU：
> - `session-4ba77b06…`（本文件主要维护者）：旧线 LG-MiTA 队列
> - `session-87961270…`：P3-free HR-LGMiTA（goal 仍暂停；11:22 用户曾让其“继续之前的计划”）
> - `session-edd798bf…`：另一讨论/指导会话

## 0. 最新状态（2026-12-18 08:44：路线 A 的 P3S-A 16ep pilot 已启动）

- 用户 08:44 指示 **“先做路线 A”**：不再继续 2-level P3-free confirm，直接实现并验证 **P3S-A / P3\***。
- 已实现：
  - `DetailBranch.forward(..., return_d3=True)`：同时输出 D3（stride 8）和 D4（stride 16）；
  - `P3StarBlock`：D3→local Conv3×3；Q=D3p，KV=[D3p, P4b]；MiTA 的 per-level pool=(8,5)、topk=32；FFN=512；γ3 init=0；
  - `HybridEncoderP3Free(p3star_enabled=True)` 输出 `[P3*, P4b, P5b]`；
  - 新配置 `configs/rtdetrv2/include/rtdetrv2_r50vd_p3sa.yml` 与 `configs/rtdetrv2/20pct/rtdetr_r50_640_p3sa_36e_anneal.yml`；
  - 新测试 `tests/test_p3sa_forward.py`：640 b2 train/backward、640 b2 eval、1280 b1 eval 均 PASS；另测 640 b8 train 通过。
- 已启动：
  - 后台队列：`tools/run_p3free_queue.py --phase p3sa_pilot`
  - 训练：`output/20pct/p3sa_pilot/P3S-A_16e`，16ep，seed 0，AMP+EMA，workers=0；启动时间 **08:44:09**
  - 启动时 GPU 占用约 11.8 GB；batch8 训练测试（AMP+optimizer）峰值约 9.5 GB。
- 当前**不要**同时启动其他 36ep 级训练；P3S-A 16ep 是唯一活跃训练。
- 本轮先回答“P3* 能不能补回 stride-8 精度”，不自动进入 36ep confirm；跑完 16ep 后再决定。

### 04:06 历史结果（Gate 1 FAIL，Pipeline 已停止）

以下为 P3-free 2-level pilot 的结果，保留作为路线 A 的决策依据：

### 结果

| run | ep15 AP | Δ vs V-C3 5-seed (41.90) |
|---|---:|---:|
| P3F-B0_16e（只去 P3） | **39.85** | −2.05 |
| P3F-B1_16e（+C2 细节） | **39.37** | −2.53 |
| P3F-A_16e（+细节+P4 MiTA） | **39.51** | −2.39 |

- **Gate 1 FAIL**：`a_ge_baseline_minus_0.3`（39.51<41.60）false；`a_ge_b0_minus_0.2`（39.51<39.65）false。
- `run_p3free_pipeline.py` 按设计停止（exit 0）；**confirm / seeds 未运行**；决策已写入
  `output/20pct/logs/p3free_pipeline_decisions.json`。
- 读法：删 P3 代价 ~2 AP（APS −4.0 为主）；C2 细节支路（−0.48）与 P4 MiTA（+0.14）都补不回。
  P3-free 主路线不成立；效率收益（GMACs 67.95→48.67）换不回精度。

### 04:06 当时状态

| 项目 | 值 |
|---|---|
| 训练进程 | 无：P3-free pilot 队列、pipeline、waiter 均已正常退出（exit 0） |
| GPU | 空闲（约 1.8 GB 系统占用） |
| 日志 | `p3free_queue.log`、`p3free_pipeline.log`、`p3free_resume_after_gs10.log` |

### 当时注意

- 04:06 时没有排队任务；08:44 用户明确指示“先做路线 A”后，已按上面的最新状态启动 P3S-A。
- 若继续效率线：需要**保留 P3 的轻量设计**（删 P3 已证明损失 ~2 AP）。
- 若回到旧 LG 线：`run_queue.py --phase solidify`（n=7）→ `--phase anneal` → 全量 COCO。
- 铁律：同一时间只能有一个 36ep 级训练在跑（两训练并行 ≈14.6/16.3 GB）。

## 0.0 历史：用户指示（2026-12-17 11:22）

> 用户对 `session-87961270` 说“现在继续之前的计划”。当时确认 P3F 由 waiter 自动恢复，
> B0 正常续跑；本会话不重复启动 pilot/pipeline。pilot 随后于 12-18 04:06 完成并按 Gate 1 停止。

## 0.1 历史：2026-12-17 10:14 状态

- 旧队列收尾完成：gs05 = **45.96**、gs10 = **45.95**；未跑 solidify / anneal。
- `run_p3free_after_gs10.py` 于 10:12:51 自动启动 pilot；B0 → B1 → A。

## 0.1 之前的用户指示（2026-12-17 08:42）

> **先让旧队列收尾：把 V-LG2_gs10 补完（34/36 → 36/36，约 50 分钟），gs10 完成后立即恢复
> P3-free 新实验。旧队列只补 gs10，不再跑 solidify / anneal。**

执行状态（08:52）：

- 旧队列：**尚未启动**——并行会话的 `P3F-B0_16e` 仍在跑，且本会话无法从进程层面停掉它
  （跨会话隔离：`Get-CimInstance` 看不到对方 python，`Stop-Process -Id 15264` / `taskkill` 报
  “找不到进程”）。已把暂停说明写入：
  - `docs/plan_p3free_hrlgmita.md` 顶部
  - `docs/COORDINATION.md`（本文件）
  - `output/20pct/logs/p3free_queue.log`（`[COORD]` 行）
  - `output/20pct/p3free_pilot/COORDINATION_PAUSE.txt`
- **需要用户在并行会话里说一句**：“先暂停新实验，等旧队列补完 gs10（约 50 分钟），我让你继续再继续”。
- 并行会话停下后：本会话立刻执行
  `python tools/run_queue.py --phase dose --workers 0`（只补 gs10，完成即退出）；
  gs10 完成后恢复 `python tools/run_p3free_queue.py --phase pilot`（B0 从 ep0 重跑或按已有
  `last.pth` 续跑）。

---

> 本仓库当前有 **两个 DSH 会话** 同时操作同一份代码与同一块 RTX 5070 Ti 16GB：
>
> - **本会话** `session-4ba77b06…`：旧线 **LG-MiTA** 的收尾（dose / solidify n=7 / anneal36）
> - **并行会话** `session-87961270…`（12-16 17:41 起）：新方向 **P3-free HR-LGMiTA**
>   （`docs/plan_p3free_hrlgmita.md`，目标“执行 Phase 0–3 实验”）

---

## 1. 冲突经过（12-17 早）

| 时间 | 事件 |
|---|---|
| 08:30 | 并行会话开始执行新计划 Phase 0–3 |
| 08:32:40 | 并行会话 `Stop-Process -Id 1832` 杀掉旧队列 `run_queue`（连带 gs10 train） |
| 08:33:51 | 本会话重新拉起旧队列，`RESUME V-LG2_gs10 from epoch 34` |
| 08:35:16 | 并行会话启动 `run_p3free_queue.py --phase pilot`，开始 **P3F-B0_16e** |
| 08:36:26 | 并行会话 `Stop-Process -Id 5564,8588,6036` 再次杀掉旧队列 + train |
| 08:40 | 本会话确认后**暂停旧队列**，把 GPU 让给 P3F-B0 |

**原因**：两个训练同时跑时 GPU 显存合计 ≈14.6 GB / 16.3 GB，双方都被拖慢且有 OOM 风险；
并行会话为保住新 pilot 主动清理了“旧路径”进程。gs10 两次中断都不是崩溃。

---

## 2. 当前 GPU 归属（08:40 起）

- **正在跑**：`P3F-B0_16e`（`output/20pct/p3free_pilot/P3F-B0_16e`，16ep，08:35:16 启动）
  - 进程在**并行会话的 Job** 下；本会话 `Get-CimInstance` **看不到它的 python 进程**
  - 判断 GPU 是否空闲请看 `nvidia-smi`（当前约 6.6 GB 占用）与日志，不要只看进程列表
- **旧队列：已暂停**
  - `V-LG2_gs10` 停在 **34/36**（ep33 AP 45.73，`last.pth` 08:13 完整）
  - `solidify`（4 run）与 `anneal`（3 run）未开始
  - gs05 已完成：**45.96**

---

## 3. 两条路线怎么选

### 方案 A（当前默认）：新 P3-free 计划优先

- 旧队列保持暂停，GPU 全给 P3-free Phase 0–3。
- 旧线已完成的结论（5-seed + 受控 + 复现定标 + R3 降级 + gs05 45.96）足以写"旧线复盘"。
- **注意**：`plan_p3free_hrlgmita.md` §2.1 假设“旧队列会在 12-20 左右产出 V-C3 anneal36 seed0”。
  旧队列暂停时**这个基线不会产出**；新计划 Phase 2 需要 V-C3 anneal36 seed0 时，
  要么恢复旧队列让 `anneal` 跑起来，要么由新计划自己安排（同一配置 `configs/rtdetrv2/20pct/rtdetr_r50_640_vanilla_36e_anneal.yml`）。

### 方案 B：先让旧队列收尾（约 50 分钟补完 gs10）

- 在 P3F-B0 结束/暂停的间隙恢复旧队列：
  ```powershell
  cd E:\Learning\MiTA_AIFI
  E:\Anaconda\anaconda\envs\mita\python.exe -u tools/run_queue.py --phase dose --workers 0
  ```
- gs10 补完约 50 分钟；之后可继续 `--phase solidify` / `--phase anneal`，或等 P3-free 告一段落。
- 前提：并行会话不会再次 `Stop-Process` 旧队列；否则会再被打断（只损失当前 epoch）。

### 不要做的事

- **不要**在 P3F 训练运行时同时跑旧队列（显存 14.6/16.3 GB，且可能被对方终止）。
- **不要**因为 `Get-CimInstance` 看不到 python 就判定 GPU 空闲。

---

## 4. 关键文件与命令

| 用途 | 命令 / 文件 |
|---|---|
| 旧队列状态 | `output/20pct/logs/controlled_seeds_queue.log` |
| 旧队列恢复（会先补 gs10） | `python tools/run_queue.py --phase next --workers 0` |
| 新 P3-free 队列 | `tools/run_p3free_queue.py --phase pilot`（并行会话管） |
| 新计划 | `docs/plan_p3free_hrlgmita.md` |
| 旧线总览 | `docs/PROGRESS.md`、`docs/RESUME.md`、`docs/analysis_review.md` |
| VisDrone 数据集 | `docs/DATASETS.md`（位置/类别/转换/训练配置） |

---

## 5. VisDrone2019-DET 已就绪（2026-12-18 09:58）

- 位置：`E:\Learning\datasets\visdrone\`
  - train 6,471 / val 548 / test-dev 1,610 张（原始 txt 标注 + COCO JSON 均已生成）
  - COCO：`coco/annotations/instances_{train,val,test-dev}.json`
  - 10 类（pedestrian, people, bicycle, car, van, truck, tricycle, awning-tricycle, bus, motor）
- 转换/下载工具：`tools/convert_visdrone2coco.py`、`tools/download_visdrone.py`
- 训练配置：
  - `configs/rtdetrv2/visdrone/rtdetr_r50_640_visdrone_36e_anneal.yml`（V-C3 基线）
  - `configs/rtdetrv2/visdrone/rtdetr_r50_640_visdrone_lgmita_36e_anneal.yml`（V-LG2）
- 规模/成本：6,471 张 ≈ 20% COCO 的 1/3.7；640/b8 约 6–7 min/epoch → 36ep ≈ 4 h、72ep ≈ 8 h。
- 当前 GPU 仍被 **P3S-A_16e** 占用（16ep pilot，~16:00 结束），**尚未启动任何 VisDrone 训练**。
- 详细统计见 `docs/DATASETS.md`。
