# 训练中断恢复与后续规划

> 更新时间：2026-12-18 04:10
> 本文档是长期有效的操作手册。
> **当前状态（12-18 04:06）**：P3-free pilot 完成（B0 39.85 / B1 39.37 / A 39.51 @ep15），
> **Gate 1 未通过**（对照 V-C3 41.90；A 需 ≥41.60 且 ≥B0−0.2），pipeline 按设计停止；
> confirm / seeds 未运行；**当前无训练进程，GPU 空闲**。详见 `docs/COORDINATION.md`、
> `docs/EXPERIMENTS_SUMMARY.md`。
> 最近中断：12-16 17:01 手动暂停（关机）→ 17:36 恢复；12-17 08:32/08:36 被并行会话终止；
> 09:16 停止 P3F 补 gs10（10:12 完成）；12-17 10:12 自动重启 P3F pilot，12-18 04:06 Gate1 失败停止。

---

## 零、本次暂停与恢复记录

### 12-16 关机暂停 → 恢复

| 时间 | 事件 |
|---|---|
| 17:01 | 手动暂停：停 waiter/queue/train，gs05 完成 34/36（ep33 AP 45.77），checkpoint 完整 |
| 17:32 | 电脑重新开机，无 python 进程，GPU 空闲 |
| 17:36 | `run_queue.py --phase next` 启动，`RESUME V-LG2_gs05 from epoch 34` |
| 18:25 | **gs05 正常完成，终值 45.96**；自动开始 gs10 |

### 12-17 多会话冲突与恢复

| 时间 | 事件 |
|---|---|
| 08:30 | 另一 DSH 会话（`session-87961270…`）开始执行新计划 **P3-free HR-LGMiTA** 的 Phase 0–3 |
| 08:32:40 | 该会话执行 `Stop-Process -Id 1832`（旧队列 `run_queue`），连带终止 gs10 train（当时 34/36） |
| 08:33:51 | 本会话重新 `run_queue.py --phase next`，`done, skip: gs05` + `RESUME V-LG2_gs10 from epoch 34` |
| 08:35:16 | 另一会话启动 `run_p3free_queue.py --phase pilot`，开始训练 **P3F-B0_16e** |
| 08:36:26 | 该会话执行 `Stop-Process -Id 5564,8588,6036`，终止本会话刚拉起的 queue/train |
| 08:40 | 本会话确认冲突后暂停旧队列，把 GPU 让给 P3F pilot |
| 08:50:37 | 另一会话又启动 `run_p3free_pipeline.py`（Gate1→confirm→Gate2→seeds 总控） |
| 09:07:47 | 用户中止 879 会话的 turn 并暂停其 goal |
| 09:12–09:16 | 用户指示“把现在的实验停止”；第三会话（`edd798bf…`）尝试停止未果 |
| 09:16:38 | 本会话在 danger-full-access 下终止 P3F：queue 6416 / train 15264 / pipeline 3372；GPU 降到 1.7 GB |
| 09:16:55 | 启动 `run_queue.py --phase dose --workers 0`：`RESUME V-LG2_gs10 from epoch 34`（预计 ~10:05 完成） |
| 09:17:25 | 启动 `tools/run_p3free_after_gs10.py`：gs10 完成后自动 `pilot`（B0 从 ep1）→ `pipeline` |
| 09:20 | P3F-B0_16e 状态：完成 ep0（AP 9.26，`last.pth`=ep0）；ep1 重跑 |
| 10:12:20 | **gs10 完成，终值 45.95**；旧队列 dose 阶段 cleanly finished |
| 10:12:51 | waiter 自动启动 `run_p3free_queue.py --phase pilot`：`P3F-B0_16e state=resume`，从 ep1 续跑 |
| 12-17 15:58 → 21:59 → 12-18 04:06 | B0（5.77h）、B1（6.01h）、A（6.12h）依次完成；pilot 结束 |
| 12-18 04:06:39 | `run_p3free_pipeline.py` 判定 **Gate 1 FAIL**（A 39.51 < 41.60 且 < B0−0.2）→ 停止；无训练进程 |

> **关键限制（实测）**：当前会话没有 explorer 桌面进程；从 DSH 内用 ShellExecute
> 启动的脚本其父进程仍是 DSH 的 pwsh，**WMI / schtasks / ShellExecute 均无法脱离
> DSH 的 Job 对象**。因此 **DSH 关闭或重启必然终止训练**。
> 另外：**另一会话启动的 python 进程在本会话 `Get-CimInstance` 中不可见**，
> 判断 GPU 是否空闲不能只看本会话的进程列表，必须看 `nvidia-smi` 与日志。
> 旧队列恢复命令：`E:\Anaconda\anaconda\envs\mita\python.exe -u tools\run_queue.py --phase next --workers 0`
>（已完成 run 自动跳过，未完成 run 从 `last.pth` 续）。

## 一、怎么恢复

### 方式 1（最简单）：在 DSH 里说“继续”/“恢复训练”

我会检查进程与 checkpoint，然后执行：

```powershell
cd E:\Learning\MiTA_AIFI
E:\Anaconda\anaconda\envs\mita\python.exe -u tools\run_queue.py --phase next --workers 0
```

（在 DSH 后台任务中运行；**保持 DSH 开启**。）

### 方式 2：`resume_training.bat`

- 项目根目录的 `resume_training.bat`，默认 phase = `next`
- 脚本会先检查是否已有 training/queue 进程，避免重复启动
- 若你有可用的桌面终端（explorer 在运行），从桌面双击/命令行启动的进程可脱离 DSH；
  **但当前会话实测没有 explorer，从 DSH 内部调用它仍会挂在 DSH Job 下**

阶段名与 `tools/run_queue.py --phase` 一致：

```cmd
resume_training.bat next        :: 默认：当前断点 → solidify → anneal36
resume_training.bat dose        :: 只跑 dose
resume_training.bat solidify    :: 只补 seed 5/6
resume_training.bat anneal      :: 只跑 LR 退火三配置
```

### 恢复后的三步验证

```powershell
# 1) 队列日志应出现 RESUME / done, skip
Get-Content output\20pct\logs\controlled_seeds_queue.log -Tail 6

# 2) GPU 应占用约 9 GB、利用率 > 50%
nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv

# 3) 训练日志应有新 epoch
Get-Content output\20pct\logs\V-LG2_gs10.log | Select-String "Epoch: \[" | Select-Object -Last 1
```

---

## 二、为什么关电脑会丢训练（机制说明）

训练进程挂在 DSH 的作业对象（Windows Job）下：

```
DeepSeek Harness → powershell → run_queue.py → train.py
```

**关闭 DSH 或重启电脑 → 整个作业对象被终止 → train.py 被杀。**
这不是 bug，是 Windows Job 对象的设计。当前环境没有 explorer 桌面进程；
实测 `ShellExecute`、`Start-Process` 仍继承 DSH Job，WMI/schtasks 被禁止，
**因此无法让训练真正脱离 DSH**。结论：**训练期间不要关闭/重启 DSH**；
若 DSH 重启，重新执行 `run_queue.py --phase next` 即可断点续跑。

队列**支持断点续训**：已完成的 run 自动跳过，中断的 run 从 `last.pth` 继续，
不会重复计算。每个 epoch 结束才写一次 `last.pth`，所以最坏损失 1 个 epoch（约 23–26 分钟）。

---

## 三、断点续训机制（代码保证）

- `run_state()`：`last.pth` 不存在 → fresh；`completed_epochs >= target` → done（跳过）；
  否则 → resume（`train.py -r <out_dir>/last.pth`）。
- `completed_epochs()` 取 `log.txt` 中最大 epoch + 1，容忍“checkpoint 已写、日志未写”的间隙。
- 两次恢复实测：
  - 12-16 17:36：`RESUME V-LG2_gs05 from epoch 34` → 18:25 正常完成（45.96）
  - 12-17 08:33：`done, skip: gs05` + `RESUME V-LG2_gs10 from epoch 34`
- 注意：`last.pth` 不保存 RNG 状态（`rng_state` 为 None）；续训会重新走随机流，
  这与历史上所有续训 run 的做法一致，属于已接受的非确定性来源（见 `analysis_review.md` §2.9）。
- 恢复后无需补建 waiter：`run_queue.py --phase next` 自己串行跑完整条队列；
  waiter 只用于“等另一个阶段的 sentinel”，从头恢复时不需要。

---

## 四、当前完整进度（截至 2026-12-17 08:45）

### 已完成：640 / 20% COCO / 36ep / full val2017（5 seeds）

| 配置 | s0 | s1 | s2 | s3 | s4 | 均值 | sd |
|---|---:|---:|---:|---:|---:|---:|---:|
| V-C3（基线） | 45.08 | 45.62 | 45.27 | 45.44 | 45.75 | **45.43** | 0.27 |
| V-C2（容量对照） | 45.14 | 45.66 | 45.45 | 45.40 | 45.26 | **45.38** | 0.20 |
| **V-LG2（方法）** | 45.85 | 45.89 | 45.86 | 45.59 | 45.85 | **45.81** | 0.12 |

**配对检验**：V-LG2 − V-C2 = **+0.426 ± 0.225**（t=4.23，5/5 为正）；
V-C2 − V-C3 = −0.047（不显著，已推翻“CSPRep-3 过参数化”旧判断）。
**受控实验（n=3）**：**+0.183 ± 0.110**（t=2.89，不显著）。

### 复现定标（2026-12-16 完成）

- 同配置同 seed 的 ep15 四次重复：42.46 / 41.73 / 42.23 / 42.09 → **42.13 ± 0.31**（极差 0.74）
- **R3-B 的 +0.564 是 4 次重复中的最高值**；计入重复后 R3-B − R3-A = **+0.23（n.s.）**
- R3-B_36ep 终值 45.38 vs V-C3 45.43 → P4/P3 路线降级
- V-LG2 +0.426 约为重复底噪的 1.4σ，仍属中等证据 → 等 solidify n=7

### R3（P4 全局上下文，16ep，ep15）

| run | ep15 AP |
|---|---:|
| 基线 V-C3 5-seed | 41.90 ± 0.36 |
| R3-A（P4+P5 vanilla，3 seeds） | 42.01 ± 0.37 |
| R3-B（P4 MiTA，原 3 seeds） | 42.47 ± 0.09（含重复 5 次则 42.34 ± 0.19） |
| R3-C（两处 MiTA） | 41.92 |
| R3-B_36ep | 45.38（终值） |

### Dose（全部完成）

| run | global_scale | 有效强度 | 终值 |
|---|---:|---:|---:|
| V-LG2（已有） | 0.1 | 1.4% | 45.81（5-seed 均值）；seed0 45.85 |
| **V-LG2_gs05** | 0.5 | ~7% | **45.96**（比 5-seed 均值 +0.15，比 seed0 +0.11） |
| **V-LG2_gs10** | 1.0 | ~14% | **45.95**（比 5-seed 均值 +0.14，比 seed0 +0.09） |

结论：1.4%–14% 区间对强度不敏感，两档均无掉点、也无显著增益（n=1，落在噪声内）。

---

## 五、后续规划与决策点

| 时间（以旧队列恢复时刻起） | 事件 | 判据 / 决策 |
|---|---|---|
| ~50 分钟 | gs10 补完（ep34/35） | 与 gs05 一起看 dose：0.1 / 0.5 / 1.0 三档强度 |
| +~62 小时 | solidify 完成（V-C2/V-LG2 各 7 seeds） | **n=7 定案**：Δ≥+0.35 且 ≥6/7 为正 → 推进；≈+0.2 → 弱证据，考虑转分析型论文 |
| +~47 小时 | anneal36（V-C3/V-C2/V-LG2 各 1 seed） | 退火后效应是否保持；若保持 → 全量 COCO 值得投入 |
| 之后（待定） | 全量 COCO（V-C3/V-LG2 各 1 seed，约 150 GPU·h） | 2 区必需；20% COCO 的 45.8 无法与 RT-DETR-R50 53.1 比 |
| 暂停 | R2 72ep（V-C3/V-LG2，约 62 GPU·h） | 等 n=7 + anneal 结果再决定，不再优先 |
| 未启动 | P3@1280（B8/B5/C/A，约 167 GPU·h） | 先验（P4 有用）已被复现定标推翻；仅保留 P3-C（MSDA，约 35 h）作为分析短文 baseline 的可能 |

**投稿定位（诚实版）**：现有证据（20% COCO + n=5 + 受控 n=3 + 复现底噪）较现实是 **3 区**；
冲 2 区需要全量 COCO + n=7 + 退火/机制分析。若 n=7 后 LG 效应降到 +0.2 左右，
应停止“LG 主方法”叙事，转向“位置与规模”分析型论文或数据效率线。

---

## 六、关键文件与命令速查

```powershell
# 恢复训练（默认 next）
E:\Learning\MiTA_AIFI\resume_training.bat

# 查看进度
Get-Content output\20pct\logs\controlled_seeds_queue.log -Tail 10
Get-Content output\20pct\logs\next_phase.log -Tail 10
nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv

# 分析
python tools/repro_check.py          # 复现底噪（4 repeats）
python tools/noise_vs_epoch.py       # 噪声随 epoch 变化
python tools/postprocess_results.py  # 自动报告
```

| 文档 | 内容 |
|---|---|
| `docs/PROGRESS.md` | 项目总览（结论、排期、决策点） |
| `docs/RESUME.md` | 本文档：中断恢复手册 |
| `docs/analysis_review.md` | 结果深度复盘（§2.9 复现定标） |
| `docs/plan_experiments_v2.md` | dose / solidify / anneal / 全量 COCO 规划 |
| `docs/plan_pivot_r3.md` | R3 / P4 计划与判据（结论已按 §2.9 修正） |
| `docs/plan_p3.md` | P3@1280 计划（未启动） |
