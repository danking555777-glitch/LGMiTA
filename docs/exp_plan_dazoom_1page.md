# DA-Zoom 1 页实验计划（2026-12-18）

> **执行状态**：E0 已在 P3F-A_16e 上完成（128 图 / 383 小目标）。相对 2× zoom 只提高绝对 token 数与命中率，**未提高 MiTA 对小目标 token 的选择比例/选择性**。**Gate 0 未通过**；E1–E3 暂缓，未启动任何新训练。详见 `docs/dazoom_e0_results.md`。P3S-A checkpoint 产出后需复测其 P3* MiTA。

## 问题
在 P3-free / P3* 的 RT-DETR + detail-MiTA 结构里，**固定 640 画布内的“检测感知相对 zoom”**能否比全局 SR/1280 更直接地提高小目标在 MiTA landmark/top-k 中的覆盖率，并最终提高 APs/AP？

核心几何事实：当前 detail-MiTA 用 `pool_size=5, topk=16`（P4，stride 16）。32 px 目标在 S4 只有 2×2 token，占一个 landmark 池化区域的 6.25%。**全局放大到 1280 不改变这个占比**（landmark 也同步放大），只有画布内相对 zoom/crop 或提高 pool granularity 才改变；因此本实验把“相对 zoom”作为主机制，SR/像素增强只作辅助。

## 现状与约束
- 当前唯一活跃训练：`P3S-A_16e`（2026-12-18 08:44 启动，16 ep，seed 0，GPU 约 12.3/16.3 GB）。**训练期间不再启动第二个训练。**
- 旧 P3F 线 Gate 1 未通过（ep15：B0 39.85，B1 39.37，A 39.51；V-C3 41.90），只保留作机制对照。
- 可用 checkpoint：P3F-A/B0/B1_16e 已完成；P3S-A 训练结束前用 CPU/小 batch 只读诊断。不修改训练配置、不杀训练进程。

## E0 机制诊断（先做，CPU，无训练）
用 P3F-A `last.pth`（epoch 15），在 val2017 取含小目标的图像（≥32 张，小目标按 COCO `area < 32²` 固定）：
1. 对每个 MiTA 调用，记录 `router_key` 的 top-k token，统计：
   - **small-token recall**：小目标框内 token 被任一 head/landmark 选中的比例；
   - **selected-small precision**：被选中 token 落在小目标框内的比例；
   - **per-object coverage**：每个小目标至少被选中一个 token 的比例；
   - 按 MiTA 模块/尺度分开：detail-MiTA (p=5) 与（P3S-A 的）P3*-MiTA (p=[8,5])。
2. 对照：原图 vs **2× center-zoom**（640 画布内裁剪中心 320×320 再 resize 到 640；框同步变换，保持同一批“原图小目标”，排除被裁掉的目标）。
3. 仅做几何对照：计算当前 landmark 网格的目标占比；全局 1280 只做理论占比计算，暂不改输入分辨率。

**假设**：相对 2× zoom 后，小目标 token 数 ×4，landmark 占比 6.25%→25%，MiTA 的 small-token recall 显著上升；全局 1280 占比不变。
**Gate 0**：若 zoom 后 small-token recall 不升，停止，不做 DA-Zoom，转向 p=8/16 或 P3* 结构对照。

## E1 无训练相对缩放基线（E0 通过后）
同一 checkpoint，在 val 子集（≥100 张）做 2× center-zoom，预测框反变换回原图，用 COCO eval 比较 APs/AP。可选：4-corner + center 的多裁剪（SAHI 风格）作上界。
**Gate 1**：APs 提升 < 0.3，或 AP 下降 > 0.3 → 不进入训练。注意：子集 AP 只作方向判断，不作论文结论。

## E2 DA-Zoom 最小实现（不大改架构）
- **Router**：轻量 CNN（stride 16）→ 每图 `s∈[1,2], tx, ty` 与门控 `g`；初始 `s=1, t=0, g=0`。
- **Warp**：`grid_sample` 在固定 640 画布内做相对 zoom；GT/预测框做 corner-aligned 仿射变换/反变换。
- **可选高频残差**：zero-init，默认关闭，先验证 zoom 主机制。
- **Loss**：`L_det + λ_gate * mean(g)`；可选小目标密度辅助监督 router（GT 小框生成）。
- **接口**：`RTDETR` 可选 `preprocessor`，默认 identity，推理可关闭；训练/验证走同一确定路径。
- **单测**：identity 输出=输入；框变换往返回差 <1e-3；forward/backward、AMP 通过；不改变原模型参数量统计（新增模块单独计）。
**Gate 2**：单测 + 单 batch 过拟合（loss 下降）后，才允许上 GPU 训练。

## E3 训练与消融（等 P3S-A 结束，且需用户确认）
- 16 ep，seed 0，从同一 P3S-A/B0 初始化；只改 preprocessor；对照：identity / zoom-only / zoom+gate / zoom+gate+high-freq / p=5,8,16 / 1280。
- 指标：AP、APs、APm、APl、MiTA small-token recall、延迟、峰值显存；clean + degraded 两套验证。
- 至少 3 seeds；项目现有 AP 重复底噪约 0.3，APs 方差更大。

## 预算与产出
- E0/E1：CPU 约 2–4 h；E2：实现+单测；E3：每 run 约 5 h（16 ep），需排期。
- 产出：`tools/diagnose_mita_coverage.py`、结果 JSON/CSV、1 页结论与下一步决策。
