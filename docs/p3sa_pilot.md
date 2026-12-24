# P3S-A / P3* 实现与 16ep pilot（路线 A）

> 日期：2026-12-18  
> 触发：P3-free 2-level pilot 的 Gate 1 失败（B0 39.85 / B1 39.37 / A 39.51 AP，参考 41.90），用户指示**先做路线 A**：实现并验证 P3S-A/P3*，不再继续 2-level confirm。

## 1. 实现内容

### 1.1 DetailBranch 暴露 D3

`src/zoo/rtdetr/p3free.py`：

```python
def forward(self, x, return_d3=False):
    x = self.stem(x)
    x = self.blocks(x)
    if not return_d3:
        return self.downsample(x)
    if self.downsample_factor != 4:
        raise ValueError(...)
    d3 = self.downsample[0](x)   # stride 8
    d4 = self.downsample[1](d3)  # stride 16
    return d3, d4
```

- B0/B1/A 仍只使用 D4；
- P3S-A 同时使用 D3（给 P3*）和 D4（给 P4 DetailFusion）。

### 1.2 P3StarBlock

`P3StarBlock` 已加入 `p3free.py`：

```text
D3 -> local Conv3x3 + BN + SiLU                         -> local3 [B,256,H/8,W/8]
D3 -> 1x1 64->256 -> D3p
Q  = D3p + level_embed[0] + 2D sincos
KV = [D3p + level_embed[0], P4b + level_embed[1]]
MiTA_cross(Q=D3p, KV=[D3p, P4b], pool=(8,5), topk=32)
global3 = out + FFN(LayerNorm(out))
P3* = local3 + gamma3 * global_scale * global3
```

- levels：D3=0，P4b=1；
- `p3star_ffn=512`；
- `p3star_pool_sizes=(8,5)` → D3 64 landmarks + P4 25 = **89 landmarks**；
- `p3star_topk=32`；
- `p3star_global_scale=0.1`；
- `gamma3` 初始化为 0；
- P3* **只作为 decoder memory**，不向 P4 回写。

### 1.3 Encoder / decoder

`HybridEncoderP3Free` 新增：

```text
p3star_enabled
p3star_ffn
p3star_pool_sizes
p3star_topk
p3star_global_scale
p3star_gamma_init
```

- 当 `p3star_enabled=True`：
  - 要求 `detail_enabled=True` 且 `detail_downsample=4`；
  - `out_channels = [256,256,256]`；
  - `out_strides = [8,16,32]`；
  - forward 返回 `[P3*, P4b, P5b]`。
- decoder 配置为 3 levels、`feat_strides=[8,16,32]`、`num_points=[4,4,4]`。

### 1.4 MiTA per-level pool

`src/zoo/rtdetr/mita_self_attention.py` 的 `_pool_tokens` 现在支持：

- 标量 `pool_size`：所有 level 同一 pool size；
- 序列 `pool_size=(p_d3,p_p4)`：每个 level 单独池化；
- 路由仍来自 KV memory（不是 query），且 `P3*` 的 router pool 使用 D3/P4 两层。

## 2. 配置

- encoder/decoder include：
  `configs/rtdetrv2/include/rtdetrv2_r50vd_p3sa.yml`
- 训练配置：
  `configs/rtdetrv2/20pct/rtdetr_r50_640_p3sa_36e_anneal.yml`
- pilot 通过 `-u epoches=16` 使用同一配置，输出：
  `output/20pct/p3sa_pilot/P3S-A_16e`

## 3. 验证结果

新增 `tests/test_p3sa_forward.py`：

- 640, batch2, train + backward：**PASS**
- 640, batch2, eval：**PASS**
- 1280, batch1, eval：**PASS**
- 额外 640, batch8, train + backward：**PASS**
- `P3*` gamma 初始 0，但梯度非零；
- pools=(8,5)，out_channels=[256,256,256]，out_strides=[8,16,32]；
- 单独验证 `_pool_tokens`：D3 80×80 + P4 40×40、pool=(8,5) 时 router 数 = **89**，与设计一致。

旧测试 `tests/test_p3free_forward.py` 中 B0/B1/A 仍全部 PASS。

## 4. Profile

| 模型 | params | GMACs @640 | GMACs @1280 | 640 b1 | 640 b8 | 1280 b1 | 640 b8 peak mem |
|---|---:|---:|---:|---:|---:|---:|---:|
| V-C3 | 42.891M | 67.95 | 266.79 | 14.59 ms | 94.60 ms | 40.90 ms | 1.28 GB |
| B0 | 37.425M | 43.87 | — | 15.06 ms | 65.83 ms | 30.00 ms | 1.26 GB |
| B1 | 39.003M | 47.18 | — | 15.08 ms | 69.82 ms | 31.76 ms | 1.27 GB |
| A | 39.810M | 48.67 | 189.79 | 15.20 ms | 77.87 ms | 35.89 ms | 1.30 GB |
| **P3S-A** | **40.716M** | **57.66** | **225.62** | **18.89 ms** | **130.59 ms** | **59.03 ms** | **5.36 GB** |

注意：

- GMACs 只统计 Conv/Linear，**不含 attention matmul**；
- P3S-A 的 Conv/Linear GMACs 仍低于 V-C3，但实测 latency **高于 V-C3**（640 b8 130.59 vs 94.60 ms），且 3-level decoder memory + P3* 使 640 b8 推理显存升到 5.36 GB；
- 因此 P3S-A 的定位是**小目标精度恢复**，不能直接宣称效率优于 V-C3；若后续需要效率故事，要另做 attention/decoder 优化。

训练内存：

- 640 batch8、AMP + AdamW（模拟训练）峰值约 **9.54 GB**，低于 16 GB；
- 真实 16ep pilot 已启动，启动时 GPU 占用约 11.8 GB。

## 5. 运行与最终结果

- 启动时间：**2026-12-18 08:44:09**
- 结束时间：**2026-12-18 16:58:51**，exit 0，耗时 **8.24h**
- 队列：`tools/run_p3free_queue.py --phase p3sa_pilot`
- 训练：`output/20pct/p3sa_pilot/P3S-A_16e`
- 设置：seed 0，16ep，640，20% COCO，AMP+EMA，workers=0
- 参考对比：V-C3 pilot ep15 AP = 41.90；B0/B1/A = 39.85/39.37/39.51

### 16ep 最终结果（epoch 15）

| 模型 | AP | AP50 | AP75 | AP_S | AP_M | AP_L |
|---|---:|---:|---:|---:|---:|---:|
| B0 | 39.85 | 57.13 | 42.93 | 20.10 | 44.42 | 58.31 |
| B1 | 39.37 | 56.50 | 42.35 | 20.39 | 44.12 | 56.98 |
| A | 39.51 | 56.66 | 42.61 | 20.22 | 44.22 | 56.87 |
| **P3S-A** | **40.51** | **57.56** | **43.64** | **22.49** | **44.87** | **57.91** |

- P3S-A 是四个 P3-free 模型中 **AP 和 AP_S 最高**的；
- 相对 B0：AP **+0.66**，AP_S **+2.39**；
- 相对 A：AP **+1.00**，AP_S **+2.27**；
- 相对 V-C3 pilot（41.90）：AP 仍低 **1.39**；
- 相对 V-C3 36ep（45.08 / 26.63）：AP 低 4.57，AP_S 低 4.14（训练预算不同，不能直接作最终对比）。

结论：P3* 确实把 P3-free 模型的 AP_S 拉高了，并且把 AP 拉回到 P3-free 家族第一；但目前仍没有超过 V-C3 原版，且 latency/显存代价较大。是否进入 36ep confirm 需单独决定。

### 实时进度

- 2026-12-18 08:47 快照：
  - 训练已进入 **Epoch 0**，进度约 **300/2957 iters**；
  - 当前 epoch 剩余时间约 23 分钟（约 27–28 分钟/epoch）；
  - 训练日志 `max mem: 10265 MiB`，未出现 OOM；
  - 首个验证 epoch 尚未完成，因此 `output/20pct/p3sa_pilot/P3S-A_16e/log.txt` 尚无指标行。
- 2026-12-18 09:19 首个验证结果（epoch 0）：
  - P3S-A：AP **9.63**，AP_S **7.01**
  - 同 epoch 参考：B0 AP 9.26 / AP_S 6.92；A AP 9.19 / AP_S 5.75
  - 仅 epoch 0，尚未形成趋势，不作结论。
- 2026-12-18 09:40 第二个验证结果（epoch 1）：
  - P3S-A：AP **19.54**，AP_S **11.17**
  - 同 epoch 参考：B0 AP 18.94 / AP_S 9.98；A AP 19.19 / AP_S 10.16
  - 早期指标略高于 B0/A，但仅 2 个 epoch，仍需继续观察。
- 2026-12-18 10:11 第三个验证结果（epoch 2）：
  - P3S-A：AP **25.75**，AP_S **13.75**
  - 同 epoch 参考：B0 AP 25.65 / AP_S 12.39
  - P3S-A 在 AP 与 AP_S 上均略高于 B0；继续观察是否能保持。
- 2026-12-18 10:42 第四个验证结果（epoch 3）：
  - P3S-A：AP **29.73**，AP_S **15.55**
  - 同 epoch 参考：B0 AP 29.98 / AP_S 14.55
  - P3S-A 的 AP_S 领先 +1.00，但 AP 低约 0.25；早期 AP_S 优势仍在，AP 尚未反超。
- 2026-12-18 11:13 第五个验证结果（epoch 4）：
  - P3S-A：AP **32.45**，AP_S **17.24**
  - 同 epoch 参考：B0 AP 32.26 / AP_S 15.54；A AP 31.46 / AP_S 15.96
  - P3S-A 在 AP 和 AP_S 上均领先 B0/A；AP_S 领先约 +1.7。早期趋势转为正向，继续观察。
- 2026-12-18 11:39 第六个验证结果（epoch 5）：
  - P3S-A：AP **34.04**，AP_S **17.79**
  - 同 epoch 参考：B0 AP 33.60 / AP_S 16.37；A AP 32.84 / AP_S 16.95；B1 AP 33.14 / AP_S 16.54
  - P3S-A 的 AP 比 B0 高约 +0.44，AP_S 高约 +1.42；优势保持。
- 2026-12-18 11:59 第七个验证结果（epoch 6）：
  - P3S-A：AP **34.99**，AP_S **18.58**
  - 同 epoch 参考：B0 AP 34.49 / AP_S 16.81；A AP 33.71 / AP_S 17.43；B1 AP 33.97 / AP_S 17.12
  - 相对 B0：AP +0.50，AP_S +1.77；优势仍在。
- 2026-12-18 12:38 第八个验证结果（epoch 7）：
  - P3S-A：AP **35.88**，AP_S **18.98**
  - 同 epoch 参考：B0 AP 35.17 / AP_S 16.89；A AP 34.63 / AP_S 17.81；B1 AP 34.75 / AP_S 17.44
  - 相对 B0：AP +0.71，AP_S +2.09；相对 A：AP +1.25，AP_S +1.17；优势继续扩大。
- 2026-12-18 12:59 第九个验证结果（epoch 8）：
  - P3S-A：AP **36.66**，AP_S **19.38**
  - 同 epoch 参考：B0 AP 35.83 / AP_S 17.34；A AP 35.46 / AP_S 18.28；B1 AP 35.31 / AP_S 17.92
  - 相对 B0：AP +0.83，AP_S +2.04；截至一半训练，P3S-A 持续领先。
- 2026-12-18 13:35 第十个验证结果（epoch 9）：
  - P3S-A：AP **37.30**，AP_S **19.73**
  - 同 epoch 参考：B0 AP 36.56 / AP_S 17.80；A AP 36.12 / AP_S 18.63；B1 AP 36.11 / AP_S 18.22
  - 相对 B0：AP +0.74，AP_S +1.93；优势保持。
- 2026-12-18 13:56 第十一个验证结果（epoch 10）：
  - P3S-A：AP **38.00**，AP_S **19.96**
  - 同 epoch 参考：B0 AP 37.23 / AP_S 18.20；A AP 36.86 / AP_S 18.78；B1 AP 36.83 / AP_S 18.79
  - 相对 B0：AP +0.77，AP_S +1.76；优势保持。
- 2026-12-18 16:58:51 训练完成（exit 0，8.24 h）：
  - P3S-A 最终 epoch 15：AP **40.51**，AP50 57.56，AP75 43.64，AP_S **22.49**，AP_M 44.87，AP_L 57.91，AR_S **40.69**。
  - 相对 P3F-A 终值（AP 39.51 / AP_S 20.22 / AR_S 36.94）：AP +1.00，AP_S +2.27，AR_S +3.75。
  - 仍未达到 V-C3 16ep 5-seed 均值（AP 41.90 / AP_S 24.14）；按用户指示不进入 36ep confirm，也不再启动后续训练。
