# LG-MiTA — Local-Global MiTA Fusion for RT-DETRv2

本仓库保存 **LG-MiTA** 的代码与实验记录。

LG-MiTA 是 RT-DETRv2 CCFM 中 `fpn_blocks[0]`（C5+C4 融合块）的一个替换模块：
在保留原 CSPRep（RepVGG）局部分支的同时，增加一个基于 MiTA（landmark 路由的
top-k KV 注意力）的全局跨尺度分支，二者以可学习门控 `gamma` 合并。

这也是本项目**最早对 RepVGG 的改动**：原本 `fpn_blocks[0]` 是纯 CSPRep（3 个
RepVGG block），最早把它改成“局部 RepVGG + 全局 MiTA”双分支的模块就是
`LGMiTAFusionBlock`。

```python
y_local  = CSPRepLayer(2*hidden, hidden, num_blocks=2)(cat([up(P5), P4]))   # RepVGG 局部
y_global = MiTACrossAttention(Q=P4, KV=[P5, P4])                           # MiTA 全局
y        = y_local + gamma * global_scale * y_global                       # gamma 初始为 0
```

- 代码：`src/zoo/rtdetr/mita_fusion.py` 中的 `LGMiTAFusionBlock`
- 接入：`src/zoo/rtdetr/hybrid_encoder.py` 中 `fuse_type: lg_mita`（默认只替换 `fuse_blocks: [0]`）
- 复用的注意力：`src/zoo/rtdetr/mita_self_attention.py` 中的 `MiTACrossAttention`
- 训练入口：`tools/train.py`

## 模块结构

| 部分 | 说明 |
|---|---|
| 局部分支 `self.local_block` | `CSPRepLayer(2*hidden, hidden, num_blocks=fuse_local_blocks)`，即 `fuse_local_blocks` 个 RepVggBlock（主实验为 2） |
| 全局分支 Query | S4 token（640 输入下 40×40 = 1600） |
| 全局分支 KV | 原始 S5 token（20×20 = 400）+ S4 token（1600），共 2000，不做 4× 上采样复制 |
| 全局注意力 | `MiTACrossAttention(router_source="memory", pool_size=5, topk=16)`，S5/S4 带 level embedding 与 2D sincos 位置编码 |
| 全局 FFN | `fuse_ffn: 1024`，只对 S4 query 做 FFN |
| 门控 | `y = y_local + gamma * global_scale * y_global`；`gamma` 初始 0（初始化时严格等于原 CSPRep），`global_scale` 默认 0.1；`y_global` **不**零初始化，保证 `gamma` 能拿到梯度 |

配置示例（`configs/rtdetrv2/20pct/rtdetr_r50_640_vanilla_lgmita_8e.yml`）：

```yaml
HybridEncoder:
  attn_type: vanilla
  fuse_type: lg_mita
  fuse_blocks: [0]
  fuse_local_blocks: 2
  fuse_ffn: 1024
  fuse_pool_size: 5
  fuse_topk: 16
  fuse_level_embed: True
  fuse_gamma_init: 0.0
  fuse_global_scale: 0.1
```

## 实验结论（20% COCO / 640 / 36ep / full val2017）

主结果（5 seeds，AP）：

| 配置 | 说明 | s0 | s1 | s2 | s3 | s4 | mean ± sd |
|---|---|---|---:|---:|---:|---:|---:|---:|
| V-C3 | vanilla AIFI + CSPRep-3 | 45.08 | 45.62 | 45.27 | 45.44 | 45.75 | **45.43 ± 0.27** |
| V-C2 | vanilla AIFI + CSPRep-2（容量对照） | 45.14 | 45.66 | 45.45 | 45.40 | 45.26 | **45.38 ± 0.20** |
| V-LG2 | vanilla AIFI + LG-MiTA (local2) | 45.85 | 45.89 | 45.86 | 45.59 | 45.85 | **45.81 ± 0.12** |

- 配对检验：`V-LG2 − V-C2 = +0.426 ± 0.225`（t = 4.23，df = 4，5/5 为正）。
- 受控实验（同初始化 + 同 RNG，n = 3）：`+0.183 ± 0.110`（t = 2.89，不显著）。
- 强度扫描（seed 0，`global_scale` 0.1 / 0.5 / 1.0）：45.85 / 45.96 / 45.95，
  1.4%–14% 区间对强度不敏感。
- AIFI-MiTA：`M-C3 = 45.50 ± 0.36`（配对 +0.18，t = 0.72，不显著）→ AIFI 位置被否定。
- 训练中 `gamma` 会离开 0（8ep 时约 0.13），说明全局分支确实被使用。

> 注意：36ep 的 LR milestone 设为 1000，训练实际上**未收敛**；效应量约 1.4σ 噪声水平；
> 因此本仓库的结论定位为“中等证据 / 负结果与方法学发现并重”，详见 `docs/EXPERIMENTS_SUMMARY.md`
> 与 `docs/analysis_review.md`。

## 仓库结构

```
.
├── src/                 # RT-DETRv2 训练骨架 + MiTA / LG-MiTA / 其他变体模块
│   └── zoo/rtdetr/
│       ├── mita_fusion.py          # LGMiTAFusionBlock / MiTAFusionBlock / CSMiTAFusionBlock
│       ├── mita_self_attention.py  # MiTASelfAttention / MiTACrossAttention
│       └── hybrid_encoder.py       # fuse_type: cnn | mita | lg_mita | cs_mita
├── configs/             # LG-MiTA 及其对照（V-C3/V-C2、M-LG2、M-LG3、dose、1280、P3 等）
├── tools/               # train.py / profile_*.py / summarize_phase1.py / postprocess_results.py 等
├── scripts/             # 实验启动脚本（run_phase1_lgmita.sh 等）
├── tests/               # forward 冒烟测试
├── docs/                # 实验计划、结果总结、复盘
└── results/             # 结果表 CSV + 每个 run 的逐 epoch log.txt（JSON lines）
```

## 复现

环境：`requirements.txt`（torch>=2.0.1、torchvision、faster-coco-eval、pyyaml、pycocotools …）。
数据集路径在 `configs/dataset/coco20_fullval_detection.yml` 中，当前写的是本机路径
`E:/Learning/datasets/...`，换机器时改成自己的路径即可。

```bash
# 冒烟测试
python tests/test_aifi_forward.py

# 8ep 主实验（640 / 20% COCO）
python tools/train.py -c configs/rtdetrv2/20pct/rtdetr_r50_640_vanilla_lgmita_8e.yml --seed 0 --use-amp
python tools/train.py -c configs/rtdetrv2/20pct/rtdetr_r50_640_mita_lgmita_8e.yml    --seed 0 --use-amp
python tools/train.py -c configs/rtdetrv2/20pct/rtdetr_r50_640_mita_lgmita_local3_8e.yml --seed 0 --use-amp

# 36ep 主结果
python tools/train.py -c configs/rtdetrv2/20pct/rtdetr_r50_640_vanilla_lgmita_36e_anneal.yml --seed 0 --use-amp

# 汇总 Phase 1 结果
python tools/summarize_phase1.py
```

## 说明

- 本仓库是 `MiTA_AIFI` 工作目录的精简快照，去掉权重（`.pth`，数百 MB）、TensorBoard
  event、数据集与图片类文档；保留了 LG-MiTA 主线的代码、配置、文档和可复核的结果表/逐 epoch 日志。
- 原始训练 stdout 日志（`output/20pct/logs/*.log`）未上传，可按上面的命令重新生成。
- 代码基于 RT-DETRv2（Apache-2.0）研究骨架修改。
