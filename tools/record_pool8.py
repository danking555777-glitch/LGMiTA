"""Record the pool_size 16 -> 8 correction and the P3 cost table.

Measured on 2026-12-15 at 1280x1280, batch 1, fp16:

    baseline (P5 only)   41.83 ms   1.00x   0.68 GB
    P3-C  msda@P3        43.95 ms   1.05x   0.71 GB
    P3-B5  MiTA pool5    47.47 ms   1.13x   1.00 GB
    P3-B8  MiTA pool8    48.65 ms   1.16x   1.09 GB
    P3-B16 MiTA pool16   53.70 ms   1.28x   1.61 GB
    P3-A  vanilla@P3     73.00 ms   1.75x   0.71 GB

The pool 16 -> 8 change removes 5.05 ms (1.28x -> 1.16x) at a granularity cost
of 80x80 px -> 160x160 px per landmark.
"""
import io

PATH = 'docs/plan_p3.md'

BLOCK = """
---

## 10. landmark 参数修正：pool 16 → 8（2026-12-15）

### 10.1 问题：pool_size 16 让 MiTA 在 P3 上过贵

MiTA 单层的成本由两项组成：

```
压缩分支：  ~4 · M · N · d      M = pool_size^2，线性于 M 且线性于 N
路由分支：  ~2 · N · K · d      只随 topk 线性
```

P3/1280 下 N = 25,600。pool 从 5 改到 16 让 M 从 25 涨到 256，
压缩项涨 **10.2 倍**（0.66 → 6.71 GMACs），而路由项不变。

**也就是说：该层 98% 的算术是 landmark 记账，不是注意力本身。**

更关键的是访存：压缩分支要物化 `[B,H,M,N]`。

| M | `[B,H,M,N]` 元素数（B=1,H=8,N=25600） | fp16 |
|---:|---:|---:|
| 25 | 5.1 M | 10 MB |
| 64 | 13.1 M | 26 MB |
| 256 | 52.4 M | **105 MB** |

MiTA 在 P3 上是访存瓶颈而非算力瓶颈，所以 M 的放大直接反映为时延。

### 10.2 单层注意力时延随参数变化（实测）

| pool | M | topk | 注意力 GMACs | 中位 ms | 峰值 GB |
|---:|---:|---:|---:|---:|---:|
| 5 | 25 | 16 | 7.58 | **4.82** | 0.65 |
| 8 | 64 | 16 | 8.60 | **5.64** | 0.74 |
| 10 | 100 | 16 | 9.54 | 6.53 | 0.82 |
| 16 | 256 | 16 | 13.63 | **10.94** | 1.26 |
| 5 | 25 | 64 | 8.21 | 14.10 | 1.87 |

topk 从 16 提到 64 反而更贵（4.82 → 14.10 ms），因为路由分支要物化
`[B,H,N,K,d]`。**加大 topk 不是廉价的优化方向。**

### 10.3 端到端时延（1280，batch 1，fp16，实测）

| 配置 | 端到端 ms | 相对基线 | 增量 ms | 峰值 GB |
|---|---:|---:|---:|---:|
| baseline（只有 P5 注意力） | 41.83 | 1.00× | — | 0.68 |
| **P3-C 可变形注意力** | **43.95** | **1.05×** | **+2.13** | 0.71 |
| P3-B5 MiTA pool5 | 47.47 | 1.13× | +5.65 | 1.00 |
| **P3-B8 MiTA pool8（新主配置）** | **48.65** | **1.16×** | **+6.82** | 1.09 |
| P3-B16 MiTA pool16（旧） | 53.70 | 1.28× | +11.87 | 1.61 |
| P3-A vanilla@P3 | 73.00 | 1.75× | +31.18 | 0.71 |

**修正后：pool 16 → 8 省下 5.05 ms，端到端从 1.28× 改善到 1.16×。**

### 10.4 修正后的结论

| 对比 | 结果 |
|---|---|
| MiTA vs vanilla 全注意力 | MiTA **便宜 4.6 倍**（+6.82 vs +31.18 ms） |
| **MiTA vs 可变形注意力** | **MiTA 贵 3.2 倍**（+6.82 vs +2.13 ms） |
| MiTA 显存 vs 基线 | 多 60%（1.09 vs 0.68 GB） |

**调参能改善 MiTA 的绝对成本，但改变不了相对竞争格局：可变形注意力仍显著更便宜。**

MiTA 的效率主张只能建立在"比全注意力便宜"上，而全注意力本来就不可接受。

### 10.5 粒度与成本的真实权衡

| pool | 每个 landmark 覆盖 | 折算像素 | 相对 32px 小目标 | 端到端 ms |
|---:|---:|---:|---:|---:|
| 5 | 1024 token | 256×256 px | 8 倍大 | 47.47 |
| **8** | **400 token** | **160×160 px** | **5 倍大** | **48.65** |
| 16 | 100 token | 80×80 px | 2.5 倍大 | 53.70 |

pool 8 是折中：粒度比 pool 5 好 1.6 倍（线性），成本只高 2.5%。

### 10.6 P3 主配置已改为 pool 8

- 新配置：`configs/rtdetrv2/20pct/pivot/rtdetr_r50_1280_p3_mita_p8_24e.yml`
- 队列顺序：P3-B8 → P3-C → P3-B5 → P3-A（按价值排序）
- P3-B16 保留为可选消融，不进主队列
"""


def main():
    text = io.open(PATH, encoding='utf-8').read()
    if '## 10. landmark 参数修正' in text:
        print('already recorded')
        return
    io.open(PATH, 'a', encoding='utf-8').write(BLOCK)
    print('appended section 10')


if __name__ == '__main__':
    main()
