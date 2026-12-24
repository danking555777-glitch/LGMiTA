"""Demonstrate the RNG-stream confound: swapping a module changes the
initialization of every module constructed after it."""
import sys, torch
sys.path.insert(0, ".")
from src.core import YAMLConfig

def build(cfg_path, seed=0):
    torch.manual_seed(seed)
    cfg = YAMLConfig(cfg_path)
    cfg.yaml_cfg["PResNet"]["pretrained"] = False
    return cfg.model

pairs = [
    ("V-C2",  "configs/rtdetrv2/20pct/rtdetr_r50_640_vanilla_cnn2_8e.yml"),
    ("V-LG2", "configs/rtdetrv2/20pct/rtdetr_r50_640_vanilla_lgmita_8e.yml"),
    ("V-C3",  "configs/rtdetrv2/20pct/rtdetr_r50_640_vanilla_8e.yml"),
    ("M-C3",  "configs/rtdetrv2/20pct/rtdetr_r50_640_mita_8e.yml"),
]
models = {name: build(path) for name, path in pairs}
sd = {name: {k: v.clone() for k, v in m.state_dict().items()} for name, m in models.items()}

def compare(a, b, focus):
    common = [k for k in sd[a] if k in sd[b] and sd[a][k].shape == sd[b][k].shape]
    same = [k for k in common if torch.equal(sd[a][k], sd[b][k])]
    diff = [k for k in common if k not in same]
    print(f"\n{a} vs {b}:  shared-shape tensors = {len(common)}, identical = {len(same)}, different = {len(diff)}")
    # group the differences by top-level module
    from collections import Counter
    groups = Counter(k.split(".")[0] + "." + (k.split(".")[1] if len(k.split(".")) > 1 else "") for k in diff)
    for g, c in groups.most_common(8):
        print(f"   differs: {g:45s} {c:4d} tensors")
    print(f"   {focus}: " + ("IDENTICAL" if all(k in same for k in common if k.startswith(focus)) else "DIFFERENT"))
    return groups

print("="*88)
print("Same seed (0) for both models -- any difference below comes purely from")
print("the order in which modules consume the global RNG stream.")
print("="*88)
compare("V-C2", "V-LG2", "encoder.fpn_blocks.0.local_block")
compare("V-C3", "M-C3",  "encoder.encoder")
