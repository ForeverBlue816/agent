"""回合集。规格字符串：
  v0 / v0.1                         合成沙盒
  real:<目录1>,<目录2>[:bin=3]      真实背景上的半合成回合（目录是脱敏后的事件目录，含 stance.parquet）
返回 (回合列表, ToolEnv 的额外参数, 起始种子)。
"""
from .sandbox import make_suite, SANDBOX_VERSION


def build_suite(spec=None, n_per_type=20):
    spec = spec or SANDBOX_VERSION
    if spec in ("v0", "v0.1"):
        return make_suite(n_per_type, version=spec), {}, 1000
    if spec.startswith("real:"):
        from .realbg import load_background, make_real_suite
        parts = spec[5:].split(":")
        dirs = [d for d in parts[0].split(",") if d]
        bin_h = 3
        for p in parts[1:]:
            if p.startswith("bin="): bin_h = int(p[4:])
        bgs = [load_background(d) for d in dirs]
        return make_real_suite(bgs, n_per_type), {"bin_h": bin_h}, 5000
    raise ValueError(f"未知回合集：{spec}")
