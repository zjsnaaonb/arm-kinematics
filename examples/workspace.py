"""工作空间采样：关节空间均匀随机采样 → 正运动学 → 末端位置统计。

运行：python examples/workspace.py [--samples N] [--seed S]
有 matplotlib 时画出工作空间散点图并保存为 workspace.png；
没有时只输出采样统计。
"""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from arm import JOINT_LIMITS, forward_kinematics, manipulability  # noqa: E402


def sample_workspace(n_samples: int, seed: int = 0):
    """关节空间均匀采样，返回末端位置 (N, 3) 与可操作度 (N,)。"""
    rng = np.random.default_rng(seed)
    lo, hi = JOINT_LIMITS[:, 0], JOINT_LIMITS[:, 1]
    qs = rng.uniform(lo, hi, size=(n_samples, 6))
    pts = np.array([forward_kinematics(q)[:3, 3] for q in qs])
    mani = np.array([manipulability(q) for q in qs])
    return pts, mani, qs


def main():
    parser = argparse.ArgumentParser(description="机械臂工作空间随机采样")
    parser.add_argument("--samples", type=int, default=20000, help="采样点数")
    parser.add_argument("--seed", type=int, default=0, help="随机种子")
    args = parser.parse_args()

    pts, mani, _ = sample_workspace(args.samples, args.seed)
    r = np.linalg.norm(pts, axis=1)
    print(f"采样点数：{args.samples}")
    print(f"末端位置范围：x [{pts[:, 0].min():.3f}, {pts[:, 0].max():.3f}] m")
    print(f"              y [{pts[:, 1].min():.3f}, {pts[:, 1].max():.3f}] m")
    print(f"              z [{pts[:, 2].min():.3f}, {pts[:, 2].max():.3f}] m")
    print(f"距基座距离：最小 {r.min():.3f} m，最大 {r.max():.3f} m")
    print(f"可操作度：均值 {mani.mean():.4f}，中位 {np.median(mani):.4f}，"
          f"最大 {mani.max():.4f}")
    print(f"近奇异点（可操作度 < 1e-3）占比：{np.mean(mani < 1e-3) * 100:.2f}%")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("未安装 matplotlib，跳过绘图（pip install matplotlib 后可画图）。")
        return 0

    fig = plt.figure(figsize=(10, 4))
    ax1 = fig.add_subplot(121)
    ax1.scatter(pts[:, 0], pts[:, 2], s=0.4, c=mani, cmap="viridis")
    ax1.set_xlabel("x (m)")
    ax1.set_ylabel("z (m)")
    ax1.set_title("workspace: x-z projection")
    ax1.set_aspect("equal")
    ax1.grid(True, alpha=0.3)
    ax2 = fig.add_subplot(122, projection="3d")
    ax2.scatter(pts[:, 0], pts[:, 1], pts[:, 2], s=0.4, c=mani, cmap="viridis")
    ax2.set_xlabel("x (m)")
    ax2.set_ylabel("y (m)")
    ax2.set_zlabel("z (m)")
    ax2.set_title("workspace: 3D")
    fig.tight_layout()
    out = Path(__file__).resolve().parent / "workspace.png"
    fig.savefig(out, dpi=120)
    print(f"工作空间图已保存：{out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
