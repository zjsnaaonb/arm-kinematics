"""完整流程演示：目标位姿 → 逆解 → 关节轨迹 → 末端轨迹 → 限幅检查。

运行：python examples/demo.py
只依赖 NumPy。
"""

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from arm import (  # noqa: E402
    forward_kinematics,
    inverse_kinematics,
    manipulability,
    rpy_to_matrix,
)
from arm.trajectory import JointTrajectory, cartesian_line, forward_kinematics_path  # noqa: E402


def fmt_q(q):
    """关节角（弧度）格式化为度数，便于阅读。"""
    return "[" + ", ".join(f"{np.degrees(v):7.2f}°" for v in q) + "]"


def main():
    print("=" * 64)
    print("arm-kinematics 演示：6 自由度机械臂运动学与轨迹规划")
    print("=" * 64)

    # ---- 1. 起点：待机位（避开 q5=0 的腕部奇异；零位本身可操作度为 0）--
    q_home = np.array([0.0, -0.6, 0.9, 0.0, 0.7, 0.0])
    T_home = forward_kinematics(q_home)
    print("\n[1] 起点（待机位）")
    print(f"    关节角：{fmt_q(q_home)}")
    print(f"    末端位置：{np.round(T_home[:3, 3], 4)} m")
    print(f"    可操作度：{manipulability(q_home):.4f}")

    # ---- 2. 目标位姿：位置 + RPY 姿态 ----------------------------------
    # 目标取自一个已知关节构型的正运动学结果，保证可达；六个关节都与起点不同。
    q_target_true = np.array([0.6, -0.3, 0.5, -0.5, 1.0, 0.4])
    T_target = forward_kinematics(q_target_true)
    p_target = T_target[:3, 3]
    R_target = T_target[:3, :3]
    print("\n[2] 目标位姿")
    print(f"    目标位置：{np.round(p_target, 4)} m")
    print(f"    目标姿态（旋转矩阵）：\n{np.round(R_target, 4)}")

    # ---- 3. 逆运动学 ----------------------------------------------------
    t0 = time.perf_counter()
    q_sol, info = inverse_kinematics(p_target, R_target, q_seed=q_home)
    t_ik = time.perf_counter() - t0
    T_sol = forward_kinematics(q_sol)
    print("\n[3] 逆运动学（DLS，初值取待机位）")
    print(f"    成功：{info['success']}，迭代 {info['iterations']} 次，"
          f"耗时 {t_ik * 1000:.2f} ms")
    print(f"    解得关节角：{fmt_q(q_sol)}")
    print(f"    位置误差：{info['position_error']:.3e} m")
    print(f"    姿态误差：{info['orientation_error']:.3e} rad")
    print(f"    末端可操作度：{manipulability(q_sol):.4f}")
    assert info["success"], "逆解失败"

    # ---- 4. 关节空间五次多项式轨迹 --------------------------------------
    duration = 3.0
    traj = JointTrajectory.single(q_home, q_sol, duration, kind="quintic")
    scale = traj.time_scale()
    if scale > 1.0:
        print(f"\n[4] 轨迹需时间缩放 ×{scale:.2f} 才能满足限幅")
        traj = traj.scaled(scale)
        duration = traj.duration
    print(f"\n[4] 关节空间五次多项式轨迹（时长 {duration:.2f} s）")
    check = traj.check_limits()
    print(f"    速度峰值：{np.round(traj.max_velocity(), 3)} rad/s")
    print(f"    加速度峰值：{np.round(traj.max_acceleration(), 3)} rad/s²")
    print(f"    限幅检查：速度 {'通过' if check['velocity_ok'] else '超限'}，"
          f"加速度 {'通过' if check['acceleration_ok'] else '超限'}")
    for t in (0.0, duration / 2, duration):
        q, qd, qdd = traj.sample(t)
        p = forward_kinematics(q)[:3, 3]
        print(f"    t={t:4.2f}s 关节 {fmt_q(q)}")
        print(f"           末端 {np.round(p, 4)} m，"
              f"|qd|max={np.max(np.abs(qd)):.3f} rad/s")

    # ---- 5. 笛卡尔直线段：末端沿直线再平移 0.15 m -----------------------
    p1 = p_target + np.array([0.0, 0.15, 0.05])
    R1 = rpy_to_matrix(0.0, 0.0, np.radians(20.0)) @ R_target
    t0 = time.perf_counter()
    cart = cartesian_line(p_target, R_target, p1, R1, 2.0, q_seed=q_sol)
    t_cart = time.perf_counter() - t0
    pts = forward_kinematics_path(cart, np.linspace(0.0, cart.duration, 11))
    # 直线度：各采样点到理想直线的最大偏离
    direction = (p1 - p_target) / np.linalg.norm(p1 - p_target)
    dev = np.max(np.linalg.norm(
        (pts - p_target) - np.outer((pts - p_target) @ direction, direction), axis=1))
    check = cart.check_limits()
    print("\n[5] 笛卡尔直线段（位置线性 + 姿态 slerp，2.0 s，101 个采样点）")
    print(f"    规划耗时：{t_cart * 1000:.2f} ms")
    print(f"    起点 {np.round(pts[0], 4)} m → 终点 {np.round(pts[-1], 4)} m")
    print(f"    直线最大偏离：{dev:.3e} m")
    print(f"    关节速度峰值：{np.round(cart.max_velocity(), 3)} rad/s")
    print(f"    限幅检查：速度 {'通过' if check['velocity_ok'] else '超限'}，"
          f"加速度 {'通过' if check['acceleration_ok'] else '超限'}")
    print(f"    终点关节角：{fmt_q(cart.sample(cart.duration)[0])}")

    print("\n全部完成。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
