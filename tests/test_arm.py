"""arm-kinematics 自检脚本。

运行：python tests/test_arm.py
不需要 pytest：本文件就是一个小型测试运行器，克隆仓库后只需 NumPy 即可验证数学。

每个用例都说明它证明了什么。全部通过意味着 README 里的数字建立在
经过验证的代码之上，而不是看起来合理的拼凑。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from arm import (  # noqa: E402
    DH,
    JOINT_LIMITS,
    clamp_to_limits,
    dh_transform,
    forward_kinematics,
    forward_kinematics_frames,
    geometric_jacobian,
    inverse_kinematics,
    joint_origins,
    manipulability,
    rot_z,
)
from arm.trajectory import (  # noqa: E402
    JointTrajectory,
    cartesian_line,
    matrix_from_quat,
    quat_from_matrix,
    quat_slerp,
)

CASES = []


def case(fn):
    CASES.append(fn)
    return fn


# --------------------------------------------------------------------- 正运动学
@case
def test_fk_zero_config_matches_hand_derivation():
    """零位位姿必须与手算一致：逐个连乘六个 DH 矩阵得到
    p = (0.375, 0, 0.745) m，R = I（推导见 README 附录）。"""
    T = forward_kinematics(np.zeros(6))
    assert np.allclose(T[:3, 3], [0.375, 0.0, 0.745], atol=1e-12), T[:3, 3]
    assert np.allclose(T[:3, :3], np.eye(3), atol=1e-12), T[:3, :3]


@case
def test_fk_base_rotation_rotates_whole_arm():
    """q1 = 90° 时整个手臂绕基座 z 轴旋转：末端位置与姿态同步旋转。"""
    T0 = forward_kinematics(np.zeros(6))
    q = np.zeros(6)
    q[0] = np.pi / 2
    T = forward_kinematics(q)
    assert np.allclose(T[:3, 3], rot_z(np.pi / 2) @ T0[:3, 3], atol=1e-12), T[:3, 3]
    assert np.allclose(T[:3, :3], rot_z(np.pi / 2) @ T0[:3, :3], atol=1e-12), T[:3, :3]


@case
def test_fk_link_lengths_preserved():
    """相邻关节原点间距必须等于 DH 几何：|O1-O0|=d1=0.33，
    |O2-O1|=a2=0.335，|O3-O2|=a3=0.04，|O4-O3|=d4=0.335，
    |O5-O4|=0，|O6-O5|=d6=0.08。随机位形下也成立。"""
    rng = np.random.default_rng(7)
    expected = [0.330, 0.335, 0.040, 0.335, 0.0, 0.080]
    for _ in range(20):
        q = rng.uniform(JOINT_LIMITS[:, 0], JOINT_LIMITS[:, 1])
        origins = joint_origins(q)
        for i, d in enumerate(expected):
            dist = float(np.linalg.norm(origins[i + 1] - origins[i]))
            assert abs(dist - d) < 1e-12, (i, dist, d)


@case
def test_dh_single_transform_known_values():
    """单个 DH 变换退化情形：a=alpha=d=0 时就是绕 z 的纯旋转；
    theta=0、alpha=90° 时就是绕 x 的纯旋转。"""
    assert np.allclose(dh_transform(0.0, 0.0, 0.0, np.pi / 2)[:3, :3],
                       rot_z(np.pi / 2), atol=1e-12)
    T = dh_transform(0.5, np.pi / 2, 0.25, 0.0)
    assert np.allclose(T[:3, 3], [0.5, 0.0, 0.25], atol=1e-12), T[:3, 3]
    assert np.allclose(T[:3, :3],
                       np.array([[1.0, 0.0, 0.0],
                                 [0.0, 0.0, -1.0],
                                 [0.0, 1.0, 0.0]]), atol=1e-12)


# --------------------------------------------------------------------- 逆运动学
@case
def test_ik_fk_roundtrip_random_poses():
    """随机位姿 FK → IK → FK 往返一致：位姿误差 < 1e-6。
    初值取真值加小扰动（模拟实际使用中从邻近位形出发）。"""
    rng = np.random.default_rng(11)
    worst_pos, worst_ori = 0.0, 0.0
    for _ in range(10):
        q_true = rng.uniform(-1.5, 1.5, size=6)
        q_true[4] = rng.uniform(0.3, 1.2) * np.sign(q_true[4] + 1e-9)  # 避开腕奇异
        T = forward_kinematics(q_true)
        seed = clamp_to_limits(q_true + rng.normal(0.0, 0.1, size=6))
        q_sol, info = inverse_kinematics(T[:3, 3], T[:3, :3], q_seed=seed)
        assert info["success"], info
        assert info["position_error"] < 1e-6, info
        assert info["orientation_error"] < 1e-6, info
        worst_pos = max(worst_pos, info["position_error"])
        worst_ori = max(worst_ori, info["orientation_error"])
    print(f"      （最差位置误差 {worst_pos:.2e} m，最差姿态误差 {worst_ori:.2e} rad）")


@case
def test_ik_solution_respects_joint_limits():
    """逆解结果必须落在关节限位内，即使初值在限位外。"""
    q_true = np.array([2.5, -1.8, 2.0, 1.0, 0.8, -2.0])
    T = forward_kinematics(q_true)
    seed = np.array([5.0, -5.0, 5.0, -5.0, 5.0, -5.0])  # 远超限位
    q_sol, info = inverse_kinematics(T[:3, 3], T[:3, :3], q_seed=seed)
    assert info["success"], info
    assert np.all(q_sol >= JOINT_LIMITS[:, 0] - 1e-12)
    assert np.all(q_sol <= JOINT_LIMITS[:, 1] + 1e-12)


@case
def test_ik_reports_failure_for_unreachable_target():
    """够不着的目标（2 m 外）必须返回 success=False，而不是硬凑一个解。"""
    q_sol, info = inverse_kinematics([2.0, 0.0, 0.0], np.eye(3),
                                     q_seed=np.zeros(6), max_iter=100)
    assert not info["success"], info
    assert info["position_error"] > 0.5, info  # 臂展约 0.85 m，误差应显著


# --------------------------------------------------------------------- 雅可比
@case
def test_jacobian_matches_finite_differences():
    """几何雅可比必须与数值微分一致：J·dq ≈ FK(q+dq) − FK(q)，
    位置部分与姿态部分（旋转向量）误差均 < 1e-6。"""
    rng = np.random.default_rng(5)
    for _ in range(5):
        q = rng.uniform(-1.0, 1.0, size=6)
        J = geometric_jacobian(q)
        dq = rng.normal(0.0, 1e-6, size=6)
        T0 = forward_kinematics(q)
        T1 = forward_kinematics(q + dq)
        dp = T1[:3, 3] - T0[:3, 3]
        dR = T1[:3, :3] @ T0[:3, :3].T
        # 旋转向量的一阶近似
        dtheta = 0.5 * np.array([dR[2, 1] - dR[1, 2],
                                 dR[0, 2] - dR[2, 0],
                                 dR[1, 0] - dR[0, 1]])
        pred = J @ dq
        assert np.max(np.abs(pred[:3] - dp)) < 1e-6, (pred[:3], dp)
        assert np.max(np.abs(pred[3:] - dtheta)) < 1e-6, (pred[3:], dtheta)


@case
def test_manipulability_zero_at_wrist_singularity():
    """q5 = 0 时腕部奇异（4、6 轴共线），可操作度应接近 0；
    远离奇异的位形可操作度显著大于 0。"""
    q_sing = np.array([0.3, -0.5, 0.8, 0.2, 0.0, -0.4])
    assert manipulability(q_sing) < 1e-9, manipulability(q_sing)
    q_ok = np.array([0.3, -0.5, 0.8, 0.2, 0.6, -0.4])
    assert manipulability(q_ok) > 1e-3, manipulability(q_ok)


# --------------------------------------------------------------------- 四元数
@case
def test_quaternion_roundtrip_and_slerp():
    """旋转矩阵 ↔ 四元数往返一致；slerp 端点精确，中间姿态为单位四元数。"""
    rng = np.random.default_rng(3)
    for _ in range(10):
        q_true = rng.uniform(-1.0, 1.0, size=6)
        R = forward_kinematics(q_true)[:3, :3]
        assert np.allclose(matrix_from_quat(quat_from_matrix(R)), R, atol=1e-12)
    R0 = np.eye(3)
    R1 = forward_kinematics([0.5, -0.6, 0.9, 0.3, 0.7, -0.4])[:3, :3]
    q0, q1 = quat_from_matrix(R0), quat_from_matrix(R1)
    assert np.allclose(matrix_from_quat(quat_slerp(q0, q1, 0.0)), R0, atol=1e-12)
    assert np.allclose(matrix_from_quat(quat_slerp(q0, q1, 1.0)), R1, atol=1e-12)
    mid = quat_slerp(q0, q1, 0.5)
    assert abs(np.linalg.norm(mid) - 1.0) < 1e-12


# --------------------------------------------------------------------- 轨迹规划
@case
def test_joint_trajectory_endpoints_exact():
    """三次 / 五次轨迹起止点精确到达，起止速度为零；
    五次轨迹起止加速度也为零。"""
    q0 = np.array([0.0, -0.5, 0.5, 0.0, 0.5, 0.0])
    q1 = np.array([0.5, -1.0, 1.0, 0.5, 1.0, -0.5])
    for kind in ("cubic", "quintic"):
        traj = JointTrajectory.single(q0, q1, 2.0, kind=kind)
        p0, v0, a0 = traj.sample(0.0)
        p1, v1, a1 = traj.sample(2.0)
        assert np.allclose(p0, q0, atol=1e-12), (kind, p0)
        assert np.allclose(p1, q1, atol=1e-12), (kind, p1)
        assert np.allclose(v0, 0.0, atol=1e-12), (kind, v0)
        assert np.allclose(v1, 0.0, atol=1e-12), (kind, v1)
        if kind == "quintic":
            assert np.allclose(a0, 0.0, atol=1e-12), (kind, a0)
            assert np.allclose(a1, 0.0, atol=1e-12), (kind, a1)


@case
def test_joint_trajectory_peak_formulas():
    """速度 / 加速度峰值符合解析公式：三次 1.5·|Δq|/T 与 6·|Δq|/T²，
    五次 1.875·|Δq|/T 与 (10/√3)·|Δq|/T²。"""
    dq = np.array([0.6, -0.9, 0.3, 0.0, 0.45, -0.2])
    q0 = np.zeros(6)
    T = 2.0
    traj_c = JointTrajectory.single(q0, q0 + dq, T, kind="cubic")
    assert np.allclose(traj_c.max_velocity(), 1.5 * np.abs(dq) / T, atol=1e-12)
    assert np.allclose(traj_c.max_acceleration(), 6.0 * np.abs(dq) / T ** 2, atol=1e-12)
    traj_q = JointTrajectory.single(q0, q0 + dq, T, kind="quintic")
    assert np.allclose(traj_q.max_velocity(), 1.875 * np.abs(dq) / T, atol=1e-12)
    assert np.allclose(traj_q.max_acceleration(),
                       (10.0 / np.sqrt(3.0)) * np.abs(dq) / T ** 2, atol=1e-9)


@case
def test_time_scaling_satisfies_limits():
    """过快的轨迹（0.5 s）时间缩放因子 > 1，拉伸后速度、加速度均不超限，
    且拉伸前后路径形状（采样点）一致。"""
    q0 = np.zeros(6)
    q1 = np.array([0.8, -1.0, 1.2, 0.6, 1.0, -0.8])
    traj = JointTrajectory.single(q0, q1, 0.5, kind="quintic")
    scale = traj.time_scale()
    assert scale > 1.0, scale
    scaled = traj.scaled(scale)
    assert abs(scaled.duration - 0.5 * scale) < 1e-12
    check = scaled.check_limits()
    assert check["velocity_ok"] and check["acceleration_ok"], check
    for t in np.linspace(0.0, 1.0, 5):
        a, _, _ = traj.sample(t * 0.5)
        b, _, _ = scaled.sample(t * scaled.duration)
        assert np.allclose(a, b, atol=1e-12), (t, a, b)


@case
def test_cartesian_line_endpoints_and_straightness():
    """笛卡尔直线起止位姿精确，中间点到理想直线的偏离 < 1e-6 m，
    姿态沿 slerp 连续变化。"""
    q_start = np.array([0.2, -0.5, 0.7, 0.1, 0.6, -0.3])
    T0 = forward_kinematics(q_start)
    p0, R0 = T0[:3, 3], T0[:3, :3]
    p1 = p0 + np.array([0.10, -0.05, 0.08])
    R1 = forward_kinematics(q_start + np.array([0.0, 0.0, 0.0, 0.0, 0.3, 0.2]))[:3, :3]
    traj = cartesian_line(p0, R0, p1, R1, 1.5, q_seed=q_start, n_samples=51)
    q_a, _, _ = traj.sample(0.0)
    q_b, _, _ = traj.sample(traj.duration)
    assert np.allclose(forward_kinematics(q_a)[:3, 3], p0, atol=1e-6)
    assert np.allclose(forward_kinematics(q_b)[:3, 3], p1, atol=1e-6)
    assert np.allclose(forward_kinematics(q_b)[:3, :3], R1, atol=1e-6)
    direction = (p1 - p0) / np.linalg.norm(p1 - p0)
    for t in np.linspace(0.0, traj.duration, 11):
        q, _, _ = traj.sample(t)
        p = forward_kinematics(q)[:3, 3]
        dev = np.linalg.norm((p - p0) - np.dot(p - p0, direction) * direction)
        assert dev < 1e-6, (t, dev)


@case
def test_trajectory_samples_stay_within_joint_limits():
    """轨迹全程采样点不得越过关节限位。"""
    q0 = np.array([-2.5, -1.8, 2.2, -2.5, -1.8, 2.5])
    q1 = np.array([2.5, 1.8, -2.2, 2.5, 1.8, -2.5])
    traj = JointTrajectory.single(q0, q1, 4.0, kind="quintic")
    for t in np.linspace(0.0, traj.duration, 41):
        q, _, _ = traj.sample(t)
        assert np.all(q >= JOINT_LIMITS[:, 0] - 1e-12), (t, q)
        assert np.all(q <= JOINT_LIMITS[:, 1] + 1e-12), (t, q)


# --------------------------------------------------------------------- 运行器
def main():
    failures = []
    for fn in CASES:
        name = fn.__name__
        try:
            fn()
            print(f"  PASS  {name}")
        except AssertionError as exc:
            failures.append((name, exc or "assertion failed"))
            print(f"  FAIL  {name}: {exc or 'assertion failed'}")
        except Exception as exc:  # noqa: BLE001 - 报告后继续跑其余用例
            failures.append((name, f"{type(exc).__name__}: {exc}"))
            print(f"  ERROR {name}: {type(exc).__name__}: {exc}")

    print()
    if failures:
        print(f"{len(failures)} of {len(CASES)} checks failed")
        return 1
    print(f"all {len(CASES)} checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
