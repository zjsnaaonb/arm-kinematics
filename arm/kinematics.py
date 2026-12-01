"""六自由度串联机械臂运动学：标准 DH 建模、正逆运动学、雅可比与奇异性。

约定（代码、测试与 README 全部保持一致）：
- 标准 DH 参数：第 i 个连杆变换为
      A_i = RotZ(θ_i) · TransZ(d_i) · TransX(a_i) · RotX(α_i)
  其中 θ_i = q_i（无关节偏置）。
- 基坐标系 {0} 在底座中心，z0 竖直向上；末端坐标系 {6} 原点在法兰中心，
  z6 沿工具轴向外。
- 角度一律用弧度，长度一律用米。
- 末端 4、5、6 关节轴交于一点（球形腕），腕心在连杆 4 的原点。
"""

from __future__ import annotations

import numpy as np

# ---------------------------------------------------------------------------
# 机械臂几何：标准 DH 参数表，每行 (a, alpha, d)，theta = q_i
# ---------------------------------------------------------------------------
#   i |  a_i (m) | alpha_i |  d_i (m) | theta_i
#   1 |    0.000 |   +90°  |   0.330  |   q1     基座回转，肩高 0.33 m
#   2 |    0.335 |    0°   |   0.000  |   q2     大臂 0.335 m
#   3 |    0.040 |   -90°  |   0.000  |   q3     肘部小偏置 0.04 m
#   4 |    0.000 |   -90°  |   0.335  |   q4     前臂 0.335 m（沿 z3）
#   5 |    0.000 |   +90°  |   0.000  |   q5     腕部俯仰
#   6 |    0.000 |    0°   |   0.080  |   q6     工具法兰 0.08 m
DH = np.array([
    [0.000,  np.pi / 2, 0.330],
    [0.335,  0.0,       0.000],
    [0.040, -np.pi / 2, 0.000],
    [0.000, -np.pi / 2, 0.335],
    [0.000,  np.pi / 2, 0.000],
    [0.000,  0.0,       0.080],
])
"""DH 参数表，形状 (6, 3)，列为 (a, alpha, d)。"""

N_JOINTS = 6

# 关节限位（弧度），按工业臂常见范围取
JOINT_LIMITS = np.array([
    [-2.9671,  2.9671],   # ±170°
    [-2.0944,  2.0944],   # ±120°
    [-2.6180,  2.6180],   # ±150°
    [-2.9671,  2.9671],   # ±170°
    [-2.0944,  2.0944],   # ±120°
    [-2.9671,  2.9671],   # ±170°
])
"""关节限位，形状 (6, 2)，单位弧度。"""

# 关节速度 / 加速度限幅（轨迹规划用）
VEL_LIMITS = np.array([2.5, 2.5, 2.5, 3.5, 3.5, 3.5])      # rad/s
ACC_LIMITS = np.array([8.0, 8.0, 8.0, 12.0, 12.0, 12.0])   # rad/s^2


# ---------------------------------------------------------------------------
# 基本变换
# ---------------------------------------------------------------------------
def dh_transform(a: float, alpha: float, d: float, theta: float) -> np.ndarray:
    """标准 DH 单连杆变换 A = RotZ(theta) @ TransZ(d) @ TransX(a) @ RotX(alpha)。"""
    ct, st = np.cos(theta), np.sin(theta)
    ca, sa = np.cos(alpha), np.sin(alpha)
    return np.array([
        [ct, -st * ca,  st * sa, a * ct],
        [st,  ct * ca, -ct * sa, a * st],
        [0.0, sa,       ca,      d],
        [0.0, 0.0,      0.0,     1.0],
    ])


def rot_x(angle: float) -> np.ndarray:
    """绕 x 轴的旋转矩阵。"""
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[1.0, 0.0, 0.0],
                     [0.0, c, -s],
                     [0.0, s, c]])


def rot_y(angle: float) -> np.ndarray:
    """绕 y 轴的旋转矩阵。"""
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, 0.0, s],
                     [0.0, 1.0, 0.0],
                     [-s, 0.0, c]])


def rot_z(angle: float) -> np.ndarray:
    """绕 z 轴的旋转矩阵。"""
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0.0],
                     [s, c, 0.0],
                     [0.0, 0.0, 1.0]])


def rpy_to_matrix(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """欧拉角（roll-pitch-yaw，外旋 Z-Y-X 顺序）转旋转矩阵。"""
    return rot_z(yaw) @ rot_y(pitch) @ rot_x(roll)


def rotation_vector(R: np.ndarray) -> np.ndarray:
    """旋转矩阵转旋转向量（轴 × 转角），转角在 (-pi, pi] 内。

    小角度时用一阶近似避免数值奇点。
    """
    cos_angle = np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0)
    angle = np.arccos(cos_angle)
    if angle < 1e-8:
        # 一阶近似：R ≈ I + [w]x
        return 0.5 * np.array([R[2, 1] - R[1, 2],
                               R[0, 2] - R[2, 0],
                               R[1, 0] - R[0, 1]])
    axis = np.array([R[2, 1] - R[1, 2],
                     R[0, 2] - R[2, 0],
                     R[1, 0] - R[0, 1]]) / (2.0 * np.sin(angle))
    return axis * angle


def matrix_from_rotation_vector(w: np.ndarray) -> np.ndarray:
    """旋转向量转旋转矩阵（罗德里格斯公式）。"""
    angle = float(np.linalg.norm(w))
    if angle < 1e-12:
        return np.eye(3)
    axis = w / angle
    kx, ky, kz = axis
    K = np.array([[0.0, -kz, ky],
                  [kz, 0.0, -kx],
                  [-ky, kx, 0.0]])
    return np.eye(3) + np.sin(angle) * K + (1.0 - np.cos(angle)) * (K @ K)


# ---------------------------------------------------------------------------
# 正运动学
# ---------------------------------------------------------------------------
def forward_kinematics_frames(q) -> list:
    """返回各连杆坐标系在基坐标系下的位姿 [T00, T01, ..., T06]。

    T0i 为 4x4 齐次变换矩阵，T00 为单位阵。
    """
    q = np.asarray(q, dtype=float).reshape(-1)
    if q.size != N_JOINTS:
        raise ValueError(f"需要 {N_JOINTS} 个关节角，得到 {q.size} 个")
    frames = [np.eye(4)]
    T = np.eye(4)
    for i in range(N_JOINTS):
        a, alpha, d = DH[i]
        T = T @ dh_transform(a, alpha, d, q[i])
        frames.append(T)
    return frames


def forward_kinematics(q) -> np.ndarray:
    """正运动学：关节角 q（6，弧度）→ 末端位姿 T06（4x4）。"""
    return forward_kinematics_frames(q)[-1]


def joint_origins(q) -> np.ndarray:
    """各关节坐标系原点在基坐标系下的位置，形状 (7, 3)，第 0 行是基座原点。"""
    return np.array([T[:3, 3] for T in forward_kinematics_frames(q)])


def clamp_to_limits(q) -> np.ndarray:
    """把关节角钳制到限位内。"""
    q = np.asarray(q, dtype=float).reshape(-1)
    return np.clip(q, JOINT_LIMITS[:, 0], JOINT_LIMITS[:, 1])


# ---------------------------------------------------------------------------
# 雅可比与奇异性
# ---------------------------------------------------------------------------
def geometric_jacobian(q) -> np.ndarray:
    """几何雅可比矩阵（6x6），上 3 行线速度、下 3 行角速度。

    第 i 列（旋转关节）：J_v = z_{i-1} × (p_ee - o_{i-1})，J_w = z_{i-1}，
    其中 z_{i-1}、o_{i-1} 取自第 i-1 个连杆坐标系。
    """
    frames = forward_kinematics_frames(q)
    p_ee = frames[-1][:3, 3]
    J = np.zeros((6, 6))
    for i in range(N_JOINTS):
        z = frames[i][:3, 2]      # 第 i 个关节的转轴（基坐标系下）
        o = frames[i][:3, 3]      # 该关节坐标系原点
        J[:3, i] = np.cross(z, p_ee - o)
        J[3:, i] = z
    return J


def manipulability(q) -> float:
    """可操作度 w = sqrt(det(J @ J.T))，衡量离奇异位形有多远。

    w = 0 对应奇异位形（雅可比降秩），w 越大离奇异越远。
    """
    J = geometric_jacobian(q)
    det = np.linalg.det(J @ J.T)
    return float(np.sqrt(max(det, 0.0)))


def is_singular(q, threshold: float = 1e-6) -> bool:
    """可操作度低于阈值即判为接近奇异。"""
    return manipulability(q) < threshold


# ---------------------------------------------------------------------------
# 逆运动学（阻尼最小二乘迭代）
# ---------------------------------------------------------------------------
def pose_error(p_target, R_target, p_current, R_current) -> np.ndarray:
    """位姿误差（6 维）：前 3 维位置误差，后 3 维姿态误差（旋转向量）。"""
    e_pos = np.asarray(p_target, dtype=float) - np.asarray(p_current, dtype=float)
    R_err = np.asarray(R_target, dtype=float) @ np.asarray(R_current, dtype=float).T
    e_ori = rotation_vector(R_err)
    return np.concatenate([e_pos, e_ori])


def inverse_kinematics(p_target, R_target, q_seed=None, max_iter: int = 200,
                       tol_pos: float = 1e-9, tol_ori: float = 1e-9,
                       damping: float = 0.05, max_step: float = 0.3) -> tuple:
    """数值逆运动学：阻尼最小二乘（DLS）迭代，阻尼自适应。

    阻尼按误差范数自适应（Levenberg-Marquardt 思想）：误差大时阻尼强、
    保证奇异附近的数值稳定；误差小时阻尼随之减小，收敛由线性变为
    近二次，才能真正达到 1e-9 量级的精度。

    参数：
        p_target: 目标位置 (3,)，单位米
        R_target: 目标姿态旋转矩阵 (3, 3)
        q_seed: 迭代初值，默认取零位（各关节中点即 0）
        max_iter: 最大迭代次数
        tol_pos / tol_ori: 位置 / 姿态收敛阈值
        damping: 阻尼系数 lambda，奇异附近保证数值稳定
        max_step: 单步关节增量上限（弧度），防震荡

    返回：
        (q, info)，q 为关节角 (6,)；info 含 success、iterations、
        position_error、orientation_error。
    """
    p_target = np.asarray(p_target, dtype=float).reshape(3)
    R_target = np.asarray(R_target, dtype=float).reshape(3, 3)
    q = np.zeros(N_JOINTS) if q_seed is None else clamp_to_limits(np.asarray(q_seed, dtype=float).reshape(-1).copy())

    info = {"success": False, "iterations": 0,
            "position_error": float("inf"), "orientation_error": float("inf")}
    for it in range(1, max_iter + 1):
        T = forward_kinematics(q)
        err = pose_error(p_target, R_target, T[:3, 3], T[:3, :3])
        e_pos = float(np.linalg.norm(err[:3]))
        e_ori = float(np.linalg.norm(err[3:]))
        info["iterations"] = it
        info["position_error"] = e_pos
        info["orientation_error"] = e_ori
        if e_pos < tol_pos and e_ori < tol_ori:
            info["success"] = True
            break
        J = geometric_jacobian(q)
        # 自适应阻尼（Levenberg-Marquardt 思想）：误差大时阻尼强、保证稳定；
        # 误差小时阻尼随之减小，收敛由线性变为近二次，才能真正达到 1e-9。
        lam = damping * min(1.0, float(np.linalg.norm(err)))
        A = J @ J.T + (lam * lam) * np.eye(6)
        dq = J.T @ np.linalg.solve(A, err)
        # 限幅单步增量，避免大步震荡
        step = float(np.max(np.abs(dq)))
        if step > max_step:
            dq = dq * (max_step / step)
        q = clamp_to_limits(q + dq)
    else:
        T = forward_kinematics(q)
        err = pose_error(p_target, R_target, T[:3, 3], T[:3, :3])
        info["position_error"] = float(np.linalg.norm(err[:3]))
        info["orientation_error"] = float(np.linalg.norm(err[3:]))
    return q, info
