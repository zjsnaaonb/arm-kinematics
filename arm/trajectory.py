"""轨迹规划：关节空间多项式插值、笛卡尔直线插值、时间缩放检查。

约定：
- 四元数用 (x, y, z, w) 顺序，w 为标量部分。
- 关节轨迹用分段多项式表示，时间参数 τ = t / T 归一化到 [0, 1]，
  求导时再用链式法则除以 T（速度）与 T²（加速度）。
- 笛卡尔直线：位置线性插值 + 姿态四元数 slerp，时间律用五次多项式
  （起止速度、加速度均为零），关节角由逐点逆解得到。
"""

from __future__ import annotations

import numpy as np

from .kinematics import (
    N_JOINTS,
    VEL_LIMITS,
    ACC_LIMITS,
    forward_kinematics,
    inverse_kinematics,
)


# ---------------------------------------------------------------------------
# 四元数（x, y, z, w）
# ---------------------------------------------------------------------------
def quat_normalize(q) -> np.ndarray:
    """归一化四元数。"""
    q = np.asarray(q, dtype=float).reshape(4)
    return q / np.linalg.norm(q)


def quat_from_matrix(R) -> np.ndarray:
    """旋转矩阵转四元数（Shepperd 方法，数值稳定分支）。"""
    R = np.asarray(R, dtype=float).reshape(3, 3)
    tr = np.trace(R)
    if tr > 0.0:
        s = np.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    return quat_normalize(np.array([x, y, z, w]))


def matrix_from_quat(q) -> np.ndarray:
    """四元数转旋转矩阵。"""
    x, y, z, w = quat_normalize(q)
    return np.array([
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
        [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
        [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
    ])


def quat_slerp(q0, q1, s: float) -> np.ndarray:
    """球面线性插值，s ∈ [0, 1]；自动取最短路径。"""
    q0 = quat_normalize(q0)
    q1 = quat_normalize(q1)
    dot = float(np.dot(q0, q1))
    if dot < 0.0:            # 取最短弧
        q1 = -q1
        dot = -dot
    dot = min(dot, 1.0)
    if dot > 0.9995:         # 夹角极小，退化为线性插值
        return quat_normalize(q0 + s * (q1 - q0))
    theta = np.arccos(dot)
    sin_theta = np.sin(theta)
    a = np.sin((1.0 - s) * theta) / sin_theta
    b = np.sin(s * theta) / sin_theta
    return quat_normalize(a * q0 + b * q1)


# ---------------------------------------------------------------------------
# 关节空间多项式插值
# ---------------------------------------------------------------------------
def _poly_coeffs(q0, q1, kind: str) -> np.ndarray:
    """单段多项式系数（τ 空间，按 τ 的升幂排列），形状 (6, n+1)。

    三次：q(τ) = q0 + 3Δq·τ² − 2Δq·τ³，起止速度为零。
    五次：q(τ) = q0 + 10Δq·τ³ − 15Δq·τ⁴ + 6Δq·τ⁵，起止速度、加速度为零。
    """
    q0 = np.asarray(q0, dtype=float).reshape(-1)
    q1 = np.asarray(q1, dtype=float).reshape(-1)
    dq = q1 - q0
    if kind == "cubic":
        coeffs = np.zeros((N_JOINTS, 4))
        coeffs[:, 0] = q0
        coeffs[:, 2] = 3.0 * dq
        coeffs[:, 3] = -2.0 * dq
        return coeffs
    if kind == "quintic":
        coeffs = np.zeros((N_JOINTS, 6))
        coeffs[:, 0] = q0
        coeffs[:, 3] = 10.0 * dq
        coeffs[:, 4] = -15.0 * dq
        coeffs[:, 5] = 6.0 * dq
        return coeffs
    raise ValueError(f"未知插值类型 {kind!r}，可用 'cubic' 或 'quintic'")


def _poly_eval(coeffs, tau):
    """在归一化时间 τ 处求多项式的值、一阶、二阶导（τ 空间）。"""
    tau = float(np.clip(tau, 0.0, 1.0))
    n = coeffs.shape[1] - 1
    pos = np.zeros(N_JOINTS)
    vel = np.zeros(N_JOINTS)
    acc = np.zeros(N_JOINTS)
    for k in range(n + 1):
        pos += coeffs[:, k] * tau ** k
        if k >= 1:
            vel += k * coeffs[:, k] * tau ** (k - 1)
        if k >= 2:
            acc += k * (k - 1) * coeffs[:, k] * tau ** (k - 2)
    return pos, vel, acc


def _peak_factors(kind: str):
    """峰值因子：max|速度| = f_v · |Δq| / T，max|加速度| = f_a · |Δq| / T²。

    三次：速度峰在 τ=1/2 处为 1.5，加速度峰在端点为 6。
    五次：速度峰在 τ=1/2 处为 1.875，加速度峰在 τ=(5±√5)/10 处为 10/√3。
    """
    if kind == "cubic":
        return 1.5, 6.0
    return 1.875, 10.0 / np.sqrt(3.0)


class JointTrajectory:
    """关节空间多段多项式轨迹（每段起止速度为零）。

    用法：JointTrajectory([(q0, q1, T1), (q1, q2, T2)], kind="quintic")，
    或 JointTrajectory.single(q0, q1, T, kind) 生成单段轨迹。
    """

    def __init__(self, segments, kind: str = "quintic"):
        """segments 为 [(q_start, q_end, duration), ...] 的列表。"""
        if kind not in ("cubic", "quintic"):
            raise ValueError(f"未知插值类型 {kind!r}")
        self.kind = kind
        self.segments = []
        self._cum_time = [0.0]
        for q0, q1, T in segments:
            if T <= 0:
                raise ValueError("段时间必须为正")
            self.segments.append((_poly_coeffs(q0, q1, kind), float(T)))
            self._cum_time.append(self._cum_time[-1] + float(T))
        self._cum_time = np.array(self._cum_time)

    @classmethod
    def single(cls, q0, q1, duration: float, kind: str = "quintic"):
        """单段轨迹 q0 → q1，时长 duration。"""
        return cls([(q0, q1, duration)], kind=kind)

    @property
    def duration(self) -> float:
        """总时长（秒）。"""
        return float(self._cum_time[-1])

    def sample(self, t: float):
        """在时刻 t 采样，返回 (q, qd, qdd)，t 超出范围时钳制到端点。"""
        t = float(np.clip(t, 0.0, self.duration))
        idx = int(np.searchsorted(self._cum_time, t, side="right") - 1)
        idx = min(idx, len(self.segments) - 1)
        coeffs, T = self.segments[idx]
        tau = (t - self._cum_time[idx]) / T
        pos, vel, acc = _poly_eval(coeffs, tau)
        return pos, vel / T, acc / (T * T)

    def max_velocity(self) -> np.ndarray:
        """各关节速度峰值（6，），由解析峰值因子算出。"""
        f_v, _ = _peak_factors(self.kind)
        peak = np.zeros(N_JOINTS)
        for coeffs, T in self.segments:
            # Δq 由系数还原：三次系数 [0,0,3Δq,-2Δq]；五次 [0,0,0,10Δq,-15Δq,6Δq]
            if self.kind == "cubic":
                dq = coeffs[:, 2] / 3.0
            else:
                dq = coeffs[:, 3] / 10.0
            peak = np.maximum(peak, f_v * np.abs(dq) / T)
        return peak

    def max_acceleration(self) -> np.ndarray:
        """各关节加速度峰值（6，），由解析峰值因子算出。"""
        _, f_a = _peak_factors(self.kind)
        peak = np.zeros(N_JOINTS)
        for coeffs, T in self.segments:
            if self.kind == "cubic":
                dq = coeffs[:, 2] / 3.0
            else:
                dq = coeffs[:, 3] / 10.0
            peak = np.maximum(peak, f_a * np.abs(dq) / (T * T))
        return peak

    def time_scale(self, v_max=None, a_max=None) -> float:
        """满足速度 / 加速度限幅所需的时间缩放因子 s ≥ 1。

        把每段时间乘以 s 后，速度变为 1/s，加速度变为 1/s²。
        s = max(1, max(v_peak/v_max), sqrt(max(a_peak/a_max)))。
        """
        v_max = np.asarray(VEL_LIMITS if v_max is None else v_max, dtype=float)
        a_max = np.asarray(ACC_LIMITS if a_max is None else a_max, dtype=float)
        s = 1.0
        s = max(s, float(np.max(self.max_velocity() / v_max)))
        s = max(s, float(np.sqrt(np.max(self.max_acceleration() / a_max))))
        return s

    def scaled(self, scale: float):
        """返回时间拉伸后的新轨迹（每段时间 × scale，路径形状不变）。"""
        if scale <= 0:
            raise ValueError("缩放因子必须为正")
        segments = []
        for coeffs, T in self.segments:
            if self.kind == "cubic":
                dq = coeffs[:, 2] / 3.0
            else:
                dq = coeffs[:, 3] / 10.0
            q0 = coeffs[:, 0]
            segments.append((q0, q0 + dq, T * scale))
        return JointTrajectory(segments, kind=self.kind)

    def check_limits(self, v_max=None, a_max=None) -> dict:
        """检查速度 / 加速度是否超限，返回超限比例与结论。"""
        v_max = np.asarray(VEL_LIMITS if v_max is None else v_max, dtype=float)
        a_max = np.asarray(ACC_LIMITS if a_max is None else a_max, dtype=float)
        v_ratio = self.max_velocity() / v_max
        a_ratio = self.max_acceleration() / a_max
        return {
            "velocity_ok": bool(np.all(v_ratio <= 1.0)),
            "acceleration_ok": bool(np.all(a_ratio <= 1.0)),
            "max_velocity_ratio": float(np.max(v_ratio)),
            "max_acceleration_ratio": float(np.max(a_ratio)),
        }


# ---------------------------------------------------------------------------
# 笛卡尔空间直线插值（采样型轨迹）
# ---------------------------------------------------------------------------
def _quintic_timing(tau: float) -> float:
    """五次时间律 s(τ) = 10τ³ − 15τ⁴ + 6τ⁵，起止速度、加速度为零。"""
    tau = float(np.clip(tau, 0.0, 1.0))
    return tau * tau * tau * (10.0 + tau * (-15.0 + 6.0 * tau))


class SampledTrajectory:
    """密集采样得到的关节轨迹（笛卡尔插值经逐点逆解产生）。

    sample(t) 用线性插值；速度、加速度用中心差分估计。
    """

    def __init__(self, times, joints):
        self.times = np.asarray(times, dtype=float)
        self.joints = np.asarray(joints, dtype=float)
        if self.times.ndim != 1 or self.joints.ndim != 2:
            raise ValueError("times 须为一维，joints 须为二维")
        if len(self.times) != len(self.joints):
            raise ValueError("时间与关节采样数不一致")

    @property
    def duration(self) -> float:
        """总时长（秒）。"""
        return float(self.times[-1] - self.times[0])

    def sample(self, t: float):
        """线性插值采样，返回 (q, qd, qdd)；qd、qdd 由相邻采样差分估计。"""
        t = float(np.clip(t, self.times[0], self.times[-1]))
        q = np.array([np.interp(t, self.times, self.joints[:, j])
                      for j in range(N_JOINTS)])
        dt = float(np.median(np.diff(self.times)))
        i = int(np.searchsorted(self.times, t, side="right") - 1)
        i = min(max(i, 1), len(self.times) - 2)
        qd = (self.joints[i + 1] - self.joints[i - 1]) / (self.times[i + 1] - self.times[i - 1])
        qdd = (self.joints[i + 1] - 2.0 * self.joints[i] + self.joints[i - 1]) / (dt * dt)
        return q, qd, qdd

    def max_velocity(self) -> np.ndarray:
        """各关节速度峰值（中心差分估计）。"""
        dt = np.diff(self.times)[:, None]
        vel = np.abs(np.diff(self.joints, axis=0) / dt)
        return np.max(vel, axis=0)

    def max_acceleration(self) -> np.ndarray:
        """各关节加速度峰值（中心差分估计）。"""
        dt = float(np.median(np.diff(self.times)))
        acc = np.abs(np.diff(self.joints, n=2, axis=0)) / (dt * dt)
        return np.max(acc, axis=0)

    def check_limits(self, v_max=None, a_max=None) -> dict:
        """检查速度 / 加速度是否超限。"""
        v_max = np.asarray(VEL_LIMITS if v_max is None else v_max, dtype=float)
        a_max = np.asarray(ACC_LIMITS if a_max is None else a_max, dtype=float)
        v_ratio = self.max_velocity() / v_max
        a_ratio = self.max_acceleration() / a_max
        return {
            "velocity_ok": bool(np.all(v_ratio <= 1.0)),
            "acceleration_ok": bool(np.all(a_ratio <= 1.0)),
            "max_velocity_ratio": float(np.max(v_ratio)),
            "max_acceleration_ratio": float(np.max(a_ratio)),
        }


def cartesian_line(p0, R0, p1, R1, duration: float, q_seed,
                   n_samples: int = 101) -> SampledTrajectory:
    """笛卡尔空间直线：位置线性插值 + 姿态四元数 slerp。

    时间律为五次多项式（起止速度、加速度为零）。每个采样点用 DLS 逆解
    求关节角，初值取上一个采样点的解，保证解的连续性。

    参数：
        p0, R0: 起点位置 (3,) 与姿态 (3, 3)
        p1, R1: 终点位置 (3,) 与姿态 (3, 3)
        duration: 总时长（秒）
        q_seed: 第一个采样点的逆解初值
        n_samples: 采样点数

    返回：SampledTrajectory。若任一采样点逆解失败则抛 RuntimeError。
    """
    p0 = np.asarray(p0, dtype=float).reshape(3)
    p1 = np.asarray(p1, dtype=float).reshape(3)
    R0 = np.asarray(R0, dtype=float).reshape(3, 3)
    R1 = np.asarray(R1, dtype=float).reshape(3, 3)
    q0 = quat_from_matrix(R0)
    q1 = quat_from_matrix(R1)
    times = np.linspace(0.0, duration, n_samples)
    joints = np.zeros((n_samples, N_JOINTS))
    q_prev = np.asarray(q_seed, dtype=float).reshape(-1)
    for k, t in enumerate(times):
        s = _quintic_timing(t / duration)
        p = p0 + s * (p1 - p0)
        R = matrix_from_quat(quat_slerp(q0, q1, s))
        q_sol, info = inverse_kinematics(p, R, q_seed=q_prev)
        if not info["success"]:
            raise RuntimeError(
                f"笛卡尔插值第 {k} 个采样点（t={t:.3f}s）逆解失败："
                f"位置误差 {info['position_error']:.2e} m，"
                f"姿态误差 {info['orientation_error']:.2e} rad")
        joints[k] = q_sol
        q_prev = q_sol
    return SampledTrajectory(times, joints)


def forward_kinematics_path(traj, times) -> np.ndarray:
    """沿轨迹采样末端位置，返回 (len(times), 3) 的位置数组。"""
    pts = []
    for t in times:
        q, _, _ = traj.sample(t)
        pts.append(forward_kinematics(q)[:3, 3])
    return np.array(pts)
