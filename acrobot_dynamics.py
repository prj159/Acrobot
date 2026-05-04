"""
Acrobot 动力学方程
M(q)·q̈ + C(q,q̇)·q̇ + G(q) = Bᵤ·τ
"""

import numpy as np
from acrobot_params import AcrobotParams

def mass_matrix(q, p):
    """
    M = [[h1, h2],
         [h2, h3]]
    """
    c2 = np.cos(q[1])
    h1 = p.m1 * p.lc1**2 + p.m2 * (p.l1**2 + p.lc2**2 + 2 * p.l1 * p.lc2 * c2) + p.I1 + p.I2
    h2 = p.m2 * (p.lc2**2 + p.l1 * p.lc2 * c2) + p.I2
    h3 = p.m2 * p.lc2**2 + p.I2
    return np.array([[h1, h2],
                     [h2, h3]])


def coriolis_matrix(q, dq, p):
    """
    科氏力/离心力矩阵 C(q, q̇)
    """
    h = p.m2 * p.l1 * p.lc2 * np.sin(q[1])
    return np.array([[-h * dq[1], -h * (dq[0] + dq[1])],
                     [h * dq[0],   0.0]])


def gravity_vector(q, p):
    """
    重力向量 G(q) = ∂V/∂q
    """
    q1, q2 = q
    g1 = (p.m1 * p.lc1 + p.m2 * p.l1) * p.g * np.sin(q1) + p.m2 * p.lc2 * p.g * np.sin(q1 + q2)
    g2 = p.m2 * p.lc2 * p.g * np.sin(q1 + q2)
    return np.array([g1, g2])


def damping_torque(dq, p):
    """
    关节阻尼力矩
    """
    return np.array([p.b1 * dq[0], p.b2 * dq[1]])


def potential_energy(q, p):
    """
    势能 V(q)
    """
    return -(p.m1 * p.lc1) * p.g * np.cos(q[0]) - p.m2 * p.g * (p.l1 * np.cos(q[0]) + p.lc2 * np.cos(q[0] + q[1]))


def total_energy(state, p):
    """
    总能量 E = T + V
    state = [θ₁, θ₂, θ̇₁, θ̇₂]
    """
    q, dq = state[:2], state[2:]
    M = mass_matrix(q, p)
    T = 0.5 * dq @ M @ dq
    V = potential_energy(q, p)
    return T + V


def desired_energy(p):
    """
    目标能量：双摆完全竖直向上 (q1=π, q2=0, dq=0)
    E_d = (m1·lc1 + m2·(l1 + lc2))·g
    """
    return (p.m1 * p.lc1 + p.m2 * (p.l1 + p.lc2)) * p.g


def forward_dynamics(state, tau, p):
    """
    正向动力学：给定状态和力矩，计算角加速度
    返回 dstate/dt = [dq, ddq]
    """
    q, dq = state[:2], state[2:]
    M = mass_matrix(q, p)
    C = coriolis_matrix(q, dq, p)
    G = gravity_vector(q, p)
    D = damping_torque(dq, p)
    tau_vec = np.array([0.0, tau])  # 仅关节2有驱动
    ddq = np.linalg.solve(M, tau_vec - C @ dq - G - D)
    return np.concatenate([dq, ddq])


def wrap_angle(theta):
    """角度归一化到 [-π, π]"""
    return (theta + np.pi) % (2 * np.pi) - np.pi


# ==================== 验证 ====================
if __name__ == "__main__":
    p = AcrobotParams()

    # 底部平衡点验证
    G_bottom = gravity_vector([0, 0], p)
    print(f"底部平衡点 G([0,0]) = {G_bottom}  (应为 [0, 0])")

    # 质量矩阵正定性
    M_test = mass_matrix([0, 0], p)
    eigvals = np.linalg.eigvalsh(M_test)
    print(f"质量矩阵特征值: {eigvals.round(4)}  (应全为正)")

    # 能量计算
    E_d = desired_energy(p)
    E_bottom = potential_energy([0, 0], p)
    print(f"\n目标能量 E_d = {E_d:.2f} J")
    print(f"底部能量 E_bottom = {E_bottom:.2f} J")
    print(f"需泵入能量差: ΔE = {E_d - E_bottom:.2f} J")
