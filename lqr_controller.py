"""
LQR 稳定控制器

1. 在顶部平衡点 x_eq = [π, 0, 0, 0] 处数值线性化
2. 求解连续代数 Riccati 方程 (CARE)
3. 得到反馈增益 K ，控制律: τ = -K·δx
"""

import numpy as np
import control
from acrobot_params import AcrobotParams
from acrobot_dynamics import (
    mass_matrix, coriolis_matrix, gravity_vector,
    damping_torque, wrap_angle
)


def linearize_acrobot(p, x_eq=None, eps=1e-6):
    """
    在平衡点处数值线性化，将非线性搞成线性的

    Parameters:
    p : AcrobotParams系统参数
    x_eq : np.ndarray, optional线性化点 ，默认 [π, 0, 0, 0]（顶部平衡）
    eps : 有限差分步长

    Returns:
    A : np.ndarray (4 × 4)
        状态矩阵
    B : np.ndarray (4 × 1)
        输入矩阵
    """
    if x_eq is None:
        x_eq = np.array([np.pi, 0.0, 0.0, 0.0])

    def f(x, u):
        """状态导数"""
        q, dq = x[:2], x[2:]
        M = mass_matrix(q, p)
        C = coriolis_matrix(q, dq, p)
        G = gravity_vector(q, p)
        D = damping_torque(dq, p)
        ddq = np.linalg.solve(M, np.array([0.0, u]) - C @ dq - G - D)
        return np.concatenate([dq, ddq])

    # 数值 Jacobian: A = ∂f/∂x
    A = np.zeros((4, 4))
    for i in range(4):
        xp, xm = x_eq.copy(), x_eq.copy()
        xp[i] += eps
        xm[i] -= eps
        A[:, i] = (f(xp, 0.0) - f(xm, 0.0)) / (2 * eps)

    # 数值 Jacobian: B = ∂f/∂u
    B = np.zeros((4, 1))
    B[:, 0] = (f(x_eq, eps) - f(x_eq, -eps)) / (2 * eps)

    return A, B


def check_controllability(A, B):
    """
    验证系统可控性
    可控性矩阵: C = [B, AB, A²B, A³B]
    系统可控当且仅当 rank(C) = n
    """
    n = A.shape[0]
    C_ctrl = B.copy()
    Ak_B = B.copy()
    for _ in range(n - 1):
        Ak_B = A @ Ak_B
        C_ctrl = np.hstack([C_ctrl, Ak_B])
    rank = np.linalg.matrix_rank(C_ctrl)
    return rank, rank == n


def design_lqr(A, B, Q, R):
    K, S, eigs = control.lqr(A, B, Q, R)
    return K, S


def lqr_controller(t, state, p, K):
    """
    LQR 稳定控制器: τ = -K·δx

    Parameters
    ----------
    t : float
    state : np.ndarray [θ₁, θ₂, θ̇₁, θ̇₂]
    p : AcrobotParams
    K : np.ndarray (1×4)

    Returns
    -------
    float : 控制力矩
    """
    x_eq = np.array([np.pi, 0.0, 0.0, 0.0])
    dx = state.copy() - x_eq
    dx[0] = wrap_angle(dx[0])
    dx[1] = wrap_angle(dx[1])
    tau = float(np.squeeze(-K @ dx))
    return np.clip(tau, -p.tau_max, p.tau_max)


# ==================== 验证 ====================
if __name__ == "__main__":
    p = AcrobotParams()

    # 线性化
    A, B = linearize_acrobot(p)
    print("A =")
    print(np.array2string(A, precision=3, suppress_small=True))
    print("\nB =")
    print(np.array2string(B, precision=3, suppress_small=True))

    # 可控性验证
    rank, is_ctrl = check_controllability(A, B)
    print(f"\n可控性矩阵秩: {rank}  (应为 4)")
    print(f"系统可控: {is_ctrl} ✓" if is_ctrl else f"系统不可控! ✗")

    # LQR 设计
    Q = np.diag([10.0, 10.0, 1.0, 1.0])
    R = np.array([[1.0]])
    K, S = design_lqr(A, B, Q, R)

    cl_eigs = np.linalg.eigvals(A - B @ K)
    print(f"\nLQR 增益 K = {K.round(2)}")
    print(f"闭环极点: {cl_eigs.round(3)}")
    print(f"全部稳定: {all(cl_eigs.real < 0)} ✓")
