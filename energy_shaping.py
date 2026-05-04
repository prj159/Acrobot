"""
能量成型控制器 (Energy Shaping / Swing-up)
  Ė = τ · θ̇₂
  τ = -k_E · (E - E_d) · θ̇₂
  则 Ė = -k_E · (E - E_d) · θ̇₂² ≤ 0

  当 E < E_d 时注入能量，E > E_d 时耗散，最终 E → E_d。
"""

import numpy as np
from acrobot_dynamics import total_energy, desired_energy, wrap_angle


def energy_shaping_controller(t, state, p, k_e=8.0):
    """
    Parameters:
    t : float
    state : np.ndarray [θ₁, θ₂, θ̇₁, θ̇₂]
    p : AcrobotParams
    k_e : float  泵能增益

    Returns:
    控制力矩 τ
    """
    E = total_energy(state, p)
    E_d = desired_energy(p)
    E_tilde = E - E_d
    dq2 = state[3]

    # 核心泵能项
    # 能量不够时，就顺着第二关节运动方向加力；能量太多时，就反着加力。
    tau = -k_e * E_tilde * dq2

    # 仅在能量非常接近目标且 θ₁ 接近顶部时才加入轻量 θ₂ PD 辅助对齐
    q1_err = abs(wrap_angle(state[0] - np.pi))
    if abs(E_tilde) < 0.1 * E_d and q1_err < 0.5:
        q2_w = wrap_angle(state[1])
        tau += -3.0 * q2_w - 1.5 * dq2

    return float(np.clip(tau, -p.tau_max, p.tau_max))


if __name__ == "__main__":
    from acrobot_params import AcrobotParams
    p = AcrobotParams()

    state_bottom = np.array([0.1, 0.0, 0.0, 0.5])
    tau = energy_shaping_controller(0, state_bottom, p, k_e=8.0)
    E = total_energy(state_bottom, p)
    E_d = desired_energy(p)
    print(f"底部测试: E={E:.2f}, E_d={E_d:.2f}, τ={tau:.2f} N·m")

    state_top = np.array([np.pi + 0.1, 0.05, 0.1, 0.1])
    tau2 = energy_shaping_controller(0, state_top, p, k_e=8.0)
    E2 = total_energy(state_top, p)
    print(f"顶部测试: E={E2:.2f}, E_d={E_d:.2f}, τ={tau2:.2f} N·m")
