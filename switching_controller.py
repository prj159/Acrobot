"""
控制器切换逻辑

改进的切换准则：
  1. Lyapunov 值: V(δx) < p_enter
  2. 角度接近: |θ₁ - π| < θ_threshold  且  |θ₂| < θ_threshold
  3. 角速度较小: |dθ₁| < ω_threshold  且  |dθ₂| < ω_threshold

三个条件必须同时满足才切换，防止高速飞过顶部时被误切换。
含滞回和冷却时间防抖。
"""

import numpy as np
from acrobot_dynamics import wrap_angle, total_energy, desired_energy
from energy_shaping import energy_shaping_controller
from lqr_controller import lqr_controller


class SwitchingController:
    """
    能量成型 + LQR 切换控制器

    Parameters
    ----------
    p : AcrobotParams
    K : np.ndarray         LQR 反馈增益
    S : np.ndarray         Riccati 解 (Lyapunov 矩阵)
    k_e : float            能量泵送增益
    rho_enter : float      切换到 LQR 的 Lyapunov 阈值
    rho_exit : float       回退到 ES 的 Lyapunov 阈值
    angle_thresh : float   角度切换门槛 (rad)
    omega_thresh : float   角速度切换门槛 (rad/s)
    """

    def __init__(self, p, K, S, k_e=20.0,
             rho_enter=200.0, rho_exit=800.0,
             angle_thresh=0.6, omega_thresh=3.0):
        self.p = p
        self.K = K
        self.S = S
        self.k_e = k_e
        self.rho_enter = rho_enter
        self.rho_exit = rho_exit
        self.angle_thresh = angle_thresh
        self.omega_thresh = omega_thresh
        self.x_eq = np.array([np.pi, 0.0, 0.0, 0.0])

        # 状态记录
        self.mode = "swing_up"
        self.switch_time = None
        self.switch_count = 0
        self.last_switch = -3.0
        self.cooldown = 2.0       # 冷却时间，防止抖动
        self.mode_history = []

    def lyapunov_value(self, state):
        """计算 Lyapunov 函数值: V(δx) = δxᵀ S δx"""
        dx = state.copy() - self.x_eq
        dx[0] = wrap_angle(dx[0])
        dx[1] = wrap_angle(dx[1])
        return float(dx @ self.S @ dx)

    def is_near_upright(self, state):
        """
        判断是否真正接近顶部平衡点
        同时检查角度和角速度，防止高速飞过时误判
        """
        q1_err = abs(wrap_angle(state[0] - np.pi))
        q2_err = abs(wrap_angle(state[1]))
        dq1 = abs(state[2])
        dq2 = abs(state[3])

        angle_ok = (q1_err < self.angle_thresh and
                    q2_err < self.angle_thresh)
        velocity_ok = (dq1 < self.omega_thresh and
                       dq2 < self.omega_thresh)

        return angle_ok and velocity_ok

    def __call__(self, t, state):
        """根据当前状态选择控制器"""
        V = self.lyapunov_value(state)

        # ---- 切换到 LQR ----
        if (self.mode == "swing_up"
                and V < self.rho_enter
                and self.is_near_upright(state)
                and (t - self.last_switch) > self.cooldown):
            self.mode = "balance"
            self.switch_count += 1
            self.last_switch = t
            if self.switch_time is None:
                self.switch_time = t
            self.mode_history.append((t, "balance"))

        # ---- 回退到 Swing-up ----
        elif (self.mode == "balance"
              and V > self.rho_exit
              and (t - self.last_switch) > self.cooldown):
            self.mode = "swing_up"
            self.switch_count += 1
            self.last_switch = t
            self.mode_history.append((t, "swing_up"))

        # ---- 选择控制器 ----
        if self.mode == "balance":
            return lqr_controller(t, state, self.p, self.K)
        else:
            return energy_shaping_controller(t, state, self.p, self.k_e)

    def get_summary(self):
        return {
            "switch_time": self.switch_time,
            "switch_count": self.switch_count,
            "final_mode": self.mode,
            "mode_history": self.mode_history,
        }


if __name__ == "__main__":
    from acrobot_params import AcrobotParams
    from lqr_controller import linearize_acrobot, design_lqr

    p = AcrobotParams()
    A, B = linearize_acrobot(p)
    Q = np.diag([10.0, 10.0, 1.0, 1.0])
    R = np.array([[1.0]])
    K, S = design_lqr(A, B, Q, R)

    ctrl = SwitchingController(p, K, S, k_e=5.0)
    print(f"初始模式: {ctrl.mode}")
    print(f"ρ_enter = {ctrl.rho_enter}, ρ_exit = {ctrl.rho_exit}")
    print(f"角度门槛 = {np.degrees(ctrl.angle_thresh):.1f}°")
    print(f"角速度门槛 = {ctrl.omega_thresh:.1f} rad/s")

    # 测试：高速飞过顶部 → 应该 NOT 切换
    state_fast = np.array([np.pi + 0.05, 0.02, 5.0, 2.0])
    tau1 = ctrl(5.0, state_fast)
    print(f"\n高速飞过: V={ctrl.lyapunov_value(state_fast):.1f}, "
          f"near_upright={ctrl.is_near_upright(state_fast)}, "
          f"mode={ctrl.mode}")

    # 测试：真正接近顶部 → 应该切换
    state_slow = np.array([np.pi + 0.05, 0.02, 0.3, 0.2])
    tau2 = ctrl(5.0, state_slow)
    print(f"缓慢接近: V={ctrl.lyapunov_value(state_slow):.1f}, "
          f"near_upright={ctrl.is_near_upright(state_slow)}, "
          f"mode={ctrl.mode}")
