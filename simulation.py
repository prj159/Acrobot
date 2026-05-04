"""
仿真引擎

使用 scipy.integrate.solve_ivp (RK45) 进行数值积分
"""

import numpy as np
from acrobot_dynamics import (
    mass_matrix, coriolis_matrix, gravity_vector,
    damping_torque, total_energy
)


def _dynamics_with_tau(state, tau, p):
    q, dq = state[:2], state[2:]

    M = mass_matrix(q, p)
    C = coriolis_matrix(q, dq, p)
    G = gravity_vector(q, p)
    D = damping_torque(dq, p)

    ddq = np.linalg.solve(
        M,
        np.array([0.0, tau]) - C @ dq - G - D
    )

    return np.concatenate([dq, ddq])


def simulate_acrobot(p, controller, x0, t_span, dt=0.005):
    """
    固定步长 RK4 仿真。
    对切换控制器更稳定，因为每个采样时刻只调用一次 controller。
    """
    t_arr = np.arange(t_span[0], t_span[1] + 1e-12, dt)

    x_arr = np.zeros((len(t_arr), 4))
    u_arr = np.zeros(len(t_arr))
    e_arr = np.zeros(len(t_arr))

    x_arr[0] = x0

    for i in range(len(t_arr) - 1):
        t = t_arr[i]
        x = x_arr[i]

        tau = np.clip(controller(t, x), -p.tau_max, p.tau_max)
        u_arr[i] = tau
        e_arr[i] = total_energy(x, p)

        k1 = _dynamics_with_tau(x, tau, p)
        k2 = _dynamics_with_tau(x + 0.5 * dt * k1, tau, p)
        k3 = _dynamics_with_tau(x + 0.5 * dt * k2, tau, p)
        k4 = _dynamics_with_tau(x + dt * k3, tau, p)

        x_arr[i + 1] = x + dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6.0

    u_arr[-1] = np.clip(controller(t_arr[-1], x_arr[-1]), -p.tau_max, p.tau_max)
    e_arr[-1] = total_energy(x_arr[-1], p)

    return t_arr, x_arr, u_arr, e_arr
