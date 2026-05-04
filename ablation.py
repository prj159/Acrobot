"""
消融实验 (Ablation Study)

实验 A: 改变 LQR 权重 R → 观察稳定性与力矩峰值
实验 B: 改变能量泵送增益 k_E → 观察泵能速度与过冲
"""

import numpy as np
import matplotlib.pyplot as plt
from acrobot_params import AcrobotParams
from acrobot_dynamics import wrap_angle, desired_energy
from lqr_controller import linearize_acrobot, design_lqr
from switching_controller import SwitchingController
from simulation import simulate_acrobot


def ablation_R(p, A, B, Q, x0, R_values=None, t_span=(0, 20)):
    """
    消融实验 A: 改变 LQR 的 R 值

    R 越大 → 对力矩惩罚越大 → 控制越保守
    """
    if R_values is None:
        R_values = [0.001, 0.5, 10.0, 100.0, 900.0]

    E_d = desired_energy(p)
    colors = ['tab:blue', 'tab:orange', 'tab:green', 'tab:red']
    results = {}

    print("=" * 50)
    print("消融实验 A: 改变 LQR 权重 R")
    print("=" * 50)

    for R_val in R_values:
        K_abl, S_abl = design_lqr(A, B, Q, np.array([[R_val]]))
        ctrl_abl = SwitchingController(
                    p, K_abl, S_abl,
                    k_e=20.0,
                    rho_enter=200.0,
                    rho_exit=800.0,
                    angle_thresh=0.6,
                    omega_thresh=3.0
                )
        t_a, x_a, u_a, e_a = simulate_acrobot(
                                p, ctrl_abl, x0, t_span, dt=0.005
                            )
        fe = np.degrees(abs(wrap_angle(x_a[-1, 0] - np.pi)))
        results[R_val] = {
            't': t_a, 'x': x_a, 'u': u_a, 'e': e_a,
            'ctrl': ctrl_abl, 'final_error': fe
        }
        st = f"{ctrl_abl.switch_time:.2f}s" if ctrl_abl.switch_time else "N/A"
        print(f"  R={R_val:>5}: switch@{st}, "
              f"switches={ctrl_abl.switch_count}, err={fe:.1f}°, "
              f"|τ|_max={np.max(np.abs(u_a)):.1f} N·m")

    # 绘图
    fig, axes = plt.subplots(3, 1, figsize=(12, 12), sharex=True)
    fig.suptitle('Ablation A: Effect of LQR Weight R',
                 fontsize=16, fontweight='bold')

    for i, Rv in enumerate(R_values):
        r = results[Rv]
        c = colors[i % len(colors)]
        axes[0].plot(r['t'], np.degrees(r['x'][:, 0]),
                     color=c, lw=1.5, label=f'R={Rv}')
        axes[1].plot(r['t'], r['u'],
                     color=c, lw=1.0, label=f'R={Rv}', alpha=0.8)
        axes[2].plot(r['t'], r['e'],
                     color=c, lw=1.5, label=f'R={Rv}')

    axes[0].axhline(180, color='k', ls='--', alpha=0.3)
    axes[0].set_ylabel(r'$\theta_1$ (deg)')
    axes[0].legend()
    axes[0].set_title(r'$\theta_1$')

    axes[1].axhline(p.tau_max, color='r', ls='--', alpha=0.3)
    axes[1].axhline(-p.tau_max, color='r', ls='--', alpha=0.3)
    axes[1].set_ylabel('Torque (N·m)')
    axes[1].legend()
    axes[1].set_title('Control Input')

    axes[2].axhline(E_d, color='k', ls='--', alpha=0.3)
    axes[2].set_ylabel('Energy (J)')
    axes[2].set_xlabel('Time (s)')
    axes[2].legend()
    axes[2].set_title('System Energy')

    plt.tight_layout()
    return fig, results


def ablation_kE(p, K, S, x0, ke_values=None, t_span=(0, 20)):
    """
    消融实验 B: 改变能量泵送增益 k_E

    k_E 越大 → 泵能越快，但可能过冲
    """
    if ke_values is None:
        ke_values = [3.0, 8.0, 50.0]

    E_d = desired_energy(p)
    colors = ['tab:blue', 'tab:orange', 'tab:green', 'tab:red']
    results = {}

    print("=" * 50)
    print("消融实验 B: 改变能量泵送增益 k_E")
    print("=" * 50)

    for kv in ke_values:
        ctrl_ke = SwitchingController(
            p, K, S,
            k_e=kv,
            rho_enter=200.0,
            rho_exit=800.0,
            angle_thresh=0.6,
            omega_thresh=3.0
        )

        t_k, x_k, u_k, e_k = simulate_acrobot(
            p, ctrl_ke, x0, t_span, dt=0.005
        )

        fe = np.degrees(abs(wrap_angle(x_k[-1, 0] - np.pi)))

        results[kv] = {
            't': t_k,
            'x': x_k,
            'u': u_k,
            'e': e_k,
            'ctrl': ctrl_ke,
            'final_error': fe
        }

        st = f"{ctrl_ke.switch_time:.2f}s" if ctrl_ke.switch_time else "N/A"

        print(f"  k_E={kv:>5}: switch@{st}, "
              f"switches={ctrl_ke.switch_count}, "
              f"err={fe:.1f}°, "
              f"|τ|_max={np.max(np.abs(u_k)):.1f} N·m")

    # 绘图部分保持原来的即可
    fig, axes = plt.subplots(3, 1, figsize=(12, 12), sharex=True)
    fig.suptitle('Ablation B: Effect of Energy Pumping Gain $k_E$',
                 fontsize=16, fontweight='bold')

    for i, kv in enumerate(ke_values):
        r = results[kv]
        c = colors[i % len(colors)]

        axes[0].plot(r['t'], np.degrees(r['x'][:, 0]),
                     color=c, lw=1.5, label=f'$k_E$={kv}')

        axes[1].plot(r['t'], r['u'],
                     color=c, lw=1.0, label=f'$k_E$={kv}', alpha=0.8)

        axes[2].plot(r['t'], r['e'],
                     color=c, lw=1.5, label=f'$k_E$={kv}')

    axes[0].axhline(180, color='k', ls='--', alpha=0.3)
    axes[0].set_ylabel(r'$\theta_1$ (deg)')
    axes[0].legend()
    axes[0].set_title(r'$\theta_1$')

    axes[1].axhline(p.tau_max, color='r', ls='--', alpha=0.3)
    axes[1].axhline(-p.tau_max, color='r', ls='--', alpha=0.3)
    axes[1].set_ylabel('Torque (N·m)')
    axes[1].legend()
    axes[1].set_title('Control Input')

    axes[2].axhline(E_d, color='k', ls='--', alpha=0.3)
    axes[2].set_ylabel('Energy (J)')
    axes[2].set_xlabel('Time (s)')
    axes[2].legend()
    axes[2].set_title('System Energy')

    plt.tight_layout()
    return fig, results



if __name__ == "__main__":
    p = AcrobotParams()
    A, B = linearize_acrobot(p)
    Q = np.diag([50.0, 50.0, 10.0, 10.0])
    R = np.array([[0.5]])
    K, S = design_lqr(A, B, Q, R)
    x0 = np.array([0.1, 0.0, 0.0, 0.5])

    fig_a, res_a = ablation_R(p, A, B, Q, x0)
    fig_b, res_b = ablation_kE(p, K, S, x0)
    plt.show()
