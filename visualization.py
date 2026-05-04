"""
可视化模块

- 四子图仿真结果 (角度、角速度、力矩、能量)
- Acrobot 动画
- 相位图
- LQR 稳定性测试图
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import animation
from acrobot_dynamics import (
    wrap_angle, total_energy, desired_energy, potential_energy
)


def plot_simulation_results(t_arr, x_arr, u_arr, e_arr, p, ctrl=None,
                            title="Acrobot Swing-up and Balance"):
    """
    绘制仿真结果四子图

    Parameters
    ----------
    t_arr, x_arr, u_arr, e_arr : 仿真数据
    p : AcrobotParams
    ctrl : SwitchingController (可选, 用于标注切换时刻)
    title : str
    """
    E_d = desired_energy(p)
    switch_time = ctrl.switch_time if ctrl else None

    fig, axes = plt.subplots(4, 1, figsize=(12, 14), sharex=True)
    fig.suptitle(title, fontsize=16, fontweight='bold')

    # --- 角度 ---
    ax = axes[0]
    ax.plot(t_arr, np.degrees(x_arr[:, 0]), 'b-', lw=1.5, label=r'$\theta_1$')
    ax.plot(t_arr, np.degrees(x_arr[:, 1]), 'r-', lw=1.5, label=r'$\theta_2$')
    ax.axhline(180, color='b', ls='--', alpha=0.4, label='target (180°)')
    if switch_time:
        ax.axvline(switch_time, color='green', ls=':', lw=2,
                   label=f'Switch @{switch_time:.2f}s')
    ax.set_ylabel('Angle (deg)')
    ax.legend(fontsize=9)
    ax.set_title('Joint Angles')

    # --- 角速度 ---
    ax = axes[1]
    ax.plot(t_arr, x_arr[:, 2], 'b-', lw=1.5, label=r'$\dot{\theta}_1$')
    ax.plot(t_arr, x_arr[:, 3], 'r-', lw=1.5, label=r'$\dot{\theta}_2$')
    if switch_time:
        ax.axvline(switch_time, color='green', ls=':', lw=2)
    ax.set_ylabel('Ang. velocity (rad/s)')
    ax.legend()
    ax.set_title('Angular Velocities')

    # --- 控制力矩 ---
    ax = axes[2]
    ax.plot(t_arr, u_arr, 'k-', lw=1.0)
    ax.axhline(p.tau_max, color='r', ls='--', alpha=0.4, label=f'±{p.tau_max}')
    ax.axhline(-p.tau_max, color='r', ls='--', alpha=0.4)
    if switch_time:
        ax.axvline(switch_time, color='green', ls=':', lw=2)
    ax.set_ylabel('Torque (N·m)')
    ax.legend()
    ax.set_title('Control Input τ')

    # --- 能量 ---
    ax = axes[3]
    ax.plot(t_arr, e_arr, 'purple', lw=1.5, label='Total Energy')
    ax.axhline(E_d, color='orange', ls='--', lw=2, label=f'$E_d$ = {E_d:.1f} J')
    if switch_time:
        ax.axvline(switch_time, color='green', ls=':', lw=2, label='Switch')
    ax.set_ylabel('Energy (J)')
    ax.set_xlabel('Time (s)')
    ax.legend()
    ax.set_title('System Energy')

    plt.tight_layout()
    return fig


def plot_phase_portraits(t_arr, x_arr, ctrl=None):
    """绘制相位图"""
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle('Phase Portraits', fontsize=16, fontweight='bold')

    if ctrl and ctrl.switch_time:
        si = np.searchsorted(t_arr, ctrl.switch_time)
        axes[0].plot(np.degrees(x_arr[:si, 0]), x_arr[:si, 2],
                     'b-', lw=0.8, alpha=0.6, label='Swing-up')
        axes[0].plot(np.degrees(x_arr[si:, 0]), x_arr[si:, 2],
                     'g-', lw=0.8, alpha=0.6, label='LQR')
        axes[1].plot(np.degrees(x_arr[:si, 1]), x_arr[:si, 3],
                     'b-', lw=0.8, alpha=0.6, label='Swing-up')
        axes[1].plot(np.degrees(x_arr[si:, 1]), x_arr[si:, 3],
                     'g-', lw=0.8, alpha=0.6, label='LQR')
    else:
        axes[0].plot(np.degrees(x_arr[:, 0]), x_arr[:, 2], 'b-', lw=0.8)
        axes[1].plot(np.degrees(x_arr[:, 1]), x_arr[:, 3], 'b-', lw=0.8)

    axes[0].plot(180, 0, 'r*', ms=15, label='Target')
    axes[0].legend()
    axes[0].set_xlabel(r'$\theta_1$ (deg)')
    axes[0].set_ylabel(r'$\dot{\theta}_1$ (rad/s)')
    axes[0].set_title(r'$\theta_1$ Phase Portrait')

    axes[1].plot(0, 0, 'r*', ms=15, label='Target')
    axes[1].legend()
    axes[1].set_xlabel(r'$\theta_2$ (deg)')
    axes[1].set_ylabel(r'$\dot{\theta}_2$ (rad/s)')
    axes[1].set_title(r'$\theta_2$ Phase Portrait')

    plt.tight_layout()
    return fig


def create_animation(t_arr, x_arr, u_arr, p, ctrl=None, skip=6):
    """
    创建 Acrobot 动画

    Parameters
    ----------
    skip : int
        帧跳步（加速动画）

    Returns
    -------
    anim : matplotlib.animation.FuncAnimation
    """
    E_d = desired_energy(p)
    t_an = t_arr[::skip]
    x_an = x_arr[::skip]
    u_an = u_arr[::skip]

    fig, ax = plt.subplots(figsize=(8, 8))
    L = p.l1 + p.l2
    ax.set_xlim(-L * 1.3, L * 1.3)
    ax.set_ylim(-L * 1.3, L * 1.3)
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.3)
    ax.set_title('Acrobot Swing-up & Balance', fontsize=14)

    ln1, = ax.plot([], [], 'b-o', lw=4, ms=8, mfc='darkblue', label='Link 1')
    ln2, = ax.plot([], [], 'r-o', lw=4, ms=8, mfc='darkred', label='Link 2')
    ax.plot(0, 0, 'ko', ms=12, zorder=5)
    trail, = ax.plot([], [], 'gray', lw=0.5, alpha=0.3)
    info_text = ax.text(
        0.02, 0.98, '', transform=ax.transAxes, fontsize=11,
        va='top', family='monospace',
        bbox=dict(boxstyle='round', fc='wheat', alpha=0.8)
    )
    mode_text = ax.text(
        0.02, 0.80, '', transform=ax.transAxes, fontsize=13,
        va='top', fontweight='bold',
        bbox=dict(boxstyle='round', fc='lightgreen', alpha=0.8)
    )
    ax.legend(loc='upper right')

    trail_x, trail_y = [], []

    def init():
        ln1.set_data([], [])
        ln2.set_data([], [])
        trail.set_data([], [])
        info_text.set_text('')
        mode_text.set_text('')
        return ln1, ln2, trail, info_text, mode_text

    def update(fr):
        q1, q2 = x_an[fr, 0], x_an[fr, 1]
        t, tau = t_an[fr], u_an[fr]

        x1 = p.l1 * np.sin(q1)
        y1 = -p.l1 * np.cos(q1)
        x2 = x1 + p.l2 * np.sin(q1 + q2)
        y2 = y1 - p.l2 * np.cos(q1 + q2)

        ln1.set_data([0, x1], [0, y1])
        ln2.set_data([x1, x2], [y1, y2])

        trail_x.append(x2)
        trail_y.append(y2)
        if len(trail_x) > 300:
            trail_x.pop(0)
            trail_y.pop(0)
        trail.set_data(trail_x, trail_y)

        E = total_energy(x_an[fr], p)
        is_lqr = ctrl and ctrl.switch_time and t >= ctrl.switch_time
        mode = 'LQR Balance' if is_lqr else 'Energy Shaping'
        mode_text.set_bbox(dict(
            boxstyle='round',
            fc='lightgreen' if is_lqr else 'lightyellow',
            alpha=0.8
        ))
        info_text.set_text(
            f't = {t:.2f} s\nτ = {tau:+.1f} N·m\nE = {E:.1f} / {E_d:.1f} J'
        )
        mode_text.set_text(f'Mode: {mode}')
        return ln1, ln2, trail, info_text, mode_text

    anim = animation.FuncAnimation(
        fig, update, frames=len(t_an),
        init_func=init, blit=True, interval=20
    )
    plt.close()
    return anim


def plot_lqr_stability_test(p, K, simulate_fn, perturbations=None):
    """
    LQR 稳定性验证：从不同扰动初始条件出发

    Parameters
    ----------
    p : AcrobotParams
    K : np.ndarray (LQR 增益)
    simulate_fn : callable  仿真函数
    perturbations : list of (x0, label) pairs
    """
    from lqr_controller import lqr_controller

    if perturbations is None:
        perturbations = [
            (np.array([np.pi + 0.1, 0, 0, 0]),
             r'$\delta\theta_1=+0.1$'),
            (np.array([np.pi - 0.2, 0.1, 0, 0]),
             r'$\delta\theta_1=-0.2, \delta\theta_2=0.1$'),
            (np.array([np.pi + 0.3, -0.2, 0.5, 0]),
             r'$\delta\theta_1=+0.3, \delta\dot{\theta}_1=0.5$'),
            (np.array([np.pi - 0.1, 0.3, 0, -0.5]),
             r'$\delta\theta_1=-0.1, \delta\theta_2=0.3$'),
        ]

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('LQR Stability Test (Near upright)', fontsize=16, fontweight='bold')

    for idx, (x0t, lab) in enumerate(perturbations):
        ax = axes[idx // 2][idx % 2]
        lqr_fn = lambda t, s: lqr_controller(t, s, p, K)
        tt, xt, ut, et = simulate_fn(p, lqr_fn, x0t, (0, 5))
        ax.plot(tt, np.degrees(np.array([wrap_angle(x - np.pi) for x in xt[:, 0]])),
                'b-', lw=1.5, label=r'$\delta\theta_1$')
        ax.plot(tt, np.degrees(xt[:, 1]),
                'r-', lw=1.5, label=r'$\delta\theta_2$')
        ax.set_ylabel('Error (deg)')
        ax.set_xlabel('Time (s)')
        ax.set_title(lab, fontsize=10)
        ax.legend(fontsize=8)
        ax.axhline(0, color='k', ls='--', alpha=0.3)

    plt.tight_layout()
    return fig
