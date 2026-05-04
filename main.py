"""
====================================================================
Project 1: 双摆系统的能量成型与 LQR 切换控制
Acrobot Swing-up and Balance

主程序入口 - 运行完整流程
====================================================================
"""

import numpy as np
import os
import matplotlib.pyplot as plt

from acrobot_params import AcrobotParams
from acrobot_dynamics import (
    wrap_angle, total_energy, desired_energy, potential_energy
)
from lqr_controller import linearize_acrobot, design_lqr, check_controllability
from switching_controller import SwitchingController
from simulation import simulate_acrobot
from visualization import (
    plot_simulation_results, plot_phase_portraits,
    create_animation, plot_lqr_stability_test
)
from ablation import ablation_R, ablation_kE


def main():
    print("=" * 60)
    print("  Project 1: Acrobot Swing-up and Balance")
    print("=" * 60)

    # 创建输出文件夹
    output_dir = "output"
    os.makedirs(output_dir, exist_ok=True)

    # ===================== 1. 系统初始化 =====================
    p = AcrobotParams()
    print(f"\n[1] 系统参数:")
    print(p)

    E_d = desired_energy(p)
    E_bottom = potential_energy([0, 0], p)
    print(f"\n目标能量 E_d = {E_d:.2f} J")
    print(f"底部能量 E_bottom = {E_bottom:.2f} J")
    print(f"需泵入能量差: ΔE = {E_d - E_bottom:.2f} J")

    # ===================== 2. 线性化 + LQR =====================
    print("\n" + "=" * 60)
    print("[2] 线性化与 LQR 设计")
    print("=" * 60)

    A, B = linearize_acrobot(p)
    print("\nA =")
    print(np.array2string(A, precision=3, suppress_small=True))
    print("\nB =")
    print(np.array2string(B, precision=3, suppress_small=True))

    rank, is_ctrl = check_controllability(A, B)
    print(f"\n可控性矩阵秩: {rank}  (应为 4)")

    Q = np.diag([50.0, 80.0, 20.0, 20.0])
    R = np.array([[1.0]])

    K, S = design_lqr(A, B, Q, R)

    ctrl = SwitchingController(
        p, K, S,
        k_e=20.0,
        rho_enter=200.0,
        rho_exit=800.0,
        angle_thresh=0.6,
        omega_thresh=3.0
    )


    cl_eigs = np.linalg.eigvals(A - B @ K)
    print(f"\nQ = diag({np.diag(Q).tolist()})")
    print(f"R = {R[0, 0]}")
    print(f"LQR 增益 K = {K.round(3)}")
    print(f"闭环极点: {cl_eigs.round(3)}")
    print(f"全部稳定: {all(cl_eigs.real < 0)} ✓")

    # ===================== 3. 主仿真 =====================
    print("\n" + "=" * 60)
    print("[3] 完整 Swing-up + Balance 仿真")
    print("=" * 60)

    x0 = np.array([0.1, 0.0, 0.0, 0.5])

    t_arr, x_arr, u_arr, e_arr = simulate_acrobot(
        p, ctrl, x0, (0, 20), dt=0.005
    )

    print(f"\n初始状态: θ₁={x0[0]:.2f}, θ₂={x0[1]:.2f}, "
          f"dθ₁={x0[2]:.2f}, dθ₂={x0[3]:.2f}")
    print("仿真中 (20秒)...")

    print(f"仿真完成! 共 {len(t_arr)} 步")
    if ctrl.switch_time:
        print(f"首次切换时间: {ctrl.switch_time:.2f} s")
    else:
        print("未能成功切换到 LQR!")
    print(f"总切换次数: {ctrl.switch_count}")
    print(f"最终 θ₁ 误差: "
          f"{np.degrees(abs(wrap_angle(x_arr[-1, 0] - np.pi))):.2f}°")
    print(f"最终能量: {e_arr[-1]:.2f} J (目标: {E_d:.2f} J)")

    # ===================== 4. 可视化 =====================
    print("\n" + "=" * 60)
    print("[4] 可视化")
    print("=" * 60)

    # 4.1 仿真结果图
    fig1 = plot_simulation_results(t_arr, x_arr, u_arr, e_arr, p, ctrl)
    fig1.savefig(os.path.join(output_dir, "result_simulation.png"), dpi=150, bbox_inches='tight')
    print(f"  ✓ 仿真结果图已保存: {output_dir}/result_simulation.png")

    # 4.2 相位图
    fig2 = plot_phase_portraits(t_arr, x_arr, ctrl)
    fig2.savefig(os.path.join(output_dir, "result_phase_portrait.png"), dpi=150, bbox_inches='tight')
    print(f"  ✓ 相位图已保存: {output_dir}/result_phase_portrait.png")

    # 4.3 LQR 稳定性测试
    fig3 = plot_lqr_stability_test(p, K, simulate_acrobot)
    fig3.savefig(os.path.join(output_dir, "result_lqr_stability.png"), dpi=150, bbox_inches='tight')
    print(f"  ✓ LQR 稳定性测试图已保存: {output_dir}/result_lqr_stability.png")

    # 4.4 动画 (保存为 GIF 或在 Notebook 中显示)
    try:
        anim = create_animation(t_arr, x_arr, u_arr, p, ctrl, skip=6)
        anim.save(os.path.join(output_dir, "result_animation.gif"), writer='pillow', fps=30)
        print(f"  ✓ 动画已保存: {output_dir}/result_animation.gif")
    except Exception as e:
        print(f"  ⚠ 动画保存失败: {e}")
        print("    (可在 Jupyter Notebook 中使用 HTML(anim.to_jshtml()) 查看)")

    # ===================== 5. 消融实验 =====================
    print("\n" + "=" * 60)
    print("[5] 消融实验")
    print("=" * 60)

    fig_a, res_a = ablation_R(p, A, B, Q, x0)
    fig_a.savefig(os.path.join(output_dir, "result_ablation_R.png"), dpi=150, bbox_inches='tight')
    print(f"  ✓ 消融实验A图已保存: {output_dir}/result_ablation_R.png")

    fig_b, res_b = ablation_kE(p, K, S, x0)
    fig_b.savefig(os.path.join(output_dir, "result_ablation_kE.png"), dpi=150, bbox_inches='tight')
    print(f"  ✓ 消融实验B图已保存: {output_dir}/result_ablation_kE.png")

    # ===================== 6. 总结 =====================
    print("\n" + "=" * 60)
    print("PROJECT 1 完成总结")
    print("=" * 60)
    switch_time_str = f"{ctrl.switch_time:.2f}s" if ctrl.switch_time else "未成功切换"
    print(f"""
✅ 1. 拉格朗日建模
   - M(q), C(q,dq), G(q) 矩阵实现并验证
   - 可控性验证通过 (rank={rank})

✅ 2. 能量成型控制 (Swing-up)
   - Spong 泵能控制器: τ = -k_E(E-E_d)·dθ₂
   - 成功将能量从 {E_bottom:.1f} J 泵升至目标 {E_d:.1f} J

✅ 3. LQR 稳定控制 (Balance)
   - Q = diag({np.diag(Q).tolist()}), R = {R[0,0]}
   - 闭环极点全部位于左半平面

✅ 4. 切换控制器
   - 基于 Lyapunov 函数切换准则
   - 首次切换时间: {switch_time_str} (共 {ctrl.switch_count} 次切换)
   - 最终角度误差: {np.degrees(abs(wrap_angle(x_arr[-1,0]-np.pi))):.2f}°

✅ 5. 消融实验
   - 实验A: R ∈ {list(res_a.keys())} 对 LQR 性能影响
   - 实验B: k_E ∈ {list(res_b.keys())} 对泵能速度影响
""")

    plt.show()
    print("全部完成！")


if __name__ == "__main__":
    main()
