"""
m1 = 1 kg; m2 = 1 kg
l1 = 1 m; l2 = 2 m
lc1 = 0.5 m; lc2 = 1 m
I1 = 0.083 kg·m²; I2 = 0.33 kg·m²
g = 9.81 m/s²
b1 = 0.1; b2 = 0.1
"""


class AcrobotParams:
    """Acrobot 系统参数"""

    def __init__(self):
        self.m1 = 1.0       # 连杆1质量 (kg)
        self.m2 = 1.0       # 连杆2质量 (kg)
        self.l1 = 1.0       # 连杆1长度 (m)
        self.l2 = 2.0       # 连杆2长度 (m)
        self.lc1 = 0.5      # 连杆1质心距 (m)
        self.lc2 = 1.0      # 连杆2质心距 (m)
        self.I1 = 0.083     # 连杆1转动惯量 (kg·m²)
        self.I2 = 0.33      # 连杆2转动惯量 (kg·m²)
        self.g = 9.81       # 重力加速度 (m/s²)
        self.b1 = 0.1       # 关节1阻尼
        self.b2 = 0.1       # 关节2阻尼
        self.tau_max = 10.0  # 力矩限制 (N·m)

    def __repr__(self):
        return (
            f"AcrobotParams(\n"
            f"  连杆: m1={self.m1}kg, l1={self.l1}m | m2={self.m2}kg, l2={self.l2}m\n"
            f"  质心: lc1={self.lc1}m, lc2={self.lc2}m\n"
            f"  惯量: I1={self.I1}, I2={self.I2}\n"
            f"  阻尼: b1={self.b1}, b2={self.b2}\n"
            f"  力矩限制: |τ| ≤ {self.tau_max} N·m\n"
            f")"
        )


if __name__ == "__main__":
    p = AcrobotParams()
    print(p)
