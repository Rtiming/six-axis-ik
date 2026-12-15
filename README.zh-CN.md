<h1 align="center">arm-kinematics</h1>

<p align="center">
  <strong>纯Python实现的六轴工业机器人正、逆运动学。</strong>
</p>

<p align="center">
  指数积(POE)正运动学 · 解析初值+数值IK · 返回全部IK分支 · 处理KUKA控制器关节角约定。
</p>

<p align="center">
  适合需要在自己的脚本里做逆运动学（规划、优化、批量仿真），又不想依赖RoboDK或控制器的机器人方向学生和工程师。
</p>

<p align="center">
  <a href="./README.md">English</a> · <a href="#为什么">为什么</a> · <a href="#安装">安装</a> · <a href="#快速开始">快速开始</a> · <a href="#建模你自己的机器人">建模你的机器人</a>
</p>

---

## 为什么

六轴逆运动学看似是个老问题，但真要离线用起来时：

- 不绑定厂商。RoboDK、KUKA控制器、大多数仿真器都把IK算在工具内部，你想在自己的流水线（规划、优化、批量仿真）里用，就只能去调GUI。
- DH参数是猜的。手工拟合的DH表很难和真机对齐。本库用指数积(POE)模型——螺旋轴加上实测的零位法兰位姿——对你的真实几何，正运动学是精确的。
- 你需要全部解。一个可达位姿通常有多组关节解（肩/肘/腕翻转）。本库返回全部解，并按你关心的范围去重和过滤。
- KUKA关节约定容易踩坑。KUKA控制器报告的角度和"模型"坐标系有偏移，本库在两者间转换，让你的数值和示教器一致。

只依赖numpy和scipy，无需任何硬件、无需RoboDK即可运行，代码量小到一个下午能读完。

---

## 安装

```bash
pip install numpy scipy
git clone https://github.com/Rtiming/arm-kinematics.git
cd arm-kinematics
```

也可以运行`pip install -e .`安装，或直接把`six_axis_ik/`包拷进你的项目。Python导入名是`six_axis_ik`。

---

## 快速开始

```python
import numpy as np
from six_axis_ik import SixAxisIKSolver

solver = SixAxisIKSolver.from_config()
model = solver.robot_model

# 正运动学：关节角(度) -> 4x4 TCP位姿
q = [20.0, -30.0, 45.0, 15.0, 60.0, -25.0]
pose = model.fk_tcp_in_frame(q)

# 逆运动学：位姿 -> 关节角
result = solver.solve_ik(pose, seed_joints_deg=[0, -90, 90, 0, 0, 0])
print(result.preferred_solution.joints_deg)
print(result.preferred_solution.position_error_mm)

# 一个位姿的全部IK分支：
allres = solver.solve_ik_all(pose)
for s in allres.filtered_solutions:
    print(np.round(s.joints_deg, 2))
```

运行自带demo（无需硬件）：

```bash
python examples/fk_ik_roundtrip.py
```

---

## 建模你自己的机器人

config.py里自带的是一台示例通用臂。要建模你的机器人，在零位姿下给出四组POE量：

LOCAL_JOINT_AXIS_DIRECTIONS_BASE：每个关节轴在基坐标系下的单位方向
LOCAL_JOINT_AXIS_POINTS_BASE_MM：每个关节轴上任意一点(mm)
LOCAL_JOINT_SENSES：每个关节+1/-1（命令角与右手定则的关系）
LOCAL_HOME_FLANGE_MATRIX：全零关节角时法兰在基坐标系下的4x4位姿

再设置CONFIGURED_TOOL_POSE_*（TCP偏置）、CONFIGURED_FRAME_POSE_*（工作坐标系）和关节限位。这些都能直接从CAD/URDF模型或标定工具读出，无需拟合DH。

---

## IK原理

1. 解析初值：对腕部分离的几何做解析求解，生成覆盖各臂/腕分支的良好初值。
2. 数值精修：每个初值用scipy.optimize.least_squares在SE(3)误差（位置+加权姿态）上精修。
3. 分支枚举+整圈扩展：周期性去重，整圈偏移扩展，再按配置范围过滤。

这种混合方案在奇异点附近比纯解析法更稳健，又比单一数值初值更快、更全。

---

## 测试

```bash
pip install pytest
python -m pytest tests/ -q
```

## 项目状态

0.1.0版，2026年6月首次公开。测试在示例机械臂上做正解到逆解的往返校验，不需要硬件。`config.py`里的示例模型是通用机械臂，不对应某款商用机器人。仓库于2026年12月由`six-axis-ik`改名而来，Python导入名`six_axis_ik`不变。更新记录见[CHANGELOG.md](CHANGELOG.md)，参与方式见[CONTRIBUTING.md](CONTRIBUTING.md)。

## 许可

MIT
