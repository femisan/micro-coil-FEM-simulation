
# microcoil_sim

快速复现微型线圈（micro-coil）在均匀组织中的准静态感应场，支持 V/W 形几何、多匝、
并提供基于 **activating function** 的神经柱可激活性近似评估。

> 物理近似：细导线 + 准静态；组织均匀、非磁性；`E_peak = ω·I0·|A|`（正弦电流）。
> 若需组织电导率/边界/层结构、或与电缆模型耦合，请在此基础上接入 FEM。

## 安装与运行

```bash

brew install mpich
conda install conda-forge::dolfinx_mpc
pip install -r requirements.txt
# 例1：计算并绘图（V 线圈）
python scripts/demo_fields.py
# 例2：神经柱阵列（平面内，沿 y 方向）+ AF 近似
python scripts/demo_axons_inplane.py
```

生成的图片与 JSON 会保存在当前工作目录。

## 主要 API

- `CoilParams / GridParams`：线圈与网格参数。
- 几何：`make_V_polyline`, `make_W_polyline`, `generate_multiturn`, `discretize_polyline`。
- 场计算：`compute_fields`, `compute_E_at_points`（先算 A，再 E）。
- 神经柱评估：
  - `evaluate_axons_in_plane(...)`：轴突沿 y（同层柱状）→ AF ≈ ∂Ey/∂y。
  - `evaluate_axons_vertical(...)`：轴突沿 z（垂直皮层）→ AF ≈ ∂Ez/∂z。
- 绘图：`plot_field`, `plot_axons_activation_in_plane`, `plot_af_heatmap_in_plane` 等。

## 参数建议
- `segment_ds` 取 1–5 µm 能较好权衡精度/速度。
- `z_height / z_fixed` 表示评估平面与线圈的距离，通常 25–100 µm。
- 若要与论文几何一致，请按实测尺寸设置 `arm_length/opening_angle_deg/turns/turn_spacing`。

## 版权
MIT License
