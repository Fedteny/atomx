# 原子矩阵 Dyson 与同一空间的光学顶角

[实验验收](README.md) · [矩阵程序](../../src/atomx/methods/dyson_spinor.py) · [双电子程序](../../src/atomx/methods/pair_dyson.py) · [独立顶角变分](vertex.md)

## 三个可区分的物理问题

**移除一个电子。** 在[原来的 Dirac–Fock 正能旋量和 dRPA](../nist_causal/gw.md)中，保留同 κ 的完整实径向矩阵。对于每个 RPA 极点 Ω 和中间态 m，空态取 D = εₘ+Ω，占据态取 D = εₘ−Ω。列 V 包含径向势及有符号的约化角矩阵元。下式的内积包括所有 m、角动量秩及模式。Fock 已有的交换不再重复。

$$
G^{-1}(z)=zI-\epsilon-V(z-D)^{-1}V^T,\qquad
\Gamma^0(a,b)=I+V[(a-D)(b-D)]^{-1}V^T.
$$

由此 $(a-b)\Gamma^0=G^{-1}(a)-G^{-1}(b)$。在根 E 上用 $x^T\Gamma^0(E,E)x=1$ 归一，留数矩阵为 $xx^T$，总单粒子权重为 $x^Tx$。只在无辅助极点的区间按惯性定位指定根，缩放是合同变换。He 主档同 κ 有 97 个单粒子坐标和 195557 个辅助极点，不构造增广方阵。1s 的能量为 −0.909635709 Ha，总权重 0.95635544，在原 1s 上为 0.95630384。小空间直接对角化验到矩阵零阶矩 I 和一阶矩 ε。[独立增广与裸能隙极限](../../tests/test_gw_dyson_observed_limits.py)还逐矩阵元比较原有自能及导数。

**激发一个电子。** 只对 1s²，令 t 标记粒子、1s 孔和一个屏蔽模式，$D_t=\epsilon_m-\epsilon_h+\Omega_t$。借鉴[动力学 BSE 的增广空间表示](https://arxiv.org/pdf/2110.03850#page=2)，比较独立的粒子与空穴模式列和共享同一个 t 的 $V_p-V_h$。后者包含两种交叉次序。孔到孔只允许单极。对向的粒子占据项和空穴虚态项作静态壳上厄米对称化。A 从 TDHF 出发，B 保持 TDHF。没有增加额外的静态吸引核。裸能隙处，独立模式的对角增量等于粒子与孔的相关自能差，交叉对角增量等于原有静态屏蔽直接项。对角等式不能保证整套顶角完备。

$$
F(z)=A-zI+V(z-D)^{-1}V^T,\qquad
\begin{pmatrix}F(z)&B\\B&F(-z)\end{pmatrix}\binom X Y=0.
$$

令 $U(z,x)=(z-D)^{-1}V^Tx$，归一为 $X^TX-Y^TY+\|U(z,X)\|^2-\|U(-z,Y)\|^2=1$。只返回首个辅助阈值下可分辨的根。主空间光学源 d 给 $f=2z|d^T(X+Y)|^2/3$，全模型一阶矩为 $2d^T(A-B)d/3$，直接解零频响应得到静态极化率。两种模型 A、B 一样，改变共享方式会重新分配强度，无法修正这里的总和。He 的两种和均为 2.109491。均匀电荷的 Ward 恒等式不确定非均匀 E1 顶角。[独立光学变分](vertex.md)包含屏蔽变化，未将其再次叠加在这些模式上。

**关联的基态如何注入光子。** 在同一正能母空间，另解两个电子的反对称 Dirac–Coulomb 问题。它取代上述模式近似，保留本有限空间所有组态。主档每个 κ 收缩到 14 个径向轨道，保留原 1s、投影后最低四个离子虚轨道与余下的 Coulomb Sturm 轨道，联合正交化。Sturm 方程用 $V=1/r$ 的度量和 $h_D+ZV+Z^2/2$，不随观测改变。主档基态 0⁺ 有 1155 个坐标，奇 1⁻ 有 2744 个，其中 P 为保留一个原 1s 的 28 维空间，Q 为完整正交补。两态同基，库仑作用包含直接和交换，沿用 jj 角代数和径向半可分收缩。偶态同 κ 的径向对按相同轨道的组合因子归一。M=0 显式求和恢复约化 E1 源。无负能海、反冲、Breit 或 QED。

令 $H=H_{1^-}-E_{0^+}I$，$d=D|0^+\rangle$ 来自完整基态。用 $R_Q=(z-H_{QQ})^{-1}$ 消去 Q。

$$
M=zI-H_{PP}-H_{PQ}R_QH_{QP},\quad
d_{\rm eff}=d_P+H_{PQ}R_Qd_Q,\quad
d^T(z-H)^{-1}d=d_{\rm eff}^TM^{-1}d_{\rm eff}+d_Q^TR_Qd_Q.
$$

同一复频率下取解析转置。归一为 $x_P^T M'(E)x_P=1$。用固定起始向量、Cholesky 逆作用求全空间低根，保留暗态。另在 He 四根逐频率折叠核对残差、顶角与度量。α 为 $2d^TH^{-1}d/3$，完整强度和为 $2d^THd/3$，包括盒态。按相同能量和归一只移去 $d_Q$，可单独识别外部源与干涉贡献。[测试](../../tests/test_gw_dyson_pair.py)将 1s² 源与单激发块独立投影到 TDHF，包含 κ 间的相对号，并核对复频背景与逐根全谱。

同一正能投影下对角化单电子离子，最低根减基态能得到电离阈值。将有序基态径向系数矩阵的 s 块作用于离子 1s，范数平方给出每电子移除后留下离子 1s 双重态的积分权重。它与中性激发 P 权重、单粒子 GW 留数和光电离截面有不同定义。未模拟带出射电子的卫星强度。

## 最小调用

从仓库根运行，设 PYTHONPATH=src:. 。示例采用小空间，可检查接口，主档数字需按[重放命令](README.md)运行。

```python
from atomx.methods import dyson_spinor as ds, pair_dyson, spinor_gw
from docs.nist_causal.gw import parent

r = parent(2, 60)
f = spinor_gw.reference(r, lmax=2)
g = ds.dyson(f, -1)
eps = f.energies[0]
pole = g.root(0, (1.12 * eps, 0.88 * eps))
print(pole.energy, pole.weight, g.green(-0.9 + 0.01j)[0, 0])
print(ds.helium_response(f).coherent.lowest(4).strength)
pair = pair_dyson.build(r, lmax=2, radial=7)
print(pair.solve(audit=4)["strength"])
inverse, vertex, background = pair.fold(0.8 + 0.01j)
```
