# 四温度分析口径

## 时间和输入

400 K 短筛沿用原试跑设置 gen_vel=no，检查结构、步数和结束日志。短筛只做稳定性检查。正式 25 ns 阶段从致密 EM 重新生成 400 K 速度，之后按 GROMACS 检查点连续传递状态。所有阶段步长 1 fs。各阶段的有效 MDP、最终 GRO、XTC、EDR、日志和 state.cpt 留在案例目录。

| 绝对时间 ns | 处理 |
|---|---|
| 0–5、5–15、15–25 | 400 K 恒温、线性升至 600 K、600 K 恒温 |
| 25–26、26–28 | 600 K 采样、升至 800 K |
| 28–29、29–30 | 800 K 采样、升至 900 K |
| 30–31、31–32 | 900 K 采样、升至 1000 K |
| 32–33 | 1000 K 采样 |

[轨迹读取](../scripts/trajectory_m28.py)核对各段 mdout.mdp、单一 XTC 及每一帧的步号。1 ns 恒温段各取 100–1000 ps，0.1 ps 间隔，含端点 9001 帧。须为边长至少 4 nm 的正交盒。验证各温度 TPR 一致性及 EM 原子顺序，优先用 AA SDF 验证十聚体映射。若模型 SDF 无法匹配，日志会说明回退至拓扑和 PSMILES 映射的原因。不得对断帧数据静默补点。

## 默认 standard

[standard.py](../scripts/standard.py)使用 m2.8 的结构及动力学数值内核。结构每 1 ps 取一帧，FFV 每 5 ps，动力学使用 0.1 ps 保存间隔。每个体系每个温度单独输出。

| 量 | 定义与数据字段 |
|---|---|
| 密度 | 全盒总质量除以逐帧体积再取均值，density_g_cm3，g/cm³ |
| Rg | 周期边界下还原完整链，按质量计算每条链的回转半径，再对链和帧等权平均，Rg_nm，nm |
| FFV | 全原子 Bondi 半径加 0.165 nm 探针，每帧 65536 个 Sobol 点，输出 FFV_percent，单位 %。允许 H、C、N、O、F、Si、P、S、Cl、Br、I，缺半径停止 |
| RDF | 按中心重原子的元素与所有重原子统计，排除沿化学键距离不超过 3 的邻居，0–2 nm、间隔 0.01 nm。rdf_center_Z 为中心原子序数，rdf_edges_nm 为分箱边界，rdf 为各行曲线。不能据此还原 C–C、O–O 等元素对 |
| S(q) | 重原子等权，网格 0.04 nm，sq_q_nm_inv 为 2–25 nm⁻¹、间隔 0.5，sq 为平均曲线。sq_frames 为各壳层有效帧数，无模式时为 0，对应 sq 缺失 |
| Fq | 沿用 m2.8 三聚体映射的重原子自散射函数，按节点贡献原子数加权。fq_q_nm_inv 固定为 8，time_ps 为 0–500 ps、间隔 1 ps，Fq 为归一化曲线 |

`analysis/standard/properties.csv` 含温度与三项标量，每温度的 `600K.npz` 等文件还包含三条曲线及坐标。用 `numpy.load(path, allow_pickle=False)` 读取。检查 complete.json 及四个温度。完成标记只确认计算完整，低密度或疑似相分离应结合构型和轨迹另行评估。

## 可选 full

`analyze_case.py CASE --profile full --backend cuda` 调用原 [m2.8 核心](../scripts/PyKernel_261123_m2_7/compute_dynamics.py)，包括多 q、MSD、ACF、结构、配位及相关分析。结果为 analysis/full/data.pkl，文件结构与 standard 不同。原归档批处理入口 analyze_m28.py 专用于已有 XYMD 归档格式。不要载入来源不可信的 PKL。全量模型映射、内存、显存和临时空间开销较高，先用代表体系验证。
