---
name: chemfast-pi-presq
description: 用二胺、二酸酐 SMILES 和缩聚 SMARTS 批量构建聚酰亚胺 PI，或从已准备的全原子体系运行 PreSQ。适用于 ChemFAST 反应建模、800 K 起始试探、全原子 S(q) 自动选峰、弛豫时间分析、VFT 拟合玻璃化转变温度 Tg 及 T₀。
metadata:
  version: "1.0.0"
---

# 聚酰亚胺反应建模与 PreSQ

先区分准备输入、单体系、批量、已有 AA 构型和只做结果拟合。根据用户请求执行对应阶段。以本 SKILL.md 所在目录的绝对路径为 `S`，在独立工作目录运行。使用本包脚本和[固定协议](references/protocol.md)。未提供单体或反应位点存在歧义时，先向用户确认。

有 $chemfast-setup 时可复用它校验的节点清单和环境文件，在对应目标机 source 自己刚生成的 env 文件。也可以按下方说明直接手动配置 Linux 环境，设置 PATH、PYGAMD_PYTHON，PI 另设 PRESQ_HOME。只配置环境时不启动模拟。

## 1. 环境配置

参照[依赖检查](references/environment.md)准备 Linux、ChemFAST 完整资源、PyGAMD、CUDA GROMACS 和分析依赖。首次获取上游时执行以下命令。已有源码时核对固定提交并设置 PRESQ_HOME。

```bash
git clone https://github.com/myronli764/Auto_PreSQ_Tg_calculation.git
export PRESQ_HOME="$PWD/Auto_PreSQ_Tg_calculation"
git -C "$PRESQ_HOME" checkout --detach "$(cat "$S/assets/upstream-revision.txt")"
```

执行器只在案例目录提取并修补指定文件。PyGAMD 使用独立环境时导出 `PYGAMD_PYTHON` 绝对路径。

## 2. 节点配置

本机有 Linux、CUDA 和完整依赖时直接运行，无需 SSH。示例使用一张可见 GPU 和 8 个线程。若只开放某一张物理卡，例如 `CUDA_VISIBLE_DEVICES=2`，进程内传 GPU 0。多节点按 mol_id 划为互斥清单，每个卡位准备一个新目录，在目标节点用 `taskset -c` 绑定各自分配的 CPU。不要对同一批目录启动多个卡位。没有 CUDA 时仅准备清单、生成配置或拟合已有数据。

## 3. 输入单体

按[案例表](assets/pi_examples.csv)填写 mol_id、diamine_smiles、dianhydride_smiles、condensation_smarts、monomers_per_type。最后一列为每种单体的投料数，示例各 128 个。等摩尔投料不保证最终链长。准备命令只写配置。

```bash
python "$S/scripts/prepare_pi_jobs.py" "$S/assets/pi_examples.csv" runs/pi
```

## 4. SMARTS 规则

清单中的反应物模板顺序是二酸酐在前、二胺在后，首产物为保留的环状酰亚胺。脚本检查两种单体各命中两个位点、反应模板、首产物连通性及新生酰亚胺，再写入正反两种顺序。核对[原子映射和边界](references/protocol.md)。多官能团、保护基、竞争反应或不匹配的规则需人工判断，保留原始输入及报错。

## 5. 模拟流程

在已分配资源上先验证一个案例。第二条命令用于批量运行，同一分区内逐个执行。

```bash
bash "$S/scripts/run_pi.sh" runs/pi/PI_ODPA_ODA 0 8
bash "$S/scripts/run_pi_batch.sh" runs/pi 0 8
```

ChemFAST 反应 CG → PyGAMD 聚合 → AA 重建与致密化 → EM 和 1000 K 初始化 → **800 K 首次试探**。在首次试探采样轨迹上用全原子 S(q) 选取 5–20 nm⁻¹ 内最高内峰，后续每个温度使用该体系同一个 q 计算全原子 Fq。无唯一内峰则报告并停止。核对反应转化与链长后再扩大批量。

已有 AA 输入时，按协议准备 `CASE/Run_Data`，直接执行 `bash "$S/scripts/run_presq.sh" CASE 0 8`。只恢复可信、完整窗口的检查点。保留失败目录，避免混用不同模型、q 或试探方案。

## 6. 结果采集

从每个案例的 `presq/` 读取 `Run_Data/sq_800K.csv`、`Run_Data/peak.json`、`presq_checkpoint.env`、`results/temperature_tau.csv` 与 `results/tg.json`。仅重新拟合时，先确认 CURRENT_STEP=5，再运行 `python "$S/scripts/fit_tg.py" CASE/Run_Data CASE/results`，CASE 指含 Run_Data 的目录。

批次汇总见 `pi_summary.tsv`。报告体系、q、有效点数、温区、拟合残差、**τ = 100 s 时的 Tg（K 和 °C）**、单列的 VFT 发散温度 T₀（K）和失败阶段。Tg 属于外推值。未达到 1/e、窗口不全、拟合触边或旧版 T₀ 结果均不得当作成功 Tg。
