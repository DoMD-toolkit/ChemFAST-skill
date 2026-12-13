---
name: chemfast-polymer-md
description: 以双端 PSMILES 为输入，使用 ChemFAST 和 PyGAMD 批量构建线性均聚物十聚体，运行 GROMACS 致密 EM、400 K 预平衡筛查、33 ns 升温模拟与四温度性质分析。用于聚合物建模、批量 MD、RDF、FFV、Fq、密度、Rg 和 S(q)，也可单独分析本流程已完成的轨迹。
metadata:
  version: "1.0.0"
---

# 线性聚合物建模与四温度 MD

先确认用户要准备输入、仅试跑、完整模拟，还是只分析现有结果。只请求方案或估算时止于准备。命令里的 `S` 是本 SKILL.md 所在目录的绝对路径，在独立工作目录运行。已明确的设置直接用，缺少实际单体、计算资源或关键化学信息时询问。不要根据名称编造 PSMILES、替换端基或改变立体化学。

有 $chemfast-setup 时可复用它校验的节点清单和环境文件，在对应目标机 source 自己刚生成的 env 文件。也可以按下方说明直接手动配置 Linux 环境，设置 PATH、PYGAMD_PYTHON，PI 另设 PRESQ_HOME。只配置环境时不启动模拟。

## 1. 环境与资源

按[环境检查](references/environment.md)核对 Linux、ChemFAST 完整参数库、PyGAMD、CUDA 版 GROMACS、Python 分析依赖及可用空间。只用用户分配的 GPU 和 CPU。新环境先验证一个代表体系。后面的命令假设用户已分配 GPU 0 和 8 个线程，PyGAMD 与 ChemFAST 共用环境。分环境时给单体系命令增加 `--pygamd-python /绝对路径/python`。

## 2. 输入和建模范围

按[样例](assets/examples.csv)准备唯一的 mol_id 和有序 smiles，可附 primary_family 与 repeat_atoms。仅支持连通、恰有两个末端单键星号的线性单体，Au、Ag 为内部标记。按输入顺序生成 H–(C)₈–T，每链 10 个重复单元，调整链数使体系接近 20000 原子。支化、交联、混合单体或非单键连接需要另定规则。查看[建模细节与质量检查](references/protocol.md)。

只检查输入时，在有 RDKit 的 Python 环境执行下面的命令。它会报告链数与预计原子数，无需节点配置，不启动模拟。替换 --tasks 路径即可验证用户清单。

```bash
python "$S/scripts/nodes.py" validate --tasks "$S/assets/examples.csv"
```

## 3. 单体系执行

```bash
python "$S/scripts/run_system.py" --mol-id PE_DEMO --smiles '*CC*' \
  --out-dir runs/PE_DEMO --gpu 0 --threads 8
```

默认 standard。只做建模和短筛时追加 `--profile screen`。用户明确需要全量 m2.8 时使用 `--profile full`。每次建模使用新目录。固定顺序如下。

1. 生成有序 CG 链，PyGAMD 松弛，ChemFAST 重建 AA、致密化并检查原子顺序和拓扑，运行 EM。
2. 从 `evaluation/em/em0.gro` 单独运行 400 K、100 ps。核对 100000 步及终点构型，失败即停。
3. 重新读取同一份致密 EM，重新生成 400 K 速度。0–5 ns 保持 400 K，5–15 ns 线性升到 600 K，15–25 ns 保持 600 K。随后按[八段参数](assets/production/stages.json)完成 600、800、900、1000 K 各 1 ns 采样和段间升温。短筛时间另计。
4. 逐温度检查恒温段 100–1000 ps 完整性，执行[分析定义](references/analysis.md)中的默认六项。主流程分析使用 CUDA。

## 4. 批量执行

复制并填写[节点配置](assets/nodes.example.json)，按实际 hostname、程序路径、磁盘预留、每体系预算、容量和互斥的 GPU/CPU 组配置。先以试点峰值校准空间，至少留两个可用逻辑 CPU。单机只写一个节点。下列计划只分配任务，脚本不自行 SSH。

```bash
python "$S/scripts/nodes.py" plan --nodes nodes.json --tasks polymers.csv --out assignments
# 将对应分区和本 Skill 放到各执行节点，在匹配主机上运行
python "$S/scripts/nodes.py" local assignments/node-a --check
python "$S/scripts/nodes.py" local assignments/node-a
python "$S/scripts/nodes.py" local assignments/node-a --status
```

批量默认 standard，每卡串行，各卡并行。若继承 CUDA_VISIBLE_DEVICES，节点模式需要授权列表使用 GPU UUID。核对 `runs/summary.csv` 与 `runs/<mol_id>/<时间戳>/result.json`，分别报告建模、短筛、生产、分析和待跑数。遇到磁盘预留停发时保留原分区。仅在原因修复后对原分区用 `--retry` 新建尝试，保留既有记录。

## 5. 结果与单独分析

生产成功且仅分析失败时，直接对原案例目录运行以下命令，可在有足够内存的 CPU 上执行。该命令单独写分析结果，原运行记录保留。

```bash
python "$S/scripts/analyze_case.py" runs/PE_DEMO --backend cpu --threads 4
```

以 `analysis/standard/complete.json`、四份 NPZ 和 `properties.csv` 为准。单独做全量分析可追加 `--profile full`，生成 `analysis/full/data.pkl` 和完成标记。缺帧、映射错误、参数不支持时报告体系 ID、阶段、原始日志和失败原因。不要擅自放宽阈值、删除轨迹或把流程跑通表述为物理平衡。
