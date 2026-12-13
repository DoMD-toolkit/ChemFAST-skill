# 通过对话配置执行环境

用户可直接说“在本机配置 ChemFAST 和 PyGAMD，检查到能跑为止，先不要提交”或“用我已有的 SSH 别名 gpu-a，只用分配给我的 GPU 1 和 CPU 8–15，工作目录是 /work/myproject”。智能体负责下面的操作。没有终端工具的聊天应用只能提供说明，无法探测或配置机器。

## 一、发现计算环境

1. 确认执行地点。本机指运行模拟的 Linux 主机。桌面智能体可以通过已有 SSH 别名在远端操作。只访问用户指定的主机，不扫描网段。没有现成连接时询问别名或登录节点，不要求用户把私钥或密码粘到对话。仅支持本地执行或允许直接启动计算的 SSH 节点。
2. 在目标工作盘执行下面的检查。可以先在控制端执行 python site_check.py --ssh gpu-a 探测指定 SSH 别名，远端须有 python3。该模式读取登录目录的磁盘信息。正式验证前将本 Skill 放到授权的节点或共享盘，再切到目标工作目录检查实际空间。S 指当前 Skill 的绝对路径。
   
```bash
python3 "$S/scripts/site_check.py"
command -v conda >/dev/null && conda env list
```

3. 从 PATH、已激活的环境、用户给出的安装目录和 Conda 列表定位程序。分别用候选解释器执行[导入检查](environment.md)，不按环境名猜测。需要 module 或 conda activate 时，记录站点提供的加载命令，执行前在同一 shell 重放。磁盘余量和 GPU 显存只是服务状态。确认用户允许的计算节点、卡、CPU、工作目录和空间预算。
4. 缺少依赖时列出检查失败的命令和缺失项。用户只要求检查时在此报告。用户要求安装时按可用的 ChemFAST 完整发行包、PyGAMD 版本和站点工具链操作，优先独立环境，避免覆盖可用环境。无法访问专用力场文件或 GPU 时，明示相应环节未验证。

## 二、记录与验证

由智能体在用户项目的私有工作目录生成 nodes.json，参照[配置模板](../assets/nodes.example.json)。同一项目两套 Skill 可共用这一份。只写已确认的值，模板中的节点、路径和容量是示例。不要把账号密钥写进配置或仓库。

| 字段 | 来源与约束 |
|---|---|
| nodes 下的键 | 便于识别的节点别名，建议对应已有 SSH 别名，本机可用 local |
| hostname | 计算节点实际 hostname，可与别名不同 |
| chemfast_python | 能导入 chemfast 的 Python 绝对路径。PI 还需同目录的 python 和 chemfast 命令 |
| pygamd_python | 能导入 poetry.molgen、cu_gala、numerical 的 Python 绝对路径。可以和上一项相同 |
| gmx | 支持 CUDA 和 thread-MPI 的 gmx 绝对路径 |
| presq_home | PI 所需固定版本 Git checkout 的绝对路径，线性聚合物可省略 |
| slots | 每一组包含一张获准使用的 GPU 和不与其他组重叠的逻辑 CPU 编号。本机与多机都按实际授权填写 |
| reserve_bytes、bytes_per_system、capacity | 静态分区使用的预留字节、单体系峰值预算、分配上限。新环境先试点测量 |

在目标节点选择对应别名并校验。只配置环境时到这里结束，报告已核对、缺失、仍需试点的项目和配置文件位置。

```bash
python3 "$S/scripts/site_check.py" --nodes nodes.json --node node-a --workflow both --write-env node-a.env
```

这个命令检查主机、路径、Python 导入、GROMACS 构建及所选流程的依赖（--workflow 可选 polymer、pi 或 both）。通过后，在同一台机器执行 source ./node-a.env，仅加载本次校验产生的可信文件。该文件只设置 PATH、PYGAMD_PYTHON 和 PI 所需的 PRESQ_HOME。文件已存在时选新文件名。仅检查时省略 --write-env 和加载步骤。用 command -v python、chemfast、gmx 验证与记录一致。单体系 PSMILES 命令传入 --pygamd-python "$PYGAMD_PYTHON" 和 --gmx 对应路径。静态批处理按 SKILL.md 的节点流程执行。

## 三、执行资源

- **本地工作站**。同一 shell 加载依赖、选择获准卡位并在工作目录运行。GPU 物理编号和屏蔽后的局部编号不同。PI 若只暴露一个卡位，传可见编号 0。PSMILES 直接传入继承掩码中对应的值。
- **SSH 直连**。智能体通过用户给出的各个 SSH 别名进入执行节点，在目标目录用上面的配置检查，给每个分区一份清单和独立输出目录。一次只给一个节点分配同一 ID。没有共享盘时核对输入和输出的校验和。--ssh 仅执行只读探测。文件传输及启动命令由智能体按用户授权另行执行。

遇到节点、环境版本、GPU 授权或工作路径变化时重新检查。软件导入、进程成功和物理结果可信需要分别报告。
