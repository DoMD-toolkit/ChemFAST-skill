# ChemFAST Skills · v1.0.0 · 独立配置版

安装 [chemfast-setup](skills/chemfast-setup/SKILL.md) 统一配置本机和 SSH 直连节点。然后按需安装 [chemfast-polymer-md](skills/chemfast-polymer-md/SKILL.md) 或 [chemfast-pi-presq](skills/chemfast-pi-presq/SKILL.md)。已有可用环境时，可单独安装一个科学 Skill，按它的环境说明手动加载执行环境。

每个技能目录须直接包含 SKILL.md。解压后将所选目录放入项目的 `.agents/skills/`。同一环境的两个科学 Skill 可共用节点清单。科学 Skill 与内置配置版同名，选择一版安装即可。软件、力场库、CUDA 驱动和 SSH 连接权限需在实际执行节点具备。

## 初次对话示例

> 用 $chemfast-setup 检查我已配置的 SSH 别名 gpu-a，找出 ChemFAST 和 PyGAMD 环境。只用 GPU 1，先核对 CPU 和磁盘预算，不提交作业。

> 用 $chemfast-polymer-md 读取项目的 nodes.json，校验示例并规划任务，只生成分区表。

> 用 $chemfast-pi-presq 检查给定二胺与二酸酐，生成 PI 配置。先告诉我反应位点和选峰规则。

## 运行与审查

智能体在已校验的执行节点加载自己生成的环境文件，按科学 Skill 的 SKILL.md 运行脚本。两版使用相同的模拟和分析代码。检查结果时区分建模、模拟完成、数据可用与科学适用性。节点配置和 env 文件仅留在用户工作目录。

从仓库根目录执行 `python tests/check_workflows.py` 运行离线测试，需要两个分析环境的依赖。模拟阶段使用命令替身，轨迹指标与拟合使用合成数据。尚需在目标 Linux 节点验证实际 GPU 流程。公开发布前核对上游授权。
