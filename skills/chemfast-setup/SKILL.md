---
name: chemfast-setup
description: 配置 ChemFAST、PyGAMD 和 GROMACS 的 Linux 本机或 SSH 直连多机环境。用于探测软件、确认 GPU 与 CPU 授权、规划磁盘、生成可共用的 nodes.json，检查线性聚合物 MD 和聚酰亚胺 PreSQ 所需依赖。仅做环境配置和验证时使用。
metadata:
  version: "1.0.0"
---

# ChemFAST 计算环境配置

本 Skill 可以单独安装。配置范围限本机或用户指定的 SSH 直连计算节点。只做环境准备，不提交 MD。把 S 设为当前 SKILL.md 所在目录的绝对路径。

1. 确认用户要运行的流程。线性 PSMILES 选 `polymer`，PI 选 `pi`，同一环境跑两者选 `both`。不同环境在不同工作目录保存各自的节点配置。
2. 按[配置说明](references/setup.md)运行只读探测，优先复用已安装环境。使用用户指定的工作盘，确认可用 CPU、GPU、每体系预算及需要预留的磁盘空间。用户只想了解当前机器时，到此汇报。
3. 检查[环境依赖](references/environment.md)。PI 使用[指定提交](assets/upstream-revision.txt)的 Auto_PreSQ_Tg_calculation checkout。若缺软件，先列明缺项和兼容性。用户授权安装后再按站点规范补齐。没有授权的安装介质、力场和登录权限时明确说明。
4. 依据[配置模板](assets/nodes.example.json)由智能体写入工作目录的 nodes.json。多个节点使用不同键。路径为节点本地绝对路径，条目不能含口令、私钥或访问令牌。已存在配置时保留用户原值，仅调整用户指定的部分。
5. 在每台目标节点的工作目录做最终校验。根据第 1 步选择 workflow。下列命令假定检查两套依赖。

```bash
python3 "$S/scripts/site_check.py" --nodes nodes.json --node node-a --workflow both --write-env node-a.env
```

只读取自己刚生成的 env。回报每台主机的软件路径、检查结果、可用资源和未验证项，并给出配置与 env 文件位置。需要继续建模时，将已确认的配置交给 `$chemfast-polymer-md` 或 `$chemfast-pi-presq`。它们可以单独安装。若用户尚未要求模拟，停在这里。
