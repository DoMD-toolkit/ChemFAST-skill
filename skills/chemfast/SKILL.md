---
name: chemfast
description: Start here for ChemFAST. Choose the right workflow for environment checks, polymer model building, high-throughput molecular dynamics, polyimide glass transitions, progress or property analysis.
metadata:
  version: "1.0.0"
---

# ChemFAST

Use the user's language. Answer the requested question first. If asked whether ChemFAST is available, distinguish a loaded skill from a working compute environment. Briefly list the available tasks. Do not probe machines or start a job just to demonstrate availability.

## Choose one next step

Read the matching sibling skill before acting. Follow paths relative to that skill's actual directory. If a sibling is absent, identify the missing package. Never guess a structure, host or allocation.

| Request | Next step | Stop at |
|---|---|---|
| Check a machine, inspect a GPU, verify SSH or check software | [Environment setup](../chemfast-setup/SKILL.md), inventory | Findings and unchecked items |
| Configure nodes or validate a supplied configuration | [Environment setup](../chemfast-setup/SKILL.md), configuration | Requested files and checks |
| Explain a PSMILES or show its structure | [Polymer MD](../chemfast-polymer-md/SKILL.md), inspect the input | Repeat unit, H-capped trimer and chemistry summary |
| Check inputs or plan a batch | Polymer MD, validate or plan | Counts, GPU assignments and storage |
| Build models only | Polymer MD, `model` | Minimized coordinates, topology and model preview |
| Run a stability screen | Polymer MD, `screen` | 400 K for 100 ps and a verdict |
| Simulate polymers and calculate properties | Polymer MD, `standard` by default | Four-temperature results |
| Analyze completed trajectories or check progress | Polymer MD, analysis or status only | Results or progress snapshot |
| Prepare polyimides or estimate Tg | [Polyimide PreSQ](../chemfast-pi-presq/SKILL.md) | Only the requested preparation, simulation or fit |

**Check locally by default.** For an environment test with no remote target, inspect the current terminal's machine. Do not ask for a server or look up SSH aliases. If the user requests a remote check without naming the host, ask for the target. On macOS, explain that the PyGAMD CUDA modules used here have no native macOS build. Keep local inspection available.

**Inspection ends with a report.** SSH access, available GPUs and example files never imply a request to run a simulation. For “test this node” with no explicit request to simulate, start with the read-only inventory. Only launch modeling, screening, production or PreSQ when the user requests that work. Only install software, change configuration, retry jobs or delete outputs within the requested scope.

When a user provides a PSMILES, tell them in their language that H replaces the two outermost `*` sites by default and internal sites form inter-unit bonds. For “model this”, stop after minimization. Follow the polymer skill's instructions to return and display the model preview. Never predict runtime or completion times. Physical simulation lengths in ps and ns are part of the protocol.

If the goal is clear, proceed without a menu. Otherwise ask about the desired result in plain language. Explain what will run, on which resources and what will be saved. For progress requests, report observed state, distinguish failed and pending jobs, and only promise notifications when a persistent monitor has actually been configured.
