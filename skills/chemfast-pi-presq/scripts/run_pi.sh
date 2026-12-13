#!/usr/bin/env bash
# Build one case from the generated ChemFAST configuration and run PreSQ.
set -euo pipefail
skill=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
case_dir=$(cd -- "${1:?Usage: run_pi.sh CASE_DIR VISIBLE_GPU CPU_THREADS}" && pwd)
gpu=${2:?Provide a visible GPU index}
threads=${3:?Provide a CPU thread count}
pygamd=${PYGAMD_PYTHON:-$(command -v python)}
maxwarn=${PRESQ_MAXWARN:-10}
flags=(-ntmpi 1 -ntomp "$threads" -gpu_id "$gpu")

test -s "$case_dir/config.json"
upstream=${PRESQ_HOME:?Set PRESQ_HOME to the pinned PreSQ checkout}
test "$(git -C "$upstream" rev-parse HEAD)" = "$(cat "$skill/assets/upstream-revision.txt")"
python -c 'import MDAnalysis, numpy, scipy, numba, matplotlib, tqdm, rdkit'
cd -- "$case_dir"
exec 8> .pi.lock
flock -n 8 || { echo "This PI case is already running" >&2; exit 2; }
mkdir -p logs

if [[ ! -s .pi_prepared ]]; then
    for existing in cg aa packed pre presq; do
        if [[ -e "$existing" ]]; then
            echo "Partial build at $existing. Retain it and retry in a fresh directory with the same config." >&2
            exit 2
        fi
    done
    echo "Preparing reactive CG model in $case_dir"
    chemfast prepare_cg --name "$case_dir" --json "$case_dir/config.json" >logs/prepare_cg.log 2>&1
    (
        cd cg
        "$pygamd" run_pygamd_polymerization.py initial.xml cg_parameters.json "--gpu=$gpu"
    ) >logs/cg_polymerization.log 2>&1
    test -s cg/reaction_final.xml
    test -s cg/reaction_path.txt
    chemfast reconstruct_aa --name "$case_dir" >logs/reconstruct_aa.log 2>&1
    mkdir packed pre
    chemfast density_optimization --sdf_in aa/atomistic.sdf --sdf_out packed/optimized.sdf \
        --work-dir packed/work --pygamd_bin "$pygamd" --gpu_id "$gpu" --density 0.8 >logs/packing.log 2>&1
    python "$skill/scripts/sdf2gro.py" packed/optimized.sdf packed/optimized.gro \
        --reference-sdf aa/atomistic.sdf --reference-gro aa/system.gro >logs/sdf2gro.log 2>&1
    (
        cd pre
        gmx grompp -f "$skill/assets/mdp/em.mdp" -c ../packed/optimized.gro -p ../aa/system.top -o em -maxwarn "$maxwarn"
        gmx mdrun -deffnm em "${flags[@]}"
        gmx grompp -f "$skill/assets/mdp/eq_try.mdp" -c em.gro -p ../aa/system.top -o eq -maxwarn "$maxwarn"
        gmx mdrun -deffnm eq "${flags[@]}"
    ) >logs/atomistic_initialization.log 2>&1
    mkdir -p presq/Run_Data
    cp pre/eq.gro presq/Run_Data/ini.gro
    cp aa/system.top presq/Run_Data/topol.top
    cp aa/*.itp presq/Run_Data/
    cp "${PRESQ_MDP:-$skill/assets/model.mdp}" presq/Run_Data/model.mdp
    printf 'complete\n' > .pi_prepared
fi

exec bash "$skill/scripts/run_presq.sh" "$case_dir/presq" "$gpu" "$threads"
