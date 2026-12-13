#!/usr/bin/env bash
# Run the pinned author's PreSQ workflow with its portable integration patch.
set -euo pipefail
skill=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
case_dir=$(cd -- "${1:?Usage: run_presq.sh CASE_DIR VISIBLE_GPU CPU_THREADS}" && pwd)
gpu=${2:?Provide a GPU index within CUDA_VISIBLE_DEVICES}
threads=${3:?Provide a CPU thread count}
upstream=${PRESQ_HOME:?Set PRESQ_HOME to the pinned Auto_PreSQ_Tg_calculation checkout}
commit=$(cat "$skill/assets/upstream-revision.txt")

for input in ini.gro topol.top model.mdp; do
    test -s "$case_dir/Run_Data/$input"
done
test "$(git -C "$upstream" rev-parse HEAD)" = "$commit"
python -c 'import MDAnalysis, numpy, scipy, numba, matplotlib, tqdm'
cd -- "$case_dir"
exec 9> .presq.lock
flock -n 9 || { echo "This PreSQ case is already running" >&2; exit 2; }

if [[ ! -f .presq_workflow ]]; then
    test ! -e Auto_Tg_v1.2.sh
    test ! -e PyKernel
    git -C "$upstream" archive "$commit" Auto_Tg_v1.2.sh \
        PyKernel/CatInfo.py PyKernel/CheckComplete.py PyKernel/CompareTaute.py \
        PyKernel/FqJudge.py PyKernel/GetIniMdp.py \
        PyKernel/GetIniSamMdp.py PyKernel/GetLinearAnneal.py PyKernel/GetRunMdp.py \
        PyKernel/Int2Float.py PyKernel/QuickAnneal.py PyKernel/VFT_fit.py \
        PyKernel/Winconfi.py PyKernel/in_sca.py | tar -x
    sed -i 's/\r$//' Auto_Tg_v1.2.sh PyKernel/*.py
    patch --batch -p1 < "$skill/assets/presq-portable.patch"
    printf '%s\n' "$commit" > .presq_workflow
fi

export OMP_NUM_THREADS="$threads" NUMBA_NUM_THREADS="$threads" OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg
export PRESQ_START_K=800 PRESQ_PEAK_SCRIPT="$skill/scripts/choose_q.py"
unset PRESQ_Q_NM_INV
protocol=$(printf 'upstream=%s\nstart_k=800\nq=all-atom-peak-5-20\ntg_target_s=100\n' "$commit")
if [[ -e .presq_workflow && $(cat .presq_workflow) != "$commit" ]]; then
    echo "PreSQ version mismatch" >&2
    exit 2
fi
if [[ -f presq_checkpoint.env ]]; then
    test -s protocol.env
    PRESQ_Q_NM_INV=$(python "$PRESQ_PEAK_SCRIPT" --resume Run_Data)
    export PRESQ_Q_NM_INV
fi
if [[ -e protocol.env && $(cat protocol.env) != "$protocol" ]]; then
    echo "PreSQ settings changed. Use a fresh case directory for a new protocol." >&2
    exit 2
fi
printf '%s\n' "$protocol" > protocol.env
# Also update the local reader when resuming a v1.0.0 case. Preserve the old copy.
if ! cmp -s "$skill/scripts/EquilibriumJudge.py" PyKernel/EquilibriumJudge.py; then
    cp --backup=numbered "$skill/scripts/EquilibriumJudge.py" PyKernel/EquilibriumJudge.py
fi
bash Auto_Tg_v1.2.sh "$gpu" "$threads" 0 >>presq.log 2>&1
grep -qx 'CURRENT_STEP=5' presq_checkpoint.env
python "$skill/scripts/fit_tg.py" Run_Data results >>presq.log 2>&1
printf '%s\n' "$case_dir/results/tg.json"
