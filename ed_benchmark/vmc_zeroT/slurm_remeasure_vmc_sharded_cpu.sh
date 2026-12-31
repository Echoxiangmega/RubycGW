#!/bin/bash
#SBATCH -J vmc-remeasure-shard
#SBATCH --array=0-3
#SBATCH --cpus-per-task=3
#SBATCH --nodes=1
#SBATCH --partition=C064M0256G
#SBATCH --qos=low
#SBATCH --output=logs/vmc_remeasure_shard_%A_%a.log
set -euo pipefail
cd "${REPO:-$PWD}"
: "${PLAN_PATH:?Set PLAN_PATH to frozen candidate plan}"
: "${OUT_ROOT:=results/vmc_remeasure_sharded}"
shards="${SHARDS:-4}"; samples="${EVAL_SAMPLES:-262144}"; chains="${CHAINS:-32}"; chunk="${CHUNK_SAMPLES:-8192}"
if (( shards<2 || samples%shards || chains%shards || chunk%shards || chains/shards<1 || samples%chains || chunk%chains ));then
    echo 'SHARDS must divide total EVAL_SAMPLES, CHAINS and CHUNK_SAMPLES; complete chain frames required' >&2;exit 2
fi
if [[ "${MEASURE_ORDERS:-0}" == 1 ]];then echo 'This script shards energy only, not order measurements' >&2;exit 2;fi
task="${SLURM_ARRAY_TASK_ID:-0}"
candidate=$((task/shards));shard=$((task%shards))
printf -v name 'shard_%04d' "$shard"
export PLAN_PATH OUT_ROOT="$OUT_ROOT/$name"
export EVAL_SAMPLES=$((samples/shards)) CHAINS=$((chains/shards)) CHUNK_SAMPLES=$((chunk/shards))
# This base seed offset is independently hashed with the physical candidate.
# The merge checks actual RNG seeds and checkpoint states for duplicates.
export EVAL_RNG_SEED=$((${EVAL_RNG_SEED:-921033}+shard))
export SLURM_ARRAY_TASK_ID="$candidate"
exec bash ed_benchmark/vmc_zeroT/slurm_remeasure_vmc_competitors_cpu.sh
