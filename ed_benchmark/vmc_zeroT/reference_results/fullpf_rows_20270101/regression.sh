#!/usr/bin/env bash
# Run the PF, symmetry and workflow regression groups in separate processes.
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
export MALLOC_ARENA_MAX=2 MALLOC_TRIM_THRESHOLD_=524288
cd "$(dirname "$0")/../../../.."

run_tests() {
    python -m pytest -q --tb=short "$@"
}

run_tests tests/test_fullpf_columns.py tests/test_fullpf_sweep.py
run_tests tests/test_unrestricted_sectors.py tests/test_unrestricted_supercell.py \
    tests/test_unrestricted_fermi.py tests/test_unrestricted_geometry.py
run_tests tests/test_fullpf_vap.py
run_tests tests/test_fullpf_sector_fast.py
run_tests tests/test_fullpf_production.py
run_tests tests/test_unrestricted_directional_scan.py tests/test_unrestricted_resume.py \
    tests/test_unrestricted_schedule.py tests/test_unrestricted_shell_grid.py
run_tests tests/test_unrestricted_compiled.py tests/test_unrestricted_fast_updates.py \
    tests/test_unrestricted_fused_measurements.py tests/test_unrestricted_optimization.py
run_tests tests/test_unrestricted_joint.py tests/test_unrestricted_mixed_order.py \
    tests/test_unrestricted_pair_updates.py
run_tests tests/test_unrestricted_sr.py tests/test_unrestricted_vmc.py
run_tests tests/test_periodic72*.py
run_tests tests/test_slater72_fullpf_workflow.py

cd ed_benchmark/vmc_zeroT
for file in test_fullpf*.py test_gauge_vmc*.py test_vmc_screen_commuted.py; do
    if grep -q '^def test_' "$file"; then
        run_tests "$file"
    elif grep -q '__main__' "$file"; then
        python -u "$file"
    fi
done
