#!/usr/bin/env bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
PYTHON=${PYTHON:-python3}

echo "=== [1/8] Checking optimization-flag refusal ==="
if "$PYTHON" -O scripts/prove_theorem_1.py >/dev/null 2>&1; then
  echo "ERROR: -O was not refused"; exit 1
fi
if PYTHONOPTIMIZE=1 "$PYTHON" scripts/prove_theorem_1.py >/dev/null 2>&1; then
  echo "ERROR: PYTHONOPTIMIZE=1 was not refused"; exit 1
fi

echo "=== [2/8] Theorem 1 (SymPy + 80-dps Arb/mpmath) ==="
"$PYTHON" -B scripts/prove_theorem_1.py

echo "=== [3/8] Theorem 2 (Exact N=2 continuum + No-Go theorem) ==="
"$PYTHON" -B scripts/prove_theorem_2.py

echo "=== [4/8] Compile ISO C++17 engines (-std=c++17 -O2 -Wall -Wextra -Werror) ==="
g++ -std=c++17 -O2 -Wall -Wextra -Werror src/split_ll_ed.cpp -o split_ll_ed
g++ -std=c++17 -O2 -Wall -Wextra -Werror src/split_ll_bethe.cpp -o split_ll_bethe

echo "=== [5/8] Run ISO C++17 ED & Bethe ansatz engines ==="
./split_ll_ed data/results_ed.json
./split_ll_bethe data/results_cpp.json

echo "=== [6/8] Cross-check & dynamic primary-source literature audit ==="
"$PYTHON" -B scripts/verify_cross.py
"$PYTHON" -B scripts/audit_literature.py

echo "=== [7/8] 35-test adversarial tamper suite & SHA-256 manifest ==="
"$PYTHON" -B scripts/check_manifest.py verify
"$PYTHON" -B scripts/tamper_tests.py

echo "=== [8/8] Repository hygiene check ==="
"$PYTHON" -B scripts/check_hygiene.py
echo "VERIFY_ALL=PASS"
