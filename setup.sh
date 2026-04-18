#!/usr/bin/env bash
# setup.sh — create virtual environment and install all dependencies
# Usage:  bash setup.sh
# After:  source venv/bin/activate
#         python abc_rejection.py

set -e   # exit on first error

PYTHON=${PYTHON:-python3}
VENV_DIR="venv"

echo "========================================"
echo "  SBI Epidemic Model — Environment Setup"
echo "========================================"
echo ""

# ── 1. Check Python version ──────────────────────────────────────────────────
echo "Checking Python version..."
$PYTHON --version
PYVER=$($PYTHON -c "import sys; print(sys.version_info.minor)")
if [ "$PYVER" -lt 9 ]; then
    echo "ERROR: Python 3.9+ required (found 3.$PYVER)"
    exit 1
fi
echo "OK"
echo ""

# ── 2. Create virtual environment ────────────────────────────────────────────
if [ -d "$VENV_DIR" ]; then
    echo "Virtual environment '$VENV_DIR' already exists — skipping creation."
    echo "To recreate it: rm -rf $VENV_DIR && bash setup.sh"
else
    echo "Creating virtual environment in ./$VENV_DIR ..."
    $PYTHON -m venv $VENV_DIR
    echo "Done."
fi
echo ""

# ── 3. Activate and upgrade pip ──────────────────────────────────────────────
echo "Activating virtual environment..."
# shellcheck source=/dev/null
source $VENV_DIR/bin/activate

echo "Upgrading pip..."
pip install --upgrade pip --quiet
echo ""

# ── 4. Install packages ───────────────────────────────────────────────────────
echo "Installing packages..."
echo ""

pip install \
    numpy>=1.24 \
    scipy>=1.10 \
    pandas>=2.0 \
    matplotlib>=3.7 \
    numba>=0.57 \
    tqdm \
    --quiet

echo ""
echo "Installed packages:"
pip show numpy scipy pandas matplotlib numba tqdm \
    | grep -E "^(Name|Version):" \
    | paste - - \
    | awk '{printf "  %-15s %s\n", $2, $4}'

# ── 5. Warm up Numba JIT cache ───────────────────────────────────────────────
echo ""
echo "Pre-compiling Numba JIT (takes ~5-10s, only needed once)..."
python -c "from simulator_fast import warmup; warmup()"

# ── 6. Quick smoke test ──────────────────────────────────────────────────────
echo ""
echo "Running smoke test..."
python - << 'EOF'
import numpy as np
from simulator_fast import simulate
inf, rew, deg = simulate(beta=0.2, gamma=0.05, rho=0.5, rng=np.random.default_rng(0))
assert inf.shape == (201,), "Wrong infected shape"
assert rew.shape == (201,), "Wrong rewire shape"
assert deg.shape == (31,),  "Wrong degree shape"
assert 0 < inf.max() <= 1,  "Infected fraction out of range"
print(f"  Smoke test passed. Peak infected: {inf.max():.3f}")
EOF

# ── 7. Done ──────────────────────────────────────────────────────────────────
echo ""
echo "========================================"
echo "  Setup complete!"
echo "========================================"
echo ""
echo "To activate the environment in future sessions:"
echo "  source $VENV_DIR/bin/activate"
echo ""
echo "To run the project:"
echo "  python abc_rejection.py            # Part 2: Rejection ABC"
echo "  python summary_stats_analysis.py   # Part 3: Summary stats analysis"
echo ""
