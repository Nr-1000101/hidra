#!/bin/bash
# One-time setup on a LUMI login node (see lumi/README.md, step 3):
#   1. venv with rdkit/selfies/h5py on top of the LUMI AI Factory PyTorch (ROCm) container,
#      constrained so pip can never replace the container's torch/numpy;
#   2. checks that torch is the HIP build;
#   3. checks that every package imports (tblite: GFN2-xTB energies of the RL fine-tune, rl.py).
# Re-running it on an existing venv only adds missing packages.
# Usage: bash lumi/setup.sh   (from anywhere; edit lumi/env.sh first)
set -euo pipefail
source "$(dirname "$0")/env.sh"

echo "project:   ${HIDRA_PROJECT}"
echo "container: ${HIDRA_SIF}"
echo "venv:      ${HIDRA_VENV}"

singularity exec "${HIDRA_SIF}" bash -c "
    set -e
    python -m venv --system-site-packages '${HIDRA_VENV}'
    source '${HIDRA_VENV}/bin/activate'
    # pin by importing: pip freeze lists the container's torch as 'torch @ file://...', not 'torch=='
    python -c 'import torch, numpy; print(\"torch==\" + torch.__version__); print(\"numpy==\" + numpy.__version__)' > '${HIDRA_VENV}/container-constraints.txt'
    pip install --quiet --upgrade pip
    pip install --quiet -c '${HIDRA_VENV}/container-constraints.txt' rdkit selfies h5py ase pandas pyarrow networkx scikit-learn tblite==0.7.0
    python - <<'PY'
import torch, numpy, h5py, rdkit, selfies, ase, pandas, pyarrow, networkx, sklearn, tblite
assert torch.version.hip is not None, 'torch is not the ROCm build from the container'
print('torch', torch.__version__, '| HIP', torch.version.hip, '| numpy', numpy.__version__,
      '| rdkit', rdkit.__version__, '| selfies', selfies.__version__, '| h5py', h5py.__version__,
      '| ase', ase.__version__, '| pandas', pandas.__version__, '| pyarrow', pyarrow.__version__)
PY
"


echo
echo "Next: GPU check on a compute node (lumi/README.md, step 4)."
