#!/bin/bash
#SBATCH -J kfdiff_env
#SBATCH -p htc
#SBATCH -q public
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 0-02:00:00
#SBATCH -o logs/setup_env_%j.out
set -e
module load mamba/latest
if ! conda env list | grep -q '^kfdiff '; then
  mamba create -y -n kfdiff -c conda-forge python=3.11 numpy h5py pip
fi
source activate kfdiff
mamba install -y -n kfdiff -c conda-forge libstdcxx-ng libgcc-ng
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export LD_PRELOAD=$CONDA_PREFIX/lib/libstdc++.so.6
pip install --upgrade torch --index-url https://download.pytorch.org/whl/cu126
python -c "import torch, h5py, numpy; print('torch', torch.__version__, 'cuda build', torch.version.cuda, 'h5py', h5py.__version__, 'numpy', numpy.__version__)"
echo ENV-READY
# The RTX PRO 6000 GPUs (node scg031) are too new for this build. env.sh uses a second environment there, made on December 24 with
#   mamba create -y -n kfdiff_rtx python=3.11.18; source activate kfdiff_rtx
#   pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu130; pip install h5py==3.16.0 numpy==2.4.6
