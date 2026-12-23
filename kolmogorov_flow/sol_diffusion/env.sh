module load mamba/latest
source activate kfdiff
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
[ -f "$CONDA_PREFIX/lib/libstdc++.so.6" ] && export LD_PRELOAD=$CONDA_PREFIX/lib/libstdc++.so.6
