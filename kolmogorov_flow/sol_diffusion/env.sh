module load mamba/latest
source activate kfdiff
# a job submitted by another job inherits the active environment; loading the module again then puts mamba's own python
# first and "activate" does nothing, so the environment's python is put first explicitly
[ "$(basename "${CONDA_PREFIX:-none}")" = kfdiff ] || { echo "env.sh: environment kfdiff is not active" >&2; exit 1; }
export PATH=$CONDA_PREFIX/bin:$PATH
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
[ -f "$CONDA_PREFIX/lib/libstdc++.so.6" ] && export LD_PRELOAD=$CONDA_PREFIX/lib/libstdc++.so.6
