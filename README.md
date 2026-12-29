# Linear Forecasting of a Chaotic Kolmogorov Flow: code

Code for Brandon Wang's master's thesis in applied mathematics at Arizona State University: *Linear Forecasting of a Chaotic Kolmogorov Flow:
Sliding-Window and Extended Dynamic Mode Decomposition*. This page says what is needed, how to rebuild the data, and which script gives which result.

## What can be repeated

| Level | What is needed | What to expect |
|---|---|---|
| Examples and synthetic flows | MATLAB or Python on one computer | The same results up to rounding and random network training |
| The flow data | Linux, gfortran, about 115 GB of disk for the final comparison, 200 GB for all runs | The same flow at first, then a different run with the same statistics (see [Chaos](#chaos-and-exact-numbers)) |
| The Kolmogorov results | The rebuilt data, MATLAB, Python, and a cluster with NVIDIA GPUs (80 GB) | Similar errors and the same comparisons, not the same digits |

**Not in this repository:** the saved flow runs, the fitted models, and the small result files that the scripts for the tables and figures read. Without them, a table or
figure needs its experiments to be run first.

## Software

| Program | Version used |
|---|---|
| MATLAB | R2026b, with the Deep Learning Toolbox and the Statistics and Machine Learning Toolbox. The GPU jobs also need the Parallel Computing Toolbox |
| Python | 3.11.18, PyTorch 2.14.1 (CUDA 12.6), NumPy 2.4.6, h5py 3.16.0. `kolmogorov_flow/sol_diffusion/setup_env.sbatch` makes this environment |
| Solver | gfortran and gcc 15.2, FFTW 2.1.5 (downloaded by the build script) |

The large jobs are written for Slurm on ASU's Sol cluster. On another cluster, change the partition and QOS lines (`#SBATCH -p`, `-q`) and the `module load` lines.

## Quick start

These need no data.

```
# EDMD finds the exact Koopman matrix of a small map (MATLAB, seconds to minutes)
cd synthetic_flows/koopman_toy;  matlab -batch koopman_toy_01_worked_example

# The local EDMD on a small turbulent flow that the script makes itself (Python; use a GPU or a computer with 48 GB of memory)
cd kolmogorov_flow/sol_159;  python quickstart.py velocity
```

## Set the folders

The scripts contain the author's folders. This changes them to yours in the whole clone:

```
git clone https://github.com/b00merwang/masters-thesis-DMD-code.git
bash masters-thesis-DMD-code/tools/set_paths.sh /your/work/folder
```

The work folder gets `drive_mirror/`, where every script reads and writes data, and a link `masters-thesis-DMD` to the clone. In MATLAB, set `userpath` to the work folder.

## Rebuild the flow data

The flow is a forced and damped two-dimensional flow on a 256 x 256 grid with viscosity 0.001 and time step 0.002. The random phase of the forcing makes it slightly random. One save is
0.2 time units.

```
bash diablo_matlab/fortran_check/build_sol.sh /your/build/folder
bash diablo_matlab/start_states/make_run.sh 35 /your/build/folder/randphase/diablo /your/work/folder
```

The second line makes one run. The start states of all 36 runs are in `diablo_matlab/start_states/`, and `runs.txt` lists their lengths. One run takes 5 to 10 hours on one core, and
several can run at the same time.

| Runs | Use |
|---|---|
| 1, 2, 10-15 | Training |
| 8, 9 | Hold-out: every setting of the final comparison is chosen here |
| 35, 36 | Test of the final comparison: read once, after every model was fixed |
| 3-7, 16-34 | Development and tests of earlier experiments |

The final comparison needs runs 1-4, 8-15, 30, 32, 33, 35 and 36. The first 250 saves of every run are not used.

## Which script gives which result

**Synthetic flows** (`synthetic_flows/`). The scripts in each folder are numbered in the order they are run. `synthetic_flows_cost_160f.m` compares all models on these flows.

**Kolmogorov flow** (`kolmogorov_flow/`). Every experiment has a Code number, which is in the file name. Codes 1-61 are in `codes_01_61_window_operators/`, 63-133 in
`codes_63_133_long_runs/`, and the later ones in `kolmogorov_flow/` itself or in a `sol_` folder.

| Topic | Codes |
|---|---|
| Forecasting window operators | 64, 66, 67, 75, 76, 81, 83 |
| Learned dictionary against a neural network | 90, 98, 103 |
| Random features; random against learned | 109, 110, 152, 158 |
| Input scaling, POD rank, applying the features again at every step | 118, 119, 120, 123 |
| Stochastic forecasts | 121, 124 |
| Two-scale model | 136, 147, 150, 153 |
| Equal tuning of every model | 150 |
| Predictability of the flow | 122 |
| Local EDMD, with and without carried vorticity | 159 (`sol_159/`) |
| Which part of its dictionary matters | 161 (`sol_161/`) |
| Final comparison of all models | 157a-h (`sol_157/`, `sol_diffusion/`) and 159 |
| Time and operation counts | 160 (`sol_160/`) |
| Every model with the same physics | 162 (`sol_162/`), in progress |

**Order of the final comparison.** Each step reads files of the steps before it.

| Step | Script | Makes |
|---|---|---|
| 1 | `codes_63_133_long_runs/kolmogorov_flow_71_long_learnability.m` | POD bases (reads runs 1-4) |
| 2 | `kolmogorov_flow_150_equal_tuning.m`, then `154_fno.m` and `155_reservoir.m` | The first tuning, where the grids of Code 157 start (tests on runs 30, 32, 33) |
| 3 | `kolmogorov_flow_156_export.m` | Training and hold-out data on the 128 x 128 grid for Python |
| 4 | `sol_157/submit157a.sh` | EDMD and two-scale EDMD |
| 5 | `sol_157/submit157b.sh`, then `submit157f.sh`, then `submit157g.sh` | Fourier neural operators |
| 6 | `sol_157/submit157c.sh` | Reservoir computer |
| 7 | `sol_diffusion/choose157d.sbatch` and `choose157h.sbatch` | Diffusion model and U-Net |
| 8 | `sol_159/choose159.sbatch` with `KIND=a` and `KIND=b` | Local EDMD without and with carried vorticity |
| 9 | `sol_157/freeze157.sh`, then `submit157e.sh` | A list of checksums of every model, then the test on runs 35 and 36 |
| 10 | `thesis_figures/` | Figures, tables and videos |

The `submit` scripts take the SHA-256 of the code file, so that a changed file is not run by mistake. `bash submit157a.sh dry` runs a small version first; the other scripts have the same option.
Fitting one final network took 9 to 19 hours on an NVIDIA A100, one local EDMD 1 to 4 hours. Tuning needs many fits.

## Rules of the comparison

- Every model uses the same training, hold-out and test runs, and the same rule for tuning.
- The error Q_h is the size of the forecast error of the full velocity field over the first h saves, divided by the size of the true field over the same saves.
- Random numbers in the fits have fixed seeds. Where a model has several seeds or samples, its forecasts are averaged.

## Chaos and exact numbers

Small differences grow in this flow, and the random numbers of the forcing are different every time the solver runs. Run 35, rebuilt on Sol from its start state, differed from the original by
0.02% after 2 saves and 0.2% after 10 saves, while the flow itself changed by 55%. Later two such runs separate completely. Therefore, compare errors and rankings, not single fields or
last digits.

## Sources and license of the solver

`diablo_matlab/original_fortran/` is the solver Diablo by Thomas Bewley, John Taylor and Wenbo Tang. It and the MATLAB version of it are under the GNU General Public License, version 2 or later.

## Use of AI tools

ChatGPT Edu was used for early MATLAB code and for the MATLAB version of the solver. Claude (Anthropic) was used to write, run and document later experiments.
