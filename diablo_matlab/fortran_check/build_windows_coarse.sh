# Coarse-grid builds of the random-phase solver (Windows, MSYS2 UCRT64), same sources and edits as build_windows.sh,
# only NX = NZ changed in grid_def. Usage: bash build_windows_coarse.sh 128   (or 64)
set -e
export PATH=/ucrt64/bin:$PATH
N=$1; B=/c/Users/mini/Documents/MATLAB/diablo_build_win
cd $B && rm -rf code0_randphase_$N && cp -R code0_randphase code0_randphase_$N && cd code0_randphase_$N
rm -f *.o *.exe
sed -i -e "s/PARAMETER (NX=256)/PARAMETER (NX=$N)/" -e "s/PARAMETER (NZ=256)/PARAMETER (NZ=$N)/" grid_def
grep -q "NX=$N" grid_def && grep -q "NZ=$N" grid_def
F="-O2 -fdefault-integer-8 -std=legacy -fallow-argument-mismatch -w -I."
for f in diablo_io periodic channel duct cavity fft rand; do gfortran $F -c $f.f; done
for f in no_les no_netcdf mpi_serial; do gfortran $F -c dummy_code/$f.f; done
gfortran $F -c dummy_code/ensem_dummy.f -o ensem_hooks.o
gfortran $F -c dummy_code/batch_dummy.f -o batch_hooks.o
O="diablo_io.o periodic.o channel.o no_les.o no_netcdf.o duct.o cavity.o fft.o rand.o batch_hooks.o ensem_hooks.o mpi_serial.o"
gfortran $F diablo.f -o diablo_randphase.exe $O -L$B/fftw2/lib -lrfftw -lfftw -static
echo COARSE_BUILD_OK_$N
