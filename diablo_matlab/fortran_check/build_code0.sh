set -e
export PATH=/opt/anaconda3/envs/diablo/bin:$PATH
export SDKROOT=$(xcrun --show-sdk-path)
FC=$(ls /opt/anaconda3/envs/diablo/bin/*-gfortran | head -1)
cd "$(dirname "$0")"
rm -rf code0 && cp -R ../masters-thesis-DMD/diablo_matlab/original_fortran code0
cp ../masters-thesis-DMD/diablo_matlab/cases/case1/grid_def code0/grid_def && cd code0
# gfortran portability edits (build copy only; none touch the flow equations):
sed -i.orig -e "s/open(1001,name=/open(1001,file=/" -e "s/IF (0) THEN/IF (.FALSE.) THEN/" -e "s/IF ((FLAVRS.eq.'BSTA'))THEN/IF (.FALSE.) THEN/" periodic.f
diff periodic.f.orig periodic.f || true
sed -i.orig -e "s/if (0) then !Control spin up/if (.FALSE.) then !Control spin up/" diablo.f
diff diablo.f.orig diablo.f || true
F="-O2 -fdefault-integer-8 -std=legacy -fallow-argument-mismatch -w -I."
for f in diablo_io periodic channel duct cavity fft rand; do $FC $F -c $f.f; done
for f in no_les no_netcdf mpi_serial; do $FC $F -c dummy_code/$f.f; done
$FC $F -c dummy_code/ensem_dummy.f -o ensem_hooks.o
$FC $F -c dummy_code/batch_dummy.f -o batch_hooks.o
$FC $F diablo.f -o diablo diablo_io.o periodic.o channel.o no_les.o no_netcdf.o duct.o cavity.o fft.o rand.o batch_hooks.o ensem_hooks.o mpi_serial.o -L$HOME/fftw2/lib -lrfftw -lfftw
ls -l diablo && echo CODE0_BUILD_OK
