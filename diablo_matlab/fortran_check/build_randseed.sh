set -e
# Twin-run build: identical to code0_randphase except that the random
# number generator is seeded from the OS at the first step, so each run
# draws a different forcing-noise sequence.
export PATH=/opt/anaconda3/envs/diablo/bin:$PATH
export SDKROOT=$(xcrun --show-sdk-path)
FC=$(ls /opt/anaconda3/envs/diablo/bin/*-gfortran | head -1)
cd "$(dirname "$0")"
rm -rf code0_randseed && cp -R code0_randphase code0_randseed && cd code0_randseed
cp diablo.f diablo.f.noseed
perl -0pi -e 's/^(                  ff=101\.3d0\n)/$1                  CALL RANDOM_SEED()\n/m' diablo.f
diff diablo.f.noseed diablo.f || true
F="-O2 -fdefault-integer-8 -std=legacy -fallow-argument-mismatch -w -I."
$FC $F diablo.f -o diablo diablo_io.o periodic.o channel.o no_les.o no_netcdf.o duct.o cavity.o fft.o rand.o batch_hooks.o ensem_hooks.o mpi_serial.o -L$HOME/fftw2/lib -lrfftw -lfftw
echo RANDSEED_BUILD_OK
