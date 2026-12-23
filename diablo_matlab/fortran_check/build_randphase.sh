set -e
export PATH=/opt/anaconda3/envs/diablo/bin:$PATH
export SDKROOT=$(xcrun --show-sdk-path)
FC=$(ls /opt/anaconda3/envs/diablo/bin/*-gfortran | head -1)
cd "$(dirname "$0")"
rm -rf code0_randphase && cp -R code0 code0_randphase && cd code0_randphase
sed -i.det -e "s/^        COm(I,K,J)=COm(I,K,J)\*sqrt(EK0\/EK)/!        COm(I,K,J)=COm(I,K,J)*sqrt(EK0\/EK)/" -e "s/^!        COm(I,K,J)=COm(I,K,J)+rrth\*alph/        COm(I,K,J)=COm(I,K,J)+rrth*alph/" periodic.f
diff periodic.f.det periodic.f || true
F="-O2 -fdefault-integer-8 -std=legacy -fallow-argument-mismatch -w -I."
$FC $F -c periodic.f
$FC $F diablo.f -o diablo diablo_io.o periodic.o channel.o no_les.o no_netcdf.o duct.o cavity.o fft.o rand.o batch_hooks.o ensem_hooks.o mpi_serial.o -L$HOME/fftw2/lib -lrfftw -lfftw
echo RANDPHASE_BUILD_OK
