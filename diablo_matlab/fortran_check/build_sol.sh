# Linux build on Sol (bash build_sol.sh <build folder>): same sources and edits as build_windows.sh.
# gfortran 15 is loaded so that RANDOM_NUMBER is the generator of the Windows build. PROF=-pg adds call counts (folder names end in _pg).
set -e
B=${1:?build folder}; R=$(cd "$(dirname "$0")/.." && pwd); module load gcc/15.2.0; mkdir -p $B; cd $B
if [ ! -f $B/fftw2/lib/librfftw.a ]; then
  [ -f fftw-2.1.5.tar.gz ] || curl -fsSLO https://www.fftw.org/fftw-2.1.5.tar.gz
  tar xzf fftw-2.1.5.tar.gz; cd fftw-2.1.5
  ./configure --prefix=$B/fftw2 CC="gcc -std=gnu89 -fcommon" CFLAGS="-O3 -fomit-frame-pointer -w" F77=gfortran --build=x86_64-pc-linux-gnu > ../fftw_configure.log 2>&1
  make -j8 > ../fftw_make.log 2>&1; make install >> ../fftw_make.log 2>&1; cd $B; echo FFTW2_BUILD_OK
fi
D=code0${PROF:+_pg}; [ ! -e $D ] || mv $D $D.old.$$; cp -R $R/original_fortran $D; cd $D
sed -i 's/=512)/=256)/' grid_def; [ $(grep -c '=256)' grid_def) = 2 ] || { echo 'grid_def is not as expected'; exit 1; } # the 256 x 256 grid of the data
sed -i -e "s/open(1001,name=/open(1001,file=/" -e "s/IF (0) THEN/IF (.FALSE.) THEN/" -e "s/IF ((FLAVRS.eq.'BSTA'))THEN/IF (.FALSE.) THEN/" periodic.f
sed -i -e "s/if (0) then !Control spin up/if (.FALSE.) then !Control spin up/" diablo.f
F="-O2 $PROF -fdefault-integer-8 -std=legacy -fallow-argument-mismatch -w -I."
for f in diablo_io periodic channel duct cavity fft rand; do gfortran $F -c $f.f; done
for f in no_les no_netcdf mpi_serial; do gfortran $F -c dummy_code/$f.f; done
gfortran $F -c dummy_code/ensem_dummy.f -o ensem_hooks.o; gfortran $F -c dummy_code/batch_dummy.f -o batch_hooks.o
O="diablo_io.o periodic.o channel.o no_les.o no_netcdf.o duct.o cavity.o fft.o rand.o batch_hooks.o ensem_hooks.o mpi_serial.o"
gfortran $F diablo.f -o diablo $O -L$B/fftw2/lib -lrfftw -lfftw; echo CODE0_BUILD_OK; cd $B
E2=${D/code0/randphase}; [ ! -e $E2 ] || mv $E2 $E2.old.$$; cp -R $D $E2; cd $E2
sed -i -e "s/^        COm(I,K,J)=COm(I,K,J)\*sqrt(EK0\/EK)/!        COm(I,K,J)=COm(I,K,J)*sqrt(EK0\/EK)/" -e "s/^!        COm(I,K,J)=COm(I,K,J)+rrth\*alph/        COm(I,K,J)=COm(I,K,J)+rrth*alph/" periodic.f
[ "$(diff ../$D/periodic.f periodic.f | grep -c '^>')" = 2 ] || { echo "the forcing edit did not change two lines"; exit 1; }
gfortran $F -c periodic.f; gfortran $F diablo.f -o diablo $O -L$B/fftw2/lib -lrfftw -lfftw; echo RANDPHASE_BUILD_OK
