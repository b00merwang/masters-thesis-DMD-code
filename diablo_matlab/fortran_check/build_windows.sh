# Windows build (MSYS2 UCRT64 gfortran, run with C:\msys64\usr\bin\bash.exe -lc "bash build_windows.sh").
# Same sources and edits as build_code0.sh / build_randphase.sh.
# Checked 2026-12-18: code0 vs MATLAB port after 20 steps from case1 restart, rel. vorticity diff 3.5e-16.
set -e
export PATH=/ucrt64/bin:$PATH
B=/c/Users/mini/Documents/MATLAB/diablo_build_win; R=/c/Users/mini/Documents/MATLAB/masters-thesis-DMD/diablo_matlab
mkdir -p $B && cd $B
if [ ! -f $B/fftw2/lib/librfftw.a ]; then
  [ -f fftw-2.1.5.tar.gz ] || curl -fsSLO https://www.fftw.org/fftw-2.1.5.tar.gz
  rm -rf fftw-2.1.5 && tar xzf fftw-2.1.5.tar.gz && cd fftw-2.1.5
  ./configure --prefix=$B/fftw2 CC=gcc F77=gfortran --build=x86_64-pc-mingw32 --host=x86_64-pc-mingw32 > ../fftw_configure.log 2>&1
  make -j8 > ../fftw_make.log 2>&1 && make install >> ../fftw_make.log 2>&1
  cd $B; echo FFTW2_BUILD_OK
fi
rm -rf code0 && cp -R $R/original_fortran code0 && cp $R/cases/case1/grid_def code0/grid_def && cd code0
sed -i -e "s/open(1001,name=/open(1001,file=/" -e "s/IF (0) THEN/IF (.FALSE.) THEN/" -e "s/IF ((FLAVRS.eq.'BSTA'))THEN/IF (.FALSE.) THEN/" periodic.f
sed -i -e "s/if (0) then !Control spin up/if (.FALSE.) then !Control spin up/" diablo.f
F="-O2 -fdefault-integer-8 -std=legacy -fallow-argument-mismatch -w -I."
for f in diablo_io periodic channel duct cavity fft rand; do gfortran $F -c $f.f; done
for f in no_les no_netcdf mpi_serial; do gfortran $F -c dummy_code/$f.f; done
gfortran $F -c dummy_code/ensem_dummy.f -o ensem_hooks.o
gfortran $F -c dummy_code/batch_dummy.f -o batch_hooks.o
O="diablo_io.o periodic.o channel.o no_les.o no_netcdf.o duct.o cavity.o fft.o rand.o batch_hooks.o ensem_hooks.o mpi_serial.o"
gfortran $F diablo.f -o diablo.exe $O -L$B/fftw2/lib -lrfftw -lfftw -static
echo CODE0_BUILD_OK; cd $B
rm -rf code0_randphase && cp -R code0 code0_randphase && cd code0_randphase
sed -i -e "s/^        COm(I,K,J)=COm(I,K,J)\*sqrt(EK0\/EK)/!        COm(I,K,J)=COm(I,K,J)*sqrt(EK0\/EK)/" -e "s/^!        COm(I,K,J)=COm(I,K,J)+rrth\*alph/        COm(I,K,J)=COm(I,K,J)+rrth*alph/" periodic.f
gfortran $F -c periodic.f
gfortran $F diablo.f -o diablo_randphase.exe $O -L$B/fftw2/lib -lrfftw -lfftw -static
echo RANDPHASE_BUILD_OK
