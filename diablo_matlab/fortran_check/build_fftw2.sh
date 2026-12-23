set -e
export PATH=/opt/anaconda3/envs/diablo/bin:$PATH
cd "$(dirname "$0")"
[ -f fftw-2.1.5.tar.gz ] || curl -fsSLO https://www.fftw.org/fftw-2.1.5.tar.gz
rm -rf fftw-2.1.5 && tar xzf fftw-2.1.5.tar.gz && cd fftw-2.1.5
FG=$(ls /opt/anaconda3/envs/diablo/bin/*-gfortran | head -1)
./configure --prefix=$HOME/fftw2 CC=/usr/bin/clang F77=$FG --build=arm-apple-darwin
make -j4 && make install
ls -l $HOME/fftw2/lib
echo FFTW2_BUILD_OK
