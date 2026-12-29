/* Independent small-grid check: literal scalar RKW3 loops, direct DFTs.
 * Fortran real(kind=4) literals are evaluated with float, kkk with int.
 * SPDX-License-Identifier: GPL-2.0-or-later */
#include <complex.h>
#include <math.h>
#include <stdlib.h>
#define AT(a,i,k) a[(i)+mx*(k)]
static void inverse(int nx,int nz,const double complex *a,double *out){
  int mx=nx/3+1,mz=2*(nz/3)+1;
  const double pi=acos(-1.0);
  for(int z=0;z<nz;z++)for(int x=0;x<nx;x++){
    double value=0;
    for(int i=0;i<mx;i++){
      double complex az=0;
      for(int k=0;k<mz;k++){
        int kz=k<=nz/3?k:k-mz;
        az+=AT(a,i,k)*cexp(I*2*pi*kz*z/nz);
      }
      value+=(i==0?creal(az):2*creal(az*cexp(I*2*pi*i*x/nx)));
    }
    out[x+nx*z]=value;
  }
}
static void forward(int nx,int nz,const double *a,double complex *out){
  int mx=nx/3+1,mz=2*(nz/3)+1;
  const double pi=acos(-1.0);
  for(int k=0;k<mz;k++)for(int i=0;i<mx;i++){
    int kz=k<=nz/3?k:k-mz;
    double complex value=0;
    for(int z=0;z<nz;z++)for(int x=0;x<nx;x++)
      value+=a[x+nx*z]*cexp(-I*2*pi*((double)i*x/nx+(double)kz*z/nz));
    AT(out,i,k)=value/(nx*nz);
  }
}
void reference_step(int nx,int nz,double complex *om,double complex *psi,
                    double complex *uh,double complex *wh){
  int mx=nx/3+1,mz=2*(nz/3)+1,n=mx*mz,np=nx*nz;
  double complex *rhs=calloc(n,sizeof(*rhs)),*old=calloc(n,sizeof(*old));
  double complex *u=calloc(n,sizeof(*u)),*w=calloc(n,sizeof(*w));
  double complex *fx=calloc(n,sizeof(*fx)),*fz=calloc(n,sizeof(*fz));
  double *up=calloc(np,sizeof(*up)),*wp=calloc(np,sizeof(*wp));
  double *op=calloc(np,sizeof(*op)),*px=calloc(np,sizeof(*px)),*pz=calloc(np,sizeof(*pz));
  double beta[3]={1,25.0/8,9.0/4},zeta[3]={0,-17.0/8,-5.0/4};
  float hf[3]={8.0f/15.0f,2.0f/15.0f,5.0f/15.0f};
  double pi=(double)(4.0f*atanf(1.0f)),dt=.002,nu=.001,L=6.2832;
  for(int s=0;s<3;s++){
    double h=dt*(double)hf[s];
    for(int k=0;k<mz;k++)for(int i=0;i<mx;i++){
      int kz=k<=nz/3?k:k-mz;
      double kx=i*(2*pi)/L,kzz=kz*(2*pi)/L,k2=kx*kx+kzz*kzz;
      AT(rhs,i,k)=(1-nu*h/2*k2)*AT(om,i,k);
      if(s)AT(rhs,i,k)+=zeta[s]*h*AT(old,i,k);
      AT(u,i,k)=-I*kzz*AT(psi,i,k);AT(w,i,k)=I*kx*AT(psi,i,k);
    }
    inverse(nx,nz,u,up);inverse(nx,nz,w,wp);inverse(nx,nz,om,op);
    for(int j=0;j<np;j++){px[j]=up[j]*op[j];pz[j]=wp[j]*op[j];}
    forward(nx,nz,px,fx);forward(nx,nz,pz,fz);
    for(int k=0;k<mz;k++)for(int i=0;i<mx;i++){
      int kz=k<=nz/3?k:k-mz;
      double kx=i*(2*pi)/L,kzz=kz*(2*pi)/L,k2=kx*kx+kzz*kzz;
      int kkk=(int)sqrt(k2);
      float damp=kkk?1.0f/(float)(kkk*kkk):INFINITY;
      double complex rhsn=-I*kx*AT(fx,i,k)-I*kzz*AT(fz,i,k);
      AT(om,i,k)=(AT(rhs,i,k)+beta[s]*h*rhsn)/(1+nu*h/2*k2+h*(double)damp);
      AT(psi,i,k)=k2?-AT(om,i,k)/k2:0;
      AT(old,i,k)=rhsn;
    }
    if(s==2){
      double power=creal(AT(om,2,2)*conj(AT(om,2,2)));
      AT(om,2,2)*=sqrt(2.5/power);
      forward(nx,nz,up,uh);forward(nx,nz,wp,wh);
    }
  }
  free(rhs);free(old);free(u);free(w);free(fx);free(fz);
  free(up);free(wp);free(op);free(px);free(pz);
}
