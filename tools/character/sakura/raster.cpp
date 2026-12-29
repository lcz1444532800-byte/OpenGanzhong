// 小光栅器：给 Python 用。z 大的在前。可带贴图透明度测试。
#include <cmath>
#include <cstdint>
#include <algorithm>
extern "C" __declspec(dllexport) void raster(int W,int H,int nf,const float*P,const int*F,const float*UV,const uint8_t*A,int tw,int th,int cut,int part,
  float*zb,int*fid,int*pid,float*bc){
 for(int f=0;f<nf;f++){
  int a=F[3*f],b=F[3*f+1],c=F[3*f+2];
  float ax=P[3*a],ay=P[3*a+1],bx=P[3*b],by=P[3*b+1],cx=P[3*c],cy=P[3*c+1];
  float ar=(bx-ax)*(cy-ay)-(cx-ax)*(by-ay); if(std::fabs(ar)<1e-9f) continue;
  int x0=std::max(0,(int)std::floor(std::min({ax,bx,cx})-.5f)),x1=std::min(W-1,(int)std::ceil(std::max({ax,bx,cx})-.5f));
  int y0=std::max(0,(int)std::floor(std::min({ay,by,cy})-.5f)),y1=std::min(H-1,(int)std::ceil(std::max({ay,by,cy})-.5f));
  float ia=1/ar;
  for(int y=y0;y<=y1;y++){ float py=y+.5f; for(int x=x0;x<=x1;x++){ float px=x+.5f;
    float w1=((px-ax)*(cy-ay)-(cx-ax)*(py-ay))*ia, w2=((bx-ax)*(py-ay)-(px-ax)*(by-ay))*ia, w0=1-w1-w2;
    if(w0<-1e-5f||w1<-1e-5f||w2<-1e-5f) continue;
    float z=w0*P[3*a+2]+w1*P[3*b+2]+w2*P[3*c+2]; long i=(long)y*W+x; if(z<=zb[i]) continue;
    if(A){ float u=w0*UV[2*a]+w1*UV[2*b]+w2*UV[2*c], v=w0*UV[2*a+1]+w1*UV[2*b+1]+w2*UV[2*c+1];
      int tx=(int)std::floor(u*tw),ty=(int)std::floor(v*th); tx=std::min(tw-1,std::max(0,tx)); ty=std::min(th-1,std::max(0,ty)); if(A[(long)ty*tw+tx]<cut) continue; }
    zb[i]=z; fid[i]=f; pid[i]=part; bc[2*i]=w1; bc[2*i+1]=w2; } } } }
