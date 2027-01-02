#include <cstdio>
#include <string>
#include "slam/frontend.hpp"
using namespace slam;
int main(int argc,char**argv){
  Camera c; c.fx=613.1;c.fy=613.9;c.cx=638.09;c.cy=378.31;c.depth_scale=1000; Config cfg;
  for(int i=2;i<argc;i++){ int f=atoi(argv[i]); char n[64]; snprintf(n,64,"%06d.png",f);
    PngImage d; LoadPng(std::string(argv[1])+"/depth_right/"+n,d);
    long tot=0,raw=0,ok=0; double rz=0; long near=0;
    for(int y=10;y<d.height-10;y+=4) for(int x=10;x<d.width-10;x+=4){ tot++;
      int v=d.samples[y*d.width+x];
      if(v>0){raw++; rz+=v/1000.0;} if(SampleDepth(d,x,y,c,cfg)>0) ok++; }
    printf("frame %d  %dx%d ch=%d  grid=%ld raw-nonzero=%.1f%% (mean %.2f m)  SampleDepth-valid=%.1f%%\n",f,d.width,d.height,d.channels,tot,100.0*raw/tot,raw?rz/raw:0,100.0*ok/tot);}
}
