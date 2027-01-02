#include <cstdio>
#include <string>
#include "slam/frontend.hpp"
#include "slam/features.hpp"
using namespace slam;
int main(int argc,char**argv){
  Camera c; c.depth_scale=1000; Config cfg;
  for(int i=2;i<argc;i++){ int f=atoi(argv[i]); char n[64]; snprintf(n,64,"%06d.png",f);
    PngImage rgb,d; LoadPng(std::string(argv[1])+"/image_right/"+n,rgb); LoadPng(std::string(argv[1])+"/depth_right/"+n,d);
    Features F=ExtractFeatures(RgbToGray(rgb),cfg.features); int raw=0,ok=0; long upper=0;
    for(auto&k:F.keypoints){ int v=d.samples[int(k.y)*d.width+int(k.x)]; if(v>0)raw++; if(SampleDepth(d,k.x,k.y,c,cfg)>0)ok++; if(k.y<360)upper++;}
    printf("frame %4d  keypoints=%zu  in upper half=%ld  raw depth>0=%d  passes edge test=%d\n",f,F.keypoints.size(),upper,raw,ok);}
}
