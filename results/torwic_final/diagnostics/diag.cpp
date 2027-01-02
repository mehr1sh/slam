// Offline diagnostic: frame a -> frame b tracking on TorWIC with the frozen library (no estimator change).
#include <cstdio>
#include <string>
#include "slam/frontend.hpp"
#include "slam/features.hpp"
#include "slam/pnp.hpp"
using namespace slam;
static PngImage L(const std::string &p){PngImage i; std::string e; if(!LoadPng(p,i,&e)){fprintf(stderr,"%s\n",e.c_str());exit(1);} return i;}
int main(int argc,char**argv){
  std::string seq=argv[1]; int a=atoi(argv[2]), b=atoi(argv[3]);
  Camera c; c.fx=613.100554293744;c.fy=613.903691840614;c.cx=638.086832160361;c.cy=378.314715743037;c.depth_scale=1000;
  c.k1=0.0873365707229730;c.k2=-0.0669194159864173;c.p1=0.00495094616995581;c.p2=0.000778746904798700;c.k3=0.0221870772417529;
  Config cfg; char n[64];
  auto mk=[&](int i){snprintf(n,64,"%06d.png",i); return MakeFrame(i,0.1*i,L(seq+"/image_right/"+n),L(seq+"/depth_right/"+n),c,cfg);};
  Frame fa=mk(a), fb=mk(b);
  int da=0; double zs=0; for(double z:fa.depth) if(z>0) da++, zs+=z;
  printf("kp a=%zu b=%zu  depth-valid a=%d (mean z %.2f m)\n",fa.keypoints.size(),fb.keypoints.size(),da,da?zs/da:0);
  std::vector<Eigen::Vector3d> X; std::vector<Eigen::Vector2d> uv; int m=0;
  for(const Match &mt: MatchDescriptors(fa.descriptors,fb.descriptors,cfg.match_ratio)){ m++;
    if(fa.depth[mt.query]>0){X.push_back(c.BackProject(fa.Pixel(mt.query),fa.depth[mt.query])); uv.push_back(fb.Pixel(mt.train));}}
  printf("matches=%d  3D-2D correspondences=%zu\n",m,X.size());
  PnPParams p=cfg.pnp; PnPResult r=EstimatePosePnP(X,uv,c,p);
  printf("default: ok=%d reason='%s' inliers=%d rms=%.2f\n",r.ok,r.reason.c_str(),r.num_inliers,r.rms_px);
  for(double s: {0.03,0.05,0.1,0.2,0.5,1.0}){ p.max_pose_std_t_m=s; p.max_pose_std_r_deg=100; PnPResult q=EstimatePosePnP(X,uv,c,p);
    printf("  std_t<=%.2f m (rot unbounded): ok=%d inliers=%d rms=%.2f t=(%.3f %.3f %.3f)\n",s,q.ok,q.num_inliers,q.rms_px,q.T.t.x(),q.T.t.y(),q.T.t.z());}
  p=cfg.pnp; p.max_pose_std_t_m=100; for(double s: {1.0,2.0,5.0,100.0}){ p.max_pose_std_r_deg=s; PnPResult q=EstimatePosePnP(X,uv,c,p);
    printf("  std_r<=%.0f deg (t unbounded): ok=%d\n",s,q.ok);}
}
