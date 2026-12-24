#include "ctranslate2/layers/common.h"
#include <dlfcn.h>
#include <cmath>
#include <cstdio>
using namespace ctranslate2;
namespace ctranslate2 { namespace layers {
void Dense::operator()(const StorageView& in, StorageView& out, const StorageView* residual) const {
  using Fn=void(*)(const Dense*,const StorageView&,StorageView&,const StorageView*);
  static auto fn=(Fn)dlsym(RTLD_NEXT,"_ZNK11ctranslate26layers5DenseclERKNS_11StorageViewERS2_PS3_");
  fn(this,in,out,residual);
  static int i=0;
  if(i>=1000) return;
  auto x=in.to(Device::CPU).to(DataType::FLOAT32);
  auto y=out.to(Device::CPU).to(DataType::FLOAT32);
  long badx=0,bady=0,subx=0,suby=0; float mx=0,my=0;
  for(int64_t j=0;j<x.size();j++) { float a=std::abs(x.data<float>()[j]); if(!std::isfinite(a)) badx++; else {mx=std::max(mx,a); if(a>0 && a<0.00006103515625f) subx++;} }
  for(int64_t j=0;j<y.size();j++) { float a=std::abs(y.data<float>()[j]); if(!std::isfinite(a)) bady++; else {my=std::max(my,a); if(a>0 && a<0.00006103515625f) suby++;} }
  std::fprintf(stderr,"DENSE %d in=%ld max=%g nonfinite=%ld small=%ld out=%ld max=%g nonfinite=%ld small=%ld\n",i++,x.size(),mx,badx,subx,y.size(),my,bady,suby);
}
}}
