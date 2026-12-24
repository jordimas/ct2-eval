#include "ctranslate2/storage_view.h"
#include <dlfcn.h>
#include <string>
#include <cstdio>
#include <cstdlib>
using namespace ctranslate2;
extern "C" void wrapped(void*,const std::string&,StorageView&,DataType) __asm__("_ZN11ctranslate26models5Model12ensure_dtypeERKNSt7__cxx1112basic_stringIcSt11char_traitsIcESaIcEEERNS_11StorageViewENS_8DataTypeE");
extern "C" void wrapped(void* self,const std::string& n,StorageView& v,DataType d) {
 using Fn=void(*)(void*,const std::string&,StorageView&,DataType);
 static Fn orig=(Fn)dlsym(RTLD_NEXT,"_ZN11ctranslate26models5Model12ensure_dtypeERKNSt7__cxx1112basic_stringIcSt11char_traitsIcESaIcEEERNS_11StorageViewENS_8DataTypeE");
 const char* e=std::getenv("CT2_PROBE_GROUP");std::string mode=e?e:"none";
 bool gate=n.find("/ffn/linear_0/")!=std::string::npos || n.find("/ffn/linear_0_noact/")!=std::string::npos;
 bool down=n.find("/ffn/linear_1/")!=std::string::npos;
 bool keep=(mode=="gate_up"&&gate)||(mode=="down"&&down)||(mode=="mlp"&&(gate||down));
 if (keep && d==DataType::INT8 && v.dtype()==DataType::FLOAT32) { std::fprintf(stderr,"KEEP %s\n",n.c_str());return; }
 orig(self,n,v,d);
}
