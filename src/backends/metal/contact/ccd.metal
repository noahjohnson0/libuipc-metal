#include "additive_ccd.h"
kernel void ccd_pair(device const DF* rows,constant uint& ee,device DF* times,device uint* flags,uint i [[thread_position_in_grid]]){
    uint status=0;times[i]=additive<DF>(rows+i*28,ee!=0,status);flags[i]=status;
}
kernel void ccd_float(device const float* rows,constant uint& ee,device float* times,device uint* flags,uint i [[thread_position_in_grid]]){
    uint status=0;times[i]=additive<float>(rows+i*28,ee!=0,status);flags[i]=status;
}
