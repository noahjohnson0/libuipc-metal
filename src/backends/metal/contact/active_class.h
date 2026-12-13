#pragma once
#include "normal_geometry.h"

inline uint2 classify_active(thread Vec<DF>* p, uint ee, DF xi, DF dh, DF moll){
    PairClosest c=refined_closest(p,ee);
    DF wall=xi*xi,reach=(xi+dh)*(xi+dh);
    if(c.squared>=reach){return uint2(0,0);}
    if(ee && (c.squared<=wall || norm2v(normal(p[1]-p[0],p[3]-p[2]))<moll)) {
        return uint2(2,15);
    }
    uint mask=0;
    for(uint j=0;j<4;++j)if(c.weights[j].h!=0 || c.weights[j].l!=0)mask|=1u<<j;
    uint count=popcount(mask);
    return uint2(count==4 ? (ee?2:1) : (count==3?3:4),mask);
}
