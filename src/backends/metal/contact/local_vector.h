#pragma once
#include "float_float.h"
template<class T> struct Vec { T x,y,z; };
template<class T> Vec<T> operator+(Vec<T>a,Vec<T>b){return {a.x+b.x,a.y+b.y,a.z+b.z};}
template<class T> Vec<T> operator-(Vec<T>a,Vec<T>b){return {a.x-b.x,a.y-b.y,a.z-b.z};}
template<class T> Vec<T> operator*(Vec<T>a,T b){return {a.x*b,a.y*b,a.z*b};}
template<class T> T inner(Vec<T>a,Vec<T>b){return a.x*b.x+a.y*b.y+a.z*b.z;}
template<class T> Vec<T> normal(Vec<T>a,Vec<T>b){return {a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x};}
template<class T> T norm2v(Vec<T>a){return inner(a,a);}
template<class T> T lower(T a,T b){return a<b?a:b;}
template<class T> T upper(T a,T b){return a>b?a:b;}
