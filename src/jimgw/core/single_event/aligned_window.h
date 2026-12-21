// Five adjacent cubic splines cover a lane's contiguous edge range.
// Use Jim's integrated match and power pairs, including each edge's
// cross term with its successor. No interpolation at bin centers.
#pragma once

struct WindowPartial {
  float term[7];  // complex match, linear power and four Gram diagonals
};

template<int Capacity>
union WindowBuffer {
  float4 edge[Capacity];
  WindowPartial partial[5][32];
};

LOCAL float window_power(float sum,float2 a,float4 v) {
  return fmaf(a.y,v.w,fmaf(a.x,v.z,sum));
}

LOCAL void window_match(float& x,float& y,float2 b,float4 v) {
  x+=v.x*b.x-v.y*b.y;
  y+=v.x*b.y+v.y*b.x;
}

LOCAL float window_total(float x) {
  #pragma unroll
  for (int step=16;step;step/=2) x+=__shfl_down_sync(0xffffffffu,x,step);
  return x;
}

template<int Capacity>
LOCAL void window_columns(WindowBuffer<Capacity>& buf,const float2* p,float* out,int n,int lane) {
  const int width=(n+31)/32;
  const float2 meta=p[lane];
  const float2* weights=p+32+lane;
  float constant=0,re=0,im=0;
  WindowPartial local[5]={};
  for (int t=0;t<width;++t) {
    const int i=lane*width+t;
    const float4 v=i<n ? buf.edge[i] : make_float4(0,0,0,0);
    const float2* w=weights+t*26*32;
    constant=window_power(constant,w[0],v);
    window_match(re,im,w[32],v);
    #pragma unroll
    for (int j=0;j<5;++j) {
      auto& z=local[j].term;
      window_match(z[0],z[1],w[(2+j)*32],v);
      z[2]=window_power(z[2],w[(7+j)*32],v);
      #pragma unroll
      for (int k=0;k<4;++k) {
        if (j+k<5) {
          const int offset=12+k*5-k*(k-1)/2;
          z[3+k]=window_power(z[3+k],w[(offset+j)*32],v);
        }
      }
    }
  }
  re=window_total(re);
  im=window_total(im);
  constant=window_total(constant);
  if (!lane) {out[0]=re;out[1]=im;out[22]=constant;}

  // The slot no longer needs edge products. Give each spline one
  // row per lane, with the spline index taken modulo the window size.
  __syncwarp();
  const unsigned first=__float2uint_rz(meta.x)%5;
  #pragma unroll
  for (int j=0;j<5;++j) buf.partial[(first+j)%5][lane]=local[j];
  __syncwarp();

  // Three threads per node. The ten ranges are encoded as 33*lo+hi,
  // with hi exclusive. Bound the indices even for malformed raw buffers.
  const int node=lane/3, part=lane%3;
  const unsigned span=__float2uint_rz(meta.y);
  const unsigned range=__shfl_sync(0xffffffffu,span,node);
  const unsigned lo=range/33, hi=range%33;
  WindowPartial sum{};
  for (unsigned i=lo+part;i<hi;i+=3) {
    const WindowPartial& v=buf.partial[node%5][i];
    #pragma unroll
    for (int j=0;j<7;++j) sum.term[j]+=v.term[j];
  }
  #pragma unroll
  for (int j=0;j<7;++j) {
    const float a=sum.term[j];
    sum.term[j]=a+__shfl_down_sync(0xffffffffu,a,1)+__shfl_down_sync(0xffffffffu,a,2);
  }
  if (node<10 && !part) {
    out[2+2*node]=sum.term[0];
    out[3+2*node]=sum.term[1];
    out[23+node]=sum.term[2];
    #pragma unroll
    for (int d=0;d<4;++d) {
      if (node+d<10) out[gram_band(node,d)]=sum.term[3+d];
    }
  }
}
