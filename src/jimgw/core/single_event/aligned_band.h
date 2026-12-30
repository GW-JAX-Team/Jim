// Packed local cubic calibration. One component is owned by one lane.
// Rows store the four Cholesky bands and three transformed right sides.
#pragma once
struct LocalFactor {
  float row[10][7];
};

struct BandSums {
  double logdet,xx,xy,yy,x,y,square;
};

LOCAL int gram_band(int j,int delta) {
  // 22 match entries, one constant and ten linear powers precede the bands.
  return 33+delta*10-delta*(delta-1)/2+j;
}

LOCAL bool forward_band(const float* moments,const double* prior,bool phase,
                        LocalFactor& a,BandSums& sums) {
  sums={-prior[9],0,0,0,0,0,0};
  for (int i=0;i<10;++i) {
    float* f=a.row[i];
    const int first=i>3 ? i-3 : 0;
    for (int j=first;j<=i;++j) {
      float v=float(prior[10*j+i-j])+moments[gram_band(j,i-j)];
      for (int k=first;k<j;++k) v-=f[i-k]*a.row[j][j-k];
      if (j==i) {
        if (!(v>0) || !density_finite(v)) return false;
        f[0]=sqrtf(v);
      } else f[i-j]=v/a.row[j][0];
    }
    const float re=moments[2+2*i], im=moments[3+2*i];
    f[5]=phase ? -im : re;
    f[6]=phase ? re : im;
    f[4]=phase ? 0.f : -moments[23+i];
    for (int col=4;col<7;++col) {
      for (int j=first;j<i;++j) f[col]-=f[i-j]*a.row[j][col];
      f[col]/=f[0];
    }
    sums.logdet+=log(double(f[0]));
    sums.xx+=double(f[5])*f[5];
    sums.xy+=double(f[5])*f[6];
    sums.yy+=double(f[6])*f[6];
    sums.x+=double(f[4])*f[5];
    sums.y+=double(f[4])*f[6];
    sums.square+=double(f[4])*f[4];
  }
  return true;
}
