
/* cfbins.c -- Monte Carlo engine for WLS with cross-fitted binned variance weights.
   One call simulates R paired data sets and evaluates any number of training designs on each.
   A design is a K x K 0/1 matrix T: T[k][j]=1 means that the weights used on fold k are trained on fold j. */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
typedef struct { uint64_t s[4]; double sp; int has; } rng_t;
static inline uint64_t rotl(uint64_t x,int k){return (x<<k)|(x>>(64-k));}
static inline uint64_t nxt(rng_t*r){uint64_t*s=r->s,res=rotl(s[0]+s[3],23)+s[0],t=s[1]<<17;
  s[2]^=s[0];s[3]^=s[1];s[1]^=s[2];s[0]^=s[3];s[2]^=t;s[3]=rotl(s[3],45);return res;}
static void seed_rng(rng_t*r,uint64_t x){for(int i=0;i<4;i++){x+=0x9e3779b97f4a7c15ULL;uint64_t z=x;
  z=(z^(z>>30))*0xbf58476d1ce4e5b9ULL;z=(z^(z>>27))*0x94d049bb133111ebULL;r->s[i]=z^(z>>31);}r->has=0;}
static inline double unif(rng_t*r){return ((nxt(r)>>11)+0.5)*(1.0/9007199254740992.0);}
static inline double norm(rng_t*r){ if(r->has){r->has=0;return r->sp;} double u,v,s;
  do{u=2*unif(r)-1;v=2*unif(r)-1;s=u*u+v*v;}while(s>=1||s==0); s=sqrt(-2*log(s)/s); r->sp=v*s;r->has=1;return u*s;}
static double gam(rng_t*r,double a){ /* Marsaglia-Tsang */
  if(a<1){double u=unif(r);return gam(r,a+1)*pow(u,1/a);} double d=a-1./3,c=1/sqrt(9*d);
  for(;;){double x=norm(r),v=1+c*x; if(v<=0)continue; v=v*v*v; double u=unif(r);
    if(log(u)<0.5*x*x+d-d*v+d*log(v)) return d*v;}}
/* standardized error laws, mean 0 variance 1 */
static double err(rng_t*r,int law,double par){ switch(law){
  case 0: return norm(r);
  case 1: { double a=par/2; return (gam(r,a)-a)/sqrt(a);}              /* chi2 with par d.f. */
  case 2: { double a=par/2,u=(gam(r,a)-a)/sqrt(a); return (nxt(r)>>63)?u:-u;} /* same magnitudes, fair signs */
  case 3: { double s=par,m=exp(s*s/2),v=(exp(s*s)-1)*exp(s*s); return (exp(s*norm(r))-m)/sqrt(v);} /* log-normal */
  case 4: { double z=norm(r),g=2*gam(r,par/2); return z/sqrt(g/par)/sqrt(par/(par-2));}   /* Student t */
  case 5: { double a=par,m=a/(a-1),v=a/((a-1)*(a-1)*(a-2)); return (pow(unif(r),-1/a)-m)/sqrt(v);} /* Pareto */
  case 6: { double a=par/2; return -(gam(r,a)-a)/sqrt(a);}             /* reflected chi2 */
  case 7: { double a=par/2; return (gam(r,a)-a)/sqrt(a);}              /* chi2, reflected by the caller for x<1 */
 } return 0;}
static inline double varfun(int dgp,double x){ switch(dgp){
  case 0: return 0.2*(1+x*x); case 1: return 0.6; case 2: return 0.2*exp(0.8*x); case 3: return 0.1+0.5*(fabs(x-1)>0.6745); } return 1;}
static inline double Phi(double z){return 0.5*erfc(-z*M_SQRT1_2);}
/* label: 0 squared residual, 1 log residual, 2 decorrelated log residual, 3 square minus skewness times residual, 4 tilted square */
#define NQ 20
/* exp for |x|<700 with relative error below 1e-8, written so that the compiler can vectorize it */
static inline double fexp(double x){ double t=x*1.4426950408889634,k=floor(t+0.5),f=t-k,p=1+f*(0.6931471805599453+f*(0.24022650695910072+f*(0.05550410866482158+f*(0.009618129107628477+f*(0.0013333558146428443+f*(0.00015403530393381608+f*1.525273380405984e-5)))))); union{double d;int64_t i;}u; u.i=((int64_t)k+1023)<<52; return p*u.d; }
typedef struct {double n,sx,sxx,sy,sxy,syy,sl,se;} cell_t;
/* root c of sum z^3 exp(min(-c z, 3|c|)) = 0 by safeguarded Newton steps */
static double tilt_root(const double*z,int M){ double g=0,h=0,c; if(M<5)return 0; for(int i=0;i<M;i++){double q=z[i]*z[i]*z[i];g+=q;h+=q*z[i];} c=1.5*g/h; if(c>1.5)c=1.5; if(c<-1.5)c=-1.5;
  for(int it=0;it<40;it++){ double cap=3*fabs(c),sg=c<0?-3.:3.; g=0;h=0; for(int i=0;i<M;i++){double u=-c*z[i],v=u<cap?u:cap,q=z[i]*z[i]*z[i]*fexp(v); g+=q; h+=q*(u<cap?z[i]:-sg);}
     double st=g/h; if(st>0.5)st=0.5; if(st<-0.5)st=-0.5; c+=st; if(c>4)c=4; if(c<-4)c=-4; if(fabs(st)<1e-5)break; } return c; }

/* fit bin variances on a union of folds given by mask; residuals come from OLS on the same union */
static int fit_bins(int n,int K,int B,const double*x,const double*y,const int*fo,const int*bi,const cell_t*C,
   const int*mask,int label,double floor_,double*w,double*s2out,double*b0o,double*b1o,double*nb,double*work){
  double N=0,X1=0,X2=0,Y1=0,XY=0;
  for(int j=0;j<K;j++) if(mask[j]) for(int b=0;b<B;b++){const cell_t*c=&C[j*B+b];N+=c->n;X1+=c->sx;X2+=c->sxx;Y1+=c->sy;XY+=c->sxy;}
  if(N<3) return 0;
  double d=N*X2-X1*X1,b1=(N*XY-X1*Y1)/d,b0=(Y1-b1*X1)/N; *b0o=b0;*b1o=b1;
  double tot=0; for(int b=0;b<B;b++){double nn=0,r=0;
    for(int j=0;j<K;j++) if(mask[j]){const cell_t*c=&C[j*B+b];nn+=c->n;
      r+=c->syy-2*b0*c->sy-2*b1*c->sxy+b0*b0*c->n+2*b0*b1*c->sx+b1*b1*c->sxx;}
    if(r<0) r=0; nb[b]=nn; s2out[b]=r; tot+=r;}
  double m2=tot/N;
  if(label==0){ for(int b=0;b<B;b++){double v=nb[b]>0?s2out[b]/nb[b]:m2; s2out[b]=v; w[b]=1/(v>floor_?v:floor_);} return (int)N; }
  /* log-type labels need the raw residuals */
  double*sl=work,*se=work+B,*sm=work+2*B; for(int b=0;b<B;b++){sm[b]=nb[b]>0?s2out[b]/nb[b]:m2; sl[b]=0;se[b]=0;}
  double del=0.01*m2, SL=0,Sz=0,Szz=0,Szl=0,Szzz=0; double bb=0;
  for(int i=0;i<n;i++) if(mask[fo[i]]){double e=y[i]-b0-b1*x[i],l=log(e*e+del),z=e/sqrt(sm[bi[i]]>1e-12?sm[bi[i]]:1e-12);
     sl[bi[i]]+=l;se[bi[i]]+=z;SL+=l;Sz+=z;Szz+=z*z;Szl+=z*l;Szzz+=z*z*z;}
  if(label==3){ /* t = e^2 - g * s_b * e, pooled skewness g */
     double g=(Szzz/N)/pow(Szz/N,1.5); for(int b=0;b<B;b++){double v=nb[b]>0?sm[b]-g*sm[b]*se[b]/nb[b]:m2; s2out[b]=v; w[b]=1/(v>floor_?v:floor_);} return (int)N; }
  if(label==2){ /* pooled within-bin slope of l on z */
     double num=0,den=0; for(int b=0;b<B;b++) if(nb[b]>0){num-=sl[b]*se[b]/nb[b];den-=se[b]*se[b]/nb[b];} num+=Szl;den+=Szz; bb=num/den; }
  if(label==4||label==5){ /* tilted square e^2 exp(min(-c z, 3|c|)), z = e / first-stage bin scale; label 5 solves for c separately in each quarter of the bins */
     int ng=label==5?4:1,M=0; double*z=work+4*B,*t=z+n,T=0; int*ib=(int*)(t+n); for(int b=0;b<B;b++)sl[b]=0;
     for(int gq=0;gq<ng;gq++){ M=0; for(int i=0;i<n;i++) if(mask[fo[i]]&&bi[i]*ng/B==gq){double q=sm[bi[i]]; z[M]=(y[i]-b0-b1*x[i])/sqrt(q>1e-12?q:1e-12); ib[M++]=bi[i];}
       double c=tilt_root(z,M),cap=3*fabs(c),f=1; for(int i=0;i<M;i++){double u=-c*z[i]; t[i]=z[i]*z[i]*fexp(u<cap?u:cap);}
       if(ng>1){ double a=0,a2=0; for(int i=0;i<M;i++){a+=t[i];a2+=z[i]*z[i];} f=a>0?a2/a:1; }   /* different exponents: put the groups on the scale of the squares */
       for(int i=0;i<M;i++){double q=t[i]*sm[ib[i]]*f; sl[ib[i]]+=q; T+=q;} work[3*B]=c; }
     double fl=floor_*T/N/m2; for(int b=0;b<B;b++){double v=nb[b]>0?sl[b]/nb[b]:T/N; s2out[b]=v; w[b]=1/(v>fl?v:fl);} return (int)N; }
  double lbar=(SL-bb*Sz)/N, sc=0; for(int b=0;b<B;b++){double f=nb[b]>0?(sl[b]-bb*se[b])/nb[b]:lbar; s2out[b]=exp(f);}
  /* the common factor exp(E log U^2) is the same for all folds and is left alone; the floor is taken in proportion to the geometric mean */
  sc=floor_*exp(lbar)/m2; work[3*B]=bb; if(B>1)work[3*B+1]=sc; if(B>2)work[3*B+2]=del;
  for(int b=0;b<B;b++){double v=s2out[b]; w[b]=1/(v>sc?v:sc);} return (int)N; }

/* out: R * nd * NQ
 0 slope error  1 HC3 variance  2 leave-one-out correction  3 leave-two-folds-out correction  4 HC0 variance
 5 sum_k S_k^2 (contrast a=x-1, scale 1/m)  6 sum over mutual ordered pairs S_k S_l  7 sum over other ordered pairs
 8 sum over directed 3-cycles S_a S_b S_c  9 sum_k S_k   10 classical WLS variance  11 slope score sum_k S_k^2  12 slope score mutual  13 slope score other
 16-18 linearized slope (fixed centre mu*, fixed denominator D*): marginal, mutual, other   19 denominator / n
 14 marginal score variance with true errors (HC0 form) 15 leave-one-out correction for the contrast with true errors */
int simbins(int64_t R,uint64_t seed,int n,int K,int B,int dgp,int law,double par,double floor_,int nd,const int*Ts,const int*labels,const int*kinds,const double*mus,const double*Dss,int want_fold,double*out){
  rng_t r; seed_rng(&r,seed); int m=n/K;
  double*x=malloc(8*n),*e=malloc(8*n),*y=malloc(8*n),*sg=malloc(8*n); int*fo=malloc(4*n),*bi=malloc(4*n); double*x2=malloc(8*n),*y2=malloc(8*n); int*bi2=malloc(4*n); int ext=0; for(int d=0;d<nd;d++) if(kinds[d]==3) ext=1; cell_t*C2=malloc(sizeof(cell_t)*K*B); double*Sl=malloc(8*K);
  cell_t*C=malloc(sizeof(cell_t)*K*B);
  double*W=malloc(8*K*B),*S2=malloc(8*K*B),*NBt=malloc(8*K*B),*B0=malloc(8*K),*B1=malloc(8*K),*AX=malloc(8*4*K*B),*work=malloc(8*4*B+24*n),*tmpw=malloc(8*B),*tmps=malloc(8*B),*tmpn=malloc(8*B);
  double*S=malloc(8*K),*Ss=malloc(8*K),*G=malloc(8*K*K*B),*Gt=malloc(8*K*K*B),*D=malloc(8*K*K); double*wi=malloc(8*n);
  int*mask=malloc(4*K);
  for(int64_t rep=0;rep<R;rep++){
    for(int i=0;i<n;i++){ double z=norm(&r); x[i]=1+z; double v=varfun(dgp,x[i]); sg[i]=sqrt(v); e[i]=sg[i]*err(&r,law,par)*(law==7&&x[i]<1?-1:1); y[i]=1+x[i]+e[i]; fo[i]=i/m<K?i/m:K-1; int b=(int)(Phi(z)*B); bi[i]=b<B?b:B-1; }
    memset(C,0,sizeof(cell_t)*K*B);
    for(int i=0;i<n;i++){cell_t*c=&C[fo[i]*B+bi[i]];c->n+=1;c->sx+=x[i];c->sxx+=x[i]*x[i];c->sy+=y[i];c->sxy+=x[i]*y[i];c->syy+=y[i]*y[i];}
    if(ext){ /* independent copy of the data, used only to train weights (kind 3) */
      for(int i=0;i<n;i++){ double z=norm(&r); x2[i]=1+z; double sd=sqrt(varfun(dgp,x2[i])); y2[i]=1+x2[i]+sd*err(&r,law,par)*(law==7&&x2[i]<1?-1:1); int b=(int)(Phi(z)*B); bi2[i]=b<B?b:B-1; }
      memset(C2,0,sizeof(cell_t)*K*B); for(int i=0;i<n;i++){cell_t*c=&C2[fo[i]*B+bi2[i]];c->n+=1;c->sx+=x2[i];c->sxx+=x2[i]*x2[i];c->sy+=y2[i];c->sxy+=x2[i]*y2[i];c->syy+=y2[i]*y2[i];} }
    for(int d=0;d<nd;d++){ const int*T=Ts+d*K*K; double*o=out+(rep*nd+d)*NQ; for(int q=0;q<NQ;q++)o[q]=0; int lab=labels[d],kind=kinds[d];
      if(kind==0||kind==3) for(int k=0;k<K;k++){ int ok=kind==0?fit_bins(n,K,B,x,y,fo,bi,C,T+k*K,lab,floor_,W+k*B,S2+k*B,B0+k,B1+k,NBt+k*B,work):fit_bins(n,K,B,x2,y2,fo,bi2,C2,T+k*K,lab,floor_,W+k*B,S2+k*B,B0+k,B1+k,NBt+k*B,work);
          for(int b=0;b<B;b++)AX[(k*4+0)*B+b]=work[2*B+b]; AX[(k*4+1)*B]=work[3*B];AX[(k*4+2)*B]=B>1?work[3*B+1]:1;AX[(k*4+3)*B]=B>2?work[3*B+2]:0; if(!ok){ for(int b=0;b<B;b++){W[k*B+b]=1/0.6;S2[k*B+b]=0.6;NBt[k*B+b]=0;} } }
      double s0=0,s1=0,s2=0,t0=0,t1=0;
      for(int i=0;i<n;i++){ double w=(kind==0||kind==3)?W[fo[i]*B+bi[i]]:(kind==1?1.0:1/(sg[i]*sg[i])); wi[i]=w; s0+=w;s1+=w*x[i];s2+=w*x[i]*x[i];t0+=w*y[i];t1+=w*x[i]*y[i]; }
      double det=s0*s2-s1*s1,b1=(s0*t1-s1*t0)/det,b0=(t0-b1*s1)/s0,xb=s1/s0,Dn=s2-s1*s1/s0;
      double v3=0,v0=0,vc=0; for(int k=0;k<K;k++){S[k]=0;Ss[k]=0;Sl[k]=0;} double v0t=0; double mst=mus?mus[d]:1,Dst=Dss?Dss[d]*n:Dn; o[19]=Dn/n;
      for(int i=0;i<n;i++){ double u=y[i]-b0-b1*x[i],a=x[i]-xb,w=wi[i],h=w*(1/s0+a*a/Dn),g=a*w*u; v0+=g*g; g/=(1-h); v3+=g*g; vc+=w*u*u;
         double q=(x[i]-1)*w*e[i]; S[fo[i]]+=q; v0t+=q*q; Ss[fo[i]]+=a*w*e[i]; Sl[fo[i]]+=(x[i]-mst)*w*e[i]/Dst; }
      o[0]=b1-1; o[1]=v3/(Dn*Dn); if(!want_fold) o[3]=xb; o[4]=v0/(Dn*Dn); o[10]=vc/(n-2)/Dn; o[14]=v0t/m;
      double sq=1/sqrt((double)m),ss=1/Dn; for(int k=0;k<K;k++){S[k]*=sq;Ss[k]*=ss;}
      for(int k=0;k<K;k++){o[5]+=S[k]*S[k];o[9]+=S[k];o[11]+=Ss[k]*Ss[k];o[16]+=Sl[k]*Sl[k]; for(int l=0;l<K;l++) if(l!=k){ if(T[k*K+l]&&T[l*K+k]){o[6]+=S[k]*S[l];o[12]+=Ss[k]*Ss[l];o[17]+=Sl[k]*Sl[l];} else {o[7]+=S[k]*S[l];o[13]+=Ss[k]*Ss[l];o[18]+=Sl[k]*Sl[l];} }}
      for(int a=0;a<K;a++)for(int b=0;b<K;b++)if(b!=a&&T[a*K+b])for(int c=0;c<K;c++)if(c!=a&&c!=b&&T[b*K+c]&&T[c*K+a]) o[8]+=S[a]*S[b]*S[c]/3;
      if(kind!=0) continue;
      int own=0; for(int k=0;k<K;k++) if(T[k*K+k]) own=1; if(own) continue;
      /* exact leave-one-out mutual influence, pilot residuals held fixed */
      if(lab<=2){ memset(G,0,8*K*K*B); memset(Gt,0,8*K*K*B);
        for(int i=0;i<n;i++){ int k=fo[i],b=bi[i]; double u=y[i]-b0-b1*x[i],a=x[i]-xb,h=wi[i]*(1/s0+a*a/Dn); double A=a*u/(1-h),At=(x[i]-1)*e[i];
          for(int l=0;l<K;l++) if(l!=k&&T[l*K+k]&&T[k*K+l]){ double nn=NBt[l*B+b],ei=y[i]-B0[l]-B1[l]*x[i],v=S2[l*B+b],vm,flo=floor_;
             if(lab==0){ vm=nn>1?(nn*v-ei*ei)/(nn-1):v; if(vm<0)vm=0; }
             else { double sb=AX[(l*4+0)*B+b],bb=AX[(l*4+1)*B],sc=AX[(l*4+2)*B],del=AX[(l*4+3)*B]; double li=log(ei*ei+del)-bb*ei/sqrt(sb>1e-12?sb:1e-12); vm=nn>1?exp((nn*log(v)-li)/(nn-1)):v; flo=sc; }
             double dw=W[l*B+b]-1/(vm>flo?vm:flo); G[(k*K+l)*B+b]+=A*dw; Gt[(k*K+l)*B+b]+=At*dw; } }
        double c=0,ct=0; for(int k=0;k<K;k++)for(int l=0;l<K;l++) if(l!=k&&T[l*K+k]&&T[k*K+l]) for(int b=0;b<B;b++){c+=G[(k*K+l)*B+b]*G[(l*K+k)*B+b];ct+=Gt[(k*K+l)*B+b]*Gt[(l*K+k)*B+b];}
        o[2]=c/(Dn*Dn); o[15]=ct/m; }
      /* leave-one-fold-out of the training set: D[k][l] = S_k(w_k) - S_k(w_k trained without fold l) */
      if(want_fold){ memset(D,0,8*K*K);
        for(int k=0;k<K;k++)for(int l=0;l<K;l++) if(l!=k&&T[k*K+l]&&T[l*K+k]){ double tb0,tb1; for(int j=0;j<K;j++)mask[j]=T[k*K+j]; mask[l]=0;
           int ok=fit_bins(n,K,B,x,y,fo,bi,C,mask,lab,floor_,tmpw,tmps,&tb0,&tb1,tmpn,work); if(!ok) for(int b=0;b<B;b++)tmpw[b]=1/0.6;
           double q=0; for(int i=k*m;i<(k==K-1?n:(k+1)*m);i++){ double u=y[i]-b0-b1*x[i],a=x[i]-xb,h=wi[i]*(1/s0+a*a/Dn); q+=a*u/(1-h)*(wi[i]-tmpw[bi[i]]); } D[k*K+l]=q; }
        double c=0; for(int k=0;k<K;k++)for(int l=0;l<K;l++) c+=D[k*K+l]*D[l*K+k]; o[3]=c/(Dn*Dn); }
    }
  }
  free(x2);free(y2);free(bi2);free(C2);free(Sl);free(AX);free(x);free(e);free(y);free(sg);free(fo);free(bi);free(C);free(W);free(S2);free(NBt);free(B0);free(B1);free(work);free(tmpw);free(tmps);free(tmpn);free(S);free(Ss);free(G);free(Gt);free(D);free(wi);free(mask);
  return 0; }

/* out: R x nd x 3: error of the averaged slope, HC3 variance of the averaged contributions, average of the single-split HC3 variances plus the spread between splits */
int simrepeat(int64_t R,uint64_t seed,int n,int K,int B,int dgp,int law,double par,double floor_,int nd,const int*Ts,const int*labels,int nsplit,double*out){
  rng_t r; seed_rng(&r,seed); int m=n/K; double*x=malloc(8*n),*e=malloc(8*n),*y=malloc(8*n),*sg=malloc(8*n),*G=malloc(8L*n*nd),*work=malloc(8*4*B+24*n),*W=malloc(8*K*B),*S2=malloc(8*B),*N=malloc(8*B),*bs=malloc(8*nd*nsplit),*vs=malloc(8*nd*nsplit); int*fo=malloc(4*n),*bi=malloc(4*n); cell_t*C=malloc(sizeof(cell_t)*K*B);
  for(int64_t rep=0;rep<R;rep++){ for(int i=0;i<n;i++){ double z=norm(&r); x[i]=1+z; sg[i]=sqrt(varfun(dgp,x[i])); e[i]=sg[i]*err(&r,law,par)*(law==7&&x[i]<1?-1:1); y[i]=1+x[i]+e[i]; int b=(int)(Phi(z)*B); bi[i]=b<B?b:B-1; fo[i]=i/m<K?i/m:K-1; }
    memset(G,0,8L*n*nd);
    for(int s=0;s<nsplit;s++){ if(s) for(int i=n-1;i>0;i--){int j=(int)(unif(&r)*(i+1)),q=fo[i];fo[i]=fo[j];fo[j]=q;}
      memset(C,0,sizeof(cell_t)*K*B); for(int i=0;i<n;i++){cell_t*c=&C[fo[i]*B+bi[i]];c->n+=1;c->sx+=x[i];c->sxx+=x[i]*x[i];c->sy+=y[i];c->sxy+=x[i]*y[i];c->syy+=y[i]*y[i];}
      for(int d=0;d<nd;d++){ double a0,a1,s0=0,s1=0,s2=0,t0=0,t1=0; for(int k=0;k<K;k++) fit_bins(n,K,B,x,y,fo,bi,C,Ts+d*K*K+k*K,labels[d],floor_,W+k*B,S2,&a0,&a1,N,work);
        for(int i=0;i<n;i++){double w=W[fo[i]*B+bi[i]];s0+=w;s1+=w*x[i];s2+=w*x[i]*x[i];t0+=w*y[i];t1+=w*x[i]*y[i];}
        double b1=(s0*t1-s1*t0)/(s0*s2-s1*s1),b0=(t0-b1*s1)/s0,xb=s1/s0,Dn=s2-s1*s1/s0,v=0; for(int i=0;i<n;i++){double w=W[fo[i]*B+bi[i]],a=x[i]-xb,h=w*(1/s0+a*a/Dn),g=a*w*(y[i]-b0-b1*x[i])/(1-h)/Dn; v+=g*g; G[(long)d*n+i]+=g/nsplit;}
        bs[d*nsplit+s]=b1-1; vs[d*nsplit+s]=v; } }
    for(int d=0;d<nd;d++){ double*o=out+(rep*nd+d)*3,b=0,v=0,q=0,h=0; for(int s=0;s<nsplit;s++){b+=bs[d*nsplit+s]/nsplit;v+=vs[d*nsplit+s]/nsplit;} for(int s=0;s<nsplit;s++)q+=(bs[d*nsplit+s]-b)*(bs[d*nsplit+s]-b)/nsplit; for(int i=0;i<n;i++)h+=G[(long)d*n+i]*G[(long)d*n+i]; o[0]=b;o[1]=h;o[2]=v+q; } }
  free(x);free(e);free(y);free(sg);free(G);free(work);free(W);free(S2);free(N);free(bs);free(vs);free(fo);free(bi);free(C); return 0; }

/* weighted regression with cross-fitted binned weights from scratch; u receives residual/(1-leverage) */
static void wls_from_scratch(int n,int K,int B,const double*x,const double*y,const int*fo,const int*bi,cell_t*C,const int*T,int lab,double fl,double*W,double*S2,double*N,double*work,double*u,double*b0,double*b1,double*se){
  double a0,a1,s0=0,s1=0,s2=0,t0=0,t1=0; memset(C,0,sizeof(cell_t)*K*B);
  for(int i=0;i<n;i++){cell_t*c=&C[fo[i]*B+bi[i]];c->n+=1;c->sx+=x[i];c->sxx+=x[i]*x[i];c->sy+=y[i];c->sxy+=x[i]*y[i];c->syy+=y[i]*y[i];}
  for(int k=0;k<K;k++) fit_bins(n,K,B,(double*)x,(double*)y,(int*)fo,(int*)bi,C,(int*)T+k*K,lab,fl,W+k*B,S2,&a0,&a1,N,work);
  for(int i=0;i<n;i++){double w=W[fo[i]*B+bi[i]];s0+=w;s1+=w*x[i];s2+=w*x[i]*x[i];t0+=w*y[i];t1+=w*x[i]*y[i];}
  double q1=(s0*t1-s1*t0)/(s0*s2-s1*s1),q0=(t0-q1*s1)/s0,xb=s1/s0,Dn=s2-s1*s1/s0,v=0;
  for(int i=0;i<n;i++){double w=W[fo[i]*B+bi[i]],a=x[i]-xb,h=w*(1/s0+a*a/Dn),r=(y[i]-q0-q1*x[i])/(1-h),g=a*w*r; u[i]=r; v+=g*g;} *b0=q0;*b1=q1;*se=sqrt(v)/Dn; }
/* bootstrap tests that refit the weights in every draw.
   out: R x nd x 5: error of the slope, t statistic, p values of the wild bootstrap with random signs, the wild bootstrap with Mammen multipliers, and resampling of pairs within folds */
int simboot(int64_t R,uint64_t seed,int n,int K,int B,int dgp,int law,double par,double floor_,int nd,const int*Ts,const int*labels,int nb,double*out){
  rng_t r; seed_rng(&r,seed); int m=n/K; double*x=malloc(8*n),*y=malloc(8*n),*xs=malloc(8*n),*ys=malloc(8*n),*u=malloc(8*n),*us=malloc(8*n),*work=malloc(8*4*B+24*n),*W=malloc(8*K*B),*S2=malloc(8*B),*N=malloc(8*B); int*fo=malloc(4*n),*bi=malloc(4*n),*bs=malloc(4*n); cell_t*C=malloc(sizeof(cell_t)*K*B);
  const double g=sqrt(5.),lo=(1-g)/2,hi=(1+g)/2,pl=(g+1)/(2*g);
  for(int64_t rep=0;rep<R;rep++){ for(int i=0;i<n;i++){ double z=norm(&r); x[i]=1+z; y[i]=1+x[i]+sqrt(varfun(dgp,x[i]))*err(&r,law,par)*(law==7&&x[i]<1?-1:1); int b=(int)(Phi(z)*B); bi[i]=b<B?b:B-1; fo[i]=i/m<K?i/m:K-1; }
    for(int d=0;d<nd;d++){ double*o=out+(rep*nd+d)*5,b0,b1,se,c0,c1,sb; int cnt[3]={0,0,0}; const int*T=Ts+d*K*K; wls_from_scratch(n,K,B,x,y,fo,bi,C,T,labels[d],floor_,W,S2,N,work,u,&b0,&b1,&se); double t=fabs(b1-1)/se;
      for(int q=0;q<nb;q++) for(int kind=0;kind<3;kind++){
        if(kind<2) for(int i=0;i<n;i++){ double v=kind==0?((nxt(&r)>>63)?1.:-1.):(unif(&r)<pl?lo:hi); ys[i]=b0+b1*x[i]+u[i]*v; }
        else for(int i=0;i<n;i++){ int k=fo[i],s=k*m,len=(k==K-1?n-s:m),j=s+(int)(unif(&r)*len); xs[i]=x[j]; ys[i]=y[j]; bs[i]=bi[j]; }
        wls_from_scratch(n,K,B,kind<2?x:xs,ys,fo,kind<2?bi:bs,C,T,labels[d],floor_,W,S2,N,work,us,&c0,&c1,&sb); cnt[kind]+=fabs(c1-b1)/sb>=t; }
      o[0]=b1-1;o[1]=(b1-1)/se; for(int kind=0;kind<3;kind++)o[2+kind]=(1.+cnt[kind])/(nb+1.); } }
  free(x);free(y);free(xs);free(ys);free(u);free(us);free(work);free(W);free(S2);free(N);free(fo);free(bi);free(bs);free(C); return 0; }
