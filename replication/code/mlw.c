/* mlw.c -- compact learners for a conditional variance function.
   rf      regression tree / random forest (CART splits, squared error)
   mlp     one-hidden-layer ReLU network, full-batch AdamW; loss 0 Gaussian quasi-likelihood t*exp(-f)+f, loss 1 squared error
   enet_cv lasso / elastic net by coordinate descent, penalty chosen by cross-validation
   sboost  sandwich boosting (Young and Shah 2024) for independent observations, linear base learner on a penalized basis
   Every routine takes the full matrix X (n x p, row major) with index lists for training and prediction. */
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
static inline int rint_(rng_t*r,int n){return (int)(unif(r)*n);}
static inline double norm(rng_t*r){ if(r->has){r->has=0;return r->sp;} double u,v,s;
  do{u=2*unif(r)-1;v=2*unif(r)-1;s=u*u+v*v;}while(s>=1||s==0); s=sqrt(-2*log(s)/s); r->sp=v*s;r->has=1;return u*s;}
typedef struct {double v;int i;} vi_t;
static int cmpvi(const void*a,const void*b){double x=((const vi_t*)a)->v,y=((const vi_t*)b)->v;return x<y?-1:x>y;}

/* ---------------------------------------------------------------- trees and forests */
typedef struct {int f,l,r;double thr,val;} nd_t;
int rf(const double*X,int n,int p,const double*t,int ntr,const int*tr,int nte,const int*te,int ntree,int mtry,int minleaf,int maxdepth,int boot,uint64_t seed,double*pred,double*tp,unsigned char*ib){
  rng_t r;seed_rng(&r,seed); int*ord=malloc(4L*ntr*p),*rk=malloc(4L*ntr*p); double*V=malloc(8L*ntr*p),*ys=malloc(8*ntr); vi_t*tmp=malloc(sizeof(vi_t)*ntr);
  for(int i=0;i<ntr;i++) ys[i]=t[i];
  for(int f=0;f<p;f++){ for(int i=0;i<ntr;i++){tmp[i].v=X[(long)tr[i]*p+f];tmp[i].i=i;} qsort(tmp,ntr,sizeof(vi_t),cmpvi);
    for(int q=0;q<ntr;q++){ord[(long)f*ntr+q]=tmp[q].i;rk[(long)f*ntr+tmp[q].i]=q;V[(long)f*ntr+q]=tmp[q].v;} }
  int*idx=malloc(4*ntr),*c=malloc(4*ntr),*mem=malloc(4*ntr),*srt=malloc(4*ntr),*fe=malloc(4*p),*st=malloc(4*4*(2*ntr+4)); nd_t*T=malloc(sizeof(nd_t)*(2*ntr+4));
  for(int j=0;j<nte;j++)pred[j]=0; for(int f=0;f<p;f++)fe[f]=f;
  for(int b=0;b<ntree;b++){
    if(boot){memset(c,0,4*ntr);for(int i=0;i<ntr;i++)c[rint_(&r,ntr)]++;} else for(int i=0;i<ntr;i++)c[i]=1;
    int u=0;for(int i=0;i<ntr;i++){ if(c[i])idx[u++]=i; mem[i]=0; if(ib)ib[(long)b*ntr+i]=c[i]>0; }
    int nn=1,sp=0; st[0]=0;st[1]=u;st[2]=0;st[3]=0;sp=1; int tag=0;
    while(sp){ sp--; int lo=st[4*sp],hi=st[4*sp+1],dep=st[4*sp+2],me=st[4*sp+3]; int m=hi-lo; double N=0,S=0,Q=0;
      for(int a=lo;a<hi;a++){int i=idx[a];N+=c[i];S+=c[i]*ys[i];Q+=c[i]*ys[i]*ys[i];} T[me].val=S/N;T[me].f=-1;
      if(N<2*minleaf||dep>=maxdepth||Q-S*S/N<=1e-14*(Q+1e-300)) continue;
      double best=S*S/N*(1+1e-12)+1e-300;int bf=-1;double bt=0; int scan=((double)m*m*0.25>ntr); if(scan){tag++;for(int a=lo;a<hi;a++)mem[idx[a]]=tag;}
      for(int q=0;q<mtry;q++){ int z=q+rint_(&r,p-q),f=fe[z];fe[z]=fe[q];fe[q]=f; const int*of=ord+(long)f*ntr,*rf_=rk+(long)f*ntr; const double*vf=V+(long)f*ntr; int k=0;
        if(scan){for(int a=0;a<ntr;a++)if(mem[of[a]]==tag)srt[k++]=a;}
        else {for(int a=lo;a<hi;a++){int v=rf_[idx[a]],w=k++;while(w>0&&srt[w-1]>v){srt[w]=srt[w-1];w--;}srt[w]=v;}}
        double nl=0,sl=0; for(int a=0;a<k-1;a++){int i=of[srt[a]];nl+=c[i];sl+=c[i]*ys[i]; if(nl<minleaf)continue; double nr=N-nl; if(nr<minleaf)break;
          if(vf[srt[a+1]]>vf[srt[a]]){double sr=S-sl,g=sl*sl/nl+sr*sr/nr;if(g>best){best=g;bf=f;bt=0.5*(vf[srt[a]]+vf[srt[a+1]]);}} } }
      if(bf<0) continue; int a=lo,z=hi-1; const int*rf_=rk+(long)bf*ntr;const double*vf=V+(long)bf*ntr;
      while(a<=z){ if(vf[rf_[idx[a]]]<=bt)a++; else {int w=idx[a];idx[a]=idx[z];idx[z]=w;z--;} }
      T[me].f=bf;T[me].thr=bt;T[me].l=nn;T[me].r=nn+1; st[4*sp]=lo;st[4*sp+1]=a;st[4*sp+2]=dep+1;st[4*sp+3]=nn;sp++; st[4*sp]=a;st[4*sp+1]=hi;st[4*sp+2]=dep+1;st[4*sp+3]=nn+1;sp++; nn+=2; }
    for(int j=0;j<nte;j++){const double*x=X+(long)te[j]*p;int q=0;while(T[q].f>=0)q=x[T[q].f]<=T[q].thr?T[q].l:T[q].r; pred[j]+=T[q].val; if(tp)tp[(long)b*nte+j]=T[q].val;} }
  for(int j=0;j<nte;j++)pred[j]/=ntree;
  free(ord);free(rk);free(V);free(ys);free(tmp);free(idx);free(c);free(mem);free(srt);free(fe);free(st);free(T);return 0;}

/* ---------------------------------------------------------------- neural network */
int mlp(const double*X,int n,int p,const double*t,int ntr,const int*tr,int nte,const int*te,int H,int epochs,double lr,double wd,int loss,uint64_t seed,double*pred,double*trace){
  rng_t r;seed_rng(&r,seed); int P=p*H+2*H+1; float*w=malloc(4*P),*g=malloc(4*P),*m=calloc(P,4),*v=calloc(P,4),*Z=malloc(4L*ntr*p),*Zt=malloc(4L*nte*p),*y=malloc(4*ntr),*a=malloc(4*H),*d=malloc(4*H);
  for(int j=0;j<p;j++){double s=0,q=0;for(int i=0;i<ntr;i++){double x=X[(long)tr[i]*p+j];s+=x;q+=x*x;} s/=ntr;q=sqrt(q/ntr-s*s+1e-12);
    for(int i=0;i<ntr;i++)Z[(long)i*p+j]=(X[(long)tr[i]*p+j]-s)/q; for(int i=0;i<nte;i++){double z=(X[(long)te[i]*p+j]-s)/q;Zt[(long)i*p+j]=z>5?5:(z<-5?-5:z);}}
  double mu=0,sd=0;for(int i=0;i<ntr;i++)mu+=t[i];mu/=ntr; if(loss==0){sd=mu;for(int i=0;i<ntr;i++)y[i]=t[i]/mu;} else {for(int i=0;i<ntr;i++)sd+=(t[i]-mu)*(t[i]-mu);sd=sqrt(sd/ntr+1e-300);for(int i=0;i<ntr;i++)y[i]=(t[i]-mu)/sd;}
  float*W1=w,*b1=w+p*H,*W2=b1+H,*b2=W2+H,*g1=g,*h1=g+p*H,*g2=h1+H,*h2=g2+H; double sc=sqrt(2.0/p); if(sc>1)sc=1;
  for(int q=0;q<p*H;q++)W1[q]=sc*norm(&r); for(int h=0;h<H;h++){b1[h]=0.5*norm(&r);W2[h]=norm(&r)/sqrt(H)*0.3;} *b2=0;
  double p1=1,p2=1; for(int e=0;e<epochs;e++){ memset(g,0,4*P); double L=0;
    for(int i=0;i<ntr;i++){ const float*z=Z+(long)i*p; for(int h=0;h<H;h++)a[h]=b1[h]; for(int j=0;j<p;j++){float zz=z[j];const float*wj=W1+j*H;for(int h=0;h<H;h++)a[h]+=zz*wj[h];}
      float f=*b2;for(int h=0;h<H;h++){a[h]=a[h]>0?a[h]:0;f+=a[h]*W2[h];} float dl; if(loss==0){float fc=f>6?6:(f<-6?-6:f);float q=y[i]*expf(-fc);L+=q+fc;dl=(f==fc)?1-q:0;} else {dl=f-y[i];L+=0.5*dl*dl;}
      dl/=ntr;*h2+=dl;for(int h=0;h<H;h++){g2[h]+=dl*a[h];d[h]=a[h]>0?dl*W2[h]:0;h1[h]+=d[h];} for(int j=0;j<p;j++){float zz=z[j];float*gj=g1+j*H;for(int h=0;h<H;h++)gj[h]+=zz*d[h];} }
    if(trace)trace[e]=L/ntr; p1*=0.9;p2*=0.999;float s1=lr/(1-p1),s2=1/(1-p2); int nw=p*H;
    for(int q=0;q<P;q++){m[q]=0.9f*m[q]+0.1f*g[q];v[q]=0.999f*v[q]+0.001f*g[q]*g[q];float dec=(q<nw||(q>=nw+H&&q<nw+2*H))?(float)(lr*wd)*w[q]:0;w[q]-=s1*m[q]/(sqrtf(v[q]*s2)+1e-8f)+dec;} }
  for(int i=0;i<nte;i++){const float*z=Zt+(long)i*p;for(int h=0;h<H;h++)a[h]=b1[h];for(int j=0;j<p;j++){float zz=z[j];const float*wj=W1+j*H;for(int h=0;h<H;h++)a[h]+=zz*wj[h];} float f=*b2;for(int h=0;h<H;h++)f+=(a[h]>0?a[h]:0)*W2[h];
    pred[i]=loss==0?mu*exp(f>6?6:(f<-6?-6:f)):mu+sd*f;}
  free(w);free(g);free(m);free(v);free(Z);free(Zt);free(y);free(a);free(d);return 0;}

/* ---------------------------------------------------------------- lasso / elastic net */
/* Z: q columns of length n0 (standardized); minimizes 1/(2n)|y-Zb|^2 + lam*(alpha|b|_1+(1-alpha)/2|b|^2) along a path */
static void enet_path(const double*Z,int n,int q,const double*y,double alpha,int nl,const double*lam,double*Bout,double tol){
  double*b=calloc(q,8),*r=malloc(8*n); int*act=malloc(4*q); memcpy(r,y,8*n);
  for(int l=0;l<nl;l++){ double la=lam[l]*alpha,l2=1+lam[l]*(1-alpha);
    for(int outer=0;outer<50;outer++){ int na=0;double mx=0;
      for(int j=0;j<q;j++){const double*z=Z+(long)j*n;double g=0;for(int i=0;i<n;i++)g+=z[i]*r[i];g=g/n+b[j];double nb=g>la?(g-la)/l2:(g<-la?(g+la)/l2:0);double d=nb-b[j];
        if(d!=0){for(int i=0;i<n;i++)r[i]-=d*z[i];b[j]=nb;if(fabs(d)>mx)mx=fabs(d);} if(nb!=0)act[na++]=j;}
      if(mx<tol)break;
      for(int it=0;it<200;it++){double mm=0;for(int k=0;k<na;k++){int j=act[k];const double*z=Z+(long)j*n;double g=0;for(int i=0;i<n;i++)g+=z[i]*r[i];g=g/n+b[j];double nb=g>la?(g-la)/l2:(g<-la?(g+la)/l2:0);double d=nb-b[j];
          if(d!=0){for(int i=0;i<n;i++)r[i]-=d*z[i];b[j]=nb;if(fabs(d)>mm)mm=fabs(d);}} if(mm<tol)break;} }
    memcpy(Bout+(long)l*q,b,8*q);} free(b);free(r);free(act);}
static void stdz(const double*X,int p,const int*id,int n,double*Z,double*mu,double*sd){for(int j=0;j<p;j++){double s=0,q=0;for(int i=0;i<n;i++)s+=X[(long)id[i]*p+j];s/=n;for(int i=0;i<n;i++){double d=X[(long)id[i]*p+j]-s;q+=d*d;}q=sqrt(q/n);if(q<1e-10)q=1e10;mu[j]=s;sd[j]=q;for(int i=0;i<n;i++)Z[(long)j*n+i]=(X[(long)id[i]*p+j]-s)/q;}}
int enet_cv(const double*X,int n,int p,const double*t,int ntr,const int*tr,int nte,const int*te,double alpha,int nl,double lmin,int nf,uint64_t seed,double*pred,double*coef,double*info){
  rng_t r;seed_rng(&r,seed); double*Z=malloc(8L*ntr*p),*mu=malloc(8*p),*sd=malloc(8*p),*y=malloc(8*ntr),*lam=malloc(8*nl),*B=malloc(8L*nl*p),*cv=calloc(nl,8);int*pm=malloc(4*ntr),*a=malloc(4*ntr),*ho=malloc(4*ntr);
  stdz(X,p,tr,ntr,Z,mu,sd);double ym=0;for(int i=0;i<ntr;i++)ym+=t[i];ym/=ntr;for(int i=0;i<ntr;i++)y[i]=t[i]-ym; double lm=0,ys=0;for(int i=0;i<ntr;i++)ys+=y[i]*y[i];ys=sqrt(ys/ntr)+1e-300;
  for(int j=0;j<p;j++){double g=0;for(int i=0;i<ntr;i++)g+=Z[(long)j*ntr+i]*y[i];g=fabs(g/ntr);if(g>lm)lm=g;} lm=lm/(alpha>0.05?alpha:0.05)+1e-12; for(int l=0;l<nl;l++)lam[l]=lm*pow(lmin,(double)l/(nl-1));
  for(int i=0;i<ntr;i++)pm[i]=i;for(int i=ntr-1;i>0;i--){int j=rint_(&r,i+1),w=pm[i];pm[i]=pm[j];pm[j]=w;}
  double*Z2=malloc(8L*ntr*p),*m2=malloc(8*p),*s2=malloc(8*p),*y2=malloc(8*ntr);
  for(int f=0;f<nf;f++){int k=0,h=0;for(int i=0;i<ntr;i++){if(i%nf==f)ho[h++]=pm[i];else a[k++]=tr[pm[i]];} double m0=0;int kk=0;for(int i=0;i<ntr;i++)if(i%nf!=f){y2[kk]=t[pm[i]];m0+=y2[kk++];}m0/=k;for(int i=0;i<k;i++)y2[i]-=m0;
    stdz(X,p,a,k,Z2,m2,s2);enet_path(Z2,k,p,y2,alpha,nl,lam,B,1e-4*ys);
    for(int l=0;l<nl;l++){const double*b=B+(long)l*p;double e=0;for(int i=0;i<h;i++){double q=m0;const double*x=X+(long)tr[ho[i]]*p;for(int j=0;j<p;j++)if(b[j]!=0)q+=b[j]*(x[j]-m2[j])/s2[j];double d=t[ho[i]]-q;e+=d*d;}cv[l]+=e/ntr;}}
  int bl=0;for(int l=1;l<nl;l++)if(cv[l]<cv[bl])bl=l; enet_path(Z,ntr,p,y,alpha,bl+1,lam,B,1e-5*ys);const double*b=B+(long)bl*p; int nz=0;
  for(int j=0;j<p;j++){if(b[j]!=0)nz++;if(coef)coef[j]=b[j]/sd[j];}
  for(int i=0;i<nte;i++){double q=ym;const double*x=X+(long)te[i]*p;for(int j=0;j<p;j++)if(b[j]!=0){double z=(x[j]-mu[j])/sd[j];z=z>5?5:(z<-5?-5:z);q+=b[j]*z;}pred[i]=q;} if(info){info[0]=lam[bl];info[1]=nz;info[2]=cv[bl];}
  free(Z);free(mu);free(sd);free(y);free(lam);free(B);free(cv);free(pm);free(a);free(ho);free(Z2);free(m2);free(s2);free(y2);return 0;}

/* ---------------------------------------------------------------- sandwich boosting, independent data */
static int chol(double*A,int q){for(int j=0;j<q;j++){double d=A[j*q+j];for(int k=0;k<j;k++)d-=A[j*q+k]*A[j*q+k];if(d<=0)return 0;d=sqrt(d);A[j*q+j]=d;for(int i=j+1;i<q;i++){double s=A[i*q+j];for(int k=0;k<j;k++)s-=A[i*q+k]*A[j*q+k];A[i*q+j]=s/d;}}return 1;}
static void csolve(const double*A,int q,double*b){for(int i=0;i<q;i++){double s=b[i];for(int k=0;k<i;k++)s-=A[i*q+k]*b[k];b[i]=s/A[i*q+i];}for(int i=q-1;i>=0;i--){double s=b[i];for(int k=i+1;k<q;k++)s-=A[k*q+i]*b[k];b[i]=s/A[i*q+i];}}
/* Boosting in function space: s <- max(s - h*u, 0.1), where u is a penalized-spline fit to the scores dL/ds_i.  xi2 = squared residual of the
   regressor of interest, e2 = squared outcome residual (or an adjusted label).  h is constant and set from the size of the first step. */
static void sb_run(const double*B,int q,const double*Pen,const double*xi2,const double*e2,const int*tr,const int*pos,int ntr,int M,double step,int nev,const int*ev,const int*epos,double*crit,double*sout){
  double*G=malloc(8L*q*q),*u=malloc(8*ntr),*s=malloc(8*ntr),*b=malloc(8*q),*sv=malloc(8*(nev+1)),h=0;memcpy(G,Pen,8L*q*q);
  for(int i=0;i<ntr;i++){const double*x=B+(long)tr[i]*q;for(int a=0;a<q;a++){double xa=x[a];if(xa!=0)for(int c=0;c<=a;c++)G[a*q+c]+=xa*x[c];}} for(int a=0;a<q;a++)for(int c=0;c<a;c++)G[c*q+a]=G[a*q+c]; chol(G,q);
  for(int i=0;i<ntr;i++)s[i]=1; for(int i=0;i<nev;i++)sv[i]=1;
  for(int m=0;m<=M;m++){ if(crit){double N=0,D=0;for(int i=0;i<nev;i++){double w=sv[i]*sv[i],x2=xi2[epos[i]];N+=x2*e2[epos[i]]*w*w;D+=x2*w;}crit[m]+=N/(D*D)*nev;} if(m==M)break;
    double N=0,D=0;for(int i=0;i<ntr;i++){double w=s[i]*s[i],x2=xi2[pos[i]];N+=x2*e2[pos[i]]*w*w;D+=x2*w;} double rr=N/D;
    for(int i=0;i<ntr;i++){double x2=xi2[pos[i]];u[i]=x2*s[i]*(e2[pos[i]]*s[i]*s[i]-rr)/(D*D);}   /* dL/ds_i up to the factor 4 */
    for(int a=0;a<q;a++)b[a]=0;for(int i=0;i<ntr;i++){const double*x=B+(long)tr[i]*q;double ui=u[i];for(int a=0;a<q;a++)b[a]+=ui*x[a];} csolve(G,q,b);
    double sm=0;for(int i=0;i<ntr;i++){const double*x=B+(long)tr[i]*q;double f=0;for(int a=0;a<q;a++)f+=b[a]*x[a];u[i]=f;sm+=f*f;} if(m==0)h=step/(sqrt(sm/ntr)+1e-300);
    for(int i=0;i<ntr;i++){s[i]-=h*u[i];if(s[i]<0.1)s[i]=0.1;}for(int i=0;i<nev;i++){const double*x=B+(long)ev[i]*q;double f=0;for(int a=0;a<q;a++)f+=b[a]*x[a];sv[i]-=h*f;if(sv[i]<0.1)sv[i]=0.1;} }
  if(sout)for(int i=0;i<nev;i++)sout[i]=sv[i];
  free(G);free(u);free(s);free(b);free(sv);}
int sboost(const double*B,int n,int q,const double*Pen,const double*xi2,const double*e2,int ntr,const int*tr,int nte,const int*te,int M,double step,int nf,uint64_t seed,double*pred,double*info){
  rng_t r;seed_rng(&r,seed);int*pm=malloc(4*ntr),*a=malloc(4*ntr),*ap=malloc(4*ntr),*h=malloc(4*ntr),*hp=malloc(4*ntr);double*cr=calloc(M+1,8);
  for(int i=0;i<ntr;i++)pm[i]=i;for(int i=ntr-1;i>0;i--){int j=rint_(&r,i+1),w=pm[i];pm[i]=pm[j];pm[j]=w;}
  for(int f=0;f<nf;f++){int k=0,l=0;for(int i=0;i<ntr;i++){if(i%nf==f){hp[l]=pm[i];h[l++]=tr[pm[i]];}else{ap[k]=pm[i];a[k++]=tr[pm[i]];}} sb_run(B,q,Pen,xi2,e2,a,ap,k,M,step,l,h,hp,cr,0);}
  int bm=0;for(int m=1;m<=M;m++)if(cr[m]<cr[bm])bm=m; for(int i=0;i<ntr;i++)pm[i]=i; sb_run(B,q,Pen,xi2,e2,tr,pm,ntr,bm,step,nte,te,0,0,pred);
  if(info){info[0]=bm;info[1]=cr[bm]/cr[0];} free(pm);free(a);free(ap);free(h);free(hp);free(cr);return 0;}
