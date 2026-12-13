/* Simulations of correlated RSD.  n agents, m houses, n>m.  Ranks 1..m, null = m+1.
   For an order d: front F = d[0..m-2], last pair i=d[m-1], j=d[m].  A mechanism specifies a partner
   front order F' (symmetric in law).  If L(F)!=L(F') and i,j disagree on them, the pair (F,F') gives
   gain (|r_i(L)-r_i(L')| + |r_j(L)-r_j(L')|)/4 in total expected rank (unbiased, by symmetry).
   Mechanisms:
     swap    : F' = F with its last two positions swapped               (last-pair RSD, f*)
     revk    : F' = F with its last k positions reversed, k=3..m-1       (k=m-1: full reversal)
     rand    : F' = independent uniform order of the same front agents
     revK<K> : reversal; if L(F)=L(F^rev) (self-paired), K extra i.i.d. front orders are drawn, the
               self-paired ones (plus F) are matched across different leftovers (exchangeable rule)
   mode exact (n=m+1, m<=7): exact expected gains per profile incl. "opt" = reversal + maximal re-pairing.
   Output per run: averages over profiles of total gain / n (per-agent expected rank improvement),
   and (exact mode) share of agents strictly better off and share of profiles where mechanism != RSD. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#define MAXN 220
#define MAXM 210
int REPS=20;
int n,m; int pref[MAXN][MAXM]; int rnk[MAXN][MAXM];
unsigned long long s[2]={0x9E3779B97F4A7C15ULL,0xD1B54A32D192ED03ULL};
static inline unsigned long long nx(void){unsigned long long s1=s[0];const unsigned long long s0=s[1];s[0]=s0;s1^=s1<<23;s[1]=s1^s0^(s1>>17)^(s0>>26);return s[1]+s0;}
static inline double U(void){return (nx()>>11)*(1.0/9007199254740992.0);}
static inline int RI(int k){return (int)(U()*k);}
double ps_rank(void){ /* probabilistic serial: expected rank per agent, null rank m+1 */
  double sup[MAXM]; for(int h=0;h<m;h++) sup[h]=1.0; double got[MAXN][MAXM]; memset(got,0,sizeof(got)); int cur[MAXN];
  double t=0; while(1){ int eaters[MAXM]; memset(eaters,0,sizeof(eaters)); int act=0;
    for(int a=0;a<n;a++){ cur[a]=-1; for(int l=0;l<m;l++) if(sup[pref[a][l]]>1e-12){cur[a]=pref[a][l];break;} if(cur[a]>=0){eaters[cur[a]]++;act++;} }
    if(!act||t>=1-1e-12) break; double dt=1-t; for(int h=0;h<m;h++) if(eaters[h]) dt=fmin(dt,sup[h]/eaters[h]);
    for(int a=0;a<n;a++) if(cur[a]>=0){ got[a][cur[a]]+=dt; sup[cur[a]]-=dt; } t+=dt; }
  double r=0; for(int a=0;a<n;a++){ double tot=0; for(int h=0;h<m;h++){ r+=got[a][h]*rnk[a][h]; tot+=got[a][h]; } r+=(1-tot)*(m+1); }
  return r/n; }
void shuffle(int *a,int k){for(int i=k-1;i>0;i--){int j=RI(i+1);int t=a[i];a[i]=a[j];a[j]=t;}}
double phi; int model; /* 0 = Mallows(phi) (phi=1: impartial culture) */
void sample_profile(void){
  int ref[MAXM]; for(int h=0;h<m;h++) ref[h]=h;
  for(int a=0;a<n;a++){
    int r[MAXM]; int len=0;
    for(int t=0;t<m;t++){ /* insert ref[t] at position p in 0..t with prob prop. phi^(t-p) */
      int p;
      if(phi>=1.0) p=RI(t+1); else { double tot=(1-pow(phi,t+1))/(1-phi); double u=U()*tot, acc=0; p=t;
        for(int q=t;q>=0;q--){ acc+=pow(phi,t-q); if(u<acc){p=q;break;} } }
      for(int z=len;z>p;z--) r[z]=r[z-1]; r[p]=ref[t]; len++; }
    for(int l=0;l<m;l++){pref[a][l]=r[l]; rnk[a][r[l]]=l+1;}
  }
}
int leftover(int *F,int K){ static int av[MAXM]; for(int h=0;h<m;h++) av[h]=1;
  for(int t=0;t<K;t++){int *p=pref[F[t]]; for(int l=0;l<m;l++) if(av[p[l]]){av[p[l]]=0;break;}}
  for(int h=0;h<m;h++) if(av[h]) return h; return -1; }   /* exactly one house left when K=m-1 */
static inline double pg(int i,int j,int L,int L2){
  if(L==L2) return 0; int pi=rnk[i][L]<rnk[i][L2], pj=rnk[j][L]<rnk[j][L2]; if(pi==pj) return 0;
  return (fabs(rnk[i][L]-rnk[i][L2])+fabs(rnk[j][L]-rnk[j][L2]))/4.0; }
/* exchangeable cross-leftover matching of a list; returns partner index of element 0 (or -1) */
int match_partner(int *lab,int N){
  int idx[4096]; for(int t=0;t<N;t++) idx[t]=t; shuffle(idx,N);
  int cnt[MAXM]; memset(cnt,0,sizeof(int)*m); for(int t=0;t<N;t++) cnt[lab[t]]++;
  int ord[MAXM]; int no=0; for(int h=0;h<m;h++) if(cnt[h]) ord[no++]=h;
  shuffle(ord,no); /* random tie-break, then stable sort by count desc */
  for(int a=1;a<no;a++){int x=ord[a],b=a; while(b>0&&cnt[ord[b-1]]<cnt[x]){ord[b]=ord[b-1];b--;} ord[b]=x;}
  int seq[4096],ns=0; for(int g=0;g<no;g++) for(int t=0;t<N;t++) if(lab[idx[t]]==ord[g]) seq[ns++]=idx[t];
  int half=N/2, pos=-1; for(int t=0;t<N;t++) if(seq[t]==0) pos=t;
  if(pos<half) return seq[pos+half]; if(pos<2*half) return seq[pos-half]; return -1; }
int main(int argc,char**argv){
  if(argc<8){fprintf(stderr,"usage: sim mode(exact|mc) n m phi profiles samples seed [K]\n");return 1;}
  int exact=!strcmp(argv[1],"exact"); n=atoi(argv[2]); m=atoi(argv[3]); phi=atof(argv[4]);
  int P=atoi(argv[5]); long S=atol(argv[6]); s[0]^=atoll(argv[7])*0x9E3779B97F4A7C15ULL; s[1]^=atoll(argv[7])*7919; for(int w=0;w<20;w++) nx();
  int Kx=argc>8?atoi(argv[8]):8; if(argc>9) REPS=atoi(argv[9]);
  int K=m-1; int depths[64]; int nd=0;
  { int cand[]={3,4,5,6,8,12,16,24,32,48,64,96,128}; for(int t=0;t<13;t++) if(cand[t]<K) depths[nd++]=cand[t]; if(K>=3) depths[nd++]=K; }
  if(exact){ nd=0; for(int k=3;k<=K;k++) depths[nd++]=k; }
  int nk=nd;
  int NM = 1 + nk + 1 + 1 + (exact?1:0); /* swap, rev3..revK, rand, revK<Kx>, opt */
  char names[32][32]; int c=0; sprintf(names[c++],"swap"); for(int t=0;t<nd;t++) sprintf(names[c++],"rev%d",depths[t]);
  sprintf(names[c++],"rand"); sprintf(names[c++],"rev+%d",Kx); if(exact) sprintf(names[c++],"opt");
  double sum[32]={0}, sq[32]={0}, better[32]={0}, differ[32]={0}; double rsdr=0, psr=0;
  for(int pr=0;pr<P;pr++){
    sample_profile(); double prof_ps=ps_rank(), prof_rsd=0; psr+=prof_ps/P;
    double g[32]={0}; static int anyb[32][MAXN]; memset(anyb,0,sizeof(anyb));
    if(!exact){
      int d[MAXN]; for(int a=0;a<n;a++) d[a]=a;
      for(long t=0;t<S;t++){
        shuffle(d,n); int *F=d; int i=d[m-1], j=d[m]; int L=leftover(F,K); int G[MAXN]; int mi=0;
        /* swap */ memcpy(G,F,sizeof(int)*K); {int x=G[K-1];G[K-1]=G[K-2];G[K-2]=x;} g[mi++]+=pg(i,j,L,leftover(G,K));
        int Lrev=-1;
        for(int t=0;t<nd;t++){ int k=depths[t]; memcpy(G,F,sizeof(int)*K); for(int a=0;a<k/2;a++){int x=G[K-k+a];G[K-k+a]=G[K-1-a];G[K-1-a]=x;}
          int L2=leftover(G,K); if(k==K) Lrev=L2; g[mi++]+=pg(i,j,L,L2); }
        /* RSD expected rank (per agent) via this order */
        { static int av[MAXM]; for(int h=0;h<m;h++) av[h]=1; double rs=0; for(int a=0;a<n;a++){ int ag=d[a]; int got=m+1; for(int l=0;l<m;l++) if(av[pref[ag][l]]){av[pref[ag][l]]=0; got=l+1; break;} rs+=got; } rsdr+=rs/n/S/P; prof_rsd+=rs/n/S; }
        if(K==2) Lrev=leftover((int[]){F[1],F[0]},2);
        /* rand */ memcpy(G,F,sizeof(int)*K); shuffle(G,K); g[mi++]+=pg(i,j,L,leftover(G,K));
        /* rev+Kx */
        if(Lrev!=L) g[mi++]+=pg(i,j,L,Lrev);
        else { int lab[4096]; int N=1; lab[0]=L;
          for(int e=0;e<Kx;e++){ memcpy(G,F,sizeof(int)*K); shuffle(G,K); int a1=leftover(G,K); int R2[MAXN]; for(int a=0;a<K;a++) R2[a]=G[K-1-a];
            if(leftover(R2,K)==a1) lab[N++]=a1; }
          int pt=match_partner(lab,N); g[mi++]+= (pt<0?0:pg(i,j,L,lab[pt])); }
      }
      for(int q=0;q<NM;q++){ double v=g[q]/S/n; sum[q]+=v; sq[q]+=v*v; }
      if(getenv("DUMP")){ fprintf(stderr,"P,%d,%.6f,%.6f",pr,prof_rsd,prof_ps); for(int q=0;q<NM;q++) fprintf(stderr,",%.8g",g[q]/S/n); fprintf(stderr,"\n"); }
      /* rsdr accumulated per order already divided by S; average over profiles */
    } else {
      /* exact: n=m+1, enumerate last pairs and all front orders */
      int fact=1; for(int a=2;a<=K;a++) fact*=a;
      static int ords[5040][8]; int no=0; int a0[8]; for(int a=0;a<K;a++) a0[a]=a;
      while(1){ memcpy(ords[no++],a0,sizeof(int)*K); int x=K-2; while(x>=0&&a0[x]>a0[x+1]) x--; if(x<0) break; int y=K-1; while(a0[y]<a0[x]) y--;
        int t=a0[x];a0[x]=a0[y];a0[y]=t; for(int l=x+1,r=K-1;l<r;l++,r--){t=a0[l];a0[l]=a0[r];a0[r]=t;} }
      double pcls = 2.0/(n*(n-1.0));
      for(int i=0;i<n;i++) for(int j=i+1;j<n;j++){
        int fr[8],nf=0; for(int a=0;a<n;a++) if(a!=i&&a!=j) fr[nf++]=a;
        static int Lo[5040]; int F[8],G[8];
        /* index lookup of orders: compute leftovers for all */
        for(int o=0;o<no;o++){ for(int a=0;a<K;a++) F[a]=fr[ords[o][a]]; Lo[o]=leftover(F,K); }
        /* helper to find index of a permutation of positions */
        #define IDX(p) ({int _r=0; for(int _a=0;_a<K;_a++){int _c=0; for(int _b=_a+1;_b<K;_b++) if(p[_b]<p[_a]) _c++; int _f=1; for(int _z=2;_z<K-_a;_z++) _f*=_z; _r+=_c*_f;} _r;})
        int mi=0; double cg;
        int pp[8];
        /* swap */ cg=0; for(int o=0;o<no;o++){ memcpy(pp,ords[o],sizeof(int)*K); int x=pp[K-1];pp[K-1]=pp[K-2];pp[K-2]=x; double v=pg(i,j,Lo[o],Lo[IDX(pp)]); cg+=v; if(v>0){anyb[mi][i]=anyb[mi][j]=1;} } g[mi++]+=pcls*cg/no;
        for(int tt=0;tt<nd;tt++){ int k=depths[tt]; cg=0; for(int o=0;o<no;o++){ memcpy(pp,ords[o],sizeof(int)*K); for(int a=0;a<k/2;a++){int x=pp[K-k+a];pp[K-k+a]=pp[K-1-a];pp[K-1-a]=x;} double v=pg(i,j,Lo[o],Lo[IDX(pp)]); cg+=v; if(v>0){anyb[mi][i]=anyb[mi][j]=1;} } g[mi++]+=pcls*cg/no; }
        /* rand */ cg=0; for(int o=0;o<no;o++) for(int o2=0;o2<no;o2++){ double v=pg(i,j,Lo[o],Lo[o2]); cg+=v; if(v>0){anyb[mi][i]=anyb[mi][j]=1;} } g[mi++]+=pcls*cg/((double)no*no);
        /* rev+Kx: estimated by sampling within the class (exact twin part) */
        { int rv[5040]; for(int o=0;o<no;o++){ for(int a=0;a<K;a++) pp[a]=ords[o][K-1-a]; rv[o]=IDX(pp);} 
          cg=0; long reps=REPS;
          for(int o=0;o<no;o++){ if(Lo[rv[o]]!=Lo[o]){ double v=pg(i,j,Lo[o],Lo[rv[o]]); cg+=v; if(v>0){anyb[mi][i]=anyb[mi][j]=1;} continue; }
            double acc=0; for(long r=0;r<reps;r++){ int lab[4096],N=1; lab[0]=Lo[o]; for(int e=0;e<Kx;e++){int o2=RI(no); if(Lo[rv[o2]]==Lo[o2]) lab[N++]=Lo[o2];}
              int pt=match_partner(lab,N); double v=(pt<0?0:pg(i,j,Lo[o],lab[pt])); acc+=v; if(v>0){anyb[mi][i]=anyb[mi][j]=1;} }
            cg+=acc/reps; }
          g[mi++]+=pcls*cg/no;
          /* opt: reversal twins + maximal re-pairing of the self-paired orders (largest-group-first halving) */
          int selfo[5040],ns=0; for(int o=0;o<no;o++) if(Lo[rv[o]]==Lo[o]) selfo[ns++]=o;
          int cnt[MAXM]; memset(cnt,0,sizeof(int)*m); for(int t=0;t<ns;t++) cnt[Lo[selfo[t]]]++;
          int gord[MAXM],ng=0; for(int h=0;h<m;h++) if(cnt[h]) gord[ng++]=h;
          for(int a=1;a<ng;a++){int x=gord[a],b=a; while(b>0&&cnt[gord[b-1]]<cnt[x]){gord[b]=gord[b-1];b--;} gord[b]=x;}
          int seq[5040],q=0; for(int gg=0;gg<ng;gg++) for(int t=0;t<ns;t++) if(Lo[selfo[t]]==gord[gg]) seq[q++]=selfo[t];
          cg=0; for(int o=0;o<no;o++) if(Lo[rv[o]]!=Lo[o]){ double v=pg(i,j,Lo[o],Lo[rv[o]]); cg+=v; if(v>0){anyb[mi][i]=anyb[mi][j]=1;} }
          int half=ns/2; for(int t=0;t<half;t++){ double v=pg(i,j,Lo[seq[t]],Lo[seq[t+half]]); cg+=2*v; if(v>0){anyb[mi][i]=anyb[mi][j]=1;} }
          g[mi++]+=pcls*cg/no; }
      }
      { int d[MAXN]; for(int a=0;a<n;a++) d[a]=a; long cntp=0; double rs=0;
        while(1){ static int av[MAXM]; for(int h=0;h<m;h++) av[h]=1; for(int a=0;a<n;a++){ int ag=d[a]; int got=m+1; for(int l=0;l<m;l++) if(av[pref[ag][l]]){av[pref[ag][l]]=0; got=l+1; break;} rs+=got; } cntp++;
          int x=n-2; while(x>=0&&d[x]>d[x+1]) x--; if(x<0) break; int y=n-1; while(d[y]<d[x]) y--; int tq=d[x];d[x]=d[y];d[y]=tq; for(int l=x+1,r=n-1;l<r;l++,r--){tq=d[l];d[l]=d[r];d[r]=tq;} }
        rsdr+=rs/cntp/n/P; prof_rsd=rs/cntp/n; }
      for(int q=0;q<NM;q++){ double v=g[q]/n; sum[q]+=v; sq[q]+=v*v; int nb=0; for(int a=0;a<n;a++) nb+=anyb[q][a]; better[q]+=(double)nb/n; differ[q]+=(nb>0); }
      if(getenv("DUMP")){ fprintf(stderr,"P,%d,%.6f,%.6f",pr,prof_rsd,prof_ps); for(int q=0;q<NM;q++){ int nb=0; for(int a=0;a<n;a++) nb+=anyb[q][a]; fprintf(stderr,",%.8g,%.6f",g[q]/n,(double)nb/n);} fprintf(stderr,"\n"); }
    }
  }
  for(int q=0;q<NM;q++){ double mu=sum[q]/P, sd=sqrt(fmax(0,sq[q]/P-mu*mu)); 
    printf("%s,%d,%d,%.3f,%s,%.6g,%.3g,%.4f,%.4f,%.5f,%.5f\n",exact?"exact":"mc",n,m,phi,names[q],mu,sd/sqrt(P),exact?better[q]/P:-1,exact?differ[q]/P:-1,rsdr,psr); }
}
