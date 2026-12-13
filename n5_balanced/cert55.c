/* n=m=5: enumerate profile orbits (agents x houses relabelling), efficient assignments,
   and unit single-level certificates  c(a)=#{k: rank_k(a_k) < L_k}  constant on E(P).
   Output: number of orbits, sum of orbit sizes (check = 120^5), triple-orbit universe,
   certified triple orbits, and the list of uncertified (profile, agent, level) instances. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#define N 5
#define NR 120
int R[NR][N], rk[NR][N], rel[NR][NR];
int fact[8]={1,1,2,6,24,120,720,5040};
int perms[NR][N];
static int cmpi(const void*a,const void*b){return *(int*)a-*(int*)b;}
static int cmpu64(const void*a,const void*b){uint64_t x=*(uint64_t*)a,y=*(uint64_t*)b;return x<y?-1:x>y;}
void gen(){
  int idx=0; int p[N];
  for(int a=0;a<N;a++)for(int b=0;b<N;b++)for(int c=0;c<N;c++)for(int d=0;d<N;d++)for(int e=0;e<N;e++){
    p[0]=a;p[1]=b;p[2]=c;p[3]=d;p[4]=e; int ok=1,seen=0;
    for(int i=0;i<N;i++){ if(seen&(1<<p[i])){ok=0;break;} seen|=1<<p[i]; }
    if(!ok) continue;
    for(int i=0;i<N;i++){R[idx][i]=p[i]; rk[idx][p[i]]=i;} idx++;
  }
  // index lookup
  static int lut[3125];
  for(int r=0;r<NR;r++){int code=0; for(int i=0;i<N;i++) code=code*5+R[r][i]; lut[code]=r;}
  for(int t=0;t<NR;t++)for(int r=0;r<NR;r++){int code=0; for(int i=0;i<N;i++) code=code*5+rk[t][R[r][i]]; rel[t][r]=lut[code];}
  for(int i=0;i<NR;i++) for(int j=0;j<N;j++) perms[i][j]=R[i][j];  // orders of agents reuse same table
}
int is_canon(int *p){ // p sorted, p[0]==0
  int q[N];
  for(int k=0;k<N;k++){ if(k>0&&p[k]==p[k-1]) continue; int t=p[k];
    for(int j=0;j<N;j++) q[j]=rel[t][p[j]]; qsort(q,N,sizeof(int),cmpi);
    for(int j=0;j<N;j++){ if(q[j]<p[j]) return 0; if(q[j]>p[j]) break; }
  }
  return 1;
}
long orbit_size(int *p){
  // distinct relabelled multisets * ordered arrangements
  static uint64_t codes[NR]; int nc=0; int q[N];
  for(int t=0;t<NR;t++){ for(int j=0;j<N;j++) q[j]=rel[t][p[j]]; qsort(q,N,sizeof(int),cmpi);
    uint64_t c=0; for(int j=0;j<N;j++) c=c*128+q[j]; codes[nc++]=c; }
  qsort(codes,nc,sizeof(uint64_t),cmpu64); int d=1; for(int i=1;i<nc;i++) if(codes[i]!=codes[i-1]) d++;
  long arr=120; int i=0; while(i<N){int j=i; while(j<N&&p[j]==p[i]) j++; arr/=fact[j-i]; i=j;}
  return d*arr;
}
uint64_t triple_key(int *p,int k,int lev){
  int others[N-1],no=0; for(int j=0;j<N;j++) if(j!=k) others[no++]=p[j];
  uint64_t best=~0ULL; int q[N-1];
  for(int a=0;a<N-1;a++){ int t=others[a];
    for(int j=0;j<N-1;j++) q[j]=rel[t][others[j]]; qsort(q,N-1,sizeof(int),cmpi);
    int B=0; for(int l=0;l<lev;l++) B|=1<<rk[t][R[p[k]][l]];
    uint64_t c=0; for(int j=0;j<N-1;j++) c=c*128+q[j]; c=(c<<5)|B;
    if(c<best) best=c; }
  return best;
}
int main(int argc,char**argv){
  gen();
  FILE *fr=fopen("reps55.bin","wb"), *fu=fopen("uncert55.txt","w");
  long nrep=0, tot=0; uint64_t *keys=malloc(sizeof(uint64_t)*40000000ULL); uint64_t *certk=malloc(sizeof(uint64_t)*40000000ULL);
  long nk=0,ncert=0; int p[N];
  static unsigned char seen[3125]; int Ea[NR][N]; 
  long hist[121]={0};
  p[0]=0;
  for(p[1]=0;p[1]<NR;p[1]++)for(p[2]=p[1];p[2]<NR;p[2]++)for(p[3]=p[2];p[3]<NR;p[3]++)for(p[4]=p[3];p[4]<NR;p[4]++){
    if(!is_canon(p)) continue;
    nrep++; tot+=orbit_size(p); fwrite(p,sizeof(int),N,fr);
    // efficient assignments
    memset(seen,0,sizeof(seen)); int ne=0;
    for(int o=0;o<NR;o++){ int avail=31, a[N];
      for(int s=0;s<N;s++){ int ag=perms[o][s]; int *rr=R[p[ag]]; for(int l=0;l<N;l++){ if(avail&(1<<rr[l])){a[ag]=rr[l]; avail&=~(1<<rr[l]); break;} } }
      int code=0; for(int k=0;k<N;k++) code=code*5+a[k];
      if(!seen[code]){ seen[code]=1; for(int k=0;k<N;k++) Ea[ne][k]=rk[p[k]][a[k]]; ne++; }
    }
    hist[ne]++;
    // unit certificates
    int certified[N][N]; memset(certified,0,sizeof(certified));
    int L[N];
    for(int code=0;code<7776;code++){ int c=code, nontriv=0; for(int k=0;k<N;k++){L[k]=c%6;c/=6; if(L[k]>0&&L[k]<5) nontriv=1;}
      if(!nontriv) continue;
      int v0=0; for(int k=0;k<N;k++) v0+= Ea[0][k]<L[k];
      int ok=1; for(int e=1;e<ne&&ok;e++){ int v=0; for(int k=0;k<N;k++) v+=Ea[e][k]<L[k]; if(v!=v0) ok=0; }
      if(ok) for(int k=0;k<N;k++) if(L[k]>0&&L[k]<5) certified[k][L[k]]=1;
    }
    for(int k=0;k<N;k++){ if(k>0&&p[k]==p[k-1]) continue;
      for(int l=1;l<N;l++){ uint64_t key=triple_key(p,k,l); keys[nk++]=key; if(certified[k][l]) certk[ncert++]=key; } }
  }
  fclose(fr);
  printf("orbits %ld  total profiles %ld (expect %ld)\n",nrep,tot,(long)NR*NR*NR*NR*NR);
  printf("|E| histogram (nonzero):"); for(int i=0;i<=120;i++) if(hist[i]) printf(" %d:%ld",i,hist[i]); printf("\n");
  qsort(keys,nk,sizeof(uint64_t),cmpu64); long u=0; for(long i=0;i<nk;i++) if(i==0||keys[i]!=keys[i-1]) keys[u++]=keys[i];
  qsort(certk,ncert,sizeof(uint64_t),cmpu64); long cu=0; for(long i=0;i<ncert;i++) if(i==0||certk[i]!=certk[i-1]) certk[cu++]=certk[i];
  printf("triple orbits %ld, unit-certified %ld, uncertified %ld\n",u,cu,u-cu);
  // write uncertified keys
  long j=0; FILE *fk=fopen("uncert_keys55.bin","wb");
  for(long i=0;i<u;i++){ while(j<cu&&certk[j]<keys[i]) j++; if(!(j<cu&&certk[j]==keys[i])) fwrite(&keys[i],8,1,fk); }
  fclose(fk);
  FILE *fc=fopen("cert_keys55.bin","wb"); fwrite(certk,8,cu,fc); fclose(fc);
  return 0;
}
