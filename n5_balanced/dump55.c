/* For every profile orbit containing an uncertified triple key, dump: profile, 20 keys (k-major, l=1..4),
   and the rank vectors of its efficient assignments.  */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#define N 5
#define NR 120
int R[NR][N], rk[NR][N], rel[NR][NR];
static int cmpi(const void*a,const void*b){return *(int*)a-*(int*)b;}
void gen(){ int idx=0,p[N];
  for(int a=0;a<N;a++)for(int b=0;b<N;b++)for(int c=0;c<N;c++)for(int d=0;d<N;d++)for(int e=0;e<N;e++){
    p[0]=a;p[1]=b;p[2]=c;p[3]=d;p[4]=e; int ok=1,seen=0;
    for(int i=0;i<N;i++){ if(seen&(1<<p[i])){ok=0;break;} seen|=1<<p[i]; } if(!ok) continue;
    for(int i=0;i<N;i++){R[idx][i]=p[i]; rk[idx][p[i]]=i;} idx++; }
  static int lut[3125];
  for(int r=0;r<NR;r++){int code=0; for(int i=0;i<N;i++) code=code*5+R[r][i]; lut[code]=r;}
  for(int t=0;t<NR;t++)for(int r=0;r<NR;r++){int code=0; for(int i=0;i<N;i++) code=code*5+rk[t][R[r][i]]; rel[t][r]=lut[code];}
}
uint64_t triple_key(int *p,int k,int lev){
  int others[N-1],no=0; for(int j=0;j<N;j++) if(j!=k) others[no++]=p[j];
  uint64_t best=~0ULL; int q[N-1];
  for(int a=0;a<N-1;a++){ int t=others[a];
    for(int j=0;j<N-1;j++) q[j]=rel[t][others[j]]; qsort(q,N-1,sizeof(int),cmpi);
    int B=0; for(int l=0;l<lev;l++) B|=1<<rk[t][R[p[k]][l]];
    uint64_t c=0; for(int j=0;j<N-1;j++) c=c*128+q[j]; c=(c<<5)|B; if(c<best) best=c; }
  return best;
}
uint64_t *U; long nu;
int inU(uint64_t k){ long lo=0,hi=nu-1; while(lo<=hi){ long mid=(lo+hi)/2; if(U[mid]==k) return 1; if(U[mid]<k) lo=mid+1; else hi=mid-1;} return 0; }
int main(){
  gen();
  FILE *f=fopen("uncert_keys55.bin","rb"); fseek(f,0,SEEK_END); nu=ftell(f)/8; fseek(f,0,SEEK_SET); U=malloc(8*nu); fread(U,8,nu,f); fclose(f);
  FILE *fr=fopen("reps55.bin","rb"); FILE *fo=fopen("lp55.bin","wb");
  int p[N]; long np=0, ninst=0; static unsigned char seen[3125];
  while(fread(p,sizeof(int),N,fr)==N){
    uint64_t keys[N*4]; int any=0;
    for(int k=0;k<N;k++) for(int l=1;l<N;l++){ keys[k*4+l-1]=triple_key(p,k,l); if(inU(keys[k*4+l-1])){any=1; ninst++;} }
    if(!any) continue;
    np++;
    memset(seen,0,sizeof(seen)); unsigned char Ea[NR][N]; int ne=0;
    for(int o=0;o<NR;o++){ int avail=31,a[N];
      for(int s=0;s<N;s++){ int ag=R[o][s]; int *rr=R[p[ag]]; for(int l=0;l<N;l++) if(avail&(1<<rr[l])){a[ag]=rr[l]; avail&=~(1<<rr[l]); break;} }
      int code=0; for(int k=0;k<N;k++) code=code*5+a[k];
      if(!seen[code]){ seen[code]=1; for(int k=0;k<N;k++) Ea[ne][k]=rk[p[k]][a[k]]; ne++; } }
    fwrite(p,sizeof(int),N,fo); fwrite(keys,8,N*4,fo); fwrite(&ne,sizeof(int),1,fo); fwrite(Ea,1,ne*N,fo);
  }
  fclose(fo);
  printf("profiles with uncertified triples: %ld ; uncertified instances: %ld ; uncertified keys %ld\n",np,ninst,nu);
}
