import pickle, numpy as np, itertools
from fulllp import Market
from mechs import leftover, front_sd, prefers
M=Market(5,4); n,m,R=5,4,M.R
reps=pickle.load(open('reps54.pkl','rb')); FO=pickle.load(open('fopt54.pkl','rb'))
def f_rev(prof):
    F=np.zeros((n,m+1))
    for d in M.orders:
        front=d[:n-2]; i,j=d[n-2],d[n-1]
        for a,h in front_sd(front,prof,m,R).items(): F[a,h]+=1
        L=leftover(front,prof,m,R); L2=leftover(front[::-1],prof,m,R)
        w,l=i,j
        if L!=L2:
            pi=prefers(R,prof[i],L,L2); pj=prefers(R,prof[j],L,L2)
            if pi!=pj: w,l=(i,j) if pi else (j,i)
        F[w,L]+=1; F[l,m]+=1
    return F/len(M.orders)
diff=max(np.abs(f_rev(r)-FO[k]).max() for k,r in enumerate(reps))
print('max |f_rev - f_opt| over all 4095 orbit representatives:',diff)
