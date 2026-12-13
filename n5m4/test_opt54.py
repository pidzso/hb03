import pickle, numpy as np, sys
from fulllp import Market
from mechs import f_opt, f_sharp, f_star
M=Market(5,4); reps=pickle.load(open('reps54.pkl','rb')); FS,FH,RS=pickle.load(open('base54.pkl','rb'))
FO=[f_opt(M,r) for r in reps]
# sanity: rows sum to 1, columns (houses) sum to 1
print('row sums ok',max(abs(F.sum(1)-1).max() for F in FO),'house col sums ok',max(abs(F[:,:4].sum(0)-1).max() for F in FO))
pickle.dump(FO,open('fopt54.pkl','wb'))
