import sys, time, pickle, numpy as np, itertools, random
from fulllp import Market, rsd_base
from mechs import f_star, f_sharp
M=Market(5,4)
t=time.time(); reps=M.reps(); print('orbits',len(reps),round(time.time()-t,1))
pickle.dump(reps,open('reps54.pkl','wb'))
t=time.time()
FS=[f_star(M,r) for r in reps]; print('f* done',round(time.time()-t,1)); sys.stdout.flush()
FH=[f_sharp(M,r) for r in reps]; print('f# done',round(time.time()-t,1))
RS=[rsd_base(M,r) for r in reps]
pickle.dump((FS,FH,RS),open('base54.pkl','wb'))
