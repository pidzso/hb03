import pickle, sys
from fulllp import Market
from certify_f import run
M=Market(5,4); reps=pickle.load(open('reps54.pkl','rb')); FO=pickle.load(open('fopt54.pkl','rb'))
known,allt=run(M,reps,FO)
print('(5,4) f_opt: certified %d/%d'%(len(known),len(allt)))
pickle.dump((known,allt),open('cert_opt54.pkl','wb'))
