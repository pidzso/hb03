import pickle, glob, os, numpy as np
known=pickle.load(open('known55.pkl','rb')) if os.path.exists('known55.pkl') else set()
for f in glob.glob('new55_*.pkl'):
    known|=pickle.load(open(f,'rb')); os.remove(f)
pickle.dump(known,open('known55.pkl','wb'))
U=set(np.fromfile('uncert_keys55.bin',dtype=np.uint64).tolist())
print('known',len(known),'of',len(U),'remaining',len(U-known))
