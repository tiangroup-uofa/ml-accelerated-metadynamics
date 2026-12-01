import json,sys,numpy as np
import topo as T; from topo import L
from ase.io import read
from pathlib import Path
H=Path('.'); 
def go(n):
    M=T.get_model(n); d=json.load(open(f'results/topo/{T.safe(n)}.json'))
    sc=[read(L.OLD/f'geoms/scan_{k:02d}.xyz') for k in (0,2,5,7,9,10,11,12,14,16,18)]
    Es=[M.ef(a)[0] for a in sc]; R=read(L.OLD/'geoms/R.xyz'); xR=M.ef(R)[0]
    print(n,'E(scan)-E(scan0):',np.round((np.array(Es)-Es[0])*L.KC,1),'E(R.xyz)-E(scan0)',round((xR-Es[0])*L.KC,1))
    for s in d['saddles']: print('  saddle',np.round(s['forming'],2),round(s['freqs'][0]),'E-E(scan0)',round((s['energy']-Es[0])*L.KC,1),'rmsd',round(s['rmsd_to_xtbTS'],3),'cos',round(s['imag_overlap_xtb'],3), 'conn',s['conn'] and [ (x['cls'],x.get('err')) for x in s['conn'].get('displace',[])])
    for m in d['minima']: print('  min',m['cls'],np.round(m['forming'],2),'E-E(scan0)',round((m['energy']-Es[0])*L.KC,1))
for n in sys.argv[1:]: go(n)
