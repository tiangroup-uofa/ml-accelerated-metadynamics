#!/usr/bin/env python3
"""Independent check: rigid scan along the xTB TS imaginary mode (energies only); figures."""
import os, json, subprocess, sys
from pathlib import Path
import numpy as np, pandas as pd, torch
from ase.io import read, write
from ase.units import Hartree, Bohr
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
HERE = Path(__file__).resolve().parent; C = HERE.parent / "corrections"; sys.path.insert(0, str(C))
from pairwise_delta import PairwiseDelta
torch.set_num_threads(8); KC = 23.060548
S = json.load(open(HERE / "results/summary.json")); df = pd.read_csv(HERE / "results/curvature_all.csv"); pr = pd.read_csv(HERE / "results/profile.csv")
def xhess(n):
    h = np.array((HERE/"xtb"/n/"hessian").read_text().split("$hessian")[1].split("$")[0].split(), float).reshape(48,48)
    return .5*(h+h.T)*Hartree/Bohr**2
def low(a, H):
    s = np.repeat(a.get_masses(),3)**-.5; w,v = np.linalg.eigh(H*np.outer(s,s)); c=v[:,0]*s
    return c/np.linalg.norm(c), v[:,0]
ts = read(HERE/"geoms/TS_xtb.xyz"); c,_ = low(ts, xhess("TS_xtb"))
st = np.array([-.15,-.1,-.05,-.025,0,.025,.05,.1,.15])
from mace.calculators import mace_off
calc = mace_off(model="small", device="cpu", default_dtype="float64")
sel = {"raw MACE":"raw_MACE","Delta-B (stored)":"Delta_B_barrier","Delta-B + F + 0.1H (near)":"B+F+0.1H(near)"}
out = {"xTB":[], **{k:[] for k in sel}}; base = PairwiseDelta(); forming=[]
for k,x in enumerate(st):
    a = ts.copy(); a.positions += x*c.reshape(16,3); d = HERE/f"xtb_mode/{k:02d}"; d.mkdir(parents=True, exist_ok=True)
    write(d/"in.xyz", a); forming.append(.5*(a.get_distance(0,5)+a.get_distance(3,4)))
    with open(d/"o.log","w") as f: subprocess.run([os.environ["XTB"],"in.xyz","--gfn","2","--grad","--acc","0.1"],cwd=d,stdout=f,stderr=subprocess.STDOUT,check=True)
    L=[l for l in (d/"in.engrad").read_text().split("\n") if l.strip() and not l.startswith("#")]
    out["xTB"].append(float(L[1])*Hartree)
    a.calc=calc; e=a.get_potential_energy(); f=base._features(a)[0]
    for lab,m in sel.items():
        co=S["coeffs"][m]; out[lab].append(e+(0 if co is None else float(f@np.array(co))))
i0=4; res={}
for k,y in out.items():
    y=np.array(y); res[k]=dict(c_fd025=float((y[5]-2*y[4]+y[3])/.025**2), c_fd05=float((y[6]-2*y[4]+y[2])/.05**2)); out[k]=(y-y[i0])*KC
pd.DataFrame({"step_A":st,"forming":forming,**out}).to_csv(HERE/"results/mode_scan.csv",index=False)
json.dump(res,open(HERE/"results/mode_scan_curvature.json","w"),indent=1)
print(json.dumps(res,indent=1)); print(pd.DataFrame({"step":st,"form":forming,**out}).round(3))
# own-saddle mode overlaps: Kabsch-align own saddle onto xTB TS
def kab(a,b):
    x=a.positions-a.positions.mean(0); y=b.positions-b.positions.mean(0); u,s,vt=np.linalg.svd(x.T@y); D=np.diag([1,1,np.sign(np.linalg.det(u@vt))]); return u@D@vt
_,q0=low(ts,xhess("TS_xtb"))
for g,m in [("TS_mace","raw_MACE"),("TS_delta","Delta_B_barrier")]:
    a=read(HERE/f"geoms/{g}.xyz"); a.calc=calc; h=calc.get_hessian(a).reshape(48,48)
    co=S["coeffs"][m]
    if co is not None:
        fh=[]
        for i in range(48):
            p=a.copy();p.positions.flat[i]+=1e-4;q=a.copy();q.positions.flat[i]-=1e-4
            fh.append((base._features(q)[1]-base._features(p)[1]).reshape(48,-1)@np.array(co)/2e-4)
        h=h+np.array(fh)
    _,q=low(a,.5*(h+h.T)); R=kab(a,ts); qa=(q.reshape(16,3)@R).ravel(); print(g,m,"own-saddle mode overlap with xTB TS mode:",abs(qa@q0))
K={"xTB":"#222222","raw MACE":"#D55E00","Delta-B (stored)":"#0072B2","Delta-B + F + 0.1H (near)":"#009E73"}
M={"xTB":"o","raw MACE":"s","Delta-B (stored)":"^","Delta-B + F + 0.1H (near)":"D"}
plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False,"figure.dpi":200,"legend.frameon":False})
def lab(k): return "GFN2-xTB (target)" if k=="xTB" else k
fig,ax=plt.subplots(figsize=(6.4,4.2)); p=pr.sort_values("d")
for k in K:
    ax.plot(p.d,p["xTB" if k=="xTB" else sel[k]],"-",marker=M[k],ms=4,color=K[k],label=lab(k))
ax.axvline(2.315,color="0.6",ls=":"); ax.text(2.33,ax.get_ylim()[0]+2,"xTB TS",color="0.4",fontsize=8)
ax.invert_xaxis(); ax.set(xlabel="Mean forming C–C distance (Å)  →  product",ylabel="Potential energy vs reactant (kcal/mol)",title="Single points on fixed xTB scan geometries"); ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig(HERE/"figures/energy_profile.png")
t=df[df.geom=="TS_xtb"].set_index("model"); fig,ax=plt.subplots(1,3,figsize=(13,4))
bl=["xTB","raw_MACE","Delta_A_baseline","Delta_B_barrier","Delta_C_generic"]; nm=["xTB\n(target)","raw\nMACE","Delta\nA","Delta\nB","Delta\nC"]; cl=["#222222","#D55E00"]+["#0072B2"]*3
ax[0].bar(nm,t.loc[bl,"curv_xtb_mode"],color=cl); ax[0].axhline(0,color="k",lw=.8)
for i,v in enumerate(t.loc[bl,"curv_xtb_mode"]): ax[0].text(i,v+(.15 if v>0 else -.5),f"{v:+.2f}",ha="center",fontsize=8)
ax[0].set_ylim(-5.8,6); ax[0].set(ylabel="Curvature along xTB TS mode (eV/Å²)",title="(a) At the xTB TS geometry")
for k in K: ax[1].plot(st,out[k],"-",marker=M[k],ms=4,color=K[k],label=lab(k))
ax[1].set(xlabel="Displacement along xTB imaginary mode (Å)",ylabel="ΔE (kcal/mol)",title="(b) Independent check: energies only"); ax[1].legend(fontsize=7)
w=[.01,.03,.1,.3,1.]
for tag,col,mk in [("far","#CC79A7","s"),("near","#009E73","D")]:
    ax[2].plot([.004]+w,[t.loc[f"B+F({tag})","curv_xtb_mode"]]+[t.loc[f"B+F+{x}H({tag})","curv_xtb_mode"] for x in w],"-",marker=mk,color=col,label=f"Hessians: {tag} set (TSs held out)")
ax[2].axhline(t.loc["xTB","curv_xtb_mode"],color="#222222",ls="--",label="xTB target"); ax[2].axhline(t.loc["oracle_H(TS_xtb)","curv_xtb_mode"],color="0.5",ls=":",label="in-sample Hessian-only fit")
ax[2].set_xscale("log"); ax[2].set_xticks([.004]+w); ax[2].set_xticklabels(["0\n(forces)"]+[str(x) for x in w]); ax[2].minorticks_off()
ax[2].set(xlabel="Hessian weight",ylabel="Curvature along xTB TS mode (eV/Å²)",title="(c) Force + Hessian refit"); ax[2].legend(fontsize=7)
fig.tight_layout(); fig.savefig(HERE/"figures/curvature_comparison.png")
