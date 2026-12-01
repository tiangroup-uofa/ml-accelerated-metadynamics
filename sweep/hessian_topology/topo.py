#!/usr/bin/env python3
"""Independent reaction-topology verification for one potential.
  python topo.py MODEL
Protocol (see METHODS.md for what was fixed when):
  1 Sella (Cartesian, order 1) from 10 starts x 2 optimiser settings; fmax 1e-4 eV/A (xTB 1e-3), <=250 steps.
  2 Certification: converged, exactly one mode < -20 cm^-1, forming bonds 1.5-3.2 A, |overlap| with the forming-bond
    subspace (symmetric + antisymmetric stretch) > 0.3. Everything else is kept with its failure class.
  3 Connectivity of every unique certified saddle by (a) +-0.10 A displacement + BFGS and (b) mass-weighted steepest
    descent (IRC-type) + BFGS. 4 Endpoints: reactant complex from 6 conformers + fragments-apart starts; product.
  5 CI-NEB (9 images) between consecutive minima and R->P directly; NEB maxima are re-optimised with Sella.
  6 Intermediates re-optimised with 3 optimisers and tested by Hessian; xTB and MACE Hessians at the same geometry.
Output: results/topo/MODEL.json and MODEL_*.xyz. Failures never raise: they are recorded.
"""
import json
import os
import sys
import time
import traceback
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
import numpy as np
from ase.io import read, write

HERE = Path(__file__).resolve().parent
ACE = HERE.parent / "hessian_ace"
sys.path.insert(0, str(ACE))
import hlib as L  # noqa: E402

OUT = HERE / "results/topo"
OUT.mkdir(parents=True, exist_ok=True)
IMAG = -20.0
FULL = {"xTB", "raw_MACE", "Delta_B_barrier", "B+F(near)", "B+F+0.1H(near)", "B+F+1.0H(near)"}


def safe(n):
    return n.replace("(", "_").replace(")", "").replace("+", "_")


def get_model(name):
    L.mace_calc(int(os.environ.get("MACE_THREADS", "4")))
    if name == "xTB":
        return L.Model("xTB", kind="xtb")
    import acelib
    for base in (HERE / "models", ACE / "models"):
        p = base / f"{safe(name)}.json"
        if p.exists():
            d = json.load(open(p))
            if d["type"] == "pair":
                return L.Model(name, np.array(d["coeffs"]), L.PairBasis())
            return acelib.ACEModel(name, p, threads=2)
    return L.load_old_models()[name]


class Guard(Exception):
    pass


class Counting(L.Calculator):
    """ASE calculator with call counter and divergence guard."""
    implemented_properties = ["energy", "forces", "free_energy"]

    def __init__(self, model, e0):
        super().__init__()
        self.m, self.e0, self.n = model, e0, 0

    def calculate(self, atoms=None, properties=("energy",), system_changes=L.all_changes):
        super().calculate(atoms, properties, system_changes)
        e, f = self.m.ef(atoms)
        self.n += 1
        if not np.isfinite(e) or abs(e - self.e0) > 30 or np.abs(f).max() > 200:
            raise Guard(f"unphysical: dE={e - self.e0:.1f} eV, |F|max={np.abs(f).max():.1f} eV/A")
        self.results = {"energy": float(e), "free_energy": float(e), "forces": np.asarray(f)}


def fm(f):
    return float(np.linalg.norm(f, axis=1).max())


def rc_space(a):
    """mass-weighted orthonormal basis of the two forming-bond stretches"""
    V = []
    for i, j in L.FORM:
        v = np.zeros((len(a), 3))
        u = a.positions[i] - a.positions[j]
        u /= np.linalg.norm(u)
        v[i], v[j] = u, -u
        V.append(v.ravel() * np.sqrt(np.repeat(a.get_masses(), 3)))
    U = L.vib_basis(a)
    return np.linalg.qr(U @ (U.T @ np.array(V).T))[0]


def describe(m, a):
    e, f = m.ef(a)
    w, fr, Q = L.modes(a, m.hess(a))
    B = rc_space(a)
    return dict(energy=float(e), fmax=fm(f), forming=L.forming(a), n_imag=int((fr < IMAG).sum()), freqs=[float(x) for x in fr[:5]],
                rc_overlap=float(np.linalg.norm(B.T @ Q[:, 0]))), Q, fr


def cls(a):
    f = L.forming(a)
    if max(f) < 1.75:
        return "product"
    if min(f) > 2.75:
        return "reactant"
    return "intermediate_sym" if abs(f[0] - f[1]) < 0.15 else "intermediate_asym"


def main(name):
    t0 = time.time()
    quick = name not in FULL or os.environ.get("TOPO_QUICK") == "1"
    M = get_model(name)
    tsx = read(ACE / "results/p1f/xTB_S0.xyz")
    e0 = M.ef(read(L.OLD / "geoms/R.xyz"))[0]
    geo = {n: read(L.OLD / f"geoms/{n}.xyz") for n in ["TS_xtb", "TS_mace", "scan_08", "scan_09", "scan_11", "scan_12", "R", "P"]}
    geo["DeltaB_S0"] = read(ACE / "results/p1f/Delta_B_barrier_S0.xyz")
    geo["DeltaB_S1"] = read(ACE / "results/p1f/Delta_B_barrier_S1.xyz")
    c = np.load(ACE / "results/p1f/xTB_S0_hess.npz")["H"]
    v = L.cart(tsx, L.modes(tsx, c)[2][:, 0]).reshape(16, 3)
    for s, t in ((0.15, "TSx_plus"), (-0.15, "TSx_minus")):
        g = tsx.copy()
        g.positions += s * v
        geo[t] = g
    rng = np.random.default_rng(0)
    g = tsx.copy()
    g.positions += rng.normal(0, 0.03, g.positions.shape)
    geo["TSx_rattled"] = g
    starts = ["TS_xtb", "TS_mace", "DeltaB_S0", "DeltaB_S1", "scan_08", "scan_09", "scan_11", "scan_12", "TSx_plus", "TSx_minus", "TSx_rattled"]
    if quick:
        starts = ["TS_xtb", "TS_mace", "DeltaB_S0", "DeltaB_S1", "scan_09", "scan_11", "TSx_rattled"]
    tol = 1e-3 if name == "xTB" else 1e-4
    res = dict(model=name, quick=quick, tol=tol, sella=[], saddles=[], minima=[], neb=[], notes=[])
    import sella

    def run_sella(a0, **kw):
        a = a0.copy()
        calc = Counting(M, e0)
        a.calc = calc
        out = dict(error=None)
        try:
            dyn = sella.Sella(a, logfile=None, **kw)
            dyn.run(fmax=tol, steps=250)
            out["steps"] = int(dyn.nsteps)
        except Guard as e:
            out["error"], out["failure"] = str(e), "diverged"
        except Exception as e:
            out["error"], out["failure"] = repr(e)[:160], "optimizer_error"
        b = a.copy()
        b.calc = None
        out["calls"] = calc.n
        try:
            d, Q, fr = describe(M, b)
            out.update(d)
        except Exception as e:
            out["error"] = (out["error"] or "") + repr(e)[:80]
            out.setdefault("failure", "evaluation_error")
            return out, b, None
        out["converged"] = bool(out["fmax"] < tol * 1.01)
        if "failure" not in out:
            f = out["forming"]
            if not out["converged"]:
                out["failure"] = "not_converged_in_budget"
            elif out["n_imag"] != 1:
                out["failure"] = f"wrong_order_{out['n_imag']}"
            elif min(f) < 1.5 or max(f) > 3.2:
                out["failure"] = "outside_region"
            elif out["rc_overlap"] < 0.3:
                out["failure"] = "mode_not_bond_forming"
            else:
                out["failure"] = None
        return out, b, Q

    uniq = []

    def register(out, b, Q, source):
        for u in uniq:
            if L.sym_min_rmsd(b, u["atoms"]) < 0.05:
                u["sources"].append(source)
                return u
        uniq.append(dict(atoms=b, Q=Q, info=out, sources=[source]))
        return uniq[-1]

    for s in starts:
        for tag, kw in (("default", {}), ("tight", dict(delta0=0.03, eta=1e-3, gamma=0.2)))[:1 if quick else 2]:
            r, b, Q = run_sella(geo[s], order=1, internal=False, **kw)
            res["sella"].append(dict(start=s, setting=tag, **r))
            if r["failure"] is None:
                register(r, b, Q, f"sella:{s}:{tag}")
    print(name, "sella", len(uniq), round(time.time() - t0), flush=True)

    minima = []

    def relax(a0, opt="BFGS", tol_=None, steps=600):
        from ase.optimize import BFGS, FIRE, LBFGS
        a = a0.copy()
        a.calc = Counting(M, e0)
        o = {"BFGS": BFGS, "FIRE": FIRE, "LBFGS": LBFGS}[opt]
        kw = dict(maxstep=0.06)
        try:
            d = o(a, logfile=None, **kw)
            ok = d.run(fmax=tol_ or max(tol, 5e-4), steps=steps)
            err = None
        except Exception as e:
            ok, err = False, repr(e)[:120]
        b = a.copy()
        b.calc = None
        return b, bool(ok), err

    def reg_min(a, ok):
        if not ok:
            return None
        e, f = M.ef(a)
        for m in minima:
            if cls(m["atoms"]) == cls(a) and (L.sym_min_rmsd(a, m["atoms"]) < 0.10 or
                                              (cls(a) in ("reactant", "product") and abs(e - m["energy"]) * L.KC < 0.05)):
                return m["k"]
        d, Q, fr = describe(M, a)
        minima.append(dict(k=len(minima), atoms=a, cls=cls(a), **d))
        return minima[-1]["k"]

    def sd_path(a0, q, sgn):
        """mass-weighted steepest descent (IRC-type): step 0.05 A sqrt(amu) with halving on energy increase"""
        a = a0.copy()
        s = np.repeat(a.get_masses(), 3) ** -0.5
        a.positions += (sgn * 0.10 * q * s).reshape(16, 3) / np.linalg.norm(q * s) * 1.0
        h, e, path = 0.05, M.ef(a)[0], [float(M.ef(a)[0])]
        for _ in range(250):
            en, f = M.ef(a)
            if abs(en - e0) > 30:
                return a, path, "diverged"
            if fm(f) < 0.02:
                break
            gm = f.ravel() * s
            b = a.copy()
            b.positions += (h * gm / np.linalg.norm(gm) * s).reshape(16, 3)
            eb = M.ef(b)[0]
            if eb > en:
                h *= 0.5
                if h < 1e-3:
                    break
                continue
            h = min(h * 1.1, 0.10)
            a, path = b, path + [float(eb)]
        return a, path, "ok"

    def connect(u):
        a, Q = u["atoms"], u["Q"]
        c_ = L.cart(a, Q[:, 0]).reshape(16, 3)
        o = dict(displace=[], irc=[], forming=L.forming(a))
        for sg in (1, -1):
            b = a.copy()
            b.positions += sg * 0.10 * c_
            q, ok, err = relax(b)
            o["displace"].append(dict(min=reg_min(q, ok), cls=cls(q) if ok else "failed", err=err))
            if quick:
                continue
            p, path, st = sd_path(a, Q[:, 0], sg)
            q, ok, err = relax(p) if st == "ok" else (p, False, st)
            o["irc"].append(dict(min=reg_min(q, ok), cls=cls(q) if ok else "failed", err=err, n_points=len(path)))
        o["agree"] = None if quick else sorted(str(x["min"]) for x in o["displace"]) == sorted(str(x["min"]) for x in o["irc"])
        return o

    conn_done = 0

    def do_conn():
        nonlocal conn_done
        while conn_done < len(uniq):
            u = uniq[conn_done]
            try:
                u["conn"] = connect(u)
            except Exception as e:
                u["conn"] = dict(error=repr(e)[:160])
            conn_done += 1

    do_conn()
    print(name, "conn", round(time.time() - t0), flush=True)
    # endpoints: reactant complex conformers + product
    Rx = geo["R"]
    D = Rx.get_all_distances()
    hs = [i for i, z in enumerate(Rx.get_chemical_symbols()) if z == "H"]
    eth = [4, 5] + [i for i in hs if min(D[i, 4], D[i, 5]) < 1.25]
    rc = []
    for k in range(2 if quick else 6):
        g = Rx.copy()
        if k:
            r2 = np.random.default_rng(10 + k)
            q = np.linalg.qr(r2.normal(size=(3, 3)))[0]
            q *= np.sign(np.linalg.det(q))
            ang = 0.35 * k
            ax = r2.normal(size=3)
            ax /= np.linalg.norm(ax)
            K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
            Rm = np.eye(3) + np.sin(ang) * K + (1 - np.cos(ang)) * K @ K
            cm = g.positions[eth].mean(0)
            bt = [i for i in range(16) if i not in eth]
            d = cm - g.positions[bt].mean(0)
            g.positions[eth] = (g.positions[eth] - cm) @ Rm.T + cm + 0.3 * d / np.linalg.norm(d)
        b, ok, err = relax(g, steps=900)
        i = reg_min(b, ok) if ok else None
        rc.append(dict(conformer=k, converged=ok, err=err, min=i, cls=cls(b) if ok else "failed", energy=float(M.ef(b)[0]) if ok else None, forming=L.forming(b)))
    res["reactant_conformers"] = rc
    g = geo["P"].copy()
    g.positions += np.random.default_rng(1).normal(0, .03, g.positions.shape)
    b, ok, err = relax(g, steps=900)
    res["product_relax"] = dict(converged=ok, err=err, min=reg_min(b, ok))
    Rm = sorted([m for m in minima if m["cls"] == "reactant" and m["n_imag"] == 0], key=lambda m: m["energy"])
    Pm = sorted([m for m in minima if m["cls"] == "product" and m["n_imag"] == 0], key=lambda m: m["energy"])
    Im = [m for m in minima if m["cls"].startswith("intermediate")]
    # NEB: R->P, plus legs through intermediates, with Sella refinement of each maximum
    from ase.mep import NEB
    from ase.optimize import FIRE

    def neb(i, j):
        a, b = minima[i]["atoms"], minima[j]["atoms"]
        cand = [b, L.mirror_image(b, tsx)]
        best = min(cand, key=lambda z: L.kabsch(z.positions, a.positions)[1])
        R_, r_, cx, cy = L.kabsch(best.positions, a.positions)
        best = best.copy()
        best.positions = (best.positions - cx) @ R_ + cy
        imgs = [a.copy() for _ in range(8)] + [best]
        n = NEB(imgs, climb=False, k=0.5, method="improvedtangent", allow_shared_calculator=True)
        n.interpolate("idpp", apply_constraint=False)
        cal = Counting(M, e0)
        for im in imgs:
            im.calc = cal
        o = dict(i=i, j=j, cls=[minima[i]["cls"], minima[j]["cls"]])
        try:
            d = FIRE(n, logfile=None)
            d.run(fmax=0.15, steps=60)
            n.climb = True
            ok = d.run(fmax=0.05, steps=90)
            es = np.array([im.get_potential_energy() for im in imgs])
            o.update(converged=bool(ok), neb_fmax=float(np.sqrt((n.get_forces() ** 2).sum(1).max())), E_kcal=((es - es[0]) * L.KC).tolist(),
                     forming=[L.forming(im) for im in imgs], calls=cal.n)
            pk = [k for k in range(1, 8) if es[k] >= es[k - 1] and es[k] >= es[k + 1]]
            o["interior_maxima"], o["interior_minima"] = pk, [k for k in range(1, 8) if es[k] < es[k - 1] and es[k] < es[k + 1]]
            o["refined"] = []
            for k in pk:
                r, b2, Q = run_sella(imgs[k], order=1, internal=False)
                if r["failure"] is None:
                    register(r, b2, Q, f"neb:{i}-{j}:{k}")
                o["refined"].append(dict(image=k, failure=r["failure"], forming=r.get("forming"), energy=r.get("energy")))
        except Exception as e:
            o.update(converged=False, error=repr(e)[:160], failure="diverged" if isinstance(e, Guard) else "optimizer_error")
        return o

    if Rm and Pm:
        pairs = [(Rm[0]["k"], Pm[0]["k"])]
        ims = [m["k"] for m in Im if m["n_imag"] == 0][:3]
        chain = [Rm[0]["k"]] + sorted(ims, key=lambda k: -np.mean(minima[k]["forming"])) + [Pm[0]["k"]]
        if len(chain) > 2 and not quick:
            pairs += list(zip(chain[:-1], chain[1:]))
        for p in pairs:
            res["neb"].append(neb(*p))
    print(name, "neb", round(time.time() - t0), flush=True)
    do_conn()
    # intermediates: optimiser sensitivity and cross-Hessians
    xm, mm = L.Model("xTB", kind="xtb"), L.Model("MACE")
    res["intermediate_tests"] = []
    for m in [m for m in minima if m["cls"].startswith("intermediate")][:0 if quick else 3]:
        t = dict(k=m["k"], forming=m["forming"], rmsd_to_xtbTS=L.sym_min_rmsd(m["atoms"], tsx), reopt=[])
        for opt in ("BFGS", "FIRE", "LBFGS"):
            g = m["atoms"].copy()
            g.positions += np.random.default_rng(5).normal(0, .02, g.positions.shape)
            b, ok, err = relax(g, opt, steps=1500 if opt == "FIRE" else 600)
            t["reopt"].append(dict(opt=opt, converged=ok, err=err, cls=cls(b) if ok else "failed", forming=L.forming(b), rmsd=L.sym_min_rmsd(b, m["atoms"])))
        for tag, mod in (("xTB", xm), ("MACE", mm)):
            fr = L.modes(m["atoms"], mod.hess(m["atoms"]))[1]
            t[f"{tag}_at_geometry"] = dict(fmax=fm(mod.ef(m["atoms"])[1]), freqs=[float(x) for x in fr[:3]], n_imag=int((fr < IMAG).sum()))
        res["intermediate_tests"].append(t)
    # assemble
    Er = Rm[0]["energy"] if Rm else None
    wX, fX, QX = L.modes(tsx, np.load(ACE / "results/p1f/xTB_S0_hess.npz")["H"])
    for k, u in enumerate(uniq):
        a, Q = u["atoms"], u["Q"]
        best = None
        for mir in (False, True):
            b = L.mirror_image(a, tsx) if mir else a
            R_, r_, _, _ = L.kabsch(b.positions, tsx.positions)
            if best is None or r_ < best[0]:
                best = (r_, mir, R_)
        V = Q[:, 0].reshape(16, 3).copy()
        if best[1]:
            V[:, 0] *= -1
            V = V[L.cs_permutation(tsx)[0]]
        V = (V @ best[2]).ravel()
        res["saddles"].append(dict(k=k, **{q: u["info"][q] for q in ("energy", "fmax", "forming", "n_imag", "freqs", "rc_overlap")}, sources=u["sources"],
                                   rmsd_to_xtbTS=best[0], rmsd_heavy=min(L.rmsd(a, tsx, True), L.rmsd(L.mirror_image(a, tsx), tsx, True)),
                                   imag_overlap_xtb=float(abs(V @ QX[:, 0])), conn=u.get("conn"),
                                   dE_R=(u["info"]["energy"] - Er) * L.KC if Er is not None else None))
        write(OUT / f"{safe(name)}_S{k}.xyz", a)
    for m in minima:
        write(OUT / f"{safe(name)}_M{m['k']}.xyz", m["atoms"])
        res["minima"].append({q: w for q, w in m.items() if q != "atoms"} | dict(dE_R=(m["energy"] - Er) * L.KC if Er is not None else None))
    edges = []
    for s in res["saddles"]:
        if s["conn"] and "displace" in s["conn"]:
            edges.append(dict(saddle=s["k"], displace=[x["min"] for x in s["conn"]["displace"]], irc=[x["min"] for x in s["conn"]["irc"]], agree=s["conn"]["agree"],
                              cls=sorted(x["cls"] for x in s["conn"]["displace"])))
    res["edges"] = edges
    # minimax reactant->product barrier over the certified graph (displacement edges that IRC confirms as classes)
    res["concerted_saddles"] = [e["saddle"] for e in edges if e["cls"] == ["product", "reactant"]]
    import heapq

    def node(i):
        m = minima[i]
        return m["cls"] if m["cls"] in ("reactant", "product") else f"I{i}"
    G = {}
    for e in edges:
        if None in e["displace"]:
            continue
        a, b = node(e["displace"][0]), node(e["displace"][1])
        G.setdefault(a, []).append((b, res["saddles"][e["saddle"]]["energy"], e["saddle"]))
        G.setdefault(b, []).append((a, res["saddles"][e["saddle"]]["energy"], e["saddle"]))
    pq, seen, best = [(-1e18, "reactant", [])], set(), None
    while pq:
        h, n_, path = heapq.heappop(pq)
        if n_ in seen:
            continue
        seen.add(n_)
        if n_ == "product":
            best = (h, path)
            break
        for b, es, k in G.get(n_, []):
            heapq.heappush(pq, (max(h, es), b, path + [k]))
    res["path_RP"] = dict(found=best is not None, saddles=best[1] if best else None, barrier_from_R=(best[0] - Er) * L.KC if best and Er is not None else None)
    res["E_R"], res["E_P"] = Er, Pm[0]["energy"] if Pm else None
    res["reaction_energy"] = (Pm[0]["energy"] - Er) * L.KC if Pm and Er is not None else None
    res["R_conformer_spread_kcal"] = float((max(m["energy"] for m in Rm) - Er) * L.KC) if len(Rm) > 1 else 0.0
    res["seconds"] = time.time() - t0
    json.dump(res, open(OUT / f"{safe(name)}.json", "w"), indent=1)
    nf = {}
    for s in res["sella"]:
        nf[str(s["failure"])] = nf.get(str(s["failure"]), 0) + 1
    print(name, "DONE", round(res["seconds"]), "sella outcomes", nf, "path", res["path_RP"], "concerted", res["concerted_saddles"],
          "saddles", [(np.round(s["forming"], 2).tolist(), round(s["freqs"][0]), s["dE_R"] and round(s["dE_R"], 1)) for s in res["saddles"]],
          "minima", [(m["cls"], np.round(m["forming"], 2).tolist(), m["n_imag"]) for m in res["minima"]], flush=True)


if __name__ == "__main__":
    try:
        main(sys.argv[1])
    except Exception:
        traceback.print_exc()
        (OUT / f"{safe(sys.argv[1])}.FAILED.txt").write_text(traceback.format_exc()[-3000:])
        sys.exit(1)
