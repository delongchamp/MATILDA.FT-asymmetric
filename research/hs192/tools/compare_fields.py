"""Score two unfiltered SCFT composition fields on the common native grid."""
import argparse
import json
from pathlib import Path
import numpy as np

CFG = json.loads((Path(__file__).resolve().parents[1]/"config/race.json").read_text())
GATE = CFG["qualification"]


def compare(case, ref, trial):
    def read(directory, name):
        return np.load(directory / (name + ".npy"), mmap_mode="r", allow_pickle=False)
    mask, wall = read(case, "np_fraction"), read(case, "wall_nm")
    a0, b0 = read(ref, "phi_ps"), read(ref, "phi_pmma")
    a1, b1 = read(trial, "phi_ps"), read(trial, "phi_pmma")
    data = [mask, wall, a0, b0, a1, b1]
    if mask.ndim not in (2, 3) or any(v.shape != mask.shape or v.dtype.kind != "f" for v in data):
        raise ValueError("Expected matching real, floating-point 2D/3D fields.")
    edges = CFG["profile_edges_nm"]
    weights = np.zeros(len(edges))
    prof = np.zeros((2, len(edges)))
    # species errors, reference species norms, composition error, reference c, reference c², closure 0/1
    accum = np.zeros(9)
    global_mass = np.zeros((2, 2))
    total = 0.0
    worst_negative = 0.0
    for idx in range(mask.shape[0]):
        m, d, ar, br, at, bt = [np.asarray(v[idx], dtype=np.float64) for v in data]
        if any(not np.all(np.isfinite(v)) for v in (m,d,ar,br,at,bt)):
            raise ValueError("Nonfinite input field.")
        w = np.clip(1-m, 0, 1)
        w[w < 0.1] = 0
        total += float(w.sum())
        cr = br / np.maximum(ar+br, 1e-12)
        ct = bt / np.maximum(at+bt, 1e-12)
        for i,v in enumerate(((at-ar)**2,(bt-br)**2,ar**2,br**2,(ct-cr)**2,cr,cr**2)):
            accum[i] += np.sum(w*v)
        accum[7] += np.sum((ar+br+m-1)**2)
        accum[8] += np.sum((at+bt+m-1)**2)
        global_mass += [[ar.sum(),br.sum()],[at.sum(),bt.sum()]]
        worst_negative = min(worst_negative,float(min(at.min(),bt.min())))
        bins = np.searchsorted(edges[1:],d.ravel(),side="right")
        weights += np.bincount(bins,weights=w.ravel(),minlength=len(edges))
        for i,c in enumerate((cr,ct)):
            prof[i] += np.bincount(bins,weights=(w*c).ravel(),minlength=len(edges))
    if total <= 0 or np.any(global_mass.sum(axis=1) <= 0):
        raise ValueError("Empty accessible pore or nonpositive total polymer loading.")
    floor = GATE["concentration_floor"]
    rms = lambda v: float(np.sqrt(max(0.0, v / total)))
    std = np.sqrt(max(0.0, accum[6]/total - (accum[5]/total)**2))
    relative = {"PS_field": rms(accum[0])/max(floor,rms(accum[2])),
                "PMMA_field": rms(accum[1])/max(floor,rms(accum[3])),
                "local_composition": rms(accum[4])/max(floor,std)}
    masses = global_mass / mask.size
    for i,label in enumerate(("PS_loading","PMMA_loading")):
        relative[label] = float(abs(masses[1,i]-masses[0,i])/max(floor,abs(masses[0,i])))
    active = weights > max(1e-10,total*0.001)
    if not active.any():
        raise ValueError("No populated wall-distance bin.")
    vals = prof[:,active] / weights[active]
    relative["wall_profile"] = float(np.max(np.abs(vals[1]-vals[0])/np.maximum(floor,np.abs(vals[0]))))
    closure = np.sqrt(accum[7:9]/mask.size)
    checks = {name: bool(value <= GATE["relative_limit"]) for name,value in relative.items()}
    checks.update(reference_closure=bool(closure[0] <= GATE["closure_rms"]),
                  candidate_closure=bool(closure[1] <= GATE["closure_rms"]),
                  candidate_occupancy=bool(worst_negative >= -0.005))
    return dict(field_pass=all(checks.values()),relative_errors=relative,checks=checks,
                closure_rms=closure.tolist(),min_candidate_fraction=worst_negative,
                profile_bin_start_nm=np.asarray(edges)[active].tolist(),reference_profile=vals[0].tolist(),
                candidate_profile=vals[1].tolist(),pore_weight=total,shape=list(mask.shape))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("case","reference","candidate"):
        ap.add_argument(name,type=Path)
    ap.add_argument("--out",type=Path)
    args = ap.parse_args()
    report = compare(args.case,args.reference,args.candidate)
    text = json.dumps(report,indent=2,allow_nan=False)
    if args.out:
        args.out.write_text(text+"\n")
    print(text)
    raise SystemExit(0 if report["field_pass"] else 1)
