"""Generate a compact local hard-sphere environment with immutable diameter marks."""
import argparse
from dataclasses import dataclass
from itertools import combinations
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from scipy.spatial.transform import Rotation

from parents import ROOT, SEEDS, diameters

SIDE = 76.8
MARGIN = 4.8
PROPOSALS = 48
POSES = 64


@dataclass
class Parent:
    xyz: np.ndarray
    diameter: np.ndarray
    side: float
    seed: int
    tree: cKDTree


def load_bank(name):
    seeds = SEEDS[:-1] if name == "development" else SEEDS[-1:]
    return load_parent_bank(ROOT / "parents", seeds)


def load_parent_bank(directory, seeds):
    bank = []
    for seed in seeds:
        with np.load(directory / f"parent_{seed}.npz") as a:
            xyz, d, side = a["xyz"], a["diameter"], float(a["L"])
        bank.append(Parent(xyz, d, side, seed, cKDTree(xyz, boxsize=side)))
    return bank


def pore_neighbors(parent, count, rng):
    """Select whole spheres nearest a uniformly sampled pore point by surface distance."""
    for _ in range(40):
        point = rng.uniform(0, parent.side, 3)
        dist, ids = parent.tree.query(point, k=min(max(32, count), len(parent.xyz)))
        gaps = dist - parent.diameter[ids]/2
        order = np.argsort(gaps)
        # Verify that excluded centers cannot change the selected order.
        if len(ids) < len(parent.xyz) and dist[-1]-parent.diameter.max()/2 < gaps[order[count-1]]:
            dist, ids = parent.tree.query(point, k=len(parent.xyz))
            gaps = dist - parent.diameter[ids]/2
            order = np.argsort(gaps)
        if gaps[order[0]] < 0:
            continue
        ids = ids[order[:count]]
        pos = parent.xyz[ids]-point
        pos -= parent.side*np.rint(pos/parent.side)
        return ids, pos
    return None


def compact(dist, touch):
    linked = dist <= 1.15*touch
    np.fill_diagonal(linked, False)
    reached = {0}
    for _ in range(len(dist)-1):
        adjacent = np.any(linked[list(reached)], axis=0)
        reached.update(np.flatnonzero(adjacent))
    has_throat = len(dist) < 3 or any(linked[i,j] and linked[j,k] and linked[k,i]
                                     for i,j,k in combinations(range(len(dist)),3))
    return len(reached) == len(dist) and has_throat


def adapt_template(xyz, old_d, new_d):
    """Match all parent pair gaps exactly when embeddable; audit any 3D mismatch."""
    old_dist = cdist(xyz, xyz)
    old_touch = (old_d[:,None] + old_d[None,:])/2
    if not compact(old_dist, old_touch):
        return None
    touch = (new_d[:,None] + new_d[None,:])/2
    goal = old_dist-old_touch+touch
    np.fill_diagonal(goal, 0.0)
    square = goal**2
    gram = -.5*(square - square.mean(axis=0) - square.mean(axis=1)[:,None] + square.mean())
    eig, axes = np.linalg.eigh(gram)
    k = min(3, len(new_d)-1)
    coords = np.zeros((len(new_d),3))
    coords[:,:k] = axes[:,-k:]*np.sqrt(np.maximum(0.0,eig[-k:]))
    dist = cdist(coords, coords)
    i,j = np.triu_indices(len(new_d),1)
    if np.any(dist[i,j] <= 1.e-8):
        return None
    # A small safety distance tolerates the historical native float32 geometry parser.
    scale = max(1.,float(np.max((touch[i,j]+.0001)/dist[i,j])))
    coords *= scale
    dist *= scale
    if not compact(dist, touch):
        return None
    near = old_dist[i,j] <= 1.20*old_touch[i,j]
    gap_error = float(np.max(abs(dist[i[near],j[near]]-goal[i[near],j[near]])))
    if gap_error > .8:
        return None
    return coords, gap_error, (old_dist-old_touch)[i,j]


def improve_pose(xyz, ds, start):
    """Small, deterministic rigid rotations improve clearance without changing any gap."""
    rotation = start
    for trials in ROTATION_STENCIL:
        rotated = np.einsum("rij,nj->rni", trials @ rotation, xyz)
        span = (rotated+ds[None,:,None]/2).max(1)-(rotated-ds[None,:,None]/2).min(1)
        best = np.argmin(span.max(1))
        rotation = trials[best] @ rotation
    return (rotation @ xyz.T).T


def rotation_stencil():
    directions=np.array([v for v in np.ndindex(3,3,3) if v!=(1,1,1)],float)-1
    directions/=np.linalg.norm(directions,axis=1)[:,None]
    directions=np.vstack((np.zeros((1,3)),directions))
    return [Rotation.from_rotvec(step*directions).as_matrix()
            for step in (.19,.11,.065,.04,.023,.013,.007,.004)]


ROTATION_STENCIL=rotation_stencil()


def search(seed, count, bank, margins=(MARGIN,), side=SIDE, proposals=PROPOSALS, poses=POSES,
           exhaust=False):
    if count < 2 or count > min(len(p.xyz) for p in bank) or min(proposals,poses)<1:
        raise ValueError("Expected at least two particles and positive search budgets")
    if seed < 0 or not margins or not np.isfinite([side,*margins]).all() or min(margins)<0 or 2*max(margins)>=side:
        raise ValueError("Invalid seed, side or one-sided hard-core clearance")
    size_rng = np.random.default_rng(np.random.SeedSequence([seed, 1001]))
    rng = np.random.default_rng(np.random.SeedSequence([seed, count, 2003]))
    orient = np.random.default_rng(np.random.SeedSequence([seed, count, 3001]))
    ds = diameters(size_rng.random(count))
    matches = {}
    best = None
    n_valid = 0
    for step in range(1,proposals+1):
        parent = bank[rng.integers(len(bank))]
        sample = pore_neighbors(parent,count,rng)
        if sample is None:
            continue
        ids,pos = sample
        order = np.empty(count,dtype=int)
        order[np.argsort(ds)] = np.argsort(parent.diameter[ids])
        ids = ids[order]
        result = adapt_template(pos[order], parent.diameter[ids], ds)
        if result is None:
            continue
        coords, error, base_gaps = result
        n_valid += 1
        rotation = Rotation.random(poses, random_state=orient).as_matrix()
        rotated = np.einsum("rij,nj->rni",rotation,coords)
        lo = (rotated - ds[None,:,None]/2).min(axis=1)
        hi = (rotated + ds[None,:,None]/2).max(axis=1)
        clearance = (side-(hi-lo).max(axis=1))/2
        # Try a refined pose only after the unbiased rigid-pose proposals.
        if clearance.max() < max(margins):
            refined = improve_pose(coords, ds, rotation[np.argmax(clearance)])
            rotated = np.concatenate((rotated,refined[None]))
            lo = np.vstack((lo,(refined-ds[:,None]/2).min(0)))
            hi = np.vstack((hi,(refined+ds[:,None]/2).max(0)))
            clearance = np.append(clearance, (side-(hi[-1]-lo[-1]).max())/2)
        record = float(clearance.max())
        best = record if best is None else max(best,record)
        for m in margins:
            ix = np.flatnonzero(clearance >= m)
            if m in matches or not len(ix):
                continue
            v = int(ix[0])
            centers = rotated[v]+side/2-(hi[v]+lo[v])/2
            matches[m] = dict(xyz_nm=centers.tolist(), parent_seed=parent.seed,
                              parent_rows=ids.tolist(), proposal=step, pose=v,
                              actual_min_face_nm=float(clearance[v]), parent_pair_gaps_nm=base_gaps.tolist(),
                              max_first_shell_gap_error_nm=error)
        if not exhaust and len(matches)==len(margins):
            break
    return ds, matches, best, n_valid


def write_fixture(dest, seed, count, bank, margin=MARGIN, side=SIDE):
    ds,matches,best,n_valid = search(seed,count,load_bank(bank),(margin,),side)
    dest.mkdir(exist_ok=False, parents=True)
    hit = matches.get(margin)
    meta = dict(seed=seed,n=count,bank=bank,box_nm=side,min_face_requested_nm=margin,
                proposed_diameter_nm=ds.tolist(), proposals_budget=PROPOSALS,
                poses_per_geometry=POSES,valid_templates_examined=n_valid,
                best_clearance_examined_nm=best,status="accepted" if hit else "placement_failed")
    if hit:
        meta.update(hit)
        np.savetxt(dest/"particles.csv",np.column_stack((hit["xyz_nm"],ds/2)),
                   delimiter=",",header="x_nm,y_nm,z_nm,radius_nm",comments="",fmt="%.10f")
    (dest/"draw.json").write_text(json.dumps(meta,indent=2,allow_nan=False)+"\n")
    return hit is not None


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("output",type=Path)
    ap.add_argument("--seed",type=int,required=True)
    ap.add_argument("--count",type=int,required=True)
    ap.add_argument("--bank",choices=["development","holdout"],default="development")
    ap.add_argument("--margin-nm",type=float,default=MARGIN)
    ap.add_argument("--box-nm",type=float,default=SIDE)
    a=ap.parse_args()
    if not write_fixture(a.output,a.seed,a.count,a.bank,a.margin_nm,a.box_nm):
        raise SystemExit("Placement failed; frozen diameter draw retained in draw.json")
