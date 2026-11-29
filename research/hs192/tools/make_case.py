"""Prepare an isolated cluster in a periodic native MATILDA cell. Lengths are nm."""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np
from scipy.special import erfc

L = 51.2
RG = 7.8
XI = 1.1544
DOSES = (0.75, 1.5, 2.5)


def particle_table(path):
    a = np.loadtxt(path, delimiter=",", skiprows=1, ndmin=2)
    if a.shape[1] != 4 or not len(a) or not np.isfinite(a).all() or np.any(a[:, 3] <= 0):
        raise ValueError("Expected at least one finite x,y,z,r row with positive radius")
    return a


def geometry(a, box_length=L):
    xyz, radii = a[:, :3], a[:, 3]
    left = (xyz - radii[:, None]).min(axis=0)
    right = (box_length - xyz - radii[:, None]).min(axis=0)
    if min(left.min(), right.min()) <= 0:
        raise ValueError("A hard core reaches a physical face")
    gaps = []
    replica_gap = np.inf
    for i, (pos, radius) in enumerate(zip(xyz, radii)):
        for j, (other, other_radius) in enumerate(zip(xyz, radii)):
            if j > i:
                gaps.append(float(np.linalg.norm(pos-other) - radius-other_radius))
            for shift in itertools.product((-1, 0, 1), repeat=3):
                if any(shift):
                    sep = np.linalg.norm(pos-other+box_length*np.array(shift))
                    replica_gap = min(replica_gap, sep-radius-other_radius)
    if min([replica_gap, *gaps]) < -1e-8:
        raise ValueError("Hard spheres overlap")
    return dict(face_clearance_nm=dict(zip(("x-","y-","z-","x+","y+","z+"),[*left,*right])),
                pair_gaps_nm=gaps, nearest_replica_gap_nm=float(replica_gap))


def fields(a, n, box_length=L, width=XI):
    axis = np.arange(n, dtype=float) * (box_length / n)
    mask = np.zeros((n,n,n))
    wall = np.full_like(mask, np.inf)
    for x,y,z,r in a:
        deltas = [axis-p for p in (z,y,x)]
        dz,dy,dx = np.ix_(*(d - box_length*np.rint(d/box_length) for d in deltas))
        distance = np.sqrt(dx*dx + dy*dy + dz*dz) - r
        mask += 0.5*erfc(distance/width)
        np.minimum(wall, distance, out=wall)
    return mask, wall


def deck(a, n, fraction, box_length=L):
    side = f"{box_length/RG:.15g}"
    return f"""box fts scft
Dim 3
grid {n} {n} {n}
boxLengths {side} {side} {side}
species A
species B
species NP
Nr 40
C 1.5
molecule HParticle nmolecs {len(a)} NP file particles.matilda
molecule linear phi {1-fraction:.15g} 1 40 A
molecule linear phi {fraction:.15g} 1 40 B
potential incompress 0.025 updateScheme EMPC initialize value 0.0 0.0
potential particle A NP 0.25
potential Flory A B 3.9 0.025 0.01 updateScheme EMPC initialize value 0.0 0.0
tolerance Heff 1e-9
logFreq 25
chemFieldFreq 0
densityFieldFreq 0
endBox
run vt 45001
"""


def write_seed(out, mask, wall, width, amplitude, kind, noise_rms, noise_seed):
    w = np.clip(1-mask,0,1)
    if kind in ("interface","reverse"):
        profile = w*np.exp(-0.5*(wall/width)**2)
        profile /= profile.max()
    else:
        profile = np.zeros_like(w)
    profile -= np.sum(w*profile)/np.sum(w)
    dest = out/"initial_aux"
    dest.mkdir()
    aux = np.zeros(w.shape, dtype="<c16")
    aux.tofile(dest/"w_pressure.raw")
    aux.tofile(dest/"w_flory_plus.raw")
    # Effective PS minus PMMA potential changes by minus twice Flory-minus.
    sign = -1 if kind == "reverse" else 1
    aux.real[:] = -0.5 * sign * amplitude * profile
    if noise_rms:
        kz,ky,kx = np.ix_(*(np.fft.fftfreq(n) for n in w.shape))
        k2 = kz*kz+ky*ky+kx*kx
        rng = np.random.default_rng(noise_seed)
        spectrum = np.fft.fftn(rng.standard_normal(w.shape))
        noise = np.fft.ifftn(spectrum*(np.exp(-180*k2)+0.2*np.exp(-35*k2))).real
        noise -= noise.mean()
        aux.real[:] -= 0.5*noise_rms*noise/np.sqrt(np.mean(noise*noise))
    aux.tofile(dest/"w_flory_minus.raw")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("geometry", type=Path, help="case folder containing particles.csv")
    p.add_argument("output", type=Path, help="new, empty output directory")
    p.add_argument("--grid", type=int, default=128)
    p.add_argument("--box-nm", type=float, default=L, help="Physical cubic box side")
    p.add_argument("--center-from-nm", type=float, help="Translate the input scaffold from this centered box")
    p.add_argument("--label", help="Registered fixture name")
    p.add_argument("--decks-only", action="store_true", help="Declare seed settings and omit large raw seed files")
    inventory = p.add_mutually_exclusive_group()
    inventory.add_argument("--dose-nm",type=float,help="thickness of a geometric union shell")
    inventory.add_argument("--pmma-volume-nm3",type=float,help="fixed PMMA volume for a matched holdback")
    inventory.add_argument("--fraction",type=float,help="PMMA fraction of native accessible volume")
    p.add_argument("--seed",choices=("interface","neutral","reverse"),help="write native complex128 raw auxiliary files")
    p.add_argument("--amplitude",type=float,default=1.0)
    p.add_argument("--width-nm",type=float,default=XI)
    p.add_argument("--noise-rms",type=float,default=0.0,help="smooth exchange-difference perturbation in Nr*w units")
    p.add_argument("--noise-seed",type=int,default=524302831)
    p.add_argument("--arrays",action="store_true",help="also save registered raw m and signed distance")
    args = p.parse_args()
    if args.grid < 2 or not np.isfinite([args.width_nm,args.amplitude,args.noise_rms]).all() or args.width_nm <= 0 or args.amplitude < 0 or args.noise_rms < 0 or args.noise_seed < 0:
        p.error("Invalid grid, seed width or amplitude")
    if args.noise_rms and not args.seed:
        p.error("--noise-rms requires --seed")
    a = particle_table(args.geometry/"particles.csv")
    length = args.box_nm
    if not np.isfinite(length) or length <= 0:
        p.error("Expected a finite positive box side")
    if args.center_from_nm is not None:
        if not np.isfinite(args.center_from_nm) or args.center_from_nm <= 0:
            p.error("Expected a positive original side length")
        a[:, :3] += (length - args.center_from_nm) / 2
    stats = geometry(a, length)
    m, d = fields(a, args.grid, length)
    nominal_free = length**3 * (1-m.mean())
    # The native deck reader parses the dimensionless length and particles as float32.
    # Convert those values back to physical units for the canonical inventory.
    parsed = np.asarray(a / RG, dtype=np.float32).astype(np.float64) * RG
    parsed_length = float(np.float32(length / RG)) * RG
    parsed_width = float(np.float32(XI / RG)) * RG
    native_mask, native_wall = fields(parsed, args.grid, parsed_length, parsed_width)
    free = length**3 * (1 - native_mask.mean())
    native_mask_mean = float(native_mask.mean())
    del native_mask, native_wall
    voxel = (length/args.grid)**3
    def inventory_nm3(t):
        return float(voxel*np.count_nonzero((d>=0) & (d<t)))
    dose = None
    if args.pmma_volume_nm3 is not None:
        volume = args.pmma_volume_nm3
    elif args.fraction is not None:
        volume = free*args.fraction
    else:
        dose = 1.5 if args.dose_nm is None else args.dose_nm
        volume = inventory_nm3(dose)
    f = volume/free
    if not (0 < f < 0.5):
        p.error("This benchmark requires minority PMMA with a nonzero canonical inventory")
    args.output.mkdir(parents=True, exist_ok=False)
    np.savetxt(args.output/"particles.csv",a,delimiter=",",header="x_nm,y_nm,z_nm,radius_nm",comments="",fmt="%.10f")
    native = np.column_stack((np.arange(1,len(a)+1),a[:,3]/RG,np.full(len(a),XI/RG),a[:,:3]/RG))
    np.savetxt(args.output/"particles.matilda",native,fmt=["%d"]+["%.15g"]*5)
    (args.output/"empc4.in").write_text(deck(a,args.grid,f,length))
    faces = (m[0],m[-1],m[:,0],m[:,-1],m[:,:,0],m[:,:,-1])
    cfg = dict(case=args.label or args.geometry.name, geometry="centered cluster", shape_zyx=[args.grid]*3,
               native_subdomain_zyx=[args.grid]*3, box_lengths_nm=[length]*3, pitch_nm=length/args.grid,
               Rg_ref_nm=RG,xi_nm=XI,n_particles=len(a),mean_diameter_nm=2*a[:,3].mean(),
               reference_sites=40,sites_PS=40,sites_PMMA=40,C=1.5,chiN=3.9,chi_PS_NP=0.25,chi_PMMA_NP=0.0,
               ensemble="canonical",coordinate_origin="node i*h, C-order ZYX, particle table XYZ",
               geometric_silica_fraction=float(4*np.pi/3*np.sum(a[:,3]**3)/length**3),
               diffuse_silica_fraction=m.mean(),raw_m_max=m.max(),face_plane_max_m=max(face.max() for face in faces),
               accessible_volume_nm3=free,nominal_accessible_volume_nm3=nominal_free,
               native_diffuse_silica_fraction=native_mask_mean,pmma_volume_nm3=volume,dose_nm=dose,
               polymer_fraction_of_accessible_volume=dict(PS=1-f,PMMA=f),
               linear_molecules=[dict(name="PS",fraction=1-f,blocks=[["A",40]]),
                                 dict(name="PMMA",fraction=f,blocks=[["B",40]])],
               expected_full_box_means=dict(PS=(free-volume)/length**3,PMMA=volume/length**3),
               shell_table={str(t):{"volume_nm3":inventory_nm3(t),"fraction_of_accessible":inventory_nm3(t)/free} for t in DOSES},
               seed_kind=args.seed or "native zero auxiliaries",**stats)
    if args.seed:
        if not args.decks_only:
            write_seed(args.output,m,d,args.width_nm,args.amplitude,args.seed,args.noise_rms,args.noise_seed)
        cfg.update(seed_width_nm=args.width_nm,seed_amplitude=args.amplitude,noise_rms=args.noise_rms,noise_seed=args.noise_seed)
    if args.arrays:
        np.save(args.output/"np_fraction.npy",m)
        np.save(args.output/"wall_nm.npy",d)
    (args.output/"case.json").write_text(json.dumps(cfg,indent=2,allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
