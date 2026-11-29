"""Apply the installed six-score comparator to a named target and two candidate exports."""
import argparse
import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from make_case import fields, particle_table


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("fixture", type=Path)
    p.add_argument("reference", type=Path, help="Native candidate-uN export directory")
    p.add_argument("trial", type=Path, help="Native candidate-uN export directory")
    p.add_argument("--comparator", required=True, type=Path, help="Installed compare_fields.py and its sibling configuration")
    a = p.parse_args()
    cfg = json.loads((a.fixture / "case.json").read_text())
    n = cfg["shape_zyx"][0]
    L = cfg["box_lengths_nm"][0]
    if cfg["shape_zyx"] != [n]*3 or cfg["box_lengths_nm"] != [L]*3:
        p.error("This raspberry fixture expects a cubic box")
    rg = cfg["Rg_ref_nm"]
    spec = importlib.util.spec_from_file_location("site_six_fields", a.comparator.resolve(strict=True))
    site = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(site)
    particle_native = np.loadtxt(a.fixture / "particles.matilda", ndmin=2, dtype=np.float32).astype(float)
    deck_line = next(line.split()[1:] for line in (a.fixture/"empc4.in").read_text().splitlines()
                     if line.startswith("boxLengths "))
    parsed_lengths = np.asarray(deck_line, dtype=np.float32).astype(float) * rg
    if not np.all(parsed_lengths == parsed_lengths[0]) or not np.all(particle_native[:,2] == particle_native[0,2]):
        p.error("Fixture requires cubic geometry and a common diffuse width")
    if not np.allclose(parsed_lengths, cfg["box_lengths_nm"], rtol=2e-7, atol=0) or not np.isclose(n * cfg["pitch_nm"], L, rtol=1e-12, atol=0):
        p.error("Physical side or pitch disagrees with registered deck")
    m, _ = fields(particle_native[:, [3,4,5,1]]*rg, n, parsed_lengths[0], particle_native[0,2]*rg)
    del _
    _, wall = fields(particle_table(a.fixture/"particles.csv"), n, L, cfg["xi_nm"])
    del _
    def load(root, name):
        return np.load(root / (name+".npy"), mmap_mode="r", allow_pickle=False)
    for root in (a.reference, a.trial):
        rm = load(root, "np_fraction")
        if rm.shape != m.shape or not np.isfinite(rm).all() or np.max(np.abs(rm-m)) > 1e-8:
            raise ValueError(f"Registered native mask mismatch at {root}")
        for name, fraction in cfg["polymer_fraction_of_accessible_volume"].items():
            phi = load(root, "phi_"+name.lower())
            if phi.shape != m.shape or not np.isfinite(phi).all() or abs(phi.mean()-(1-rm.mean())*fraction)>1e-9:
                raise ValueError(f"Wrong canonical field {name} at {root}")
    with TemporaryDirectory() as tmp:
        signature = Path(tmp)
        (signature/"np_fraction.npy").symlink_to((a.reference/"np_fraction.npy").resolve())
        np.save(signature/"wall_nm.npy", wall)
        result = site.compare(signature, a.reference, a.trial)
    weights = np.clip(1-m, 0, 1)
    weights[weights < .1] = 0
    def concentration(root):
        ps, pmma = [load(root, name) for name in ("phi_ps", "phi_pmma")]
        total = ps + pmma
        if np.any(total[weights>0] <= 1e-12):
            raise ValueError("Nonpositive accessible polymer density")
        return np.divide(pmma, total, out=np.zeros_like(total), where=weights>0)
    ref, trial = concentration(a.reference), concentration(a.trial)
    center_voxels = int(round(51.2 / (L/n)))
    if not (center_voxels <= n and (n-center_voxels)%2 == 0):
        raise ValueError("The original central cell cannot be registered at this pitch")
    lo = (n-center_voxels)//2
    sl = (slice(lo,lo+center_voxels),)*3
    result["central_51p2_nm_local_c_rms"] = float(np.sqrt(np.average((ref[sl]-trial[sl])**2,weights=weights[sl])))
    result["abs_field_means"] = {name: float(load(a.trial, "phi_"+name.lower()).mean()) for name in ("PS","PMMA")}
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0 if result["field_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
