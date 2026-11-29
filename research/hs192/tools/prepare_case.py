"""Stage the compact fixture and its original interface seed for the native solver."""
import argparse
import json
from pathlib import Path
import subprocess
import sys


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("fixture",type=Path); ap.add_argument("output",type=Path)
    ap.add_argument("--grid",type=int,choices=(96,192),default=192)
    a=ap.parse_args(); c=json.loads((a.fixture/"case.json").read_text())
    args=[sys.executable,str(Path(__file__).with_name("make_case.py")),str(a.fixture),str(a.output),
          "--grid",str(a.grid),"--box-nm",str(c["box_lengths_nm"][0]),"--label",c["case"],
          "--pmma-volume-nm3",str(c["pmma_volume_nm3"]),"--seed",c["seed_kind"],
          "--amplitude",str(c["seed_amplitude"]),"--width-nm",str(c["seed_width_nm"])]
    subprocess.run(args,check=True)
    prepared=json.loads((a.output/"case.json").read_text())
    if any((a.output/"initial_aux"/(f+".raw")).stat().st_size!=16*a.grid**3
           for f in ("w_pressure","w_flory_plus","w_flory_minus")):
        raise ValueError("Missing complex128 auxiliary seed")
    if a.grid==192:
        for f in ("particles.matilda","empc4.in"):
            if (a.output/f).read_bytes()!=(a.fixture/f).read_bytes():
                raise ValueError(f"Staged {f} differs from registered geometry")
    print(c["case"],a.grid,"PMMA nm3",prepared["pmma_volume_nm3"])
