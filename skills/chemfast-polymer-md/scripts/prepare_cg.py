#!/usr/bin/env python3
"""Use the frozen model generator with an independently installed molgen."""
import argparse
from pathlib import Path
import runpy
import subprocess

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--molgen", nargs=2, metavar=("PREFIX","CHAINS"))
    parser.add_argument("--pygamd", type=Path)
    parser.add_argument("--smiles")
    parser.add_argument("--out-dir",type=Path)
    a=parser.parse_args()
    code=runpy.run_path(str(a.source))
    if a.molgen:
        prefix,n=a.molgen
        code["write_initial_xml"](Path(prefix),int(n))
    else:
        def make_xml(prefix, chains):
            subprocess.run([str(a.pygamd),str(Path(__file__).resolve()),
                            "--source",str(a.source),"--molgen",str(prefix),str(chains)],check=True)
        code["generate"].__globals__["write_initial_xml"] = make_xml
        code["generate"](a.smiles.strip(),a.out_dir)

if __name__ == "__main__":
    main()
