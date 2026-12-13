"""Structural, topological, and GROMACS checks shared by runners and imports."""
import math
import re

STEP_RE = re.compile(r"(?m)^[ \t]*Step[ \t]+Time[^\n]*\n[ \t]*(\d+)\b")
FMAX_RE = re.compile(r"(?m)^\s*Maximum force\s*=\s*(\S+)")

def check_gro(path, count=None):
    with path.open() as f:
        next(f)
        n=int(next(f))
        if n<=0 or (count is not None and n!=count):
            raise ValueError(f"{path}: atom count {n}, expected {count}")
        for _ in range(n):
            line=next(f)
            if not all(math.isfinite(float(line[i:i+8])) for i in (20,28,36)):
                raise ValueError(f"{path}: nonfinite coordinates")
        box=[float(x) for x in next(f).split()]
    if len(box) not in (3,9) or not all(map(math.isfinite,box)) or min(box[:3])<=0:
        raise ValueError(f"{path}: invalid box")
    return n

def validate_topology(top):
    for include in re.findall(r'(?m)^\s*#include\s+"([^"]+)"',top.read_text()):
        target=top.parent/include
        if not target.is_file():
            raise ValueError(f"{top}: missing include {include}")
    charges=0
    for itp in top.parent.glob("MOL*.itp"):
        section=""
        for line in itp.read_text().splitlines():
            line=line.split(";",1)[0].strip()
            if line.startswith("["):
                section=line.strip("[] ").strip()
            elif section=="atoms" and line:
                charges+=1
                if not math.isfinite(float(line.split()[6])):
                    raise ValueError(f"{itp}: nonfinite topology charge")
    if not charges:
        raise ValueError(f"{top}: no molecule ITP atom charges")
    return charges

def check_density(sdf, gro, n, target):
    import numpy as np
    from rdkit import Chem
    supplier=Chem.SDMolSupplier(str(sdf),removeHs=False,sanitize=False,strictParsing=True)
    mass,n_sdf,box=0,0,None
    for i,mol in enumerate(supplier,1):
        if mol is None or mol.GetNumConformers()!=1:
            raise ValueError(f"{sdf}: invalid record {i}")
        if not all(mol.HasProp(tag) for tag in ("RES_NAMES","RES_NUMS","BOX_TENSOR")):
            raise ValueError(f"{sdf}: missing ChemFAST metadata at record {i}")
        count=mol.GetNumAtoms()
        if not count or any(len(mol.GetProp(tag).split())!=count for tag in ("RES_NAMES","RES_NUMS")):
            raise ValueError(f"{sdf}: invalid per-atom metadata at record {i}")
        current=[float(x) for x in mol.GetProp("BOX_TENSOR").split()]
        if len(current) not in (3,9) or min(current[:3])<=0 or not all(map(math.isfinite,current)):
            raise ValueError(f"{sdf}: invalid box")
        if any(abs(x)>1e-8 for x in current[3:]):
            raise ValueError(f"{sdf}: nonorthorhombic box")
        if box and any(abs(a-b)>1e-5 for a,b in zip(box,current)):
            raise ValueError(f"{sdf}: inconsistent box between records")
        if not np.isfinite(mol.GetConformer().GetPositions()).all():
            raise ValueError(f"{sdf}: nonfinite coordinates")
        box=current[:3]
        n_sdf+=count
        mass+=sum(a.GetMass() for a in mol.GetAtoms())
    if not box or n_sdf!=n:
        raise ValueError(f"{sdf}: atom count {n_sdf}, expected {n}")
    density=1.66053906660*mass/math.prod(box)
    if abs(density-target)>0.01*target:
        raise ValueError(f"{sdf}: density {density:g}, expected {target:g}")
    check_gro(gro,n)
    return density

def em_force(path):
    values=FMAX_RE.findall(path.read_text(errors="replace"))
    result=float(values[-1]) if values else math.nan
    if not math.isfinite(result) or result<0:
        raise ValueError(f"{path}: missing or invalid final EM maximum force")
    return result

def completed_eq(log, expected=None):
    text=log.read_text(errors="replace")
    steps=STEP_RE.findall(text)
    nsteps=re.findall(r"(?m)^[ \t]*nsteps[ \t]*=[ \t]*(\d+)\b",text)
    init=re.findall(r"(?m)^[ \t]*init-step[ \t]*=[ \t]*(\d+)\b",text)
    minimum=int(nsteps[-1])+int(init[-1] if init else 0) if nsteps else 0
    end=max(map(int,steps),default=-1)
    if not minimum or end<max(minimum,expected or 0) or "Finished mdrun" not in text:
        raise ValueError(f"{log}: incomplete EQ at {end}, expected {max(minimum,expected or 0)}")
    return end
