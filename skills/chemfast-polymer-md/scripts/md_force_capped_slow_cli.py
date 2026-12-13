"""Start ChemFAST packing with an isolated force-capped LJ transition."""

from chemfast.cli import main
from chemfast.conf.misc import _density_optim


CAP_STAGE = r'''
def capped_lj(r, epsilon, sigma, r_cap, r_cut, u_cut, u_cap, slope):
    if r >= r_cut:
        return 0.0
    if r < r_cap:
        return u_cap + slope * (r - r_cap) - u_cut
    x6 = (sigma / r) ** 6
    return 4.0 * epsilon * (x6 * x6 - x6) - u_cut


def add_capped_lj(factor, scale):
    table_force = gala.PairForceTable(info, neighbors, 4096)
    names = sorted(params)
    for i, left in enumerate(names):
        for right in names[i:]:
            p, q = params[left], params[right]
            epsilon = scale * math.sqrt(p["epsilon"] * q["epsilon"])
            sigma = 0.5 * (p["sigma_nm"] + q["sigma_nm"])
            r_cap = factor * sigma
            if r_cap >= cutoff:
                raise ValueError("Force cap must be within the cutoff")
            z6 = (sigma / r_cap) ** 6
            c6 = (sigma / cutoff) ** 6
            slope = 24.0 * epsilon * (z6 - 2.0 * z6 * z6) / r_cap
            coeff = dict(epsilon=epsilon, sigma=sigma, r_cap=r_cap, r_cut=cutoff,
                         u_cut=4.0*epsilon*(c6*c6-c6), u_cap=4.0*epsilon*(z6*z6-z6),
                         slope=slope)
            table = numerical.pair(width=4096, func=capped_lj, rmin=0.0,
                                   rmax=cutoff, coeff=coeff)
            table_force.setPotential(left, right, table)
    app.add(table_force)
    return table_force


cap_schedule = ((1.05, 0.05), (0.97, 0.12), (0.90, 0.25),
                (0.84, 0.45), (0.78, 0.65), (0.72, 0.8), (0.67, 1.0))
for factor, scale in cap_schedule:
    force = add_capped_lj(factor, scale)
    print(f"[density] force-capped LJ r_cap/sigma={factor:.2f}, scale={scale:.2f}", flush=True)
    app.run(relaxation_steps)
    app.remove(force)
native_schedule = (0.025, 0.12, 0.35, 1.0)
for scale in native_schedule:
    lj = add_lj(scale)
    print(f"[density] native LJ scale={scale:g} at fixed box", flush=True)
    app.run(relaxation_steps)
    if scale < 1.0:
        app.remove(lj)
compression_start = morse_steps + (len(cap_schedule) + len(native_schedule)) * relaxation_steps
print("[density] full LJ compression", flush=True)
'''


if __name__ == "__main__":
    original = _density_optim._STAGE_RUNNER
    begin = original.index("lj_scales = ")
    end = original.index("stretch = gala.AxialStretching", begin)
    replacement = original[:begin] + CAP_STAGE.strip() + "\n" + original[end:]
    compile(replacement, "run_density.py", "exec")
    _density_optim._STAGE_RUNNER = replacement
    raise SystemExit(main())
