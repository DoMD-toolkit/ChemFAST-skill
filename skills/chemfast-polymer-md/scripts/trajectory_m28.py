"""Read one archived GROMACS trajectory and validate its analysis window per hold."""

from collections import OrderedDict
from time import perf_counter

import networkx as nx
import numpy as np
from MDAnalysis.lib.formats.libmdaxdr import XTCFile

from PyKernel_261123_m2_7.whole_chain import chain_tree, restore_chain

TEMPERATURES = (600, 800, 900, 1000)
HOLDS = OrderedDict(zip(TEMPERATURES, (
    ('07_hold_600K_1ns', 27_000_000), ('05_hold_800K_1ns', 24_000_000),
    ('03_hold_900K_1ns', 22_000_000), ('01_hold_1000K_1ns', 20_000_000))))
HEATING_HOLDS = OrderedDict(zip(TEMPERATURES, (
    ('01_hold_600K_1ns', 25_000_000), ('03_hold_800K_1ns', 28_000_000),
    ('05_hold_900K_1ns', 30_000_000), ('07_hold_1000K_1ns', 32_000_000))))
DT_PS = 0.001
SAVE_STEPS = 100
WINDOW_OFFSET = 100_000
HOLD_STEPS = 1_000_000


def sources(case, protocol_id=None):
    heating = protocol_id in ('chemfast_400k_33ns', 'void_retry_400k_20261212', 'mdrun_failed_retry_400k_20261211')
    holds = HEATING_HOLDS if heating else HOLDS
    for temperature, (stage, origin) in holds.items():
        directory = case / stage
        mdp = {}
        for line in (directory / 'mdout.mdp').read_text().splitlines():
            fields = line.split(';', 1)[0].split('=', 1)
            if len(fields) == 2:
                mdp[fields[0].strip().lower().replace('_', '-')] = fields[1].strip()
        if (float(mdp['dt']) != DT_PS or int(mdp['init-step']) != origin
                or int(mdp['nsteps']) != HOLD_STEPS or int(mdp['nstxout-compressed']) != SAVE_STEPS
                or float(mdp['ref-t']) != temperature):
            raise ValueError(f'{stage}: check the production time step, start step, duration, XTC interval and temperature against the expected {temperature} K hold')
        parts = list(directory.glob('md*.xtc'))
        if not parts or not (directory / 'run.tpr').is_file():
            raise FileNotFoundError(f'{stage}: missing XTC or TPR')
        if len(parts) != 1:
            raise ValueError(f'{stage}: expected one XTC, found {len(parts)}')
        yield temperature, origin, directory / 'run.tpr', parts


def window_info(part, origin):
    return {'production_start_step': origin + WINDOW_OFFSET, 'production_end_step': origin + HOLD_STEPS,
            'n_frames': (HOLD_STEPS - WINDOW_OFFSET) // SAVE_STEPS + 1,
            'frame_dt_ps': SAVE_STEPS * DT_PS, 'start_ps': WINDOW_OFFSET * DT_PS,
            'stop_ps': HOLD_STEPS * DT_PS, 'parts': [part.name]}


def iter_hold(part, origin, bonds, chains, timing):
    """Yield validated, continuous frames from the original XTC."""
    graph = nx.Graph()
    graph.add_nodes_from(range(len(chains)))
    graph.add_edges_from(map(tuple, bonds))
    tree = chain_tree(graph, chains)
    start, end = origin + WINDOW_OFFSET, origin + HOLD_STEPS
    expected = start
    last_frac = previous_step = None
    with XTCFile(str(part), 'r') as stream:
        stream = iter(stream)
        while True:
            started = perf_counter()
            frame = next(stream, None)
            timing['xtc_read_s'] += perf_counter() - started
            if frame is None:
                break
            step = int(frame.step)
            if previous_step is not None and step <= previous_step:
                raise ValueError(f'Non-increasing steps inside {part}')
            previous_step = step
            if step < start:
                continue
            if step > end:
                raise ValueError(f'{part}: step beyond end of its hold')
            if step != expected:
                raise ValueError(f'{part}: expected step {expected}, found {step}')
            started = perf_counter()
            raw = np.asarray(frame.x, dtype=np.float64)
            box = np.diag(frame.box).astype(np.float64)
            if (len(raw) != len(chains) or not np.isfinite(raw).all()
                    or not np.isfinite(frame.box).all() or np.min(box) < 4
                    or not np.allclose(frame.box, np.diag(box), atol=1e-5)):
                raise ValueError('Expected finite coordinates and an orthorhombic box of at least 4 nm')
            frac = raw / box
            if last_frac is None:
                frac = restore_chain(raw, box, *tree) / box
            else:
                frac -= np.rint(frac - last_frac)
            last_frac = frac
            expected += SAVE_STEPS
            positions = np.asarray(frac * box, np.float32)
            timing['unwrap_s'] += perf_counter() - started
            yield step - origin, positions, frame.box
    if expected != end + SAVE_STEPS:
        raise ValueError(f'{part}: incomplete window, missing step {expected}; expected end at {end}')


def prepare_hold(parts, origin, out, bonds, chains):
    """Write a relative-time XTC for comparison with the former analysis path."""
    part, = parts
    timing = dict(xtc_read_s=0., unwrap_s=0.)
    with XTCFile(str(out), 'w') as target:
        for step, positions, box in iter_hold(part, origin, bonds, chains, timing):
            target.write(positions, box, step, step * DT_PS, precision=1000.0)
    return window_info(part, origin)


def stream_window(part, origin, cache, topology, physical, indices, conformation, timing):
    """Feed dynamics and sampled structure from a single pass through the original XTC."""
    timing.update(xtc_read_s=0., unwrap_s=0., cache_write_s=0.)
    window = window_info(part, origin)
    count, dt = window['n_frames'], window['frame_dt_ps']
    spacing = conformation.cfg.STRUCTURE_STRIDE_PS
    stride = round(spacing / dt)
    if stride < 1 or not np.isclose(stride * dt, spacing) or (count - 1) % stride:
        raise ValueError('Structure sampling must align with the saved frame spacing and window')
    coords = np.lib.format.open_memmap(cache, mode='w+', dtype=np.float32,
                                      shape=(count, len(indices), 3))
    times, boxes = np.empty(count), np.empty(count)

    def samples():
        for i, (step, positions, box) in enumerate(
                iter_hold(part, origin, topology.bonds.indices, physical['chain'], timing)):
            started = perf_counter()
            # Match the former temporary XTC's 0.001 nm coordinate precision.
            scaled = positions * np.float32(1000)
            positions = np.trunc(scaled + np.copysign(np.float32(.5), scaled)) * np.float32(.001)
            dims = np.diag(box)
            times[i] = np.float32(step * DT_PS)
            boxes[i] = np.mean(dims)
            coords[i] = positions[indices]
            timing['cache_write_s'] += perf_counter() - started
            if i % stride == 0:
                yield times[i], positions, np.r_[dims, [90., 90., 90.]]

    structure = conformation.window_from_frames(samples(), (count - 1) // stride + 1, part.name, timing)
    started = perf_counter()
    coords.flush()
    timing['cache_write_s'] += perf_counter() - started
    return coords, times, float(np.mean(boxes)), topology.atoms.masses[indices], dt, structure
