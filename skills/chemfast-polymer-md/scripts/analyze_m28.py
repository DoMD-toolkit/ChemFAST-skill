#!/usr/bin/env python3
"""Analyze verified local XYMD archives into four-temperature MolCLIP records."""

import argparse
import csv
import hashlib
import json
import os
import pickle
import re
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter


def index_archive(archive, manifest, requested, limit):
    with manifest.open(encoding='utf-8-sig', newline='') as handle:
        entries = list(csv.DictReader(handle))
    ids = [r['mol_id'] for r in entries]
    if len(ids) != len(set(ids)) or any(not re.fullmatch(r'XYMD_\d+', i) for i in ids):
        raise ValueError('Invalid or duplicate IDs in the selection manifest')
    plans = {r['mol_id']: r['smiles'] for r in entries}
    available = {f.parent.name: f.parent for f in archive.glob('XYMD_*/completed.json')}
    names = list(dict.fromkeys(requested)) if requested else sorted(available.keys() & plans.keys())
    if any(i not in plans or i not in available for i in names):
        raise ValueError('Each specified system must appear in both the manifest and completed archive')
    return [(available[i], plans[i]) for i in names[:limit]]


def mark_complete(target, record, name, signature, temperatures):
    meta = record['meta']
    windows = meta['source_windows']
    if (record['system_id'] != name or meta['schema_version'] != 'm2.8'
            or meta['source_signature'] != signature or 'structure_graph' not in record
            or list(record['dynamics']['temperature_K']) != list(temperatures)
            or list(record['conformation']['temperature_K']) != list(temperatures)
            or [w['temperature_K'] for w in windows] != list(temperatures)
            or any(w['n_frames'] != 9001 for w in windows)):
        raise ValueError(f'{name}: PKL identity, signature or sampling is inconsistent')
    stat = target.stat()
    marker = target.with_name('complete.json')
    pending = marker.with_suffix('.tmp')
    pending.write_text(json.dumps(dict(mol_id=name, schema_version='m2.8', signature=signature,
                                       temperature_K=list(temperatures), windows=windows,
                                       bytes=stat.st_size, mtime_ns=stat.st_mtime_ns,
                                       backend=meta['backend']), indent=2), encoding='utf-8')
    pending.replace(marker)
    target.with_name('error.json').unlink(missing_ok=True)


def run_case(args, case_dir, psmiles, local=None):
    import MDAnalysis as mda
    import numpy as np

    from PyKernel_261123_m2_7 import dynamics_config as cfg
    from PyKernel_261123_m2_7.compute_dynamics import analyze, write_pickle
    from PyKernel_261123_m2_7.mapping_m28 import build_psmiles_mapping
    from trajectory_m28 import TEMPERATURES, sources, window_info

    started = perf_counter()
    if local:
        name = local['mol_id']
        out = args.output
        start_gro = case_dir / 'evaluation/em/em0.gro'
        source_protocol_id = 'chemfast_400k_33ns'
        inputs = [start_gro]
        model_candidates = [case_dir / 'aa/atomistic.sdf']
    else:
        name = case_dir.name
        out = args.output / name
        start_gro = case_dir / 'input/start.gro'
        receipt = case_dir / 'completed.json'
        completion = json.loads(receipt.read_text(encoding='utf-8'))
        if completion['task']['mol_id'] != name or not (case_dir / 'SHA256SUMS').is_file():
            raise ValueError(f'{name}: incomplete or mismatched archive receipt')
        source_protocol_id = completion.get('protocol_id')
        inputs = [receipt, case_dir / 'SHA256SUMS', start_gro]
        model_candidates = []
        if args.model_root is not None:
            model_candidates = [path for path in (
                args.model_root / 'models' / name / 'aa' / 'atomistic.sdf',
                args.model_root / 'evaluation' / name / 'repaired_input' / 'optimized.sdf',
            ) if path.is_file()]
    out.mkdir(parents=True, exist_ok=True)
    target = out / 'data.pkl'
    holds = list(sources(case_dir, source_protocol_id))
    inputs.extend(f for _, _, tpr, parts in holds for f in [tpr, tpr.with_name('mdout.mdp'), *parts])
    family = args.families.get(name, '')
    code = [Path(__file__), Path(__file__).with_name('trajectory_m28.py'),
            Path(__file__).with_name('m27_config.py'),
            *sorted(Path(__file__).with_name('PyKernel_261123_m2_7').glob('*.py'))]
    if local:
        code += [Path(__file__).with_name('analyze_case.py'), Path(__file__).with_name('standard.py')]
    signature = hashlib.sha256(json.dumps({
        'psmiles': psmiles, 'family': family,
        'files': [[str(f.relative_to(case_dir)), f.stat().st_size, f.stat().st_mtime_ns] for f in inputs],
        'archive_checksums': None if local else hashlib.sha256((case_dir / 'SHA256SUMS').read_bytes()).hexdigest(),
        'model_sdfs': [[str(f.relative_to(case_dir if local else args.model_root)),
                        hashlib.sha256(f.read_bytes()).hexdigest()] for f in model_candidates],
        'code': [hashlib.sha256(f.read_bytes()).hexdigest() for f in code],
    }, sort_keys=True).encode()).hexdigest()
    marker = out / 'complete.json'
    if target.is_file() and not args.map_only and not (local and args.profile == 'standard'):
        stat = target.stat()
        saved = json.loads(marker.read_text(encoding='utf-8')) if marker.is_file() else {}
        if (saved.get('mol_id') == name and saved.get('schema_version') == 'm2.8'
                and saved.get('signature') == signature and saved.get('bytes') == stat.st_size
                and saved.get('mtime_ns') == stat.st_mtime_ns
                and saved.get('temperature_K') == list(TEMPERATURES)):
            print(f'{name}: matching complete m2.8 output already exists', flush=True)
            return 'cached'
        # Resume an interrupted commit or verify a result copied with a new mtime.
        with target.open('rb') as handle:
            mark_complete(target, pickle.load(handle), name, signature, TEMPERATURES)
        print(f'{name}: verified existing PKL and restored its completion marker', flush=True)
        return 'cached'

    tpr = holds[-1][2]
    topology = mda.Universe(str(tpr), convert_units=False)
    gro = mda.Universe(str(start_gro), convert_units=False)
    for attr in ('names', 'resnames', 'resindices'):
        if not np.array_equal(getattr(topology.atoms, attr), getattr(gro.atoms, attr)):
            raise ValueError(f'{name}: TPR and input GRO disagree on {attr}')
    for temp, _, other, _ in holds[:-1]:
        check = mda.Universe(str(other), convert_units=False)
        if not (np.array_equal(check.atoms.names, topology.atoms.names)
                and np.array_equal(check.atoms.resindices, topology.atoms.resindices)
                and np.array_equal(check.atoms.masses, topology.atoms.masses)
                and np.array_equal(check.bonds.indices, topology.bonds.indices)):
            raise ValueError(f'{name}: topology changed at {temp} K')
    for model in model_candidates:
        try:
            physical = build_psmiles_mapping(topology, psmiles, model_sdf=model)
        except (OSError, ValueError, RuntimeError) as exc:
            print(f'{name}: skipped model SDF {model}: {exc}', flush=True)
        else:
            print(f'{name}: verified model SDF {model}', flush=True)
            break
    else:
        physical = build_psmiles_mapping(topology, psmiles)
    archive_meta = {**physical['report']['metadata'], 'source_archive': str(case_dir),
                    'family': family, 'schema_version': 'm2.8'}
    if source_protocol_id is not None:
        archive_meta['source_protocol_id'] = source_protocol_id
    if args.map_only:
        analyze(name, map_only=True, case=dict(run=out, out=out, tpr=tpr, physical=physical,
                                              metadata=archive_meta, source_files=inputs))
        return 'mapped'
    verified_at = perf_counter()
    with TemporaryDirectory(prefix=f'm28-{name}-', dir=args.scratch) as directory:
        scratch = Path(directory)
        windows, prepared = [], {}
        for temp, origin, hold_tpr, parts in holds:
            part, = parts
            w = window_info(part, origin)
            prepared[temp] = (part.name, w['start_ps'], w['stop_ps'])
            windows.append({'temperature_K': temp, 'source_stage': hold_tpr.parent.name, **w})
        cfg.TRAJECTORIES = prepared
        cfg.TRAJECTORY_ALREADY_UNWRAPPED = True
        job = dict(run=scratch, out=scratch / 'analysis', tpr=tpr, physical=physical,
                   metadata={**archive_meta, 'windows': windows}, source_files=inputs,
                   holds={temp: (origin, parts[0]) for temp, origin, _, parts in holds})
        if local and args.profile == 'standard':
            from standard import six_properties
            six_properties(name, topology, job, out, args, signature)
            return 'complete'
        record = analyze(name, case=job)
        record['meta'].update(archive_meta, source_windows=windows,
                              source_signature=signature, backend=args.backend)
        for k in ('temperature_K',):
            if list(record['dynamics'][k]) != list(prepared) or list(record['conformation'][k]) != list(prepared):
                raise ValueError('Temperature axes were not preserved')
        save_at = perf_counter()
        write_pickle(target, record)
        mark_complete(target, record, name, signature, TEMPERATURES)
        profile = {**record['meta']['analysis_timing'], 'input_check_and_physical_mapping_s': verified_at-started,
                   'pkl_write_s': perf_counter()-save_at, 'wall_s': perf_counter()-started}
        (out / 'profile.json').write_text(json.dumps(profile, indent=2), encoding='utf-8')
    print(f'{name}: complete in {perf_counter() - started:.1f} s', flush=True)
    return 'complete'


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--archive', required=True, type=Path, help='This archive node’s mdrun_results')
    cli.add_argument('--selection', required=True, type=Path, help='CSV with mol_id and smiles')
    cli.add_argument('--model-root', type=Path, help='Optional cohort root with ChemFAST model metadata')
    cli.add_argument('--output', required=True, type=Path, help='Separate writable Analysis_m28 directory')
    cli.add_argument('--scratch', type=Path, help='Writable temporary volume (defaults to output)')
    action = cli.add_mutually_exclusive_group(required=True)
    action.add_argument('--id', action='append')
    action.add_argument('--ids-file', type=Path, help='Frozen cohort with one XYMD ID per line')
    action.add_argument('--all', action='store_true')
    cli.add_argument('--limit', type=int)
    cli.add_argument('--map-only', action='store_true')
    cli.add_argument('--backend', choices=['cpu', 'cuda'], default='cpu')
    cli.add_argument('--threads', type=int, default=4)
    args = cli.parse_args()
    if args.threads < 1 or (args.limit is not None and args.limit < 1):
        cli.error('Threads and limit must be positive')
    args.archive, args.output = args.archive.resolve(), args.output.resolve()
    args.scratch = (args.scratch or args.output).resolve()
    for path in (args.output, args.scratch):
        if path == args.archive or args.archive in path.parents:
            cli.error('Keep outputs and scratch outside the production archive')
    os.environ['M27_NUM_THREADS'] = str(args.threads)
    os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
    from PyKernel_261123_m2_7 import dynamics_config as cfg
    cfg.FFT_WORKERS = args.threads
    cfg.USE_CUDA = args.backend == 'cuda'
    if args.backend == 'cuda' and not args.map_only:
        import torch
        from numba import cuda
        if not torch.cuda.is_available() or not cuda.is_available():
            cli.error('--backend cuda requires CUDA for both the Torch and Numba kernels')
    with args.selection.open(encoding='utf-8-sig', newline='') as handle:
        args.families = {r['mol_id']: r.get('primary_family', '') for r in csv.DictReader(handle)}
    requested = args.id
    if args.ids_file:
        requested = args.ids_file.read_text(encoding='utf-8-sig').split()
        if not requested:
            cli.error('--ids-file is empty')
    jobs = index_archive(args.archive, args.selection, requested, args.limit)
    if not jobs:
        cli.error('No completed archives match the selection table')
    args.output.mkdir(parents=True, exist_ok=True)
    args.scratch.mkdir(parents=True, exist_ok=True)
    failures = 0
    for case, smiles in jobs:
        try:
            status = run_case(args, case, smiles)
            print(case.name, status, flush=True)
        except (OSError, ValueError, RuntimeError, KeyError, IndexError, EOFError, pickle.UnpicklingError) as exc:
            failures += 1
            error = args.output / case.name / 'error.json'
            error.parent.mkdir(parents=True, exist_ok=True)
            error.write_text(json.dumps({'mol_id': case.name, 'error': str(exc)}, indent=2))
            print(case.name, 'failed', exc, flush=True)
    print(f'{len(jobs) - failures}/{len(jobs)} systems successful', flush=True)
    return int(bool(failures))


if __name__ == '__main__':
    raise SystemExit(main())
