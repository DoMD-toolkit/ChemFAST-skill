"""Keep complete actual repeats whose mapped heavy-atom connectivity matches M."""
import csv
from collections import defaultdict
import numpy as np


def select_template_repeats(mapping,bonds,outdir):
    # Work with the mapper's existing indices; do not rematch or renumber atoms.
    mol=mapping['mol']
    template_edges={tuple(sorted((b.GetBeginAtomIdx(),b.GetEndAtomIdx())))
                    for b in mol.GetBonds()}
    removable=set(mapping['report']['missing_interior_anhydride_oxygen_indices'])
    chain,repeat,inter=mapping['chain'],mapping['repeat'],mapping['inter']
    heavy=mapping['numbers']>1
    keys=list(zip(chain.tolist(),repeat.tolist()))
    atoms=defaultdict(list)
    for i,key in enumerate(keys):
        atoms[key].append(i)
    actual_edges=defaultdict(set)
    for i,j in bonds:
        if heavy[i] and heavy[j] and keys[i]==keys[j]:
            actual_edges[keys[i]].add(tuple(sorted((int(inter[i]),int(inter[j])))))

    before=mapping['kept'].copy()
    matches=np.zeros(len(inter),dtype=bool)
    checks={}
    for key,ids in sorted(atoms.items()):
        present={int(inter[i]) for i in ids if heavy[i]}
        missing=set(range(mapping['n_inter']))-present
        expected={edge for edge in template_edges if set(edge)<=present}
        absent=expected-actual_edges[key]
        extra=actual_edges[key]-expected
        matched=not (missing-removable or absent or extra)
        matches[ids]=matched
        checks[key]={'template_connection_match':matched,
                     'selected_for_dynamics':bool(matched and before[ids].all()),
                     'unexpected_missing_heavy_indices':';'.join(map(str,sorted(missing-removable))),
                     'missing_template_bonds':';'.join(f'{i}-{j}' for i,j in sorted(absent)),
                     'extra_actual_bonds':';'.join(f'{i}-{j}' for i,j in sorted(extra))}

    selected=[key for key,row in checks.items() if row['selected_for_dynamics']]
    mapping['kept_before_template_filter']=before
    mapping['template_connection_match']=matches
    mapping['kept']=before & matches
    mapping['selected_repeat_keys']=np.asarray(selected,dtype=np.int32).reshape(-1,2)
    summary={'method':'template_heavy_connectivity',
             'definition':'Exact mapped heavy-atom edge equality within each B-A repeat; '
                          'only the original mapper-recognized missing anhydride oxygen is allowed. '
                          'External bonds, bond orders and terminal H states are not compared.',
             'n_repeats_total':len(atoms),
             'n_repeats_before_filter':sum(bool(before[ids].all()) for ids in atoms.values()),
             'n_repeats_matching_template':sum(row['template_connection_match'] for row in checks.values()),
             'n_repeats_selected':len(selected),
             'n_atoms_selected_including_H':int(mapping['kept'].sum())}
    mapping['report']['template_selection']=summary
    mapping['report']['note']+=' Dynamics use only repeats passing template heavy-connectivity selection.'

    # Preserve the original audit columns and append the actual dynamics selection.
    for filename in ('repeat_units.csv','atom_mapping.csv'):
        path=outdir/filename
        with path.open(newline='') as stream:
            reader=csv.DictReader(stream)
            fields=list(reader.fieldnames)
            rows=list(reader)
        if filename=='repeat_units.csv':
            additions=list(next(iter(checks.values())))
            for row in rows:
                row.update(checks[(int(row['chain_index']),int(row['repeat_index']))])
        else:
            additions=['template_connection_match','kept_for_dynamics']
            for row in rows:
                i=int(row['atom_index'])
                row.update(template_connection_match=bool(matches[i]),
                           kept_for_dynamics=bool(mapping['kept'][i]))
        with path.open('w',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=fields+[f for f in additions if f not in fields])
            writer.writeheader();writer.writerows(rows)
    if not selected:
        raise ValueError('No retained repeat matches template heavy-atom connectivity; see repeat_units.csv')
    return summary
