"""Reader for formatted B2.5 Wide Grid files (EUPL-1.1).

The *cf records declare the type and count. Unlike the legacy parser, no
array shape is inferred from the length of a block. Field-specific shapes are
assigned by the caller using the Fortran ordering and nCv/nFc/nVx metadata.
"""
import re
import numpy as np

_CF = re.compile(r'^\s*\*cf:\s+(\S+)\s+(\d+)\s+(\S+)', re.I)


def is_wide_grid(filename):
    """Recognise the mesh header, not the SOLPS version number."""
    with open(filename, 'r') as fh:
        for line in fh:
            m = _CF.match(line)
            if m:
                fields = m.group(3).lower().split(',')
                return 'ncv' in fields and 'nci' in fields
    raise ValueError('No B2.5 geometry header found: {}'.format(filename))


def read_blocks(filename, wanted=None):
    """Return named numeric records as flat arrays, preserving Fortran order.

    Character and unknown record types are ignored. Missing or truncated
    requested numeric records cannot silently become zero arrays.
    """
    wanted = None if wanted is None else {w.lower() for w in wanted}
    records = {}
    current = None
    values = []

    def finish():
        if current is None:
            return
        name, count, dtype = current
        if len(values) != count:
            raise ValueError('{}: block {} declares {} entries, read {}.'.format(filename, name, count, len(values)))
        if name in records:
            raise ValueError('{}: duplicate block {}.'.format(filename, name))
        records[name] = np.asarray(values, dtype=dtype)

    with open(filename, 'r') as fh:
        for line in fh:
            if line.lstrip().lower().startswith('*cf:'):
                finish()
                current, values = None, []
                m = _CF.match(line)
                if not m:
                    continue
                kind, count, name = m.groups()
                kind, name = kind.lower(), name.lower()
                if wanted is not None and name not in wanted:
                    continue
                if kind in ('int', 'integer', 'real', 'double'):
                    current = (name, int(count), np.int64 if kind in ('int', 'integer') else np.float64)
                continue
            if current is not None:
                converter = int if current[2] is np.int64 else float
                values.extend(converter(v.replace('D','E').replace('d','e')) for v in line.split())
        finish()
    return records


def array(blocks, name, shape=None):
    """Get and validate a required field, optionally restoring its Fortran dimensions."""
    key = name.lower()
    if key not in blocks:
        raise ValueError('Missing required B2.5 field: {}'.format(name))
    data = blocks[key]
    if shape is not None:
        if data.size != np.prod(shape):
            raise ValueError('{}: expected shape {}, found {} entries.'.format(name, shape, data.size))
        data = data.reshape(shape, order='F')
    if not np.isfinite(data).all():
        raise ValueError('{} contains non-finite values.'.format(name))
    return data


def grid_dimensions(blocks):
    """Current seven-entry and historical six-entry WG geometry headers."""
    for key in ('nci,ncg,ncv,nfc,nvx,nfs,nft', 'nci,ncg,ncv,nfc,nvx,nfs'):
        if key in blocks:
            data = array(blocks, key, (len(key.split(',')),))
            dims = dict(zip(key.split(','), map(int, data)))
            if dims['nci'] <= 0 or dims['ncg'] < 0 or dims['nci'] + dims['ncg'] != dims['ncv'] or dims['nvx'] <= 0 or dims['nfc'] <= 0:
                raise ValueError('Inconsistent Wide Grid dimensions.')
            return dims
    raise ValueError('Missing Wide Grid geometry dimensions.')


def connectivity_list(offsets, entries, index, maximum):
    """Read a single variable-length, one-based SOLPS connectivity record."""
    start, count = map(int, offsets[index])
    start -= 1
    if start < 0 or count < 0 or start+count > len(entries):
        raise ValueError('Invalid connectivity offset/count for cell {}.'.format(index+1))
    ids = entries[start:start+count].astype(np.int64)-1
    if np.any(ids < 0) or np.any(ids >= maximum):
        raise ValueError('Out-of-range connectivity ID for cell {}.'.format(index+1))
    return ids


def cell_polygon(cell, cvvxp, cvvx, cvfcp, cvfc, fcvx, nvx):
    """Reconstruct the boundary cycle from face endpoints, not angular sorting.

    cvVx is used to check the result. Boundary winding and starting vertex are
    immaterial, but no non-adjacent vertices may be joined.
    """
    vertices = connectivity_list(cvvxp, cvvx, cell, nvx)
    faces = connectivity_list(cvfcp, cvfc, cell, len(fcvx))
    adjacency = {}
    for a,b in fcvx[faces]:
        a,b = int(a)-1,int(b)-1
        if a == b or min(a,b) < 0 or max(a,b) >= nvx:
            raise ValueError('Invalid face vertices for cell {}.'.format(cell+1))
        adjacency.setdefault(a, []).append(b)
        adjacency.setdefault(b, []).append(a)
    if set(adjacency) != set(vertices) or any(len(v) != 2 for v in adjacency.values()):
        raise ValueError('Non-simple or inconsistent face cycle for cell {}.'.format(cell+1))
    start = int(vertices[0]); cycle = [start]; previous = None
    while True:
        neighbours = adjacency[cycle[-1]]
        nxt = neighbours[0] if neighbours[0] != previous else neighbours[1]
        if nxt == start:
            break
        if nxt in cycle:
            raise ValueError('Disconnected face cycle for cell {}.'.format(cell+1))
        previous = cycle[-1]; cycle.append(nxt)
    if len(cycle) != len(adjacency):
        raise ValueError('Disconnected polygon for cell {}.'.format(cell+1))
    return np.asarray(cycle, dtype=np.int32)
