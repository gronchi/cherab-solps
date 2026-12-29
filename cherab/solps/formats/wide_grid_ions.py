"""Ion velocity selection for SOLPS-ITER Wide Grids (EUPL-1.1)."""
import re
import warnings
from pathlib import Path

import numpy as np

from ..b2.wide_grid import array
from ..wide_grid_velocity import bulk_ion_velocity


def drift_fields(mode, drifts, extra, fort31):
    """Validate the selection before reading optional, sometimes large, fields."""
    if mode not in ('transport', 'bulk', 'eirene'):
        raise ValueError("velocity_mode must be 'transport', 'bulk' or 'eirene'.")
    if fort31 is not None and mode != 'eirene':
        raise ValueError("eirene_fort31_file_path requires velocity_mode='eirene'.")
    if mode != 'bulk':
        if drifts is not None or extra is not None:
            raise ValueError("bulk_drifts and bulk_perpendicular_velocity require velocity_mode='bulk'.")
        return ()
    if drifts is None:
        return ('vaecrb', 'wadia')
    if not isinstance(drifts, (tuple, list)) or any(k not in ('vaecrb', 'wadia') for k in drifts):
        raise ValueError("bulk_drifts must be a sequence of 'vaecrb' and/or 'wadia', or ().")
    if len(set(drifts)) != len(drifts):
        raise ValueError('Duplicate bulk drifts would double count the velocity.')
    return tuple(drifts)


def _table(lines, start, n, width):
    rows = np.loadtxt(lines[start:start+n], ndmin=2)
    if (rows.shape != (n, width) or not np.isfinite(rows).all()
            or not np.array_equal(rows[:, 0], np.arange(1, n+1))):
        raise ValueError('Invalid fort.31 row count, cell IDs or data.')
    return rows


def _match(actual, expected, label):
    # B2.5 write_f31 uses es15.7.
    if not np.allclose(actual, expected, rtol=1e-6, atol=1e-12):
        raise ValueError('fort.31 does not match the loaded grid/state: ' + label)


def read_ion_background(path, sim, identities):
    r"""Read physical ion vectors from WG write_f31, including actual switches and caps.

    For B2 native Cartesian components in m/s the conversion is

    .. math::

        (v_R,v_\phi,v_Z)=(V_x,-V_z,V_y).

    No absolute value or parallel re-projection is applied. For default
    style 0, background 1, unit factors and no limiter, the expected
    native signed result is :math:`V_z=s(a t-D_p p/t)`, where
    :math:`s=\mathrm{sign}(B_z^{native}), t=|B_z^{native}|/B,
    p=B_p/B, a=u_\parallel`. Style 1 can change the poloidal component
    without changing this toroidal formula. The radial component is read
    directly. Match by mass, nuclear charge and charge state, not block order.
    """
    mesh = sim.mesh
    n = mesh.nci
    lines = Path(path).read_text().splitlines()
    if len(lines) < 7 or 'EIRENE PLASMA FILE' not in lines[0]:
        raise ValueError('Expected a Wide Grid fort.31 plasma file.')
    if tuple(map(int, lines[6].split())) != (mesh.ncv, n, mesh.nfc):
        raise ValueError('fort.31 dimensions do not match the Wide Grid.')
    misc = _table(lines, 7, n, 16)
    _match(misc[:, 3:6], sim.b_field_cylindrical[[0, 2, 1]].T * [1, 1, -1], 'magnetic field')
    _match(misc[:, 1], sim.electron_temperature, 'Te')
    _match(misc[:, 2], sim.electron_density, 'ne')
    found = {}
    for j, line in enumerate(lines):
        if not re.fullmatch(r'\*\*\* ION #\s*\d+ PLASMA DATA', line.strip()):
            continue
        if j+5 >= len(lines) or int(lines[j+5]) != n:
            raise ValueError('Invalid fort.31 ion block size.')
        key = tuple(map(float, lines[j+4].split()))
        if len(key) != 3 or not np.isfinite(key).all():
            raise ValueError('Invalid fort.31 ion identity.')
        if key[2] == 0:  # optional fluid-neutral background
            continue
        matches = [i for i, item in identities.items() if np.allclose(item, key, rtol=1e-6, atol=0)]
        if len(matches) != 1 or matches[0] in found:
            raise ValueError('Unmatched or ambiguous fort.31 ion identity: {}'.format(key))
        i = matches[0]
        data = _table(lines, j+6, n, 6)
        _match(data[:, 1], sim.ion_temperature, 'Ti')
        _match(data[:, 2], sim.species_density[i], 'ni')
        found[i] = data[:, [3, 5, 4]].T * np.array([[1], [-1], [1]])
    if found.keys() != identities.keys():
        raise ValueError('Missing ion species in fort.31.')
    return np.stack([found[i] for i in identities])


def set_ion_mode(sim, values, fields, am, zn, charges, mode, drifts, extra, fort31):
    r"""Replace charged species only and record the projection diagnostic.

    The reported maximum is :math:`\max_{i,c}|\mathbf v_{i,c}\cdot
    \hat{\mathbf b}_c-u_{\parallel,i,c}|` in m/s. It measures consistency
    with the saved parallel constraint, not physical accuracy.
    """
    meta = sim.velocity_reconstruction
    meta['velocity_mode'] = mode
    meta['ions'] = meta['b2_species']
    ions = np.flatnonzero(charges != 0)
    b = sim.b_field_cylindrical
    if mode == 'transport':
        if values is not None:
            sim.velocities_cylindrical = values
        if values is None or not ions.size or np.any(np.linalg.norm(b, axis=0) == 0):
            return
    if not ions.size:
        raise ValueError('Requested an ion velocity mode on a grid without ions.')
    if sim.b_field_cylindrical is None or np.any(np.linalg.norm(sim.b_field_cylindrical, axis=0) == 0):
        raise ValueError('Ion modes require a nonzero magnetic field.')
    parallel = array(fields, 'ua', (sim.mesh.ncv, len(charges)))[sim.mesh.cell_ids].T
    if mode == 'transport':
        v = values[ions]
    elif mode == 'bulk':
        v = bulk_ion_velocity(sim, parallel, fields, ions, drifts, extra)
        meta.update(ions='parallel_plus_perpendicular', bulk_drifts=drifts,
                    extra_perpendicular=extra is not None)
    else:
        identities = {i: (am[i], zn[i], charges[i]) for i in ions}
        v = read_ion_background(fort31, sim, identities)
        meta.update(ions='fort.31', fort31=str(fort31))
    residual = (v * (b / np.linalg.norm(b, axis=0))).sum(1) - parallel[ions]
    meta['max_parallel_residual_m_s'] = float(np.max(abs(residual)))
    if mode == 'eirene' and np.any(abs(residual) > 1e-5 + 2e-7*np.linalg.norm(v, axis=1)):
        warnings.warn('fort.31 velocity projection differs from ua beyond export precision. '
                      'Check coupling options, limits and snapshot identity. Preserving exported values.',
                      RuntimeWarning)
    if mode == 'transport':
        return
    values[ions] = v
    sim.velocities_cylindrical = values
    meta['fluid_neutrals'] = meta['b2_species']
    meta['b2_species'] = 'species_specific'
