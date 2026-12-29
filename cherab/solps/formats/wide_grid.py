"""Native SOLPS-ITER Wide Grid loader for formatted B2.5/EIRENE files (EUPL-1.1)."""

import os
import re
import warnings

import numpy as np
from scipy.constants import elementary_charge, speed_of_light

from ..b2.wide_grid import (
    array,
    cell_polygon,
    connectivity_list,
    grid_dimensions,
    read_blocks,
)
from ..eirene import Eirene
from ..solps_plasma import b2_flux_to_velocity
from ..wide_grid_mesh import WideGridMesh
from ..wide_grid_velocity import FACE_FIELDS, WideGridFaceGeometry, cylindrical_velocity
from . import _common
from .wide_grid_balance import balance_power, particle_flux
from .wide_grid_ions import drift_fields, set_ion_mode

_GEOMETRY = {
    'nci,ncg,ncv,nfc,nvx,nfs,nft',
    'nci,ncg,ncv,nfc,nvx,nfs',
    'isymm',
    'cvvxp',
    'cvvx',
    'cvfcp',
    'cvfc',
    'fcvx',
    'vxx',
    'vxy',
    'cvvol',
    'cvx',
    'cvy',
    'cvbb',
    'cveb',
    'fcvol',
} | FACE_FIELDS
_STATE = {
    'ncv,nfc,ns',
    'zn',
    'am',
    'zamin',
    'zamax',
    'ne',
    'te',
    'ti',
    'na',
    'ua',
    'tn',
    'fna',
    'fne',
    'fch',
    'ue',
}


def load_wide_grid_mesh(mesh_file_path, face_density_style=0):
    """Load physical cell polygons and retain native IDs; return mesh and geometry blocks."""
    geo = read_blocks(mesh_file_path, _GEOMETRY)
    return _mesh_from_blocks(geo, face_density_style), geo


def _mesh_from_blocks(geo, face_density_style=0):
    dims = grid_dimensions(geo)
    nci, ncv, nfc, nvx = (dims[k] for k in ('nci', 'ncv', 'nfc', 'nvx'))
    if int(array(geo, 'isymm', (1,))[0]) != 1:
        raise NotImplementedError('Only axisymmetric (isymm=1) Wide Grids are supported.')
    vertices = np.column_stack((array(geo, 'vxx', (nvx,)), array(geo, 'vxy', (nvx,))))
    cvvxp = array(geo, 'cvvxp', (ncv, 2))
    cvvx = array(geo, 'cvvx')
    cvfcp = array(geo, 'cvfcp', (ncv, 2))
    cvfc = array(geo, 'cvfc')
    fcvx = array(geo, 'fcvx', (nfc, 2))
    polygons = [cell_polygon(c, cvvxp, cvvx, cvfcp, cvfc, fcvx, nvx) for c in range(nci)]
    centres = np.column_stack((array(geo, 'cvx', (ncv,))[:nci], array(geo, 'cvy', (ncv,))[:nci]))
    vol = array(geo, 'cvvol', (ncv,))[:nci]
    mesh = WideGridMesh(
        vertices,
        polygons,
        vol,
        ncv=ncv,
        cell_centres=centres,
        face_vertices=fcvx - 1,
        face_cells=array(geo, 'fccv', (nfc, 2)) - 1 if 'fccv' in geo else None,
        face_areas=array(geo, 'fcs', (nfc,)) if 'fcs' in geo else None,
        cell_faces=[connectivity_list(cvfcp, cvfc, c, nfc) for c in range(nci)],
        native_direction=array(geo, 'cveb', (ncv, 3))[:nci] if 'cveb' in geo else None,
    )
    mesh.face_geometry = WideGridFaceGeometry(mesh, geo, face_density_style) if FACE_FIELDS <= geo.keys() else None
    return mesh


class WideGridEirene(Eirene):
    """EIRENE data mapped to physical B2.5 cells; arrays have shape (species,nci)."""

    def __init__(self, mesh, counts, labels, version):
        na, nm, ni = counts
        super().__init__(None, None, na, nm, ni, na + nm + ni, labels, version)
        self.nci = mesh.nci
        self.ncv = mesh.ncv
        self.cell_ids = mesh.cell_ids
        self.tpa = None  # Optional native toroidal atom particle flux (m^-2 s^-1)

    def _check_dimensions(self, data, dim0):
        if data.shape != (dim0, self.nci):
            raise ValueError(
                'Wide Grid EIRENE field has shape {}, expected {}.'.format(data.shape, (dim0, self.nci))
            )


_FORT = re.compile(r'^\s*\*eirene\s+data\s+field\s+(.+?)\s+with\s+size\s+(\d+)', re.I)
_FORT_FIELDS = {
    'dab2',
    'tab2',
    'dmb2',
    'tmb2',
    'dib2',
    'tib2',
    'rfluxa',
    'pfluxa',
    'rfluxm',
    'pfluxm',
    'refluxa',
    'pefluxa',
    'refluxm',
    'pefluxm',
    'emiss',
    'emissmol',
    'srcml',
    'edissml',
    'eneutrad',
    'emolrad',
    'eionrad',
    'tfluxa',
}


def load_wide_grid_fort44(filename, mesh):
    """Read WG fort.44. Header identifies nCv or nCi, followed by version and Git tag."""
    blocks, current, values = {}, None, []

    def finish():
        if current is not None:
            name, n = current
            if len(values) != n:
                raise ValueError('{}: {} declares {} entries, read {}.'.format(filename, name, n, len(values)))
            if name in blocks:
                raise ValueError('Duplicate fort.44 block: {}'.format(name))
            blocks[name] = np.asarray(values, dtype=float)

    with open(filename, 'r') as fh:
        header = fh.readline().split()
        if len(header) < 2:
            raise ValueError('Invalid Wide Grid fort.44 header.')
        n = int(header[0])
        version = int(header[1])
        if n not in (mesh.ncv, mesh.nci):
            raise ValueError('fort.44 cell count {} does not match B2.5 ({} or {}).'.format(n, mesh.ncv, mesh.nci))
        counts = tuple(map(int, fh.readline().split()[:3]))
        if len(counts) != 3 or min(counts) < 0:
            raise ValueError('Invalid fort.44 species counts.')
        labels = [fh.readline().strip() for _ in range(sum(counts))]
        for line in fh:
            if line.lstrip().lower().startswith('*eirene'):
                finish()
                current, values = None, []
                m = _FORT.match(line)
                if m and m.group(1).lower() in _FORT_FIELDS:
                    current = (m.group(1).lower(), int(m.group(2)))
                    if current[1] == 0:
                        finish()
                        current = None
            elif current is not None:
                values.extend(float(v.replace('D', 'E').replace('d', 'e')) for v in line.split())
                # Some files insert an unlabelled wall-dimension record after
                # the plasma blocks. Stop after the declared count, not the
                # next header. A partial or overlong record still fails.
                if len(values) >= current[1]:
                    finish()
                    current, values = None, []
        finish()
    e = WideGridEirene(mesh, counts, labels, version)

    def get(name, ns=None):
        if name not in blocks:
            return None
        x = blocks[name]
        if not np.isfinite(x).all() or x.size % n or (ns is not None and x.size != ns * n):
            raise ValueError('Invalid extent or values for fort.44 field {}.'.format(name))
        x = x.reshape(-1, n)
        return x[:, mesh.cell_ids] if n == mesh.ncv else x

    for attr, name, k in [
        ('da', 'dab2', e.na),
        ('ta', 'tab2', e.na),
        ('dm', 'dmb2', e.nm),
        ('tm', 'tmb2', e.nm),
        ('di', 'dib2', e.ni),
        ('ti', 'tib2', e.ni),
        ('rpa', 'rfluxa', e.na),
        ('ppa', 'pfluxa', e.na),
        ('rpm', 'rfluxm', e.nm),
        ('ppm', 'pfluxm', e.nm),
        ('rea', 'refluxa', e.na),
        ('pea', 'pefluxa', e.na),
        ('rem', 'refluxm', e.nm),
        ('pem', 'pefluxm', e.nm),
        ('elosm', 'srcml', e.nm),
        ('edism', 'edissml', e.nm),
        ('emism', 'emissmol', 1),
    ]:
        if k:
            value = get(name, k)
            if value is not None:
                setattr(e, attr, value)
    if e.na:
        e.tpa = get('tfluxa', e.na)
    atom_emission = get('emiss', 1)
    if atom_emission is not None:
        e.emist = atom_emission if e.emism is None else atom_emission + e.emism
    rad = [get(k) for k in ('eneutrad', 'emolrad', 'eionrad')]
    if any(x is not None for x in rad):
        e.eradt = np.concatenate([x for x in rad if x is not None], axis=0).sum(axis=0, keepdims=True)
    return e


def _neutral_order(eirene, neutral_types):
    """Match neutral atom labels, rather than assuming species order."""
    if len(neutral_types) != eirene.na:
        raise ValueError('EIRENE atom count does not match neutral species in B2.5.')

    def normal(s):
        return ''.join(s.upper().split())

    labels = [normal(x) for x in eirene.species_labels[: eirene.na]]
    order = []
    for sp in neutral_types:
        keys = {normal(sp.symbol), normal(sp.name)}
        matches = [i for i, x in enumerate(labels) if x in keys]
        if len(matches) != 1:
            raise ValueError('Cannot uniquely match B2 neutral {} to EIRENE labels {}.'.format(sp.name, labels))
        order.append(matches[0])
    if len(set(order)) != len(order):
        raise ValueError('Ambiguous EIRENE neutral species mapping.')
    return order


def _create_simulation(mesh, types, charges, fields):
    """Select physical cells for the public fields, keeping guards in fields for fluxes."""

    def scalar(key):
        return array(fields, key, (mesh.ncv,))[mesh.cell_ids]

    density = array(fields, 'na', (mesh.ncv, len(charges)))[mesh.cell_ids].T.copy()
    return _common.create_simulation(
        mesh, types, charges, ne=scalar('ne'), te=scalar('te'), ti=scalar('ti'), na=density
    )


def load_solps_from_wide_grid(
    mesh_file_path,
    b2_state_file_path,
    b2_plasma_file_path=None,
    eirene_fort44_file_path=None,
    atomic_data=None,
    debug=False,
    wide_grid_face_density=None,
    eirene_toroidal_flux=None,
    *,
    velocity_mode='transport',
    bulk_drifts=None,
    bulk_perpendicular_velocity=None,
    eirene_fort31_file_path=None,
):
    r"""Load WG fields with the ordinary SOLPSSimulation API.

    :param str velocity_mode: Wide Grid ions only. 'transport' (default) uses
        particle flux and ua. 'bulk' uses ua and selected face drift speeds.
        'eirene' reads the signed ion background from a matching fort.31.
        Electrons and kinetic neutrals retain their separate treatments.
    :param tuple bulk_drifts: In bulk mode select 'vaecrb' (ExB) and/or
        'wadia' (diamagnetic). None selects both. Use () for parallel only.
    :param ndarray bulk_perpendicular_velocity: Optional additional velocity
        in m/s, (nion, 3, nci), in charged species order and (R, phi, Z).
    :param str eirene_fort31_file_path: Optional WG ion export path for
        'eirene'. Defaults beside b2fstate. For balance, supply explicitly.

    Physical fields exclude guards, but B2.5 face interpolation uses their raw
    densities. The equations for density and transport-flux interpolation
    and the conversion using ua are documented in
    :func:`cherab.solps.wide_grid_velocity.b2_wide_grid_velocity`.
    In transport mode, if face fields are missing the B2 fluid velocity is
    limited to :math:`\mathbf v=u_\parallel\mathbf B/|\mathbf B|` for nonzero field.

    Kinetic neutrals use EIRENE particle-flux moments divided by kinetic
    densities as documented in
    :func:`cherab.solps.wide_grid_velocity.eirene_wide_grid_velocity`.
    B2 fluid-neutral ua is never substituted automatically for an absent
    kinetic-neutral toroidal moment.
    """
    drifts = drift_fields(velocity_mode, bulk_drifts, bulk_perpendicular_velocity, eirene_fort31_file_path)
    if velocity_mode == 'eirene' and eirene_fort31_file_path is None:
        eirene_fort31_file_path = os.path.join(os.path.dirname(b2_state_file_path), 'fort.31')
    density_style = _face_density_style(b2_state_file_path, wide_grid_face_density)
    mesh, geo = load_wide_grid_mesh(mesh_file_path, density_style)
    st = read_blocks(b2_state_file_path, _STATE | set(drifts))
    ncv, nfc, ns = map(int, array(st, 'ncv,nfc,ns', (3,)))
    if (ncv, nfc) != (mesh.ncv, mesh.nfc) or ns <= 0:
        raise ValueError('B2.5 state dimensions do not match geometry.')
    zn = array(st, 'zn', (ns,))
    am = array(st, 'am', (ns,))
    zmax = array(st, 'zamax', (ns,))
    zmin = array(st, 'zamin', (ns,)) if 'zamin' in st else zmax
    if np.any(zmin != zmax):
        raise NotImplementedError('Bundled charge-state species are not supported by Cherab.')
    types = _common.raw_species(zn, am)
    sim, neutral = _create_simulation(mesh, types, zmax, st)
    solution = {}
    if b2_plasma_file_path and os.path.isfile(b2_plasma_file_path):
        solution = read_blocks(
            b2_plasma_file_path, {'ncv,nfc,ns', 'rqrad', 'rqbrm', 'dab2', 'tab2', 'fna', 'fne', 'ue', 'fch'}
        )
        if 'ncv,nfc,ns' in solution and tuple(array(solution, 'ncv,nfc,ns', (3,))) != (ncv, nfc, ns):
            raise ValueError('B2.5 plasma solution dimensions do not match state.')
    # Prefer state fields; use matching formatted solution fields if absent.
    flow = {**solution, **st}
    values = _set_magnetic_and_b2_velocity(sim, geo, flow, zmax, velocity_mode)
    set_ion_mode(
        sim,
        values,
        flow,
        am,
        zn,
        zmax,
        velocity_mode,
        drifts,
        bulk_perpendicular_velocity,
        eirene_fort31_file_path,
    )
    eirene = None
    if eirene_fort44_file_path and os.path.isfile(eirene_fort44_file_path):
        eirene = load_wide_grid_fort44(eirene_fort44_file_path, mesh)
        sim.eirene_simulation = eirene
        if neutral:
            order = _neutral_order(eirene, [types[i] for i in neutral])
            if eirene.da is None or eirene.ta is None:
                raise ValueError('Coupled fort.44 lacks atomic density or temperature.')

            def ordered(field):
                return field[order] if field is not None else None

            _set_kinetic_neutrals(
                sim,
                neutral,
                ordered(eirene.da),
                ordered(eirene.ta),
                ordered(eirene.ppa),
                ordered(eirene.rpa),
                ordered(eirene.tpa),
                eirene_toroidal_flux,
            )
        try:
            _common.set_halpha(sim, types, neutral, eirene, atomic_data)
        except (RuntimeError, ValueError, FileNotFoundError, KeyError) as exc:
            warnings.warn(f'H-alpha radiation not converted (atomic data unavailable): {exc}', RuntimeWarning)
    elif neutral and 'tn' in st and st['tn'].size == ncv:
        sim.neutral_temperature = np.broadcast_to(
            array(st, 'tn', (ncv,))[mesh.cell_ids] / elementary_charge, (len(neutral), mesh.nci)
        ).copy()
    if 'rqrad' in solution and 'rqbrm' in solution:

        def sum_radiation(k):
            x = array(solution, k)
            if x.size % ncv:
                raise ValueError('Unexpected {} dimensions.'.format(k))
            return x.reshape(-1, ncv)[:, mesh.cell_ids].sum(0)

        power = sum_radiation('rqrad') + sum_radiation('rqbrm')
        if eirene is not None:
            if eirene.eradt is not None:
                power -= eirene.eradt.sum(0)  # negative in EIRENE (energy sink)
            else:
                warnings.warn('No radiation data in fort.44. The total_radiation does not include '
                              'the radiation of neutrals.', RuntimeWarning)
        sim.total_radiation = power / mesh.vol
    if debug:
        print(
            'Wide Grid: {} active cells, {} guards, {} triangles, {} species'.format(
                mesh.nci, mesh.ncg, mesh.num_triangles, ns
            )
        )
    _check_species_speeds(sim)
    return sim


def _check_species_speeds(sim):
    """Report superluminal species values after any kinetic-neutral replacement.

    The diagnostic uses zero-based original B2 IDs. It flags an unphysical
    interpretation of flux divided by density and leaves the values unchanged.
    """
    if sim.velocities_cylindrical is None:
        return
    speeds = np.linalg.norm(sim.velocities_cylindrical, axis=1)
    bad = {}
    for i, row in enumerate(speeds):
        ids = sim.mesh.cell_ids[(row >= speed_of_light) | ~np.isfinite(row)]
        if ids.size:
            bad[i] = ids.tolist()
            warnings.warn(
                f'WG species {i} {sim.species_list[i]} has non-finite speeds or speeds '
                f'at or above c in {ids.size} cells. Inspect velocity_reconstruction'
                '["invalid_speed_cell_ids"] before physical use. Values preserved.',
                RuntimeWarning,
            )
    sim.velocity_reconstruction['invalid_speed_cell_ids'] = bad


def _face_density_style(filename, override):
    """Read B2.5's fcVol style from the run's b2mn.dat; default is 0."""
    if override is None:
        path = os.path.join(os.path.dirname(os.path.abspath(filename)), 'b2mn.dat')
        override = 0
        if os.path.isfile(path):
            with open(path) as f:
                for line in f:
                    match = re.match(r"^\s*['\"]?b2mndr_fcVol_style['\"]?\s+['\"]?(\d+)", line, re.I)
                    if match:
                        override = int(match.group(1))
    if override not in (0, 1):
        raise ValueError('wide_grid_face_density must be 0 (inverse volume) or 1 (mean).')
    return override


def _set_magnetic_and_b2_velocity(sim, geo, fields, charges, mode):
    r"""Load the magnetic field and reconstruct B2 transport velocities.

    With native field unit vector cvEb = :math:`(e_X,e_Y,e_Z)` and field
    magnitude :math:`B_0` (cvBb, fourth component), the Cherab field is

    .. math::

        (B_R,B_\phi,B_Z) = B_0(e_X,-e_Z,e_Y).

    Return a velocity array for subsequent ion selection. For alternate
    modes, fill only the fluid-neutral rows here. Use fna and ua with
    :func:`cherab.solps.wide_grid_velocity.b2_wide_grid_velocity`. If native
    face interpolation data or fna are missing, use only the field-parallel
    velocity, :math:`\mathbf v=u_\parallel\mathbf B/|\mathbf B|` for
    nonzero field, and warn.

    Electron velocities require ue. When fne is missing but fixed-charge
    species fluxes and fch are present, infer integrated electron face flux as

    .. math::

        \Gamma_{e,f,i} = \sum_s Z_s\Gamma_{s,f,i}-I_{f,i}/e,

    where :math:`I_{f,i}` is fch (A) and :math:`e` is the positive
    elementary charge (C); the fluxes are in particles/s. This omits
    external-species contributions, as noted by the warning. The same
    intflux interpolation and parallel constraint are then used with ne
    and ue. If ue is saved without face flux or weights, reconstruct only
    the parallel component; if ue is absent, leave electron velocity unset.

    Native references: B2.5 b2xpfe and utility/intflux.F.
    """
    mesh = sim.mesh
    ncv, nfc, ns = mesh.ncv, mesh.nfc, len(charges)
    sim.velocity_reconstruction = {'b2_species': 'not_available', 'electrons': 'not_available',
                                   'unavailable_species': list(range(ns))}
    if 'cvbb' not in geo or 'cveb' not in geo:
        warnings.warn('Wide Grid has no cvBb/cvEb; magnetic field and velocities are unset.', RuntimeWarning)
        return
    bb = array(geo, 'cvbb', (ncv, 4))[mesh.cell_ids]
    eb = array(geo, 'cveb', (ncv, 3))[mesh.cell_ids]
    bmag = bb[:, 3]
    if np.any(bmag < 0) or not np.allclose(np.linalg.norm(eb[bmag > 0], axis=1), 1, rtol=3e-3, atol=3e-3):
        raise ValueError('Invalid cvEb magnetic unit vectors in active cells.')
    direction = eb[:, [0, 2, 1]].T.copy()
    direction[1] *= -1
    sim.b_field_cylindrical = direction * bmag
    values = None
    if mode != 'transport' and 'ua' not in fields:
        raise ValueError('WG ion velocity modes require ua.')
    if 'ua' in fields:
        # Only reconstruct transport for fluid neutrals in the alternate ion modes.
        use = np.ones(ns, dtype=bool) if mode == 'transport' else (charges == 0)
        parallel = array(fields, 'ua', (ncv, ns))[mesh.cell_ids].T[use]
        values = np.zeros((ns, 3, mesh.nci))
        if use.any() and mesh.face_geometry is not None and 'fna' in fields:
            flux = array(fields, 'fna', (nfc, 2, ns)).transpose(2, 1, 0)
            density = array(fields, 'na', (ncv, ns)).T
            values[use] = b2_flux_to_velocity(
                sim, flux[use, 0], flux[use, 1], parallel, density_with_guards=density[use]
            )
            sim.velocity_reconstruction['b2_species'] = 'intflux_face_velocity_plus_ua'
            sim.velocity_reconstruction['face_density_style'] = mesh.face_geometry.density_style
        elif use.any():
            values[use] = parallel[:, None, :] * direction[None, :, :]
            sim.velocity_reconstruction['b2_species'] = 'parallel_only'
            species = 'B2.5' if mode == 'transport' else 'fluid-neutral'
            warnings.warn(
                f'Wide Grid {species} velocities contain only the field-parallel component; '
                'fna or native face interpolation weights are unavailable.',
                RuntimeWarning,
            )
        sim.velocity_reconstruction['unavailable_species'] = []
    else:
        warnings.warn('No parallel velocity (ua) in the B2.5 data. The velocities of ions are not available.',
                      RuntimeWarning)
    # Electron parallel velocity is not generally saved in b2fstate/balance.
    # Only reconstruct it when directly available; do not assume ion flow.
    if 'ue' in fields:
        ue = array(fields, 'ue', (ncv,))[mesh.cell_ids][None, :]
        fne = None
        if 'fne' in fields:
            fne = array(fields, 'fne', (nfc, 2))
        elif 'fna' in fields and 'fch' in fields:
            # b2xpfe, for fixed (unbundled) charges and no external species.
            ions = array(fields, 'fna', (nfc, 2, ns))
            fne = (
                np.sum(ions * np.asarray(charges)[None, None, :], axis=2)
                - array(fields, 'fch', (nfc, 2)) / elementary_charge
            )
            warnings.warn(
                'WG electron flux inferred from fixed-charge B2 species and fch; '
                'external-species contributions are not included.',
                RuntimeWarning,
            )
        if fne is not None and mesh.face_geometry is not None:
            density = array(fields, 'ne', (ncv,))[None, :]
            v = mesh.face_geometry.reconstruct(density, fne[None, :, 0], fne[None, :, 1])
            sim.electron_velocities_cylindrical = cylindrical_velocity(
                sim.b_field_cylindrical, v[:, 0], v[:, 1], parallel=ue
            )[0]
            sim.velocity_reconstruction['electrons'] = 'intflux_face_velocity_plus_ue'
        else:
            sim.electron_velocities_cylindrical = np.ascontiguousarray(ue * direction)
            sim.velocity_reconstruction['electrons'] = 'parallel_only'
            warnings.warn(
                'WG electron face flux or weights unavailable; electron velocity is parallel only.', RuntimeWarning
            )
    else:
        sim.velocity_reconstruction['electrons'] = 'not_available'
    return values


def _supplied_toroidal_flux(sim, value):
    """Explicit toroidal moments ordered by B2 neutral species, with optional guards."""
    value = np.asarray(value, dtype=float)
    mesh = sim.mesh
    nneutral = len(sim.neutral_list)
    if value.shape == (nneutral, mesh.ncv):
        return value[:, mesh.cell_ids]
    if value.shape == (nneutral, mesh.nci):
        return value
    raise ValueError('eirene_toroidal_flux must have shape (nneutral,nci) or (nneutral,ncv).')


def _set_kinetic_neutrals(sim, neutral, density, temperature, poloidal_flux, radial_flux, toroidal_flux, override):
    r"""Replace B2 fluid-neutral velocity with kinetic EIRENE moments.

    Install kinetic density :math:`n_a` before evaluating the flux moments.
    The reconstruction divides the cell-centred pfluxa/rfluxa (and an
    optional tfluxa) by :math:`n_a`, and transforms the result into
    Cherab cylindrical coordinates as described in
    :func:`cherab.solps.wide_grid_velocity.eirene_wide_grid_velocity`.

    .. math::

        u_{a,p}=\Gamma_{a,p}/n_a,\qquad
        u_{a,r}=\Gamma_{a,r}/n_a,\qquad
        v_{a,\phi}=-s_B\Gamma_{a,t}/n_a.

    Here :math:`s_B` is the native SOLPS toroidal-field sign. Set missing
    moments to zero with warnings; do not use B2 fluid-neutral ua in their
    place. Record completeness in sim.velocity_reconstruction.
    """
    densities = sim.species_density.copy()
    densities[neutral] = density
    sim.species_density = densities
    if temperature is not None:
        sim.neutral_temperature = temperature / elementary_charge
    if override is not None:
        toroidal_flux = _supplied_toroidal_flux(sim, override)
    if sim.b_field_cylindrical is None:
        return
    complete_poloidal = poloidal_flux is not None and radial_flux is not None
    shape = (len(neutral), sim.mesh.nci)
    if not complete_poloidal:
        warnings.warn(
            'WG EIRENE pfluxa/rfluxa unavailable in one or both directions; missing flow components set to zero.',
            RuntimeWarning,
        )
    if toroidal_flux is None:
        warnings.warn(
            'WG EIRENE toroidal particle flux is not saved in standard fort.44/balance.nc; '
            'kinetic-neutral toroidal velocity is set to zero, not taken from B2 ua.',
            RuntimeWarning,
        )
    _common.set_neutral_velocity(
        sim,
        neutral,
        np.zeros(shape) if poloidal_flux is None else poloidal_flux,
        np.zeros(shape) if radial_flux is None else radial_flux,
        toroidal=toroidal_flux,
    )
    sim.velocity_reconstruction['unavailable_species'] = [
        i for i in sim.velocity_reconstruction['unavailable_species'] if i not in neutral
    ]
    sim.velocity_reconstruction['eirene_neutrals'] = (
        'three_flux_moments'
        if complete_poloidal and toroidal_flux is not None
        else 'poloidal_plane_only'
        if complete_poloidal
        else 'incomplete_flux_moments'
    )


def load_wide_grid_from_balance(
    fhandle,
    mesh_file_path=None,
    wide_grid_face_density=None,
    eirene_toroidal_flux=None,
    *,
    velocity_mode='transport',
    bulk_drifts=None,
    bulk_perpendicular_velocity=None,
    eirene_fort31_file_path=None,
    balance_flux='auto',
    balance_radiation='auto',
):
    r"""Read the WG balance.nc schema written by B2.5 b2mod_balance.F.

    :param str balance_flux: WG only. Prefer fna_tot or fna. 'auto' permits
        complete drift-free estimates, 'total' disables estimates and
        'components' also permits drift estimates when totals are absent.
    :param str balance_radiation: WG only. 'auto' uses separate sinks.
        'legacy' requests hydrogenic rectangular accounting. 'off' skips it.
    :param str velocity_mode: Wide Grid ions only. 'transport' (default) uses
        particle flux and ua. 'bulk' uses ua and selected face drift speeds.
        'eirene' reads the signed ion background from a matching fort.31.
        Electrons and kinetic neutrals retain their separate treatments.
    :param tuple bulk_drifts: In bulk mode select 'vaecrb' (ExB) and/or
        'wadia' (diamagnetic). None selects both. Use () for parallel only.
    :param ndarray bulk_perpendicular_velocity: Optional additional velocity
        in m/s, (nion, 3, nci), in charged species order and (R, phi, Z).
    :param str eirene_fort31_file_path: Optional WG ion export path for
        'eirene'. Defaults beside b2fstate. For balance, supply explicitly.

    NetCDF arrays have the inverse dimension order of the Fortran records.
    Only axisymmetric geometries are supported (as in legacy balance loading).
    The standard balance.nc does not contain the symmetry flag isymm. It is taken
    from b2fgmtry, and the geometry is assumed axisymmetric if this file is not found.
    The balance file does not contain the raw fort.44 species labels or the
    complete neutral radiation data; the standard B2 neutral order is assumed.

    The native fna or fna_tot face particle flux is converted using the
    equations in :func:`cherab.solps.wide_grid_velocity.b2_wide_grid_velocity`.
    A matching b2fgmtry can supply intcellP/R weights omitted from balance.nc.
    Without the required geometry or flux, use the parallel-only fallback.
    Kinetic neutral fluxes use
    :func:`cherab.solps.wide_grid_velocity.eirene_wide_grid_velocity`.
    If the balance file contains time-averaged fluxes and densities, the
    ratio of averages is not in general the time average of the velocity:

    .. math::

        \frac{\langle\Gamma\rangle}{\langle n\rangle}
             \ne \left\langle\frac{\Gamma}{n}\right\rangle
        \quad\text{in general}.
    """
    drifts = drift_fields(velocity_mode, bulk_drifts, bulk_perpendicular_velocity, eirene_fort31_file_path)
    if velocity_mode == 'eirene' and eirene_fort31_file_path is None:
        raise ValueError('For balance data provide an explicit matching eirene_fort31_file_path.')
    dims = {k.lower(): int(v) for k, v in fhandle.dimensions.items() if v is not None}
    nci, ncv, nfc, nvx, ns = (dims[k] for k in ('nci', 'ncv', 'nfc', 'nvx', 'ns'))
    variables = {k.lower(): v for k, v in fhandle.variables.items()}

    def read(k):
        if k not in variables:
            raise ValueError('Missing WG balance field: {}'.format(k))
        return np.asarray(variables[k].data).copy()

    geo = {
        'nci,ncg,ncv,nfc,nvx,nfs,nft': np.asarray([nci, ncv - nci, ncv, nfc, nvx, 0, dims.get('nft', 0)]),
        'isymm': np.asarray([1]),
    }
    for k in _GEOMETRY:
        if k in variables:
            geo[k] = read(k).ravel(order='C')
    density_style = _face_density_style(fhandle.filename, wide_grid_face_density)
    # Native balance.nc currently omits intcellP/intcellR. A matching
    # b2fgmtry supplies them. Compare native connectivity and coordinates.
    if mesh_file_path is None and not FACE_FIELDS <= geo.keys():
        run = os.path.dirname(os.path.abspath(fhandle.filename))
        candidate = _common.geometry_path(run)
        if os.path.isfile(candidate):
            mesh_file_path = candidate
    if mesh_file_path is not None:
        external = read_blocks(mesh_file_path, _GEOMETRY)
        external_dims = grid_dimensions(external)
        for k, n in {'nci': nci, 'ncv': ncv, 'nfc': nfc, 'nvx': nvx}.items():
            if external_dims[k] != n:
                raise ValueError('WG balance and b2fgmtry do not match: {}'.format(k))
        for k in (
            'cvfcp',
            'cvfc',
            'fccv',
            'fcvx',
            'cvvxp',
            'cvvx',
            'vxx',
            'vxy',
            'cvvol',
            'fcqalf',
            'fcs',
            'cvx',
            'cvy',
            'cvbb',
            'cveb',
        ):
            if k in geo and (
                k not in external
                or geo[k].shape != external[k].shape
                or not np.allclose(geo[k], external[k], rtol=1e-10, atol=1e-12)
            ):
                raise ValueError('WG balance and b2fgmtry do not match: {}'.format(k))
        for k in FACE_FIELDS | {'fcvol'}:
            if k in external:
                geo[k] = external[k]
        if 'isymm' in external and geo['isymm'][0] == 1:  # a flag saved in balance.nc is also checked
            geo['isymm'] = external['isymm']
    mesh = _mesh_from_blocks(geo, density_style)
    am = read('am').reshape(ns)
    charges = read('za').reshape(ns)
    types = _common.balance_species(read('species'), am)
    flow = {k: read(k).ravel() for k in ('na', 'ne', 'te', 'ti', 'ua', 'ue', 'fne', 'fch') if k in variables}

    sim, neut = _create_simulation(mesh, types, charges, flow)
    flux, sim.balance_metadata = particle_flux(variables, (ns, 2, nfc), balance_flux)
    if flux is not None:
        flow['fna'] = flux.ravel()
    for key in drifts:
        data = read(key)
        if data.shape != (ns, 2, nfc):
            raise ValueError('Expected {} dimensions (ns, 2, nfc).'.format(key))
        flow[key] = data.ravel()
    values = _set_magnetic_and_b2_velocity(sim, geo, flow, charges, velocity_mode)
    zn = np.array([sp.atomic_number for sp in types])
    set_ion_mode(
        sim,
        values,
        flow,
        am,
        zn,
        charges,
        velocity_mode,
        drifts,
        bulk_perpendicular_velocity,
        eirene_fort31_file_path,
    )
    if 'dab2' in variables and neut:
        if dims.get('natm') != len(neut):
            raise ValueError('WG balance neutral count does not match B2 species.')
        n = dims.get('eirncv', ncv)
        if n not in (nci, ncv):
            raise ValueError('Unexpected EIRENE cell axis in WG balance.')

        def neutral_field(name):
            if name not in variables:
                return None
            data = array({name: read(name).ravel()}, name, (n, len(neut))).T
            return data[:, mesh.cell_ids].copy() if n == ncv else data.copy()

        _set_kinetic_neutrals(
            sim,
            neut,
            neutral_field('dab2'),
            neutral_field('tab2'),
            neutral_field('pfluxa'),
            neutral_field('rfluxa'),
            neutral_field('tfluxa'),
            eirene_toroidal_flux,
        )
        warnings.warn('WG balance: neutral species assumed in B2 order.', RuntimeWarning)
    power, method = balance_power(variables, sim, zn, charges, balance_radiation)
    sim.balance_metadata['radiation_source'] = method
    if power is not None:
        sim.total_radiation = power
    _check_species_speeds(sim)
    return sim
