"""Wide Grid transport-velocity reconstruction (EUPL-1.1).

Reference: B2.5 feature/wg-release, utility/intface.F, intcell.F,
intflux.F and preprocessing/b2agmt.F; sources/eirene_f30f31.F gives
the native poloidal/radial basis (including the toroidal-field sign).
"""
import numpy as np
import warnings
from .b2.wide_grid import array
from .wide_grid_mesh import _poloidal_basis


FACE_FIELDS = {'fccv', 'fcs', 'fcqalf', 'intcellp', 'intcellr'}


class WideGridFaceGeometry:
    r"""Native B2.5 face mapping and interpolation, retaining guard cells.

    For face :math:`f`, the two signed projected areas (in m²) are

    .. math::

        A_{f,i} = S_f Q_{\alpha,f,i}, \qquad i \in \{p,r\},

    where :math:`S_f` is fcS and :math:`Q_{\alpha,f,i}` is fcQalf.
    The signs are retained, including the native toroidal-field convention.
    The cell-face incidence weights are intcellP and intcellR, addressed by
    cvFcP/cvFc; a cell may have more or fewer than four faces. The face-density
    weights use fcVol when saved, otherwise the selected B2.5 density style.

    See :meth:`face_density` and :meth:`reconstruct` for the interpolation
    equations. Native references: B2.5 utility/intface.F, utility/intflux.F,
    utility/intcell.F, modules/b2us_geo.F and preprocessing/b2agmt.F
    (feature/wg-release, commit 6f20075a381ce9730a2ed94b17339a5eeda4123f).
    """
    def __init__(self, mesh, geo, density_style=0):
        self.ncv, self.nci, self.nfc = mesh.ncv, mesh.nci, mesh.nfc
        self.cell_ids = mesh.cell_ids.copy()
        self.face_cells = array(geo, 'fccv', (self.nfc, 2)).astype(np.int64) - 1
        if np.any((self.face_cells < 0) | (self.face_cells >= self.ncv)):
            raise ValueError('Invalid WG face-to-cell mapping.')
        area = array(geo, 'fcs', (self.nfc,))
        if np.any(area <= 0):
            raise ValueError('Wide Grid face areas must be positive.')
        self.projected_area = area[:, None] * array(geo, 'fcqalf', (self.nfc, 2))
        # intcell weights are stored per cell-face incidence, not per unique face.
        ptr = array(geo, 'cvfcp', (self.ncv, 2))[self.cell_ids].astype(np.int64)
        entries = array(geo, 'cvfc')
        self.incidence_cells = np.repeat(np.arange(self.nci), ptr[:, 1])
        incidence = np.concatenate([np.arange(start - 1, start - 1 + count)
                                    for start, count in ptr])
        if np.any((incidence < 0) | (incidence >= len(entries))):
            raise ValueError('Invalid WG cell-to-face mapping.')
        self.incidence_faces = entries[incidence].astype(np.int64) - 1
        if np.any((self.incidence_faces < 0) | (self.incidence_faces >= self.nfc)):
            raise ValueError('Invalid WG cell-to-face mapping.')
        if not np.all(np.any(self.face_cells[self.incidence_faces] ==
                             self.cell_ids[self.incidence_cells, None], axis=1)):
            raise ValueError('Inconsistent WG face-to-cell and cell-to-face connectivity.')
        self.weights = np.stack([array(geo, k, (len(entries),))[incidence]
                                 for k in ('intcellp', 'intcellr')])
        if np.any(self.weights < 0):
            raise ValueError('Negative WG face-to-cell interpolation weights.')
        self.weight_sum = np.stack([np.bincount(self.incidence_cells, weights=w,
                                              minlength=self.nci) for w in self.weights])
        if np.any(self.weight_sum == 0):
            warnings.warn('Wide Grid: cells have zero interpolation weight in one direction; '
                          'the corresponding velocity component is set to zero.', RuntimeWarning)
        self.density_style = density_style
        if density_style not in (0, 1):
            raise ValueError('b2mndr_fcVol_style must be 0 (inverse volume) or 1 (arithmetic mean).')
        if 'fcvol' in geo:
            volumes = array(geo, 'fcvol', (self.nfc, 2))
        elif density_style == 0:
            # init_geometry in b2us_geo.F: half of each adjacent cell volume.
            volumes = 0.5 * array(geo, 'cvvol', (self.ncv,))[self.face_cells]
        else:
            volumes = np.ones((self.nfc, 2))
        if np.any(volumes < 0) or np.any(volumes.sum(1) <= 0):
            raise ValueError('Invalid WG face-density interpolation volumes.')
        # intface: weights of the opposite cell, normalized by the sum.
        self.face_density_weights = volumes[:, ::-1] / volumes.sum(1)[:, None]

    def face_density(self, density):
        r"""Interpolate cell-centred densities to each face using B2.5 intface.

        For species :math:`s` and face :math:`f` between cells
        :math:`c_1,c_2`, the density is

        .. math::

            n_{s,f} = \frac{V_{f,1} n_{s,c_2} + V_{f,2} n_{s,c_1}}
                           {V_{f,1} + V_{f,2}}.

        Note the opposite-cell volume weighting. The adjacent cell can be a guard
        cell. If fcVol is absent, density_style=0 uses
        :math:`V_{f,j}=V_{c_j}/2` (cvVol), while density_style=1 uses equal
        weights and thus the arithmetic mean of the two densities. Saved fcVol
        takes precedence over either inferred choice.

        :param ndarray density: Finite nonnegative number densities (m⁻³),
            shape (ns, ncv), including guard cells.
        :return ndarray: Face densities (m⁻³), shape (ns, nfc).

        Native references: B2.5 utility/intface.F and modules/b2us_geo.F.
        """
        density = np.asarray(density, dtype=float)
        if density.ndim != 2 or density.shape[1] != self.ncv:
            raise ValueError('Density must have shape (ns, ncv), including guard cells.')
        if not np.isfinite(density).all() or np.any(density < 0):
            raise ValueError('Density must be finite and nonnegative.')
        return (density[:, self.face_cells] * self.face_density_weights).sum(axis=-1)

    def reconstruct(self, density, poloidal_flux, radial_flux):
        r"""Return cell-centred poloidal and radial transport velocities (m/s).

        Reproduce the velocity steps of B2.5 intflux: interpolate density with
        :meth:`face_density`, divide signed face fluxes by signed projected areas,
        then interpolate to active cell centres:

        .. math::

            A_{f,i} &= S_f Q_{\alpha,f,i}, \\
            u_{s,f,i} &= \frac{\Gamma_{s,f,i}}{n_{s,f} A_{f,i}}, \\
            u_{s,c,i} &=
                \frac{\sum_{f\in\partial c} w_{cf,i} u_{s,f,i}}
                     {\sum_{f\in\partial c} w_{cf,i}},
            \qquad i\in\{p,r\}.

        Here :math:`S_f` (fcS) is the face area in m²,
        :math:`Q_{\alpha,f,i}` (fcQalf) is its signed projection onto the
        native direction, :math:`\Gamma_{s,f,i}` is fna in particles/s,
        and :math:`n_{s,f}` is in m⁻³. The nonnegative weights
        :math:`w_{cf,i}` are intcellP/R, specific to each cell-face incidence.
        Their normalization is evaluated separately for each cell and direction.

        If the density or projected area is exactly zero, the corresponding
        face velocity is zero. A zero total interpolation weight gives zero cell
        velocity and a warning when the geometry is initialized. A nonzero but
        nearly vanishing projected area can amplify numerical noise.

        :param ndarray density: Cell densities (m⁻³), shape (ns, ncv),
            including guards.
        :param ndarray poloidal_flux: Native poloidal face flux (particles/s),
            shape (ns, nfc).
        :param ndarray radial_flux: Native radial face flux (particles/s),
            shape (ns, nfc).
        :return ndarray: Velocities (m/s), shape (ns, 2, nci); component
            order is poloidal, radial; guards are excluded.

        Native references: B2.5 utility/intflux.F and utility/intcell.F.
        The reconstructed velocity is transport-effective, not necessarily the
        local Maxwellian bulk velocity if fna includes diffusive or numerical
        transport, or other non-advective terms.
        """
        naf = self.face_density(density)
        flux = np.stack([poloidal_flux, radial_flux], axis=1).astype(float)
        if flux.shape != (naf.shape[0], 2, self.nfc) or not np.isfinite(flux).all():
            raise ValueError('Face flux must have shape (ns,nfc) for each component and be finite.')
        denom = naf[:, None, :] * self.projected_area.T[None, :, :]
        vf = np.divide(flux, denom, out=np.zeros_like(flux), where=denom != 0)
        if not np.isfinite(vf).all():
            raise ValueError('Non-finite WG face velocity.')
        return self.interpolate(vf)

    def interpolate(self, vf):
        r"""Average native face speeds in m/s, shape (ns, 2, nfc).

        .. math::

            v_{c,i}=\frac{\sum_{f\in\partial c}w_{cf,i}v_{f,i}}
                           {\sum_{f\in\partial c}w_{cf,i}},\quad i=p,r.

        Drift fields are already speeds. Only transport fluxes require
        the density and projected area division in :meth:`reconstruct`.
        """
        vf = np.asarray(vf, dtype=float)
        if vf.ndim != 3 or vf.shape[1:] != (2, self.nfc) or not np.isfinite(vf).all():
            raise ValueError('Expected finite face speeds (ns, 2, nfc).')
        vc = np.zeros((vf.shape[0], 2, self.nci))
        for j in range(2):
            for k in range(vf.shape[0]):
                weighted = np.bincount(self.incidence_cells,
                                       weights=vf[k, j, self.incidence_faces]*self.weights[j],
                                       minlength=self.nci)
                np.divide(weighted, self.weight_sum[j], out=vc[k, j], where=self.weight_sum[j] != 0)
        return vc


def cylindrical_velocity(b, poloidal, radial, *, parallel=None, toroidal=None):
    r"""Transform B2.5 flow components to Cherab (R, phi, Z).

    The native SOLPS Cartesian field components map to Cherab as

    .. math::

        B_R=B_{X,\mathrm{SOLPS}},\qquad
        B_\phi=-B_{Z,\mathrm{SOLPS}},\qquad
        B_Z=B_{Y,\mathrm{SOLPS}}.

    In the R-Z plane define the poloidal and radial unit vectors by

    .. math::

        B_p &= \sqrt{B_R^2+B_Z^2},\\
        \mathbf p &= (B_R,B_Z)/B_p,\\
        s_B &= \operatorname{sgn}(B_{\mathrm{tor,SOLPS}})
             = -\operatorname{sgn}(B_\phi),\\
        \mathbf r &= s_B(-p_Z,p_R).

    The implementation takes :math:`s_B=+1` at zero toroidal field.
    The native radial basis is tied to the toroidal field sign, not
    necessarily the outward radial direction of the flux surfaces. Thus

    .. math::

        (v_R,v_Z) = u_p\mathbf p + u_r\mathbf r.

    If parallel is supplied, it is the projection onto the full magnetic
    field, :math:`u_\parallel=\mathbf v\cdot\mathbf B/|\mathbf B|`, so

    .. math::

        v_\phi =
          \frac{u_\parallel|\mathbf B|-v_R B_R-v_Z B_Z}{B_\phi}.

    This is the same parallel constraint as in the legacy Cherab helper.
    If parallel is absent, the supplied toroidal velocity is already in
    Cherab coordinates; if both are absent, :math:`v_\phi=0`.
    When :math:`B_p=0`, R/Z flow is set to zero (with a warning for
    nonzero inputs). With a parallel constraint, if
    :math:`|\mathbf B|=0` or :math:`|B_\phi|\leq 10^{-12}|\mathbf B|`,
    the indeterminate toroidal component is set to zero with a warning.

    :param ndarray b: Cylindrical magnetic field (T), shape (3, nci).
    :param ndarray poloidal: Native poloidal velocity (m/s), shape (ns, nci).
    :param ndarray radial: Native radial velocity (m/s), shape (ns, nci).
    :param ndarray parallel: Optional field-parallel velocity (m/s),
        shape (ns, nci); takes precedence over toroidal.
    :param ndarray toroidal: Optional Cherab +phi velocity (m/s),
        shape (ns, nci).
    :return ndarray: Cylindrical velocities (m/s), shape (ns, 3, nci).

    Native basis references: B2.5 preprocessing/b2agmt.F and
    sources/eirene_f30f31.F.
    """
    b = np.asarray(b, dtype=float)
    poloidal, radial = np.asarray(poloidal, dtype=float), np.asarray(radial, dtype=float)
    if poloidal.ndim != 2 or radial.shape != poloidal.shape or b.shape != (3, poloidal.shape[1]):
        raise ValueError('Incompatible WG velocity or magnetic field dimensions.')
    if not all(np.isfinite(x).all() for x in (b, poloidal, radial)):
        raise ValueError('Non-finite WG velocity or magnetic field.')
    bp = np.hypot(b[0], b[2])
    p, r = _poloidal_basis(b[[0, 2]], -b[1], bp)
    if np.any((bp == 0) & np.any((poloidal != 0) | (radial != 0), axis=0)):
        warnings.warn('WG poloidal basis undefined at Bp=0; R/Z flow set to zero there.', RuntimeWarning)
    vc = np.zeros((poloidal.shape[0], 3, poloidal.shape[1]))
    vc[:, [0, 2]] = poloidal[:, None, :]*p + radial[:, None, :]*r
    if parallel is not None:
        parallel = np.asarray(parallel, dtype=float)
        if parallel.shape != poloidal.shape or not np.isfinite(parallel).all():
            raise ValueError('Invalid cell-centred parallel velocity.')
        mag = np.linalg.norm(b, axis=0)
        valid = (mag > 0) & (np.abs(b[1]) > 1e-12*mag)
        vc[:, 1] = np.divide(parallel*mag - vc[:, 0]*b[0] - vc[:, 2]*b[2],
                             b[1], out=np.zeros_like(parallel), where=valid)
        if not np.all(valid):
            # The toroidal component is not identifiable if Bphi is zero.
            warnings.warn('WG Bphi=0/near-zero: parallel constraint cannot determine toroidal velocity; '
                          'toroidal component set to zero in those cells.', RuntimeWarning)
    elif toroidal is not None:
        toroidal = np.asarray(toroidal, dtype=float)
        if toroidal.shape != poloidal.shape or not np.isfinite(toroidal).all():
            raise ValueError('Invalid WG toroidal velocity.')
        vc[:, 1] = toroidal
    return vc


def b2_wide_grid_velocity(sim, poloidal_flux, radial_flux, parallel_velocity, density_with_guards):
    r"""Adapt the existing Cherab B2 velocity interface to Wide Grid.

    The native face density, flux and cell incidence weights give
    :math:`u_p,u_r` per species and active cell through
    :meth:`WideGridFaceGeometry.reconstruct`; the independently supplied
    B2 parallel velocity ua determines the third component:

    .. math::

        (v_R,v_Z) &= u_p\mathbf p+u_r\mathbf r,\\
        v_\phi &= \frac{u_\parallel|\mathbf B|-v_R B_R-v_Z B_Z}{B_\phi}.

    See :func:`cylindrical_velocity` for the signed magnetic basis and
    degenerate-field handling. This requires actual face geometry and
    guard-cell densities; the loader handles the parallel-only fallback
    when native face metadata or fluxes are missing. fna gives an effective
    transport velocity and is not necessarily a pure Doppler bulk velocity.

    :param SOLPSSimulation sim: Simulation with native face geometry and field.
    :param ndarray poloidal_flux: Integrated poloidal flux (particles/s),
        shape (ns, nfc).
    :param ndarray radial_flux: Integrated radial flux (particles/s),
        shape (ns, nfc).
    :param ndarray parallel_velocity: ua (m/s), shape (ns, nci).
    :param ndarray density_with_guards: B2 species densities (m⁻³),
        shape (ns, ncv), including guards.
    :return ndarray: Cylindrical velocities (m/s), shape (ns, 3, nci).
    """
    geometry = getattr(sim.mesh, 'face_geometry', None)
    if geometry is None:
        raise ValueError('WG face interpolation metadata is required.')
    if sim.b_field_cylindrical is None:
        raise ValueError('WG magnetic field is required.')
    if density_with_guards is None:
        raise ValueError('WG face reconstruction requires density_with_guards (ns,ncv).')
    components = geometry.reconstruct(density_with_guards, poloidal_flux, radial_flux)
    return cylindrical_velocity(sim.b_field_cylindrical, components[:, 0], components[:, 1],
                                parallel=parallel_velocity)


def eirene_wide_grid_velocity(sim, poloidal_flux, radial_flux, parallel_velocity=None,
                              toroidal_flux=None):
    r"""Reconstruct kinetic neutral velocities from cell-centred flux moments.

    Native EIRENE pfluxa and rfluxa are already number-flux densities
    (m⁻² s⁻¹), unlike B2 integrated face fluxes. For atomic species
    :math:`a` with kinetic density :math:`n_a` (m⁻³),

    .. math::

        u_{a,p} &= \frac{\Gamma_{a,p}}{n_a},\\
        u_{a,r} &= \frac{\Gamma_{a,r}}{n_a},\\
        (v_{a,R},v_{a,Z}) &= u_{a,p}\mathbf p+u_{a,r}\mathbf r,\\
        v_{a,\phi} &= -s_B\frac{\Gamma_{a,t}}{n_a},

    where :math:`s_B` is the native toroidal-field sign and
    :math:`\mathbf p,\mathbf r` are defined in
    :func:`cylindrical_velocity`. The last equation applies when the native
    signed toroidal moment tfluxa is supplied; its basis is not Cherab +phi.
    The moment/density quotient is zero when density is nonpositive.

    Standard fort.44 generally lacks tfluxa. An explicitly supplied
    neutral parallel velocity can instead constrain :math:`v_{a,\phi}`,
    using the parallel-projection equation of :func:`cylindrical_velocity`.
    Do not supply both. If neither is provided, set the toroidal component
    to zero as a missing-data approximation; never substitute B2
    fluid-neutral ua automatically.

    :param SOLPSSimulation sim: Simulation containing kinetic atom densities
        and the cylindrical magnetic field.
    :param ndarray poloidal_flux: pfluxa (m⁻² s⁻¹), shape (num_atoms, nci).
    :param ndarray radial_flux: rfluxa (m⁻² s⁻¹), shape (num_atoms, nci).
    :param ndarray parallel_velocity: Optional neutral parallel velocity
        (m/s), shape (num_atoms, nci).
    :param ndarray toroidal_flux: Optional native tfluxa (m⁻² s⁻¹),
        shape (num_atoms, nci).
    :return ndarray: Cylindrical velocities (m/s), shape (num_atoms, 3, nci).

    Native references: EIRENE src/interfaces/couple_SOLPS_WG/
    eirmod_wneutrals.F and eirmod_extrab25.F90 (SOLPS_master, commit
    97ceb4b329f1816b0b73ec44e57284c9707a5eb8); B2.5
    sources/eirene_f30f31.F and sources/b2stbr.F.
    """
    if sim.b_field_cylindrical is None:
        raise ValueError('WG magnetic field is required.')
    density = sim.species_density[[k for k, sp in enumerate(sim.species_list) if sp[1] == 0]]
    def velocity(flux):
        flux = np.asarray(flux, dtype=float)
        if flux.shape != density.shape or not np.isfinite(flux).all():
            raise ValueError('Invalid EIRENE cell-centred particle flux.')
        return np.divide(flux, density, out=np.zeros_like(density), where=density > 0)
    toroidal = None
    if toroidal_flux is not None:
        if parallel_velocity is not None:
            raise ValueError('Specify either neutral parallel velocity or toroidal flux, not both.')
        toroidal = velocity(toroidal_flux) * np.where(sim.b_field_cylindrical[1] > 0, 1., -1.)
    return cylindrical_velocity(sim.b_field_cylindrical, velocity(poloidal_flux),
                                velocity(radial_flux), parallel=parallel_velocity, toroidal=toroidal)


def bulk_ion_velocity(sim, parallel, fields, ions, drifts, extra=None):
    r"""Model the local ion flow in Cherab (R, phi, Z), in m/s.

    Write :math:`p=B_p/B, t=B_\phi/B` with **signed Cherab** t.
    Let :math:`D_p,D_r` be the intcellP/R averages of the selected
    native face speeds (vaecrb for ExB, wadia for full diamagnetic).
    Orthogonality fixes the toroidal drift. Before adding any supplied
    perpendicular vector, the model is

    .. math::

        u_p &= u_\parallel p + D_p,\quad u_r=D_r,\\
        v_\phi &= u_\parallel t-D_p p/t,\\
        \mathbf v &= u_\parallel\hat{\mathbf b}
          +D_p\hat{\mathbf p}+D_r\hat{\mathbf r}
          -D_p(p/t)\hat{\boldsymbol\phi}+\mathbf v_{\perp,\mathrm{extra}}.

    The radial component uses drift speeds only. No diffusive particle
    flux is included. This is a model for sensitivity studies, not a
    measurement of an emitting population. Extra velocities must have
    shape (nion, 3, nci) in B2 charged-species order, in m/s.
    """
    b = sim.b_field_cylindrical
    mag = np.linalg.norm(b, axis=0)
    if np.any(mag == 0):
        raise ValueError('Bulk velocity requires a nonzero magnetic field.')
    unit = b / mag
    velocity = parallel[ions, None, :] * unit
    if drifts:
        geometry = sim.mesh.face_geometry
        if geometry is None or np.any(geometry.weight_sum == 0):
            raise ValueError('Bulk drifts require complete face geometry and nonzero intcellP/R weights.')
        drift = np.zeros((len(ions), 2, geometry.nci))
        for key in drifts:
            face = array(fields, key, (geometry.nfc, 2, len(parallel))).T
            drift += geometry.interpolate(face[ions])
        dp, dr = drift[:, 0], drift[:, 1]
        bp = np.hypot(unit[0], unit[2])
        if np.any((bp == 0) & np.any((dp != 0) | (dr != 0), axis=0)):
            raise ValueError('Nonzero bulk drifts have no poloidal basis at Bp=0.')
        valid = np.abs(unit[1]) > 1e-12
        if np.any(~valid & np.any((dp != 0) | (dr != 0), axis=0)):
            raise ValueError('Bulk drift reconstruction requires nonzero toroidal field.')
        dphi = np.divide(-dp * bp, unit[1], out=np.zeros_like(dp), where=valid)
        velocity += cylindrical_velocity(b, dp, dr, toroidal=dphi)
    if extra is not None:
        extra = np.asarray(extra, dtype=float)
        if extra.shape != velocity.shape or not np.isfinite(extra).all():
            raise ValueError('Expected finite bulk_perpendicular_velocity (nion, 3, nci).')
        if np.any(abs((extra*unit).sum(1)) > 1e-9 * np.maximum(1., np.linalg.norm(extra, axis=1))):
            raise ValueError('Extra bulk velocity must be perpendicular to B.')
        velocity += extra
    if not np.isfinite(velocity).all():
        raise ValueError('Non-finite ion bulk velocity.')
    return velocity
