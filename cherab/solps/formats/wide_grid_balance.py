"""Wide Grid balance diagnostics. See B2.5 b2mod_balance.F and b2tfnb.F."""
import warnings

import numpy as np

from ._common import ionisation_power


def particle_flux(variables, shape, policy):
    r"""Select a native particle flux or a labelled component estimate.

    For the B2.5 WG writer, the candidate diagnostic sum is

    .. math::

        F_* = F_{pll}+F_{pinch}+F_{ch}+F_{nanom}+F_{panom}+F_{drift},
        \quad F_{drift}=F_{ecrb}+F_{dia}.

    Count the drift once. The separately stored pschused correction belongs
    to the modified flux, and nonlinear limiting or rescaling may prevent
    closure. Prefer fna_tot. Without a total, auto only attempts a complete
    drift-free sum. 'components' explicitly requests the estimate when no
    total is available, even for drift cases. 'total' disables estimation.
    The relative residual is the L2 norm over species, directions and faces
    divided by the total's norm, when the latter is nonzero.
    """
    if policy not in ('auto', 'total', 'components'):
        raise ValueError("balance_flux must be 'auto', 'total' or 'components'.")

    def get(k):
        x = variables[k]
        dims = tuple(d.lower() for d in x.dimensions)
        if (x.shape != shape or dims[0] != 'ns' or dims[-1] != 'nfc'
                or not np.isfinite(x.data).all()):
            raise ValueError('Invalid {}. Expected finite (ns,2,nFc) flux.'.format(k))
        return x.data.astype(float, copy=False)

    source = next((k for k in ('fna_tot', 'fna') if k in variables), None)
    total = None if source is None else get(source)
    info = {'flux_source': source, 'component_relative_l2': None}
    terms = ('fna_pll', 'fna_pinch', 'fna_ch', 'fna_nanom', 'fna_panom')
    drift = ('fna_drift',) if 'fna_drift' in variables else ('fna_ecrb', 'fna_dia')
    if policy == 'total' or not all(k in variables for k in terms + drift):
        if total is None and policy == 'components':
            raise ValueError('Incomplete WG particle flux components.')
        return total, info

    drift_sum = sum(get(k) for k in drift)
    estimate = sum((get(k) for k in terms), start=drift_sum)
    info['component_terms'] = terms + drift
    if total is not None:
        norm = np.linalg.norm(total.ravel())
        if norm:
            info['component_relative_l2'] = float(np.linalg.norm((total-estimate).ravel()) / norm)
        return total, info
    active = any(np.any(get(k)) for k in ('fna_drift', 'fna_ecrb', 'fna_dia', 'fna_pschused')
                 if k in variables)
    if active and policy == 'auto':
        warnings.warn("No total face flux. Drift diagnostics may not close. "
                      "Use balance_flux='components' only for an estimate.", RuntimeWarning)
        return None, info
    warnings.warn('Using a component estimate of particle flux without a native total.', RuntimeWarning)
    info['flux_source'] = 'component_estimate'
    return estimate, info


def balance_power(variables, sim, zn, charges, policy):
    r"""Return (radiated power density in W/m³, method) for native cells.

    Standalone separated B2 sinks give
    :math:`P=-\sum_s(Q_{line,s}+Q_{brm,s})/V`.
    With explicit EIRENE radiative sinks their sum is also subtracted.
    The opt-in rectangular hydrogenic accounting convention instead uses
    :math:`P=(-\sum_s Q_{she,s}-\sum_j Q_{eael,j}
    -E_{Ry}\sum_{j,H^+}S_{papl,j,H^+})/V` for a coupled file, where j
    indexes strata. For standalone legacy accounting the last two terms
    are replaced by :math:`-E_{Ry}\sum_{s=H^+} S_{ion,s}`. This is a compatibility
    estimate, not a direct photon tally. Never silently substitute cooling
    for radiation. Non-hydrogenic potential corrections are not inferred.
    """
    if policy not in ('auto', 'legacy', 'off'):
        raise ValueError("balance_radiation must be 'auto', 'legacy' or 'off'.")
    if policy == 'off':
        return None, 'off'
    mesh = sim.mesh
    coupled = ('dab2' in variables or 'eirene_mc_eael_she_bal' in variables or
               ('b2mndr_eirene' in variables and np.any(variables['b2mndr_eirene'].data)))

    def cells(k, dims):
        if k not in variables:
            raise ValueError('Missing radiation input: ' + k)
        var = variables[k]
        data = var.data
        if (tuple(x.lower() for x in var.dimensions) != dims or data.shape[-1] != mesh.ncv
                or not np.isfinite(data).all()):
            raise ValueError('Invalid radiation axes or values: ' + k)
        return data[..., mesh.cell_ids]

    if policy == 'legacy':
        if np.any((zn != 1) & (charges != 0)):
            raise ValueError('Legacy potential correction requires hydrogenic ions.')
        power = -cells('b2stel_she_bal', ('ns', 'ncv')).sum(0)
        if coupled:
            power -= cells('eirene_mc_eael_she_bal', ('nstra', 'ncv')).sum(0)
            papl = cells('eirene_mc_papl_sna_bal', ('nstra', 'ns', 'ncv'))
            source = papl.sum(0)
        else:
            source = cells('b2stel_sna_ion_bal', ('ns', 'ncv'))
        power -= ionisation_power(source, zn, charges)
        warnings.warn('Using legacy hydrogenic energy accounting as a radiation estimate.', RuntimeWarning)
        return power/mesh.vol, 'legacy_hydrogenic'

    keys = ('b2stel_rqrad_bal', 'b2stel_rqbrm_bal')
    if not all(k in variables for k in keys):
        if coupled or any(k in variables for k in (*keys, 'b2stel_she_bal')):
            warnings.warn('Missing separated B2 radiation. total_radiation is unset.', RuntimeWarning)
        return None, 'unavailable'
    power = -sum(cells(k, ('ns', 'ncv')).sum(0) for k in keys)
    if not coupled:
        return power/mesh.vol, 'separated_b2'
    # The standard WG balance writer does not include the three fort.44
    # radiation tallies. Accept an enriched file with explicit cell sinks.
    for key, dim in [('eneutrad', 'natm'), ('emolrad', 'nmol'), ('eionrad', 'nion')]:
        if key not in variables:
            if dim != 'natm' and not any(dim in v.dimensions for v in variables.values()):
                continue
            warnings.warn('Missing coupled radiation tallies. total_radiation is unset. '
                          "Use balance_radiation='legacy' only for hydrogenic accounting.", RuntimeWarning)
            return None, 'unavailable'
        x = variables[key]
        if (x.data.ndim != 2 or x.dimensions[0].lower() != dim
                or x.dimensions[-1].lower() not in ('eirncv', 'ncv', 'nci')
                or x.shape[1] not in (mesh.nci, mesh.ncv) or not np.isfinite(x.data).all()):
            raise ValueError('Invalid EIRENE radiation tally: ' + key)
        power -= x.data[:, mesh.cell_ids].sum(0)
    return power/mesh.vol, 'separated_b2_and_eirene'
