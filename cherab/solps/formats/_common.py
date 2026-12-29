"""Loading steps shared by the Wide Grid loaders of raw files and balance.nc (EUPL-1.1)."""

import os

import numpy as np
from cherab.core.atomic.elements import deuterium, hydrogen, lookup_isotope, tritium
from cherab.openadas import OpenADAS
from scipy.constants import elementary_charge, value

from ..solps_plasma import (
    SOLPSSimulation,
    effective_halpha_photon_energy,
    eirene_flux_to_velocity,
    prefer_element,
)


def geometry_path(run):
    """Prefer a local mesh, then try the sibling baserun."""
    local = os.path.join(run, 'b2fgmtry')
    base = os.path.join(run, '..', 'baserun', 'b2fgmtry')
    return base if not os.path.isfile(local) and os.path.isfile(base) else local


def check_structured_options(mode, drifts, perpendicular, fort31):
    if mode != 'transport' or any(x is not None for x in (drifts, perpendicular, fort31)):
        raise ValueError('Alternate ion velocity options require a Wide Grid.')


def raw_species(zn, am):
    return [prefer_element(lookup_isotope(int(z), number=int(round(float(m))))) for z, m in zip(zn, am)]


def balance_species(names, am):
    species = []
    for name, mass in zip(names, am):
        symbol = ''.join(b.decode('utf-8').strip(' 0123456789+-\\x00') for b in name)
        if symbol in ('D', 'T'):
            species.append(lookup_isotope(symbol))
        else:
            species.append(prefer_element(lookup_isotope(symbol, number=int(round(mass)))))
    return species


def create_simulation(mesh, species, charges, *, ne, te, ti, na):
    """Apply the development loader's species ordering and J-to-eV conversion."""
    if len(species) != len(charges):
        raise ValueError('Species and charge counts differ.')
    sim = SOLPSSimulation(mesh, [(sp.name, int(z)) for sp, z in zip(species, charges)])
    sim.electron_temperature = te / elementary_charge
    sim.electron_density = ne
    sim.ion_temperature = ti / elementary_charge
    sim.species_density = na
    return sim, [i for i, z in enumerate(charges) if z == 0]


def set_neutral_velocity(sim, indices, poloidal, radial, parallel=None, *, toroidal=None):
    """Replace neutral rows and refresh both coordinate representations."""
    velocities = sim.velocities_cylindrical
    if velocities is None:
        velocities = np.zeros((len(sim.species_list), 3, *sim.mesh.grid_shape))
    else:
        velocities = velocities.copy()
    velocities[indices] = eirene_flux_to_velocity(sim, poloidal, radial, parallel, toroidal_flux=toroidal)
    sim.velocities_cylindrical = velocities


def set_halpha(sim, species, neutral, eirene, atomic_data):
    """Convert EIRENE emissivity with the density-weighted H-isotope photon energy."""
    isotopes = {species[i]: i for i in neutral if species[i] in (hydrogen, deuterium, tritium)}
    if not isotopes or (eirene.emism is None and eirene.emist is None):
        return
    energy = effective_halpha_photon_energy(sim.species_density, isotopes, atomic_data or OpenADAS())
    for data, name in ((eirene.emism, 'halpha_mol_radiation'), (eirene.emist, 'halpha_total_radiation')):
        if data is not None:
            setattr(sim, name, energy * data[0])


def ionisation_power(source, zn, charges):
    r"""Hydrogenic potential energy in W/cell from signed particle sources.

    .. math::

        P_{ion}=E_{Ry} \sum_{s:Z_s=1,q_s=1} S_s.

    The caller sums over strata first. Summing over every charge state
    would cancel the ion source against the neutral sink. This estimates
    a potential energy term only, not the full atomic energy balance.
    """
    ions = (np.asarray(zn) == 1) & (np.asarray(charges) == 1)
    return elementary_charge * value('Rydberg constant times hc in eV') * source[ions].sum(0)
