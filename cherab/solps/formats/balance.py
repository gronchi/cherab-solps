
# Copyright 2016-2018 Euratom
# Copyright 2016-2018 United Kingdom Atomic Energy Authority
# Copyright 2016-2018 Centro de Investigaciones Energéticas, Medioambientales y Tecnológicas
#
# Licensed under the EUPL, Version 1.1 or – as soon they will be approved by the
# European Commission - subsequent versions of the EUPL (the "Licence");
# You may not use this work except in compliance with the Licence.
# You may obtain a copy of the Licence at:
#
# https://joinup.ec.europa.eu/software/page/eupl5
#
# Unless required by applicable law or agreed to in writing, software distributed
# under the Licence is distributed on an "AS IS" basis, WITHOUT WARRANTIES OR
# CONDITIONS OF ANY KIND, either express or implied.
#
# See the Licence for the specific language governing permissions and limitations
# under the Licence.

import warnings

import numpy as np
from scipy.io import netcdf_file
from scipy import constants

from cherab.core.atomic.elements import lookup_isotope

from cherab.solps.mesh_geometry import SOLPSMesh
from cherab.solps.solps_plasma import SOLPSSimulation, prefer_element, eirene_flux_to_velocity, b2_flux_to_velocity, split_b2_flux

from . import _common
from .wide_grid import load_wide_grid_from_balance


def load_solps_from_balance(balance_filename, *, mesh_file_path=None, wide_grid_face_density=None,
                            eirene_toroidal_flux=None,
                            velocity_mode='transport', bulk_drifts=None,
                            bulk_perpendicular_velocity=None, eirene_fort31_file_path=None,
                            balance_flux='auto', balance_radiation='auto'):
    """
    Load a SOLPS simulation from SOLPS balance.nc output files.

    The total radiation of B2 stand-alone simulations is obtained from the separate radiation terms
    if they are available. Otherwise, and always for the part calculated by EIRENE, it is estimated from
    the electron energy losses and the ionisation sources. The estimate is supported for hydrogen isotopes
    only and can differ considerably from the actual radiated power. The attribute `total_radiation`
    is not set if the estimate is not possible. This paragraph applies to rectangular grids,
    see balance_radiation for Wide Grids.

    Rectangular grids and Wide Grids are recognised automatically.

    :param str balance_filename: String path to balance.nc file.
    :param str mesh_file_path: Wide Grid only. String path to the matching mesh description file (b2fgmtry),
        which provides the interpolation weights that are not saved in balance.nc.
        By default, it is searched for next to balance.nc and in ../baserun.
    :param int wide_grid_face_density: Wide Grid only. See `load_solps_from_raw_output()`.
    :param ndarray eirene_toroidal_flux: Wide Grid only. See `load_solps_from_raw_output()`.
    :param str balance_flux: Wide Grid only. Prefer fna_tot or fna. 'auto' permits
        complete drift-free estimates, 'total' disables estimates and
        'components' also permits drift estimates when totals are absent.
    :param str balance_radiation: Wide Grid only. 'auto' uses separate sinks.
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
    """

    el_charge = constants.elementary_charge

    # Open the file
    with netcdf_file(balance_filename, 'r', mmap=False) as fhandle:

        if 'cvvxp' in {k.lower() for k in fhandle.variables} and 'nci' in {k.lower() for k in fhandle.dimensions}:
            return load_wide_grid_from_balance(fhandle, mesh_file_path, wide_grid_face_density,
                                               eirene_toroidal_flux,
                                               velocity_mode=velocity_mode, bulk_drifts=bulk_drifts,
                                               bulk_perpendicular_velocity=bulk_perpendicular_velocity,
                                               eirene_fort31_file_path=eirene_fort31_file_path,
                                               balance_flux=balance_flux, balance_radiation=balance_radiation)
        if balance_flux != 'auto' or balance_radiation != 'auto':
            raise ValueError('Alternate balance options require a Wide Grid.')
        _common.check_structured_options(velocity_mode, bulk_drifts, bulk_perpendicular_velocity,
                                         eirene_fort31_file_path)

        # Load SOLPS mesh geometry
        mesh = load_mesh_from_netcdf(fhandle)

        # Load each plasma species in simulation

        species_list = []
        atomic_numbers = []
        neutral_indx = []
        am = np.round(fhandle.variables['am'].data).astype(int)  # Atomic mass number
        charge = fhandle.variables['za'].data.astype(int)   # Ionisation/charge
        species_names = fhandle.variables['species'].data.copy()
        ns = am.size
        for i in range(ns):
            symbol = ''.join([b.decode('utf-8').strip(' 0123456789+-') for b in species_names[i]])  # also strips isotope number
            if symbol not in ('D', 'T'):
                isotope = lookup_isotope(symbol, number=am[i])  # will throw an error for D or T
                species = prefer_element(isotope)  # Prefer Element over Isotope if the mass number is the same
            else:
                species = lookup_isotope(symbol)

            # If we only need to populate species_list, there is probably a faster way to do this...
            species_list.append((species.name, charge[i]))
            atomic_numbers.append(species.atomic_number)
            if charge[i] == 0:
                neutral_indx.append(i)

        sim = SOLPSSimulation(mesh, species_list)
        nx = mesh.nx
        ny = mesh.ny

        ##########################
        # Magnetic field vectors #
        sim.b_field = fhandle.variables['bb'].data.copy()[:3]
        # sim.b_field_cylindrical is created automatically

        # Load electron species
        sim.electron_temperature = fhandle.variables['te'].data.copy() / el_charge
        sim.electron_density = fhandle.variables['ne'].data.copy()

        # Load ion temperature
        sim.ion_temperature = fhandle.variables['ti'].data.copy() / el_charge

        # Load species density
        sim.species_density = fhandle.variables['na'].data.copy()

        # Load parallel velocity
        parallel_velocity = fhandle.variables['ua'].data.copy()

        # Load poloidal and radial particle fluxes for velocity calculation
        if 'fna_tot' in fhandle.variables:
            fna = fhandle.variables['fna_tot'].data.copy()
            # Obtaining velocity from B2 flux
            poloidal_flux, radial_flux = split_b2_flux(fna, ns, ny, nx)
            sim.velocities_cylindrical = b2_flux_to_velocity(sim, poloidal_flux, radial_flux, parallel_velocity)
        else:  # trying to obtain particle flux from components
            # fna_pschused is an alternative form of the diamagnetic flux, not a part of the total flux
            excluded = {'fna_pschused'}
            if 'fna_drift' in fhandle.variables:
                excluded |= {'fna_ecrb', 'fna_dia'}  # fna_drift is the sum of these two
            fna = 0
            for key in fhandle.variables.keys():
                if 'fna_' in key and key not in excluded:
                    fna += fhandle.variables[key].data.copy()
            if np.any(fna != 0):
                # Obtaining velocity from B2 flux
                poloidal_flux, radial_flux = split_b2_flux(fna, ns, ny, nx)
                sim.velocities_cylindrical = b2_flux_to_velocity(sim, poloidal_flux, radial_flux, parallel_velocity)

        # Obtaining additional data from EIRENE and replacing data for neutrals
        if 'dab2' in fhandle.variables:
            sim.species_density[neutral_indx] = fhandle.variables['dab2'].data.copy()[:, :ny, :nx]  # in case of large grid size
            b2_standalone = False
        else:
            b2_standalone = True

        if not b2_standalone:

            # Obtaining neutral atom velocity from EIRENE flux
            # Note that if the output for fluxes was turned off, pfluxa and rfluxa' are all zeros
            if 'pfluxa' in fhandle.variables and 'rfluxa' in fhandle.variables:
                neutral_poloidal_flux = fhandle.variables['pfluxa'].data.copy()[:, :ny, :nx]
                neutral_radial_flux = fhandle.variables['rfluxa'].data.copy()[:, :ny, :nx]

                if np.any(neutral_poloidal_flux) or np.any(neutral_radial_flux):
                    neutral_velocities = eirene_flux_to_velocity(sim, neutral_poloidal_flux, neutral_radial_flux,
                                                                 parallel_velocity[neutral_indx])
                    if sim.velocities_cylindrical is not None:
                        sim.velocities_cylindrical[neutral_indx] = neutral_velocities
                        sim.velocities_cylindrical = sim.velocities_cylindrical  # Updating sim.velocities
                    else:
                        # No 'fna_*' keys in balance.nc and b2 species velocities are not set
                        velocities_cylindrical = np.zeros((len(sim.species_list), 3, ny, nx))
                        velocities_cylindrical[neutral_indx] = neutral_velocities
                        sim.velocities_cylindrical = velocities_cylindrical
                        sim.velocity_reconstruction = {'unavailable_species': [i for i in range(len(sim.species_list))
                                                                               if i not in neutral_indx]}
                        warnings.warn('No particle flux in balance.nc. The velocities of ions are not available.', RuntimeWarning)

            # Obtaining neutral temperatures
            if 'tab2' in fhandle.variables:
                sim.neutral_temperature = fhandle.variables['tab2'].data.copy()[:, :ny, :nx] / el_charge

        # Calculate the total radiated power
        total_rad = _calculate_radiated_power(fhandle.variables, atomic_numbers, charge, b2_standalone)
        if total_rad is not None and np.any(total_rad != 0):
            sim.total_radiation = total_rad / mesh.vol

    return sim


def _calculate_radiated_power(variables, atomic_numbers, charge, b2_standalone):
    """
    Calculates the total radiated power in W per cell. Returns None if it is not available.

    The energy sources in balance.nc are negative for energy losses.
    """
    def total(name):
        return np.sum(variables[name].data, axis=0)

    # Radiated power from B2
    b2_estimate = False
    if {'b2stel_rqrad_bal', 'b2stel_rqbrm_bal'} <= variables.keys():
        # Line radiation and bremsstrahlung
        radiated_power = -total('b2stel_rqrad_bal') - total('b2stel_rqbrm_bal')
    elif {'b2stel_she_bal', 'b2stel_iz_bal', 'b2stel_rc_bal'} <= variables.keys():
        # Electron energy losses without the ionisation and recombination terms
        radiated_power = -total('b2stel_she_bal') + total('b2stel_iz_bal') + total('b2stel_rc_bal')
    elif 'b2stel_she_bal' in variables:
        # All electron energy losses, including the energy spent on ionisation
        radiated_power = -total('b2stel_she_bal')
        b2_estimate = True
    else:
        return None

    if b2_standalone and not b2_estimate:
        return radiated_power

    if b2_standalone:
        required = {'b2stel_sna_ion_bal'}
    else:
        required = {'eirene_mc_eael_she_bal', 'eirene_mc_papl_sna_bal'}

    atomic_numbers = np.asarray(atomic_numbers)
    if np.any((atomic_numbers > 1) & (charge > 0)) or not required <= variables.keys():
        warnings.warn('Unable to estimate the radiated power from balance.nc, total_radiation is not set.', RuntimeWarning)
        return None

    if b2_standalone:
        particle_source = variables['b2stel_sna_ion_bal'].data
    else:
        # Electron energy losses due to interactions with neutrals, summed over strata
        radiated_power = radiated_power - total('eirene_mc_eael_she_bal')
        particle_source = total('eirene_mc_papl_sna_bal')

    # Subtracting the energy spent on ionisation. Only the ions are counted,
    # because the source of ions is balanced by the sink of neutrals.
    ions = (atomic_numbers == 1) & (charge == 1)
    rydberg_energy = constants.value('Rydberg constant times hc in eV') * constants.elementary_charge
    radiated_power = radiated_power - rydberg_energy * np.sum(particle_source[ions], axis=0)
    warnings.warn('The total_radiation is estimated from electron energy losses and may be inaccurate.', RuntimeWarning)

    return radiated_power


def load_mesh_from_netcdf(fhandle):

    # Load SOLPS mesh geometry
    # Re-arrange the array dimensions in the way CHERAB expects...
    r = fhandle.variables['crx'].data.copy()
    z = fhandle.variables['cry'].data.copy()
    vol = fhandle.variables['vol'].data.copy()

    # Loading neighbouring cell indices
    neighbix = np.zeros(r.shape, dtype=int)
    neighbiy = np.zeros(r.shape, dtype=int)

    neighbix[0] = fhandle.variables['leftix'].data.astype(int)  # poloidal prev.
    neighbix[1] = fhandle.variables['bottomix'].data.astype(int)  # radial prev.
    neighbix[2] = fhandle.variables['rightix'].data.astype(int)  # poloidal next
    neighbix[3] = fhandle.variables['topix'].data.astype(int)  # radial next

    neighbiy[0] = fhandle.variables['leftiy'].data.astype(int)
    neighbiy[1] = fhandle.variables['bottomiy'].data.astype(int)
    neighbiy[2] = fhandle.variables['rightiy'].data.astype(int)
    neighbiy[3] = fhandle.variables['topiy'].data.astype(int)

    # In SOLPS cell indexing starts with -1 (guarding cell), but in SOLPSMesh -1 means no neighbour.
    neighbix += 1
    neighbiy += 1
    neighbix[neighbix == r.shape[2]] = -1
    neighbiy[neighbiy == r.shape[1]] = -1

    # Create the SOLPS mesh
    mesh = SOLPSMesh(r, z, vol, neighbix, neighbiy)

    return mesh
