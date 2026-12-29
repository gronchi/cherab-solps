import contextlib
import io
import os
import tempfile
import unittest
import warnings

import numpy as np
from scipy.constants import elementary_charge
from scipy.io import netcdf_file

from cherab.solps import load_solps_from_balance, load_solps_from_raw_output
from cherab.solps.tests.test_mesh import create_test_mesh


RYDBERG_ENERGY = 13.605693123 * elementary_charge  # J
NEIGHBOURS = ('left', 'bottom', 'right', 'top')


def geometry_fields(mesh):
    """Mesh data as stored in SOLPS output, where cell indexing starts with -1."""
    fields = {'crx': mesh.r, 'cry': mesh.z, 'vol': mesh.vol}
    for i, side in enumerate(NEIGHBOURS):
        fields[side + 'ix'] = mesh.neighbix[i] - 1.
        fields[side + 'iy'] = mesh.neighbiy[i] - 1.
    fields['bb'] = np.broadcast_to(np.array([0.2, 0.1, 2., 2.])[:, None, None], (4, mesh.ny, mesh.nx))

    return fields


def plasma_fields(mesh):
    """State of a deuterium plasma with D0 and D+ species."""
    shape = (mesh.ny, mesh.nx)
    return {'am': np.array([2., 2.]),
            'ne': np.full(shape, 1.e19),
            'te': np.full(shape, 10. * elementary_charge),
            'ti': np.full(shape, 20. * elementary_charge),
            'na': np.full((2,) + shape, 1.e19),
            'ua': np.full((2,) + shape, 1.e3)}


def load_balance(mesh, species=('D0', 'D+1'), **fields):
    """Write the given fields to a balance.nc file together with the mesh and the plasma state, then load it."""
    data = {'za': np.array([0., 1.])}
    data.update(geometry_fields(mesh))
    data.update(plasma_fields(mesh))
    data.update(fields)
    with tempfile.TemporaryDirectory() as path:
        filename = os.path.join(path, 'balance.nc')
        with netcdf_file(filename, 'w') as fhandle:
            names = np.array([list(name.ljust(8)) for name in species], dtype='S1')
            for size in {size for value in data.values() for size in value.shape} | set(names.shape):
                fhandle.createDimension('n{}'.format(size), size)
            fhandle.createVariable('species', 'c', tuple('n{}'.format(size) for size in names.shape))[:] = names
            for name, value in data.items():
                fhandle.createVariable(name, 'd', tuple('n{}'.format(size) for size in value.shape))[:] = value

        return load_solps_from_balance(filename)


def write_b2_file(filename, mesh, fields, header=True):
    """Write the given fields in the format of formatted B2 files."""
    with open(filename, 'w') as fhandle:
        fhandle.write('VERSION03.000.007\n')
        if header:
            fhandle.write('*cf:    int    3    nx,ny,ns\n{} {} 2\n'.format(mesh.nx - 2, mesh.ny - 2))
            fhandle.write('*cf:    char    120    label\ntest\n')
        for name, value in fields.items():
            fhandle.write('*cf:    real    {}    {}\n'.format(value.size, name))
            fhandle.write('\n'.join('{:.16e}'.format(item) for item in value.flat) + '\n')


def load_raw(mesh, plasma_solution=None, **fields):
    """Write the given fields to b2fstate together with the plasma state, then load the raw files."""
    data = {'zamax': np.array([0., 1.]), 'zn': np.array([1., 1.])}
    data.update(plasma_fields(mesh))
    data.update(fields)
    with tempfile.TemporaryDirectory() as path:
        write_b2_file(os.path.join(path, 'b2fgmtry'), mesh, geometry_fields(mesh))
        write_b2_file(os.path.join(path, 'b2fstate'), mesh, data)
        if plasma_solution is not None:
            write_b2_file(os.path.join(path, 'b2fplasmf'), mesh, plasma_solution, header=False)

        return load_solps_from_raw_output(path)


class TestFormats(unittest.TestCase):
    """
    Test loading of SOLPS output on rectangular grids.
    """

    mesh, _, _, _ = create_test_mesh()

    def create_flux(self, seed=1):
        """Poloidal and radial fluxes of each species."""
        return 1.e20 * (np.random.default_rng(seed).random((2, 2, self.mesh.ny, self.mesh.nx)) - 0.5)

    def test_balance_neutral_flux_without_b2_flux(self):
        """EIRENE fluxes must be loaded from balance.nc that has no B2 fluxes."""
        shape = (1, self.mesh.ny, self.mesh.nx)
        with self.assertWarnsRegex(RuntimeWarning, 'velocities of ions are not available'):
            sim = load_balance(self.mesh, dab2=np.full(shape, 1.e18), pfluxa=np.full(shape, 2.e20), rfluxa=np.full(shape, 1.e20))
        self.assertEqual(sim.velocities_cylindrical.shape, (2, 3, self.mesh.ny, self.mesh.nx))
        # the radial flux is perpendicular to the poloidal direction, rotated by 90 degrees counterclockwise
        poloidal_vector = self.mesh.poloidal_basis_vector
        radial_vector = np.array([-poloidal_vector[1], poloidal_vector[0]])
        poloidal_velocity = 200. * poloidal_vector + 100. * radial_vector
        np.testing.assert_allclose(sim.velocities_cylindrical[0, [0, 2]], poloidal_velocity)
        np.testing.assert_array_equal(sim.velocities_cylindrical[1], 0)
        # zero velocity of ions must be reported as missing data
        self.assertEqual(sim.velocity_reconstruction['unavailable_species'], [1])
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            sim.create_plasma()
        self.assertIn("No velocity data available for species deuterium 1+", output.getvalue())

    def test_balance_neutral_temperature(self):
        """Neutral temperature must be converted from J to eV."""
        shape = (1, self.mesh.ny, self.mesh.nx)
        sim = load_balance(self.mesh, dab2=np.full(shape, 1.e18), tab2=np.full(shape, 3. * elementary_charge))
        np.testing.assert_allclose(sim.neutral_temperature, 3.)

    def test_particle_flux_layouts(self):
        """Fluxes stored with one or two direction axes must give the same velocities."""
        flux = self.create_flux()
        flux_two_axes = np.full((2, 2) + flux.shape[1:], 1.e22)  # off-diagonal terms must be ignored
        flux_two_axes[:, 0, 0] = flux[:, 0]
        flux_two_axes[:, 1, 1] = flux[:, 1]
        expected = load_balance(self.mesh, fna_tot=flux).velocities_cylindrical
        self.assertTrue(np.any(expected))
        simulations = {
            'balance, two axes': lambda: load_balance(self.mesh, fna_tot=flux_two_axes),
            'raw, one axis': lambda: load_raw(self.mesh, fna=flux),
            'raw, two axes': lambda: load_raw(self.mesh, fna=flux_two_axes),
        }
        for name, load in simulations.items():
            with self.subTest(layout=name):
                np.testing.assert_allclose(load().velocities_cylindrical, expected, rtol=1.e-10)

    def test_balance_flux_from_components(self):
        """The drift flux must be counted once if the total flux is not available."""
        parallel, exb, diamagnetic, pfirsch_schlueter = (self.create_flux(seed) for seed in range(4))
        drift = exb + diamagnetic
        expected = load_balance(self.mesh, fna_tot=parallel + drift)
        sim = load_balance(self.mesh, fna_pll=parallel, fna_drift=drift, fna_ecrb=exb, fna_dia=diamagnetic,
                           fna_pschused=pfirsch_schlueter)
        np.testing.assert_allclose(sim.velocities_cylindrical, expected.velocities_cylindrical, rtol=1.e-10)
        # total drift is not available
        sim = load_balance(self.mesh, fna_pll=parallel, fna_ecrb=exb, fna_dia=diamagnetic)
        np.testing.assert_allclose(sim.velocities_cylindrical, expected.velocities_cylindrical, rtol=1.e-10)

    def test_raw_radiation_without_eirene(self):
        """B2 radiation must be loaded from the raw files of B2 stand-alone simulations."""
        shape = (2, self.mesh.ny, self.mesh.nx)
        sim = load_raw(self.mesh, fna=self.create_flux(),
                       plasma_solution={'rqrad': np.full(shape, 1.), 'rqbrm': np.full(shape, 0.5)})
        np.testing.assert_allclose(sim.total_radiation * self.mesh.vol, 3.)

        # must not fail if there are no radiation data
        sim = load_raw(self.mesh, fna=self.create_flux(), plasma_solution={'rcx': np.zeros(shape)})
        self.assertIsNone(sim.total_radiation)

    def per_cell(self, *values):
        """Uniform power or particle sources, one value for each species or stratum."""
        return np.array(values)[:, None, None] * np.ones((self.mesh.ny, self.mesh.nx))

    def check_radiated_power(self, expected, **fields):
        sim = load_balance(self.mesh, **fields)
        np.testing.assert_allclose(sim.total_radiation * self.mesh.vol, expected)

    def test_balance_radiation_estimate(self):
        """Ionisation energy must be subtracted from the electron energy losses."""
        with self.subTest(simulation='stand-alone'), self.assertWarns(RuntimeWarning):
            self.check_radiated_power(14. - 2.e18 * RYDBERG_ENERGY,
                                      b2stel_she_bal=self.per_cell(-10., -4.),
                                      b2stel_sna_ion_bal=self.per_cell(-2.e18, 2.e18))

        coupled = {'b2stel_she_bal': self.per_cell(-10., -4.),
                   'eirene_mc_eael_she_bal': self.per_cell(-2., -3.),
                   'dab2': self.per_cell(1.e18)}
        source = np.zeros((2, 2, self.mesh.ny, self.mesh.nx))  # (stratum, species, ny, nx)
        source[:, 1] = 1.e18
        with self.subTest(simulation='coupled'), self.assertWarns(RuntimeWarning):
            self.check_radiated_power(19. - 2.e18 * RYDBERG_ENERGY, eirene_mc_papl_sna_bal=source, **coupled)

        # ions must be found by their charge
        with self.subTest(simulation='coupled, ions first'), self.assertWarns(RuntimeWarning):
            self.check_radiated_power(19. - 2.e18 * RYDBERG_ENERGY, eirene_mc_papl_sna_bal=source[:, ::-1],
                                      species=('D+1', 'D0'), za=np.array([1., 0.]), **coupled)

    def test_balance_radiation_estimate_unavailable(self):
        """Radiation must not be estimated for impurities or from incomplete data."""
        losses = {'b2stel_she_bal': self.per_cell(-10., -4.)}
        carbon = {'species': ('C0', 'C+1'), 'am': np.array([12., 12.]), 'b2stel_sna_ion_bal': self.per_cell(-2.e18, 2.e18)}
        for name, fields in {'carbon': carbon, 'no particle sources': {}, 'no EIRENE sources': {'dab2': self.per_cell(1.e18)}}.items():
            with self.subTest(case=name), self.assertWarns(RuntimeWarning):
                self.assertIsNone(load_balance(self.mesh, **losses, **fields).total_radiation)

    def test_balance_radiation_from_separate_terms(self):
        """Separate radiation terms must be used instead of the estimate, also for impurities."""
        carbon = {'species': ('C0', 'C+1'), 'am': np.array([12., 12.])}
        losses = {'b2stel_she_bal': self.per_cell(-10., -4.)}
        cases = {
            'radiation': {'b2stel_rqrad_bal': self.per_cell(-5., 0.), 'b2stel_rqbrm_bal': self.per_cell(0., -3.)},
            'ionisation and recombination': {'b2stel_iz_bal': self.per_cell(-7., 0.), 'b2stel_rc_bal': self.per_cell(0., 1.)},
        }
        for name, terms in cases.items():
            with self.subTest(terms=name), warnings.catch_warnings():
                warnings.simplefilter('error', RuntimeWarning)
                self.check_radiated_power(8., **carbon, **losses, **terms)


if __name__ == '__main__':
    unittest.main()
