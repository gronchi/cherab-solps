import unittest

import pickle
import numpy as np
from numpy.random import default_rng

from cherab.solps import SOLPSSimulation
from cherab.solps.tests.test_mesh import create_test_mesh


def create_test_simulation():
    # Creating a test SOLPSSimulation
    mesh, rho, beta, r0 = create_test_mesh()
    nx = mesh.nx
    ny = mesh.ny

    species_list = [('hydrogen', 0), ('hydrogen', 1)]
    sim = SOLPSSimulation(mesh, species_list)
    rng = default_rng(seed=42)
    b0 = 1.
    b_field = np.zeros((3, ny, nx))
    b_field[2] = b0 * r0 / (r0 + 0.5 * (rho[:-1] + rho[1:])[:, None] * np.cos(0.5 * (beta[:-1] + beta[1:]))[None, :])
    b_field[0] = 0.01 * (rng.random((ny, nx)) - 0.5)
    b_field[1] = 0.01 * (rng.random((ny, nx)) - 0.5)
    sim.b_field = b_field
    sim.electron_temperature = 1.e3 * (1 - (rho[:-1, None] - rho[0]) / (rho[-1] - rho[0])) + 1.e2 * (rng.random((ny, nx)) - 0.5)
    sim.electron_density = 1.e19 * (1 - (rho[:-1, None] - rho[0]) / (rho[-1] - rho[0])) + 1.e18 * (rng.random((ny, nx)) - 0.5)
    electron_velocities = 1.e4 * rng.random((3, ny, nx))
    electron_velocities[2] += 1.e5
    sim.electron_velocities = electron_velocities
    sim.ion_temperature = sim.electron_temperature
    sim.neutral_temperature = 0.1 * sim.ion_temperature[None, :, :]
    sim.species_density = np.zeros((2, ny, nx))
    sim.species_density[0] = 0.1 * sim.electron_density[::-1, :]
    sim.species_density[1] = sim.electron_density
    velocities = 1.e4 * rng.random((2, 3, ny, nx))
    velocities[1, 2] -= 1.e5
    sim.velocities = velocities

    return sim


class TestSOLPSSimulation(unittest.TestCase):
    """
    Test SOLPSSimulation.
    """

    sim = create_test_simulation()

    def test_array_like_inputs(self):
        """NumPy 2 must allow lists and arrays requiring dtype conversion."""
        sim = create_test_simulation()
        fields = (
            'electron_temperature', 'ion_temperature', 'neutral_temperature',
            'electron_density', 'electron_velocities', 'electron_velocities_cylindrical',
            'species_density', 'velocities', 'velocities_cylindrical',
            'b_field', 'b_field_cylindrical', 'total_radiation',
            'halpha_mol_radiation', 'halpha_total_radiation',
        )
        for field in fields:
            original = getattr(sim, field)
            shape = original.shape if original is not None else (sim.mesh.ny, sim.mesh.nx)
            values = np.ones(shape, dtype=np.int32)
            for value in (values, values.tolist()):
                with self.subTest(field=field, input_type=type(value).__name__):
                    setattr(sim, field, value)
                    result = getattr(sim, field)
                    self.assertEqual(result.dtype, np.float64)
                    np.testing.assert_array_equal(result, values)

    def test_interpolator_shares_data(self):
        """Editing a supplied float64 array must update its interpolator."""
        sim = create_test_simulation()
        values = np.ones((sim.mesh.ny, sim.mesh.nx), dtype=np.float64)
        sim.electron_density = values
        self.assertIs(sim.electron_density, values)
        values[0, 0] = 42.
        self.assertEqual(sim.electron_density_f2d(sim.mesh.cr[0, 0], sim.mesh.cz[0, 0]), 42.)

    def test_vector_transform(self):
        """ Tests vector transforms (poloidal <--> cylindrical)"""

        test_list = []
        # save a copy of sim.b_field
        b_field = self.sim.b_field
        # this creates a new array at sim.b_field
        self.sim.b_field_cylindrical = self.sim.b_field_cylindrical
        # check if the new array is identical to the original one (poloidal --> cylindrical --> poloidal)
        test_list.append(np.allclose(b_field, self.sim.b_field))

        electron_velocities = self.sim.electron_velocities
        self.sim.electron_velocities_cylindrical = self.sim.electron_velocities_cylindrical
        test_list.append(np.allclose(electron_velocities, self.sim.electron_velocities))

        velocities = self.sim.velocities
        self.sim.velocities_cylindrical = self.sim.velocities_cylindrical
        test_list.append(np.allclose(velocities, self.sim.velocities))

        return self.assertTrue(np.all(test_list))

    def test_pickle(self):
        sim1 = self.sim
        sim2 = pickle.loads(pickle.dumps(sim1))

        test_list = []
        test_list.append(sim1.species_list == sim2.species_list)
        test_list.append(sim1.neutral_list == sim2.neutral_list)

        test_list.append(np.array_equiv(sim1.b_field_cylindrical, sim2.b_field_cylindrical))
        test_list.append(np.array_equiv(sim1.electron_temperature, sim2.electron_temperature))
        test_list.append(np.array_equiv(sim1.ion_temperature, sim2.ion_temperature))
        test_list.append(np.array_equiv(sim1.neutral_temperature, sim2.neutral_temperature))
        test_list.append(np.array_equiv(sim1.electron_density, sim2.electron_density))
        test_list.append(np.array_equiv(sim1.electron_velocities_cylindrical, sim2.electron_velocities_cylindrical))
        test_list.append(np.array_equiv(sim1.species_density, sim2.species_density))
        test_list.append(np.array_equiv(sim1.velocities_cylindrical, sim2.velocities_cylindrical))

        test_list.append(np.allclose(sim1.b_field, sim2.b_field))
        test_list.append(np.allclose(sim1.electron_velocities, sim2.electron_velocities))
        test_list.append(np.allclose(sim1.velocities, sim2.velocities))

        return self.assertTrue(np.all(test_list))

    def test_b2_flux_to_velocity_positive_radial_and_orthogonal_unit_flow(self):
        """Positive radial flux must be preserved and orthogonal unit flow must return (1, 1)."""
        from types import SimpleNamespace
        from cherab.solps.solps_plasma import b2_flux_to_velocity

        ny, nx = 3, 3
        iy_grid, ix_grid = np.meshgrid(np.arange(ny), np.arange(nx), indexing='ij')
        leftix = ix_grid - 1
        leftiy = iy_grid.copy()
        bottomix = ix_grid.copy()
        bottomiy = iy_grid - 1
        rightix = np.where(ix_grid + 1 < nx, ix_grid + 1, -1)
        rightiy = iy_grid.copy()
        topix = ix_grid.copy()
        topiy = np.where(iy_grid + 1 < ny, iy_grid + 1, -1)

        # Orthogonal unit grid: e_pol = (0, 1) -> poloidal_face_normal = (0, 1); e_rad = (1, 0) -> radial_face_normal = (-1, 0) or (1, 0)
        # Note: poloidal_face_normal = [rad_z, -rad_r], radial_face_normal = [-pol_z, pol_r]
        # Choose e_pol = (1, 0) (R), e_rad = (0, -1) (-Z) so normals align with +e_pol=(1,0) and +e_rad=(0,1):
        # radial_basis = (0, 1) -> poloidal_face_normal = [1, 0] (+R)
        # poloidal_basis = (1, 0) -> radial_face_normal = [0, 1] (+Z)
        e_pol = np.zeros((2, ny, nx))
        e_pol[0] = 1.0
        e_rad = np.zeros((2, ny, nx))
        e_rad[1] = 1.0

        mesh = SimpleNamespace(
            nx=nx,
            ny=ny,
            poloidal_area=np.ones((ny, nx)),
            radial_area=np.ones((ny, nx)),
            neighbix=np.array([leftix, bottomix, rightix, topix]),
            neighbiy=np.array([leftiy, bottomiy, rightiy, topiy]),
            poloidal_basis_vector=e_pol,
            radial_basis_vector=e_rad,
        )
        b_cyl = np.zeros((3, ny, nx))
        b_cyl[1] = 1.0
        sim = SimpleNamespace(
            mesh=mesh,
            species_list=[('hydrogen', 1)],
            b_field_cylindrical=b_cyl,
            species_density=np.ones((1, ny, nx)),
        )

        # Case 1: zero poloidal flux + positive radial flux must NOT discard radial velocity
        vcyl_rad = b2_flux_to_velocity(
            sim,
            poloidal_flux=np.zeros((1, ny, nx)),
            radial_flux=np.ones((1, ny, nx)),
            parallel_velocity=np.zeros((1, ny, nx)),
        )
        self.assertAlmostEqual(vcyl_rad[0, 0, 1, 1], 0.0)
        self.assertAlmostEqual(vcyl_rad[0, 2, 1, 1], 1.0)

        # Case 2: uniform unit poloidal & radial flux must return (1.0, 1.0), not (0.5, 0.5)
        vcyl_both = b2_flux_to_velocity(
            sim,
            poloidal_flux=np.ones((1, ny, nx)),
            radial_flux=np.ones((1, ny, nx)),
            parallel_velocity=np.zeros((1, ny, nx)),
        )
        self.assertAlmostEqual(vcyl_both[0, 0, 1, 1], 1.0)
        self.assertAlmostEqual(vcyl_both[0, 2, 1, 1], 1.0)

    def test_load_solps_from_balance_eirene_without_b2_flux(self):
        import os
        import tempfile
        from scipy.io import netcdf_file
        from cherab.solps.formats.balance import load_solps_from_balance

        ny, nx = 4, 4
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "balance.nc")
            with netcdf_file(path, "w") as ds:
                ds.createDimension("ny_plus2", ny)
                ds.createDimension("nx_plus2", nx)
                ds.createDimension("ns", 2)
                ds.createDimension("natm", 1)
                ds.createDimension("n4", 4)
                ds.createDimension("strlen", 8)

                crx = np.zeros((4, ny, nx))
                cry = np.zeros((4, ny, nx))
                for j in range(ny):
                    for i in range(nx):
                        r0, z0 = 1.0 + 0.1 * i, 0.1 * j
                        crx[:, j, i] = [r0, r0 + 0.1, r0, r0 + 0.1]
                        cry[:, j, i] = [z0, z0, z0 + 0.1, z0 + 0.1]

                def add(name, dims, val, dtype="d"):
                    v = ds.createVariable(name, dtype, dims)
                    v[:] = val

                add("crx", ("n4", "ny_plus2", "nx_plus2"), crx)
                add("cry", ("n4", "ny_plus2", "nx_plus2"), cry)
                add("vol", ("ny_plus2", "nx_plus2"), np.full((ny, nx), 0.01))
                add("am", ("ns",), np.array([2.0, 2.0]))
                add("za", ("ns",), np.array([0.0, 1.0]))
                sp = ds.createVariable("species", "c", ("ns", "strlen"))
                for idx, s in enumerate(["D0", "D+1"]):
                    arr = np.full(8, b" ", dtype="S1")
                    for k, ch in enumerate(s.encode("ascii")):
                        arr[k] = bytes([ch])
                    sp[idx, :] = arr

                add("leftix", ("ny_plus2", "nx_plus2"), np.maximum(np.broadcast_to(np.arange(nx) - 1, (ny, nx)), -1), "i")
                add("leftiy", ("ny_plus2", "nx_plus2"), np.broadcast_to(np.arange(ny)[:, None], (ny, nx)), "i")
                add("rightix", ("ny_plus2", "nx_plus2"), np.minimum(np.broadcast_to(np.arange(nx) + 1, (ny, nx)), nx - 1), "i")
                add("rightiy", ("ny_plus2", "nx_plus2"), np.broadcast_to(np.arange(ny)[:, None], (ny, nx)), "i")
                add("bottomix", ("ny_plus2", "nx_plus2"), np.broadcast_to(np.arange(nx), (ny, nx)), "i")
                add("bottomiy", ("ny_plus2", "nx_plus2"), np.maximum(np.broadcast_to(np.arange(ny)[:, None] - 1, (ny, nx)), -1), "i")
                add("topix", ("ny_plus2", "nx_plus2"), np.broadcast_to(np.arange(nx), (ny, nx)), "i")
                add("topiy", ("ny_plus2", "nx_plus2"), np.minimum(np.broadcast_to(np.arange(ny)[:, None] + 1, (ny, nx)), ny - 1), "i")

                bb = np.zeros((4, ny, nx))
                bb[2] = 2.0
                bb[3] = 2.0
                add("bb", ("n4", "ny_plus2", "nx_plus2"), bb)
                add("ne", ("ny_plus2", "nx_plus2"), np.full((ny, nx), 1e19))
                add("te", ("ny_plus2", "nx_plus2"), np.full((ny, nx), 10.0 * 1.602176634e-19))
                add("ti", ("ny_plus2", "nx_plus2"), np.full((ny, nx), 10.0 * 1.602176634e-19))
                add("na", ("ns", "ny_plus2", "nx_plus2"), np.full((2, ny, nx), 1e19))
                add("ua", ("ns", "ny_plus2", "nx_plus2"), np.zeros((2, ny, nx)))
                # Provide EIRENE neutral flux/density data WITHOUT B2 fna_* variables
                add("dab2", ("natm", "ny_plus2", "nx_plus2"), np.full((1, ny, nx), 1e18))
                add("tab2", ("natm", "ny_plus2", "nx_plus2"), np.full((1, ny, nx), 2.0 * 1.602176634e-19))
                add("rfluxa", ("natm", "ny_plus2", "nx_plus2"), np.full((1, ny, nx), 1e20))
                add("pfluxa", ("natm", "ny_plus2", "nx_plus2"), np.full((1, ny, nx), 2e20))

            sim = load_solps_from_balance(path)
            self.assertEqual(sim.velocities_cylindrical.shape, (len(sim.species_list), 3, ny, nx))


if __name__ == '__main__':
    unittest.main()
