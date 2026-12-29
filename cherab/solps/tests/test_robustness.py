import os
import tempfile
import unittest
import warnings
from unittest import mock

import numpy as np

from cherab.solps import SOLPSMesh, SOLPSSimulation
from cherab.solps.b2.parse_b2_block_file import load_b2f_file
from cherab.solps.solps_2d_functions import SOLPSFunction2D, SOLPSVectorFunction2D
from cherab.solps.solps_plasma import b2_flux_to_velocity, eirene_flux_to_velocity
from cherab.solps.tests.test_mesh import create_test_mesh


class TestRobustness(unittest.TestCase):
    """
    Test handling of unusual input data.
    """

    mesh, _, _, _ = create_test_mesh()

    def test_array_memory_layout(self):
        """Fortran-ordered and non-contiguous arrays must be accepted."""
        mesh = self.mesh
        shapes = {
            'electron_temperature': (), 'ion_temperature': (), 'neutral_temperature': (1,), 'electron_density': (),
            'electron_velocities': (3,), 'electron_velocities_cylindrical': (3,), 'species_density': (2,),
            'velocities': (2, 3), 'velocities_cylindrical': (2, 3), 'b_field': (3,), 'b_field_cylindrical': (3,),
            'total_radiation': (), 'halpha_mol_radiation': (), 'halpha_total_radiation': (),
        }
        sim = SOLPSSimulation(mesh, [('hydrogen', 0), ('hydrogen', 1)])
        for name, shape in shapes.items():
            values = np.random.default_rng(1).random(shape + (mesh.ny, mesh.nx + 2))
            for layout, array in {'fortran': np.asfortranarray(values[..., 1:-1]), 'slice': values[..., 1:-1]}.items():
                with self.subTest(name=name, layout=layout):
                    setattr(sim, name, array)
                    np.testing.assert_array_equal(getattr(sim, name), array)

        geometry = [np.asfortranarray(a) for a in (mesh.vertex_coordinates, mesh.triangles, mesh.triangle_to_grid_map)]
        values = np.asfortranarray(np.random.default_rng(1).random((3, mesh.ny, mesh.nx)))
        r, z = mesh.cr[2, 3], mesh.cz[2, 3]
        self.assertEqual(SOLPSFunction2D(*geometry, np.asfortranarray(values[0]))(r, z), values[0, 2, 3])
        self.assertEqual(SOLPSVectorFunction2D(*geometry, values)(r, z).x, values[0, 2, 3])

    def test_read_only_array(self):
        """Read-only arrays must be accepted."""
        mesh = self.mesh
        values = np.random.default_rng(1).random((3, mesh.ny, mesh.nx))
        values.flags.writeable = False
        sim = SOLPSSimulation(mesh, [('hydrogen', 0)])
        sim.electron_density = values[0]
        sim.b_field_cylindrical = values
        r, z = mesh.cr[2, 3], mesh.cz[2, 3]
        self.assertEqual(sim.electron_density_f2d(r, z), values[0, 2, 3])
        self.assertEqual(sim.b_field_cylindrical_f2d(r, z).y, values[1, 2, 3])

    def test_array_sharing(self):
        """C-contiguous float64 arrays must be shared with the interpolators, other arrays must be copied."""
        mesh = self.mesh
        sim = SOLPSSimulation(mesh, [('hydrogen', 0)])
        r, z = mesh.cr[2, 3], mesh.cz[2, 3]
        for order, expected in (('C', 7.), ('F', 1.)):
            with self.subTest(order=order):
                density = np.ones((mesh.ny, mesh.nx), order=order)
                b_field = np.ones((3, mesh.ny, mesh.nx), order=order)
                sim.electron_density = density
                sim.b_field_cylindrical = b_field
                density[:] = 7.
                b_field[:] = 7.
                self.assertEqual(sim.electron_density_f2d(r, z), expected)
                self.assertEqual(sim.b_field_cylindrical_f2d(r, z).y, expected)

        # the interpolators use a separate array for these attributes, so the input is never copied
        for name, shape in {'electron_velocities': (3,), 'velocities': (1, 3), 'b_field': (3,)}.items():
            with self.subTest(name=name):
                values = np.ones(shape + (mesh.ny, mesh.nx), order='F')
                setattr(sim, name, values)
                self.assertIs(getattr(sim, name), values)

    def test_interpolator_data_shape(self):
        """Arrays that do not cover the grid must be rejected instead of reading outside of their memory."""
        mesh = self.mesh
        geometry = (mesh.vertex_coordinates, mesh.triangles, mesh.triangle_to_grid_map)
        scalar = SOLPSFunction2D(*geometry, np.ones((mesh.ny, mesh.nx)))
        vector = SOLPSVectorFunction2D(*geometry, np.ones((3, mesh.ny, mesh.nx)))
        for shape in ((1, 1), (mesh.ny - 1, mesh.nx), (mesh.ny, mesh.nx - 1)):
            with self.subTest(shape=shape):
                with self.assertRaises(ValueError):
                    SOLPSFunction2D(*geometry, np.ones(shape))
                with self.assertRaises(ValueError):
                    SOLPSFunction2D.instance(scalar, np.ones(shape))
                with self.assertRaises(ValueError):
                    SOLPSVectorFunction2D(*geometry, np.ones((3,) + shape))
                with self.assertRaises(ValueError):
                    SOLPSVectorFunction2D.instance(vector, np.ones((3,) + shape))
        with self.assertRaises(ValueError):
            SOLPSVectorFunction2D(*geometry, np.ones((2, mesh.ny, mesh.nx)))
        with self.assertRaises(ValueError):
            SOLPSFunction2D(*geometry, np.ones((3, mesh.ny, mesh.nx)))
        with self.assertRaises(ValueError):
            SOLPSVectorFunction2D(*geometry, np.ones((mesh.ny, mesh.nx)))

        # arrays larger than the grid are accepted
        r, z = mesh.cr[2, 3], mesh.cz[2, 3]
        values = np.random.default_rng(1).random((3, mesh.ny + 1, mesh.nx + 2))
        self.assertEqual(SOLPSFunction2D(*geometry, values[0])(r, z), values[0, 2, 3])
        self.assertEqual(SOLPSVectorFunction2D(*geometry, values)(r, z).x, values[0, 2, 3])

    def test_interpolator_map_shape(self):
        """The map must have a pair of grid indices for each triangle."""
        mesh = self.mesh
        grid_map = mesh.triangle_to_grid_map
        for name, wrong_map in {'missing triangle': grid_map[:-1], 'one index': grid_map[:, :1],
                                'three indices': grid_map[:, [0, 1, 1]], 'flat': grid_map[:, 0]}.items():
            with self.subTest(map=name):
                with self.assertRaisesRegex(ValueError, 'triangle_to_grid_map'):
                    SOLPSFunction2D(mesh.vertex_coordinates, mesh.triangles, wrong_map, np.ones((mesh.ny, mesh.nx)))
                with self.assertRaisesRegex(ValueError, 'triangle_to_grid_map'):
                    SOLPSVectorFunction2D(mesh.vertex_coordinates, mesh.triangles, wrong_map, np.ones((3, mesh.ny, mesh.nx)))

    def test_mesh_neighbour_shape_message(self):
        """Wrong shape of neighbiy must be reported."""
        mesh = self.mesh
        with self.assertRaisesRegex(ValueError, 'neighbiy'):
            SOLPSMesh(mesh.r, mesh.z, mesh.vol, mesh.neighbix, mesh.neighbiy[:, 1:])

    def test_mesh_collinear_basis_vectors(self):
        """Cells with collinear basis vectors must not produce infinite or undefined vectors."""
        for name, vertices in {'zero size': (1, 2, 3), 'coinciding sides': (2,)}.items():
            r, z = self.mesh.r.copy(), self.mesh.z.copy()
            for vertex in vertices:
                source = 0 if name == 'zero size' else 1
                r[vertex, 0, 0], z[vertex, 0, 0] = r[source, 0, 0], z[source, 0, 0]
            with self.subTest(name=name), warnings.catch_warnings():
                warnings.simplefilter('error', RuntimeWarning)
                mesh = SOLPSMesh(r, z, self.mesh.vol, self.mesh.neighbix, self.mesh.neighbiy)
                vectors = mesh.to_poloidal(np.ones((2, mesh.ny, mesh.nx)))
                np.testing.assert_array_equal(vectors[:, 0, 0], 0)
                self.assertTrue(np.all(np.isfinite(vectors)))

    def test_zero_toroidal_field(self):
        """Toroidal velocity must be zero without toroidal field and agree with the parallel velocity elsewhere."""
        mesh = self.mesh
        sim = SOLPSSimulation(mesh, [('hydrogen', 0), ('helium', 0)])
        sim.species_density = np.full((2, mesh.ny, mesh.nx), 1.e19)
        b_field = np.ones((3, mesh.ny, mesh.nx))
        b_field[1] = 3.
        b_field[1, :, ::2] = -2.
        b_field[1, 2, 3] = 0
        sim.b_field_cylindrical = b_field
        has_field = b_field[1] != 0
        flux = np.full((2, mesh.ny, mesh.nx), 1.e20)
        parallel_velocity = np.array([1.e3, -2.e3])[:, None, None] * np.ones_like(flux)
        for function in (b2_flux_to_velocity, eirene_flux_to_velocity):
            with self.subTest(function=function.__name__), warnings.catch_warnings():
                warnings.simplefilter('error', RuntimeWarning)
                velocity = function(sim, flux, flux, parallel_velocity)
                self.assertTrue(np.all(np.isfinite(velocity)))
                np.testing.assert_array_equal(velocity[:, 1, 2, 3], 0)
                projection = (velocity * b_field).sum(1) / np.sqrt((b_field**2).sum(0))
                np.testing.assert_allclose(projection[:, has_field], parallel_velocity[:, has_field])

    def test_b2_file_is_closed(self):
        """B2 files must be closed after reading, also if reading fails."""
        header = 'VERSION\n*cf: int 3 nx,ny,ns\n1 1 1\n*cf: char 120 label\ntest\n'
        opened = []

        def open_file(*args, **kwargs):
            opened.append(open(*args, **kwargs))
            return opened[-1]

        with tempfile.TemporaryDirectory() as path:
            filename = os.path.join(path, 'b2fstate')
            with mock.patch('cherab.solps.b2.parse_b2_block_file.open', open_file, create=True):
                with open(filename, 'w') as fhandle:
                    fhandle.write(header + '*cf: real 1 zn\n1.0\n')
                _, info, _ = load_b2f_file(filename)
                self.assertEqual(info['zn'], 1.)
                with open(filename, 'w') as fhandle:
                    fhandle.write(header + '*cf: real wrong zn\n1.0\n')
                with self.assertRaises(ValueError):
                    load_b2f_file(filename)
        self.assertEqual([fhandle.closed for fhandle in opened], [True, True])


if __name__ == '__main__':
    unittest.main()
