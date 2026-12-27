import os
import tempfile
import unittest
import warnings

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

    def test_mesh_neighbour_shape_message(self):
        """Wrong shape of neighbiy must be reported."""
        mesh = self.mesh
        with self.assertRaisesRegex(ValueError, 'neighbiy'):
            SOLPSMesh(mesh.r, mesh.z, mesh.vol, mesh.neighbix, mesh.neighbiy[:, 1:])

    def test_mesh_degenerate_cell(self):
        """Cells of zero size must not produce infinite or undefined vectors."""
        r, z = self.mesh.r.copy(), self.mesh.z.copy()
        r[:, 0, 0], z[:, 0, 0] = r[0, 0, 0], z[0, 0, 0]
        with warnings.catch_warnings():
            warnings.simplefilter('error', RuntimeWarning)
            mesh = SOLPSMesh(r, z, self.mesh.vol, self.mesh.neighbix, self.mesh.neighbiy)
            vectors = mesh.to_poloidal(np.ones((2, mesh.ny, mesh.nx)))
        np.testing.assert_array_equal(vectors[:, 0, 0], 0)
        self.assertTrue(np.all(np.isfinite(vectors)))

    def test_zero_toroidal_field(self):
        """Toroidal velocity must be finite in the cells without toroidal field."""
        mesh = self.mesh
        sim = SOLPSSimulation(mesh, [('hydrogen', 0)])
        sim.species_density = np.full((1, mesh.ny, mesh.nx), 1.e19)
        b_field = np.ones((3, mesh.ny, mesh.nx))
        b_field[1, 2, 3] = 0
        sim.b_field_cylindrical = b_field
        flux = np.full((1, mesh.ny, mesh.nx), 1.e20)
        for function in (b2_flux_to_velocity, eirene_flux_to_velocity):
            with self.subTest(function=function.__name__), warnings.catch_warnings():
                warnings.simplefilter('error', RuntimeWarning)
                velocity = function(sim, flux, flux, np.full_like(flux, 1.e3))
                self.assertTrue(np.all(np.isfinite(velocity)))
                self.assertEqual(velocity[0, 1, 2, 3], 0)
                self.assertTrue(np.all(velocity[0, 1, 3:] != 0))

    def test_b2_file_is_closed(self):
        """B2 files must be closed after reading."""
        with tempfile.TemporaryDirectory() as path:
            filename = os.path.join(path, 'b2fstate')
            with open(filename, 'w') as fhandle:
                fhandle.write('VERSION\n*cf: int 3 nx,ny,ns\n1 1 1\n*cf: char 120 label\ntest\n*cf: real 1 zn\n1.0\n')
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always')
                _, info, _ = load_b2f_file(filename)
        self.assertEqual(info['zn'], 1.)
        self.assertFalse([w for w in caught if issubclass(w.category, ResourceWarning)])


if __name__ == '__main__':
    unittest.main()
