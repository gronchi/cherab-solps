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


if __name__ == '__main__':
    unittest.main()
