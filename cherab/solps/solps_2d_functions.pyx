# cython: language_level=3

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

import numpy as np
cimport numpy as np

from raysect.core.math.function.float.function2d.interpolate.common cimport MeshKDTree2D
from raysect.core.math.vector cimport Vector3D, new_vector3d
from raysect.core.math.point cimport Point2D, new_point2d

from cherab.core.math.function cimport Function2D, VectorFunction2D
cimport cython


cdef void _validate_grid_bounds(np.ndarray triangle_to_grid_map, int ny, int nx) except *:
    if triangle_to_grid_map.shape[0] == 0:
        return
    if (
        int(triangle_to_grid_map[:, 0].min()) < 0
        or int(triangle_to_grid_map[:, 1].min()) < 0
        or int(triangle_to_grid_map[:, 0].max()) >= ny
        or int(triangle_to_grid_map[:, 1].max()) >= nx
    ):
        raise ValueError(
            "grid data shape ({}, {}) is incompatible with triangle_to_grid_map indices.".format(ny, nx)
        )


cdef class SOLPSFunction2D(Function2D):

    def __init__(self, object vertex_coords not None, object triangles not None, object triangle_to_grid_map not None, object grid_data not None):

        # use numpy arrays to store data internally
        vertex_coords = np.array(vertex_coords, dtype=np.float64, order='C')
        triangles = np.array(triangles, dtype=np.int32, order='C')
        triangle_to_grid_map = np.array(triangle_to_grid_map, dtype=np.int32, order='C')

        # Attention!!! Do not copy grid_data! Attribute self._grid_data must point to the original data array,
        # so as not to re-initialize the interpolator if the user changes data values.

        # build kdtree
        self._kdtree = MeshKDTree2D(vertex_coords, triangles)

        # populate internal attributes (zero-copy when already C-contiguous float64)
        self._grid_data = np.ascontiguousarray(grid_data, dtype=np.float64)
        if self._grid_data.ndim != 2:
            raise ValueError("grid_data must be a 2D array.")
        _validate_grid_bounds(triangle_to_grid_map, self._grid_data.shape[0], self._grid_data.shape[1])
        self._triangle_to_grid_map = triangle_to_grid_map

        self._grid_data_mv = self._grid_data
        self._triangle_to_grid_map_mv = self._triangle_to_grid_map
        self._cell_ids = np.ascontiguousarray(
            triangle_to_grid_map[:, 0] * grid_data.shape[1] + triangle_to_grid_map[:, 1],
            dtype=np.int32,
        )
        self._point = new_point2d(0.0, 0.0)

    def __getstate__(self):
        return self._grid_data, self._triangle_to_grid_map, self._kdtree

    def __setstate__(self, state):
        self._grid_data, self._triangle_to_grid_map, self._kdtree = state
        self._triangle_to_grid_map_mv = self._triangle_to_grid_map
        self._grid_data_mv = self._grid_data
        self._cell_ids = np.ascontiguousarray(
            self._triangle_to_grid_map[:, 0] * self._grid_data.shape[1] + self._triangle_to_grid_map[:, 1],
            dtype=np.int32,
        )
        self._point = new_point2d(0.0, 0.0)

    def __reduce__(self):
        return self.__new__, (self.__class__, ), self.__getstate__()

    @classmethod
    def instance(cls, SOLPSFunction2D instance not None, object grid_data=None):
        """
        Creates a new interpolator instance from an existing interpolator instance.
        The new interpolator instance will share the same internal acceleration
        data as the original interpolator. The grid_data of the new instance can
        be redefined.
        This method should be used if the user has multiple sets of grid_data
        that lie on the same mesh geometry. Using this methods avoids the
        repeated rebuilding of the mesh acceleration structures by sharing the
        geometry data between multiple interpolator objects.
        :param SOLPSFunction2D instance: SOLPSFunction2D object.
        :param ndarray grid_data: An array containing data on SOLPS grid.
        :return: A SOLPSFunction2D object.
        :rtype: SOLPSFunction2D
        """

        cdef SOLPSFunction2D m

        # copy source data
        m = SOLPSFunction2D.__new__(SOLPSFunction2D)
        m._kdtree = instance._kdtree
        m._triangle_to_grid_map = instance._triangle_to_grid_map

        # do we have replacement triangle data?
        if grid_data is None:
            m._grid_data = instance._grid_data
        else:
            m._grid_data = np.ascontiguousarray(grid_data, dtype=np.float64)
            if m._grid_data.ndim != 2:
                raise ValueError("grid_data must be a 2D array.")
            _validate_grid_bounds(m._triangle_to_grid_map, m._grid_data.shape[0], m._grid_data.shape[1])

        m._triangle_to_grid_map_mv = m._triangle_to_grid_map
        m._grid_data_mv = m._grid_data
        if m._grid_data.shape[1] == instance._grid_data.shape[1]:
            m._cell_ids = instance._cell_ids
        else:
            m._cell_ids = np.ascontiguousarray(
                m._triangle_to_grid_map[:, 0] * m._grid_data.shape[1] + m._triangle_to_grid_map[:, 1],
                dtype=np.int32,
            )
        m._point = new_point2d(0.0, 0.0)

        return m

    @property
    def _mesh_kdtree(self):
        return self._kdtree

    @property
    def _zero_outside_kdtree(self):
        return True

    @property
    def _is_piecewise_constant_on_kdtree(self):
        return True

    @property
    def _mesh_cell_map(self):
        return self._cell_ids

    @cython.boundscheck(False)
    @cython.wraparound(False)
    @cython.initializedcheck(False)
    cdef double evaluate(self, double x, double y) except? -1e999:

        cdef:
            np.int32_t triangle_id, ix, iy
            MeshKDTree2D kdtree = self._kdtree

        if kdtree._cache_available and x == kdtree._cached_x and y == kdtree._cached_y:
            if not kdtree._cached_result:
                return 0.0
            triangle_id = kdtree.triangle_id
            ix = self._triangle_to_grid_map_mv[triangle_id, 0]
            iy = self._triangle_to_grid_map_mv[triangle_id, 1]
            return self._grid_data_mv[ix, iy]

        if kdtree.is_contained_xy(x, y):
            triangle_id = kdtree.triangle_id
            ix = self._triangle_to_grid_map_mv[triangle_id, 0]
            iy = self._triangle_to_grid_map_mv[triangle_id, 1]
            return self._grid_data_mv[ix, iy]

        return 0.0

cdef class SOLPSVectorFunction2D(VectorFunction2D):

    def __init__(self, object vertex_coords not None, object triangles not None, object triangle_to_grid_map not None, object grid_vectors not None):

        # use numpy arrays to store data internally
        vertex_coords = np.array(vertex_coords, dtype=np.float64, order='C')
        triangles = np.array(triangles, dtype=np.int32, order='C')
        triangle_to_grid_map = np.array(triangle_to_grid_map, dtype=np.int32, order='C')

        # Attention!!! Do not copy grid_vectors! Attribute self._grid_vectors must point to the original data array,
        # so as not to re-initialize the interpolator if the user changes data values.

        # build kdtree
        self._kdtree = MeshKDTree2D(vertex_coords, triangles)

        # populate internal attributes (zero-copy when already C-contiguous float64)
        self._grid_vectors = np.ascontiguousarray(grid_vectors, dtype=np.float64)
        if self._grid_vectors.ndim != 3 or self._grid_vectors.shape[0] != 3:
            raise ValueError("grid_vectors must have shape (3, ny, nx).")
        _validate_grid_bounds(triangle_to_grid_map, self._grid_vectors.shape[1], self._grid_vectors.shape[2])
        self._triangle_to_grid_map = triangle_to_grid_map
        self._grid_vectors_mv = self._grid_vectors
        self._triangle_to_grid_map_mv = self._triangle_to_grid_map
        self._point = new_point2d(0.0, 0.0)

    def __getstate__(self):
        return self._grid_vectors, self._triangle_to_grid_map, self._kdtree

    def __setstate__(self, state):
        self._grid_vectors, self._triangle_to_grid_map, self._kdtree = state
        self._grid_vectors_mv = self._grid_vectors
        self._triangle_to_grid_map_mv = self._triangle_to_grid_map
        self._point = new_point2d(0.0, 0.0)

    def __reduce__(self):
        return self.__new__, (self.__class__, ), self.__getstate__()

    @classmethod
    def instance(cls, SOLPSVectorFunction2D instance not None, object grid_vectors=None):
        """
        Creates a new interpolator instance from an existing interpolator instance.
        The new interpolator instance will share the same internal acceleration
        data as the original interpolator. The grid_data of the new instance can
        be redefined.
        This method should be used if the user has multiple sets of grid_data
        that lie on the same mesh geometry. Using this methods avoids the
        repeated rebuilding of the mesh acceleration structures by sharing the
        geometry data between multiple interpolator objects.
        :param SOLPSVectorFunction2D instance: SOLPSVectorFunction2D object.
        :param ndarray grid_vectors: An array containing vector data on SOLPS grid.
        :return: A SOLPSVectorFunction2D object.
        :rtype: SOLPSVectorFunction2D
        """

        cdef SOLPSVectorFunction2D m

        # copy source data
        m = SOLPSVectorFunction2D.__new__(SOLPSVectorFunction2D)
        m._kdtree = instance._kdtree
        m._triangle_to_grid_map = instance._triangle_to_grid_map

        # do we have replacement triangle data?
        if grid_vectors is None:
            m._grid_vectors = instance._grid_vectors
        else:
            m._grid_vectors = np.ascontiguousarray(grid_vectors, dtype=np.float64)
            if m._grid_vectors.ndim != 3 or m._grid_vectors.shape[0] != 3:
                raise ValueError("grid_vectors must have shape (3, ny, nx).")
            _validate_grid_bounds(m._triangle_to_grid_map, m._grid_vectors.shape[1], m._grid_vectors.shape[2])

        m._triangle_to_grid_map_mv = m._triangle_to_grid_map
        m._grid_vectors_mv = m._grid_vectors
        m._point = new_point2d(0.0, 0.0)

        return m

    @cython.boundscheck(False)
    @cython.wraparound(False)
    @cython.initializedcheck(False)
    cdef Vector3D evaluate(self, double x, double y):

        cdef:
            np.int32_t triangle_id, ix, iy
            double vx, vy, vz
            MeshKDTree2D kdtree = self._kdtree

        if kdtree._cache_available and x == kdtree._cached_x and y == kdtree._cached_y:
            if not kdtree._cached_result:
                return new_vector3d(0, 0, 0)
            triangle_id = kdtree.triangle_id
            ix = self._triangle_to_grid_map_mv[triangle_id, 0]
            iy = self._triangle_to_grid_map_mv[triangle_id, 1]
            vx = self._grid_vectors_mv[0, ix, iy]
            vy = self._grid_vectors_mv[1, ix, iy]
            vz = self._grid_vectors_mv[2, ix, iy]
            return new_vector3d(vx, vy, vz)

        if kdtree.is_contained_xy(x, y):
            triangle_id = kdtree.triangle_id
            ix = self._triangle_to_grid_map_mv[triangle_id, 0]
            iy = self._triangle_to_grid_map_mv[triangle_id, 1]
            vx = self._grid_vectors_mv[0, ix, iy]
            vy = self._grid_vectors_mv[1, ix, iy]
            vz = self._grid_vectors_mv[2, ix, iy]

            return new_vector3d(vx, vy, vz)

        return new_vector3d(0, 0, 0)
