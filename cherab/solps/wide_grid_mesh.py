"""Cell-indexed SOLPS-ITER Wide Grid geometry.

Distributed under the same EUPL licence as cherab-solps.
"""
import numpy as np


def _poloidal_basis(rz, native_tor, bp):
    """Build the signed SOLPS basis using the caller's magnetic normalization.

    Zero rows allow local velocity reconstruction at singular cells. Mesh
    coordinate conversion requires a valid basis everywhere.
    """
    pol = np.divide(rz, bp, out=np.zeros_like(rz), where=bp > 0)
    radial = np.stack((-pol[1], pol[0])) * np.where(native_tor < 0, -1., 1.)
    return pol, radial


def _cross(a, b, c):
    u, v = b - a, c - a
    return u[0] * v[1] - u[1] * v[0]


def triangulate_polygon(vertices, indices):
    """Ear-clip a simple polygon, including concave cells, without crossing its boundary.

    Returns global vertex IDs, with counterclockwise winding. A degenerate or
    non-simple polygon that cannot be triangulated raises rather than producing
    invented geometry. Consecutive collinear vertices may be omitted.
    """
    ids = list(map(int, indices))
    if len(ids) < 3 or len(set(ids)) != len(ids):
        raise ValueError('Expected at least three distinct vertices per cell.')
    p = vertices[ids]
    if not np.all(np.isfinite(p)):
        raise ValueError('Non-finite polygon coordinates.')
    scale = np.max(np.ptp(p, axis=0))
    eps = 64 * np.finfo(float).eps * scale**2
    area2 = sum(_cross(p[0], p[i], p[i+1]) for i in range(1, len(p)-1))
    if abs(area2) <= eps:
        raise ValueError('Zero area polygon.')
    if area2 < 0:
        ids.reverse()
    # Reject simple edge crossings (including self-touching non-adjacent edges).
    for i in range(len(ids)):
        a, b = vertices[ids[i]], vertices[ids[(i+1)%len(ids)]]
        if np.linalg.norm(b-a) <= 64*np.finfo(float).eps*scale:
            raise ValueError('Coincident consecutive vertices.')
        for j in range(i+2, len(ids)):
            if i == 0 and j == len(ids)-1:
                continue
            c, d = vertices[ids[j]], vertices[ids[(j+1)%len(ids)]]
            def on_segment(x, y, z):
                return abs(_cross(x, y, z)) <= eps and np.dot(z-x, z-y) <= eps
            if ((_cross(a,b,c)*_cross(a,b,d) < 0 and _cross(c,d,a)*_cross(c,d,b) < 0)
                    or any((on_segment(a,b,c), on_segment(a,b,d), on_segment(c,d,a), on_segment(c,d,b)))):
                raise ValueError('Self-intersecting polygon.')
    triangles = []
    while len(ids) > 3:
        found = False
        for i, middle in enumerate(ids):
            a, b, c = ids[i-1], middle, ids[(i+1)%len(ids)]
            va, vb, vc = vertices[[a,b,c]]
            turn = _cross(va,vb,vc)
            if abs(turn) <= eps and np.dot(vb-va, vb-vc) <= eps:
                ids.pop(i)
                found = True
                break
            if turn <= eps:
                continue
            if any(all(_cross(x,y,vertices[k]) >= -eps for x,y in ((va,vb),(vb,vc),(vc,va)))
                   for k in ids if k not in (a,b,c)):
                continue
            triangles.append((a,b,c))
            ids.pop(i)
            found = True
            break
        if not found:
            raise ValueError('No valid polygon ear; check cell connectivity.')
    if _cross(*vertices[ids]) <= eps:
        raise ValueError('Degenerate final triangle.')
    triangles.append(tuple(ids))
    check = sum(_cross(*vertices[list(t)]) for t in triangles)
    if not np.isclose(check, abs(area2), rtol=1e-10, atol=eps*len(triangles)):
        raise ValueError('Triangulation does not preserve polygon area.')
    return triangles


class WideGridMesh:
    """Unstructured axisymmetric B2.5 mesh of physical cells (no guard cells).

    Parameters are zero-based. ``cell_ids`` identify the original SOLPS cells
    (zero-based), and ``ncv`` is the number of cells including guards on disk.
    Data arrays exclusively use the local physical-cell axis ``(nci,)``.
    cell_faces and cell_neighbors are parallel ragged lists in physical-cell
    order. Neighbor and face_cells entries are native zero-based IDs including
    guards, or -1 for unknown exterior cells when fcCv is absent. Never use
    these IDs to index physical values without checking cell_ids first.
    boundary_faces separate physical cells from guards or exterior. face_normals
    are unit (R,Z) vectors directed from face_cells[:,0] towards slot 1.
    face_areas are native fcS in square metres or the area of a revolved edge.
    The coordinate frame is fixed at construction, including after field edits.
    """
    grid_type = 'unstructured'

    def __init__(self, vertices, polygons, volumes, cell_ids=None, ncv=None, cell_centres=None, *,
                 face_vertices=None, face_cells=None, face_areas=None, cell_faces=None,
                 native_direction=None):
        self._vertices = np.asarray(vertices, dtype=np.float64)
        if self._vertices.ndim != 2 or self._vertices.shape[1] != 2:
            raise ValueError('vertices must have shape (nvx, 2).')
        self._polygons = tuple(np.asarray(p, dtype=np.int32) for p in polygons)
        self.nci = len(self._polygons)
        if not self.nci:
            raise ValueError('Empty Wide Grid.')
        self.ncv = self.nci if ncv is None else int(ncv)
        self.cell_ids = np.arange(self.nci, dtype=np.int32) if cell_ids is None else np.asarray(cell_ids, dtype=np.int32)
        if (self.cell_ids.shape != (self.nci,) or len(np.unique(self.cell_ids)) != self.nci
                or np.any(self.cell_ids < 0) or np.any(self.cell_ids >= self.ncv)):
            raise ValueError('Invalid physical cell IDs.')
        self._vol = np.asarray(volumes, dtype=np.float64)
        if self._vol.shape != (self.nci,) or not np.all(np.isfinite(self._vol)) or np.any(self._vol <= 0):
            raise ValueError('Physical cell volumes must be finite and positive.')
        all_tri, parents = [], []
        for i, p in enumerate(self._polygons):
            if np.any(p < 0) or np.any(p >= len(self._vertices)):
                raise ValueError('Invalid vertex index in cell {}.'.format(self.cell_ids[i]))
            try:
                ts = triangulate_polygon(self._vertices, p)
            except ValueError as exc:
                raise ValueError('Cell {}: {}'.format(self.cell_ids[i]+1, exc)) from exc
            all_tri.extend(ts)
            parents.extend([i]*len(ts))
        self._triangles = np.asarray(all_tri, dtype=np.int32)
        self._triangle_to_cell_map = np.asarray(parents, dtype=np.int32)
        # Adapt to the existing 2D Cython interpolators: a singleton axis is
        # internal only; no rectangular grid or invented cells are created.
        self._triangle_to_grid_map = np.column_stack((self._triangle_to_cell_map, np.zeros(len(parents), dtype=np.int32)))
        used = self._vertices[np.unique(self._triangles)]
        if np.any(used[:,0] < 0):
            raise ValueError('Axisymmetric mesh contains negative R.')
        self._mesh_extent = dict(minr=used[:,0].min(), maxr=used[:,0].max(),
                                 minz=used[:,1].min(), maxz=used[:,1].max())
        if cell_centres is None:
            cell_centres = np.asarray([self._vertices[p].mean(axis=0) for p in self._polygons])
        self._centres = np.asarray(cell_centres, dtype=np.float64)
        if self._centres.shape != (self.nci, 2) or not np.isfinite(self._centres).all():
            raise ValueError('Invalid physical cell centres.')
        self.vessel = None
        self.face_geometry = None
        self._init_faces(face_vertices, face_cells, face_areas, cell_faces)
        self._basis = None
        if native_direction is not None:
            direction = np.asarray(native_direction, dtype=float)
            if direction.shape != (self.nci, 3) or not np.isfinite(direction).all():
                raise ValueError('Expected native direction (nci,3).')
            bp = np.linalg.norm(direction[:, :2], axis=1)
            if np.all(bp > 0):
                self._basis = _poloidal_basis(direction[:, :2].T, direction[:, 2], bp)

    @property
    def grid_shape(self): return (self.nci,)
    @property
    def ncg(self): return self.ncv-self.nci
    @property
    def nvx(self): return len(self._vertices)
    @property
    def vertex_coordinates(self): return self._vertices
    @property
    def polygons(self): return self._polygons
    @property
    def triangles(self): return self._triangles
    @property
    def num_triangles(self): return len(self._triangles)
    @property
    def num_vertices(self): return self.nvx
    @property
    def triangle_to_cell_map(self): return self._triangle_to_cell_map
    @property
    def triangle_to_grid_map(self): return self._triangle_to_grid_map
    @property
    def mesh_extent(self): return self._mesh_extent
    @property
    def vol(self): return self._vol
    @property
    def cr(self): return self._centres[:,0]
    @property
    def cz(self): return self._centres[:,1]

    def _init_faces(self, face_vertices, face_cells, face_areas, cell_faces):
        """Build physical-cell adjacency. Keep original native face and guard IDs."""
        inferred = face_vertices is None
        if inferred:
            edges = {}
            for poly in self.polygons:
                for a, b in zip(poly, np.roll(poly, -1)):
                    edges.setdefault(tuple(sorted((a, b))), (a, b))
            face_vertices = list(edges.values())
        self.face_vertices = np.asarray(face_vertices, dtype=np.int64)
        self.nfc = len(self.face_vertices)
        if (self.face_vertices.shape != (self.nfc, 2) or
                np.any((self.face_vertices < 0) | (self.face_vertices >= self.nvx))):
            raise ValueError('Invalid face vertex IDs.')
        endpoints = self.vertex_coordinates[self.face_vertices]
        edge = endpoints[:, 1] - endpoints[:, 0]
        length = np.linalg.norm(edge, axis=1)
        if np.any(length <= 0) or not np.isfinite(length).all():
            raise ValueError('Invalid face lengths.')
        self.face_centres = endpoints.mean(axis=1)
        self.face_areas = (2*np.pi*self.face_centres[:, 0]*length if face_areas is None
                           else np.asarray(face_areas, dtype=float))
        if (self.face_areas.shape != (self.nfc,) or not np.isfinite(self.face_areas).all()
                or np.any(self.face_areas < 0)):
            raise ValueError('Invalid face areas.')
        self.guard_cells = np.setdiff1d(np.arange(self.ncv), self.cell_ids)
        self.face_cells = (np.full((self.nfc, 2), -1, dtype=np.int64) if face_cells is None
                           else np.asarray(face_cells, dtype=np.int64))
        if self.face_cells.shape != (self.nfc, 2) or (face_cells is not None and
                (np.any((self.face_cells < 0) | (self.face_cells >= self.ncv)) or
                 np.any(self.face_cells[:, 0] == self.face_cells[:, 1]))):
            raise ValueError('Invalid face cell IDs.')
        if cell_faces is None:
            lookup = {tuple(sorted(pair)): i for i, pair in enumerate(self.face_vertices)}
            if len(lookup) != self.nfc:
                raise ValueError('Duplicate edges need explicit cell_faces.')
        # The polygon winding determines the outward normal, even for concave
        # cells where the centroid need not be inside. Orient from slot 0 to 1.
        winding = np.zeros(self.nfc, dtype=int)
        incidence = np.zeros((self.nfc, 2), dtype=bool)
        rows = []
        for i, poly in enumerate(self.polygons):
            cell = self.cell_ids[i]
            a, b = self.vertex_coordinates[poly].T
            ccw = np.sign(a @ np.roll(b, -1) - b @ np.roll(a, -1))
            boundary = {(x, y) for x, y in zip(poly, np.roll(poly, -1))}
            if cell_faces is None:
                ids = [lookup[tuple(sorted(pair))] for pair in zip(poly, np.roll(poly, -1))]
            else:
                ids = cell_faces[i]
            ids = np.asarray(ids, dtype=np.int64)
            if (len(ids) != len(poly) or len(set(ids)) != len(ids)
                    or np.any((ids < 0) | (ids >= self.nfc))):
                raise ValueError('Invalid cell face list.')
            rows.append(ids)
            for f in ids:
                x, y = self.face_vertices[f]
                if (x, y) not in boundary and (y, x) not in boundary:
                    raise ValueError('Face endpoints do not belong to the cell boundary.')
                pair = self.face_cells[f]
                if face_cells is None:
                    if pair[1] != -1:
                        raise ValueError('Non-manifold edge.')
                    pair[int(pair[0] != -1)] = cell
                side = int(pair[0] != cell)
                if pair[side] != cell:
                    raise ValueError('Inconsistent cell/face connectivity.')
                incidence[f, side] = True
                sense = int(ccw) * (1 if (x, y) in boundary else -1) * (1-2*side)
                if winding[f] and winding[f] != sense:
                    raise ValueError('Cells on the same side of a face.')
                winding[f] = sense
        if not np.array_equal(incidence, np.isin(self.face_cells, self.cell_ids)):
            raise ValueError('Incomplete cell/face incidence.')
        self.cell_faces = tuple(rows)
        self.cell_neighbors = tuple(np.where(self.face_cells[f, 0] == c,
                                             self.face_cells[f, 1], self.face_cells[f, 0])
                                    for c, f in zip(self.cell_ids, rows))
        self.boundary_faces = np.flatnonzero(incidence.sum(axis=1) == 1)
        self.face_normals = edge[:, ::-1]*[1., -1.] / length[:, None]
        self.face_normals[winding < 0] *= -1

    @property
    def cell_vertices(self):
        """Zero-based vertex IDs around each physical polygon."""
        return self.polygons

    @property
    def r(self):
        """R coordinates at cell vertices, one variable-length array per cell."""
        return tuple(self.vertex_coordinates[p, 0] for p in self.polygons)

    @property
    def z(self):
        """Z coordinates at cell vertices, one variable-length array per cell."""
        return tuple(self.vertex_coordinates[p, 1] for p in self.polygons)

    @property
    def has_poloidal_basis(self):
        return getattr(self, '_basis', None) is not None

    @property
    def poloidal_basis_vector(self):
        """Unit vector along the original R,Z field projection, shape (2,nci)."""
        if not self.has_poloidal_basis:
            raise ValueError('No complete Wide Grid poloidal basis (missing field or zero Bp).')
        return self._basis[0]

    @property
    def radial_basis_vector(self):
        """Signed native radial unit vector, shape (2,nci)."""
        if not self.has_poloidal_basis:
            raise ValueError('No complete Wide Grid poloidal basis (missing field or zero Bp).')
        return self._basis[1]

    def _components(self, value):
        v = np.asarray(value, dtype=float)
        if v.shape != (2, self.nci) or not np.isfinite(v).all():
            raise ValueError('Expected finite components of shape (2,nci).')
        return v

    def to_cartesian(self, value):
        r"""Convert (poloidal, radial) to (R,Z) in the fixed mesh basis.

        :math:`\mathbf u_{RZ}=u_p\mathbf p+u_r\mathbf r`, with
        :math:`\mathbf p=(B_R,B_Z)/B_p` and
        :math:`\mathbf r=\mathrm{sign}(B_{tor}^{native})(-p_Z,p_R)`.
        """
        vp, vr = self._components(value)
        return vp*self.poloidal_basis_vector + vr*self.radial_basis_vector

    def to_poloidal(self, value):
        r"""Project (R,Z) to :math:`(\mathbf u\cdot\mathbf p,\mathbf u\cdot\mathbf r)`."""
        v = self._components(value)
        return np.stack(((v*self.poloidal_basis_vector).sum(0),
                         (v*self.radial_basis_vector).sum(0)))

    def plot_polygon_mesh(self, solps_data=None, ax=None):
        from .plot import plot_polygon_mesh
        return plot_polygon_mesh(self, solps_data, ax)

    def plot_quadrangle_mesh(self, solps_data=None, ax=None):
        """Compatibility alias; the Wide Grid may contain non-quadrilaterals."""
        return self.plot_polygon_mesh(solps_data, ax)

    def plot_triangle_mesh(self, solps_data=None, ax=None):
        from .plot import plot_triangle_mesh
        return plot_triangle_mesh(self, solps_data, ax)
