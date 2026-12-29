import numpy as np
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection


def _plot_mesh(mesh, data, ax, factory):
    if ax is None:
        _, ax = plt.subplots(constrained_layout=True)
    style = dict(facecolor="none", edgecolor="b", linewidth=0.5) if data is None else {}
    ax.add_collection(factory(mesh, data, **style))
    return _format_matplotlib_axes(ax, mesh)


def _cell_values(mesh, data):
    values = np.asarray(data)
    if values.shape != mesh.grid_shape:
        raise ValueError('Expected one value per physical Wide Grid cell.')
    return values


def plot_quadrangle_mesh(mesh, solps_data=None, ax=None):
    """
    Plots the quadrangle mesh grid geometry to a matplotlib figure.

    If solps_data is provided, it is used to colour the faces of the quadrangles in the mesh.
    If matplotlib axes are provided the collection is added to them them,
    otherwise a new figure and axes are created.

    :param mesh: SOLPSMesh object
    :param solps_data: Data array defined on the SOLPS mesh (optional)
    :param ax: matplotlib axes (optional)
    :return: matplotlib axes
    """
    return _plot_mesh(mesh, solps_data, ax, create_quadrangle_polycollection)


def plot_triangle_mesh(mesh, solps_data=None, ax=None):
    """
    Plots the triangle mesh grid geometry to a matplotlib figure.

    If solps_data is provided, it is used to colour the faces of the triangles in the mesh.
    If matplotlib axes are provided the collection is added to them them, 
    otherwise a new figure and axes are created.

    :param mesh: SOLPSMesh object
    :param solps_data: Data array defined on the SOLPS mesh
    :param ax: matplotlib axes (optional)
    :return: matplotlib axes
    """
    return _plot_mesh(mesh, solps_data, ax, create_triangle_polycollection)


def create_quadrangle_polycollection(mesh, solps_data=None, **collection_kw):
    """
    Creates a matplotlib PolyCollection object from the quadrangle mesh.

    If solps_data is provided, it is used to colour the faces of the quadrangles in the mesh.

    :param mesh: SOLPSMesh object
    :param solps_data: Data array defined on the SOLPS mesh
    :param collection_kw: Keyword arguments for the PolyCollection
    :return: matplotlib.collections.PolyCollection
    """
    if mesh.grid_type == 'unstructured':
        return create_polygon_polycollection(mesh, solps_data, **collection_kw)
    verts = mesh.vertex_coordinates[mesh.quadrangles]
    collection_mesh = PolyCollection(verts, **collection_kw)
    if solps_data is not None:
        collection_mesh.set_array(solps_data[mesh.quadrangle_to_grid_map[:, 0], mesh.quadrangle_to_grid_map[:, 1]])
    return collection_mesh


def create_triangle_polycollection(mesh, solps_data=None, **collection_kw):
    """
    Creates a matplotlib PolyCollection object from the triangle mesh.

    If solps_data is provided, it is used to colour the faces of the triangles in the mesh.

    :param mesh: SOLPSMesh object
    :param solps_data: Data array defined on the SOLPS mesh
    :param collection_kw: Keyword arguments for the PolyCollection
    :return: matplotlib.collections.PolyCollection
    """
    verts = mesh.vertex_coordinates[mesh.triangles]
    collection_mesh = PolyCollection(verts, **collection_kw)
    if solps_data is not None:
        if mesh.grid_type == "unstructured":
            values = _cell_values(mesh, solps_data)
            collection_mesh.set_array(values[mesh.triangle_to_cell_map])
        else:
            collection_mesh.set_array(solps_data[mesh.triangle_to_grid_map[:, 0], mesh.triangle_to_grid_map[:, 1]])
    return collection_mesh


def _format_matplotlib_axes(ax, mesh=None):
    """
    Formats the matplotlib axes for a SOLPS mesh plot.

    Sets aspect and labels for the axes. 
    If a SOLPSMesh object is provided, sets the limits of the axes to the mesh extent.

    :param ax: matplotlib axes
    :param mesh: SOLPSMesh object (optional)
    :return: matplotlib axes
    """
    ax.set_aspect(1)
    ax.set_xlabel("R [m]")
    ax.set_ylabel("z [m]")
    if mesh is not None:
        ax.set_xlim(mesh.mesh_extent["minr"], mesh.mesh_extent["maxr"])
        ax.set_ylim(mesh.mesh_extent["minz"], mesh.mesh_extent["maxz"])
    return ax


def create_polygon_polycollection(mesh, solps_data=None, **collection_kw):
    """Make a polygon collection for either mesh type."""
    if mesh.grid_type == 'structured':
        return create_quadrangle_polycollection(mesh, solps_data, **collection_kw)
    collection = PolyCollection([mesh.vertex_coordinates[p] for p in mesh.polygons], **collection_kw)
    if solps_data is not None:
        values = _cell_values(mesh, solps_data)
        collection.set_array(values)
    return collection


def plot_polygon_mesh(mesh, solps_data=None, ax=None):
    """Plot physical polygons on either mesh using the existing plotting pipeline."""
    return plot_quadrangle_mesh(mesh, solps_data, ax)
