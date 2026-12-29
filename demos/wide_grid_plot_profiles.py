"""Plot any structured or axisymmetric SOLPS-ITER Wide Grid raw output."""
import argparse
import matplotlib.pyplot as plt
from cherab.solps import load_solps_from_raw_output
from cherab.solps.plot import plot_polygon_mesh


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', help='SOLPS run directory')
    parser.add_argument('--geometry', help='Explicit b2fgmtry path (optional)')
    parser.add_argument('--state', help='Explicit state path (e.g. b2fstati for an initial state)')
    parser.add_argument('--output', help='Optional plot filename; otherwise display interactively')
    args = parser.parse_args()
    sim = load_solps_from_raw_output(args.run, mesh_file_path=args.geometry,
                                     b2_state_file_path=args.state, debug=True)
    fig, axes = plt.subplots(1, 3, figsize=(13, 7), constrained_layout=True)
    for ax, values, title in zip(axes, [sim.electron_temperature, sim.electron_density, sim.ion_temperature],
                                 ['Electron temperature [eV]', 'Electron density [m$^{-3}$]', 'Ion temperature [eV]']):
        plot_polygon_mesh(sim.mesh, values, ax=ax)
        ax.set_title(title)
        fig.colorbar(ax.collections[0], ax=ax, shrink=.7)
    print('Grid:', sim.mesh.grid_type, sim.mesh.grid_shape)
    plasma = sim.create_plasma()
    print('Created Cherab plasma:', plasma)
    if args.output:
        fig.savefig(args.output, dpi=160)
    else:
        plt.show()


if __name__ == '__main__':
    main()
