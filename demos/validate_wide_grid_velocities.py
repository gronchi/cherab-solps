"""Cross-check native Wide Grid reconstruction against a scalar B2.5 reference.

Use with official SOLPS Wide Grid examples or your own formatted raw outputs.
This checks the source algorithm and sign conventions, not a running B2plot
executable or the accuracy of a transport model.
"""
import argparse
from pathlib import Path
import numpy as np
from cherab.solps import load_solps_from_raw_output
from cherab.solps.b2.wide_grid import read_blocks, array
from cherab.solps.formats.wide_grid import load_wide_grid_mesh


def scalar_reference(mesh, geo, density, flux, density_style):
    """Direct loops corresponding to intface.F and intflux.F/intcell.F."""
    ncv, nfc, nci = mesh.ncv, mesh.nfc, mesh.nci
    fc = array(geo, 'fccv', (nfc, 2)) - 1
    vol = array(geo, 'cvvol', (ncv,))
    qalf = array(geo, 'fcqalf', (nfc, 2))
    area = array(geo, 'fcs', (nfc,))
    ptr = array(geo, 'cvfcp', (ncv, 2))
    faces = array(geo, 'cvfc') - 1
    weights = [array(geo, 'intcellp'), array(geo, 'intcellr')]
    vf = np.zeros_like(flux)
    for j, (c1, c2) in enumerate(fc):
        if 'fcvol' in geo:
            v1, v2 = array(geo, 'fcvol', (nfc, 2))[j]
        else:
            v1,v2 = (vol[c1],vol[c2]) if density_style == 0 else (1.,1.)
        naf = (v1*density[:,c2] + v2*density[:,c1])/(v1+v2)
        for k in range(2):
            if qalf[j,k] != 0:
                vf[:,k,j] = np.divide(flux[:,k,j], naf*area[j]*qalf[j,k],
                                      out=np.zeros_like(naf), where=naf!=0)
    result = np.zeros((density.shape[0], 2, nci))
    for i, (start, count) in enumerate(ptr[:nci]):
        for j in range(2):
            weight_total=0.
            for k in range(start-1,start-1+count):
                result[:,j,i] += vf[:,j,faces[k]]*weights[j][k]
                weight_total += weights[j][k]
            if weight_total:
                result[:,j,i] /= weight_total
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('run', type=Path)
    p.add_argument('--geometry', type=Path)
    p.add_argument('--state', type=Path)
    args = p.parse_args()
    geo_path = args.geometry or args.run/'b2fgmtry'
    if not geo_path.exists():
        geo_path = args.run.parent/'baserun'/'b2fgmtry'
    state_path = args.state or args.run/'b2fstate'
    sim = load_solps_from_raw_output(args.run, mesh_file_path=geo_path, b2_state_file_path=state_path)
    style = sim.mesh.face_geometry.density_style
    mesh, geo = load_wide_grid_mesh(geo_path, style)
    st = read_blocks(state_path, {'ncv,nfc,ns','ua','na','fna'})
    ncv,nfc,ns = array(st,'ncv,nfc,ns',(3,))
    density = array(st,'na',(ncv,ns)).T
    fna = array(st,'fna',(nfc,2,ns)).transpose(2,1,0)
    b = sim.b_field_cylindrical
    ua = array(st,'ua',(ncv,ns))[:mesh.nci].T
    manufactured = (np.random.default_rng(1).normal(size=fna.shape)*1.e4*
                    mesh.face_geometry.face_density(density)[:,None,:]*
                    mesh.face_geometry.projected_area.T[None,:,:])
    for name, flux in [('saved',fna),('manufactured',manufactured)]:
        reference = scalar_reference(mesh, geo, density, flux, style)
        result = mesh.face_geometry.reconstruct(density,flux[:,0],flux[:,1])
        np.testing.assert_allclose(result,reference,rtol=1e-12,atol=1e-8)
        print('{} face-to-cell maximum absolute error: {:.6g} m/s'.format(name,np.max(np.abs(result-reference))))
    ion = np.asarray([sp[1] > 0 for sp in sim.species_list])
    actual_ua = (sim.velocities_cylindrical[ion]*b).sum(1)/np.linalg.norm(b,axis=0)
    np.testing.assert_allclose(actual_ua,ua[ion],rtol=1e-12,atol=1e-8)
    print('Ion parallel velocity maximum error: {:.6g} m/s'.format(np.max(abs(actual_ua-ua[ion]))))
    assert np.isfinite(sim.velocities_cylindrical).all()
    assert sim.create_plasma() is not None
    print('Cells:',mesh.nci,'; triangle cells:',sum(len(p)==3 for p in mesh.polygons))
    print('Reconstruction:',sim.velocity_reconstruction)
    print('Passed.')


if __name__=='__main__':
    main()
