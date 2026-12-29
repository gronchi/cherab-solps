"""Wide Grid tests; no external data or ADAS installation needed."""
import contextlib
import io
import pickle
import tempfile
import unittest
import warnings
from pathlib import Path

import numpy as np
from scipy.constants import elementary_charge
from scipy.io import netcdf_file
from cherab.solps import (SOLPSSimulation, WideGridMesh, load_solps_from_raw_output,
                          load_solps_from_balance)
from cherab.solps.b2.wide_grid import read_blocks, is_wide_grid
from cherab.solps.plot import create_polygon_polycollection, create_triangle_polycollection
from cherab.solps.wide_grid_mesh import triangulate_polygon
from cherab.solps.formats import _common
from cherab.solps.solps_plasma import eirene_flux_to_velocity
from cherab.solps.tests.test_mesh import create_test_mesh


class AtomicDataForTest:
    def wavelength(self, *args):
        return 656.1


def _write_blocks(path, blocks):
    with path.open('w') as f:
        f.write('VERSION03.002.001 synthetic test\n')
        for name, values in blocks.items():
            values=np.asarray(values)
            kind='int' if values.dtype.kind in 'iu' else 'real'
            f.write('*cf: {} {} {}\n'.format(kind,values.size,name))
            f.write(' '.join(str(v) for v in values.ravel(order='F'))+'\n')


def create_wide_grid_files(tmp_path):
    """Writes raw files of a simulation with three physical cells and a guard cell."""
    # Three physical cells: triangle, quad and a concave pentagon.
    vertices=np.array([[1,0],[2,0],[1,1], [2.2,0],[3.2,0],[3.2,1],[2.2,1],
                       [3.5,0],[4.5,0],[4.5,1],[4,.4],[3.5,1]],float)
    polygons=[np.array([0,1,2]),np.array([3,4,5,6]),np.array([7,8,9,10,11])]
    edges=[]; face_ids=[]; offsets=[]; cvvx=[]
    for p in polygons:
        offsets.append((len(cvvx)+1,len(p)));cvvx.extend(p+1)
        faces=[]
        for a,b in zip(p,np.roll(p,-1)):
            edges.append((a+1,b+1));faces.append(len(edges))
        face_ids.extend(faces)
    offsets.append((len(cvvx)+1,0))  # fourth cell is a guard
    nci,ncv,nfc,nvx,ns=3,4,len(edges),len(vertices),2
    geo={
        'nCi,nCg,nCv,nFc,nVx,nFs,nFt':[nci,1,ncv,nfc,nvx,0,0],
        'isymm':[1], 'cvVxP':offsets,'cvVx':cvvx,'cvFcP':offsets,'cvFc':face_ids,
        'fcVx':edges,'vxX':vertices[:,0],'vxY':vertices[:,1],
        'cvVol':[1.,2.,3.,999.], 'cvX':[1.3,2.7,4.,99.], 'cvY':[.3,.5,.3,99.],
        'cvBb':np.tile([1.2,0.,1.6,2.],(ncv,1)),
        'cvEb':np.tile([.6,0.,.8],(ncv,1)),
    }
    state={'nCv,nFc,ns':[ncv,nfc,ns], 'zn':[1,1],'am':[2.,2.],
           'zamin':[0,1],'zamax':[0,1],'ne':[10.,20.,30.,999.],
           'te':elementary_charge*np.array([1.,2.,3.,999.]),
           'ti':elementary_charge*np.array([2.,4.,6.,999.]),
           'na':np.array([[1.,10.],[2.,20.],[3.,30.],[999.,999.]]),
           'ua':np.array([[0.,10.],[0.,20.],[0.,30.],[999.,999.]])}
    _write_blocks(tmp_path/'b2fgmtry',geo);_write_blocks(tmp_path/'b2fstate',state)
    _write_blocks(tmp_path/'b2fplasmf',{'nCv,nFc,ns':[ncv,nfc,ns],
                'rqrad':np.array([[1.,2.],[2.,3.],[3.,4.],[999.,999.]]),
                'rqbrm':np.zeros((ncv,ns))})
    return tmp_path,geo,state,vertices,polygons


def _add_face_data(geo, state):
    """Manufactured uniform native face flow with negative projected areas,
    unequal guard density, variable polygon counts and unequal weights."""
    ncv,nfc,ns = state['nCv,nFc,ns']
    parents=np.repeat(np.arange(3),[3,4,5])
    geo['fcCv'] = np.column_stack([parents+1, np.full(nfc,ncv)])
    geo['fcS'] = np.arange(1,nfc+1,dtype=float)
    geo['fcQalf'] = np.tile([.6,.8],(nfc,1))*np.where(np.arange(nfc)%2,1.,-1.)[:,None]
    geo['intcellP'] = np.linspace(.1,1.,nfc)
    geo['intcellR'] = np.linspace(1.,.1,nfc)
    volume=np.asarray(geo['cvVol'])
    den=(state['na'][parents]*volume[-1]+state['na'][-1]*volume[parents,None])/(volume[-1]+volume[parents,None])
    # Velocity target (poloidal, radial) per species, identical at all faces.
    velocity=np.array([[1.5,2.5],[3.,-4.]])
    state['fna'] = (geo['fcS'][:,None,None]*geo['fcQalf'][:,:,None]*
                    den[:,None,:]*velocity[None,:,:])
    # Test electrons with their own flow and independently supplied ue.
    ne=np.asarray(state['ne'])
    nef=(ne[parents]*volume[-1]+ne[-1]*volume[parents])/(volume[-1]+volume[parents])
    state['fne']=geo['fcS'][:,None]*geo['fcQalf']*nef[:,None]*np.array([2.,5.])
    state['ue']=np.array([10.,20.,30.,0.])


def _background(path):
    lines = ['* EIRENE PLASMA FILE', '*', '*** MISC PLASMA DATA', '*', '*', '*', '4 3 12']
    for i in range(1, 4):
        lines.append(f'{i} {i} {10*i} 1.2 0 1.6 0 0 0 0 0 0 1 0 0 1')
    lines += ['*** ION #1 PLASMA DATA', '*', '*', '*', '2 1 1', '3']
    lines += [f'{i} {2*i} {10*i} {6*i} 3 {8*i}' for i in range(1, 4)]
    (path/'fort.31').write_text('\n'.join(lines) + '\n')
    return lines


def _write_fort44(path):
    fields={'dab2':[11.,22.,33.,999.], 'tab2':elementary_charge*np.array([.1,.2,.3,999.]),
            'dmb2':[1.,2.,3.,999.],'tmb2':elementary_charge*np.array([.5,.6,.7,999.]),
            'pfluxa':[4.,5.,6.,999.], 'rfluxa':[7.,8.,9.,999.], 'emiss':[10.,20.,30.,999.],
            'emissmol':[1.,2.,3.,999.], 'eneutrad':[-1.,-2.,-3.,999.]}
    with (path/'fort.44').open('w') as f:
        f.write('4 20260128 version\n1 1 0 1\nD\nD2\n')
        for k,v in fields.items():
            f.write('*eirene data field {} with size {}\n{}\n'.format(k,len(v),' '.join(str(x) for x in v)))
        f.write('77 6 6\n')  # unlabelled wall dimensions after a data block


class TestWideGrid(unittest.TestCase):
    """
    Test Wide Grid mesh, loading of Wide Grid simulations and velocity reconstruction.
    """

    def create_directory(self):
        """Creates a temporary directory, which is removed after the test."""
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        return Path(directory.name)

    def test_raw_loader_and_interpolators(self):
        path,geo,state,vertices,polygons= create_wide_grid_files(self.create_directory())
        assert is_wide_grid(path/'b2fgmtry')
        with self.assertWarnsRegex(RuntimeWarning, 'field-parallel'):
            s=load_solps_from_raw_output(str(path))
        m=s.mesh
        assert isinstance(m,WideGridMesh)
        assert m.grid_shape==(3,) and m.ncv==4 and m.ncg==1
        assert list(map(len,m.polygons))==[3,4,5]
        assert m.num_triangles==6
        np.testing.assert_allclose(s.electron_temperature,[1,2,3])
        np.testing.assert_allclose(s.species_density[1],[10,20,30])
        np.testing.assert_allclose(s.b_field_cylindrical, np.repeat([[1.2],[-1.6],[0.]],3,axis=1))
        np.testing.assert_allclose(s.velocities_cylindrical[1],np.array([[6,12,18],[-8,-16,-24],[0,0,0]]))
        # Test each triangle against its native parent, not merely one per polygon.
        for t,k in zip(m.triangles,m.triangle_to_cell_map):
            r,z=m.vertex_coordinates[t].mean(axis=0)
            assert s.inside_mesh(r,z)==1
            assert s.electron_density_f2d(r,z)==s.electron_density[k]
            np.testing.assert_allclose(s.electron_temperature_f3d(r,0,z), s.electron_temperature[k])
            np.testing.assert_allclose(s.b_field_cylindrical_f2d(r,z).y, -1.6)
        assert s.inside_mesh(4.,.9)==0  # notch in the concave pentagon
        assert s.electron_density_f2d(99,99)==0  # no guard cells
        s.electron_density[0]=77.
        assert s.electron_density_f2d(1.1,.1)==77.
        np.testing.assert_allclose(s.total_radiation*m.vol,[3.,5.,7.])
        assert s.create_plasma() is not None
        reloaded=pickle.loads(pickle.dumps(s))
        assert reloaded.electron_density_f2d(1.1,.1)==77.
        assert len(create_polygon_polycollection(m,s.electron_density).get_paths())==3
        np.testing.assert_allclose(create_triangle_polycollection(m,s.electron_density).get_array(),s.electron_density[m.triangle_to_cell_map])
        with self.assertRaises(ValueError): s.electron_density=[1,2,3,4]
        np.testing.assert_allclose(s.b_field, [[1.2]*3, [0.]*3, [1.6]*3])
        s.b_field = np.zeros((3, 3))
        np.testing.assert_array_equal(s.b_field_cylindrical, np.zeros((3, 3)))

    def test_kinetic_neutrals(self):
        path,*_= create_wide_grid_files(self.create_directory())
        _write_fort44(path)
        with self.assertWarns(RuntimeWarning): s=load_solps_from_raw_output(str(path),atomic_data=AtomicDataForTest())
        np.testing.assert_allclose(s.species_density[0],[11,22,33])
        np.testing.assert_allclose(s.neutral_temperature,[[.1,.2,.3]])
        np.testing.assert_allclose(s.eirene_simulation.dm,[[1,2,3]])
        np.testing.assert_allclose(s.eirene_simulation.ppa,[[4,5,6]])
        np.testing.assert_allclose(s.velocities_cylindrical[0],
                                   [[4/11, 5/22, 6/33], [0,0,0], [7/11, 8/22, 9/33]])
        assert s.velocity_reconstruction['eirene_neutrals']=='poloidal_plane_only'
        with self.assertWarns(RuntimeWarning):
            full=load_solps_from_raw_output(str(path),atomic_data=AtomicDataForTest(),
                                            eirene_toroidal_flux=np.array([[11.,44.,99.]]))
        np.testing.assert_allclose(full.velocities_cylindrical[0,1],[-1,-2,-3])
        assert full.velocity_reconstruction['eirene_neutrals']=='three_flux_moments'
        assert pickle.loads(pickle.dumps(full)).velocity_reconstruction==full.velocity_reconstruction
        with (path/'fort.44').open('a') as f:
            f.write('*eirene data field tfluxa with size 4\n11 44 99 999\n')
        with self.assertWarnsRegex(RuntimeWarning, 'field-parallel'):
            from_file=load_solps_from_raw_output(path,atomic_data=AtomicDataForTest())
        np.testing.assert_allclose(from_file.velocities_cylindrical,full.velocities_cylindrical)
        np.testing.assert_allclose(from_file.eirene_simulation.tpa,[[11,44,99]])
        np.testing.assert_allclose(s.total_radiation*s.mesh.vol,[4.,7.,10.])
        assert np.all(s.halpha_total_radiation>s.halpha_mol_radiation)
        assert pickle.loads(pickle.dumps(s)).eirene_simulation.nci==3

    def test_missing_ion_velocity(self):
        """Ions without velocity data must not be reported as ions at rest."""
        path,_,state,*_= create_wide_grid_files(self.create_directory())
        del state['ua']
        _write_blocks(path/'b2fstate',state)
        _write_fort44(path)
        with self.assertWarnsRegex(RuntimeWarning, 'velocities of ions are not available'):
            sim=load_solps_from_raw_output(str(path),atomic_data=AtomicDataForTest())
        assert np.any(sim.velocities_cylindrical[0]) and not np.any(sim.velocities_cylindrical[1])
        assert sim.velocity_reconstruction['unavailable_species']==[1]

        def plasma_output(sim):
            output=io.StringIO()
            with contextlib.redirect_stdout(output):
                sim.create_plasma()
            return output.getvalue()

        message="No velocity data available for species deuterium 1+"
        assert message in plasma_output(sim)
        assert message in plasma_output(pickle.loads(pickle.dumps(sim)))
        # no warning after the velocity is assigned
        velocities=sim.velocities_cylindrical.copy()
        velocities[1]=100.
        sim.velocities_cylindrical=velocities
        assert message not in plasma_output(sim)

    def test_native_balance(self):
        for with_face_geometry in [False,True]:
            with self.subTest(with_face_geometry=with_face_geometry):
                path,geo,st,*_= create_wide_grid_files(self.create_directory())
                if with_face_geometry:
                    _add_face_data(geo,st)
                    _write_blocks(path/'b2fgmtry',geo)
                    _write_blocks(path/'b2fstate',st)
                file=path/'balance.nc';nci,ncv,nfc,nvx,ns=3,4,12,12,2
                with netcdf_file(file,'w') as f:
                    for k,n in {'nCi':nci,'nCv':ncv,'nFc':nfc,'nVx':nvx,'ns':ns,'nCmxVx':12,'nCmxFc':12,'2':2,'3':3,'4':4,'speclng':13}.items():
                        f.createDimension(k,n)
                    def var(k,dims,data,kind='d'):
                        f.createVariable(k,kind,dims)[:]=np.asarray(data)
                    for k,ds in {'cvVxP':('2','nCv'),'cvFcP':('2','nCv'),'fcVx':('2','nFc'),
                                 'cvVx':('nCmxVx',),'cvFc':('nCmxFc',)}.items():
                        var(k,ds,np.asarray(geo[k]).T,'i')
                    for k,ds in {'vxX':('nVx',),'vxY':('nVx',),'cvVol':('nCv',),'cvX':('nCv',),'cvY':('nCv',),
                                 'cvBb':('4','nCv'),'cvEb':('3','nCv')}.items(): var(k,ds,np.asarray(geo[k]).T)
                    for k in ('ne','te','ti'): var(k,('nCv',),st[k])
                    for k in ('na','ua'):var(k,('ns','nCv'),np.asarray(st[k]).T)
                    if with_face_geometry:
                        # The WG balance schema writes fna_tot but not intcellP/R.
                        var('fcCv',('2','nFc'),geo['fcCv'].T,'i')
                        var('fcS',('nFc',),geo['fcS'])
                        var('fcQalf',('2','nFc'),geo['fcQalf'].T)
                        var('vaecrb', ('ns','2','nFc'), np.ones((ns, 2, nfc)))
                        var('wadia', ('ns','2','nFc'), np.zeros((ns, 2, nfc)))
                        var('fna_tot',('ns','2','nFc'),st['fna'].transpose(2,1,0))
                        var('fne',('2','nFc'),st['fne'].T)
                        var('ue',('nCv',),st['ue'])
                    var('am',('ns',),st['am']);var('za',('ns',),st['zamax'],'i')
                    var('species',('ns','speclng'),np.array([list(b'D0'.ljust(13)),list(b'D1+'.ljust(13))],np.uint8).view('S1'),'c')
                if with_face_geometry:
                    s=load_solps_from_balance(str(file))
                    raw=load_solps_from_raw_output(path)
                    np.testing.assert_allclose(s.velocities_cylindrical,raw.velocities_cylindrical)
                    np.testing.assert_allclose(s.electron_velocities_cylindrical,raw.electron_velocities_cylindrical)
                    bulk = load_solps_from_balance(str(file), velocity_mode='bulk')
                    np.testing.assert_allclose(bulk.velocities_cylindrical[1, 1], [-7.25, -15.25, -23.25])
                    _background(path)
                    bg = load_solps_from_balance(str(file), velocity_mode='eirene', eirene_fort31_file_path=path/'fort.31')
                    np.testing.assert_allclose(bg.velocities_cylindrical[1, 1], [-8., -16., -24.])
                    with self.assertRaisesRegex(ValueError, 'explicit'):
                        load_solps_from_balance(str(file), velocity_mode='eirene')
                    with netcdf_file(file, 'a') as f:
                        f.createDimension('natm', 1)
                        f.createDimension('nstra', 2)
                        var('dab2', ('natm','nCv'), [[4.,5.,6.,0.]])
                        var('tab2', ('natm','nCv'), elementary_charge*np.array([[2.,3.,4.,0.]]))
                        for k in ('pfluxa','rfluxa','tfluxa'):
                            var(k, ('natm','nCv'), [[4.,10.,18.,0.]])
                        var('b2stel_rqrad_bal', ('ns','nCv'), -np.ones((2,4)))
                        var('b2stel_rqbrm_bal', ('ns','nCv'), -np.ones((2,4)))
                        var('b2stel_she_bal', ('ns','nCv'), -3*np.ones((2,4)))
                        var('eirene_mc_eael_she_bal', ('nstra','nCv'), -4*np.ones((2,4)))
                        source = np.zeros((2,2,4))
                        source[:,1,:] = 1.e18
                        var('eirene_mc_papl_sna_bal', ('nstra','ns','nCv'), source)
                    with warnings.catch_warnings(record=True) as caught:
                        warnings.simplefilter('always')
                        coupled = load_solps_from_balance(str(file))
                    assert any('Missing coupled' in str(w.message) for w in caught)
                    assert coupled.total_radiation is None
                    np.testing.assert_allclose(coupled.neutral_temperature, [[2,3,4]])
                    np.testing.assert_allclose(coupled.velocities_cylindrical[0,1], [-1,-2,-3])
                    with self.assertWarns(RuntimeWarning):
                        estimated = load_solps_from_balance(str(file), balance_radiation='legacy')
                    np.testing.assert_allclose(estimated.total_radiation*estimated.mesh.vol,
                                               14-2.e18*13.605693123*elementary_charge)
                    with netcdf_file(file, 'a') as f:
                        var('eneutrad', ('natm','nCv'), -np.ones((1,4)))
                    with self.assertWarnsRegex(RuntimeWarning, 'neutral species'):
                        direct = load_solps_from_balance(str(file))
                    np.testing.assert_allclose(direct.total_radiation*direct.mesh.vol, 5.)
                    assert pickle.loads(pickle.dumps(direct)).balance_metadata == direct.balance_metadata
                    # balance.nc has no symmetry flag, it must be checked in b2fgmtry
                    _write_blocks(path/'b2fgmtry',{**geo,'isymm':[0]})
                    with self.assertRaisesRegex(NotImplementedError, 'axisymmetric'):
                        load_solps_from_balance(str(file))
                    counts='nCi,nCg,nCv,nFc,nVx,nFs,nFt'
                    _write_blocks(path/'b2fgmtry',{**geo,counts:[nci,1,ncv,nfc+1,nvx,0,0]})
                    with self.assertRaisesRegex(ValueError, 'do not match: nfc'):
                        load_solps_from_balance(str(file))
                    geo['fcQalf'][0,0]*=-1
                    _write_blocks(path/'b2fgmtry',geo)
                    with self.assertRaisesRegex(ValueError, 'do not match'):
                        load_solps_from_balance(str(file))
                else:
                    with self.assertWarns(RuntimeWarning):s=load_solps_from_balance(str(file))
                assert s.mesh.grid_shape==(3,)
                np.testing.assert_allclose(s.electron_temperature,[1,2,3])
                np.testing.assert_allclose(s.species_density[1],[10,20,30])
                assert s.create_plasma() is not None

    def test_bad_count_and_geometry(self):
        tmp_path = self.create_directory()
        path=tmp_path/'bad'
        path.write_text('VERSION\n*cf: real 2 te\n1\n')
        with self.assertRaisesRegex(ValueError, 'declares 2'):read_blocks(path)
        vertices=np.array([[1,0],[2,1],[1,1],[2,0]],float)
        with self.assertRaises(ValueError):triangulate_polygon(vertices,[0,1,2,3])

    def test_face_velocity_and_electron_reconstruction(self):
        path,geo,state,*_= create_wide_grid_files(self.create_directory())
        _add_face_data(geo,state)
        _write_blocks(path/'b2fgmtry',geo)
        _write_blocks(path/'b2fstate',state)
        s=load_solps_from_raw_output(path)
        assert s.velocity_reconstruction['b2_species']=='intflux_face_velocity_plus_ua'
        assert s.velocity_reconstruction['electrons']=='intflux_face_velocity_plus_ue'
        np.testing.assert_allclose(s.velocities_cylindrical[1],
                                   [[2.5]*3,[(u-.6*2.5)/-.8 for u in (10,20,30)],[-4.]*3])
        np.testing.assert_allclose(s.velocities_cylindrical[0],[[1.5]*3,[1.125]*3,[3.]*3])
        np.testing.assert_allclose(s.electron_velocities_cylindrical,
                                   [[2.]*3,[(u-.6*2)/-.8 for u in (10,20,30)],[5.]*3])
        assert s.create_plasma() is not None
        p=pickle.loads(pickle.dumps(s))
        np.testing.assert_allclose(p.velocities_cylindrical,s.velocities_cylindrical)
        assert p.velocity_reconstruction==s.velocity_reconstruction
        # Verify an explicit override and b2mn.dat selection of arithmetic density.
        mean=s.mesh.face_geometry.face_density(np.asarray(state['na']).T)
        (path/'b2mn.dat').write_text("'b2mndr_fcVol_style' '1'\n")
        s2=load_solps_from_raw_output(path)
        assert s2.velocity_reconstruction['face_density_style']==1
        assert not np.allclose(mean,s2.mesh.face_geometry.face_density(np.asarray(state['na']).T))
        s3=load_solps_from_raw_output(path,wide_grid_face_density=0)
        np.testing.assert_allclose(s.velocities_cylindrical,s3.velocities_cylindrical)

    def test_toroidal_sign_reversal(self):
        path,geo,state,*_= create_wide_grid_files(self.create_directory())
        _add_face_data(geo,state)
        # B_z sign flips native radial basis and Cherab phi direction.
        geo['cvEb'][:,2]*=-1
        geo['cvBb'][:,2]*=-1
        # fcQalf convention includes the field sign in second component.
        geo['fcQalf'][:,1]*=-1
        state['fna'][:,1,:]*=-1
        state['fne'][:,1]*=-1
        _write_blocks(path/'b2fgmtry',geo)
        _write_blocks(path/'b2fstate',state)
        s=load_solps_from_raw_output(path)
        np.testing.assert_allclose(s.velocities_cylindrical[1],
                                   [[2.5]*3,[(u-.6*2.5)/.8 for u in (10,20,30)],[4.]*3])
        np.testing.assert_allclose(s.electron_velocities_cylindrical[2],[-5.]*3)

    def test_bulk_drifts_and_sign(self):
        for sign in [-1, 1]:
            with self.subTest(sign=sign):
                path, geo, state, *_ = create_wide_grid_files(self.create_directory())
                _add_face_data(geo, state)
                geo['cvEb'][:, 2] *= sign
                state['ua'][0, 1] *= -1
                for key, speeds in [('vaecrb', [2., 5.]), ('wadia', [1., -3.])]:
                    state[key] = np.zeros((12, 2, 2))
                    state[key][:, :, 1] = speeds
                _write_blocks(path/'b2fgmtry', geo)
                _write_blocks(path/'b2fstate', state)
                original = load_solps_from_raw_output(path)
                sim = load_solps_from_raw_output(path, velocity_mode='bulk')
                v = sim.velocities_cylindrical
                a = state['ua'][:3, 1]
                np.testing.assert_allclose(v[1, 0], .6*a+3)
                np.testing.assert_allclose(v[1, 1], -sign*(.8*a-3*.6/.8))
                np.testing.assert_allclose(v[1, 2], sign*2)
                np.testing.assert_array_equal(v[0], original.velocities_cylindrical[0])
                np.testing.assert_array_equal(sim.electron_velocities_cylindrical, original.electron_velocities_cylindrical)
                assert sim.velocity_reconstruction['max_parallel_residual_m_s'] < 1.e-12
                assert pickle.loads(pickle.dumps(sim)).velocity_reconstruction == sim.velocity_reconstruction
                extra = np.zeros((1, 3, 3))
                extra[:, 2] = 1
                exb = load_solps_from_raw_output(path, velocity_mode='bulk', bulk_drifts=('vaecrb',),
                                                bulk_perpendicular_velocity=extra)
                np.testing.assert_allclose(exb.velocities_cylindrical[1, 2], 5*sign+1)
                extra[:, 1] = 1
                with self.assertRaisesRegex(ValueError, 'perpendicular'):
                    load_solps_from_raw_output(path, velocity_mode='bulk', bulk_perpendicular_velocity=extra)

    def test_bulk_validation(self):
        path, geo, state, *_ = create_wide_grid_files(self.create_directory())
        _add_face_data(geo, state)
        _write_blocks(path/'b2fgmtry', geo)
        _write_blocks(path/'b2fstate', state)
        sim = load_solps_from_raw_output(path, velocity_mode='bulk', bulk_drifts=())
        np.testing.assert_allclose(sim.velocities_cylindrical[1, 1], [-8., -16., -24.])
        for kwargs, error in [
            (dict(velocity_mode='bulk'), 'vaecrb'),
            (dict(velocity_mode='bulk', bulk_drifts=('wadia', 'wadia')), 'Duplicate'),
            (dict(velocity_mode='bulk', bulk_drifts=('fna',)), 'bulk_drifts'),
            (dict(bulk_drifts=()), 'require'),
            (dict(velocity_mode='unknown'), 'velocity_mode'),
            (dict(eirene_fort31_file_path='other'), 'requires'),
        ]:
            with self.assertRaisesRegex(ValueError, error):
                load_solps_from_raw_output(path, **kwargs)
        with self.assertRaises(FileNotFoundError):
            load_solps_from_raw_output(path, velocity_mode='eirene')

    def test_ion_export_matching(self):
        path, geo, state, *_ = create_wide_grid_files(self.create_directory())
        _add_face_data(geo, state)
        _write_blocks(path/'b2fgmtry', geo)
        _write_blocks(path/'b2fstate', state)
        lines = _background(path)
        sim = load_solps_from_raw_output(path, velocity_mode='eirene')
        np.testing.assert_allclose(sim.velocities_cylindrical[1], [[6, 12, 18], [-8, -16, -24], [3, 3, 3]])
        assert sim.create_plasma() is not None
        for j, value in [(6, '4 3 13'), (7, lines[7].replace('1.6', '-1.6')),
                         (14, '3 1 1'), (-1, '2 6 30 18 3 24'), (-1, '3 6 29 18 3 24'),
                         (-1, '3 6 30 18 3 nan')]:
            bad = lines.copy()
            bad[j] = value
            (path/'fort.31').write_text('\n'.join(bad))
            with self.assertRaisesRegex(ValueError, 'fort.31'):
                load_solps_from_raw_output(path, velocity_mode='eirene')
        lines[-1] = '3 6 30 18 3 -24'
        (path/'fort.31').write_text('\n'.join(lines))
        with self.assertWarnsRegex(RuntimeWarning, 'projection differs'):
            sim = load_solps_from_raw_output(path, velocity_mode='eirene')
        assert sim.velocities_cylindrical[1, 1, -1] == 24
        np.testing.assert_allclose(sim.velocity_reconstruction['max_parallel_residual_m_s'], 38.4)

    def test_reordered_ion_export(self):
        path, geo, st, *_ = create_wide_grid_files(self.create_directory())
        # Tritium is the first ion in the export, the last in the B2 state.
        st['nCv,nFc,ns'][-1] = 3
        for key, value in [('zn', 1), ('am', 3.), ('zamin', 1), ('zamax', 1)]:
            st[key].append(value)
        st['na'] = np.column_stack((st['na'], [4., 5., 6., 999.]))
        st['ua'] = np.column_stack((st['ua'], [-10., -20., -30., 999.]))
        st['ne'] = [14., 25., 36., 999.]
        _write_blocks(path/'b2fstate', st)
        (path/'b2fplasmf').unlink()
        lines = _background(path)
        for i in range(1, 4):
            row = lines[6+i].split()
            row[2] = str(st['ne'][i-1])
            lines[6+i] = ' '.join(row)
        second = lines[10:]
        second[0] = '*** ION #2 PLASMA DATA'
        lines[14] = '3 1 1'
        lines[-3:] = [f'{i} {2*i} {3+i} {-6*i} 0 {-8*i}' for i in range(1, 4)]
        (path/'fort.31').write_text('\n'.join(lines+second))
        with self.assertWarnsRegex(RuntimeWarning, 'fluid-neutral'):
            sim = load_solps_from_raw_output(path, velocity_mode='eirene')
        np.testing.assert_allclose(sim.velocities_cylindrical[1:, 1], [[-8,-16,-24],[8,16,24]])

    def test_bulk_singular_field(self):
        path, geo, st, *_ = create_wide_grid_files(self.create_directory())
        _add_face_data(geo, st)
        geo['cvEb'][:, :] = [1., 0., 0.]
        st['vaecrb'] = np.ones((12, 2, 2))
        del st['fna'], st['fne'], st['ue']
        _write_blocks(path/'b2fgmtry', geo)
        _write_blocks(path/'b2fstate', st)
        with self.assertWarnsRegex(RuntimeWarning, 'fluid-neutral'):
            with self.assertRaisesRegex(ValueError, 'toroidal field'):
                load_solps_from_raw_output(path, velocity_mode='bulk', bulk_drifts=('vaecrb',))
        with self.assertWarnsRegex(RuntimeWarning, 'fluid-neutral'):
            sim = load_solps_from_raw_output(path, velocity_mode='bulk', bulk_drifts=())
        np.testing.assert_allclose(sim.velocities_cylindrical[1, 0], [10,20,30])

    def test_wg_basis_and_conversions(self):
        for sign in [-1, 1]:
            with self.subTest(sign=sign):
                path, geo, st, *_ = create_wide_grid_files(self.create_directory())
                _add_face_data(geo, st)
                geo['cvEb'][:] = [.36, .48, sign*.8]
                _write_blocks(path/'b2fgmtry', geo)
                _write_blocks(path/'b2fstate', st)
                sim = load_solps_from_raw_output(path)
                m = sim.mesh
                np.testing.assert_allclose(m.poloidal_basis_vector, [[.6]*3, [.8]*3])
                np.testing.assert_allclose(m.radial_basis_vector, [[-.8*sign]*3, [.6*sign]*3])
                np.testing.assert_allclose(sim.b_field, [[1.2]*3, [0]*3, [1.6*sign]*3], atol=1e-14)
                np.testing.assert_allclose(sim.velocities[1, :2], [[2.5]*3, [-4.]*3])
                np.testing.assert_allclose(sim.electron_velocities[:2], [[2.]*3, [5.]*3])
                for attr in ('velocities', 'electron_velocities', 'b_field'):
                    xyz = getattr(sim, attr+'_cylindrical').copy()
                    setattr(sim, attr, getattr(sim, attr).copy())
                    np.testing.assert_allclose(getattr(sim, attr+'_cylindrical'), xyz, atol=1e-13)
                assert len(m.boundary_faces) == 12
                np.testing.assert_array_equal(m.guard_cells, [3])
                np.testing.assert_array_equal(m.face_areas, geo['fcS'])
                np.testing.assert_array_equal(m.face_cells, geo['fcCv']-1)
                for f, nb in zip(m.cell_faces, m.cell_neighbors):
                    np.testing.assert_array_equal(nb, np.full(len(f), 3))
                with self.assertRaises(ValueError):
                    m.to_poloidal(np.ones((3, 2)))

    def test_wg_topology_without_native_faces(self):
        # Opposite windings, shared vertical edge. Nontrivial native cell IDs.
        mesh = WideGridMesh([[1,0],[2,0],[2,1],[1,1],[3,0]],
                            [[0,1,2,3],[1,2,4]], [1.,1.], cell_ids=[2,0], ncv=3)
        assert mesh.nfc == 6
        shared = mesh.cell_faces[0][1]
        np.testing.assert_array_equal(mesh.face_cells[shared], [2,0])
        np.testing.assert_array_equal(mesh.cell_neighbors[0], [-1,0,-1,-1])
        np.testing.assert_array_equal(mesh.cell_neighbors[1], [2,-1,-1])
        np.testing.assert_allclose(mesh.face_normals[shared], [1.,0.])
        np.testing.assert_allclose(mesh.face_areas[shared], 4*np.pi)
        assert len(mesh.boundary_faces) == 5
        np.testing.assert_array_equal(mesh.guard_cells, [1])
        np.testing.assert_array_equal(mesh.cell_vertices[1], [1,2,4])
        np.testing.assert_allclose(mesh.r[1], [2.,2.,3.])
        np.testing.assert_allclose(mesh.z[1], [0.,1.,0.])
        with self.assertRaisesRegex(ValueError, 'basis'):
            mesh.to_cartesian(np.ones((2,2)))
        with self.assertRaisesRegex(ValueError, 'Non-manifold'):
            WideGridMesh([[1,0],[2,0],[2,1],[1,1],[3,0]],
                         [[0,1,2,3],[1,2,4],[1,2,4]], [1.,1.,1.])

    def test_wg_flux_policy(self):
        tmp_path = self.create_directory()
        from cherab.solps.formats.wide_grid_balance import particle_flux
        shape = (2, 2, 4)
        with netcdf_file(tmp_path/'parts.nc', 'w') as f:
            for dim, size in zip(('ns','2','nFc'), shape):
                f.createDimension(dim, size)
            def store(name, x):
                f.createVariable('fna_'+name, 'd', ('ns','2','nFc'))[:] = x
            for k in ('pll','pinch','ch','nanom','panom'):
                store(k, 1.)
            store('ecrb', 0.)
            with self.assertRaisesRegex(ValueError, 'Incomplete'):
                particle_flux(f.variables, shape, 'components')
            store('dia', 0.)
            with self.assertWarnsRegex(RuntimeWarning, 'estimate'):
                est, info = particle_flux(f.variables, shape, 'auto')
            np.testing.assert_array_equal(est, np.full(shape,5.))
            assert info['flux_source'] == 'component_estimate'
            f.variables['fna_ecrb'][:] = 3.
            store('drift', 3.)
            store('pschused', -6.)
            with self.assertWarnsRegex(RuntimeWarning, 'Drift'):
                assert particle_flux(f.variables, shape, 'auto')[0] is None
            with self.assertWarnsRegex(RuntimeWarning, 'estimate'):
                np.testing.assert_allclose(particle_flux(f.variables, shape, 'components')[0], 8.)
            store('tot', 10.)
            total, info = particle_flux(f.variables, shape, 'auto')
            np.testing.assert_allclose(total, 10.)
            np.testing.assert_allclose(info['component_relative_l2'], .2)

    def test_wg_nonphysical_speed_report(self):
        path, geo, st, *_ = create_wide_grid_files(self.create_directory())
        _add_face_data(geo, st)
        st['fna'][:3, 0, 0] *= 1.e10
        _write_blocks(path/'b2fgmtry', geo)
        _write_blocks(path/'b2fstate', st)
        with self.assertWarnsRegex(RuntimeWarning, 'above c'):
            sim = load_solps_from_raw_output(path)
        assert sim.velocity_reconstruction['invalid_speed_cell_ids'] == {0: [0]}
        assert sim.velocities[0, 0, 0] > 3.e8

    def test_array_memory_layout(self):
        """Fortran-ordered, non-contiguous and read-only arrays must be accepted, C-contiguous arrays must be shared."""
        path, geo, state, *_ = create_wide_grid_files(self.create_directory())
        _add_face_data(geo, state)
        _write_blocks(path/'b2fgmtry', geo)
        _write_blocks(path/'b2fstate', state)
        sim = load_solps_from_raw_output(path)
        r, z = sim.mesh.cr[1], sim.mesh.cz[1]
        for name, shape in {'electron_density': (), 'species_density': (2,), 'b_field_cylindrical': (3,),
                            'velocities_cylindrical': (2, 3), 'b_field': (3,), 'velocities': (2, 3)}.items():
            values = np.random.default_rng(1).random(shape + (5,))
            read_only = values[..., 1:4].copy()
            read_only.flags.writeable = False
            for layout, array in {'slice': values[..., 1:4], 'fortran': np.asfortranarray(values[..., 1:4]),
                                  'read-only': read_only}.items():
                with self.subTest(name=name, layout=layout):
                    setattr(sim, name, array)
                    np.testing.assert_array_equal(getattr(sim, name), array)

        field = np.ones((3, 3))
        sim.b_field_cylindrical = field
        field[:, 1] = 7.
        self.assertEqual(sim.b_field_cylindrical_f2d(r, z).y, 7.)

    def test_geometry_in_baserun(self):
        """The mesh description file must be found in the baserun directory."""
        path, *_ = create_wide_grid_files(self.create_directory())
        run = path / 'run'
        (path / 'baserun').mkdir()
        run.mkdir()
        (path / 'b2fgmtry').rename(path / 'baserun' / 'b2fgmtry')
        (path / 'b2fstate').rename(run / 'b2fstate')
        with self.assertWarnsRegex(RuntimeWarning, 'field-parallel'):
            sim = load_solps_from_raw_output(run)
        self.assertIsInstance(sim.mesh, WideGridMesh)

    def test_vectors_without_basis(self):
        """Without the poloidal direction, only the cylindrical components of vectors are available."""
        mesh = WideGridMesh([[1., 0.], [2., 0.], [1., 1.]], [[0, 1, 2]], [1.])
        sim = SOLPSSimulation(mesh, [('hydrogen', 1)])
        for name in ('b_field', 'electron_velocities', 'velocities'):
            with self.subTest(name=name):
                values = np.ones((1, 3, 1) if name == 'velocities' else (3, 1))
                setattr(sim, name + '_cylindrical', values)
                self.assertIsNone(getattr(sim, name))
                np.testing.assert_array_equal(getattr(sim, name + '_cylindrical'), values)
                with self.assertRaisesRegex(ValueError, 'basis'):
                    setattr(sim, name, values)

    def test_species_across_formats(self):
        """Species must be the same in raw files and balance.nc."""
        names = np.array([list(name.ljust(5)) for name in ('D0', 'D+', 'T+', 'C6+')], dtype='S1')
        mass = [2., 2., 3., 12.]
        self.assertEqual(_common.balance_species(names, mass), _common.raw_species([1, 1, 1, 6], mass))

    def test_options_on_rectangular_grid(self):
        """Arguments that are supported on Wide Grids only must not be ignored on rectangular grids."""
        mesh = create_test_mesh()[0]
        sim = SOLPSSimulation(mesh, [('hydrogen', 0)])
        flux = np.ones((1, mesh.ny, mesh.nx))
        sim.species_density = flux
        sim.b_field_cylindrical = np.ones((3, mesh.ny, mesh.nx))
        with self.assertRaisesRegex(ValueError, 'toroidal_flux'):
            eirene_flux_to_velocity(sim, flux, flux, flux, toroidal_flux=flux)
        with self.assertRaisesRegex(ValueError, 'parallel_velocity'):
            eirene_flux_to_velocity(sim, flux, flux)


if __name__ == '__main__':
    unittest.main()
