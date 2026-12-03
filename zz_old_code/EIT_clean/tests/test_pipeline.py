from pathlib import Path
import importlib
import json
import socket
import struct
import numpy as np
import pytest
import torch
from eit.evaluation import evaluate_array,read_csv
from eit.synthetic import make_scan
from eit.reconstruction import image_reconstruction,keep_mask

@pytest.mark.parametrize('frequency',[1000,1234,5000])
def test_harmonic_amplitude_and_phase(frequency):
    data,expected=make_scan(rate=25000,frequency=frequency)
    result,metadata=evaluate_array(data,frequency)
    np.testing.assert_allclose(result[:,:,0],expected[:,:,0],atol=1e-7)
    mask=~np.eye(16,dtype=bool)
    np.testing.assert_allclose(result[:,:,1][mask],expected[:,:,1][mask],atol=1e-7)
    assert metadata['samples_per_segment'] > 0

@pytest.mark.parametrize('headers',['','header\n','header\nunits\n'])
def test_csv_header_handling(tmp_path,headers):
    data,_=make_scan()
    p=tmp_path/'EIT_0000.csv'
    p.write_text(headers)
    with p.open('a') as stream:np.savetxt(stream,data,delimiter=',')
    np.testing.assert_allclose(read_csv(p),data)

def test_bad_timestamps_and_missing_ground():
    data,_=make_scan()
    data[10,0]=data[9,0]
    with pytest.raises(ValueError,match='strictly'):evaluate_array(data,1000)
    data,_=make_scan()
    data[:,1]=1
    with pytest.raises(ValueError,match='Electrode 0'):evaluate_array(data,1000)

def test_ambiguous_ground_intervals():
    data,_=make_scan()
    second=data.copy();second[:,0]+=data[-1,0]+1/25000
    with pytest.raises(ValueError,match='2 usable'):evaluate_array(np.vstack([data,second]),1000)

def test_channel_order_validation(tmp_path):
    data,_=make_scan();p=tmp_path/'data.csv';np.savetxt(p,data,delimiter=',')
    with pytest.raises(ValueError,match='permutation'):read_csv(p,[0]*16)
    swapped=data[:,[0,2,1]+list(range(3,17))];np.savetxt(p,swapped,delimiter=',')
    fixed=read_csv(p,[1,0]+list(range(2,16)))
    np.testing.assert_allclose(fixed,data)
    with pytest.raises(ValueError,match='wrong order'):evaluate_array(swapped,1000)

def test_mask_and_normalization():
    r=image_reconstruction()
    x=np.arange(512,dtype=float).reshape(16,16,2)
    selected=[]
    for i in range(16):
        for j in range(16):
            if j not in (i,(i-1)%16,(i+1)%16):selected.append(x[i,j,0])
    expected=np.array(selected)
    expected=(expected-expected.mean())/expected.std(ddof=1)
    assert keep_mask().sum()==208
    np.testing.assert_allclose(r.norm(x).cpu().numpy().ravel(),expected,atol=1e-14)

def test_network_reference_determinism_and_buffers():
    torch.set_num_threads(2)
    r=image_reconstruction()
    x=np.arange(512,dtype=float).reshape(16,16,2)
    with pytest.raises(ValueError,match='reference'):r.run('meas',x)
    ref=np.zeros_like(x);r.run('homogeneous_image',ref);ref[:]=99
    assert np.count_nonzero(r.homogeneous_image)==0
    before={n:b.clone() for n,b in r.model.named_buffers()}
    a=r.run('meas',x);b=r.run('meas',x)
    assert a.shape==(64,64) and np.isfinite(a).all()
    np.testing.assert_array_equal(a,b)
    for n,buf in r.model.named_buffers():assert torch.equal(before[n],buf)
    with pytest.raises(ValueError,match='variance'):r.run('meas',np.zeros_like(x))
    with pytest.raises(ValueError,match='Mode'):r.run('typo',x)

def test_legacy_mode_no_running_stats_mutation():
    r=image_reconstruction(batchnorm='legacy_batch')
    r.run('homogeneous_image',np.zeros((16,16,2)))
    state={k:v.clone() for k,v in r.model.state_dict().items()}
    r.run('meas',np.arange(512).reshape(16,16,2))
    for k,v in r.model.state_dict().items():assert torch.equal(state[k],v)

def test_fc_parameter_layout():
    import importlib.util
    path=Path(__file__).parents[1]/'models/fc_experimental.py'
    spec=importlib.util.spec_from_file_location('fc',path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    m=module.load('relu')
    with torch.inference_mode():y=m(torch.zeros(1,208,dtype=torch.float64))
    assert y.shape==(1,4096) and torch.isfinite(y).all()

def test_no_hardware_access_during_import(monkeypatch):
    import serial
    def forbidden(*args,**kwargs):raise AssertionError('Hardware opened at import')
    monkeypatch.setattr(socket,'socket',forbidden);monkeypatch.setattr(serial,'Serial',forbidden)
    for mod in ['eit.drivers.HM8150','eit.drivers.MUX','eit.drivers.leveling','eit.robot.UR3',
                'eit.robot.RoboticArm','eit.robot.Class_Phantom','eit.camera','eit.evaluation_image']:
        importlib.reload(importlib.import_module(mod))

def test_fragmented_robot_packet():
    from eit.robot.UR3 import recv_bg
    payload=b'\0'*1104
    packet=struct.pack('>I',1108)+payload
    class Fragmented:
        def __init__(self,data):self.data=data
        def recv(self,n):
            chunk=self.data[:min(n,7)];self.data=self.data[len(chunk):];return chunk
    receiver=recv_bg.__new__(recv_bg);receiver.robot_socket=Fragmented(packet)
    assert receiver.my_read()==payload
    with pytest.raises(ConnectionError):receiver.my_read()
    receiver.robot_socket=Fragmented(struct.pack('>I',100))
    with pytest.raises(ValueError,match='Unsupported'):receiver.my_read()

def test_capture_cleanup_on_switch_error(monkeypatch,tmp_path):
    from eit.acquisition import capture
    calls=[]
    class Generator:
        def enable(self):calls.append('enable')
        def disable(self):calls.append('disable')
    class Mux:
        def clear(self):pass
        def select(self,*args):raise OSError('switch failed')
        def reset(self):calls.append('reset')
        def update(self):pass
    cfg=json.loads((Path(__file__).parents[1]/'config.example.json').read_text())
    with pytest.raises(OSError):capture(None,Generator(),Mux(),tmp_path/'raw.csv',cfg)
    assert calls[-2:]==['disable','reset']

def test_config_and_mock_measurement(monkeypatch,tmp_path):
    from eit import acquisition
    import eit.drivers.HM8150 as gen
    import eit.drivers.MUX as mux
    import saleae
    cfg=json.loads((Path(__file__).parents[1]/'config.example.json').read_text())
    with pytest.raises(ValueError,match='ports'):acquisition.validate_config(cfg)
    cfg['ports']={'generator':'MOCK1','mux':'MOCK2'}
    cfg['acquisition']['frequency_hz']=1000
    cfg['acquisition']['sample_rate_hz']=25000
    path=tmp_path/'config.json';path.write_text(json.dumps(cfg))
    calls=[]
    class Generator:
        def __init__(self,*a,**kw):pass
        def enable(self):calls.append('enable')
        def disable(self):calls.append('disable')
        def write(self,**kw):pass
        def close(self):calls.append('generator_closed')
    class Mux:
        def __init__(self,*a,**kw):pass
        def clear(self):pass
        def select(self,*args):pass
        def update(self):pass
        def reset(self):pass
        def close(self):calls.append('mux_closed')
    class Logic:
        index=0
        def set_active_channels(self,**kw):assert kw['analog']==list(range(16))
        def set_sample_rate(self,r):pass
        def set_num_samples(self,n):assert type(n) is int
        def capture_start(self):pass
        def is_processing_complete(self):return True
        def export_data2(self,path,**kw):
            data,_=make_scan(perturbation=self.index*0.1);self.index+=1
            np.savetxt(path,data,delimiter=',')
    monkeypatch.setattr(gen,'HM8150',Generator);monkeypatch.setattr(mux,'switch',Mux)
    monkeypatch.setattr(saleae,'Saleae',Logic)
    monkeypatch.setattr('builtins.input',lambda *a:'')
    monkeypatch.setattr(acquisition.time,'sleep',lambda t:None)
    output=tmp_path/'measurement'
    acquisition.run(path,output,2)
    meta=json.loads((output/'session.json').read_text())
    assert meta['status']=='complete' and len(meta['scans'])==2
    assert np.load(output/'Evaluation/Recon_0001.npy').shape==(64,64)
    assert 'generator_closed' in calls and 'mux_closed' in calls
    with pytest.raises(FileExistsError):acquisition.run(path,output,2)

def test_geometry_all_shapes():
    from eit.robot.Class_Phantom import Shell,Phantom_Ellipse,Phantom_Triangle,Phantom_Rectangle
    np.random.seed(17)
    shell=Shell(0.116,[0.64,0.009,0.047])
    image=np.array([])
    for cls in [Phantom_Rectangle,Phantom_Triangle,Phantom_Ellipse]:
        phantom=cls(0.008,0.01,[0.3,0.1,0.05])
        phantom.GetNewPositionPhantom(shell,image)
        assert np.isfinite(phantom.position).all()
        assert np.linalg.norm(np.array(phantom.position)-shell.Centerpoint[:2])<shell.AllowedMovingRange
        image=phantom.CurrentImage

def test_loaded_convnet_weights_preserve_every_tensor():
    from eit.reconstruction import DEFAULT_WEIGHTS
    state=torch.load(DEFAULT_WEIGHTS,map_location='cpu',weights_only=True)
    restored=image_reconstruction().model.state_dict()
    assert state.keys()==restored.keys()
    for name,tensor in state.items():
        assert torch.equal(tensor,restored[name]), name
