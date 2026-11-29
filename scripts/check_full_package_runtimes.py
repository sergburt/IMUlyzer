"""Exercise all eight packaged TAP workers on three synthetic frames only."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time
import numpy as np
from prepare_full_package import read, write, sha

PROBE = r'''
import sys,json,ctypes,os
from pathlib import Path
from ctypes import wintypes
from cervical_imu_lab.video.backends.neural_worker import run_request
run_request(Path(sys.argv[1]))
root=Path(sys.argv[2]).resolve()
mods=[]
for m in list(sys.modules.values()):
 f=getattr(m,'__file__',None)
 if f and not str(f).startswith('<'):mods.append(str(Path(f).resolve()))
bad=[f for f in mods if not Path(f).is_relative_to(root)]
k=ctypes.WinDLL('kernel32');p=ctypes.WinDLL('psapi');k.GetCurrentProcess.restype=wintypes.HANDLE
p.EnumProcessModules.argtypes=[wintypes.HANDLE,ctypes.c_void_p,wintypes.DWORD,ctypes.POINTER(wintypes.DWORD)]
p.GetModuleFileNameExW.argtypes=[wintypes.HANDLE,wintypes.HMODULE,wintypes.LPWSTR,wintypes.DWORD]
process=k.GetCurrentProcess();arr=(wintypes.HMODULE*4096)();needed=wintypes.DWORD()
assert p.EnumProcessModules(process,arr,ctypes.sizeof(arr),ctypes.byref(needed))
native=[]
for handle in arr[:needed.value//ctypes.sizeof(wintypes.HMODULE)]:
 b=ctypes.create_unicode_buffer(32768)
 if p.GetModuleFileNameExW(process,handle,b,len(b)):native.append(str(Path(b.value).resolve()))
win=Path(os.environ['SystemRoot']).resolve();defender=Path(os.environ['ProgramData'])/'Microsoft/Windows Defender/Platform'
outside=[f for f in native if not Path(f).is_relative_to(root) and not Path(f).is_relative_to(win) and not(Path(f).name.lower()=='mpoav.dll' and Path(f).is_relative_to(defender))]
report={'python':sys.version,'prefix':sys.prefix,'sys_path':sys.path,'external_python_modules':bad,'external_native_modules':outside,'native_modules':native,'model_inference':True,'study_data_accessed':False}
Path(sys.argv[3]).write_text(json.dumps(report,indent=2),encoding='utf-8')
assert not bad,bad
assert not outside,outside
'''

def run(root,output):
    if output.exists():raise FileExistsError('Preserve previous test output')
    output.mkdir(parents=True)
    from cervical_imu_lab.video.backends.neural_protocol import NeuralRuntimeManifest, NeuralInferenceRequest
    rng=np.random.default_rng(20261101)
    texture=rng.integers(0,256,size=(64,64,3),dtype=np.uint8)
    frames=np.stack([np.roll(texture,i,axis=1) for i in range(3)])
    spool=output/'synthetic.rgb';frames.tofile(spool)
    queries=np.array([[x,y] for y in (12,24,36,48) for x in (12,24,36,48)],dtype=float)
    reports=[]
    for row in read(root/'neural/MODELS.json')['models']:
        manifest_path=root/'neural/runtimes'/row['registration_relative']
        m=NeuralRuntimeManifest.from_path(manifest_path)
        name=m.backend_id+'-'+str(m.model_options['resolution'])
        directory=output/name;directory.mkdir()
        request=NeuralInferenceRequest(m.backend_id,spool,frames.shape,queries,np.arange(3),np.arange(3)/30,directory,manifest_path,
            model_input_resolution=m.model_options['resolution'],expected_runtime_manifest_sha256=sha(manifest_path),reuse_pass_cache=False)
        request_path=request.write_json(directory/'request.json')
        env=dict(os.environ)
        for key in ('PYTHONPATH','PYTHONHOME','QT_PLUGIN_PATH','QT_QPA_PLATFORM_PLUGIN_PATH'):env.pop(key,None)
        env.update(PATH=os.environ['SystemRoot']+'/System32;'+os.environ['SystemRoot'],PYTHONNOUSERSITE='1',PYTHONDONTWRITEBYTECODE='1',PYTHONUNBUFFERED='1',CERVICAL_IMU_TAPNEXT_CACHE_ROOT=str(output/'unused-cache'))
        start=time.monotonic()
        with (directory/'worker.log').open('w',encoding='utf-8') as log:
            process=subprocess.run([str(m.python_executable),'-B','-c',PROBE,str(request_path),str(root),str(directory/'isolation.json')],cwd=root,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=600)
        status={'configuration':name,'exit_code':process.returncode,'seconds':round(time.monotonic()-start,2),'checkpoint_sha256':row['checkpoint_sha256']}
        if process.returncode==0:
            response=read(directory/'response.json');tracks=np.load(directory/'tracks_xy.npy');visible=np.load(directory/'visible.npy');confidence=np.load(directory/'confidence.npy')
            assert response['status']=='ok' and response['metadata']['checkpoint_sha256_verified']
            assert tracks.shape==(3,16,2) and visible.shape==(3,16) and confidence.shape==(3,16)
            assert np.isfinite(tracks[visible]).all() and np.isfinite(confidence).all()
            status.update(output_shape=list(tracks.shape),visible_samples=int(visible.sum()),isolation_checked=True)
        reports.append(status);write(output/'progress.json',reports);print(json.dumps(status),flush=True)
        if process.returncode:raise RuntimeError('Packaged worker failed: '+name+'; inspect '+str(directory/'worker.log'))
    write(output/'result.json',{'passed':len(reports)==8,'configurations':reports,'synthetic_frames':3,'points':16,'original_study_accessed':False,'scientific_accuracy_claim':False,'clean_windows':False})

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();run(a.root.resolve(),a.output.resolve())
