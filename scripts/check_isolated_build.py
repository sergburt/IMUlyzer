"""Bounded imports and synthetic primitives; no study files or tracker weights."""
from pathlib import Path
import argparse
import importlib
import importlib.metadata as md
import importlib.util
import json
import os
import site
import sys

def main():
    p=argparse.ArgumentParser();p.add_argument('--profile',choices=('application','torch','jax'),required=True)
    p.add_argument('--build-root',type=Path,required=True);p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    prefix=Path(sys.prefix).resolve();build=args.build_root.resolve()
    assert prefix==build/'environments'/args.profile
    assert site.ENABLE_USER_SITE is False
    assert 'include-system-site-packages = false' in (prefix/'pyvenv.cfg').read_text()
    assert all('site-packages' not in x.lower() or Path(x).resolve().is_relative_to(prefix) for x in sys.path)
    assert importlib.util.find_spec('cotracker') is None
    assert importlib.util.find_spec('PyQt5') is None and importlib.util.find_spec('PyQt6') is None
    result={'profile':args.profile,'isolated':True,'python':sys.version,'sys_path':sys.path,'loaded':{},'study_accessed':False,'model_inference':False}
    if args.profile=='application':
        modules=['numpy','scipy','pandas','openpyxl','matplotlib','av','cv2','PySide6.QtCore','pyqtgraph','vtk','pyvista','pyvistaqt','vqf','PyInstaller','hatchling','pypdf','pypdfium2','pypdfium2_raw','cervical_imu_lab']
    elif args.profile=='torch':
        modules=['torch','torchvision','numpy','cv2','einops','einshape','tree']
    else:modules=['jax','jaxlib','haiku','optax','chex','numpy','scipy','cv2']
    for name in modules:
        m=importlib.import_module(name);path=getattr(m,'__file__',None)
        if path:assert Path(path).resolve().is_relative_to(prefix),f'{name}: external import {path}'
        result['loaded'][name]=path
    import numpy as np
    assert np.allclose(np.eye(3)@np.arange(3),np.arange(3))
    import cv2
    gray=cv2.cvtColor(np.zeros((8,8,3),dtype=np.uint8),cv2.COLOR_BGR2GRAY)
    assert gray.shape==(8,8)
    result['opencv_version']=cv2.__version__;result['opencv_build_information']=cv2.getBuildInformation()
    if args.profile=='application':
        assert md.version('cervical-imu-lab')=='1.0.0'
        result['application_version']=md.version('cervical-imu-lab')
        from PySide6.QtWidgets import QApplication,QLabel
        q=QApplication.instance() or QApplication([]);label=QLabel('Isolated build check');label.resize(240,50)
        assert not label.grab().isNull();label.close()
        import matplotlib;matplotlib.use('Agg')
        from matplotlib.figure import Figure
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        f=Figure();FigureCanvasAgg(f);f.add_subplot().plot([0,1],[0,1]);f.canvas.draw()
        result['synthetic_qt_and_plot_render']=True
    elif args.profile=='torch':
        import torch
        assert torch.equal(torch.eye(3)@torch.ones(3),torch.ones(3))
        result['torch_cuda_build']=torch.version.cuda;result['cuda_available']=torch.cuda.is_available()
        result['cuda_device_count']=torch.cuda.device_count()
        sys.path.insert(0,str(build/'upstream/torch/tapnet'));import tapnet
        result['tapnet_file']=tapnet.__file__
    else:
        import jax.numpy as jnp
        assert np.allclose(np.asarray(jnp.eye(3)@jnp.ones(3)),np.ones(3))
        import jax;result['jax_devices']=[str(x) for x in jax.devices()]
        sys.path.insert(0,str(build/'upstream/jax/tapnet'));import tapnet
        result['tapnet_file']=tapnet.__file__
    if os.name=='nt':
        import ctypes
        from ctypes import wintypes
        kernel=ctypes.WinDLL('kernel32',use_last_error=True);psapi=ctypes.WinDLL('psapi',use_last_error=True)
        kernel.GetCurrentProcess.restype=wintypes.HANDLE
        psapi.EnumProcessModules.argtypes=[wintypes.HANDLE,ctypes.c_void_p,wintypes.DWORD,ctypes.POINTER(wintypes.DWORD)]
        psapi.GetModuleFileNameExW.argtypes=[wintypes.HANDLE,wintypes.HMODULE,wintypes.LPWSTR,wintypes.DWORD]
        process=kernel.GetCurrentProcess();array=(wintypes.HMODULE*4096)();needed=wintypes.DWORD()
        assert psapi.EnumProcessModules(process,array,ctypes.sizeof(array),ctypes.byref(needed))
        loaded=[]
        for handle in array[:needed.value//ctypes.sizeof(wintypes.HMODULE)]:
            buf=ctypes.create_unicode_buffer(32768)
            if psapi.GetModuleFileNameExW(process,handle,buf,len(buf)):loaded.append(str(Path(buf.value).resolve()))
        allowed=[prefix,Path(sys.base_prefix).resolve(),Path(os.environ['SystemRoot']).resolve()]
        defender=Path(os.environ['ProgramData'])/'Microsoft/Windows Defender/Platform'
        # Windows Defender injects MpOAV.dll into inspected processes. This is
        # recorded as a host security module, never copied as a dependency.
        host_security=[x for x in loaded if Path(x).name.lower()=='mpoav.dll' and Path(x).is_relative_to(defender)]
        unexpected=[x for x in loaded if x not in host_security and not any(Path(x).is_relative_to(parent) for parent in allowed)]
        result['host_security_modules']=host_security
        result['loaded_native_modules']=loaded;result['unexpected_native_paths']=unexpected
    args.output.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    assert not result.get('unexpected_native_paths'),result.get('unexpected_native_paths')
    print(json.dumps({'profile':args.profile,'isolated':True,'imports':len(modules),'synthetic_checks':'pass','no_study_access':True}))
if __name__=='__main__':main()
