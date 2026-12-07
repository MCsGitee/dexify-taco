"""Release ONLY idle CUDA graph allocation-node cache between compute phases.

Torch graph-private tensor pools are managed separately. No graph executable,
live array, physics parameter or learning state is destroyed by this API.
"""
import ctypes
from functools import lru_cache
import torch

@lru_cache(None)
def driver():
    lib=ctypes.CDLL('libcuda.so.1')
    lib.cuCtxGetDevice.argtypes=[ctypes.POINTER(ctypes.c_int)]
    lib.cuDeviceGetGraphMemAttribute.argtypes=[ctypes.c_int,ctypes.c_int,ctypes.c_void_p]
    lib.cuDeviceGraphMemTrim.argtypes=[ctypes.c_int]
    return lib

def current_device():
    lib=driver();device=ctypes.c_int();code=lib.cuCtxGetDevice(ctypes.byref(device))
    if code:raise RuntimeError('cuCtxGetDevice error '+str(code))
    return device.value

def stats():
    lib=driver();device=current_device();out={}
    for index,name in enumerate(['used','used_high','reserved','reserved_high']):
        value=ctypes.c_ulonglong();code=lib.cuDeviceGetGraphMemAttribute(device,index,ctypes.byref(value))
        if code:raise RuntimeError('cuDeviceGetGraphMemAttribute error '+str(code))
        out[name]=value.value
    return out

def trim():
    torch.cuda.synchronize();code=driver().cuDeviceGraphMemTrim(current_device())
    if code:raise RuntimeError('cuDeviceGraphMemTrim error '+str(code))
