"""Discover EGL devices without creating CUDA contexts or changing GPU state."""
import ctypes as c
import os


def devices():
    lib=c.CDLL('libEGL.so.1')
    lib.eglGetProcAddress.argtypes=[c.c_char_p]
    lib.eglGetProcAddress.restype=c.c_void_p
    query=lib.eglGetProcAddress(b'eglQueryDevicesEXT')
    string=lib.eglGetProcAddress(b'eglQueryDeviceStringEXT')
    if not query or not string:raise RuntimeError('EGL_EXT_device_enumeration is unavailable')
    query=c.CFUNCTYPE(c.c_uint,c.c_int,c.POINTER(c.c_void_p),c.POINTER(c.c_int))(query)
    string=c.CFUNCTYPE(c.c_char_p,c.c_void_p,c.c_int)(string)
    values=(c.c_void_p*64)();count=c.c_int()
    if not query(64,values,c.byref(count)):raise RuntimeError('EGL device enumeration failed')
    result=[]
    for i in range(count.value):
        ext=(string(values[i],0x3055) or b'').decode()
        result.append({'index':i,'software':'EGL_MESA_device_software' in ext,
            'cuda':'EGL_NV_device_cuda' in ext,
            'render_node':(string(values[i],0x3377) or b'').decode()})
    return result


def create_context():
    import moderngl
    if os.getenv('PARKOUR_EGL_SOFTWARE','0')=='1':
        candidates=[d for d in devices() if d['software']]
        if not candidates:raise RuntimeError('No software EGL device; install Mesa EGL or choose a GPU')
        index=candidates[0]['index']
    else:
        index=int(os.getenv('PARKOUR_RENDER_GPU','0'))
    return moderngl.create_standalone_context(backend='egl',device_index=index)


if __name__=='__main__':
    import json
    print(json.dumps(devices(),indent=2))
