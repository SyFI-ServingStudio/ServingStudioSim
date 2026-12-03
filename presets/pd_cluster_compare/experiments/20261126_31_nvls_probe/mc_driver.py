# Layer 1: raw CUDA driver multicast in one process over all visible GPUs.
from cuda.bindings import driver as d
def ck(r, what):
    err = r[0] if isinstance(r, tuple) else r
    v = r[1:] if isinstance(r, tuple) else ()
    ok = err == d.CUresult.CUDA_SUCCESS
    print(f"{what}: {err.name if hasattr(err,'name') else err}", flush=True)
    return ok, (v[0] if len(v) == 1 else v)
ck(d.cuInit(0), "cuInit")
_, n = ck(d.cuDeviceGetCount(), "cuDeviceGetCount")
print("driver version", d.cuDriverGetVersion()[1])
devs = []
for i in range(n):
    _, dev = ck(d.cuDeviceGet(i), f"cuDeviceGet {i}")
    _, mc = ck(d.cuDeviceGetAttribute(d.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_MULTICAST_SUPPORTED, dev), f"attr MULTICAST_SUPPORTED dev{i}")
    _, fab = ck(d.cuDeviceGetAttribute(d.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_FABRIC_SUPPORTED, dev), f"attr FABRIC_SUPPORTED dev{i}")
    print(f"  dev{i} multicast={mc} fabric={fab}")
    devs.append(dev)
ctxs = [ck(d.cuDevicePrimaryCtxRetain(dv), "ctx")[1] for dv in devs]
for htype in (d.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR, d.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_FABRIC):
    print(f"==== handle type {htype.name}")
    prop = d.CUmulticastObjectProp()
    prop.numDevices = n
    prop.handleTypes = htype
    _, gran = ck(d.cuMulticastGetGranularity(prop, d.CUmulticastGranularity_flags.CU_MULTICAST_GRANULARITY_RECOMMENDED), "cuMulticastGetGranularity")
    size = max(int(gran), 2 << 20)
    prop.size = size
    ok, mch = ck(d.cuMulticastCreate(prop), f"cuMulticastCreate size={size}")
    if not ok: continue
    for i, dv in enumerate(devs):
        ck(d.cuMulticastAddDevice(mch, dv), f"cuMulticastAddDevice dev{i}")
    for i, dv in enumerate(devs):
        ck(d.cuCtxSetCurrent(ctxs[i]), "setctx")
        ap = d.CUmemAllocationProp()
        ap.type = d.CUmemAllocationType.CU_MEM_ALLOCATION_TYPE_PINNED
        ap.location.type = d.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE
        ap.location.id = i
        ap.requestedHandleTypes = htype
        ok, mem = ck(d.cuMemCreate(size, ap, 0), f"cuMemCreate dev{i}")
        if ok:
            ck(d.cuMulticastBindMem(mch, 0, mem, 0, size, 0), f"cuMulticastBindMem dev{i}")
