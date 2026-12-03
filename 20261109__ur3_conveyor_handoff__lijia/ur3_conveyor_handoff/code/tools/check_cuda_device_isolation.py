import ctypes, json, os
from pathlib import Path
result={"visible":os.environ.get("CUDA_VISIBLE_DEVICES"),"device_access":{}}
for path in ["/dev/nvidia2","/dev/nvidia3","/dev/nvidiactl","/dev/nvidia-uvm"]:
 try:
  fd=os.open(path,os.O_RDWR); os.close(fd); result["device_access"][path]="allowed"
 except OSError as e: result["device_access"][path]=str(e)
lib=ctypes.CDLL("libcuda.so.1")
result["cuInit"]=lib.cuInit(0)
if result["cuInit"]==0:
 count=ctypes.c_int(); result["cuDeviceGetCount"]=lib.cuDeviceGetCount(ctypes.byref(count)); result["count"]=count.value; result["pci"]=[]
 for i in range(count.value):
  bus=ctypes.create_string_buffer(32); code=lib.cuDeviceGetPCIBusId(bus,32,i); result["pci"].append([code,bus.value.decode()])
print(json.dumps(result),flush=True)
raise SystemExit(result["cuInit"]!=0)
