"""Resume the prepared publication after the user updates HF login/access."""
import hashlib
import json
import os
from pathlib import Path
import subprocess

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'runs/fast_manipulation/hf_clothingdata_20261114'


def main():
    assert os.geteuid()==0
    assert (OUT/'staging_complete.json').exists()
    assert not (OUT/'upload_commit.json').exists() and not (OUT/'upload_complete.json').exists()
    assert json.loads((OUT/'upload_failure.json').read_text())['http_status']==403
    assert not (OUT/'upload_launch_v3.json').exists()
    auth_file=OUT/'service_upload_auth.env'
    assert auth_file.is_file() and auth_file.stat().st_mode&0o777==0o600
    assert subprocess.check_output(['systemctl','show','ur3-clothingdata-upload-v2-20261114.service','-p','MainPID','--value'],text=True).strip()=='0'
    attempts=OUT/'attempts/write_denied_before_commit';attempts.mkdir(parents=True)
    for n in ['upload.log','upload_progress.json','upload_failure.json','upload_plan.json']:
        p=OUT/n
        if p.exists():p.rename(attempts/n)
    script=ROOT/'code/tools/upload_clothingdata_best2000.py'
    record=dict(unit='ur3-clothingdata-upload-v3-20261114.service',source_sha256=hashlib.sha256(script.read_bytes()).hexdigest(),reason='Resume prepared data publication after HF login/permission update',no_GPU_access=True,upload_threads=1,application_upload_limit_mib_per_second=8,memory_high_gib=1,memory_max_gib=2,swap_max=0,no_host_network_configuration_changes=True)
    p=OUT/'upload_launch_v3.json';p.write_text(json.dumps(record,indent=2)+'\n');os.chown(p,1002,1003)
    props=['AllowedCPUs=32-33','CPUAffinity=32-33','AllowedMemoryNodes=1','NUMAPolicy=bind','NUMAMask=1','MemoryHigh=1G','MemoryMax=2G','MemorySwapMax=0','CPUQuota=75%','TasksMax=64','Restart=no','RuntimeMaxSec=90min','IOWeight=50','IOReadBandwidthMax=/dev/nvme0n1 50M','IOWriteBandwidthMax=/dev/nvme0n1 50M','DevicePolicy=closed','EnvironmentFile='+str(OUT/'service_network.env'),'StandardOutput=append:'+str(OUT/'upload.log'),'StandardError=append:'+str(OUT/'upload.log')]
    props+=['EnvironmentFile='+str(auth_file)]
    # Both files are needed; a list property must be passed once with both paths.
    props=[x for x in props if not x.startswith('EnvironmentFile=')]+['EnvironmentFile='+str(OUT/'service_network.env')+' '+str(auth_file)]
    argv=['systemd-run','--quiet','--unit='+record['unit'],'--uid=llj','--gid=llj','--working-directory='+str(ROOT)]+['--property='+x for x in props]
    argv+=['--setenv=CUDA_VISIBLE_DEVICES=','--setenv=HF_HUB_DISABLE_XET=1','/usr/bin/python3',str(ROOT/'code/tools/run_cpu_maintenance.py'),'/data1/llj/anaconda3/bin/python3','-u',str(script)]
    subprocess.run(argv,check=True,timeout=30);print('PREPARED_CLOTHINGDATA_UPLOAD_RESUMED',flush=True)


if __name__=='__main__':main()
