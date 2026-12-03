"""Start the reviewed monitor; refuse to replace a running training process."""
import os
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'runs/fast_manipulation/pi05_d65_new52_20261112'


def main():
    assert os.geteuid() == 0
    for unit in ['ur3-pi05-d65-train-20261112.service', 'ur3-pi05-d65-monitor-20261112.service']:
        value = subprocess.run(['systemctl', 'show', unit, '--property=MainPID', '--value'], capture_output=True, text=True).stdout.strip()
        assert value in ('', '0'), f'{unit} is still running'
        subprocess.run(['systemctl', 'stop', unit], capture_output=True, check=False)
        subprocess.run(['systemctl', 'reset-failed', unit], capture_output=True, check=False)
    cmd = ['systemd-run', '--quiet', '--unit=ur3-pi05-d65-monitor-20261112.service', '--working-directory='+str(ROOT)]
    for prop in ['AllowedCPUs=32-33','CPUAffinity=32-33','AllowedMemoryNodes=1','NUMAPolicy=bind','NUMAMask=1',
                 'MemoryMax=512M','MemorySwapMax=0','TasksMax=64','CPUQuota=100%','Restart=no','RuntimeMaxSec=25h',
                 'StandardOutput=append:'+str(OUT/'supervisor.log'),'StandardError=append:'+str(OUT/'supervisor.log')]:
        cmd.append('--property='+prop)
    cmd += ['/usr/bin/python3','-u',str(ROOT/'code/tools/supervise_d65_training.py')]
    subprocess.run(cmd, check=True)


if __name__ == '__main__':
    main()
