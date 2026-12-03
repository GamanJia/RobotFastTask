"""Exercise complete monitor loops without launching services or model workloads."""
import contextlib
import datetime
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import supervise_d65_training as monitor
from recover_d65_training import numa_memory_budget


class SupervisorTests(unittest.TestCase):
    def exercise(self, *, hardware_fault=False):
        with tempfile.TemporaryDirectory(prefix='ur3_monitor_test_') as temporary:
            root = Path(temporary); out = root/'run'; out.mkdir()
            experiment = out/'experiments/full_new52_cov65_s42_lr1e5_bs3_fsdp3'; experiment.mkdir(parents=True)
            boot = Path('/proc/sys/kernel/random/boot_id').read_text().strip()
            plan = dict(id='cpu_test', unit='ur3_nonexistent_test.service', status='ACTIVE', operations=['training'],
                        boot_id=boot, expires_utc=(datetime.datetime.now(datetime.timezone.utc)+datetime.timedelta(hours=1)).isoformat(),
                        gpu_uuids={str(i):str(i) for i in (0,2,3)})
            (root/'EXPERIMENT_RECOVERY.json').write_text(json.dumps(plan))
            (out/'bmc_before_training.txt').write_text('unchanged')
            (out/'export_status.json').write_text(json.dumps({'status':'ready_for_training'}))
            (experiment/'status.json').write_text(json.dumps({'step':499,'time_unix':1}))
            clock = [0]; polls = [0]; launches = []
            def launch(_):
                launches.append(True)
                (experiment/'progress.json').write_text(json.dumps({
                    'pid':99999999,'recovery_id':'cpu_test','step':260,'phase':'checkpoint_save',
                    'checkpoint':str(out/'checkpoints/260'),'time_unix':monitor.time.time()}))
                temporary_checkpoint = out/'checkpoints/260.orbax-checkpoint-tmp-0'
                temporary_checkpoint.mkdir(parents=True)
                (temporary_checkpoint/'partial').write_text('data')
            def command(args):
                if args[0]=='journalctl': return ''
                if '--property=MainPID' in args: return '99999999'
                polls[0] += 1
                if polls[0] >= 4:
                    (experiment/'training_complete.json').write_text(json.dumps({'step':2000}))
                    return 'MainPID=0\nResult=success\nExecMainStatus=0\nActiveState=active\nSubState=exited\n'
                return 'MainPID=99999999\nResult=success\nExecMainStatus=0\nActiveState=active\nSubState=running\n'
            def sleep(_):
                clock[0] += 31
                if hardware_fault and polls[0] == 1:
                    with (out/'kernel_during_training.log').open('a') as stream:
                        stream.write('[Hardware Error] synthetic CPU test only\n')
            journal = SimpleNamespace(poll=lambda:None, terminate=lambda:None, wait=lambda **_:0)
            with contextlib.ExitStack() as stack:
                for target, replacement in [('ROOT',root),('OUT',out),('sel',lambda:'unchanged'),
                        ('command',command),('launch',launch),('gpu_status',lambda:[dict(index=i,uuid=str(i),free_mib=45000,temperature=40) for i in (0,2,3)])]:
                    stack.enter_context(patch.object(monitor,target,replacement))
                stack.enter_context(patch.object(monitor.os,'geteuid',lambda:0))
                stack.enter_context(patch.object(monitor.os,'chown',lambda *a:None))
                stack.enter_context(patch.object(monitor.os,'kill',lambda *a:None))
                stack.enter_context(patch.object(monitor.time,'monotonic',lambda:clock[0]))
                stack.enter_context(patch.object(monitor.time,'sleep',sleep))
                stack.enter_context(patch.object(monitor.subprocess,'Popen',lambda *a,**kw:journal))
                stop = stack.enter_context(patch.object(monitor.subprocess,'run'))
                if hardware_fault:
                    with self.assertRaisesRegex(RuntimeError,'New kernel'):
                        monitor.main()
                    self.assertTrue((out/'hardware_stop.json').is_file())
                else:
                    monitor.main()
                    self.assertEqual(json.loads((out/'final_supervisor_status.json').read_text())['result'],'COMPLETE')
                    self.assertGreaterEqual(polls[0],4)
                self.assertEqual(len(launches),1)
                stop.assert_called_once()

    def test_checkpoint_phase_keeps_reading_kernel_log(self):
        self.exercise()

    def test_hardware_fault_still_stops_without_retry(self):
        self.exercise(hardware_fault=True)

    def test_checkpoint_rename_during_sampling(self):
        with tempfile.TemporaryDirectory() as temporary:
            checkpoint = Path(temporary)/'260'
            partial = checkpoint.with_name('260.orbax-checkpoint-tmp-0');partial.mkdir()
            (partial/'vanishing').write_text('data')
            original = Path.stat
            def stat(path,*a,**kw):
                if path.name == 'vanishing': raise FileNotFoundError(path)
                return original(path,*a,**kw)
            with patch.object(Path,'stat',stat):
                self.assertEqual(monitor.checkpoint_file_marker(checkpoint,260),(260,0,0))

    def test_numa_budget_requires_immediate_room_and_headroom(self):
        def sample(free, cache):
            return '\n'.join(f'Node 1 {key}: {value * 1024**2} kB' for key,value in
                [('MemFree',free),('Inactive(file)',cache),('Dirty',0),('Writeback',0),('Shmem',0)])
        self.assertGreaterEqual(numa_memory_budget(sample(117,74))['conservative_available_kib'],128*1024**2)
        with self.assertRaises(AssertionError): numa_memory_budget(sample(95,100))
        with self.assertRaises(AssertionError): numa_memory_budget(sample(96,10))


if __name__ == '__main__':
    unittest.main()
