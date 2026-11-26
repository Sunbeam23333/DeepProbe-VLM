"""Regression for an old hostPath silently mounted into a new attempt path."""
from copy import deepcopy
import importlib.util
from pathlib import Path
import unittest

path = Path(__file__).resolve().parents[1] / 'scripts/operations/parity_job_contract.py'
spec = importlib.util.spec_from_file_location('parity_job_contract', path)
contract = importlib.util.module_from_spec(spec)
spec.loader.exec_module(contract)


class MountContractTest(unittest.TestCase):
    def setUp(self):
        self.root = '/home/jinhaopeng/.cache/Paper/DeepProbe-VLM/new-attempt'
        self.host = '/mnt/vepfs/base2/jinhaopeng/.cache/Paper/DeepProbe-VLM/new-attempt'
        self.spec = {'priorityClassName': 'normal', 'nodeSelector': {'sslaunch-pool': 'stream'},
                     'containers': [{'workingDir': self.root, 'env': [{'name': 'PYTHONPATH', 'value': self.root + '/src'}],
                                     'resources': {'requests': {'nvidia.com/gpu': 1}, 'limits': {'nvidia.com/gpu': 1}},
                                     'volumeMounts': [{'mountPath': self.root, 'name': 'attempt'},
                                                      {'mountPath': '/home/jinhaopeng', 'name': 'home', 'readOnly': True}]}],
                     'volumes': [{'name': 'attempt', 'hostPath': {'path': self.host, 'type': 'Directory'}}]}

    def check(self):
        contract.validate_job({'spec': {'pytorchReplicaSpecs': {'Master': {'template': {'spec': self.spec}}}}},
                              root=self.root, host_root=self.host, visible_devices=1)

    def test_current_mount_is_valid(self):
        self.check()

    def test_old_host_path_is_rejected_even_with_new_working_directory(self):
        self.spec['volumes'][0]['hostPath']['path'] = self.host.replace('new-attempt', 'old-attempt')
        with self.assertRaisesRegex(ValueError, 'hostPath'):
            self.check()

    def test_shared_writable_mount_is_rejected(self):
        self.spec['containers'][0]['volumeMounts'][1]['readOnly'] = False
        with self.assertRaisesRegex(ValueError, 'read-only'):
            self.check()

    def test_allocation_mismatch_is_rejected(self):
        self.spec['containers'][0]['resources']['limits']['nvidia.com/gpu'] = 8
        with self.assertRaisesRegex(ValueError, 'GPU'):
            self.check()


if __name__ == '__main__':
    unittest.main()
