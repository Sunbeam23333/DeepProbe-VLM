"""Validate the isolated parity worker's source/output mount before submission."""
from pathlib import PurePosixPath


def validate_job(job, *, root, host_root, visible_devices):
    root, host_root = str(PurePosixPath(root)), str(PurePosixPath(host_root))
    spec = job['spec']['pytorchReplicaSpecs']['Master']['template']['spec']
    containers = spec['containers']
    if len(containers) != 1 or visible_devices not in (1, 8):
        raise ValueError('one diagnostic container with one or eight GPUs required')
    container = containers[0]
    volumes = {v['name']: v for v in spec['volumes']}
    mounts = [m for m in container['volumeMounts'] if m['mountPath'] == root]
    if len(mounts) != 1 or mounts[0].get('readOnly', False):
        raise ValueError('exact writable attempt mount missing')
    host = volumes[mounts[0]['name']].get('hostPath', {})
    if host.get('path') != host_root or host.get('type') != 'Directory':
        raise ValueError('attempt hostPath does not match the new source/output directory')
    if container.get('workingDir') != root:
        raise ValueError('working directory differs from attempt mount')
    env = {e['name']: e.get('value') for e in container.get('env', [])}
    if env.get('PYTHONPATH') != root + '/src':
        raise ValueError('Python source root differs from attempt mount')
    for group in ('requests', 'limits'):
        if int(container['resources'][group]['nvidia.com/gpu']) != visible_devices:
            raise ValueError('GPU request/limit differs from frozen request')
    for mount in container['volumeMounts']:
        if mount['mountPath'] in ('/home/jinhaopeng', '/mnt/vepfs', '/mnt/vepfs/base2/jinhaopeng') and not mount.get('readOnly'):
            raise ValueError('shared source mounts must stay read-only')
    if spec.get('priorityClassName') != 'normal' or spec['nodeSelector'].get('sslaunch-pool') != 'stream':
        raise ValueError('unexpected queue or priority')
