"""Apply the recorded Dell migration to inherited native plan bindings."""
import hashlib
import json
from pathlib import Path
import socket


def portable_bindings(bindings):
    bindings = dict(bindings)
    if socket.gethostname() != 'dell':
        return bindings
    report = Path(__file__).resolve().parents[1] / 'execution_main/legacy_path_recovery_v2.json'
    data = json.loads(report.read_bytes())
    for path, digest in data['unresolved'].items():
        if bindings.get(path) == digest and not Path(path).exists():
            del bindings[path]
    for role in ('selector', 'driver'):
        change = data[role]
        if bindings.get(change['path']) == change['old']:
            assert hashlib.sha256(Path(change['path']).read_bytes()).hexdigest() == change['new']
            bindings[change['path']] = change['new']
    for path in (report, Path(__file__).resolve()):
        bindings[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    return bindings


def portable_driver(template):
    if socket.gethostname() != 'dell':
        return template['driver_sha256']
    report = Path(__file__).resolve().parents[1] / 'execution_main/legacy_path_recovery_v2.json'
    change = json.loads(report.read_bytes())['driver']
    assert template['driver_sha256'] in (change['old'], change['new'])
    assert hashlib.sha256(Path(change['path']).read_bytes()).hexdigest() == change['new']
    return change['new']
