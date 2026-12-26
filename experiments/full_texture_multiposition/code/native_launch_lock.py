"""Admit once, then refresh the selected UUID inside the production lock."""
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import os
import subprocess
import time
import xml.etree.ElementTree as ET


def still_idle(choice, now=None):
    selected = choice['chosen']
    now = now or datetime.now(timezone.utc)
    age = (now - datetime.fromisoformat(choice['utc'])).total_seconds()
    if not 0 <= age <= 10:
        return False
    command = ['nvidia-smi', '--id=' + selected['uuid'], '-q', '-x']
    try:
        xml = subprocess.run(command, check=True, text=True, capture_output=True,
                             timeout=int(os.environ.get('TACO_GPU_REFRESH_TIMEOUT', '10')))
    except (subprocess.TimeoutExpired, subprocess.CalledProcessError):
        return False
    card = ET.fromstring(xml.stdout).find('gpu')
    free = int(card.findtext('fb_memory_usage/free').split()[0])
    return (card.findtext('uuid') == selected['uuid'] and free >= choice['minimum_free_mib']
            and not card.findall('processes/process_info'))


@contextmanager
def native_lock(lock_path):
    with lock_path.open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


@contextmanager
def admitted_native_launch(folder, lock_path, admit):
    """Retain the original stable window and recheck just before launching."""
    while True:
        choice = admit(folder)
        with native_lock(lock_path):
            if still_idle(choice):
                yield choice
                return
        time.sleep(1)
