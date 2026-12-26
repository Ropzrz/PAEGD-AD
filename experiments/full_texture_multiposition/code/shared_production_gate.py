"""Reuse the measured T02 P02 production envelope for identical native settings."""
from datetime import datetime, timezone
import time

from native_launch_lock import native_lock, still_idle


class SharedProductionGate:
    def __init__(self, root, output, lock_path):
        from freeze_inputs import load, sha
        from run_aux_capture import save
        import native_admission_P02 as p02

        self.p02 = p02
        self.lock_path = lock_path
        self.output = output / 'P02_admission'
        self.output.mkdir(exist_ok=True)
        prior = root / 'experiments/ue_surface_gradient_20261105/independent_T02/attempt_01'
        evidence = []
        profiles = set()
        for report in sorted(prior.glob('final_*/shared_runtime_P02.json')):
            record = load(report)
            if not record['passed']:
                continue
            source = report.parent / 'plan.json'
            profiles.add(load(source)['profile_sha256'])
            evidence.append({'report': str(report), 'sha256': sha(report), 'plan_sha256': sha(source),
                             'initial_free_mib': record['admission']['free_mib'],
                             'minimum_free_mib': record['minimum_free_mib']})
        if not evidence or len(profiles) != 1:
            raise ValueError('No validated single production profile for P02')
        self.profile, = profiles
        self.load, self.save = load, save
        self.save(self.output / 'inherited_production_evidence.json',
                  {'profile_sha256': self.profile, 'shared_floor_mib': p02.FLOOR_MIB,
                   'previous_passed_draws': evidence})
        p02.configure(self.output)

    def refresh(self, gpu):
        if gpu['a02_mode'] == 'original':
            return still_idle(gpu)
        p02 = self.p02
        elapsed = (datetime.now(timezone.utc) - datetime.fromisoformat(gpu['utc'])).total_seconds()
        if not 0 <= elapsed <= 10:
            return False
        chosen = gpu['chosen']
        cards = p02.assess.sample()
        actual = cards[chosen['uuid']]
        expected = gpu['assessment']['history'][-1]['gpus'][chosen['uuid']]['processes']
        if (actual['free_mib'] < p02.FLOOR_MIB or set(actual['processes']) != set(expected)
                or abs(sum(actual['processes'].values()) - sum(expected.values())) > p02.MAX_FOREIGN_DELTA_MIB):
            return False
        return not any(card['free_mib'] >= 20000 and not card['processes'] for card in cards.values())

    def render(self, folder, plan, before_render):
        if plan['profile_sha256'] != self.profile:
            raise ValueError('P02 requires the identical validated production profile')
        while True:
            choice = self.p02.admit(folder, set())
            with native_lock(self.lock_path):
                if self.refresh(choice):
                    before_render()
                    return self.p02.observe_native(folder, lambda: choice)
            time.sleep(1)
