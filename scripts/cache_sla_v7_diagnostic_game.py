"""Save one exact v7 teacher game for the isolated cache reuse check."""

import argparse
import hashlib
import json
import os
from pathlib import Path

import torch
from werewolf_agent.sla_driver import PopulationDriver


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--driver', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    if not os.environ.get('SLURM_JOB_ID'):
        p.error('Use the assigned Slurm verification allocation')
    torch.set_num_threads(2)
    driver = PopulationDriver(json.loads(a.driver.read_bytes()))
    cache = driver.audit_dir / 'demonstrations'
    if cache.exists():
        raise ValueError('Diagnostic teacher cache already exists')
    examples = driver.demonstrations('train', 1, 173231)
    ids = {row.game_id for row in examples}
    files = list(cache.glob('*.pt'))
    if not examples or len(ids) != len(files) or len(files) != 1 or files[0].stem not in ids:
        raise ValueError('Missing real atomic teacher cache')
    with files[0].open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    reply = {'scope': 'diagnostic only', 'seed': 173231, 'terminal_games': 1,
             'game_id': files[0].stem, 'teacher_decisions': len(examples), 'cache_sha256': digest}
    with a.out.open('x') as stream:
        json.dump(reply, stream, indent=2)
        stream.write('\n')
    print(json.dumps(reply), flush=True)


if __name__ == '__main__':
    main()
