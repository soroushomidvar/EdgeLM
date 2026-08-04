"""Submit a run to a SLURM cluster (the provider comes from the model's registry
entry, defaulting to local).

Reads the `compute.cluster` block of config/config.yaml (host, account, venv,
resources), rsyncs the project (src/, config/, data/, main.py) to the cluster,
writes an sbatch that runs `main.py run` with the synced config, and submits it.
CLUSTER_USER and CLUSTER_SSH_KEY are read from the environment or .env.

One SLURM job per (model, task, seed); pass several with --models / --tasks / --seeds.
Each job writes its own results/<model>_<task>_s<seed>.jsonl plus a styled .xlsx report.

Examples (preferred entry point is `python main.py submit ...`):
  python main.py submit                          # task/model from config
  python main.py submit --task entity_matching --seed 7
  python main.py submit --tasks all --seeds 42,43,44 --models qwen7b,llama8b
"""
import argparse
import os
import re
import shlex
import subprocess
import sys

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

ALL_TASKS = ['error_detection', 'data_imputation', 'entity_matching',
             'schema_matching', 'anomaly_detection']


def _env(name):
    v = os.environ.get(name)
    if v:
        return v
    env_file = os.path.join(ROOT, '.env')
    if os.path.isfile(env_file):
        for line in open(env_file):
            line = line.strip()
            if line.startswith(f'{name}='):
                return line.split('=', 1)[1].strip().strip('"').strip("'")
    return None


def _run(cmd, check=True):
    print('  $', ' '.join(cmd if isinstance(cmd, list) else [cmd]))
    return subprocess.run(cmd, check=check, capture_output=True, text=True)


def _sbatch(cc, job, remote, task, seed, model, out_file, provider='local'):
    model_arg = f' --model {shlex.quote(model)}' if model else ''
    task_arg = f' --task {shlex.quote(task)}' if task else ''
    partition = f"#SBATCH --partition={cc['partition']}\n" if cc.get('partition') else ''
    mods = cc.get('modules') or ([cc['python_module']] if cc.get('python_module') else [])
    modules = f"module load {' '.join(mods)}\n" if mods else ''
    return f"""#!/bin/bash
#SBATCH --job-name={job}
#SBATCH --account={cc['account']}
#SBATCH --gpus-per-node={cc['gpus_per_node']}
#SBATCH --mem={cc['mem']}
#SBATCH --cpus-per-task={cc['cpus_per_task']}
#SBATCH --time={cc['time']}
{partition}#SBATCH --output={job}-%j.out
{modules}source {cc['venv_path']}/bin/activate
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd {remote}
python -u main.py run --config config/config.yaml{task_arg}{model_arg} \
    --provider {provider} --seed {seed} --out {out_file}
echo "=== EXIT $? ==="
"""


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--config', default=os.path.join(ROOT, 'config', 'config.yaml'))
    ap.add_argument('--task', default=None, help='single task (override config)')
    ap.add_argument('--tasks', default=None,
                    help="comma-separated tasks, or 'all' for the full set")
    ap.add_argument('--model', default=None,
                    help='single model: a config/models.yaml key or a path')
    ap.add_argument('--models', default=None,
                    help="comma-separated models.yaml keys (default: registry `default`)")
    ap.add_argument('--seed', type=int, default=None)
    ap.add_argument('--seeds', default=None, help='comma-separated seeds')
    a = ap.parse_args()

    cfg = yaml.safe_load(open(a.config))
    cc = (cfg.get('compute') or {}).get('cluster') or {}
    if not cc:
        sys.exit('config has no compute.cluster block')
    user = _env('CLUSTER_USER')
    key = os.path.expanduser(_env('CLUSTER_SSH_KEY') or '')
    if not user or not key:
        sys.exit('CLUSTER_USER / CLUSTER_SSH_KEY not set (env or .env)')
    host = f"{user}@{cc['host']}"
    ssh = ['ssh', '-i', key, '-o', 'BatchMode=yes', host]
    # resolve any $SCRATCH / $HOME in remote_dir to absolute paths up front
    rr = _run(ssh + ['echo "$SCRATCH"; echo "$HOME"'])
    scratch, home = (rr.stdout.strip().split('\n') + ['', ''])[:2]
    remote = cc['remote_dir'].replace('$SCRATCH', scratch).replace('$HOME', home)

    if a.tasks:
        tasks = ALL_TASKS if a.tasks == 'all' else [t.strip() for t in a.tasks.split(',')]
    else:
        tasks = [a.task or cfg.get('task')]
    if a.seeds:
        seeds = [int(s) for s in a.seeds.split(',')]
    else:
        seeds = [a.seed if a.seed is not None else (cfg.get('eval') or {}).get('seed', 42)]
    from src.edge import models as model_reg
    if a.models:
        model_keys = [m.strip() for m in a.models.split(',') if m.strip()]
    elif a.model:
        model_keys = [a.model]
    elif cfg.get('model'):
        model_keys = [cfg['model']]
    else:
        model_keys = model_reg.default_models()
    if not model_keys:
        sys.exit('no model given: pass --model/--models or set `default` in config/models.yaml')

    grid = [(t, s) for t in tasks for s in seeds]
    print(f"submitting {len(grid) * len(model_keys)} job(s): "
          f"models={model_keys} tasks={tasks} seeds={seeds}")

    print(f"[1/3] rsync project -> {host}:{remote}")
    _run(ssh + [f'mkdir -p {remote}'])
    rsync_base = ['rsync', '-az', '-e', f'ssh -i {key} -o BatchMode=yes']
    _run(rsync_base + ['--relative'] +
         [os.path.join(ROOT, '.', p) for p in ('src', 'config', 'data', 'main.py')] +
         [f'{host}:{remote}/'])

    print('[2/3] write + [3/3] submit each job')
    submitted = []
    for mkey in model_keys:
        provider, model_str = model_reg.resolve(mkey)
        provider = provider or 'local'
        mtag = re.sub(r'[^A-Za-z0-9._-]', '-', mkey)
        for task, seed in grid:
            job = f"edge_{mtag}_{task}_s{seed}"
            out_file = f"results/{mtag}_{task}_s{seed}.jsonl"
            sbatch = _sbatch(cc, job, remote, task, seed, model_str, out_file, provider)
            _run(ssh + [f'cat > {remote}/{job}.sbatch <<\'SBEOF\'\n{sbatch}SBEOF'])
            out = _run(ssh + [f'cd {remote} && sbatch --parsable {job}.sbatch'])
            jid = out.stdout.strip()
            submitted.append((jid, job))
            print(f"  submitted {jid}  {job}  ({provider}:{model_str})")
    print(f"\n{len(submitted)} jobs submitted. monitor: ssh {host} squeue -u $USER")
    print(f"results land in {remote}/results/<model>_<task>_s<seed>.jsonl (+ .xlsx)")


if __name__ == '__main__':
    main()
