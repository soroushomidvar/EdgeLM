#!/usr/bin/env python
"""Single entry point.

  python main.py run        [eval flags]   # run a task (default; reads config/config.yaml)
  python main.py download   [--force ...]  # fetch all task data into data/<task>/
  python main.py submit     [--task ...]   # submit a run to a SLURM cluster

`run` is the default, so the sub-command may be omitted:

  python main.py
  python main.py run
  python main.py --task entity_matching --model Qwen/Qwen3-4B

Flags after the sub-command pass straight through to the underlying action
(see `python main.py run -h`). The logic lives in src/edge/harness.py,
src/data_download.py, and src/submit_cluster.py.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

COMMANDS = {
    'run':      ('src.edge.harness',    'run the wrangling tasks and write the Excel reports'),
    'download': ('src.data_download',   'download all task datasets into data/<task>/'),
    'submit':   ('src.submit_cluster',  'submit a run to a SLURM cluster'),
}
ALIASES = {'eval': 'run', 'fetch': 'download'}


def _usage():
    print("usage: python main.py <command> [flags]\n\ncommands:")
    for name, (_, desc) in COMMANDS.items():
        print(f"  {name:10} {desc}")
    print("\n'run' is the default if no command is given. "
          "Pass -h after a command for its flags.")


def main():
    args = sys.argv[1:]
    if args and args[0] in ('-h', '--help', 'help'):
        _usage()
        return
    cmd = 'run'
    if args and not args[0].startswith('-'):
        cmd = ALIASES.get(args[0], args[0])
        args = args[1:]
        if cmd not in COMMANDS:
            _usage()
            sys.exit(f"\nunknown command: {sys.argv[1]!r}")
    module_name = COMMANDS[cmd][0]
    sys.argv = [f"main.py {cmd}"] + args
    mod = __import__(module_name, fromlist=['main'])
    mod.main()


if __name__ == '__main__':
    main()
