"""Assemble the original execution layout and invoke the unchanged launchers."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
WORK = ROOT / 'work'
OUT = WORK / 'outputs'
MAPPING = json.loads((ROOT / 'source_map.json').read_text(encoding='utf-8'))['files']

# Each entry is (legacy command, expected output paths relative to work/).
# Report existence is a prerequisite check, not proof of scientific equivalence.
def report(*files):
    return tuple('outputs/results/' + name for name in files)

STAGES = {
    1: [('run_all.bat', report('REPORT.md'))],
    2: [('run_experiments.bat', report('TABLE3_SUPPLIED_FEATURES.md', 'TABLE4_ABLATION.md',
                                      'TABLE6_PROTOCOLS.md', 'TUNING.md', 'SMOOTHING.md'))],
    3: [('run_unseen_norm.bat', report('UNSEEN_NORM.md')),
        ('run_no_ica.bat', report('NO_ICA.md')),
        ('extras/ica_recall.py', report('ICA_RECALL.md')),
        ('run_importance.bat', report('IMPORTANCE.md')),
        ('run_datasize.bat', report('DATASIZE.md')),
        ('run_importance_eye.bat', report('IMPORTANCE.md')),
        ('run_eye_norm.bat', report('EYE_NORM.md')),
        ('run_eye_nosmooth.bat', report('EYE_NOSMOOTH.md')),
        ('run_classifiers.bat', report('CLASSIFIERS.md')),
        ('run_eyesess_preview.bat', ('outputs_eyesess/results/REPORT.md',)),
        ('run_seeds.bat', report('SEEDS.md'))],
    4: [('make_figures_tables.bat', report('SIGNATURES.md', 'INTENSITY.md', 'LABEL_SHUFFLE_TEST.md')),
        ('sd_tables.bat', report('SD_TABLES.md'))],
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inside(root, path):
    if root.resolve() not in path.resolve().parents:
        raise ValueError(f'Path escapes its directory: {path}')
    return path


def prepare():
    """Only copy source files. Never copy/delete outputs or rerun experiments."""
    if WORK.is_symlink() or WORK.resolve() != ROOT / 'work':
        raise RuntimeError('work/ must be an ordinary directory inside this repository.')
    WORK.mkdir(exist_ok=True)
    changed = 0
    for item in MAPPING:
        source = inside(ROOT, ROOT / item['source'])
        dest = inside(WORK, WORK / item['original'])
        if not source.is_file():
            raise FileNotFoundError(f'Missing source: {source}')
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists() or sha(source) != sha(dest):
            shutil.copy2(source, dest)
            changed += 1
        if sha(source) != sha(dest):
            raise RuntimeError(f'Source copy mismatch: {source}')
    print(f'Prepared and verified {len(MAPPING)} original files in work/ ({changed} copied).')
    print(f'Experiment outputs: {OUT}')


def print_plan(stage=None):
    for number, items in STAGES.items():
        if stage is not None and number != stage:
            continue
        print(f'Stage {number:02d}')
        for filename, markers in items:
            print(f'  {filename} -> {", ".join(markers)}')


def require(paths):
    missing = [name for name in paths if not (WORK / name).is_file()]
    if missing:
        raise RuntimeError('Required output missing: ' + ', '.join(missing))


def execute(filename, env):
    print(f'\nRunning original {filename}', flush=True)
    if filename.endswith('.bat'):
        if os.name != 'nt':
            raise RuntimeError('Original launchers require Windows. See README for cross-platform use.')
        # Each batch name is fixed, with no spaces or shell metacharacters.
        cmd = [os.environ.get('COMSPEC', 'cmd.exe'), '/d', '/c', 'call', filename]
    else:
        cmd = [sys.executable, '-u', filename]
    subprocess.run(cmd, cwd=WORK, env=env, check=True)


def run(stage, only=None):
    if os.name != 'nt':
        raise RuntimeError('Numbered launchers require Windows; use prepare and the original Python commands on other platforms.')
    chosen = os.environ.get('SEED7_OUT')
    if chosen and Path(chosen).resolve() != OUT.resolve():
        raise RuntimeError('Unset SEED7_OUT before running the numbered launchers; they intentionally use work/outputs to keep legacy paths consistent.')
    prepare()
    if stage > 1:
        require((*report('REPORT.md'), 'outputs/cache/X.npy'))
    if stage == 4:
        require(tuple(path for _, markers in STAGES[2] for path in markers)
                + tuple(path for _, markers in STAGES[3] for path in markers))
    env = os.environ.copy()
    env['SEED7_OUT'] = str(OUT)
    env['PY'] = f'"{sys.executable}"'
    if sys.version_info[:2] != (3, 11):
        print('Warning: the reported environment is Python 3.11. Activate the intended environment before training.')
    items = STAGES[stage]
    if only:
        items = [item for item in items if item[0] == only]
        if not items:
            raise ValueError(f'{only} is not a command in stage {stage}. Use python reproduce.py plan {stage}.')
    for filename, markers in items:
        # The original auxiliary launchers can wait for other experiments indefinitely.
        predecessors = {'run_datasize.bat': report('IMPORTANCE.md'),
                        'run_importance_eye.bat': report('DATASIZE.md'),
                        'run_eye_norm.bat': report('DATASIZE.md', 'IMPORTANCE.md'),
                        'run_seeds.bat': ('outputs_eyesess/results/REPORT.md',)}
        require(predecessors.get(filename, ()))
        if filename == 'run_eye_norm.bat':
            directory = OUT / 'predictions' / 'exp' / 'importance_eye_v2'
            if len(list(directory.glob('eye_*_t??.npz'))) < 60 or list(directory.glob('*.lock')):
                raise RuntimeError('Finish run_importance_eye.bat before running the eye-normalisation sensitivity analysis.')
        execute(filename, env)
        require(markers)
        print('Expected report paths present (existing reports may be from a previous run).', flush=True)
    print('Stage commands completed. Inspect all original launcher output and generated reports for failures or incomplete results.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest='action', required=True)
    subs.add_parser('prepare', help='assemble and byte-verify the original flat execution layout; no training')
    plan = subs.add_parser('plan', help='print ordered commands; no training or file changes')
    plan.add_argument('stage', nargs='?', type=int, choices=STAGES)
    launch = subs.add_parser('run', help='run an experiment stage on Windows')
    launch.add_argument('stage', type=int, choices=STAGES)
    launch.add_argument('--only', metavar='ORIGINAL_FILENAME', help='run just one command in the selected stage (prerequisites still apply)')
    args = parser.parse_args()
    if args.action == 'prepare':
        prepare()
    elif args.action == 'plan':
        print_plan(args.stage)
    else:
        run(args.stage, args.only)


if __name__ == '__main__':
    try:
        main()
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as exc:
        print(f'STOPPED: {exc}', file=sys.stderr)
        sys.exit(1)
