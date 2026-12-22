"""Read-only process observations for future runs. No lock or launch policy.

Arguments stay in memory. Receipts contain only PIDs, fixed labels, and counts.
Supply only owned job roots, never a Codex or terminal ancestor as a shortcut.
"""
import ctypes
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import time


STAGES = frozenset('''local_reference_sort.py adaptive_reference_sort.py
reference_retrieval.py run_reference_benchmark.py semantic_reference_postprocess.py
reference_fact_backtrack.py system1_vision_benchmark.py d1_vision_benchmark.py
clef_flash_vision_benchmark.py kev_text_benchmark.py kev_pair_gate_benchmark.py
kev_gate_service.py reference_sequential.py fast_reference_sort.py text_backup.py
run_compact_reference_benchmark.py ocr_bounded_paired.py ocr_alternative_benchmark.py
ocr_native_crop_check.py ocr_ctc_model_comparison.py ocr_alternative_pilot.py
benchmark_runtime_lexicon.py experiment_ocr_rotations.py sort_photos.py auto_sort.py
'''.split())
MODULES = frozenset(('mlx_vlm', 'mlx_lm', 'kev.serve'))
NATIVE_OCR = frozenset(('ocr', 'ocr-native'))
PYTHON = re.compile(r'python(?:\d+(?:\.\d+)*)?\Z', re.I)


def executable_path(pid):
    """Best effort native lookup. None includes denied and disappeared processes."""
    try:
        if sys.platform == 'darwin':
            # Local SDK libproc.h: proc_pidpath(int, void *, uint32_t).
            library = ctypes.CDLL('/usr/lib/libproc.dylib')
            probe = library.proc_pidpath
            probe.argtypes = (ctypes.c_int, ctypes.c_void_p, ctypes.c_uint32)
            probe.restype = ctypes.c_int
            buffer = ctypes.create_string_buffer(4096)
            return os.fsdecode(buffer.value) if probe(pid, buffer, len(buffer)) > 0 else None
        if sys.platform.startswith('linux'):
            return os.readlink(f'/proc/{pid}/exe')
    except (OSError, AttributeError):
        pass
    return None


def _command(args, executable):
    """ps flattens argv. Prefer a verified executable prefix, including spaces."""
    if executable and (args == executable or args.startswith(executable + ' ')):
        return executable, args[len(executable):].strip()
    try:
        words = shlex.split(args)
    except ValueError:
        return '', ''
    if not words:
        return '', ''
    # Python launch paths can differ from proc_pidpath because of symlinks.
    return words[0], args[len(words[0]):].strip() if args.startswith(words[0]) else ' '.join(words[1:])


def _classify(args, executable):
    command, tail = _command(args, executable)
    name = Path(executable or command).name
    python = bool(PYTHON.fullmatch(name) or PYTHON.fullmatch(Path(command).name))
    if python:
        # Recognize only the entry point, never a marker inside -c code or data.
        try:
            words = shlex.split(tail)
        except ValueError:
            words = []
        while words and words[0] in ('-u', '-B', '-E', '-I', '-s', '-S', '-O', '-OO'):
            words.pop(0)
        if len(words) >= 2 and words[0] == '-m':
            module = words[1]
            for known in sorted(MODULES):
                if module == known or module.startswith(known + '.'):
                    return 'python', known
        if words and not words[0].startswith('-'):
            # Unquoted paths with spaces lose argv boundaries in ps. Read through .py.
            script = re.match(r'(.+?\.py)(?:\s|$)', ' '.join(words))
            stage = Path(script[1]).name if script else ''
            if stage in STAGES:
                return 'python', stage
        return 'python', None
    if name in NATIVE_OCR:
        return 'native', name
    if name in ('swift', 'swift-frontend'):
        try:
            if any(Path(word).name == 'ocr.swift' for word in shlex.split(tail)):
                return 'native', 'ocr.swift'
        except ValueError:
            pass
    return 'native', None


def inspect_snapshot(text, *, owned_roots=(), resolve=executable_path):
    """Classify a full `ps -ww -axo pid=,ppid=,args=` snapshot in memory.

    Unknown observations do not imply idle. The caller decides their policy.
    A malformed/empty snapshot is incomplete, never a successful empty check.
    """
    roots = set(owned_roots)
    if any(type(pid) is not int or pid <= 0 for pid in roots):
        raise ValueError('Owned roots must be positive integer PIDs.')
    rows, malformed = {}, 0
    for line in text.splitlines():
        if not line.strip():
            continue
        parts = line.split(None, 2)
        try:
            pid, ppid = map(int, parts[:2])
            if len(parts) != 3 or pid <= 0 or ppid < 0 or pid in rows:
                raise ValueError
            rows[pid] = (ppid, parts[2])
        except ValueError:
            malformed += 1
    owned = roots & rows.keys()
    while True:
        descendants = {pid for pid, (ppid, _) in rows.items() if ppid in owned}
        expanded = owned | descendants
        if expanded == owned:
            break
        owned = expanded
    blockers, unknown = [], []
    probe_failures = 0
    for pid, (ppid, args) in rows.items():
        if pid in owned:
            continue
        try:
            executable = resolve(pid)
        except OSError:
            executable = None
        if not executable:
            probe_failures += 1
        kind, stage = _classify(args, executable)
        item = dict(pid=pid, ppid=ppid, kind=kind,
                    evidence='native_path_and_args' if executable else 'args_only')
        if stage:
            blockers.append(dict(item, stage=stage))
        else:
            unknown.append(item)
    complete = bool(rows) and malformed == 0
    return dict(schema=1, snapshot_complete=complete, known_blockers=blockers,
                unknown_observations=unknown, excluded_pids=sorted(owned),
                probe=dict(source='ps_full_args', row_count=len(rows), malformed_rows=malformed,
                           executable_path_unavailable=probe_failures,
                           absent_owned_roots=sorted(roots - rows.keys())),
                limitations=['point_in_time_not_atomic_lock', 'argv_boundaries_flattened_by_ps',
                             'unknown_processes_need_caller_policy', 'custom_workers_can_be_unknown',
                             'process_exit_or_pid_reuse_possible'])


def snapshot(*, owned_roots=()):
    """Collect full arguments without logging them. Never raise raw ps errors."""
    started = time.time()
    try:
        result = subprocess.run(['/bin/ps', '-ww', '-axo', 'pid=,ppid=,args='],
                                capture_output=True, text=True, check=True, timeout=10)
    except (OSError, subprocess.SubprocessError, UnicodeError):
        receipt = inspect_snapshot('', owned_roots=owned_roots)
        receipt['probe']['snapshot_error'] = 'ps_snapshot_failed'
    else:
        receipt = inspect_snapshot(result.stdout, owned_roots=owned_roots)
    receipt['checked_at_unix'] = started
    return receipt
