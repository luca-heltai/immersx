#!/usr/bin/env python3
# Copyright (C) 2026 by Luca Heltai
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Prepare or run one coupled IRCAD12 profile using an extracted asset bundle."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys


PROFILES = {
    'tiny': ('small', 1, .8, .01),
    'small': ('small', 4, .8, .01),
    'medium': ('medium', 8, .002, .002),
    'large': ('large', 112, .002, .002),
}
DRIVING_WINDOWS = {
    'normal_pressure': (7.2, 8.),
    'severe_hypertension': (120. / 11., 11.636),
}
AUDITED_DURATIONS = {
    'tiny': .002, 'small': .002, 'medium': .02, 'large': .002,
}
AUDITED_CONFIGURATIONS = {
    'tiny': ('iterative solver on 4 MPI ranks with manual flow direct limit 2048 '
             'and Schur limit 512, overriding the serial UMFPACK default'),
    'small': 'MUMPS on 4 MPI ranks',
    'medium': 'iterative solver on 8 MPI ranks',
    'large': 'iterative solver on 112 MPI ranks',
}
TOLERANCE_KEYS = {
    'Area absolute tolerance fraction', 'Velocity absolute tolerance',
    'Capacitor pressure absolute tolerance', 'Absolute error tolerance',
    'Relative error tolerance', 'Displacement absolute tolerance',
    'Wall pressure absolute tolerance',
}


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def check_series(path, column, initial, final):
    previous = None
    times = []
    with path.open(newline='') as stream:
        for row in csv.DictReader(stream):
            time, value = float(row['time_s']), float(row[column])
            if not math.isfinite(time) or not math.isfinite(value):
                raise ValueError(f'The {path.name} CSV contains nonfinite data')
            if previous is not None and time <= previous:
                raise ValueError(f'The {path.name} CSV times must increase strictly')
            previous = time
            times.append(time)
    if len(times) < 2 or times[0] > initial or times[-1] < final:
        raise ValueError(f'The {path.name} CSV does not cover the requested interval')


def render(text, tokens, assets, profile, output, build):
    for token, value in tokens.items():
        text = text.replace(token, str(value))
    text = text.replace(str(build / 'data/liver_icar/assets'), str(assets))
    text = text.replace(str(build / f'test_output/liver_icar/{profile}'), str(output))
    if re.search(r'@[A-Z_]+@', text):
        raise ValueError('An unresolved CMake token remains in a parameter file')
    return text


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--build-dir', type=Path, required=True)
    parser.add_argument('--assets-dir', type=Path)
    parser.add_argument('--output', type=Path, required=True,
                        help='New run directory; existing directories are refused')
    parser.add_argument('--profile', choices=PROFILES, default='tiny')
    parser.add_argument('--driving-case', choices=DRIVING_WINDOWS,
                        default='normal_pressure',
                        help='Z-Anatomy systemic history; use its final recorded beat')
    parser.add_argument('--duration', type=float,
                        help=('Seconds from the final beat start, within the native history; '
                              'defaults: tiny/small one beat, medium/large 0.002'))
    parser.add_argument('--output-period', type=float,
                        help=('Output interval in seconds; defaults: '
                              'tiny/small 0.01, medium/large 0.002'))
    parser.add_argument('--ranks', type=int,
                        help='Default ranks: tiny 1, small 4, medium 8, large 112')
    parser.add_argument('--solid-viscosity', type=float, default=4.2,
                        help='Native eta coefficient in Pa s; zero is the undamped control')
    parser.add_argument('--tolerance-scale', type=float, default=1.,
                        help='Scale every absolute tolerance and the relative tolerance')
    parser.add_argument('--prepare-only', action='store_true',
                        help='Write concrete parameters and run metadata without execution')
    args = parser.parse_args()
    try:
        (mesh, default_ranks, default_duration,
         default_period) = PROFILES[args.profile]
        initial, horizon = DRIVING_WINDOWS[args.driving_case]
        available_duration = horizon - initial
        duration = (args.duration if args.duration is not None
                    else min(default_duration, available_duration))
        if (not math.isfinite(duration) or duration <= 0 or
                (duration > available_duration and not math.isclose(
                    duration, available_duration, rel_tol=0., abs_tol=1e-12))):
            raise ValueError('--duration must be finite, positive and within the native history')
        requested_period = (args.output_period if args.output_period is not None
                            else default_period)
        if not math.isfinite(requested_period) or requested_period <= 0:
            raise ValueError('--output-period must be finite and positive')
        output_period = min(requested_period, duration)
        final = min(horizon, initial + duration)
        if final <= initial:
            raise ValueError('--duration cannot advance the start time')
        if initial + output_period <= initial:
            raise ValueError('--output-period cannot advance the start time')
        if not math.isfinite(args.solid_viscosity) or args.solid_viscosity < 0:
            raise ValueError('--solid-viscosity must be finite and nonnegative')
        if not math.isfinite(args.tolerance_scale) or args.tolerance_scale <= 0:
            raise ValueError('--tolerance-scale must be finite and positive')
        source = Path(__file__).resolve().parents[2]
        build, output = args.build_dir.resolve(), args.output.resolve()
        assets = (args.assets_dir or build / 'data/liver_icar/assets').resolve()
        for path in (source, build, output, assets):
            if '\n' in str(path) or '\r' in str(path):
                raise ValueError('Parameter paths cannot contain line breaks')
        ranks = args.ranks if args.ranks is not None else default_ranks
        if ranks < 1:
            raise ValueError('Ranks must be positive')
        systemic = build / 'data/liver_systemic'
        driving = systemic / args.driving_case
        driving_inputs = [driving / 'inflow.csv', driving / 'venous.csv',
                          systemic / (args.driving_case + '.prm'),
                          systemic / 'provenance.json']
        inputs = [assets / f'meshes/{mesh}.msh', assets / 'network/manifest']
        for path in inputs + driving_inputs:
            if not path.is_file():
                raise ValueError(f'Missing asset: {path}')
        inputs.extend(sorted(path for path in (assets / 'network').iterdir()
                             if path.is_file() and path.name != 'manifest'))
        check_series(driving / 'inflow.csv', 'flow_m3_s', initial, final)
        check_series(driving / 'venous.csv', 'pressure_Pa', initial, final)
        provenance = json.loads((systemic / 'provenance.json').read_text())
        expected = provenance['cases'][args.driving_case]['native_input_sha256']
        for name in ('inflow.csv', 'venous.csv'):
            if sha256(driving / name) != expected[name]:
                raise ValueError(f'The {name} CSV does not match the Z-Anatomy provenance')
        executable = build / 'metric_flow_x_elastodynamics'
        if not executable.is_file() and (build / (executable.name + '_debug')).is_file():
            executable = build / (executable.name + '_debug')
        if not args.prepare_only and not executable.is_file():
            raise ValueError(f'Missing coupled executable: {executable}')
        command = [str(executable), str(output / 'parameters.prm')]
        if ranks > 1:
            launcher = shutil.which('mpirun')
            if launcher is None and not args.prepare_only:
                raise ValueError('mpirun is not available')
            command = [launcher or 'mpirun', '-np', str(ranks)] + command
        templates = source / 'data/liver_icar'
        tokens = {'@IMMERSX_SOURCE_DIR@': source, '@IMMERSX_BINARY_DIR@': build,
                  '@TEST_DATA_DIR@': build / 'data',
                  '@TEST_OUTPUT_DIR@': build / 'test_output'}
        common = render((templates / 'common.prm.in').read_text(), tokens,
                        assets, args.profile, output, build)
        common = common.replace(
            'include ' + str(systemic / 'normal_pressure.prm'),
            (systemic / (args.driving_case + '.prm')).read_text().rstrip())
        lines = []
        for line in common.splitlines():
            match = re.fullmatch(r'(\s*set ([^=]+?)\s*=\s*)([^#]+)', line)
            if match:
                key, value = match[2].strip(), match[3].strip()
                if key in TOLERANCE_KEYS:
                    line = match[1] + format(float(value) * args.tolerance_scale, '.17g')
                elif key == 'Initial time':
                    line = match[1] + format(initial, '.17g')
                elif key == 'Final time':
                    line = match[1] + format(final, '.17g')
                elif key == 'Time interval between each output':
                    line = match[1] + format(output_period, '.17g')
                elif key == 'Viscosity eta':
                    line = match[1] + format(args.solid_viscosity, '.17g')
            lines.append(line)
        common = '\n'.join(lines) + '\n'
        parameters = render((templates / f'{args.profile}.prm.in').read_text(),
                            tokens, assets, args.profile, output, build)
        parameters = re.sub(r'^include .+$', f'include {output / "common.prm"}',
                            parameters, count=1, flags=re.MULTILINE)
        if args.profile == 'tiny' and ranks > 1:
            parameters = parameters.replace(
                'set Type = umfpack',
                'set Type = iterative\n'
                '      set Maximum replicated flow inverse DoFs = 2048\n'
                '      set Maximum materialized Schur DoFs = 512')
        output.mkdir(parents=True, exist_ok=False)
        (output / 'common.prm').write_text(common)
        (output / 'parameters.prm').write_text(parameters)
        audited_duration = AUDITED_DURATIONS[args.profile]
        metadata = {'profile': args.profile, 'ranks': ranks,
                    'driving_case': args.driving_case,
                    'driving_provenance': provenance,
                    'duration_s': duration, 'output_period_s': output_period,
                    'requested_output_period_s': requested_period,
                    'current_runtime_audited_duration_s': audited_duration,
                    'initial_time_s': initial, 'final_time_s': final,
                    'solid_viscosity_Pa_s': args.solid_viscosity,
                    'tolerance_scale': args.tolerance_scale, 'command': command,
                    'status': 'prepared',
                    'unvalidated_scale_profile': (
                      args.profile in ('medium', 'large') and
                      duration > audited_duration),
                    'validation_scope': (
                      f'The historical b4d85cb6 audit covers {audited_duration:g} s '
                      f'for {args.profile}: {AUDITED_CONFIGURATIONS[args.profile]}. '
                      'The small 0.8 s reference uses the earlier a92bee56 runtime. '
                      'These audits used earlier terminal-sum inputs, not the current '
                      'Z-Anatomy vessel probes. Every new run needs its own audits; startup and conservation '
                      'checks do not establish physiological validation.'),
                    'sha256': {str(path.relative_to(assets)): sha256(path) for path in inputs}}
        metadata['sha256'].update({
            'systemic/' + str(path.relative_to(systemic)): sha256(path)
            for path in driving_inputs})
        metadata['sha256']['common.prm'] = sha256(output / 'common.prm')
        metadata['sha256']['parameters.prm'] = sha256(output / 'parameters.prm')
        manifest = output / 'run.json'
        manifest.write_text(json.dumps(metadata, indent=2) + '\n')
        print(shlex.join(command), flush=True)
        if metadata['unvalidated_scale_profile']:
            print('The requested interval exceeds the audited duration for this scale; see run.json.', file=sys.stderr)
        if args.prepare_only:
            return 0
        with (output / 'run.log').open('w') as log:
            result = subprocess.run(command, cwd=output, stdout=log,
                                    stderr=subprocess.STDOUT, check=False)
        metadata.update(status='finished', exit_code=result.returncode)
        manifest.write_text(json.dumps(metadata, indent=2) + '\n')
        print(f'Exit {result.returncode}; log: {output / "run.log"}')
        return result.returncode
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))


if __name__ == '__main__':
    sys.exit(main())
