# Copyright (C) 2026 by Luca Heltai
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Prepare-only launcher tests use fixture files, never a physical liver run."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

RUNNER = Path(__file__).resolve().parents[2] / 'tutorials/liver_icar/run_case.py'


class LiverRunner(unittest.TestCase):
    def prepare_driving(self, root):
        source = RUNNER.parents[2] / 'data/liver_systemic'
        target = root / 'build/data/liver_systemic'
        for path in source.rglob('*.in'):
            output = target / path.relative_to(source).with_suffix('')
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(path.read_text().replace(
                '@TEST_DATA_DIR@', str(root / 'build/data')))
        return target

    def test_tiny_rank_policy(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            self.prepare_driving(root)
            assets = root / 'assets'
            for name, content in {
                    'meshes/small.msh': 'prepare-only mesh placeholder',
                    'network/manifest': 'prepare-only manifest placeholder'}.items():
                path = assets / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(content)
            for ranks, solver in ((1, 'umfpack'), (4, 'iterative')):
                output = root / f'run-{ranks}'
                subprocess.run([sys.executable, str(RUNNER), '--profile', 'tiny',
                                '--ranks', str(ranks), '--duration', '.8', '--prepare-only',
                                '--build-dir', str(root / 'build'),
                                '--assets-dir', str(assets), '--output', str(output)],
                               check=True, capture_output=True, text=True, cwd=root)
                parameters = (output / 'parameters.prm').read_text()
                self.assertIn('set Type = ' + solver, parameters)
                if ranks > 1:
                    self.assertIn('set Maximum replicated flow inverse DoFs = 2048', parameters)
                    self.assertIn('set Maximum materialized Schur DoFs = 512', parameters)
                metadata = json.loads((output / 'run.json').read_text())
                self.assertEqual(metadata['ranks'], ranks)
                common = (output / 'common.prm').read_text().split('subsection MetricFlowSystem')[0]
                self.assertNotIn('Number of refinement cycles', common)

    def test_signed_flow_and_time_dependent_venous_pressure(self):
        for case, initial, final in (
                ('normal_pressure', 7.2, 8.),
                ('severe_hypertension', 120. / 11., 11.636)):
            with self.subTest(case=case), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                driving = self.prepare_driving(root)
                assets = root / 'assets'
                for name in ('meshes/small.msh', 'network/manifest'):
                    path = assets / name
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_text('prepare-only placeholder')
                output = root / 'run'
                result = subprocess.run([
                    sys.executable, str(RUNNER), '--profile', 'tiny',
                    '--driving-case', case, '--prepare-only',
                    '--build-dir', str(root / 'build'),
                    '--assets-dir', str(assets), '--output', str(output)],
                    capture_output=True, text=True, cwd=root)
                self.assertEqual(result.returncode, 0, result.stderr)
                common = (output / 'common.prm').read_text()
                self.assertIn(str(driving / case / 'inflow.csv'), common)
                self.assertIn('set Venous pressure CSV file = ' +
                              str(driving / case / 'venous.csv'), common)
                self.assertNotIn('inlet_ha.csv', common)
                self.assertIn('set Initial time = ' + format(initial, '.17g'), common)
                self.assertIn('set Final time = ' + format(final, '.17g'), common)
                metadata = json.loads((output / 'run.json').read_text())
                self.assertEqual(metadata['initial_time_s'], initial)
                self.assertEqual(metadata['final_time_s'], final)
                self.assertEqual(metadata['driving_case'], case)
                self.assertIn('systemic/' + case + '/venous.csv', metadata['sha256'])
                self.assertIn('earlier terminal-sum inputs', metadata['validation_scope'])

    def test_reject_modified_or_missing_series(self):
        for change in ('missing', 'modified', 'truncated'):
            with self.subTest(change=change), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                driving = self.prepare_driving(root)
                assets = root / 'assets'
                for name in ('meshes/small.msh', 'network/manifest'):
                    path = assets / name
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_text('prepare-only placeholder')
                pressure = driving / 'normal_pressure/venous.csv'
                if change == 'missing':
                    pressure.unlink()
                elif change == 'modified':
                    pressure.write_text(pressure.read_text().replace(
                        '752.5069580078125', '1000'))
                elif change == 'truncated':
                    pressure.write_text('time_s,pressure_Pa\n0,750\n7,800\n')
                output = root / 'run'
                result = subprocess.run([
                    sys.executable, str(RUNNER), '--prepare-only',
                    '--build-dir', str(root / 'build'),
                    '--assets-dir', str(assets), '--output', str(output)],
                    capture_output=True, text=True, cwd=root)
                self.assertNotEqual(result.returncode, 0)
                self.assertFalse(output.exists())


if __name__ == '__main__':
    unittest.main()
