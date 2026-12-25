"""Check which SDK releases the container workflow can select."""

import importlib.util
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch


SCRIPT = Path(__file__).resolve().parents[2] / "scripts/resolve_container_release.py"
spec = importlib.util.spec_from_file_location("resolve_container_release", SCRIPT)
resolver = importlib.util.module_from_spec(spec)
spec.loader.exec_module(resolver)
SDK = "2listic/coral-cpp"


class ContainerRelease(unittest.TestCase):
    def test_missing_stable_sdk_stops_resolution(self):
        with patch.object(resolver, "get_json", side_effect=[
            ({"token": "test"}, {}),
            ({"tags": ["main", "latest", "v2.0.0-rc1"]}, {}),
        ]) as get:
            with self.assertRaisesRegex(ValueError, "no published stable"):
                resolver.resolve(SDK)
        self.assertEqual(get.call_count, 2)

    def test_rejects_a_second_package(self):
        result = subprocess.run(
            [sys.executable, SCRIPT, SDK, "2listic/coral"],
            text=True, capture_output=True, check=False,
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Usage", result.stderr)

    def test_pins_highest_stable_sdk_digest(self):
        digest = "sha256:" + "a" * 64
        index = {"manifests": [
            {"platform": {"os": "linux", "architecture": arch}}
            for arch in ("amd64", "arm64")
        ]}
        with patch.object(resolver, "get_json", side_effect=[
            ({"token": "test"}, {}),
            ({"tags": ["v1.10.0", "v1.9.9", "v2.0.0-rc1"]}, {}),
            (index, {"Docker-Content-Digest": digest}),
        ]) as get:
            self.assertEqual(resolver.resolve(SDK), f"ghcr.io/{SDK}:v1.10.0@{digest}")
        self.assertEqual(get.call_args.args[0], f"https://ghcr.io/v2/{SDK}/manifests/v1.10.0")
