"""The arch goldens cover every deployment of `presets/` (tests/golden/arch/README.md)."""

import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parent / "golden/arch/deployments.py"


@pytest.mark.presets
@pytest.mark.needs_binary
def test_every_preset_deployment_is_listed():
    done = subprocess.run([sys.executable, str(SCRIPT), "--check"], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
