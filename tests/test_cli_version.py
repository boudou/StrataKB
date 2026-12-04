"""Tests for `stratakb --version`: the version on stdout, exit code 0, and no
config file, database or server touched.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tomllib
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

import stratakb
from stratakb import cli


def test_version_prints_the_version_and_exits_0(capsys):
    serve = MagicMock()
    with patch("stratakb.mcp_server.main", serve), pytest.raises(SystemExit) as exit_info:
        cli.main(["--version"])
    assert exit_info.value.code == 0
    captured = capsys.readouterr()
    assert captured.out == f"stratakb {stratakb.__version__}\n"
    assert captured.err == ""
    serve.assert_not_called()


def test_version_command_reads_no_config_or_database(tmp_path):
    # The installed command, with a database nothing listens on and a config
    # file that does not exist: neither is read
    data = tomllib.loads((Path(__file__).parent.parent / "pyproject.toml").read_text("utf-8"))
    env = {
        **os.environ,
        "DATABASE_URL": "postgresql://u:p@127.0.0.1:1/x",
        "STRATAKB_CONFIG": str(tmp_path / "missing.toml"),
    }
    done = subprocess.run(
        [sys.executable, "-m", "stratakb", "--version"],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert done.returncode == 0, done.stderr
    assert done.stdout == f"stratakb {data['project']['version']}\n"
    assert done.stderr == ""
