import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


@pytest.fixture(scope="session")
def raw_dir(tmp_path_factory):
    from fraud.synthetic import write
    return write(tmp_path_factory.mktemp("raw"), n=12_000, days=30, seed=1)


@pytest.fixture(scope="session")
def pipeline_out(raw_dir, tmp_path_factory):
    """Run the whole pipeline once on the synthetic data (about 20 s)."""
    from fraud.pipeline import main
    out = tmp_path_factory.mktemp("run")
    report = main(["--raw", str(raw_dir), "--out", str(out), "--train-end", "18", "--valid-end", "22", "--stream-days", "3"])
    return out, report
