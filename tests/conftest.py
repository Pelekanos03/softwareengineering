import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ.setdefault("TQDM_DISABLE", "1")


@pytest.fixture(scope="session")
def log():
    from bpm.data_loader import load_log

    return load_log()
