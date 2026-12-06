import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


@pytest.fixture(scope="session")
def raw():
    from src.data_loader import load_raw_data

    return load_raw_data()


@pytest.fixture(scope="session")
def split(raw):
    from src.data_loader import get_train_test_split

    return get_train_test_split(raw, persist=False)
