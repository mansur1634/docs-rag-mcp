import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

FIXTURE = Path(__file__).parent / "fixture_docs"


@pytest.fixture
def fixture_docs() -> Path:
    return FIXTURE
