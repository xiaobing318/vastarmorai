from pathlib import Path

import pytest


def test_collected_modules_match_their_source_files(request: pytest.FixtureRequest) -> None:
    for item in request.session.items:
        assert Path(item.module.__file__).resolve() == Path(item.path).resolve(), item.nodeid
