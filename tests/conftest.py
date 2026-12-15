"""Shared fixtures for the whole test suite."""

from collections.abc import Iterator

import pytest

from src.utils.ups import path_router


@pytest.fixture(autouse=True, scope="module")
def isolated_path_roots(tmp_path_factory: pytest.TempPathFactory) -> Iterator[None]:
    """
    Redirect all three path roots into a per-module pytest temporary directory.

    Tests must never touch the real machine. This is the only place roots
    are overridden, the previous roots are restored afterwards.
    """
    roots = tmp_path_factory.mktemp("path-roots")
    saved = {
        "data_root": path_router.data_root,
        "cache_root": path_router.cache_root,
        "tmp_root": path_router.tmp_root,
    }
    path_router.initialise(
        data_root=roots / "data",
        cache_root=roots / "cache",
        tmp_root=roots / "tmp",
    )
    yield
    path_router.initialise(**saved)
