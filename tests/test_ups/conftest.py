"""Per-test fixtures giving every router test virgin roots and an empty ledger."""

from collections.abc import Iterator

import pytest

from src.utils.ups import path_router


@pytest.fixture(autouse=True)
def fresh_router(tmp_path_factory: pytest.TempPathFactory) -> Iterator[None]:
    """
    Redirect all three roots into a per-test pytest temporary directory.

    `path_router.initialise()` to fresh roots also clears the usage
    ledger, so every test starts with virgin roots and no recorded grants
    or claims.
    """
    roots = tmp_path_factory.mktemp("router-test-roots")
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
