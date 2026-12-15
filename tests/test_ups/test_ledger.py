"""Usage-ledger tests: contents, clearing on root change, no-op re-init."""

from src.utils.ups import path_router
from src.utils.ups.core import PathRoot


def test_ledger_records_grants_in_order() -> None:
    """Grants appear in grant order with their root, slice and forced flag."""
    cache = path_router.get_cache_path("metrics.parquet", target_module="search_module")
    data = path_router.get_data_path(target_module="search_module")

    grants = path_router.ledger

    assert [grant.resolved_path for grant in grants] == [cache, data]
    assert grants[0].root_kind is PathRoot.CACHE
    assert grants[0].module_slice == "search_module"
    assert grants[0].resolved_path == cache
    assert grants[0].forced is False
    assert grants[1].root_kind is PathRoot.DATA
    assert grants[1].module_slice == "search_module"
    assert grants[1].resolved_path == data


def test_dynamic_helper_grants_carry_the_shared_slice() -> None:
    """Shared-dir exception: dynamic-helper grants are recorded under `shared`."""
    resolved = path_router.raw_dataset_path("persuade")

    grant = path_router.ledger[-1]

    assert grant.root_kind is PathRoot.DATA
    assert grant.module_slice == "shared"
    assert grant.resolved_path == resolved
    assert grant.forced is False


def test_ledger_is_cleared_when_a_root_changes() -> None:
    """Outstanding grants refer to the previous roots, so a change clears them."""
    path_router.get_data_path("probe.json", target_module="search_module", is_file=True)
    assert path_router.ledger

    path_router.initialise(cache_root=path_router.cache_root / "moved")

    assert path_router.ledger == ()


def test_noop_initialise_keeps_the_ledger() -> None:
    """Calling `path_router.initialise()` without arguments clears nothing."""
    path_router.get_data_path("probe.json", target_module="search_module", is_file=True)
    before = path_router.ledger

    path_router.initialise()

    assert path_router.ledger == before


def test_reinitialising_the_same_roots_keeps_the_ledger() -> None:
    """Only an actual root *change* clears the ledger, not a restatement."""
    path_router.get_data_path("probe.json", target_module="search_module", is_file=True)
    before = path_router.ledger

    path_router.initialise(
        data_root=path_router.data_root,
        cache_root=path_router.cache_root,
        tmp_root=path_router.tmp_root,
    )

    assert path_router.ledger == before
