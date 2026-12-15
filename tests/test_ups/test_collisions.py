"""Collision-rule tests: cross-claim raises, `force` overrides, `shared` semantics."""

import types
from pathlib import Path

import pytest

from src.utils.ups import path_router

SHARED = "shared"


def test_slice_claim_colliding_with_shared_raises() -> None:
    """A module-slice grant colliding with a `shared` claim raises."""
    path_router.model_path("classifier.pkl")

    with pytest.raises(ValueError, match="already claimed by module slice 'shared'"):
        path_router.get_data_path("", target_module="models")


def test_shared_claim_colliding_with_slice_raises() -> None:
    """The reverse order collides too: `shared` first, module slice second."""
    path_router.get_data_path("", target_module="models")

    with pytest.raises(ValueError, match="already claimed by module slice 'models'"):
        path_router.model_path("classifier.pkl")


def test_force_overrides_a_collision_and_is_recorded() -> None:
    """`force=True` allows the override and the grant is recorded as forced."""
    path_router.get_data_path("", target_module="models")

    resolved = path_router.model_path("classifier.pkl", force=True)

    assert resolved == path_router.data_root / "models" / "classifier.pkl"
    grant = path_router.ledger[-1]
    assert grant.module_slice == SHARED
    assert grant.resolved_path == resolved
    assert grant.forced is True


def test_force_on_a_sliced_override_is_recorded_with_the_slice() -> None:
    """A forced sliced grant keeps the claiming slice in its ledger record."""
    path_router.model_path("classifier.pkl")

    resolved = path_router.get_data_path("", target_module="models", force=True)

    assert resolved == path_router.data_root / "models"
    grant = path_router.ledger[-1]
    assert grant.module_slice == "models"
    assert grant.forced is True


def test_same_slice_regrant_does_not_raise() -> None:
    """Re-claiming your own slice never raises."""
    first = path_router.get_data_path("metrics.parquet", target_module="search_module")
    second = path_router.get_data_path("metrics.parquet", target_module="search_module")

    assert first == second
    assert all(grant.module_slice == "search_module" for grant in path_router.ledger)
    assert all(not grant.forced for grant in path_router.ledger)


def test_shared_regrant_does_not_raise() -> None:
    """
    Dynamic helpers from different callers share their root directories.

    Shared-dir exception: the helpers claim as `shared` regardless of the
    calling module, so the production pipeline (framer + extractors in one
    process) never trips the collision guard.
    """

    def caller() -> Path:
        return path_router.model_path("classifier.pkl")

    synthetic_framer = types.FunctionType(
        caller.__code__,
        {"__file__": "/synthetic/framer.py", "path_router": path_router},
    )
    synthetic_extractor = types.FunctionType(
        caller.__code__,
        {"__file__": "/synthetic/extractor.py", "path_router": path_router},
    )

    framer_path = synthetic_framer()
    extractor_path = synthetic_extractor()

    assert framer_path == extractor_path
    assert framer_path == path_router.data_root / "models" / "classifier.pkl"
    assert all(grant.module_slice == SHARED for grant in path_router.ledger)


def test_distinct_dynamic_helpers_under_one_shared_directory_do_not_raise() -> None:
    """File claims on the same shared parent coexist under the `shared` slice."""
    model = path_router.model_path("classifier.pkl")
    vectorizer = path_router.model_path("vectorizer.pkl")

    assert model.parent == vectorizer.parent == path_router.data_root / "models"
    assert [grant.resolved_path for grant in path_router.ledger] == [model, vectorizer]


def test_distinct_shared_subdirectories_do_not_collide() -> None:
    """Different shared subdirectories are independent claims."""
    raw = path_router.raw_dataset_path("persuade")
    processed = path_router.processed_dataset_path("persuade")

    assert raw == path_router.data_root / "raw_datasets" / "persuade"
    assert processed == path_router.data_root / "processed_dataset" / "persuade"


def test_dynamic_dir_name_claims_the_directory_itself() -> None:
    """A dynamic name without a suffix claims the named directory, not its parent."""
    resolved = path_router.raw_dataset_path("mp_frame_corpus")

    assert resolved == path_router.data_root / "raw_datasets" / "mp_frame_corpus"
    assert resolved.is_dir()
    # A second shared claim on the same directory must not raise.
    assert path_router.raw_dataset_path("mp_frame_corpus") == resolved


def test_model_directory_resolves_under_the_shared_models_tree() -> None:
    """`model_directory` claims `<data>/models/<name>[/<subpath>]` as `shared`."""
    resolved = path_router.model_directory(
        "ModernBertFramer", "modernbert-fingerprint-0.1"
    )

    assert resolved == (
        path_router.data_root
        / "models"
        / "ModernBertFramer"
        / "modernbert-fingerprint-0.1"
    )
    assert resolved.is_dir()
    assert path_router.ledger[-1].module_slice == SHARED
    # A second shared claim on the same directory must not raise.
    assert (
        path_router.model_directory("ModernBertFramer", "modernbert-fingerprint-0.1")
        == resolved
    )


def test_model_directory_sanitises_the_family_name_but_not_the_subpath() -> None:
    """Family names are sanitised; subpaths are validated verbatim."""
    family = path_router.model_directory("my model-family")
    versioned = path_router.model_directory("my model-family", "modernbert-abc-0.1")

    assert family == path_router.data_root / "models" / "my_model_family"
    assert versioned == family / "modernbert-abc-0.1"


def test_model_directory_rejects_escaping_subpaths() -> None:
    """A subpath that steps above its root is refused."""
    with pytest.raises(ValueError, match="stay inside its root"):
        path_router.model_directory("ModernBertFramer", "../escape")


def test_cross_slice_sliced_getters_never_collide() -> None:
    """Different module slices resolve to different directories by construction."""
    first = path_router.get_cache_path("shared.bin", target_module="slice_a")
    second = path_router.get_cache_path("shared.bin", target_module="slice_b")

    assert first.parent != second.parent
    assert not any(grant.forced for grant in path_router.ledger)


@pytest.mark.parametrize("helper", ["cache_path"])
def test_cache_helper_claims_the_cache_root_for_files(helper: str) -> None:
    """`cache_path` with a file name claims the cache root itself as `shared`."""
    resolved = getattr(path_router, helper)("probe.bin")

    assert resolved == path_router.cache_root / "probe.bin"
    assert path_router.ledger[-1].module_slice == SHARED
