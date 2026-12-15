"""
PathRouter: the single source of filesystem truth.

Every resolved path looks like:

    <root>/<module_slice>/<subpath>

The "module_slice" states its owner and normally comes from the calling module.

Two constants cover the special cases:

1. "interactive": attributes callers without a file context,
   such as a REPL or `python -c`.
2. "shared": attributes the claims of dynamic helpers, which address shared
   root-level directories by design, for example `<data>/models` or
   `<data>/raw_datasets`. Those claims belong to no single module slice,
   so the caller's slice is never consulted.
"""

import inspect
from pathlib import Path, PurePosixPath
from typing import Final

from src.configuration import config
from src.utils.ups.core import (
    PathRoot,
    parse_portable_segments,
    sanitise_segment,
    single_segment,
)
from src.utils.ups.environment import RepositoryEnvironment
from src.utils.ups.ledger import GrantLedger, PathGrant

# Slice for callers without a file context (REPL, `-c`).
INTERACTIVE_SLICE: Final[str] = "interactive"

# Slice for dynamic helpers that address shared locations.
SHARED_SLICE: Final[str] = "shared"

# Whether the singleton router was already created.
_is_router_instantiated: bool = False


class PathRouter:
    """Route caller-scoped paths under roots."""

    def __init__(self) -> None:
        """Initialise the router with lazily resolved, unclaimed roots."""
        global _is_router_instantiated  # noqa: PLW0603  # pylint: disable=global-statement
        if _is_router_instantiated:
            message = (
                "PathRouter is a singleton and was already instantiated. "
                "Use the module-level `path_router` instance."
            )
            raise RuntimeError(message)
        _is_router_instantiated = True
        self._data_root: Path | None = None
        self._cache_root: Path | None = None
        self._tmp_root: Path | None = None
        self._root_map: dict[PathRoot, Path] | None = None
        self._ledger = GrantLedger()
        self._environment = RepositoryEnvironment()

    @staticmethod
    def _either(current: Path | None, fallback: Path) -> Path:
        """Return the current root unless it is still unset."""
        return current if current is not None else fallback

    @property
    def data_root(self) -> Path:
        """Data root, resolved lazily from the configuration."""
        self._data_root = self._either(self._data_root, config.data_directory)
        return self._data_root

    @property
    def cache_root(self) -> Path:
        """Cache root, resolved lazily from the configuration."""
        self._cache_root = self._either(self._cache_root, config.cache_directory)
        return self._cache_root

    @property
    def tmp_root(self) -> Path:
        """Temporary root, resolved lazily from the configuration."""
        self._tmp_root = self._either(self._tmp_root, config.tmp_directory)
        return self._tmp_root

    @property
    def ledger(self) -> tuple[PathGrant, ...]:
        """Every path grant handed out so far, in grant order."""
        return self._ledger.grants

    def initialise(
        self,
        data_root: Path | None = None,
        cache_root: Path | None = None,
        tmp_root: Path | None = None,
    ) -> None:
        """
        Override roots. This is the single sanctioned injection point.

        Guarantees:

        1. Calling without arguments keeps the currently active roots.
        2. Any real root change clears the usage ledger, because
           outstanding grants refer to the previous roots.
        3. No directories are created in bulk. Creation happens on access.

        Args:
            data_root (Path | None): Replacement data root. None keeps the
                current one.
            cache_root (Path | None): Replacement cache root. None keeps the
                current one.
            tmp_root (Path | None): Replacement temporary root. None keeps
                the current one.
        """

        def changed_root(root: Path | None, current: Path | None) -> bool:
            """Whether the given root is a real change."""
            return root is not None and root != current

        changed = False

        if changed_root(data_root, self._data_root):
            self._data_root = data_root
            changed = True
        if changed_root(cache_root, self._cache_root):
            self._cache_root = cache_root
            changed = True
        if changed_root(tmp_root, self._tmp_root):
            self._tmp_root = tmp_root
            changed = True

        if changed:
            self._ledger.clear()
            self._root_map = None

    # --- Sliced getters ---

    def get_data_path(
        self,
        subpath: str = "",
        target_module: str | None = None,
        *,
        is_file: bool = False,
        force: bool = False,
    ) -> Path:
        """
        Resolve a path under the data root for the calling module.

        Args:
            subpath (str): "/"-separated path inside the module's data
                slice. An empty string names the slice directory itself.
            target_module (str | None): Module slice to attribute the path
                to. When None, the slice is detected from the calling
                frame.
            is_file (bool): Whether the path names a file. A file path
                claims and creates its parent directory, never the file
                itself.
            force (bool): Allow the claim when another module slice already
                owns the target directory.

        Returns:
            Path: The resolved `<data_root>/<module_slice>/<subpath>`
            path. Its directory exists by the time the call returns.

        Raises:
            ValueError: If `subpath` or `target_module` is not one portable
                path segment. Also when the target directory is claimed by
                another module slice and `force` is False.
        """  # noqa: DOC502, Front-facing method, raised by the internal resolver.
        return self._resolve(
            PathRoot.DATA, subpath, target_module, is_file=is_file, force=force
        )

    def get_cache_path(
        self,
        subpath: str = "",
        target_module: str | None = None,
        *,
        is_file: bool = False,
        force: bool = False,
    ) -> Path:
        """
        Resolve a path under the cache root for the calling module.

        Args:
            subpath (str): "/"-separated path inside the module's cache
                slice. An empty string names the slice directory itself.
            target_module (str | None): Module slice to attribute the path
                to. When None, the slice is detected from the calling
                frame.
            is_file (bool): Whether the path names a file. A file path
                claims and creates its parent directory, never the file
                itself.
            force (bool): Allow the claim when another module slice already
                owns the target directory.

        Returns:
            Path: The resolved `<cache_root>/<module_slice>/<subpath>`
            path. Its directory exists by the time the call returns.

        Raises:
            ValueError: If `subpath` or `target_module` is not one portable
                path segment. Also when the target directory is claimed by
                another module slice and `force` is False.
        """  # noqa: DOC502, Front-facing method, raised by the internal resolver.
        return self._resolve(
            PathRoot.CACHE, subpath, target_module, is_file=is_file, force=force
        )

    def get_tmp_path(
        self,
        subpath: str = "",
        target_module: str | None = None,
        *,
        is_file: bool = False,
        force: bool = False,
    ) -> Path:
        """
        Resolve a path under the temporary root for the calling module.

        Args:
            subpath (str): "/"-separated path inside the module's temporary
                slice. An empty string names the slice directory itself.
            target_module (str | None): Module slice to attribute the path
                to. When None, the slice is detected from the calling
                frame.
            is_file (bool): Whether the path names a file. A file path
                claims and creates its parent directory, never the file
                itself.
            force (bool): Allow the claim when another module slice already
                owns the target directory.

        Returns:
            Path: The resolved `<tmp_root>/<module_slice>/<subpath>`
            path. Its directory exists by the time the call returns.

        Raises:
            ValueError: If `subpath` or `target_module` is not one portable
                path segment. Also when the target directory is claimed by
                another module slice and `force` is False.
        """  # noqa: DOC502, Front-facing method, raised by the internal resolver.
        return self._resolve(
            PathRoot.TMP, subpath, target_module, is_file=is_file, force=force
        )

    # --- Dynamic helpers ---

    def model_path(self, name: str, *, force: bool = False) -> Path:
        """
        Resolve a model file under the shared `<data>/models` directory.

        Models are persisted as single files, so the call claims and creates
        the shared `models` directory and returns the file path without
        creating the file. The claim belongs to the `shared` slice, not to the
        calling module.

        Args:
            name (str): Model file name. Spaces and hyphens become
                underscores before the name is validated.
            force (bool): Allow the claim when `models` is already claimed by
                another module slice.

        Returns:
            Path: `<data_root>/models/<name>`.

        Raises:
            ValueError: If `name` does not reduce to one portable path
                segment. Also when `models` belongs to another module slice
                and `force` is False.
        """  # noqa: DOC502, Front-facing method, raised by the internal resolver.
        return self._dynamic(
            PathRoot.DATA,
            config.models_directory.name,
            name,
            is_file=True,
            force=force,
        )

    def model_directory(
        self,
        name: str,
        subpath: str = "",
        *,
        force: bool = False,
    ) -> Path:
        """
        Resolve a directory under the shared `<data>/models` tree.

        Models that persist a directory of artefacts (trainer outputs,
        tokeniser and weights) name their family with `name` and address
        the versioned directory with `subpath`, which is validated but
        never rewritten so existing artefact layouts survive migration.

        Args:
            name (str): Model family directory name. Spaces and hyphens
                become underscores before the name is validated.
            subpath (str): '/'-separated path inside the family directory.
                An empty string names the family directory itself.
            force (bool): Allow the claim when the directory is already
                claimed by another module slice.

        Returns:
            Path: `<data_root>/models/<name>[/<subpath>]`, created on access.

        Raises:
            ValueError: If `name` or `subpath` is not portable. Also when
                the directory belongs to another module slice and `force`
                is False.
        """  # noqa: DOC502, Front-facing method, raised by the internal resolver.
        single_segment(config.models_directory.name)
        name_segment = self._sanitised(name)
        segments = parse_portable_segments(subpath)
        resolved = self._root_for(PathRoot.DATA).joinpath(
            config.models_directory.name, name_segment, *segments
        )
        return self._grant(
            PathRoot.DATA, SHARED_SLICE, resolved, is_file=False, force=force
        )

    def raw_dataset_path(self, name: str, *, force: bool = False) -> Path:
        """
        Resolve a dataset directory under `<data>/raw_datasets`.

        The dataset directory itself is claimed and created, not the
        `raw_datasets` parent. The claim belongs to the `shared` slice.

        Args:
            name (str): Raw dataset directory name. Spaces and hyphens
                become underscores before the name is validated.
            force (bool): Allow the claim when the dataset directory is
                already claimed by another module slice.

        Returns:
            Path: `<data_root>/raw_datasets/<name>`, created on access.

        Raises:
            ValueError: If `name` does not reduce to one portable path
                segment. Also when the dataset directory belongs to another
                module slice and `force` is False.
        """  # noqa: DOC502, Front-facing method, raised by the internal resolver.
        return self._dynamic(
            PathRoot.DATA,
            config.raw_dataset_subdirectory,
            name,
            is_file=False,
            force=force,
        )

    def processed_dataset_path(self, name: str, *, force: bool = False) -> Path:
        """
        Resolve a dataset directory under `<data>/processed_dataset`.

        The dataset directory itself is claimed and created, not the
        `processed_dataset` parent. The claim belongs to the `shared` slice.

        Args:
            name (str): Processed dataset directory name. Spaces and hyphens
                become underscores before the name is validated.
            force (bool): Allow the claim when the dataset directory is
                already claimed by another module slice.

        Returns:
            Path: `<data_root>/processed_dataset/<name>`, created on access.

        Raises:
            ValueError: If `name` does not reduce to one portable path
                segment. Also when the dataset directory belongs to another
                module slice and `force` is False.
        """  # noqa: DOC502, Front-facing method, raised by the internal resolver.
        return self._dynamic(
            PathRoot.DATA,
            config.preprocessed_dataset_subdirectory,
            name,
            is_file=False,
            force=force,
        )

    def cache_path(self, name: str, *, force: bool = False) -> Path:
        """
        Resolve a cache directory directly under the cache root.

        No shared cache subdirectory is involved, so the result is
        `<cache_root>/<name>` rather than a sliced path.

        Args:
            name (str): Cache directory name. Spaces and hyphens become
                underscores before the name is validated.
            force (bool): Allow the claim when the directory is already
                claimed by another module slice.

        Returns:
            Path: `<cache_root>/<name>`, created on access.

        Raises:
            ValueError: If `name` does not reduce to one portable path
                segment. Also when the directory belongs to another module
                slice and `force` is False.
        """  # noqa: DOC502, Front-facing method, raised by the internal resolver.
        return self._dynamic(
            PathRoot.CACHE,
            None,
            name,
            is_file=False,
            force=force,
        )

    # --- Routing internals ---

    def _dynamic(
        self,
        root_kind: PathRoot,
        subdirectory: str | None,
        name: str,
        *,
        is_file: bool,
        force: bool,
    ) -> Path:
        """
        Resolve a sanitised dynamic name under an optional shared subdirectory.

        Shared-directory exception: the claim and its ledger record are
        attributed to the `shared` pseudo-slice, not to the caller's slice,
        because these locations are shared by design.

        Args:
            root_kind (PathRoot): Root the resolved path is anchored at.
            subdirectory (str | None): Shared subdirectory under the root.
                None places the sanitised name directly under the root.
            name (str): Dynamic name, sanitised before use.
            is_file (bool): Whether the path names a file. A file path
                claims and creates its parent directory, never the file
                itself.
            force (bool): Allow the claim when another module slice already
                owns the target directory.

        Returns:
            Path: The resolved path, whose directory exists by the time the
            call returns.

        Examples:
            >>> from pathlib import Path
            >>> from tempfile import gettempdir
            >>> saved = (path_router.data_root, path_router.cache_root)
            >>> path_router.initialise(
            ...     data_root=Path(gettempdir()) / "ups-doctest-data",
            ...     cache_root=Path(gettempdir()) / "ups-doctest-cache",
            ... )
            >>> path_router._dynamic(
            ...     PathRoot.DATA,
            ...     "raw_datasets",
            ...     "fever glue",
            ...     is_file=False,
            ...     force=False,
            ... ).relative_to(Path(gettempdir()))
            PosixPath('ups-doctest-data/raw_datasets/fever_glue')
            >>> path_router._dynamic(
            ...     PathRoot.CACHE,
            ...     None,
            ...     "web pages",
            ...     is_file=False,
            ...     force=False,
            ... ).relative_to(Path(gettempdir()))
            PosixPath('ups-doctest-cache/web_pages')
            >>> path_router.initialise(data_root=saved[0], cache_root=saved[1])
        """
        parts: tuple[str, ...] = ()
        if subdirectory is not None:
            single_segment(subdirectory)
            parts = (subdirectory,)

        resolved = self._root_for(root_kind).joinpath(*parts, self._sanitised(name))
        return self._grant(
            root_kind, SHARED_SLICE, resolved, is_file=is_file, force=force
        )

    def _resolve(
        self,
        root_kind: PathRoot,
        subpath: str,
        target_module: str | None,
        *,
        is_file: bool,
        force: bool,
    ) -> Path:
        """Validate, claim, materialise and record one sliced path grant."""
        if target_module is not None:
            module_slice = single_segment(target_module)
        else:
            module_slice = self._detect_caller_slice()

        segments = parse_portable_segments(subpath)
        resolved = self._root_for(root_kind).joinpath(module_slice, *segments)
        return self._grant(
            root_kind, module_slice, resolved, is_file=is_file, force=force
        )

    def _grant(
        self,
        root_kind: PathRoot,
        module_slice: str,
        resolved: Path,
        *,
        is_file: bool,
        force: bool,
    ) -> Path:
        """Claim, materialise and record one resolved path."""
        directory = resolved.parent if is_file else resolved

        self._ledger.claim(directory, module_slice, force=force)
        directory.mkdir(parents=True, exist_ok=True)
        self._ledger.record(
            PathGrant(
                root_kind=root_kind,
                module_slice=module_slice,
                resolved_path=resolved,
                forced=force,
            )
        )
        return resolved

    def _root_for(self, root_kind: PathRoot) -> Path:
        """Return the active root of the given kind (mapping built once)."""
        if self._root_map is None:
            self._root_map = {
                PathRoot.DATA: self.data_root,
                PathRoot.CACHE: self.cache_root,
                PathRoot.TMP: self.tmp_root,
            }
        return self._root_map[root_kind]

    def _detect_caller_slice(self) -> str:
        """Return the module slice of the first stack frame outside this package."""
        package = Path(__file__).resolve().parent
        frame = inspect.currentframe()
        while frame is not None:
            file_name = frame.f_globals.get("__file__")
            frame = frame.f_back

            if file_name is None:
                break
            resolved = Path(file_name).resolve()
            if resolved == package or package in resolved.parents:
                continue
            if not resolved.is_file():
                break
            try:
                canonical_id = self._environment.get_canonical_id(resolved)
            except ValueError:
                continue
            return self._slice_from_canonical_id(canonical_id)

        return INTERACTIVE_SLICE

    @staticmethod
    def _slice_from_canonical_id(canonical_id: str) -> str:
        """Return the slice encoded by a canonical id (first part after `src`)."""
        parts = [part for part in canonical_id.split("/") if part]
        if not parts:
            return INTERACTIVE_SLICE
        if len(parts) == 1:
            return PurePosixPath(parts[0]).stem
        return parts[0]

    @staticmethod
    def _sanitised(name: str) -> str:
        """Sanitise a dynamic name to one portable segment."""
        return single_segment(sanitise_segment(name))


# --- Singleton router ---

path_router = PathRouter()
