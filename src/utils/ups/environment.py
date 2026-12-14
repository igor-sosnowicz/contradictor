"""Repository environment: root anchoring and canonical file identifiers."""

from pathlib import Path


class RepositoryEnvironment:
    """
    Locate the repository root and identify files inside it.

    The root lookup walks upward from a file path until it finds a sentinel
    (`pyproject.toml` or `.git`). The first result is cached.

    The canonical id of a file is its path inside the repository, spelled
    with '/' separators, without the leading `src` part. For example,
    `src/search_module/cache.py` has the canonical id `search_module/cache`.
    The router derives the module slice of a caller from it.
    """

    _SENTINELS: tuple[str, ...] = ("pyproject.toml", ".git")

    def __init__(self) -> None:
        """Initialise an environment with an unresolved repository root."""
        self._repo_root: Path | None = None

    def get_repo_root(self, file_path: Path) -> Path:
        """
        Return the repository root containing the given file.

        Args:
            file_path (Path): Any path inside the repository.

        Returns:
            Path: The resolved repository root.

        Raises:
            ValueError: If no sentinel is found above the given path.

        Examples:
            >>> env = RepositoryEnvironment()
            >>> env.get_repo_root(Path("src/utils/ups/core.py")) == Path.cwd()
            True
        """
        if self._repo_root is not None:
            return self._repo_root

        resolved = Path(file_path).resolve()
        for candidate in (resolved, *resolved.parents):
            if any((candidate / sentinel).exists() for sentinel in self._SENTINELS):
                self._repo_root = candidate
                return candidate

        sentinel_list = ", ".join(self._SENTINELS)
        raise ValueError(
            f"No repository sentinel ({sentinel_list}) found above {resolved}."
        )

    def get_canonical_id(self, file_path: Path) -> str:
        """
        Return the file's canonical id, for example `search_module/cache`.

        Args:
            file_path (Path): A file inside the repository.

        Returns:
            str: The canonical id of the file.

        Raises:
            ValueError: If the file lies outside the repository.
        """
        resolved = Path(file_path).resolve()
        root = self.get_repo_root(resolved)

        try:
            relative = resolved.relative_to(root)
        except ValueError as e:
            message = f"{resolved} is not inside the repository rooted at {root}."
            raise ValueError(message) from e

        parts = relative.parts
        if parts and parts[0] == "src":
            parts = parts[1:]

        return "/".join(parts)
