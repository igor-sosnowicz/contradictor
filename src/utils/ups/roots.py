"""Create repository symlinks pointing at the configured UPS roots."""

from pathlib import Path

from src.configuration import config
from src.utils.ups.environment import RepositoryEnvironment

# Directory, relative to the repository root, that holds the root symlinks.
_LINKS_DIRNAME = "symlinks"


def _link_targets() -> dict[str, Path]:
    """Symlink name inside the links directory -> configured location."""
    return {
        "data": config.data_directory,
        "cache": config.cache_directory,
        "tmp": config.tmp_directory,
        "models": config.models_directory,
    }


def link_roots(repo_root: Path | None = None) -> list[tuple[Path, Path]]:
    """
    Point every root symlink in `<repo_root>/symlinks/` at its configured
    location.

    Missing root directories are created. Existing symlinks are repointed,
    so the call is idempotent. A real file or directory occupying a link
    name raises instead of being overwritten.

    Args:
        repo_root (Path | None): Directory that receives the links directory.
            The repository root detected from this file is used when omitted.

    Returns:
        list[tuple[Path, Path]]: Link and target pairs.

    Raises:
        NotADirectoryError: If a real non-symlink entry occupies `symlinks/`
            or one of the link names inside it.
    """
    root = repo_root or RepositoryEnvironment().get_repo_root(Path(__file__))
    links_dir = root / _LINKS_DIRNAME

    if links_dir.is_symlink() or (links_dir.exists() and not links_dir.is_dir()):
        raise NotADirectoryError(
            f"{links_dir} must be a real directory, not a file or symlink."
        )
    links_dir.mkdir(parents=True, exist_ok=True)

    created: list[tuple[Path, Path]] = []

    for name, target in _link_targets().items():
        target.mkdir(parents=True, exist_ok=True)
        link = links_dir / name

        if link.is_symlink():
            if link.resolve() == target.resolve():
                created.append((link, target))
                continue
            link.unlink()
        elif link.exists():
            raise NotADirectoryError(
                f"{link} exists and is not a symlink, refusing to overwrite it."
            )

        link.symlink_to(target, target_is_directory=True)
        created.append((link, target))

    return created


def main() -> None:
    """Create the root symlinks and report them."""
    for link, target in link_roots():
        print(f"{link.parent.name}/{link.name} -> {target}")  # noqa: T201, CLI entry point.


if __name__ == "__main__":
    main()
