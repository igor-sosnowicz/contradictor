"""Safety guards shared by the unified path system."""

from enum import StrEnum, auto
from pathlib import PurePosixPath, PureWindowsPath


class PathRoot(StrEnum):
    """Root that resolved path is anchored at."""

    DATA = auto()
    CACHE = auto()
    TMP = auto()


def escapes_root(relative: str) -> bool:
    """
    Report whether a path would escape its root.

    The path is checked with both POSIX and Windows rules.

    Args:
        relative (str): Path relative to a root, spelled with '/' separators.

    Returns:
        bool: True if the path is absolute, carries a Windows drive, or
        contains a `..` segment.

    Examples:
        >>> escapes_root("data/file.txt")
        False
        >>> escapes_root("../secrets.txt")
        True
        >>> escapes_root("C:/Windows/system32")
        True
    """
    posix = PurePosixPath(relative)
    windows = PureWindowsPath(relative)

    return bool(
        posix.is_absolute()
        or windows.is_absolute()
        or windows.drive
        or ".." in posix.parts
        or ".." in windows.parts
    )


def sanitise_segment(name: str) -> str:
    """
    Replace spaces and hyphens with underscores in a dynamic name.

    Args:
        name (str): Dynamic name

    Returns:
        str: Corrected name
    """
    replacements = str.maketrans({" ": "_", "-": "_"})
    return name.translate(replacements)


def parse_portable_segments(relative: str) -> tuple[str, ...]:
    """
    Return the segments of a portable root-relative path.

    An empty string or `.` names the root itself and yields no segments.

    Args:
        relative (str): Path relative to a root, spelled with '/' separators.

    Returns:
        tuple[str, ...]: The segments of the path.

    Raises:
        ValueError: If the path is not portable. The message says which rule
            the path breaks.

    Examples:
        >>> parse_portable_segments("data/raw")
        ('data', 'raw')
        >>> parse_portable_segments("")
        ()
        >>> parse_portable_segments("../secrets")
        Traceback (most recent call last):
            ...
        ValueError: must stay inside its root, got '../secrets'.
    """
    if relative in ("", "."):
        return ()

    if "\\" in relative:
        raise ValueError(
            f"must use '/' as its separator, got {relative!r}. "
            "A backslash is a Windows separator and would nest there but not on POSIX."
        )

    if escapes_root(relative):
        raise ValueError(f"must stay inside its root, got {relative!r}.")

    # PurePosixPath collapses `a//b` and `a/./b` into `a/b`, which would
    # silently rename the location, so the raw spelling is checked too.
    if any(segment in ("", ".") for segment in relative.split("/")):
        raise ValueError(
            f"must not contain empty or '.' segments, got {relative!r}. "
            "They would be dropped and silently rename the location."
        )

    parts = PurePosixPath(relative).parts
    if parts[-1].endswith((".", " ")):
        raise ValueError(
            f"must not end with a dot or space, got {relative!r}. "
            "Windows strips them, so the name would differ between platforms."
        )

    return parts


def single_segment(segment: str) -> str:
    """
    Validate that a dynamic name is exactly one portable path segment.

    Args:
        segment (str): Dynamic name, expected to be a single segment.

    Returns:
        str: The validated segment.

    Raises:
        ValueError: If the name is empty, is not portable, or spans
            multiple segments.
    """
    parts = parse_portable_segments(segment)

    if len(parts) != 1:
        raise ValueError(f"must be a single path segment, got {segment!r}.")

    return parts[0]
