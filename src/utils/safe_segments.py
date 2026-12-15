"""Sanitisation of dynamic names that end up as path segments."""

import re
from getpass import getuser

# Characters allowed in a segment derived from the login name.
_SAFE_USER_PATTERN: re.Pattern = re.compile(r"[^A-Za-z0-9_-]")


def safe_user_segment() -> str:
    """
    Return the login name reduced to one safe path segment.

    The login name is not trusted: it can hold `/`, `..` or characters that
    are illegal in path segments. Every such character becomes an underscore.
    An empty result falls back to "unknown".

    Returns:
        str: The login name safe to embed in one path segment.

    Examples:
        >>> re.sub(_SAFE_USER_PATTERN, "_", "do/re")
        'do_re'
        >>> re.sub(_SAFE_USER_PATTERN, "_", "") or "unknown"
        'unknown'
    """
    cleaned = re.sub(_SAFE_USER_PATTERN, "_", getuser())
    return cleaned or "unknown"
