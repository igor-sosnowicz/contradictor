"""Package for search module model configurations."""

from pydantic import BaseModel, Field


class SearchConfig(BaseModel):
    """Search engine configuration."""

    max_results: int = Field(default=5, ge=1)
    region: str = "wt-wt"  # alt: "us-en"


class DownloadConfig(BaseModel):
    """Downloader configuration."""

    timeout: float = Field(default=10.0, gt=0)
    user_agent: str = (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/130.0.0.0 Safari/537.36"
    )
    max_connections: int = Field(
        default=100,
        ge=1,
        description=(
            "The pool can have up to that many connections open at once. "
            "If all are busy, additional requests may have to wait for one to free up."
        ),
    )
    max_keepalive_connections: int = Field(
        default=20,
        ge=0,
        description=(
            "Of `max_connections`, up to that many idle connections can be kept around "
            "for reuse. It does not reserve those connections but only caps how many "
            "idle ones the pool retains."
        ),
    )
    keepalive_expiry: float = Field(
        default=30.0,
        gt=0.0,
        description=(
            "An idle keep-alive connection can stay available for reuse for up to "
            "that many seconds before expiring. The value is in seconds."
        ),
    )


class CleaningConfig(BaseModel):
    """Configuration for post-processing and validating Readability output."""

    # For entire document
    min_text_length: int = Field(default=150, ge=0)
    max_text_length: int = Field(default=50_000, ge=0)
    min_word_count: int = Field(default=30, ge=0)

    # Keywords which disqualify entire document
    unwanted_keywords: tuple[str, ...] = (
        "404 not found",
        "access denied",
        "permission denied",
        "captcha verification",
    )

    # Words to clean lines/sentences
    noise_line_keywords: tuple[str, ...] = (
        "cookie",
        "privacy policy",
        "newsletter",
        "subscribe",
        "sign up",
        "all rights reserved",
    )


class CacheConfig(BaseModel):
    """Cache configuration."""

    enabled: bool = True
    ttl_seconds: int = Field(default=7 * 24 * 60 * 60, ge=1)
    # No default on purpose: Caller decides where the cache lives.
    # Src (or prod) passes `path_router.get_cache_path()` at the composition root,
    # Tests pass their own directory, so this model never reads global state.
    directory: str
    version: str = "v1"


class KeywordConfig(BaseModel):
    """Keyword extraction configuration."""

    max_keywords: int = Field(default=5, ge=1)
    min_ngram_size: int = Field(default=2, ge=1)
    max_ngram_size: int = Field(default=3, ge=1)
    stop_words: set[str] = Field(
        default_factory=lambda: {
            "the",
            "and",
            "are",
            "for",
            "with",
            "that",
            "this",
            "from",
            "have",
            "has",
            "because",
            "while",
            "than",
            "more",
            "less",
            "into",
            "over",
            "under",
        }
    )


class SearchModuleConfig(BaseModel):
    """Complete configuration of the search module."""

    # `cache` is required: it has no default because the cache directory
    # must be chosen by the caller (see CacheConfig).
    cache: CacheConfig
    keyword: KeywordConfig = Field(default_factory=KeywordConfig)
    search: SearchConfig = Field(default_factory=SearchConfig)
    download: DownloadConfig = Field(default_factory=DownloadConfig)
    cleaning: CleaningConfig = Field(default_factory=CleaningConfig)


class ConcurrencyConfig(BaseModel):
    """Configuration of concurrent operations."""

    max_workers: int = Field(default=5, ge=1)
    max_concurrent_searches: int = Field(default=2, ge=1)
