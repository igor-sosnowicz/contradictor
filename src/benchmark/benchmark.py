"""Module for benchmarking Contradictor on the Golden Dataset."""

from collections.abc import Callable, Collection, Sequence
from functools import lru_cache
from itertools import pairwise

import spacy
from pydantic import BaseModel, Field

from src.benchmark.golden_dataset import GoldenDataset
from src.data_models.data_models import Argument, FramedArgument
from src.utils.logger import logger


class BenchmarkMetrics(BaseModel):
    """Metrics achieved by Contradictor on benchmark against the Golden Dataset."""

    # Strict (exact-match) metrics
    IoU_for_argument_extraction: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description=(
            "Intersection over union of the unique predicted and golden arguments. "
            "Arguments match when their evidence and claim text are identical."
        ),
    )
    argument_level_precision: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description=(
            "Fraction of predicted arguments that exactly match a golden argument."
        ),
    )
    argument_level_recall: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Fraction of golden arguments that were predicted.",
    )
    argument_level_f1: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Harmonic mean of argument-level precision and recall.",
    )
    pair_level_precision: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description=(
            "Fraction of predicted argument pairs that exactly match a golden pair."
        ),
    )
    pair_level_recall: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Fraction of golden argument pairs that were predicted.",
    )
    pair_level_f1: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Harmonic mean of pair-level precision and recall.",
    )

    # Relaxed metrics used when token-IoU >= threshold
    relaxed_iou_threshold: float = Field(
        0.5,
        ge=0.0,
        le=1.0,
        description=(
            "Token IoU threshold used for the relaxed (non-exact) match metrics. "
            "A predicted argument matches a golden argument when the token IoU of "
            "both its claim and its evidence is at least this value."
        ),
    )
    # Weight of bigram IoU in the blended relaxed argument match score.
    # Unigram remains the primary signal; bigram only softly adjusts the score so
    # word-order swaps are penalised without collapsing recall on benign paraphrases.
    relaxed_bigram_weight: float = Field(
        0.2,
        ge=0.0,
        le=1.0,
        description=(
            "Weight of bigram IoU in the blended relaxed argument match score. "
            "Unigram IoU is the primary signal; bigram IoU only softly adjusts "
            "the score so word-order swaps are penalised without collapsing "
            "recall on benign paraphrases."
        ),
    )
    IoU_for_argument_extraction_relaxed: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description=(
            "Intersection over union of unique predicted and golden arguments under "
            "relaxed unigram-level IoU matching (claim and evidence IoU both >= "
            "relaxed_iou_threshold)."
        ),
    )
    IoU_for_argument_extraction_relaxed_bigram: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description=(
            "Supplemental Intersection over union of unique predicted and golden "
            "arguments under relaxed bigram-level IoU matching. Computed with "
            "bigram-only scoring (unigram ignored) and reported alongside the "
            "primary relaxed IoU; it does not gate pass/fail."
        ),
    )
    argument_level_precision_relaxed: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description=(
            "Fraction of predicted arguments that match a golden argument under "
            "relaxed token-level IoU matching."
        ),
    )
    argument_level_recall_relaxed: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description=(
            "Fraction of golden arguments that were predicted under relaxed "
            "token-level IoU matching."
        ),
    )
    argument_level_f1_relaxed: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Harmonic mean of relaxed argument-level precision and recall.",
    )
    pair_level_precision_relaxed: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description=(
            "Fraction of predicted argument pairs that match a golden pair under "
            "relaxed token-level IoU matching (both arguments match)."
        ),
    )
    pair_level_recall_relaxed: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description=(
            "Fraction of golden argument pairs that were predicted under relaxed "
            "token-level IoU matching."
        ),
    )
    pair_level_f1_relaxed: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Harmonic mean of relaxed pair-level precision and recall.",
    )


# Module-level singleton, initialised lazily on first use (not at import time)
# to avoid slowing module imports. spacy.blank("en") = tokeniser only, no weights.
@lru_cache(maxsize=1)
def _get_spacy_nlp() -> spacy.Language:
    return spacy.blank("en")


def _normalise_tokens(text: str) -> set[str]:
    """
    Tokenise with the spaCy English tokeniser, lowercase, drop punctuation/space tokens.

    Accepts Argument/FramedArgument claim/evidence text;
    FramedArgument is a subclass of Argument and is accepted
    structurally via its .claim/.evidence attributes.
    """
    nlp = _get_spacy_nlp()  # spacy.blank("en") pipeline, tokenizer only
    doc = nlp(text)
    return {
        token.text.lower() for token in doc if not token.is_punct and not token.is_space
    }


def _token_iou(tokens_a: set[str], tokens_b: set[str]) -> float:
    """
    Token-level IoU. Returns 1.0 when both sets are empty (vacuous agreement);
    0.0 when one is empty and the other is not.
    """
    union = tokens_a | tokens_b
    if not union:
        return 1.0  # both empty: vacuous agreement (S2)
    return len(tokens_a & tokens_b) / len(union)


def _normalise_bigrams(text: str) -> set[tuple[str, str]]:
    """
    Tokenise with the spaCy English tokeniser, lowercase, drop punctuation/space,
    and return adjacent bigrams as (word1, word2) tuples.

    Accepts Argument/FramedArgument claim/evidence text structurally.
    """
    nlp = _get_spacy_nlp()
    tokens = [
        token.text.lower()
        for token in nlp(text)
        if not token.is_punct and not token.is_space
    ]
    return set(pairwise(tokens))


def _bigram_iou(
    bigrams_a: set[tuple[str, str]], bigrams_b: set[tuple[str, str]]
) -> float:
    """
    Bigram-level IoU. Returns 1.0 when both sets are empty (vacuous agreement);
    0.0 when one is empty and the other is not.
    """
    union = bigrams_a | bigrams_b
    if not union:
        return 1.0  # both empty: vacuous agreement
    return len(bigrams_a & bigrams_b) / len(union)


def _argument_sort_key(argument: Argument) -> tuple[str, str]:
    """
    Module-level sort key mirroring Benchmark._argument_key: (evidence, claim).
    Static function (not a bound instance method), safe to pass to sorted(..., key=...).
    Accepts Argument/FramedArgument structurally.
    """
    return (argument.evidence, argument.claim)


def _argument_match_score(
    pred: Argument,
    gold: Argument,
    bigram_weight: float = 0.2,
) -> float:
    """
    Blended argument match score = (1 - w) * min(unigram_claim, unigram_evidence)
    + w * min(bigram_claim, bigram_evidence).

    Both claim and evidence are checked conjunctively within each modality.
    Bigram weight defaults to 0.2 so word-order swaps are penalised but do not
    dominate the score. Accepts Argument/FramedArgument.
    """
    if not 0.0 <= bigram_weight <= 1.0:
        raise ValueError(
            f"bigram_weight must be between 0.0 and 1.0 inclusive, "
            f"got {bigram_weight!r}."
        )

    claim_unigram = _token_iou(
        _normalise_tokens(pred.claim), _normalise_tokens(gold.claim)
    )
    evidence_unigram = _token_iou(
        _normalise_tokens(pred.evidence), _normalise_tokens(gold.evidence)
    )
    unigram_score = min(claim_unigram, evidence_unigram)

    claim_bigram = _bigram_iou(
        _normalise_bigrams(pred.claim), _normalise_bigrams(gold.claim)
    )
    evidence_bigram = _bigram_iou(
        _normalise_bigrams(pred.evidence), _normalise_bigrams(gold.evidence)
    )
    bigram_score = min(claim_bigram, evidence_bigram)

    return (1.0 - bigram_weight) * unigram_score + bigram_weight * bigram_score


def _argument_match_score_bigram(pred: Argument, gold: Argument) -> float:
    """
    Bigram-only argument match score = min(bigram_claim, bigram_evidence).

    Used purely for reporting the supplemental bigram IoU metric; it does not
    gate pass/fail. Accepts Argument/FramedArgument.
    """
    claim_bigram = _bigram_iou(
        _normalise_bigrams(pred.claim), _normalise_bigrams(gold.claim)
    )
    evidence_bigram = _bigram_iou(
        _normalise_bigrams(pred.evidence), _normalise_bigrams(gold.evidence)
    )
    return min(claim_bigram, evidence_bigram)


def _key_of(item: Argument | tuple[str, str]) -> tuple[str, str]:
    """
    Extract the canonical (evidence, claim) key from an argument or key tuple.
    Mirrors strict set semantics; order-stable deduplication.
    Accepts Argument/FramedArgument structurally via .evidence/.claim.
    """
    return item if isinstance(item, tuple) else (item.evidence, item.claim)


def _build_scored_triples(
    pred_group: list[tuple[str, str]],
    gold_group: list[tuple[str, str]],
    bigram_weight: float,
    score_fn: Callable[[Argument, Argument], float] | None,
) -> list[tuple[float, int, int]]:
    """
    Build scored (score, pred_index, gold_index) triples for every prediction-gold pair.
    Sorted descending by score so greedy matching can break early below threshold.
    """
    triples: list[tuple[float, int, int]] = []
    for i, p_key in enumerate(pred_group):
        for j, g_key in enumerate(gold_group):
            if score_fn is not None:
                score = score_fn(
                    Argument(claim=p_key[1], evidence=p_key[0]),
                    Argument(claim=g_key[1], evidence=g_key[0]),
                )
            else:
                score = _argument_match_score(
                    Argument(claim=p_key[1], evidence=p_key[0]),
                    Argument(claim=g_key[1], evidence=g_key[0]),
                    bigram_weight=bigram_weight,
                )
            triples.append((score, i, j))

    triples.sort(key=lambda t: t[0], reverse=True)
    return triples


def _bipartite_match_count(
    n_pred: int, n_gold: int, edges: Collection[tuple[int, int]]
) -> int:
    """
    Maximum-cardinality bipartite matching via Kuhn's augmenting-path algorithm.
    Returns the number of matched pairs. The count of a maximum matching is
    unique even when the matching itself is not, so results stay deterministic.
    """
    adj: list[list[int]] = [[] for _ in range(n_pred)]
    for i, j in edges:
        adj[i].append(j)

    match_gold: list[int] = [-1] * n_gold

    def try_kuhn(i: int, seen: list[bool]) -> bool:
        for j in adj[i]:
            if seen[j]:
                continue
            seen[j] = True
            if match_gold[j] == -1 or try_kuhn(match_gold[j], seen):
                match_gold[j] = i
                return True
        return False

    matches = 0
    for i in range(n_pred):
        seen = [False] * n_gold
        if try_kuhn(i, seen):
            matches += 1
    return matches


def _max_bipartite_match(
    triples: list[tuple[float, int, int]], threshold: float
) -> int:
    """
    Maximum-cardinality one-to-one matching over scored triples.
    Every triple with score >= threshold is an eligible edge; the maximum
    matching count is returned (unlike greedy, this is always optimal).
    """
    if not triples:
        return 0
    edges = [(i, j) for score, i, j in triples if score >= threshold]
    n_pred = max(i for _, i, _ in triples) + 1
    n_gold = max(j for _, _, j in triples) + 1
    return _bipartite_match_count(n_pred, n_gold, edges)


def _relaxed_match_count(
    predicted: list[Argument] | list[tuple[str, str]],
    golden: list[Argument] | list[tuple[str, str]],
    threshold: float,
    bigram_weight: float = 0.2,
    score_fn: Callable[[Argument, Argument], float] | None = None,
) -> int:
    """
    Maximum-cardinality one-to-one matching. Returns the number of matched
    (prediction, gold) pairs. Groups are deduplicated by (claim, evidence)
    text, mirroring strict set semantics.
    Accepts list[Argument] or pre-computed (evidence, claim) key tuples;
    FramedArgument instances are accepted structurally.

    `bigram_weight` controls how much bigram IoU influences the blended match
    score used for gating. Defaults to 0.2 (unigram-dominant).
    `score_fn`, when provided, overrides the default blended scorer (e.g. for
    bigram-only reporting).
    """
    # Deduplicate first: strict set semantics, order-stable.
    pred_group = list(dict.fromkeys(_key_of(a) for a in predicted))
    gold_group = list(dict.fromkeys(_key_of(a) for a in golden))

    triples = _build_scored_triples(pred_group, gold_group, bigram_weight, score_fn)
    return _max_bipartite_match(triples, threshold)


def _pair_matches_relaxed(
    pred_pair: tuple[Argument, Argument],
    gold_pair: tuple[Argument, Argument],
    threshold: float,
) -> bool:
    """
    Check whether both members of pred_pair match both members of gold_pair under
    relaxed argument compatibility, with arguments sorted canonically.

    _argument_key is a Benchmark instance method, so it cannot be used
    directly as sorted(..., key=_argument_key). Use the module-level static
    key function _argument_sort_key instead.
    """
    # canonical ordering mirrors Benchmark._pair_key (sorted argument keys)
    pred_sorted = sorted(pred_pair, key=_argument_sort_key)
    gold_sorted = sorted(gold_pair, key=_argument_sort_key)
    return (
        _argument_match_score(pred_sorted[0], gold_sorted[0]) >= threshold
        and _argument_match_score(pred_sorted[1], gold_sorted[1]) >= threshold
    )


def _relaxed_match_count_pairs(
    pred_pair_group: Sequence[tuple[Argument, Argument]],
    gold_pair_group: Sequence[tuple[Argument, Argument]],
    threshold: float,
) -> int:
    """
    Maximum-cardinality one-to-one matching of argument pairs.
    Mirrors _relaxed_match_count but uses _pair_matches_relaxed as the boolean
    compatibility predicate (no score to sort by). Pair groups are expected to be
    already deduplicated by canonical pair key (_pair_key-style), matching strict
    pair set semantics. Accepts list[tuple[Argument, Argument]]; FramedArgument
    instances are accepted structurally.
    """
    # Build compatible (i, j) triples using the boolean pair predicate.
    triples: list[tuple[int, int]] = []
    for i, p in enumerate(pred_pair_group):
        for j, g in enumerate(gold_pair_group):
            if _pair_matches_relaxed(p, g, threshold):
                triples.append((i, j))

    # Maximum-cardinality one-to-one matching of argument pairs (optimal,
    # unlike greedy which can block other valid matches).
    return _bipartite_match_count(len(pred_pair_group), len(gold_pair_group), triples)


class Benchmark:
    """Benchmark calculating metrics on the Golden Dataset."""

    def __init__(
        self,
        golden_dataset: GoldenDataset,
        relaxed_iou_threshold: float = 0.5,
        relaxed_bigram_weight: float = 0.2,
    ) -> None:
        """
        Initialise a benchmark.

        Args:
            golden_dataset (GoldenDataset): A reference dataset to use for benchmarking.
            relaxed_iou_threshold (float): Token IoU threshold for relaxed matching,
                must be between 0.0 and 1.0 inclusive. Defaults to 0.5.
            relaxed_bigram_weight (float): Weight of bigram IoU in the blended
                relaxed argument match score, must be between 0.0 and 1.0 inclusive.
                Defaults to 0.2 (unigram-dominant).

        Raises:
            ValueError: If relaxed_iou_threshold or relaxed_bigram_weight is outside
                [0.0, 1.0].
        """
        self._golden_dataset = golden_dataset
        self._relaxed_iou_threshold = relaxed_iou_threshold
        self._relaxed_bigram_weight = relaxed_bigram_weight
        if not 0.0 <= relaxed_iou_threshold <= 1.0:
            raise ValueError(
                f"relaxed_iou_threshold must be between 0.0 and 1.0 inclusive, "
                f"got {relaxed_iou_threshold!r}."
            )
        if not 0.0 <= relaxed_bigram_weight <= 1.0:
            raise ValueError(
                f"relaxed_bigram_weight must be between 0.0 and 1.0 inclusive, "
                f"got {relaxed_bigram_weight!r}."
            )

    def calculate_metrics(
        self,
        predicted: list[tuple[FramedArgument, FramedArgument]],
        relaxed_iou_threshold: float | None = None,
    ) -> BenchmarkMetrics:
        """
        Calculate performance metrics based on the provided predictions.

        Computes both strict (exact-match) and relaxed (token-IoU) metrics.

        Args:
            predicted (list[tuple[FramedArgument, FramedArgument]]): List of pairs of
                framed arguments and counter-arguments.
            relaxed_iou_threshold (float | None): Override of the IoU
                threshold for relaxed matching. If None, uses the instance threshold.

        Returns:
            BenchmarkMetrics: Metrics achieved by the system that provided predictions,
                including both strict and relaxed metric fields.

        Raises:
            ValueError: If relaxed_iou_threshold is outside [0.0, 1.0].
        """
        threshold = (
            relaxed_iou_threshold
            if relaxed_iou_threshold is not None
            else self._relaxed_iou_threshold
        )
        if not 0.0 <= threshold <= 1.0:
            raise ValueError(
                f"relaxed_iou_threshold must be between 0.0 and 1.0 inclusive, "
                f"got {threshold!r}."
            )

        strict = self._calculate_strict_metrics(predicted)
        relaxed = self._calculate_relaxed_metrics(predicted, threshold)

        return BenchmarkMetrics(
            relaxed_iou_threshold=threshold,
            **strict,
            **relaxed,
        )

    def _calculate_strict_metrics(
        self,
        predicted: list[tuple[FramedArgument, FramedArgument]],
    ) -> dict[str, float]:
        """Compute strict exact-match metrics for arguments and pairs."""
        predicted_arguments = {
            self._argument_key(argument) for pair in predicted for argument in pair
        }
        golden_arguments = {
            self._argument_key(argument) for argument in self._golden_dataset.arguments
        }

        argument_precision, argument_recall, argument_f1 = self._precision_recall_f1(
            predicted_arguments, golden_arguments
        )

        predicted_pairs = {self._pair_key(pair) for pair in predicted}
        golden_pairs = {
            self._pair_key(pair) for pair in self._golden_dataset.paired_arguments
        }

        pair_precision, pair_recall, pair_f1 = self._precision_recall_f1(
            predicted_pairs, golden_pairs
        )

        union = predicted_arguments | golden_arguments
        iou = len(predicted_arguments & golden_arguments) / len(union) if union else 0.0

        return {
            "IoU_for_argument_extraction": iou,
            "argument_level_precision": argument_precision,
            "argument_level_recall": argument_recall,
            "argument_level_f1": argument_f1,
            "pair_level_precision": pair_precision,
            "pair_level_recall": pair_recall,
            "pair_level_f1": pair_f1,
        }

    def _calculate_relaxed_metrics(
        self,
        predicted: list[tuple[FramedArgument, FramedArgument]],
        threshold: float,
    ) -> dict[str, float]:
        """Compute relaxed token-IoU metrics for arguments and pairs."""
        return {
            **self._relaxed_argument_metrics(predicted, threshold),
            **self._relaxed_pair_metrics(predicted, threshold),
        }

    def _relaxed_argument_metrics(
        self,
        predicted: list[tuple[FramedArgument, FramedArgument]],
        threshold: float,
    ) -> dict[str, float]:
        """Compute relaxed argument-level metrics."""
        # Arguments: deduplicate groups first.
        # Then compute denominators from deduplicated lengths.
        pred_arg_group = list(
            dict.fromkeys((a.evidence, a.claim) for pair in predicted for a in pair)
        )
        gold_arg_group = list(
            dict.fromkeys((a.evidence, a.claim) for a in self._golden_dataset.arguments)
        )

        m_args = _relaxed_match_count(
            pred_arg_group,
            gold_arg_group,
            threshold,
            bigram_weight=self._relaxed_bigram_weight,
        )

        # Reuse strict precision/recall/f1 math (M3). Inject relaxed match
        # count m as true positives.
        argument_precision_r, argument_recall_r, argument_f1_r = (
            self._precision_recall_f1(
                pred_arg_group, gold_arg_group, true_positives=m_args
            )
        )

        argument_union = len(pred_arg_group) + len(gold_arg_group) - m_args
        iou_r = m_args / argument_union if argument_union else 0.0

        # Supplemental bigram-only IoU: uses bigram-only scoring (does not gate
        # pass/fail). Reuses the same deduplicated groups.
        m_args_bi = _relaxed_match_count(
            pred_arg_group,
            gold_arg_group,
            threshold,
            score_fn=_argument_match_score_bigram,
        )
        argument_union_bi = len(pred_arg_group) + len(gold_arg_group) - m_args_bi
        iou_r_bi = m_args_bi / argument_union_bi if argument_union_bi else 0.0

        return {
            "IoU_for_argument_extraction_relaxed": iou_r,
            "IoU_for_argument_extraction_relaxed_bigram": iou_r_bi,
            "argument_level_precision_relaxed": argument_precision_r,
            "argument_level_recall_relaxed": argument_recall_r,
            "argument_level_f1_relaxed": argument_f1_r,
        }

    def _relaxed_pair_metrics(
        self,
        predicted: list[tuple[FramedArgument, FramedArgument]],
        threshold: float,
    ) -> dict[str, float]:
        """Compute relaxed pair-level metrics."""
        # Deduplicate pair groups by canonical pair key.
        seen_pair_keys = set()
        pred_pair_group: list[tuple[Argument, Argument]] = []
        for pair in predicted:
            k = self._pair_key(pair)
            if k not in seen_pair_keys:
                seen_pair_keys.add(k)
                pred_pair_group.append(pair)

        seen_pair_keys = set()
        gold_pair_group: list[tuple[Argument, Argument]] = []
        for gold_pair in self._golden_dataset.paired_arguments:
            k = self._pair_key(gold_pair)
            if k not in seen_pair_keys:
                seen_pair_keys.add(k)
                gold_pair_group.append(gold_pair)

        m_pairs = _relaxed_match_count_pairs(
            pred_pair_group, gold_pair_group, threshold
        )

        pair_precision_r, pair_recall_r, pair_f1_r = self._precision_recall_f1(
            pred_pair_group, gold_pair_group, true_positives=m_pairs
        )

        return {
            "pair_level_precision_relaxed": pair_precision_r,
            "pair_level_recall_relaxed": pair_recall_r,
            "pair_level_f1_relaxed": pair_f1_r,
        }

    def _argument_key(self, argument: Argument) -> tuple[str, str]:
        return (argument.evidence, argument.claim)

    def _pair_key(
        self, pair: tuple[Argument, Argument]
    ) -> tuple[tuple[str, str], tuple[str, str]]:
        left, right = sorted((self._argument_key(pair[0]), self._argument_key(pair[1])))
        return (left, right)

    def _precision_recall_f1(
        self,
        predicted_set: Collection,
        gold_set: Collection,
        true_positives: int | None = None,
    ) -> tuple[float, float, float]:
        """
        Compute precision, recall, and F1 from two collections.

        Dual contract:
        - When `true_positives is None`, both inputs must be sets: the intersection
          (`predicted_set & gold_set`) is used to count true positives, so set
          semantics (deduplication, membership) are required.
        - When `true_positives` is given, any Collection (including lists) works;
          the injected true-positive count is used directly and only `len()` is
          called on the inputs.
        """
        if true_positives is None:
            true_positives = len(set(predicted_set) & set(gold_set))
        if predicted_set:
            precision = true_positives / len(predicted_set)
        else:
            precision = 0.0
            logger.warning(
                f"The set of predictions is empty. Setting precision to {precision}"
            )

        if gold_set:
            recall = true_positives / len(gold_set)
        else:
            recall = 0.0
            logger.warning(
                "The set of reference samples (gold set) is empty. "
                f"Setting recall to {recall}"
            )
        f1 = (
            2 * precision * recall / (precision + recall) if precision + recall else 0.0
        )
        return precision, recall, f1
