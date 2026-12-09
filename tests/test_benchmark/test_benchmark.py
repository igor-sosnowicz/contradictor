"""Tests for the benchmarking mechanism."""

import pytest

from src.benchmark.benchmark import (
    Benchmark,
    BenchmarkMetrics,
    _bipartite_match_count,
    _max_bipartite_match,
    _relaxed_match_count,
    _relaxed_match_count_pairs,
)
from src.benchmark.golden_dataset import GoldenDataset
from src.data_models.data_models import Argument, FramedArgument, InterpretativeFrame

type ContradictorOutput = list[tuple[FramedArgument, FramedArgument]]


def _framed_argument(claim: str, evidence: str) -> FramedArgument:
    return FramedArgument(
        claim=claim,
        evidence=evidence,
        primary_frame=InterpretativeFrame.ECONOMIC,
        frame_probabilities=dict.fromkeys(InterpretativeFrame, 0.0),
    )


_ARG_A = _framed_argument("Claim A", "Evidence A")
_ARG_B = _framed_argument("Claim B", "Evidence B")
_ARG_C = _framed_argument("Claim C", "Evidence C")
_ARG_D = _framed_argument("Claim D", "Evidence D")
_ARG_E = _framed_argument("Claim E", "Evidence E")
_ARG_F = _framed_argument("Claim F", "Evidence F")
_ARG_G = _framed_argument("Claim G", "Evidence G")
_ARG_H = _framed_argument("Claim H", "Evidence H")


@pytest.fixture
def perfect_case() -> tuple[GoldenDataset, BenchmarkMetrics, ContradictorOutput]:
    """Perfect prediction — every metric is exactly 1.0."""
    dataset = GoldenDataset(
        raw_texts={},
        version="0.1",
        arguments=[_ARG_A, _ARG_B],
        paired_arguments=[(_ARG_A, _ARG_B)],
    )
    predicted: ContradictorOutput = [(_ARG_A, _ARG_B)]
    metrics = BenchmarkMetrics(
        IoU_for_argument_extraction=1.0,
        argument_level_precision=1.0,
        argument_level_recall=1.0,
        argument_level_f1=1.0,
        pair_level_precision=1.0,
        pair_level_recall=1.0,
        pair_level_f1=1.0,
        relaxed_iou_threshold=0.5,
        IoU_for_argument_extraction_relaxed=1.0,
        argument_level_precision_relaxed=1.0,
        argument_level_recall_relaxed=1.0,
        argument_level_f1_relaxed=1.0,
        pair_level_precision_relaxed=1.0,
        pair_level_recall_relaxed=1.0,
        pair_level_f1_relaxed=1.0,
        IoU_for_argument_extraction_relaxed_bigram=1.0,
    )
    return dataset, metrics, predicted


@pytest.fixture
def partial_case() -> tuple[GoldenDataset, BenchmarkMetrics, ContradictorOutput]:
    """
    Partial prediction — every metric lands on a non-trivial value.

    Golden args   = {A, B, C, D, E}   Golden pairs   = {AB, DE}
    Predicted     = [(A, B), (C, F)]
    Pred args         = {A, B, C, F}
    Pred pairs        = {AB, CF}

    IoU                              = 3 / 6             = 0.5
    argument_level_precision         = 3 / 4             = 0.75
    argument_level_recall            = 3 / 5             = 0.6
    argument_level_f1                = 2 * 0.75 * 0.6 / (0.75 + 0.6) = 2 / 3
    pair_level_precision             = 1 / 2             = 0.5
    pair_level_recall                = 1 / 2             = 0.5
    pair_level_f1                    = 0.5
    """
    dataset = GoldenDataset(
        raw_texts={},
        version="0.1",
        arguments=[_ARG_A, _ARG_B, _ARG_C, _ARG_D, _ARG_E],
        paired_arguments=[(_ARG_A, _ARG_B), (_ARG_D, _ARG_E)],
    )
    predicted: ContradictorOutput = [
        (_ARG_A, _ARG_B),
        (_ARG_C, _ARG_F),
    ]
    metrics = BenchmarkMetrics(
        IoU_for_argument_extraction=0.5,
        argument_level_precision=0.75,
        argument_level_recall=0.6,
        argument_level_f1=2 / 3,
        pair_level_precision=0.5,
        pair_level_recall=0.5,
        pair_level_f1=0.5,
        relaxed_iou_threshold=0.5,
        IoU_for_argument_extraction_relaxed=0.5,
        argument_level_precision_relaxed=0.75,
        argument_level_recall_relaxed=0.6,
        argument_level_f1_relaxed=2 / 3,
        pair_level_precision_relaxed=0.5,
        pair_level_recall_relaxed=0.5,
        pair_level_f1_relaxed=0.5,
        IoU_for_argument_extraction_relaxed_bigram=0.5,
    )
    return dataset, metrics, predicted


@pytest.fixture
def mixed_case() -> tuple[GoldenDataset, BenchmarkMetrics, ContradictorOutput]:
    """
    Mixed prediction — precision != recall, all metrics non-trivial.

    Golden args   = {A, B, C, D, E, F} Golden pairs   = {AB, CD, EF}
    Predicted     = [(A, B), (G, H)]
    Pred args         = {A, B, G, H}
    Pred pairs        = {AB, GH}

    IoU                              = 2 / 8             = 0.25
    argument_level_precision         = 2 / 4             = 0.5
    argument_level_recall            = 2 / 6             = 1 / 3
    argument_level_f1                = 2 * 0.5 * (1/3) / (0.5 + 1/3) = 0.4
    pair_level_precision             = 1 / 2             = 0.5
    pair_level_recall                = 1 / 3             = 1 / 3
    pair_level_f1                    = 2 * 0.5 * (1/3) / (0.5 + 1/3) = 0.4
    """
    dataset = GoldenDataset(
        raw_texts={},
        version="0.1",
        arguments=[_ARG_A, _ARG_B, _ARG_C, _ARG_D, _ARG_E, _ARG_F],
        paired_arguments=[(_ARG_A, _ARG_B), (_ARG_C, _ARG_D), (_ARG_E, _ARG_F)],
    )
    predicted: ContradictorOutput = [
        (_ARG_A, _ARG_B),
        (_ARG_G, _ARG_H),
    ]
    metrics = BenchmarkMetrics(
        IoU_for_argument_extraction=0.25,
        argument_level_precision=0.5,
        argument_level_recall=1 / 3,
        argument_level_f1=0.4,
        pair_level_precision=0.5,
        pair_level_recall=1 / 3,
        pair_level_f1=0.4,
        relaxed_iou_threshold=0.5,
        IoU_for_argument_extraction_relaxed=0.25,
        argument_level_precision_relaxed=0.5,
        argument_level_recall_relaxed=1 / 3,
        argument_level_f1_relaxed=0.4,
        pair_level_precision_relaxed=0.5,
        pair_level_recall_relaxed=1 / 3,
        pair_level_f1_relaxed=0.4,
        IoU_for_argument_extraction_relaxed_bigram=0.25,
    )
    return dataset, metrics, predicted


@pytest.fixture(
    params=["perfect_case", "partial_case", "mixed_case"],
    ids=["perfect_case", "partial_case", "mixed_case"],
)
def golden_dataset_case(
    request: pytest.FixtureRequest,
) -> tuple[GoldenDataset, BenchmarkMetrics, ContradictorOutput]:
    """Parametrises the test over each separate case fixture."""
    return request.getfixturevalue(request.param)


def test_calculating_metrics(
    golden_dataset_case: tuple[GoldenDataset, BenchmarkMetrics, ContradictorOutput],
) -> None:
    """Test calculating benchmark metrics against hand-computed expectations."""
    golden_dataset, expected_metrics, predicted = golden_dataset_case
    benchmark = Benchmark(golden_dataset)
    calculated_metrics = benchmark.calculate_metrics(predicted=predicted)

    assert calculated_metrics.model_dump() == pytest.approx(
        expected_metrics.model_dump()
    )


def test_robustness_to_modifying_original_text() -> None:
    """Test if the metrics scorer penalises modifying original text."""
    argument_a = _framed_argument(
        claim="The economy grew fast because of the new policy.",
        evidence="The central bank published a note yesterday.",
    )
    argument_b = _framed_argument(
        claim="Hiring slowed in the manufacturing sector.",
        evidence="The labor report showed fewer new jobs.",
    )
    argument_a_modified = _framed_argument(
        claim="The stock market crashed yesterday because of bad news.",
        evidence="The central bank published a note yesterday.",
    )

    dataset = GoldenDataset(
        raw_texts={},
        version="0.1",
        arguments=[argument_a, argument_b],
        paired_arguments=[(argument_a, argument_b)],
    )
    predicted = [(argument_a_modified, argument_b)]
    benchmark = Benchmark(dataset)
    metrics = benchmark.calculate_metrics(predicted=predicted)

    expected_recall = 0.5
    # Strict matching: exact text differs, so the modified argument does not match.
    assert metrics.argument_level_recall == expected_recall
    assert metrics.pair_level_recall == 0.0
    # Relaxed matching: the modified claim has token IoU below 0.5 with the original,
    # so the modified argument still does not match under relaxed matching.
    assert metrics.argument_level_recall_relaxed == expected_recall
    assert metrics.pair_level_recall_relaxed == 0.0


def test_robustness_to_confusing_claim_with_evidence() -> None:
    """Test if the metrics scoring penalises confusing claim with evidence."""
    argument_a = _framed_argument(
        claim="Interest rates fell last month.",
        evidence="The central bank published a note yesterday.",
    )
    argument_b = _framed_argument(
        claim="Hiring slowed in the manufacturing sector.",
        evidence="The labor report showed fewer new jobs.",
    )
    argument_a_confused = _framed_argument(
        claim="The central bank published a note yesterday.",
        evidence="Interest rates fell last month.",
    )

    dataset = GoldenDataset(
        raw_texts={},
        version="0.1",
        arguments=[argument_a, argument_b],
        paired_arguments=[(argument_a, argument_b)],
    )
    predicted = [(argument_a_confused, argument_b)]
    benchmark = Benchmark(dataset)
    metrics = benchmark.calculate_metrics(predicted=predicted)

    expected_recall = 0.5
    # Confusing claim with evidence gives token IoU 0.0 for both halves,
    # so the argument does not match under relaxed matching.
    assert metrics.argument_level_recall == expected_recall
    assert metrics.pair_level_recall == 0.0
    assert metrics.argument_level_recall_relaxed == expected_recall
    assert metrics.pair_level_recall_relaxed == 0.0


def test_bipartite_match_count_maximum_vs_greedy() -> None:
    """
    Maximum matching finds 2 matches where greedy would find only 1.

    Scores (rows=pred, cols=gold), threshold 0.80:
              Gold A  Gold B
    Pred A     0.90    0.80
    Pred B     0.85    0.20

    Greedy picks Pred A -> Gold A (0.90) first, then Pred B -> Gold A is
    blocked and Pred A -> Gold B is blocked, yielding only 1 match.
    Optimal: Pred A -> Gold B (0.80) and Pred B -> Gold A (0.85) = 2 matches.
    """
    triples = [
        (0.90, 0, 0),  # Pred A -> Gold A
        (0.80, 0, 1),  # Pred A -> Gold B
        (0.85, 1, 0),  # Pred B -> Gold A
        (0.20, 1, 1),  # Pred B -> Gold B (below threshold)
    ]
    edges = [(i, j) for _, i, j in triples]
    expected_matches = 2
    assert _bipartite_match_count(2, 2, edges) == expected_matches


def test_max_bipartite_match_edge_cases() -> None:
    """Edge cases for the maximum bipartite matcher."""
    # Empty triples
    assert _max_bipartite_match([], 0.5) == 0
    # All below threshold
    assert _max_bipartite_match([(0.1, 0, 0), (0.2, 1, 1)], 0.5) == 0
    # Single valid edge
    assert _max_bipartite_match([(0.9, 0, 0)], 0.5) == 1
    # Exact threshold counts as a match
    assert _max_bipartite_match([(0.5, 0, 0)], 0.5) == 1
    # Many preds compete for one gold: only one can match
    assert _max_bipartite_match([(0.9, 0, 0), (0.8, 1, 0)], 0.5) == 1
    # One pred, many golds: only one can match
    assert _max_bipartite_match([(0.9, 0, 0), (0.8, 0, 1)], 0.5) == 1


def test_relaxed_match_count_maximum_matching() -> None:
    """_relaxed_match_count returns the maximum (2), not greedy (1)."""
    pred_keys = [("evidence A", "claim A"), ("evidence B", "claim B")]
    gold_keys = [("evidence A", "claim A"), ("evidence B", "claim B")]

    scores = {(0, 0): 0.90, (0, 1): 0.80, (1, 0): 0.85, (1, 1): 0.20}
    expected_matches = 2

    def score_fn(pred: Argument, gold: Argument) -> float:
        i = pred_keys.index((pred.evidence, pred.claim))
        j = gold_keys.index((gold.evidence, gold.claim))
        return scores[(i, j)]

    # Greedy would pick (0.90, 0, 0) first and get only 1 match.
    # Maximum matching gets 2: Pred A -> Gold B (0.80), Pred B -> Gold A (0.85).
    assert (
        _relaxed_match_count(pred_keys, gold_keys, 0.80, score_fn=score_fn)
        == expected_matches
    )


def test_relaxed_match_count_pairs_maximum_matching() -> None:
    """
    _relaxed_match_count_pairs returns the maximum (2), not greedy (1).

    Pair match matrix (rows=pred pairs, cols=gold pairs), threshold 0.6:
                   Gold G1   Gold G2
    Pred pair P1     YES       YES
    Pred pair P2     YES       NO

    All evidence is "e", so canonical sort orders each pair by claim text.
    Argument match scores (claim unigram+bigram blended, evidence=1.0):

      P1-G1: 1.0 AND 1.0            -> YES
      P1-G2: 0.79 AND 0.733         -> YES (both >= 0.6)
      P2-G1: 0.733 AND 1.0          -> YES
      P2-G2: 0.58 AND 0.733         -> NO  (0.58 < 0.6)

    Greedy picks P1->G1 first, then P2->G1 is blocked and P2->G2 is NO,
    yielding only 1 match. Optimal: P1->G2 and P2->G1 = 2 matches.
    """
    expected_matches = 2

    def arg(claim: str) -> Argument:
        return Argument(claim=claim, evidence="e")

    pred_pairs = [
        (arg("a b c d"), arg("x y z")),  # P1: sorted -> ["a b c d", "x y z"]
        (arg("a b c"), arg("x y z")),  # P2: sorted -> ["a b c", "x y z"]
    ]
    gold_pairs = [
        (arg("x y z"), arg("a b c d")),  # G1: sorted -> ["a b c d", "x y z"]
        (arg("a b c d e"), arg("x y z w")),  # G2: sorted -> ["a b c d e", "x y z w"]
    ]

    assert _relaxed_match_count_pairs(pred_pairs, gold_pairs, 0.6) == expected_matches
