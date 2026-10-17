"""XGBoost model for claim-evidence pair extraction."""

import pickle
from pathlib import Path
from typing import override

import numpy as np
from xgboost import XGBClassifier

from src.argument_detection.argument_detection_dataset import (
    ArgumentDetectionDataset,
)
from src.argument_detection.base_xgboost_extractor import (
    BaseXGBoostExtractor,
)
from src.data_models.data_models import SubsetName
from src.paths import paths
from src.utils.errors import ModelNotTrainedError


class XGBoostEvidenceExtractor(BaseXGBoostExtractor):
    """
    XGBoost-based evidence extraction model.

    This extractor identifies sentences that provide evidence for a given
    claim using sentence embeddings and an XGBoost binary classifier.

    The class is responsible for:
    - preparing text embeddings,
    - training the classifier,
    - loading persisted models,
    - extracting supporting evidence,
    - tuning the classification threshold.
    """

    @property
    def PATH_TO_MODEL(self) -> Path:  # noqa: N802 - Name kept for base-class symmetry.
        """Path to the persisted model, resolved at use time."""
        return paths.model_path("xgboost_evidence_extractor.pkl")

    def __init__(
        self,
        dataset: ArgumentDetectionDataset,
        *,
        proof_of_concept_mode: bool = False,
    ) -> None:
        """
        Initialize the XGBoost evidence extractor.

        Args:
            dataset (ArgumentDetectionDataset): Dataset used for training and
                validation.
            proof_of_concept_mode (bool): Whether to limit the number of samples
                during training for faster experimentation.
        """
        super().__init__(
            dataset,
            model_name="xgboost_evidence_extractor.json",
            proof_of_concept_mode=proof_of_concept_mode,
        )

    def _get_max_samples(self) -> int:
        """
        Retrieve the maximum sample size allowed for proof-of-concept runs.

        This threshold prevents the evidence extractor from overloading system
        resources when processing large datasets during quick validation or
        demo execution.
        """
        return self._config.dataset.evidence_proof_of_concept_max_samples

    def _create_features(
        self,
        claims: list[str],
        evidences: list[str],
    ) -> np.ndarray:
        """
        Create feature vectors from claim-evidence pairs.

        Claim and evidence embeddings are concatenated into a single feature
        representation used by the classifier.

        Args:
            claims (list[str]): Claim sentences.
            evidences (list[str]): Evidence sentences associated with claims.

        Returns:
            np.ndarray: Feature matrix containing combined claim and evidence
                embeddings.
        """
        claim_embeddings = self._embedder.embed(claims)
        evidence_embeddings = self._embedder.embed(evidences)
        return np.hstack(
            [
                claim_embeddings,
                evidence_embeddings,
            ]
        )

    async def _train_model(
        self,
    ) -> XGBClassifier:
        """Train evidence classifier."""
        await self._dataset.prepare()
        df = self._dataset.get_evidence_split(
            SubsetName.TRAINING,
            max_samples=self._max_samples,
        )
        X = self._create_features(
            df["claim"].astype(str).tolist(),
            df["evidence"].astype(str).tolist(),
        )
        y = df["is_evidence"].astype("int32")
        cfg = self._config.training

        model = XGBClassifier(
            n_estimators=cfg.n_estimators,
            max_depth=cfg.max_depth,
            learning_rate=cfg.learning_rate,
            subsample=cfg.subsample,
            colsample_bytree=cfg.colsample_bytree,
            tree_method=cfg.tree_method,
            objective=cfg.objective,
            eval_metric=cfg.eval_metric,
            random_state=cfg.random_state,
            n_jobs=cfg.n_jobs,
        )
        model.fit(X, y)

        X_train = X
        y_train = y.to_numpy()
        test_df = self._dataset.get_evidence_split(
            SubsetName.TESTING,
        )
        X_test = self._create_features(
            test_df["claim"].astype(str).tolist(),
            test_df["evidence"].astype(str).tolist(),
        )
        y_test = test_df["is_evidence"].astype("int32").to_numpy()
        self._log_model_metrics(
            model=model,
            train_data=(X_train, y_train),
            test_data=(X_test, y_test),
            threshold=self._config.threshold.evidence,
        )
        self._save_training_metrics()
        self._model = model
        with self.PATH_TO_MODEL.open("wb") as file:
            pickle.dump(model, file)
        return model

    async def extract_evidence(
        self,
        claim: str,
        text: str,
    ) -> list[str]:
        """
        Extract evidence sentences supporting a claim.

        Args:
            claim (str): Claim for which supporting evidence should be found.
            text (str): Full document containing candidate evidence sentences.

        Returns:
            list[str]: Sentences classified as supporting evidence.

        Raises:
            ModelNotTrainedError: If the model cannot be initialized.
        """
        await self._initialise_model()
        if self._model is None:
            raise ModelNotTrainedError("Model was not initialized.")

        def normalise(sentence: str) -> str:
            return " ".join(sentence.lower().split())

        normalised_claim = normalise(claim)
        candidates = [
            sentence.strip()
            for sentence in self._sentence_splitter(text)
            if sentence.strip()
        ]

        # Remove claims from evidence candidates.
        candidates = [
            sentence
            for sentence in candidates
            if normalise(sentence) != normalised_claim
        ]
        if not candidates:
            return []
        X = self._create_features(
            [claim] * len(candidates),
            candidates,
        )
        probabilities = self._model.predict_proba(X)[:, 1]
        threshold = self._config.threshold.evidence
        return [
            evidence
            for evidence, probability in zip(
                candidates,
                probabilities,
                strict=True,
            )
            if (probability >= threshold and normalise(evidence) != normalised_claim)
        ]

    # pylint: disable=too-many-locals
    # Reason: Vectorised batch processing requires flattening data pipelines and
    # tracking original indices,
    # which increases local variable count.
    async def extract_evidence_batch(
        self,
        claims: list[str],
        texts: list[str],
    ) -> list[list[str]]:
        """
        Extract evidence for a batch of claims in a vectorised manner.

        Args:
            claims (list[str]): List of claims for which evidence should be found.
            texts (list[str]): List of full documents corresponding to each claim.

        Returns:
            list[list[str]]: A list containing lists of evidence sentences
                for each input claim.

        Raises:
            ModelNotTrainedError: If the model was not initialised.
        """
        await self._initialise_model()
        if self._model is None:
            raise ModelNotTrainedError("Model was not initialised.")

        def normalise(sentence: str) -> str:
            return " ".join(sentence.lower().split())

        flat_claims_for_features: list[str] = []
        flat_candidates_for_features: list[str] = []
        claim_mapping: list[int] = []

        for idx, (claim, text) in enumerate(zip(claims, texts, strict=True)):
            normalised_claim = normalise(claim)
            candidates = [s.strip() for s in self._sentence_splitter(text) if s.strip()]

            candidates = [c for c in candidates if normalise(c) != normalised_claim]

            for candidate in candidates:
                flat_claims_for_features.append(claim)
                flat_candidates_for_features.append(candidate)
                claim_mapping.append(idx)

        if not flat_candidates_for_features:
            return [[] for _ in claims]

        X = self._create_features(
            flat_claims_for_features,
            flat_candidates_for_features,
        )
        probabilities = self._model.predict_proba(X)[:, 1]
        threshold = self._config.threshold.evidence

        results: list[list[str]] = [[] for _ in claims]
        zipped_data = zip(
            flat_candidates_for_features,
            probabilities,
            claim_mapping,
            strict=True,
        )
        for candidate, prob, idx in zipped_data:
            if prob >= threshold:
                results[idx].append(candidate)

        return results

    @override
    async def perform_tuning(
        self,
    ) -> dict[str, float | int]:
        await self._dataset.prepare()

        df = self._dataset.get_evidence_split(
            SubsetName.TRAINING,
            max_samples=self._max_samples,
        )

        x = self._create_features(
            df["claim"].astype(str).tolist(),
            df["evidence"].astype(str).tolist(),
        )

        y = df["is_evidence"].astype("int32").to_numpy()

        return self._apply_tuned_parameters(
            x,
            y,
        )

    @override
    def _load_model(self) -> XGBClassifier | None:
        if self.PATH_TO_MODEL.exists():
            with self.PATH_TO_MODEL.open("rb") as file:
                return pickle.load(file)  # noqa: S301, Loaded only from trusted sources.
        return super()._load_model()
