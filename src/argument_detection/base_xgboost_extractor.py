"""Base functionality for XGBoost extractors."""

import json
from abc import abstractmethod
from pathlib import Path
from typing import TYPE_CHECKING, TypeVar, override

import numpy as np
import optuna
from optuna.samplers import TPESampler
from sklearn.model_selection import cross_val_score
from xgboost import XGBClassifier

from src.argument_detection.argument_detection_dataset import (
    ArgumentDetectionDataset,
)
from src.argument_detection.metrics import log_classification_metrics
from src.argument_detection.spacy_embedder import SpacyEmbedder
from src.configuration import config
from src.data_models.abstract.configurable import ConfigurationProvider
from src.data_models.abstract.configuration import ConfigurationValue
from src.utils.sentence_splitter import SentenceSplitter

if TYPE_CHECKING:
    from src.argument_detection.config import XGBoostExtractorConfig

ModelType = TypeVar(
    "ModelType",
)


class BaseXGBoostExtractor[ModelType](ConfigurationProvider):  # pylint: disable=too-many-instance-attributes
    """
    XGBoost-based extractor with shared training and persistence state.

    The extractor intentionally owns the state shared across concrete
    XGBoost extractors: configuration, dataset, embeddings, model,
    persistence, caching, and training limits.
    """

    def __init__(
        self,
        dataset: ArgumentDetectionDataset,
        *,
        model_name: str,
        proof_of_concept_mode: bool = False,
    ) -> None:
        """
        Initialize XGBoost extractor.

        Args:
            dataset (ArgumentDetectionDataset): Dataset for training and validation.
            model_name (str): Name of the persisted model file.
            proof_of_concept_mode (bool): Limit dataset size for fast experiments.
        """
        self._config: XGBoostExtractorConfig = config.xgboost_extractor
        self._dataset = dataset
        self._sentence_splitter = SentenceSplitter()
        self._model: ModelType | None = None
        self._embedder = SpacyEmbedder()
        self._model_name = model_name
        self._training_metrics: dict[str, dict[str, ConfigurationValue]] = {}

        self._get_model_path().parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        self._max_samples = self._get_max_samples() if proof_of_concept_mode else None

    def _get_model_path(self) -> Path:
        """Generate path to the model file dynamically."""
        return config.data_directory / config.model_subdirectory / self._model_name

    @abstractmethod
    def _get_max_samples(
        self,
    ) -> int:
        """Return proof-of-concept sample limit."""

    @abstractmethod
    async def perform_tuning(
        self,
    ) -> dict[str, float]:
        """
        Tune extractor parameters.

        Returns:
            dict[str, float]: Dictionary with tuning results.
        """

    @abstractmethod
    async def _train_model(
        self,
    ) -> ModelType: ...

    def _load_model(
        self,
    ) -> XGBClassifier | None:
        """Load persisted XGBoost model."""
        model_path = self._get_model_path()
        if not model_path.exists():
            return None

        model = XGBClassifier()
        model.load_model(model_path)
        return model

    def _save_model(
        self,
        model: XGBClassifier,
    ) -> None:
        """Persist trained XGBoost model."""
        model.save_model(self._get_model_path())

    def _apply_tuned_parameters(
        self,
        x: np.ndarray,
        y: np.ndarray,
    ) -> dict[str, float | int]:
        """
        Tune and apply XGBoost parameters.

        Args:
            x (np.ndarray): Training feature matrix.
            y (np.ndarray): Training labels.

        Returns:
            dict[str, float | int]: Best hyperparameters found during tuning.
        """
        best_params = self._tune_hyperparameters(
            x,
            y,
        )

        self._model = self._fit_xgboost_model(
            x,
            y,
            best_params,
        )

        return {**best_params}

    def _fit_xgboost_model(
        self, x: np.ndarray, y: np.ndarray, best_params: dict
    ) -> XGBClassifier:
        """
        Initialize and train an XGBoost model.

        Args:
            x (np.ndarray): Training feature matrix.
            y (np.ndarray): Training labels.
            best_params (dict): XGBoost hyperparameters.

        Returns:
            XGBClassifier: Trained XGBoost model.
        """
        model = XGBClassifier(
            objective=self._config.training.objective,
            eval_metric=self._config.training.eval_metric,
            tree_method=self._config.training.tree_method,
            random_state=self._config.training.random_state,
            n_jobs=self._config.training.n_jobs,
            **best_params,
        )
        model.fit(x, y)
        return model

    async def _initialise_model(
        self,
        *,
        train_if_missing: bool = True,
    ) -> None:
        """
        Load an existing model or train a new one.

        Args:
            train_if_missing (bool): Whether to train a model if no persisted
                model exists.

        Raises:
            RuntimeError: If the model does not exist and training is disabled.
        """
        if self._model is not None:
            return
        self._model = self._load_model()
        if self._model is not None:
            self._load_training_metrics()
            return
        if not train_if_missing:
            raise RuntimeError("Model does not exist.")
        self._model = await self._train_model()

    def _tune_hyperparameters(
        self,
        x: np.ndarray,
        y: np.ndarray,
    ) -> dict[str, float | int]:
        """Tune XGBoost hyperparameters using Optuna."""
        optuna_config = self._config.optuna
        training_config = self._config.training

        def objective(
            trial: optuna.Trial,
        ) -> float:
            params = {
                "n_estimators": trial.suggest_int(
                    "n_estimators",
                    optuna_config.n_estimators_min,
                    optuna_config.n_estimators_max,
                    step=optuna_config.n_estimators_step,
                ),
                "max_depth": trial.suggest_int(
                    "max_depth",
                    optuna_config.max_depth_min,
                    optuna_config.max_depth_max,
                ),
                "learning_rate": trial.suggest_float(
                    "learning_rate",
                    optuna_config.learning_rate_min,
                    optuna_config.learning_rate_max,
                    log=True,
                ),
                "subsample": trial.suggest_float(
                    "subsample",
                    optuna_config.subsample_min,
                    optuna_config.subsample_max,
                ),
                "colsample_bytree": trial.suggest_float(
                    "colsample_bytree",
                    optuna_config.colsample_bytree_min,
                    optuna_config.colsample_bytree_max,
                ),
            }

            model = XGBClassifier(
                objective=training_config.objective,
                eval_metric=training_config.eval_metric,
                tree_method=training_config.tree_method,
                random_state=training_config.random_state,
                n_jobs=training_config.n_jobs,
                **params,
            )

            scores = cross_val_score(
                model,
                x,
                y,
                cv=optuna_config.cv_folds,
                scoring="f1",
                n_jobs=optuna_config.n_jobs,
            )

            return float(scores.mean())

        optuna.logging.set_verbosity(
            optuna.logging.WARNING,
        )

        study = optuna.create_study(
            direction="maximize",
            sampler=TPESampler(seed=optuna_config.seed),
        )
        study.optimize(
            objective,
            n_trials=optuna_config.n_trials,
        )

        return study.best_params

    @override
    def get_configuration(self) -> dict[str, ConfigurationValue]:
        return {
            "model_name": self._model_name,
            "model_path": str(self._get_model_path()),
            "proof_of_concept_max_samples": self._max_samples,
            "training_metrics": {
                split: dict(metrics)
                for split, metrics in self._training_metrics.items()
            },
            "config": self._config.model_dump(
                mode="json",
                exclude={
                    "optuna": {
                        "n_estimators_min",
                        "n_estimators_max",
                        "n_estimators_step",
                        "max_depth_min",
                        "max_depth_max",
                        "learning_rate_min",
                        "learning_rate_max",
                        "subsample_min",
                        "subsample_max",
                        "colsample_bytree_min",
                        "colsample_bytree_max",
                    }
                },
            ),
        }

    def _log_model_metrics(
        self,
        model: XGBClassifier,
        train_data: tuple[np.ndarray, np.ndarray],
        test_data: tuple[np.ndarray, np.ndarray],
        threshold: float,
    ) -> None:
        """Calculate and log train and test classification metrics."""
        x_train, y_train = train_data
        x_test, y_test = test_data

        train_probabilities = model.predict_proba(x_train)[:, 1]
        test_probabilities = model.predict_proba(x_test)[:, 1]

        self._training_metrics = {
            "train": log_classification_metrics(
                name=f"{self._model_name} - TRAIN",
                y_true=y_train,
                probabilities=train_probabilities,
                threshold=threshold,
            ),
            "test": log_classification_metrics(
                name=f"{self._model_name} - TEST",
                y_true=y_test,
                probabilities=test_probabilities,
                threshold=threshold,
            ),
        }

    def get_training_metrics(
        self,
    ) -> dict[str, dict[str, ConfigurationValue]]:
        """Return stored classification metrics for the training and test sets."""
        return {
            split: metrics.copy() for split, metrics in self._training_metrics.items()
        }

    def _get_metrics_path(self) -> Path:
        """Generate path to the model metrics file."""
        return self._get_model_path().with_suffix(".metrics.json")

    def _save_training_metrics(self) -> None:
        """Persist training metrics."""
        metrics_path = self._get_metrics_path()

        with metrics_path.open("w", encoding="utf-8") as file:
            json.dump(self._training_metrics, file, indent=2)

    def _load_training_metrics(self) -> None:
        """Load persisted training metrics."""
        metrics_path = self._get_metrics_path()

        if not metrics_path.exists():
            self._training_metrics = {}
            return

        with metrics_path.open("r", encoding="utf-8") as file:
            self._training_metrics = json.load(file)
