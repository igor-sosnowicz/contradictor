"""Module with a high-level Contradictor pipeline implementation."""

import asyncio
import random
from collections.abc import Collection, Iterable
from dataclasses import fields

from src.configuration import config
from src.data_models.abstract.configuration import ConfigurationValue
from src.data_models.api import ContradictOutput
from src.data_models.data_models import (
    Argument,
    ArgumentWithCounterarguments,
    FramedArgument,
    InterpretativeFrame,
    NLIResult,
    StyledFramedArgument,
)
from src.pipeline.config import PipelineConfiguration
from src.utils.logger import logger
from src.utils.timer import Timer


class ContradictorPipeline:
    """Full Contradictor pipeline defining data flow."""

    def __init__(
        self,
        pipes: PipelineConfiguration,
    ) -> None:
        """
        Initialise pipeline elements and set the computing backend.

        Args:
            pipes (PipelineConfiguration): Stages (pipes) of the pipeline.
        """
        self._pipes = pipes

    async def prepare(self) -> None:
        """Prepare all components of the Contradictor pipeline."""
        await self._pipes.argument_framer.prepare()
        await self._pipes.style_extractor.prepare()
        await self._pipes.encoder.prepare()
        await self._pipes.nli.prepare()

    async def __call__(
        self,
        reference_text: str,
    ) -> ContradictOutput:
        """
        Pass a reference text through the pipeline.

        Args:
            reference_text (str): A text from the user to match counterarguments to
                arguments found in the text.

        Returns:
            ContradictOutput: A list of arguments and
                matching counterarguments.

        Raises:
            ValueError: Raised if reference text is empty.
            UnsupportedError: Raised if a currently unsupported
                computing backend was used.
        """  # noqa: DOC502, # Exception is propagated by a private method called by this method.
        reference_text = self._sanitise_input(reference_text)

        logger.info("Starting the pipeline...")

        arguments = await self._get_arguments(reference_text)
        potential_counterarguments = await self._get_potential_counterarguments(
            reference_text
        )

        potential_counterarguments = await self._merge_claims(
            arguments=arguments, counterarguments=potential_counterarguments
        )

        with Timer(f"Framing {len(arguments)} arguments"):
            framed_arguments = self._pipes.argument_framer.frame(arguments)
        with Timer(
            f"Framing {len(potential_counterarguments)} potential counterarguments"
        ):
            framed_potential_counterarguments = self._pipes.argument_framer.frame(
                potential_counterarguments
            )

        with Timer("Matching counterarguments to arguments across all frames"):
            matched_arguments = await self._process_all_frames(
                frames=tuple(InterpretativeFrame),
                framed_arguments=framed_arguments,
                framed_counterarguments=framed_potential_counterarguments,
            )
        logger.info("Matching counterarguments to arguments completed.")
        return ContradictOutput(pairs=matched_arguments)

    async def _get_arguments(self, reference_text: str) -> list[Argument]:
        arguments = (await self._pipes.argument_extractor([reference_text]))[0]
        logger.debug(f"Extracted {len(arguments)} arguments from the reference text.")
        return arguments

    async def _get_potential_counterarguments(
        self, reference_text: str
    ) -> list[Argument]:
        documents = await self._pipes.search_pipeline.search(reference_text)

        other_texts = [document.text for document in documents]

        # Flatten the list of counterarguments.
        counterarguments = [
            counterargument
            for document_arguments in await self._pipes.argument_extractor(other_texts)
            for counterargument in document_arguments
        ]
        logger.debug(f"Extracted {len(counterarguments)} potential counterarguments.")
        random.seed(config.random_seed)
        random.shuffle(counterarguments)
        counterarguments = counterarguments[: config.counterargument_candidates_limit]
        logger.warning(
            "Reduced the number of counterarguments candidates to "
            f"{len(counterarguments)} for performance reasons."
        )
        return counterarguments

    def get_configuration(self) -> dict[str, ConfigurationValue]:
        """
        Get configuration of all components of Contradictor.

        Returns:
            dict[str, ConfigurationValue]: Hierarchical configuration report.
        """
        configuration = {}

        for pipe_field in fields(self._pipes):
            pipe_name = pipe_field.name
            pipe = getattr(self._pipes, pipe_name)

            configuration[pipe_name] = pipe.get_configuration()

        return configuration

    def _limit_arguments_for_nli(
        self, arguments: list[Argument], claims_of_counterarguments: list[str]
    ) -> tuple[list[Argument], int]:
        """Limit arguments to stay within the NLI merge pair budget."""
        nli_pair_count = len(arguments) * len(claims_of_counterarguments)
        if nli_pair_count > config.max_nli_merge_pairs:
            max_arguments = max(
                1, config.max_nli_merge_pairs // len(claims_of_counterarguments)
            )
            dropped = len(arguments) - max_arguments
            logger.warning(
                "NLI merge pair count {nli_pair_count} exceeds limit {limit}; "
                "dropping {dropped} argument(s), keeping first {max_arguments} of "
                "{total_arguments}.",
                nli_pair_count=nli_pair_count,
                limit=config.max_nli_merge_pairs,
                dropped=dropped,
                max_arguments=max_arguments,
                total_arguments=len(arguments),
            )
            arguments = arguments[:max_arguments]
            nli_pair_count = len(arguments) * len(claims_of_counterarguments)
        return arguments, nli_pair_count

    async def _merge_claims(
        self, arguments: list[Argument], counterarguments: list[Argument]
    ) -> list[Argument]:
        if not arguments or not counterarguments:
            logger.warning(
                "Skipping claim merging due to either missing arguments, or "
                "counterarguments, or both."
                f"arguments={len(arguments)}, counterarguments={len(counterarguments)}."
            )
            return []

        claims_of_counterarguments: list[str] = [
            claim.claim for claim in counterarguments
        ]

        arguments, nli_pair_count = self._limit_arguments_for_nli(
            arguments, claims_of_counterarguments
        )
        with Timer(f"NLI inference on {nli_pair_count} argument-counterargument pairs"):
            nli_results_by_argument = await self._pipes.nli(
                reference_texts=[argument.claim for argument in arguments],
                other_texts=claims_of_counterarguments,
            )

        merged_potential_counterarguments: list[Argument] = []
        for argument, nli_results in zip(
            arguments, nli_results_by_argument, strict=True
        ):
            merged = [
                Argument(
                    # Merge if entails.
                    claim=argument.claim
                    if nli_result == NLIResult.ENTAILMENT
                    # No merge in case of neutral or contradiction
                    else potential_counterargument.claim,
                    evidence=potential_counterargument.evidence,
                )
                for nli_result, potential_counterargument in zip(
                    nli_results, counterarguments, strict=True
                )
            ]
            merged_potential_counterarguments.extend(merged)

        counterargument_claims = {claim.claim for claim in counterarguments}
        merged_claims = {
            merged_argument.claim
            for merged_argument in merged_potential_counterarguments
        }
        # Distinct counterargument claims subsumed by an argument claim
        # disappear from the merged output.
        absorbed_claim_count = len(counterargument_claims - merged_claims)
        reduction_percentage = (
            (absorbed_claim_count / len(counterargument_claims) * 100)
            if counterargument_claims
            else 0.0
        )
        logger.debug(
            "Merging claims absorbed "
            f"{absorbed_claim_count} of {len(counterargument_claims)} "
            "distinct counterargument claims "
            f"({reduction_percentage:.2f}% reduction)."
        )

        return merged_potential_counterarguments

    def _filter_arguments_by_frame(
        self, frame: InterpretativeFrame, framed_arguments: Collection[FramedArgument]
    ) -> list[FramedArgument]:
        return [
            framed_argument
            for framed_argument in framed_arguments
            if framed_argument.primary_frame == frame
        ]

    async def _extract_style(
        self, framed_arguments: list[FramedArgument]
    ) -> list[StyledFramedArgument]:
        style_vectors = await self._pipes.style_extractor.extract(
            [str(argument) for argument in framed_arguments]
        )
        return [
            StyledFramedArgument(
                claim=argument.claim,
                evidence=argument.evidence,
                primary_frame=argument.primary_frame,
                frame_probabilities=argument.frame_probabilities,
                style_vector=style_vector,
            )
            for argument, style_vector in zip(
                framed_arguments, style_vectors, strict=True
            )
        ]

    async def _match_counterarguments_to_arguments_by_frame(
        self,
        arguments: Collection[FramedArgument],
        counterarguments: Collection[FramedArgument],
        frame: InterpretativeFrame,
    ) -> list[ArgumentWithCounterarguments]:
        shared_frame_counterarguments = self._filter_arguments_by_frame(
            framed_arguments=counterarguments,
            frame=frame,
        )
        shared_frame_arguments = self._filter_arguments_by_frame(
            framed_arguments=arguments,
            frame=frame,
        )
        logger.debug(
            f"After filtering, there are {len(shared_frame_arguments)} arguments and "
            f"{len(shared_frame_counterarguments)} potential counterarguments."
        )

        if not shared_frame_arguments:
            return []

        logger.debug("Style vectors extraction started.")
        with Timer(
            f"Style extraction for {len(shared_frame_counterarguments)} "
            f"counterarguments (frame={frame})"
        ):
            framed_and_styled_counterarguments = await self._extract_style(
                shared_frame_counterarguments
            )
        with Timer(
            f"Style extraction for {len(shared_frame_arguments)} arguments "
            f"(frame={frame})"
        ):
            framed_and_styled_arguments = await self._extract_style(
                shared_frame_arguments
            )
        logger.debug("Style vectors extracted.")

        logger.debug("Representation encoding has started.")
        with Timer(f"Encoding {len(shared_frame_arguments)} arguments (frame={frame})"):
            arguments_representation = await self._pipes.encoder(
                framed_and_styled_arguments
            )
        with Timer(
            f"Encoding {len(shared_frame_counterarguments)} counterarguments "
            f"(frame={frame})"
        ):
            counterarguments_representation = await self._pipes.encoder(
                framed_and_styled_counterarguments
            )
        logger.debug("Representation encoding has finished.")

        logger.debug("Matching counterarguments with arguments has started.")
        with Timer(
            f"Vector search: {len(shared_frame_arguments)} references x "
            f"{len(shared_frame_counterarguments)} candidates (frame={frame})"
        ):
            indices_by_argument = await self._pipes.vector_search.max_distance(
                references=arguments_representation,
                other=counterarguments_representation,
            )
        output = [
            ArgumentWithCounterarguments(
                argument=argument,
                counterarguments=tuple(
                    shared_frame_counterarguments[index] for index in indices
                ),
            )
            for argument, indices in zip(
                shared_frame_arguments, indices_by_argument, strict=True
            )
        ]
        logger.debug("Matching counterarguments with arguments has finished.")

        return output

    async def _process_all_frames(
        self,
        frames: Iterable[InterpretativeFrame],
        framed_arguments: Collection[FramedArgument],
        framed_counterarguments: Collection[FramedArgument],
    ) -> list[ArgumentWithCounterarguments]:
        # One coroutine for each frame
        tasks = [
            self._match_counterarguments_to_arguments_by_frame(
                arguments=framed_arguments,
                counterarguments=framed_counterarguments,
                frame=frame,
            )
            for frame in frames
        ]
        results = await asyncio.gather(*tasks)

        # Flatten the list of lists into a single output list.
        output: list[ArgumentWithCounterarguments] = []
        for result in results:
            output.extend(result)

        return output

    def _sanitise_input(self, text: str) -> str:
        """
        Sanitise the input text.

        Args:
            text (str): Text to be sanitised.

        Returns:
            str: Sanitised version of the text.

        Raises:
            ValueError: Raised if the text is empty or made of whitespaces only.
        """
        reference_text = text.strip()
        if not reference_text:
            raise ValueError("Reference text cannot be empty.")
        if len(reference_text) > config.reference_text_max_length:
            logger.warning(
                "The reference text is too long. Truncating it to "
                f"{config.reference_text_max_length} characters."
            )
            reference_text = reference_text[: config.reference_text_max_length]

        return reference_text
