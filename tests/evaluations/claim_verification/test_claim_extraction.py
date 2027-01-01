# Copyright (c) Microsoft. All rights reserved.

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import Any

import pytest

import eval_recipes.evaluations.claim_verification.claim_extraction as claim_extraction_mod
from eval_recipes.evaluations.claim_verification.claim_extraction import (
    ClaimExtraction,
    DecompositionResult,
    DisambiguationResult,
    InputClaimExtraction,
    SelectionResult,
)


async def test_claim_extraction_passes_excerpt_to_disambiguation_and_decomposition(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured_prompts: dict[str, str] = {}

    class FakeResponses:
        async def parse(
            self,
            *,
            model: str,
            input: list[dict[str, Any]],
            text_format: type[Any],
            **kwargs: Any,
        ) -> SimpleNamespace:
            captured_prompts[text_format.__name__] = str(input[1]["content"])
            if text_format is SelectionResult:
                parsed: Any = SelectionResult(
                    sentence="It increased by 15%.",
                    thought_process="verifiable",
                    final_submission="Contains a specific and verifiable proposition",
                    sentence_with_verifiable_info="It increased by 15%.",
                )
            elif text_format is DisambiguationResult:
                parsed = DisambiguationResult(
                    incomplete_names_acronyms_abbreviations_reasoning="none",
                    linguistic_ambiguity_reasoning="pronoun 'It'",
                    changes_needed_reasoning="resolve 'It' from excerpt",
                    changes_needed=True,
                    decontextualized_sentences=["The dragon population increased by 15%."],
                )
            elif text_format is DecompositionResult:
                parsed = DecompositionResult(
                    sentence="The dragon population increased by 15%.",
                    referential_terms_to_clarify="none",
                    max_clarified_sentence="The dragon population increased by 15%.",
                    range_of_possible_propositions="single claim",
                    specific_verifiable_decontextualized_propositions=["The dragon population increased by 15%."],
                    specific_verifiable_decontextualized_propositions_with_clarifications=[
                        "The dragon population increased by 15%."
                    ],
                )
            else:
                raise AssertionError(f"Unexpected text_format: {text_format}")
            return SimpleNamespace(output_parsed=parsed)

    @asynccontextmanager
    async def fake_create_client(provider: str = "openai") -> AsyncIterator[SimpleNamespace]:
        yield SimpleNamespace(responses=FakeResponses())

    monkeypatch.setattr(claim_extraction_mod, "create_client", fake_create_client)

    surrounding_context = (
        "The Northern Peaks dragon population was surveyed in 2025. "
        "It increased by 15%. "
        "Conservationists attributed this to improved nesting conditions."
    )
    extractor = ClaimExtraction(
        InputClaimExtraction(
            user_question="How did the dragon population change?",
            excerpt=surrounding_context,
            sentence="It increased by 15%.",
        )
    )
    claims = await extractor.run()

    assert claims == ["The dragon population increased by 15%."]
    for step in ("SelectionResult", "DisambiguationResult", "DecompositionResult"):
        assert "improved nesting conditions" in captured_prompts[step]


async def test_claim_extraction_empty_sentence_returns_empty(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_create_client(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("create_client should not be called for empty sentences")

    monkeypatch.setattr(claim_extraction_mod, "create_client", fail_create_client)

    extractor = ClaimExtraction(
        InputClaimExtraction(
            user_question="Any question",
            excerpt="Some surrounding context.",
            sentence="",
        )
    )
    assert await extractor.run() == []
