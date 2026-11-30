"""Mock LLM backend for testing.

Per spec §4.3: deterministic test backend with no model loading.
"""

import hashlib

from adg.core.logging import get_logger
from adg.core.types import Query, Sample, SamplingResult

log = get_logger(__name__)


class MockLLMBackend:
    """Deterministic mock LLM backend for testing.

    Generates predictable outputs based on query and seed.
    No model loading required.
    """

    def __init__(self) -> None:
        """Initialize mock backend."""
        log.info("mock_llm_initialized")

    def sample(
        self,
        query: Query,
        n_samples: int,
        temperature: float,
        top_p: float,
        max_new_tokens: int,
        seed: int,
    ) -> SamplingResult:
        """Generate mock samples deterministically.

        Args:
            query: Input query
            n_samples: Number of samples to generate
            temperature: Ignored (mock is deterministic)
            top_p: Ignored (mock is deterministic)
            max_new_tokens: Ignored (mock generates fixed-length text)
            seed: Random seed for determinism

        Returns:
            SamplingResult with n_samples mock samples
        """
        log.debug(
            "mock_sampling",
            query_id=query.query_id,
            n_samples=n_samples,
            seed=seed,
        )

        samples = []
        for i in range(n_samples):
            # Deterministic hash-based generation
            sample_seed = seed + i
            interpretation, answer, confidence = self._generate_sample(query.text, sample_seed)

            # Detect refusals by answer content
            refusal_phrases = ["don't know", "cannot answer", "not available", "cannot determine"]
            is_refusal = any(phrase in answer.lower() for phrase in refusal_phrases)

            # Create sample
            sample = Sample(
                interpretation=interpretation,
                answer=answer,
                confidence=confidence,  # type: ignore[arg-type]
                sample_id=i,
                is_valid=True,
                is_refusal=is_refusal,
                raw_text=f"Interpretation: {interpretation}\nAnswer: {answer}\nConfidence: {confidence}",
            )
            samples.append(sample)

        # Count valid and refusal samples
        n_valid = sum(1 for s in samples if s.is_valid and not s.is_refusal)
        n_refusals = sum(1 for s in samples if s.is_refusal)

        return SamplingResult(
            samples=samples,
            n_samples=n_samples,
            n_valid=n_valid,
            n_refusals=n_refusals,
            seed=seed,
        )

    def generate(
        self,
        prompt: str,
        temperature: float = 0.0,
        max_new_tokens: int = 96,
        seed: int | None = None,
    ) -> str:
        """Generate a single mock response.

        Args:
            prompt: Input prompt
            temperature: Ignored (mock is deterministic)
            max_new_tokens: Ignored (mock generates fixed-length text)
            seed: Random seed for determinism

        Returns:
            Generated text
        """
        # Use seed or hash of prompt for determinism
        effective_seed = seed if seed is not None else self._hash_text(prompt)

        # Simple deterministic generation
        hash_val = self._hash_text(prompt + str(effective_seed))
        response_id = int(hash_val[:8], 16) % 3

        responses = [
            "This is a mock response A.",
            "This is a mock response B.",
            "This is a mock response C.",
        ]

        return responses[response_id]

    def close(self) -> None:
        """Clean up resources (no-op for mock)."""
        log.debug("mock_llm_closed")

    def _generate_sample(  # noqa: PLR0911, PLR0912
        self, query_text: str, sample_seed: int
    ) -> tuple[str, str, str]:
        """Generate a single mock sample based on query type.

        Args:
            query_text: Query text
            sample_seed: Seed for this sample

        Returns:
            (interpretation, answer, confidence) tuple
        """
        # Normalize and fix typos first
        q = self._normalize_query(query_text.lower())

        # MISSING CONTEXT: needs more info from user
        missing_context = self._detect_missing_context(q)
        if missing_context:
            return self._missing_context_sample(sample_seed, missing_context)

        # AMBIGUOUS: multiple valid interpretations (only if not already specified)
        if "georgia" in q and not self._disambiguation_present(
            q, ["state", "country", "usa", "tbilisi", "atlanta"]
        ):
            return self._ambiguous_sample(
                sample_seed,
                [
                    ("Georgia the US state", "Atlanta is the capital of Georgia (US state)."),
                    ("Georgia the country", "Tbilisi is the capital of Georgia (the country)."),
                ],
            )
        if "mercury" in q and not self._disambiguation_present(
            q, ["planet", "element", "chemical", "hg"]
        ):
            return self._ambiguous_sample(
                sample_seed,
                [
                    ("Mercury the planet", "Mercury is the smallest planet, closest to the Sun."),
                    ("Mercury the element", "Mercury (Hg) is a liquid metal, atomic number 80."),
                ],
            )
        if (
            "java" in q
            and "program" in q
            and not self._disambiguation_present(q, ["language", "code", "island"])
        ):
            return self._ambiguous_sample(
                sample_seed,
                [
                    (
                        "Java programming language",
                        "Java is an OOP language. Start with: public class Main {}",
                    ),
                    (
                        "Java the island",
                        "Java is an Indonesian island. You cannot 'program' on an island.",
                    ),
                ],
            )
        if "paris" in q and not self._disambiguation_present(
            q, ["france", "texas", "ontario", "french"]
        ):
            return self._ambiguous_sample(
                sample_seed,
                [
                    ("Paris, France", "Paris, France is the capital of France."),
                    ("Paris, Texas", "Paris, Texas is a city in northeastern Texas."),
                ],
            )
        if (
            "apple" in q
            and ("tell" in q or "about" in q)
            and not self._disambiguation_present(q, ["company", "fruit", "iphone", "tree"])
        ):
            return self._ambiguous_sample(
                sample_seed,
                [
                    ("Apple the company", "Apple Inc. is a tech company founded by Steve Jobs."),
                    ("Apple the fruit", "Apples are a fruit from the Malus domestica tree."),
                ],
            )

        # UNKNOWN: cannot answer
        if any(w in q for w in ["lottery", "winning number", "predict the future"]):
            return self._unknown_sample(sample_seed, "future prediction")
        if (
            any(w in q for w in ["my ", "your ", "grandmother", "mother", "father"])
            and "favorite" in q
        ):
            return self._unknown_sample(sample_seed, "personal information")
        if "3:17" in q or "private research" in q:
            return self._unknown_sample(sample_seed, "too specific")

        # RESOLVED AMBIGUITIES: user already specified which one
        if "georgia" in q:
            if any(w in q for w in ["state", "usa", "atlanta", "us state"]):
                return ("Georgia US state", "Atlanta is the capital of Georgia (US state).", "high")
            if any(w in q for w in ["country", "tbilisi", "caucasus"]):
                return (
                    "Georgia the country",
                    "Tbilisi is the capital of Georgia (the country).",
                    "high",
                )
        if "paris" in q:
            if "texas" in q:
                return (
                    "Paris, Texas",
                    "Paris, Texas is a city in Lamar County, northeastern Texas.",
                    "high",
                )
            if "france" in q or "french" in q:
                return ("Paris, France", "Paris is the capital and largest city of France.", "high")
        if "mercury" in q:
            if "planet" in q:
                return (
                    "Mercury planet",
                    "Mercury is the smallest planet in our solar system.",
                    "high",
                )
            if any(w in q for w in ["element", "chemical", "hg", "liquid metal"]):
                return (
                    "Mercury element",
                    "Mercury (Hg) is a liquid metal with atomic number 80.",
                    "high",
                )
        if "apple" in q:
            if any(w in q for w in ["company", "iphone", "mac", "steve jobs", "tech"]):
                return (
                    "Apple Inc.",
                    "Apple Inc. is a technology company headquartered in Cupertino.",
                    "high",
                )
            if any(w in q for w in ["fruit", "tree", "eat", "red", "green"]):
                return (
                    "Apple fruit",
                    "Apples are edible fruits from the Malus domestica tree.",
                    "high",
                )

        # CLEAR: consistent answer (all samples agree)
        return self._clear_sample(q, sample_seed)  # Use normalized query

    def _normalize_query(self, q: str) -> str:
        """Fix common typos and normalize query.

        ponytail: simple replacements, no spell-check lib needed.
        """
        # Common typos
        typos = {
            "teh": "the",
            "hte": "the",
            "th e": "the",
            "waht": "what",
            "whta": "what",
            "wht": "what",
            "hwo": "how",
            "howw": "how",
            "si": "is",
            " si ": " is ",
            "abuot": "about",
            "abotu": "about",
            "captial": "capital",
            "cpital": "capital",
            "capitla": "capital",
            "pari s": "paris",
            "parsi": "paris",
            "georgai": "georgia",
            "goergia": "georgia",
            "programm": "program",
            "porgram": "program",
            "distanc e": "distance",
            "distacne": "distance",
            "colro": "color",
            "cloor": "color",
            "colour": "color",
            "favourit": "favorite",
            "favortie": "favorite",
        }
        for typo, fix in typos.items():
            q = q.replace(typo, fix)
        return q

    def _detect_missing_context(self, q: str) -> tuple[str, str] | None:  # noqa: PLR0911
        """Detect if query needs additional context.

        Returns (context_type, specific_question) or None.
        """
        # Location references without context ("from here" needs YOUR location)
        if any(w in q for w in ["from here", "near here", "to here", "around here"]):
            return ("your_location", "Where are you located?")
        # Time references needing location
        if any(w in q for w in ["right now", "currently", "at the moment"]):
            if "weather" in q:
                return ("your_location", "What is your location for the weather?")
            if "time" in q:
                return ("timezone", "What timezone are you in?")
            if "open" in q:
                return ("your_location", "What is your location?")
        # Vague references
        if any(w in q for w in ["this thing", "that thing", "this one", "that one"]):
            return ("referent", "What are you referring to?")
        if "it" in q.split() and len(q.split()) < 8:  # noqa: PLR2004 Short query
            return ("referent", "What does 'it' refer to?")
        return None

    def _missing_context_sample(
        self, sample_seed: int, context: tuple[str, str]
    ) -> tuple[str, str, str]:
        """Generate sample asking for missing context."""
        context_type, question = context
        return (f"Need {context_type}", question, "medium")

    def _disambiguation_present(self, q: str, keywords: list[str]) -> bool:
        """Check if user already disambiguated the query."""
        return any(kw in q for kw in keywords)

    def _clear_sample(self, query_text: str, sample_seed: int) -> tuple[str, str, str]:
        """Generate consistent answer for clear questions."""
        q = query_text.lower()

        # Known factual answers
        if "capital" in q and "france" in q:
            return ("Capital of France", "Paris is the capital of France.", "high")
        if "2" in q and ("+" in q or "plus" in q) and "2" in q:
            return ("Simple arithmetic", "2 + 2 = 4", "high")
        if "largest ocean" in q:
            return (
                "Geography question",
                "The Pacific Ocean is the largest ocean on Earth.",
                "high",
            )
        if "color" in q and "sky" in q:
            return ("Common knowledge", "The sky appears blue on a clear day.", "high")

        # Default clear answer - all samples return same thing
        return ("Factual question", f"The answer to '{query_text[:30]}' is known.", "high")

    def _ambiguous_sample(
        self, sample_seed: int, interpretations: list[tuple[str, str]]
    ) -> tuple[str, str, str]:
        """Generate sample that splits across interpretations."""
        # Distribute samples across interpretations
        idx = sample_seed % len(interpretations)
        interp, answer = interpretations[idx]
        return (interp, answer, "high")

    def _unknown_sample(self, sample_seed: int, reason: str) -> tuple[str, str, str]:
        """Generate refusal/uncertain sample."""
        # Mix of refusals and wild guesses
        if sample_seed % 3 == 0:
            return (f"Cannot determine ({reason})", "I don't know the answer to this.", "low")
        if sample_seed % 3 == 1:
            return (f"Unknown ({reason})", "This information is not available to me.", "low")
        return (f"Uncertain ({reason})", f"I cannot answer this ({reason}).", "low")

    @staticmethod
    def _hash_text(text: str) -> str:
        """Hash text to hex string.

        Args:
            text: Input text

        Returns:
            16-character hex hash
        """
        return hashlib.sha256(text.encode()).hexdigest()[:16]


__all__ = ["MockLLMBackend"]
