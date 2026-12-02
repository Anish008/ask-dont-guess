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
        # Personal property/possessions - AI cannot know
        if "my " in q and any(
            w in q
            for w in [
                "house",
                "home",
                "room",
                "car",
                "phone",
                "computer",
                "yard",
                "garage",
                "kitchen",
                "bathroom",
                "bedroom",
                "office",
                "desk",
                "closet",
                "wallet",
                "bag",
                "fridge",
                "refrigerator",
            ]
        ):
            return self._unknown_sample(sample_seed, "personal property")
        # Counting questions about user's personal items
        if any(w in q for w in ["how many", "how much"]) and any(
            w in q for w in ["my ", "in my ", "do i have", "i own"]
        ):
            return self._unknown_sample(sample_seed, "personal count")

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
        # "nearest/closest X to me" needs user's location
        if ("nearest" in q or "closest" in q) and (
            "to me" in q or "near me" in q or "from me" in q
        ):
            return ("your_location", "I don't know your location. Where are you located?")
        # "where am i" or location-based questions about the user
        if "where am i" in q or "my location" in q:
            return ("your_location", "I don't have access to your location.")
        # Distance from user's position
        if "how far" in q and ("from me" in q or "am i" in q or "from here" in q):
            return ("your_location", "I don't know your location. Where are you?")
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

    def _count_letter_in_word(self, q: str) -> tuple[str, str, int] | None:
        """Extract letter and word from counting question, return (letter, word, count).

        Handles: "how many X in Y", "how many X's in Y", "how many X are in Y"
        """
        import re

        # Pattern: how many <letter>(s)('s)? (are )?(there )?in <word>
        pattern = r"how many\s+([a-z])(?:'?s)?\s+(?:are\s+)?(?:there\s+)?in\s+['\"]?(\w+)['\"]?"
        match = re.search(pattern, q)
        if match:
            letter, word = match.groups()
            count = word.lower().count(letter.lower())
            return (letter, word, count)
        return None

    def _is_nonsensical_count(self, q: str) -> bool:  # noqa: PLR0911
        """Detect nonsensical 'how many X in Y' questions.

        E.g., 'how many vents in strawberry' - vents don't exist in strawberries.
        """
        import re

        # Pattern: how many <word> (are )?(there )?in <word>
        pattern = r"how many\s+(\w+)\s+(?:are\s+)?(?:there\s+)?in\s+['\"]?(\w+)['\"]?"
        match = re.search(pattern, q)
        if not match:
            return False

        thing, container = match.groups()

        # Skip if thing is a single letter (handled by letter counting)
        if len(thing) == 1:
            return False

        # Categories of things
        physical_objects = {
            "vent",
            "vents",
            "window",
            "windows",
            "door",
            "doors",
            "wheel",
            "wheels",
            "car",
            "cars",
            "computer",
            "computers",
            "phone",
            "phones",
            "table",
            "tables",
            "chair",
            "chairs",
            "tv",
            "screen",
            "screens",
            "keyboard",
            "keyboards",
            "engine",
            "engines",
            "battery",
            "batteries",
            "wire",
            "wires",
            "pipe",
            "pipes",
            "screw",
            "screws",
            "nail",
            "nails",
            "bolt",
            "bolts",
            "gear",
            "gears",
        }

        body_parts = {
            "leg",
            "legs",
            "arm",
            "arms",
            "eye",
            "eyes",
            "ear",
            "ears",
            "nose",
            "noses",
            "hand",
            "hands",
            "foot",
            "feet",
            "finger",
            "fingers",
            "toe",
            "toes",
            "head",
            "heads",
            "brain",
            "brains",
            "heart",
            "hearts",
            "lung",
            "lungs",
        }

        foods = {
            "strawberry",
            "apple",
            "banana",
            "orange",
            "grape",
            "mango",
            "cherry",
            "tomato",
            "potato",
            "carrot",
            "onion",
            "lettuce",
            "cucumber",
            "pepper",
            "pizza",
            "burger",
            "sandwich",
            "cake",
            "bread",
            "rice",
            "pasta",
            "soup",
            "cookie",
            "chocolate",
            "candy",
            "fruit",
            "vegetable",
            "meat",
            "chicken",
        }

        words_text = {
            "word",
            "words",
            "sentence",
            "sentences",
            "letter",
            "letters",
            "name",
            "phrase",
            "paragraph",
            "text",
            "string",
            "character",
            "characters",
        }

        abstract = {
            "love",
            "hate",
            "happiness",
            "sadness",
            "anger",
            "fear",
            "joy",
            "peace",
            "truth",
            "lie",
            "idea",
            "thought",
            "dream",
            "hope",
            "faith",
            "belief",
            "time",
            "space",
            "nothing",
            "everything",
            "silence",
            "darkness",
            "light",
        }

        colors = {
            "red",
            "blue",
            "green",
            "yellow",
            "orange",
            "purple",
            "pink",
            "black",
            "white",
            "brown",
            "gray",
            "grey",
        }

        # Nonsensical combinations
        # Physical objects in foods
        if thing in physical_objects and container in foods:
            return True

        # Physical objects in words/text
        if thing in physical_objects and container in words_text:
            return True

        # Physical objects in abstract concepts
        if thing in physical_objects and container in abstract:
            return True

        # Body parts in foods (unless it's a gummy/candy)
        if thing in body_parts and container in foods:
            return True

        # Body parts in abstract concepts
        if thing in body_parts and container in abstract:
            return True

        # Body parts in words/text
        if thing in body_parts and container in words_text:
            return True

        # Colors in abstract concepts that have no color
        colorless_abstract = {"silence", "nothing", "thought", "idea", "time", "truth", "lie"}
        if thing in colors and container in colorless_abstract:
            return True

        # Foods in abstract concepts
        if thing in foods and container in abstract:
            return True

        return False

    def _clear_sample(  # noqa: PLR0911, PLR0912, PLR0915
        self, query_text: str, sample_seed: int
    ) -> tuple[str, str, str]:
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

        # Color questions
        if "color" in q or "colour" in q:
            if "apple" in q:
                return ("Common knowledge", "Apples can be red, green, or yellow.", "high")
            if "banana" in q:
                return (
                    "Common knowledge",
                    "Bananas are yellow when ripe, green when unripe.",
                    "high",
                )
            if "orange" in q:
                return ("Common knowledge", "Oranges are orange in color.", "high")
            if "grass" in q:
                return ("Common knowledge", "Grass is green.", "high")
            if "sun" in q:
                return ("Common knowledge", "The sun appears yellow or orange.", "high")
            if "blood" in q:
                return ("Common knowledge", "Blood is red.", "high")
            if "snow" in q:
                return ("Common knowledge", "Snow is white.", "high")

        # Human body questions
        if "teeth" in q and ("human" in q or "person" in q or "adult" in q or "people" in q):
            return ("Human anatomy", "Adult humans typically have 32 teeth.", "high")
        if "bones" in q and ("human" in q or "body" in q or "adult" in q):
            return ("Human anatomy", "Adult humans have 206 bones.", "high")
        if "fingers" in q and ("human" in q or "hand" in q or "person" in q):
            return ("Human anatomy", "Humans have 10 fingers (5 on each hand).", "high")
        if "toes" in q and ("human" in q or "foot" in q or "feet" in q):
            return ("Human anatomy", "Humans have 10 toes (5 on each foot).", "high")
        if "eyes" in q and ("human" in q or "person" in q or "people" in q):
            return ("Human anatomy", "Humans have 2 eyes.", "high")
        if "heart" in q and ("chamber" in q or "how many" in q):
            return ("Human anatomy", "The human heart has 4 chambers.", "high")

        # Animal questions
        if "legs" in q:
            if "spider" in q:
                return ("Animal facts", "Spiders have 8 legs.", "high")
            if "dog" in q or "cat" in q:
                return ("Animal facts", "Dogs and cats have 4 legs.", "high")
            if "insect" in q or "ant" in q or "bee" in q:
                return ("Animal facts", "Insects have 6 legs.", "high")
            if "octopus" in q:
                return ("Animal facts", "Octopuses have 8 arms (tentacles).", "high")

        # Planet/space questions
        if "planet" in q and "solar system" in q:
            return ("Astronomy", "There are 8 planets in our solar system.", "high")
        if "moon" in q and "earth" in q:
            return ("Astronomy", "Earth has 1 moon.", "high")

        # Days/time questions
        if "days" in q and "week" in q:
            return ("Common knowledge", "There are 7 days in a week.", "high")
        if "months" in q and "year" in q:
            return ("Common knowledge", "There are 12 months in a year.", "high")
        if "hours" in q and "day" in q:
            return ("Common knowledge", "There are 24 hours in a day.", "high")
        if "minutes" in q and "hour" in q:
            return ("Common knowledge", "There are 60 minutes in an hour.", "high")
        if "seconds" in q and "minute" in q:
            return ("Common knowledge", "There are 60 seconds in a minute.", "high")
        if "weeks" in q and "year" in q:
            return ("Common knowledge", "There are 52 weeks in a year.", "high")

        # Geography - capitals
        if "capital" in q:
            if "usa" in q or "united states" in q or "america" in q:
                return (
                    "Geography",
                    "Washington, D.C. is the capital of the United States.",
                    "high",
                )
            if "uk" in q or "united kingdom" in q or "england" in q or "britain" in q:
                return ("Geography", "London is the capital of the United Kingdom.", "high")
            if "japan" in q:
                return ("Geography", "Tokyo is the capital of Japan.", "high")
            if "china" in q:
                return ("Geography", "Beijing is the capital of China.", "high")
            if "india" in q:
                return ("Geography", "New Delhi is the capital of India.", "high")
            if "germany" in q:
                return ("Geography", "Berlin is the capital of Germany.", "high")
            if "italy" in q:
                return ("Geography", "Rome is the capital of Italy.", "high")
            if "spain" in q:
                return ("Geography", "Madrid is the capital of Spain.", "high")
            if "russia" in q:
                return ("Geography", "Moscow is the capital of Russia.", "high")
            if "australia" in q:
                return ("Geography", "Canberra is the capital of Australia.", "high")
            if "canada" in q:
                return ("Geography", "Ottawa is the capital of Canada.", "high")
            if "brazil" in q:
                return ("Geography", "Brasilia is the capital of Brazil.", "high")

        # Geography - other facts
        if "largest country" in q:
            return ("Geography", "Russia is the largest country by land area.", "high")
        if "smallest country" in q:
            return ("Geography", "Vatican City is the smallest country in the world.", "high")
        if "longest river" in q:
            return ("Geography", "The Nile is the longest river in the world.", "high")
        if "highest mountain" in q or "tallest mountain" in q:
            return ("Geography", "Mount Everest is the highest mountain on Earth.", "high")
        if "continent" in q and "how many" in q:
            return ("Geography", "There are 7 continents on Earth.", "high")
        if "ocean" in q and "how many" in q:
            return ("Geography", "There are 5 oceans on Earth.", "high")

        # Science basics
        if "water" in q and ("formula" in q or "chemical" in q or "h2o" in q):
            return ("Chemistry", "The chemical formula for water is H2O.", "high")
        if "boil" in q and "water" in q:
            return ("Physics", "Water boils at 100°C (212°F) at sea level.", "high")
        if "freeze" in q and "water" in q:
            return ("Physics", "Water freezes at 0°C (32°F).", "high")
        if "speed of light" in q:
            return ("Physics", "The speed of light is approximately 299,792 km/s.", "high")
        if "speed of sound" in q:
            return ("Physics", "The speed of sound is approximately 343 m/s in air.", "high")
        if "gravity" in q and "earth" in q:
            return ("Physics", "Earth's gravity is approximately 9.8 m/s².", "high")

        # Math basics
        if "pi" in q and ("value" in q or "what is" in q or "equal" in q):
            return ("Mathematics", "Pi (π) is approximately 3.14159.", "high")
        if "dozen" in q:
            return ("Mathematics", "A dozen equals 12.", "high")
        if "century" in q and "year" in q:
            return ("Common knowledge", "A century is 100 years.", "high")
        if "decade" in q and "year" in q:
            return ("Common knowledge", "A decade is 10 years.", "high")
        if "millennium" in q and "year" in q:
            return ("Common knowledge", "A millennium is 1000 years.", "high")

        # Famous people/inventions
        if "invented" in q or "invent" in q:
            if "telephone" in q:
                return ("History", "Alexander Graham Bell invented the telephone.", "high")
            if "light bulb" in q or "lightbulb" in q:
                return ("History", "Thomas Edison invented the practical light bulb.", "high")
            if "airplane" in q or "aeroplane" in q:
                return ("History", "The Wright Brothers invented the airplane.", "high")
            if "internet" in q:
                return ("History", "The internet was developed by ARPANET in the 1960s.", "high")
        if "wrote" in q or "author" in q:
            if "harry potter" in q:
                return ("Literature", "J.K. Rowling wrote the Harry Potter series.", "high")
            if "romeo and juliet" in q or "hamlet" in q:
                return (
                    "Literature",
                    "William Shakespeare wrote Romeo and Juliet and Hamlet.",
                    "high",
                )

        # Countries and languages
        if "language" in q and "spoken" in q:
            if "brazil" in q:
                return ("Geography", "Portuguese is the official language of Brazil.", "high")
            if "japan" in q:
                return ("Geography", "Japanese is the official language of Japan.", "high")
            if "china" in q:
                return ("Geography", "Mandarin Chinese is the official language of China.", "high")
        if "most spoken language" in q:
            return (
                "Geography",
                "English and Mandarin Chinese are the most spoken languages.",
                "high",
            )

        # Sports
        if "player" in q and "soccer" in q or "football team" in q:
            return ("Sports", "A soccer/football team has 11 players on the field.", "high")
        if "player" in q and "basketball" in q:
            return ("Sports", "A basketball team has 5 players on the court.", "high")
        if "rings" in q and "olympic" in q:
            return ("Sports", "The Olympic symbol has 5 rings.", "high")

        # Animals
        if "fastest animal" in q or "fastest land animal" in q:
            return ("Animal facts", "The cheetah is the fastest land animal.", "high")
        if "largest animal" in q:
            return ("Animal facts", "The blue whale is the largest animal on Earth.", "high")
        if "largest land animal" in q:
            return ("Animal facts", "The African elephant is the largest land animal.", "high")
        if "tallest animal" in q:
            return ("Animal facts", "The giraffe is the tallest animal.", "high")

        # Astronomy extended
        if "sun" in q and "star" in q:
            return ("Astronomy", "Yes, the Sun is a star.", "high")
        if "closest star" in q:
            return ("Astronomy", "The Sun is the closest star to Earth.", "high")
        if "closest planet" in q and "sun" in q:
            return ("Astronomy", "Mercury is the closest planet to the Sun.", "high")
        if "largest planet" in q:
            return ("Astronomy", "Jupiter is the largest planet in our solar system.", "high")
        if "smallest planet" in q:
            return ("Astronomy", "Mercury is the smallest planet in our solar system.", "high")
        if "red planet" in q:
            return ("Astronomy", "Mars is known as the Red Planet.", "high")

        # Basic definitions
        if "what is" in q:
            if "photosynthesis" in q:
                return (
                    "Biology",
                    "Photosynthesis is the process by which plants convert sunlight into energy.",
                    "high",
                )
            if "democracy" in q:
                return (
                    "Politics",
                    "Democracy is a system of government where citizens vote for their leaders.",
                    "high",
                )
            if "ecosystem" in q:
                return (
                    "Biology",
                    "An ecosystem is a community of living organisms and their environment.",
                    "high",
                )
            if "gravity" in q:
                return (
                    "Physics",
                    "Gravity is a force that attracts objects with mass toward each other.",
                    "high",
                )
            if "atom" in q:
                return (
                    "Chemistry",
                    "An atom is the smallest unit of matter that retains chemical properties.",
                    "high",
                )
            if "molecule" in q:
                return ("Chemistry", "A molecule is a group of atoms bonded together.", "high")
            if "dna" in q:
                return (
                    "Biology",
                    "DNA is a molecule carrying genetic instructions for living organisms.",
                    "high",
                )
            if "evolution" in q:
                return (
                    "Biology",
                    "Evolution is the process of change in species over generations.",
                    "high",
                )
            if "inflation" in q:
                return (
                    "Economics",
                    "Inflation is the rate at which prices increase over time.",
                    "high",
                )
            if "gdp" in q:
                return (
                    "Economics",
                    "GDP is the total value of goods and services produced in a country.",
                    "high",
                )
            if "cryptocurrency" in q or "bitcoin" in q:
                return (
                    "Technology",
                    "Cryptocurrency is a digital currency using cryptography for security.",
                    "high",
                )
            if "artificial intelligence" in q or " ai " in q:
                return (
                    "Technology",
                    "AI is the simulation of human intelligence by computer systems.",
                    "high",
                )
            if "climate change" in q:
                return (
                    "Environment",
                    "Climate change is long-term shifts in global temperatures and weather.",
                    "high",
                )
            if "renewable energy" in q:
                return (
                    "Environment",
                    "Renewable energy comes from sources that naturally replenish, like solar and wind.",
                    "high",
                )
            if "vaccine" in q:
                return (
                    "Medicine",
                    "A vaccine is a substance that stimulates immunity against diseases.",
                    "high",
                )
            if "antibiotic" in q:
                return (
                    "Medicine",
                    "Antibiotics are medicines that kill or stop the growth of bacteria.",
                    "high",
                )

        # More capitals - Africa
        if "capital" in q:
            if "egypt" in q:
                return ("Geography", "Cairo is the capital of Egypt.", "high")
            if "south africa" in q:
                return (
                    "Geography",
                    "Pretoria is the administrative capital of South Africa.",
                    "high",
                )
            if "nigeria" in q:
                return ("Geography", "Abuja is the capital of Nigeria.", "high")
            if "kenya" in q:
                return ("Geography", "Nairobi is the capital of Kenya.", "high")
            if "morocco" in q:
                return ("Geography", "Rabat is the capital of Morocco.", "high")
            if "ethiopia" in q:
                return ("Geography", "Addis Ababa is the capital of Ethiopia.", "high")
            # Asia
            if "south korea" in q or "korea" in q:
                return ("Geography", "Seoul is the capital of South Korea.", "high")
            if "north korea" in q:
                return ("Geography", "Pyongyang is the capital of North Korea.", "high")
            if "vietnam" in q:
                return ("Geography", "Hanoi is the capital of Vietnam.", "high")
            if "thailand" in q:
                return ("Geography", "Bangkok is the capital of Thailand.", "high")
            if "indonesia" in q:
                return ("Geography", "Jakarta is the capital of Indonesia.", "high")
            if "malaysia" in q:
                return ("Geography", "Kuala Lumpur is the capital of Malaysia.", "high")
            if "philippines" in q:
                return ("Geography", "Manila is the capital of the Philippines.", "high")
            if "singapore" in q:
                return (
                    "Geography",
                    "Singapore is a city-state; Singapore is both city and capital.",
                    "high",
                )
            if "pakistan" in q:
                return ("Geography", "Islamabad is the capital of Pakistan.", "high")
            if "bangladesh" in q:
                return ("Geography", "Dhaka is the capital of Bangladesh.", "high")
            if "saudi arabia" in q:
                return ("Geography", "Riyadh is the capital of Saudi Arabia.", "high")
            if "iran" in q:
                return ("Geography", "Tehran is the capital of Iran.", "high")
            if "iraq" in q:
                return ("Geography", "Baghdad is the capital of Iraq.", "high")
            if "israel" in q:
                return ("Geography", "Jerusalem is the capital of Israel.", "high")
            if "turkey" in q:
                return ("Geography", "Ankara is the capital of Turkey.", "high")
            # Europe
            if "poland" in q:
                return ("Geography", "Warsaw is the capital of Poland.", "high")
            if "netherlands" in q or "holland" in q:
                return ("Geography", "Amsterdam is the capital of the Netherlands.", "high")
            if "belgium" in q:
                return ("Geography", "Brussels is the capital of Belgium.", "high")
            if "sweden" in q:
                return ("Geography", "Stockholm is the capital of Sweden.", "high")
            if "norway" in q:
                return ("Geography", "Oslo is the capital of Norway.", "high")
            if "denmark" in q:
                return ("Geography", "Copenhagen is the capital of Denmark.", "high")
            if "finland" in q:
                return ("Geography", "Helsinki is the capital of Finland.", "high")
            if "greece" in q:
                return ("Geography", "Athens is the capital of Greece.", "high")
            if "portugal" in q:
                return ("Geography", "Lisbon is the capital of Portugal.", "high")
            if "austria" in q:
                return ("Geography", "Vienna is the capital of Austria.", "high")
            if "switzerland" in q:
                return ("Geography", "Bern is the capital of Switzerland.", "high")
            if "ireland" in q:
                return ("Geography", "Dublin is the capital of Ireland.", "high")
            if "czech" in q or "czechia" in q:
                return ("Geography", "Prague is the capital of the Czech Republic.", "high")
            if "hungary" in q:
                return ("Geography", "Budapest is the capital of Hungary.", "high")
            if "ukraine" in q:
                return ("Geography", "Kyiv is the capital of Ukraine.", "high")
            # Americas
            if "mexico" in q:
                return ("Geography", "Mexico City is the capital of Mexico.", "high")
            if "argentina" in q:
                return ("Geography", "Buenos Aires is the capital of Argentina.", "high")
            if "colombia" in q:
                return ("Geography", "Bogota is the capital of Colombia.", "high")
            if "peru" in q:
                return ("Geography", "Lima is the capital of Peru.", "high")
            if "chile" in q:
                return ("Geography", "Santiago is the capital of Chile.", "high")
            if "cuba" in q:
                return ("Geography", "Havana is the capital of Cuba.", "high")
            # Oceania
            if "new zealand" in q:
                return ("Geography", "Wellington is the capital of New Zealand.", "high")

        # More geography facts
        if "population" in q:
            if "world" in q:
                return (
                    "Geography",
                    "The world population is approximately 8 billion people.",
                    "high",
                )
            if "china" in q:
                return ("Geography", "China has a population of about 1.4 billion people.", "high")
            if "india" in q:
                return ("Geography", "India has a population of about 1.4 billion people.", "high")
            if "usa" in q or "united states" in q:
                return (
                    "Geography",
                    "The USA has a population of about 330 million people.",
                    "high",
                )
        if "currency" in q:
            if "usa" in q or "united states" in q or "america" in q:
                return ("Geography", "The currency of the USA is the US Dollar (USD).", "high")
            if "uk" in q or "britain" in q or "england" in q:
                return ("Geography", "The currency of the UK is the British Pound (GBP).", "high")
            if "japan" in q:
                return ("Geography", "The currency of Japan is the Yen (JPY).", "high")
            if "europe" in q or "germany" in q or "france" in q:
                return (
                    "Geography",
                    "The currency of most European countries is the Euro (EUR).",
                    "high",
                )
            if "india" in q:
                return ("Geography", "The currency of India is the Indian Rupee (INR).", "high")
            if "china" in q:
                return ("Geography", "The currency of China is the Yuan/Renminbi (CNY).", "high")

        # History
        if "world war" in q:
            if "1" in q or "one" in q or "first" in q:
                return ("History", "World War I lasted from 1914 to 1918.", "high")
            if "2" in q or "two" in q or "second" in q:
                return ("History", "World War II lasted from 1939 to 1945.", "high")
        if "president" in q:
            if "first" in q and ("usa" in q or "united states" in q or "america" in q):
                return (
                    "History",
                    "George Washington was the first President of the United States.",
                    "high",
                )
            if "current" in q and ("usa" in q or "united states" in q):
                return (
                    "History",
                    "As of 2024, Joe Biden is the President of the United States.",
                    "high",
                )
        if "declaration of independence" in q:
            return (
                "History",
                "The US Declaration of Independence was signed on July 4, 1776.",
                "high",
            )
        if "moon landing" in q or "walked on the moon" in q:
            return (
                "History",
                "Neil Armstrong was the first person to walk on the Moon in 1969.",
                "high",
            )
        if "berlin wall" in q and "fall" in q:
            return ("History", "The Berlin Wall fell on November 9, 1989.", "high")
        if "titanic" in q and "sink" in q:
            return ("History", "The Titanic sank on April 15, 1912.", "high")
        if "french revolution" in q:
            return ("History", "The French Revolution began in 1789.", "high")
        if "renaissance" in q:
            return (
                "History",
                "The Renaissance was a cultural movement from the 14th to 17th century.",
                "high",
            )
        if "ancient egypt" in q or "pyramid" in q:
            return ("History", "The Great Pyramid of Giza was built around 2560 BCE.", "high")
        if "roman empire" in q and "fall" in q:
            return ("History", "The Western Roman Empire fell in 476 CE.", "high")
        if "columbus" in q and "america" in q:
            return ("History", "Christopher Columbus reached the Americas in 1492.", "high")
        if "magna carta" in q:
            return ("History", "The Magna Carta was signed in 1215.", "high")
        if "civil war" in q and ("america" in q or "usa" in q or "us" in q):
            return ("History", "The American Civil War lasted from 1861 to 1865.", "high")
        if "cold war" in q:
            return ("History", "The Cold War lasted from about 1947 to 1991.", "high")

        # More science
        if "element" in q:
            if "abundant" in q and "universe" in q:
                return (
                    "Chemistry",
                    "Hydrogen is the most abundant element in the universe.",
                    "high",
                )
            if "abundant" in q and "earth" in q:
                return (
                    "Chemistry",
                    "Oxygen is the most abundant element in Earth's crust.",
                    "high",
                )
            if "periodic table" in q and "how many" in q:
                return ("Chemistry", "There are 118 elements in the periodic table.", "high")
        if "gold" in q and "symbol" in q:
            return ("Chemistry", "The chemical symbol for gold is Au.", "high")
        if "silver" in q and "symbol" in q:
            return ("Chemistry", "The chemical symbol for silver is Ag.", "high")
        if "iron" in q and "symbol" in q:
            return ("Chemistry", "The chemical symbol for iron is Fe.", "high")
        if "oxygen" in q and "symbol" in q:
            return ("Chemistry", "The chemical symbol for oxygen is O.", "high")
        if "carbon" in q and "symbol" in q:
            return ("Chemistry", "The chemical symbol for carbon is C.", "high")
        if "absolute zero" in q:
            return ("Physics", "Absolute zero is -273.15°C or 0 Kelvin.", "high")
        if "light year" in q:
            return (
                "Physics",
                "A light year is the distance light travels in one year, about 9.46 trillion km.",
                "high",
            )
        if "earth" in q and "age" in q:
            return ("Science", "Earth is approximately 4.5 billion years old.", "high")
        if "sun" in q and "age" in q:
            return ("Science", "The Sun is approximately 4.6 billion years old.", "high")
        if "dinosaur" in q and "extinct" in q:
            return ("Science", "Dinosaurs went extinct about 66 million years ago.", "high")
        if "human" in q and "brain" in q and "percent" in q:
            return ("Biology", "Humans use all parts of their brain, not just 10%.", "high")
        if "cell" in q and "human body" in q:
            return ("Biology", "The human body has approximately 37 trillion cells.", "high")
        if "blood type" in q:
            return ("Biology", "The main blood types are A, B, AB, and O.", "high")
        if "chromosome" in q and "human" in q:
            return ("Biology", "Humans have 46 chromosomes (23 pairs).", "high")
        if "mitochondria" in q:
            return (
                "Biology",
                "Mitochondria are the powerhouses of the cell, producing ATP.",
                "high",
            )

        # Mathematics
        if "prime number" in q:
            return (
                "Mathematics",
                "A prime number is divisible only by 1 and itself (e.g., 2, 3, 5, 7, 11).",
                "high",
            )
        if "fibonacci" in q:
            return (
                "Mathematics",
                "The Fibonacci sequence is 0, 1, 1, 2, 3, 5, 8, 13, 21...",
                "high",
            )
        if "pythagorean theorem" in q:
            return (
                "Mathematics",
                "The Pythagorean theorem: a² + b² = c² for right triangles.",
                "high",
            )
        if "square root" in q:
            if "144" in q:
                return ("Mathematics", "The square root of 144 is 12.", "high")
            if "100" in q:
                return ("Mathematics", "The square root of 100 is 10.", "high")
            if "64" in q:
                return ("Mathematics", "The square root of 64 is 8.", "high")
            if "49" in q:
                return ("Mathematics", "The square root of 49 is 7.", "high")
            if "36" in q:
                return ("Mathematics", "The square root of 36 is 6.", "high")
            if "25" in q:
                return ("Mathematics", "The square root of 25 is 5.", "high")
            if "16" in q:
                return ("Mathematics", "The square root of 16 is 4.", "high")
            if "9" in q:
                return ("Mathematics", "The square root of 9 is 3.", "high")
            if "4" in q:
                return ("Mathematics", "The square root of 4 is 2.", "high")
        if "angle" in q and "triangle" in q:
            return ("Mathematics", "The sum of angles in a triangle is 180 degrees.", "high")
        if "angle" in q and "circle" in q:
            return ("Mathematics", "A circle has 360 degrees.", "high")
        if "sides" in q and "hexagon" in q:
            return ("Mathematics", "A hexagon has 6 sides.", "high")
        if "sides" in q and "pentagon" in q:
            return ("Mathematics", "A pentagon has 5 sides.", "high")
        if "sides" in q and "octagon" in q:
            return ("Mathematics", "An octagon has 8 sides.", "high")
        if "sides" in q and "triangle" in q:
            return ("Mathematics", "A triangle has 3 sides.", "high")
        if "sides" in q and "square" in q:
            return ("Mathematics", "A square has 4 sides.", "high")

        # Literature - more authors and books
        if "wrote" in q or "author" in q or "write" in q:
            if "pride and prejudice" in q:
                return ("Literature", "Jane Austen wrote Pride and Prejudice.", "high")
            if "1984" in q or "nineteen eighty" in q:
                return ("Literature", "George Orwell wrote 1984.", "high")
            if "great gatsby" in q:
                return ("Literature", "F. Scott Fitzgerald wrote The Great Gatsby.", "high")
            if "to kill a mockingbird" in q:
                return ("Literature", "Harper Lee wrote To Kill a Mockingbird.", "high")
            if "lord of the rings" in q:
                return ("Literature", "J.R.R. Tolkien wrote The Lord of the Rings.", "high")
            if "moby dick" in q:
                return ("Literature", "Herman Melville wrote Moby Dick.", "high")
            if "war and peace" in q:
                return ("Literature", "Leo Tolstoy wrote War and Peace.", "high")
            if "crime and punishment" in q:
                return ("Literature", "Fyodor Dostoevsky wrote Crime and Punishment.", "high")
            if "don quixote" in q:
                return ("Literature", "Miguel de Cervantes wrote Don Quixote.", "high")
            if "odyssey" in q or "iliad" in q:
                return ("Literature", "Homer wrote The Odyssey and The Iliad.", "high")
            if "divine comedy" in q:
                return ("Literature", "Dante Alighieri wrote The Divine Comedy.", "high")
            if "les miserables" in q:
                return ("Literature", "Victor Hugo wrote Les Misérables.", "high")
            if "sherlock holmes" in q:
                return (
                    "Literature",
                    "Arthur Conan Doyle wrote the Sherlock Holmes stories.",
                    "high",
                )
            if "frankenstein" in q:
                return ("Literature", "Mary Shelley wrote Frankenstein.", "high")
            if "dracula" in q:
                return ("Literature", "Bram Stoker wrote Dracula.", "high")
            if "alice in wonderland" in q:
                return ("Literature", "Lewis Carroll wrote Alice in Wonderland.", "high")
            if "hunger games" in q:
                return ("Literature", "Suzanne Collins wrote The Hunger Games.", "high")
            if "game of thrones" in q:
                return (
                    "Literature",
                    "George R.R. Martin wrote the Game of Thrones series.",
                    "high",
                )
            if "chronicles of narnia" in q:
                return ("Literature", "C.S. Lewis wrote The Chronicles of Narnia.", "high")

        # Music
        if "compose" in q or "composer" in q or "wrote" in q:
            if "beethoven" in q or "fifth symphony" in q or "moonlight sonata" in q:
                return (
                    "Music",
                    "Beethoven composed the Fifth Symphony and Moonlight Sonata.",
                    "high",
                )
            if "mozart" in q:
                return (
                    "Music",
                    "Mozart composed over 600 works including operas and symphonies.",
                    "high",
                )
            if "bach" in q:
                return (
                    "Music",
                    "Johann Sebastian Bach composed the Brandenburg Concertos.",
                    "high",
                )
            if "four seasons" in q:
                return ("Music", "Antonio Vivaldi composed The Four Seasons.", "high")
        if "instrument" in q:
            if "string" in q and "how many" in q:
                return (
                    "Music",
                    "Common string instruments: violin, viola, cello, double bass, guitar.",
                    "high",
                )
            if "piano" in q and "key" in q:
                return ("Music", "A standard piano has 88 keys.", "high")
            if "guitar" in q and "string" in q:
                return ("Music", "A standard guitar has 6 strings.", "high")
        if "beatles" in q:
            return (
                "Music",
                "The Beatles were John Lennon, Paul McCartney, George Harrison, and Ringo Starr.",
                "high",
            )
        if "king of pop" in q:
            return ("Music", "Michael Jackson is known as the King of Pop.", "high")
        if "queen of pop" in q:
            return ("Music", "Madonna is often called the Queen of Pop.", "high")
        if "elvis" in q and "king" in q:
            return ("Music", "Elvis Presley is known as the King of Rock and Roll.", "high")

        # Movies and Entertainment
        if "direct" in q or "director" in q:
            if "titanic" in q or "avatar" in q:
                return ("Movies", "James Cameron directed Titanic and Avatar.", "high")
            if "jaws" in q or "jurassic park" in q or "schindler" in q:
                return (
                    "Movies",
                    "Steven Spielberg directed Jaws, Jurassic Park, and Schindler's List.",
                    "high",
                )
            if "godfather" in q:
                return ("Movies", "Francis Ford Coppola directed The Godfather.", "high")
            if "star wars" in q:
                return (
                    "Movies",
                    "George Lucas created and directed the original Star Wars.",
                    "high",
                )
            if "inception" in q or "dark knight" in q or "interstellar" in q:
                return (
                    "Movies",
                    "Christopher Nolan directed Inception, The Dark Knight, and Interstellar.",
                    "high",
                )
        if "oscar" in q and "most" in q:
            return (
                "Movies",
                "Ben-Hur, Titanic, and The Lord of the Rings have won 11 Oscars each.",
                "high",
            )
        if "highest grossing" in q and "movie" in q:
            return ("Movies", "Avatar is the highest-grossing movie of all time.", "high")
        if "disney" in q and "first" in q and "movie" in q:
            return (
                "Movies",
                "Snow White and the Seven Dwarfs was Disney's first animated feature (1937).",
                "high",
            )
        if "pixar" in q and "first" in q:
            return ("Movies", "Toy Story was Pixar's first feature film (1995).", "high")
        if "marvel" in q and "first" in q:
            return (
                "Movies",
                "Iron Man was the first Marvel Cinematic Universe film (2008).",
                "high",
            )

        # Sports - expanded
        if "world cup" in q:
            if "most" in q and "win" in q:
                return ("Sports", "Brazil has won the most FIFA World Cups (5 times).", "high")
            if "host" in q and "2022" in q:
                return ("Sports", "Qatar hosted the 2022 FIFA World Cup.", "high")
        if "super bowl" in q and "most" in q and "win" in q:
            return (
                "Sports",
                "The New England Patriots and Pittsburgh Steelers have the most Super Bowl wins.",
                "high",
            )
        if "olympics" in q:
            if "first" in q or "ancient" in q:
                return ("Sports", "The ancient Olympics began in 776 BCE in Greece.", "high")
            if "modern" in q and "first" in q:
                return ("Sports", "The first modern Olympics were held in Athens in 1896.", "high")
        if "tennis" in q and "grand slam" in q:
            return (
                "Sports",
                "The four Grand Slams are Australian Open, French Open, Wimbledon, and US Open.",
                "high",
            )
        if "golf" in q and "major" in q:
            return (
                "Sports",
                "The four golf majors are Masters, PGA, US Open, and The Open.",
                "high",
            )
        if "baseball" in q and "player" in q:
            return ("Sports", "A baseball team has 9 players on the field.", "high")
        if "hockey" in q and "player" in q:
            return (
                "Sports",
                "An ice hockey team has 6 players on the ice (including goalie).",
                "high",
            )
        if "volleyball" in q and "player" in q:
            return ("Sports", "A volleyball team has 6 players on the court.", "high")
        if "cricket" in q and "player" in q:
            return ("Sports", "A cricket team has 11 players.", "high")
        if "rugby" in q and "player" in q:
            return ("Sports", "A rugby union team has 15 players.", "high")
        if "marathon" in q and ("distance" in q or "long" in q or "km" in q or "mile" in q):
            return ("Sports", "A marathon is 42.195 kilometers (26.2 miles).", "high")
        if "usain bolt" in q:
            return ("Sports", "Usain Bolt holds the 100m world record at 9.58 seconds.", "high")
        if "michael phelps" in q:
            return (
                "Sports",
                "Michael Phelps has won 23 Olympic gold medals, the most ever.",
                "high",
            )

        # Technology
        if "founded" in q or "founder" in q or "created" in q:
            if "apple" in q:
                return (
                    "Technology",
                    "Apple was founded by Steve Jobs, Steve Wozniak, and Ronald Wayne in 1976.",
                    "high",
                )
            if "microsoft" in q:
                return (
                    "Technology",
                    "Microsoft was founded by Bill Gates and Paul Allen in 1975.",
                    "high",
                )
            if "google" in q:
                return (
                    "Technology",
                    "Google was founded by Larry Page and Sergey Brin in 1998.",
                    "high",
                )
            if "facebook" in q or "meta" in q:
                return ("Technology", "Facebook was founded by Mark Zuckerberg in 2004.", "high")
            if "amazon" in q:
                return ("Technology", "Amazon was founded by Jeff Bezos in 1994.", "high")
            if "tesla" in q:
                return (
                    "Technology",
                    "Tesla was founded in 2003; Elon Musk joined in 2004.",
                    "high",
                )
            if "twitter" in q:
                return (
                    "Technology",
                    "Twitter was founded by Jack Dorsey and others in 2006.",
                    "high",
                )
        if "first computer" in q:
            return (
                "Technology",
                "ENIAC, built in 1945, is considered one of the first computers.",
                "high",
            )
        if "first smartphone" in q:
            return (
                "Technology",
                "The IBM Simon (1994) is considered the first smartphone.",
                "high",
            )
        if "first iphone" in q:
            return ("Technology", "The first iPhone was released on June 29, 2007.", "high")
        if "www" in q or "world wide web" in q:
            return ("Technology", "Tim Berners-Lee invented the World Wide Web in 1989.", "high")
        if "programming language" in q and "first" in q:
            return (
                "Technology",
                "FORTRAN (1957) is considered the first high-level programming language.",
                "high",
            )
        if "linux" in q and ("create" in q or "made" in q):
            return ("Technology", "Linux was created by Linus Torvalds in 1991.", "high")

        # Food and Cuisine
        if "pizza" in q and "origin" in q:
            return ("Food", "Pizza originated in Naples, Italy.", "high")
        if "sushi" in q and "origin" in q:
            return ("Food", "Sushi originated in Japan.", "high")
        if "chocolate" in q and "origin" in q:
            return ("Food", "Chocolate originated from cacao in Mesoamerica.", "high")
        if "coffee" in q and "origin" in q:
            return ("Food", "Coffee originated in Ethiopia.", "high")
        if "tea" in q and "origin" in q:
            return ("Food", "Tea originated in China.", "high")
        if "vitamin c" in q:
            return (
                "Food",
                "Citrus fruits, peppers, and strawberries are rich in Vitamin C.",
                "high",
            )
        if "calorie" in q and "water" in q:
            return ("Food", "Water has zero calories.", "high")

        # Art
        if "paint" in q or "painted" in q or "artist" in q:
            if "mona lisa" in q:
                return ("Art", "Leonardo da Vinci painted the Mona Lisa.", "high")
            if "starry night" in q:
                return ("Art", "Vincent van Gogh painted The Starry Night.", "high")
            if "last supper" in q:
                return ("Art", "Leonardo da Vinci painted The Last Supper.", "high")
            if "sistine chapel" in q:
                return ("Art", "Michelangelo painted the Sistine Chapel ceiling.", "high")
            if "scream" in q:
                return ("Art", "Edvard Munch painted The Scream.", "high")
            if "guernica" in q:
                return ("Art", "Pablo Picasso painted Guernica.", "high")
            if "girl with a pearl earring" in q:
                return ("Art", "Johannes Vermeer painted Girl with a Pearl Earring.", "high")
            if "water lilies" in q:
                return ("Art", "Claude Monet painted the Water Lilies series.", "high")
            if "birth of venus" in q:
                return ("Art", "Sandro Botticelli painted The Birth of Venus.", "high")
        if "louvre" in q and "located" in q:
            return ("Art", "The Louvre Museum is located in Paris, France.", "high")
        if "statue of david" in q:
            return ("Art", "Michelangelo sculpted the Statue of David.", "high")

        # Religion and Philosophy
        if "bible" in q and "book" in q:
            return (
                "Religion",
                "The Bible has 66 books (39 Old Testament, 27 New Testament).",
                "high",
            )
        if "quran" in q and "chapter" in q:
            return ("Religion", "The Quran has 114 chapters (surahs).", "high")
        if "buddhism" in q and "founded" in q:
            return (
                "Religion",
                "Buddhism was founded by Siddhartha Gautama (Buddha) around 500 BCE.",
                "high",
            )
        if "christianity" in q and "founded" in q:
            return ("Religion", "Christianity is based on the teachings of Jesus Christ.", "high")
        if "islam" in q and "founded" in q:
            return (
                "Religion",
                "Islam was founded by Prophet Muhammad in the 7th century CE.",
                "high",
            )
        if "hinduism" in q and "oldest" in q:
            return (
                "Religion",
                "Hinduism is considered one of the oldest religions, over 4000 years old.",
                "high",
            )
        if "ten commandments" in q:
            return (
                "Religion",
                "The Ten Commandments are rules given to Moses in the Bible.",
                "high",
            )
        if "philosophy" in q and "socrates" in q:
            return (
                "Philosophy",
                "Socrates was an ancient Greek philosopher, teacher of Plato.",
                "high",
            )
        if "philosophy" in q and "plato" in q:
            return (
                "Philosophy",
                "Plato was a Greek philosopher, student of Socrates, teacher of Aristotle.",
                "high",
            )
        if "philosophy" in q and "aristotle" in q:
            return (
                "Philosophy",
                "Aristotle was a Greek philosopher and scientist, student of Plato.",
                "high",
            )

        # Architecture
        if "tallest building" in q:
            return (
                "Architecture",
                "The Burj Khalifa in Dubai is the tallest building at 828 meters.",
                "high",
            )
        if "eiffel tower" in q and ("tall" in q or "height" in q):
            return ("Architecture", "The Eiffel Tower is 330 meters tall.", "high")
        if "eiffel tower" in q and "built" in q:
            return ("Architecture", "The Eiffel Tower was built in 1889.", "high")
        if "great wall" in q and "long" in q:
            return (
                "Architecture",
                "The Great Wall of China is over 21,000 kilometers long.",
                "high",
            )
        if "taj mahal" in q and "built" in q:
            return ("Architecture", "The Taj Mahal was built between 1632 and 1653.", "high")
        if "taj mahal" in q and "where" in q:
            return ("Architecture", "The Taj Mahal is located in Agra, India.", "high")
        if "colosseum" in q and "where" in q:
            return ("Architecture", "The Colosseum is located in Rome, Italy.", "high")
        if "seven wonders" in q and "ancient" in q:
            return (
                "Architecture",
                "The Seven Wonders include the Great Pyramid, Hanging Gardens, and more.",
                "high",
            )
        if "seven wonders" in q and "new" in q:
            return (
                "Architecture",
                "New Seven Wonders include the Great Wall, Machu Picchu, Taj Mahal.",
                "high",
            )

        # Health and Medicine
        if "vitamin d" in q and "source" in q:
            return ("Health", "Sunlight is the main source of Vitamin D.", "high")
        if "sleep" in q and "recommended" in q:
            return ("Health", "Adults should get 7-9 hours of sleep per night.", "high")
        if "water" in q and "drink" in q and "day" in q:
            return (
                "Health",
                "Adults should drink about 2 liters (8 glasses) of water daily.",
                "high",
            )
        if "normal body temperature" in q or "body temperature" in q:
            return ("Health", "Normal human body temperature is around 37°C (98.6°F).", "high")
        if "normal heart rate" in q or "heart rate" in q and "normal" in q:
            return ("Health", "Normal resting heart rate is 60-100 beats per minute.", "high")
        if "blood pressure" in q and "normal" in q:
            return ("Health", "Normal blood pressure is around 120/80 mmHg.", "high")

        # Countries and Facts
        if "largest city" in q:
            if "world" in q:
                return (
                    "Geography",
                    "Tokyo is the largest city by population in the world.",
                    "high",
                )
            if "usa" in q or "america" in q or "us" in q:
                return (
                    "Geography",
                    "New York City is the largest city in the USA by population.",
                    "high",
                )
        if "time zone" in q and "how many" in q:
            return ("Geography", "There are 24 time zones in the world.", "high")
        if "country" in q and "how many" in q:
            return ("Geography", "There are 195 recognized countries in the world.", "high")
        if "state" in q and "how many" in q and ("usa" in q or "america" in q or "us" in q):
            return ("Geography", "There are 50 states in the United States.", "high")
        if "island" in q and "largest" in q:
            return ("Geography", "Greenland is the largest island in the world.", "high")
        if "desert" in q and "largest" in q:
            return (
                "Geography",
                "The Sahara is the largest hot desert; Antarctica is the largest desert overall.",
                "high",
            )
        if "lake" in q and "largest" in q:
            return ("Geography", "The Caspian Sea is the largest lake by surface area.", "high")
        if "deepest" in q and ("ocean" in q or "sea" in q):
            return (
                "Geography",
                "The Mariana Trench is the deepest part of the ocean at 11,034 meters.",
                "high",
            )

        # Units and Conversions
        if "mile" in q and "kilometer" in q:
            return ("Conversions", "1 mile equals approximately 1.6 kilometers.", "high")
        if "pound" in q and "kilogram" in q:
            return ("Conversions", "1 kilogram equals approximately 2.2 pounds.", "high")
        if "fahrenheit" in q and "celsius" in q:
            return ("Conversions", "To convert °F to °C: (°F - 32) * 5/9.", "high")
        if "inch" in q and "centimeter" in q:
            return ("Conversions", "1 inch equals 2.54 centimeters.", "high")
        if "gallon" in q and "liter" in q:
            return ("Conversions", "1 US gallon equals approximately 3.78 liters.", "high")
        if "foot" in q and "meter" in q:
            return ("Conversions", "1 foot equals approximately 0.3 meters.", "high")
        if "ounce" in q and "gram" in q:
            return ("Conversions", "1 ounce equals approximately 28.35 grams.", "high")

        # More animals
        if "lifespan" in q or "live" in q:
            if "elephant" in q:
                return ("Animal facts", "Elephants can live 60-70 years.", "high")
            if "dog" in q:
                return ("Animal facts", "Dogs typically live 10-13 years.", "high")
            if "cat" in q:
                return ("Animal facts", "Cats typically live 12-18 years.", "high")
            if "tortoise" in q:
                return ("Animal facts", "Tortoises can live over 100 years.", "high")
            if "goldfish" in q:
                return ("Animal facts", "Goldfish can live 10-15 years with proper care.", "high")
            if "parrot" in q:
                return (
                    "Animal facts",
                    "Parrots can live 40-80 years depending on species.",
                    "high",
                )
        if "national animal" in q:
            if "usa" in q or "america" in q:
                return ("Animal facts", "The bald eagle is the national animal of the USA.", "high")
            if "india" in q:
                return ("Animal facts", "The Bengal tiger is the national animal of India.", "high")
            if "australia" in q:
                return ("Animal facts", "The kangaroo is the national animal of Australia.", "high")
            if "china" in q:
                return ("Animal facts", "The giant panda is the national animal of China.", "high")
        if "mammal" in q and "lay egg" in q:
            return ("Animal facts", "Platypus and echidna are mammals that lay eggs.", "high")
        if "bird" in q and "can't fly" in q or "cannot fly" in q:
            return (
                "Animal facts",
                "Penguins, ostriches, and emus are birds that cannot fly.",
                "high",
            )
        if "whale" in q and "mammal" in q:
            return ("Animal facts", "Yes, whales are mammals, not fish.", "high")
        if "dolphin" in q and "mammal" in q:
            return ("Animal facts", "Yes, dolphins are mammals, not fish.", "high")
        if "shark" in q and "fish" in q:
            return ("Animal facts", "Yes, sharks are fish.", "high")
        if "honeybee" in q or "honey bee" in q:
            return (
                "Animal facts",
                "Honeybees live in hives and are vital for pollination.",
                "high",
            )

        # Miscellaneous facts
        if "birthday" in q and "happy birthday" in q:
            return ("Facts", "'Happy Birthday to You' was written in 1893.", "high")
        if "zodiac" in q and "sign" in q and "how many" in q:
            return ("Facts", "There are 12 zodiac signs.", "high")
        if "compass" in q and "direction" in q:
            return (
                "Facts",
                "The four cardinal directions are North, South, East, and West.",
                "high",
            )
        if "rainbow" in q and "color" in q:
            return (
                "Facts",
                "A rainbow has 7 colors: red, orange, yellow, green, blue, indigo, violet.",
                "high",
            )
        if "playing card" in q and "deck" in q:
            return ("Facts", "A standard deck has 52 playing cards.", "high")
        if "chess" in q and "piece" in q:
            return ("Facts", "Each chess player starts with 16 pieces.", "high")
        if "monopoly" in q and "money" in q:
            return ("Facts", "Players start with $1,500 in Monopoly.", "high")

        # Letter counting questions - extract letter and word, count properly
        if "how many" in q and " in " in q:
            result = self._count_letter_in_word(q)
            if result:
                letter, word, count = result
                plural = "s" if count != 1 else ""
                return (
                    "Letter counting",
                    f"There are {count} '{letter}'{plural} in '{word}'.",
                    "high",
                )
            # "how many X in Y" where X is not a letter - likely nonsensical
            if self._is_nonsensical_count(q):
                return self._unknown_sample(sample_seed, "nonsensical question")

        # Default: return a generic factual-sounding response
        # ponytail: mock can't know everything, but needs a response for ANSWER action
        return ("General knowledge", f"Based on general knowledge: {query_text[:40]}...", "medium")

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
