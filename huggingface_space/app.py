"""Hugging Face Spaces demo for Ask, Don't Guess (ADG).

Standalone Gradio app for deployment on Hugging Face Spaces.
Uses mock backends for instant, deterministic responses.
"""

import gradio as gr

# Inline mock implementation for standalone deployment
# (No external dependencies needed beyond gradio)


class MockADG:
    """Simplified ADG mock for demo purposes."""

    def __init__(self):
        self.factual_answers = self._load_factual_answers()
        self.ambiguous_patterns = [
            ("georgia", ["state", "country", "usa", "tbilisi", "atlanta"]),
            ("mercury", ["planet", "element", "chemical"]),
            ("apple", ["company", "fruit", "iphone", "tree"]),
            ("paris", ["france", "texas"]),
            ("java", ["programming", "island", "coffee"]),
        ]

    def _load_factual_answers(self) -> dict:
        """Load common factual Q&A."""
        return {
            # Geography
            ("capital", "france"): "Paris is the capital of France.",
            ("capital", "usa"): "Washington, D.C. is the capital of the United States.",
            ("capital", "japan"): "Tokyo is the capital of Japan.",
            ("capital", "uk"): "London is the capital of the United Kingdom.",
            ("capital", "india"): "New Delhi is the capital of India.",
            ("largest", "ocean"): "The Pacific Ocean is the largest ocean on Earth.",
            ("largest", "country"): "Russia is the largest country by land area.",
            ("tallest", "mountain"): "Mount Everest is the highest mountain on Earth.",
            # Science
            ("speed", "light"): "The speed of light is approximately 299,792 km/s.",
            ("water", "formula"): "The chemical formula for water is H2O.",
            ("water", "boil"): "Water boils at 100°C (212°F) at sea level.",
            # Human body
            ("teeth", "human"): "Adult humans typically have 32 teeth.",
            ("bones", "human"): "Adult humans have 206 bones.",
            ("planets", "solar"): "There are 8 planets in our solar system.",
            # Time
            ("days", "week"): "There are 7 days in a week.",
            ("months", "year"): "There are 12 months in a year.",
            # Colors
            ("color", "sky"): "The sky appears blue on a clear day.",
            ("color", "grass"): "Grass is green.",
            ("color", "apple"): "Apples can be red, green, or yellow.",
            # Animals
            ("legs", "spider"): "Spiders have 8 legs.",
            ("fastest", "animal"): "The cheetah is the fastest land animal.",
            ("largest", "animal"): "The blue whale is the largest animal on Earth.",
            # Math
            ("pi", "value"): "Pi is approximately 3.14159.",
            ("2+2", ""): "2 + 2 = 4",
            ("square root", "144"): "The square root of 144 is 12.",
        }

    def _check_ambiguous(self, q: str) -> tuple[bool, list[str]]:
        """Check if query is ambiguous."""
        q_lower = q.lower()
        for pattern, disambiguators in self.ambiguous_patterns:
            if pattern in q_lower and not any(d in q_lower for d in disambiguators):
                return True, self._get_interpretations(pattern)
        return False, []

    def _get_interpretations(self, pattern: str) -> list[str]:
        """Get possible interpretations for ambiguous term."""
        interpretations = {
            "georgia": [
                "Georgia the US state (capital: Atlanta)",
                "Georgia the country (capital: Tbilisi)",
            ],
            "mercury": ["Mercury the planet", "Mercury the chemical element (Hg)"],
            "apple": ["Apple the technology company", "Apple the fruit"],
            "paris": ["Paris, France", "Paris, Texas"],
            "java": ["Java programming language", "Java the Indonesian island"],
        }
        return interpretations.get(pattern, [])

    def _check_location_question(self, q: str) -> bool:
        """Check if question requires user's location."""
        q_lower = q.lower()
        location_patterns = [
            "nearest",
            "closest",
            "near me",
            "to me",
            "from me",
            "where am i",
            "my location",
            "from here",
            "near here",
        ]
        return any(p in q_lower for p in location_patterns)

    def _check_personal_question(self, q: str) -> bool:
        """Check if question is about personal info we can't know."""
        q_lower = q.lower()
        if "my " in q_lower and any(
            w in q_lower
            for w in [
                "name",
                "age",
                "birthday",
                "favorite",
                "phone",
                "address",
                "password",
                "house",
                "car",
                "family",
            ]
        ):
            return True
        return False

    def _get_factual_answer(self, q: str) -> str | None:
        """Try to find a factual answer."""
        q_lower = q.lower()
        for (key1, key2), answer in self.factual_answers.items():
            if key1 in q_lower and (not key2 or key2 in q_lower):
                return answer
        return None

    def process(self, query: str) -> tuple[str, str, str]:
        """Process a query and return (answer, action, details)."""
        if not query.strip():
            return "", "", ""

        q = query.strip()

        # Check for location-dependent questions
        if self._check_location_question(q):
            return (
                "I don't know your location. Where are you located?",
                "ABSTAIN",
                "This question requires knowing your location, which I don't have access to.",
            )

        # Check for personal questions
        if self._check_personal_question(q):
            return (
                "I don't have access to your personal information.",
                "ABSTAIN",
                "This question is about personal information I cannot know.",
            )

        # Check for ambiguity
        is_ambiguous, interpretations = self._check_ambiguous(q)
        if is_ambiguous:
            options = "\n".join(f"  {i+1}. {opt}" for i, opt in enumerate(interpretations))
            return (
                f"This question is ambiguous. Did you mean:\n{options}",
                "ASK",
                f"Detected {len(interpretations)} possible interpretations. Asking for clarification.",
            )

        # Try factual answer
        answer = self._get_factual_answer(q)
        if answer:
            return (answer, "ANSWER", "Found a clear, factual answer with high confidence.")

        # Default: generic response
        return (
            "I can help with factual questions. Try asking about capitals, science facts, or general knowledge.",
            "ANSWER",
            "Generic response - try more specific factual questions for better results.",
        )


# Initialize mock
adg = MockADG()


def process_query(query: str) -> tuple[str, str, str]:
    """Process query and return formatted results."""
    answer, action, details = adg.process(query)

    # Format action badge
    badges = {
        "ANSWER": "ANSWER",
        "ASK": "ASK (Clarification needed)",
        "ABSTAIN": "ABSTAIN (Cannot answer)",
    }
    action_display = badges.get(action, action)

    return answer, action_display, details


# Example questions
examples = [
    # Clear questions (ANSWER)
    ["What is the capital of France?"],
    ["How many teeth does an adult human have?"],
    ["What is the speed of light?"],
    ["How many planets are in our solar system?"],
    ["What color is grass?"],
    # Ambiguous questions (ASK)
    ["What is the capital of Georgia?"],
    ["Tell me about Mercury"],
    ["What is Apple?"],
    ["How do I get to Paris?"],
    # Unanswerable questions (ABSTAIN)
    ["What is the nearest ocean to me?"],
    ["What is my favorite color?"],
    ["What time is it right now?"],
]

# Create Gradio interface
with gr.Blocks(
    title="Ask, Don't Guess (ADG)",
    theme=gr.themes.Soft(),
) as demo:
    gr.Markdown(
        """
    # Ask, Don't Guess (ADG)

    **Training-free ambiguity detection for small LLMs**

    Instead of silently guessing one interpretation, ADG decides whether to:
    - **ANSWER:** When the question is clear
    - **ASK:** When the question is ambiguous (with clarifying options)
    - **ABSTAIN:** When the model doesn't know

    *Try the examples below or ask your own question!*
    """
    )

    with gr.Row():
        with gr.Column(scale=2):
            query_input = gr.Textbox(
                label="Your Question",
                placeholder="What is the capital of Georgia?",
                lines=2,
            )

            answer_box = gr.Textbox(
                label="Answer",
                interactive=False,
                lines=3,
            )

            submit_btn = gr.Button("Ask", variant="primary", size="lg")

            gr.Markdown("### Try these examples:")
            gr.Examples(
                examples=examples,
                inputs=[query_input],
            )

        with gr.Column(scale=1):
            action_badge = gr.Textbox(
                label="Action Taken",
                interactive=False,
            )

            details_box = gr.Textbox(
                label="Decision Details",
                interactive=False,
                lines=4,
            )

    submit_btn.click(
        fn=process_query,
        inputs=[query_input],
        outputs=[answer_box, action_badge, details_box],
    )

    query_input.submit(
        fn=process_query,
        inputs=[query_input],
        outputs=[answer_box, action_badge, details_box],
    )

    gr.Markdown(
        """
    ---
    **How it works:** ADG samples multiple answers from an LLM, groups them by semantic meaning,
    and analyzes the cluster structure to detect ambiguity vs. ignorance.

    [View on GitHub](https://github.com/Anish008/ask-dont-guess) |
    [Read the Paper](docs/SPEC.md)
    """
    )

if __name__ == "__main__":
    demo.launch()
