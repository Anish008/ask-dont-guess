---
title: Ask Don't Guess
emoji: "?"
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 4.44.0
app_file: app.py
pinned: false
license: apache-2.0
short_description: Ambiguity detection - ANSWER, ASK, or ABSTAIN
---

# Ask, Don't Guess (ADG)

Training-free ambiguity detection for small LLMs.

When a user asks "What is the capital of Georgia?" — do they mean the US state or the country?
Instead of silently guessing, ADG decides whether to:

- **ANSWER:** When the question is clear
- **ASK:** When the question is ambiguous (with clarifying options)
- **ABSTAIN:** When the model doesn't know

## Try it!

Ask a question in the input box above. Try these examples:
- "What is the capital of France?" → ANSWER
- "What is the capital of Georgia?" → ASK (ambiguous!)
- "What is the nearest ocean to me?" → ABSTAIN (needs location)

## Learn More

- [GitHub Repository](https://github.com/Anish008/ask-dont-guess)
- [Full Specification](https://github.com/Anish008/ask-dont-guess/blob/main/docs/SPEC.md)
