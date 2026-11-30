"""Chat command for interactive conversation.

Per spec: CLI for multi-turn chat.
"""

from pathlib import Path

import typer
from rich import print as rprint
from rich.prompt import Prompt

from adg.conversation.manager import ConversationManager
from adg.core.types import Query
from adg.llm.mock_backend import MockLLMBackend
from adg.nli.mock_nli import MockNLIScorer


def chat_interactive(
    mock: bool = typer.Option(True, help="Use mock backends (no model loading)"),
    config: Path = typer.Option(Path("configs/base.yaml"), help="Config file path"),  # noqa: B008
) -> None:
    """Start interactive chat session."""
    if mock:
        llm = MockLLMBackend()
        nli = MockNLIScorer()
    else:
        # ponytail: lazy imports - don't load torch/transformers when using mock
        from adg.config.loader import load_config
        from adg.llm.hf_backend import HFLLMBackend
        from adg.nli.hf_nli import HFNLIScorer

        rprint(f"[dim]Loading models from {config}...[/dim]")
        cfg = load_config(config)
        llm = HFLLMBackend(cfg)
        nli = HFNLIScorer(cfg)
        rprint("[green]Models loaded.[/green]")

    manager = ConversationManager(llm_backend=llm, nli_scorer=nli)

    session = manager.start_session("cli_chat")

    rprint("[bold]Ask, Don't Guess - Interactive Chat[/bold]")
    rprint("Type 'quit' or 'exit' to end.\n")

    while True:
        user_input = Prompt.ask("[cyan]You[/cyan]")

        if user_input.lower() in {"quit", "exit", "q"}:
            rprint("[dim]Goodbye![/dim]")
            break

        q = Query(query_id=f"cli_{len(session.turns)}", text=user_input)
        session, response, decision = manager.process_query(session, q)

        action_emoji = {"ANSWER": "✅", "ASK": "❓", "ABSTAIN": "⚠️"}
        emoji = action_emoji.get(decision.action, "")

        rprint(f"\n[bold green]ADG[/bold green] {emoji}: {response}\n")
