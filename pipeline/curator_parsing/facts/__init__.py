"""Source-scoped fact work using the article agent's single execution loop."""

from dataclasses import replace
from ..reading import run as read_article


def run(module_input, *, backend, kind="material"):
    if kind not in {"material", "table"}:
        raise ValueError("facts kind must be material or table")
    result = read_article(
        module_input,
        backend=backend,
        allow_execution=True,
        goal="Collect source-grounded facts from the explicitly selected "
        + kind
        + " sources. Use normal Python when useful for structured data. Save records with field evidence and keep scientific labels unknown unless explicitly supported. Preserve remaining questions.",
    )
    return replace(result, module="facts")
