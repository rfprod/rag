from typing import Literal

import ollama


def chat(
    model: str,
    messages: list[dict],
    *,
    temperature: float,
    seed: int,
    top_p: float | None = None,
    fmt: Literal["json"] | None = None,
) -> str:
    """Send messages to an Ollama model and return its response content.

    Sets the context window to 8192 tokens and includes ``top_p`` in the
    generation options only when provided. The ``fmt`` argument is passed
    through as the requested response format.

    Args:
        model: Name of the Ollama model to use.
        messages: Conversation messages to send.
        temperature: Sampling temperature for generation.
        seed: Seed used for generation.
        top_p: Optional nucleus-sampling parameter.
        fmt: Optional response format; ``"json"`` requests JSON output.

    Returns:
        The response message's content as a string.
    """

    options: dict = {"temperature": temperature, "seed": seed, "num_ctx": 8192}
    if top_p is not None:
        options["top_p"] = top_p

    resp = ollama.chat(
        model=model,
        messages=messages,
        think=False,
        format=fmt,
        options=options,
    )
    return resp["message"]["content"]
