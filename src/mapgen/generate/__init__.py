"""Map generation: the brief that starts a generated map, the LLM that writes and revises specs, its prompts, and the deterministic parts of the loop.

The loop talks to the model only through the `LLM` interface in `mapgen.generate.llm`,
so it does not depend on the machine it runs on.
"""
