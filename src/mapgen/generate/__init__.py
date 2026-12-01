"""Map generation: the brief, the LLM that writes and revises specs, its prompts and the solvers.

The loop talks to the model only through the `LLM` interface in `mapgen.generate.llm`,
so it does not depend on the machine it runs on.
"""
