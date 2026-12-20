"""Nine Lives and Super Bunny with the common fallback."""
from v26_chase import Agent as Policy1
from v27_shelves import Agent as Policy2


class Agent(Policy2, Policy1):
    """Dispatch by brief and reset all handlers through super()."""
