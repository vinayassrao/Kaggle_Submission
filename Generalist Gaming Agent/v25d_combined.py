"""Chain the two new specialists before the shared v23 fallback."""
from v24b_share import Agent as DominationAgent
from v25c_pennants import Agent as RainbowAgent


class Agent(RainbowAgent, DominationAgent):
    """Both parents delegate unmatched briefs and reset through super()."""
