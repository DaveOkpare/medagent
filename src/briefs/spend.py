"""What a batch run actually cost, read from the `usage` every reply carries.

The estimate printed by `build` is priced from lengths before anything is sent. This tallies the four token
counts the API reports per reply -- uncached input, cache writes, cache reads and output -- and prices them at
Claude Opus 5.5's batch rates, so a run's real spend, and whether its cached system prompt actually hit, can be
read once it ends.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, Iterable

# Standard rates per million tokens (input, output) and the share of the input rate a cache read costs. A batch
# is billed at half of every token, cache reads and writes included.
RATES = {"claude-opus-5-5": (4.0, 20.0, 0.05), "claude-sonnet-5-5": (2.0, 10.0, 0.05),
         "claude-haiku-5-5": (0.10, 0.50, 0.10)}
BATCH_DISCOUNT = 0.5
CACHE_WRITE_SHARE_OF_INPUT = {"ephemeral_5m": 1.25, "ephemeral_1h": 2.0}
A_MILLION = 1_000_000


@dataclass
class Spend:
    """Token counts of a run, added reply by reply.

    Attributes:
        model: The model whose rates price the tokens.
        replies: How many replies were counted.
        input_tokens: Input billed at the full rate, which is everything not served from or written to the cache.
        cache_read_tokens: Input served from the cache.
        cache_write_tokens: Input written to the cache, by lifetime (`ephemeral_5m`, `ephemeral_1h`).
        output_tokens: Output, thinking included.
    """

    model: str = "claude-opus-5-5"
    replies: int = 0
    input_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: Dict[str, int] = field(
        default_factory=lambda: {lifetime: 0 for lifetime in CACHE_WRITE_SHARE_OF_INPUT})
    output_tokens: int = 0

    def add(self, usage: Any) -> None:
        """Count one reply's usage.

        Args:
            usage: The reply's `usage` object, or `None` when the request produced none.
        """
        if usage is None:
            return
        self.replies += 1
        self.input_tokens += usage.input_tokens or 0
        self.output_tokens += usage.output_tokens or 0
        self.cache_read_tokens += getattr(usage, "cache_read_input_tokens", 0) or 0
        written = getattr(usage, "cache_creation", None)
        if written is not None:
            for lifetime in self.cache_write_tokens:
                self.cache_write_tokens[lifetime] += getattr(written, lifetime + "_input_tokens", 0) or 0
        else:
            self.cache_write_tokens["ephemeral_5m"] += getattr(usage, "cache_creation_input_tokens", 0) or 0

    @property
    def dollars(self) -> float:
        """What the counted replies cost at batch rates."""
        input_rate, output_rate, read_share = RATES[self.model]
        writes = sum(tokens * CACHE_WRITE_SHARE_OF_INPUT[lifetime] for lifetime, tokens in self.cache_write_tokens.items())
        return (input_rate * BATCH_DISCOUNT / A_MILLION * (self.input_tokens + writes + self.cache_read_tokens * read_share)
                + self.output_tokens * output_rate * BATCH_DISCOUNT / A_MILLION)

    def as_dict(self) -> Dict[str, Any]:
        """The counts, the cache's hit share and the dollars, ready to print or save."""
        cacheable = self.cache_read_tokens + sum(self.cache_write_tokens.values())
        return {"model": self.model, "replies": self.replies, "input_tokens": self.input_tokens,
                "cache_read_tokens": self.cache_read_tokens, "cache_write_tokens": dict(self.cache_write_tokens),
                "output_tokens": self.output_tokens,
                "cache_read_share_of_cacheable": round(self.cache_read_tokens / cacheable, 3) if cacheable else None,
                "dollars": round(self.dollars, 4),
                "dollars_a_reply": round(self.dollars / self.replies, 4) if self.replies else None}


def spend_of(results: Iterable[Any], model: str = "claude-opus-5-5") -> Spend:
    """The spend of some batch results.

    Args:
        results: Batch results; a reply that did not succeed carries no usage and is not counted.
        model: The model that wrote them, which sets the rates.

    Returns:
        The tally.
    """
    spend = Spend(model=model)
    for result in results:
        if result.result.type == "succeeded":
            spend.add(result.result.message.usage)
    return spend
