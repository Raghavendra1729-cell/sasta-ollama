def earliest_stop(text: str, stops: list[str]) -> int:
    earliest = -1
    for stop in stops:
        found = text.find(stop)
        if found >= 0 and (earliest < 0 or found < earliest):
            earliest = found
    return earliest


def held_back_length(text: str, stops: list[str]) -> int:
    longest = 0
    for stop in stops:
        for size in range(min(len(stop) - 1, len(text)), longest, -1):
            if text.endswith(stop[:size]):
                longest = size
                break
    return longest


class TextOutput:
    """Turns tokens into the text to send, holding back the end of the text while it could
    still grow into a stop string."""

    def __init__(self, detokenizer, stops: list[str]) -> None:
        self.detokenizer = detokenizer
        self.stops = stops
        self.held = ""
        detokenizer.reset()

    def add(self, token: int) -> tuple[str, bool]:
        """Returns (text to send now, whether a stop string was reached)."""
        self.detokenizer.add_token(token)
        self.held += self.detokenizer.last_segment
        stop_at = earliest_stop(self.held, self.stops)
        if stop_at >= 0:
            text, self.held = self.held[:stop_at], ""
            return text, True
        keep = held_back_length(self.held, self.stops)
        text = self.held[: len(self.held) - keep]
        self.held = self.held[len(text) :]
        return text, False

    def flush(self) -> tuple[str, bool]:
        """Same as add, at the end of the request: the held text is final."""
        self.detokenizer.finalize()
        self.held += self.detokenizer.last_segment
        stop_at = earliest_stop(self.held, self.stops)
        text = self.held[:stop_at] if stop_at >= 0 else self.held
        self.held = ""
        return text, stop_at >= 0
