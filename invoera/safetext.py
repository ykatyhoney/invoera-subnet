"""safe_text: the only way a miner's string, or anything a miner's runner wrote, reaches a log line, an error message,
a file an operator reads or a terminal."""
from __future__ import annotations

__all__ = ["safe_text"]


def safe_text(value, limit: int = 120) -> str:
    """value as printable ASCII of at most limit characters.

    Bytes are decoded as Latin-1 (every byte is a character, nothing fails); any other value but a str or an int is
    shown by repr. Every character outside space to tilde is escaped as ascii() escapes it, so a newline, a terminal
    escape sequence, a NUL or a bidirectional mark arrives as \\n, \\x1b, \\x00 or \\u202e, never as itself. A
    backslash is doubled, so an escape the text already spelled out cannot pass for one of ours. A longer result
    is cut and ends in '...'. A huge int is described, not converted (Python may refuse to print one).
    """
    if isinstance(value, (bytes, bytearray)):
        text = bytes(value).decode("latin-1")
    elif isinstance(value, str):
        text = value
    elif isinstance(value, int) and not isinstance(value, bool):
        text = str(value) if abs(value) < 10 ** 30 else f"<an integer of {value.bit_length()} bits>"
    else:
        text = repr(value)
    out = []
    size = 0
    for c in text:
        piece = c if " " <= c <= "~" and c != "\\" else ascii(c)[1:-1]     # ascii() doubles a backslash
        out.append(piece)
        size += len(piece)
        if size > limit:
            break
    result = "".join(out)
    return result if len(result) <= limit else result[:max(0, limit - 3)] + "..."
