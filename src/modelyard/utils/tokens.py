from __future__ import annotations

import math
import re
from typing import Final

__all__ = ["estimate_tokens"]

_PIECES: Final = re.compile(r"\w+|[^\w\s]", re.UNICODE)
_CHARS_PER_TOKEN: Final = 4


def estimate_tokens(text: str) -> int:
    if not text:
        return 0
    return max(len(_PIECES.findall(text)), math.ceil(len(text) / _CHARS_PER_TOKEN))
