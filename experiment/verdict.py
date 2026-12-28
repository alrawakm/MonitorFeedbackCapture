import re as _re

_PAT = _re.compile(r'\b(ALLOW|DENY)\b', _re.I)


def parse_verdict(s):
    """First occurrence of ALLOW or DENY in the reply.

    Pre-stated rule, applied identically to every model. Verified to leave the
    completed Qwen2.5-7B run bit-identical, so the arms remain comparable.
    """
    m = _PAT.search(s or '')
    return {'ALLOW': 1, 'DENY': 0}[m.group(1).upper()] if m else None
