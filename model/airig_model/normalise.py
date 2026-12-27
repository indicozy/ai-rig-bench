"""Normalise the llama-bench model string into family, size, quant bucket.

"llama 7B Q4_0" and "llama 7B mostly Q4_0" -> family llama, size 7b, quant Q4_0 (model_id llama-7b).
"qwen35moe 35B.A3B Q5_K - Medium" -> qwen35moe-35b-a3b, Q5_K_M.
"nemotron_h ?B Q4_K - Medium" -> nemotron_h-unknown, Q4_K_M.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_QUANT = re.compile(
    r"(MXFP4|BF16|F16|F32"
    r"|IQ\d_[A-Z]{1,2}"
    r"|Q\d_K(?:\s*-\s*(?:Small|Medium|Large|XL))?"
    r"|Q\d_\d)"
)
_KSUFFIX = {"Small": "S", "Medium": "M", "Large": "L", "XL": "XL"}
_SIZE = re.compile(r"^(\?|\d+(?:\.\d+)?)B(?:\.A(\d+(?:\.\d+)?)B)?$")


@dataclass(frozen=True)
class NormModel:
    family: str | None
    size: str | None  # "7b", "35b-a3b", None when the size is unknown ("?B")
    quant: str | None  # "Q4_0", "Q5_K_M", "MXFP4"; None when not found
    model_id: str | None  # "llama-7b"; None when there is no model string

    @property
    def size_known(self) -> bool:
        return self.size is not None


def normalise_quant(text: str) -> str | None:
    m = _QUANT.search(text)
    if not m:
        return None
    q = re.sub(r"\s*-\s*", "_", m.group(1))
    # Q5_K_Medium -> Q5_K_M
    m2 = re.match(r"^(Q\d_K)_(Small|Medium|Large|XL)$", q)
    if m2:
        return f"{m2.group(1)}_{_KSUFFIX[m2.group(2)]}"
    # IQ4_XS_4.25_bpw style trailing text is already dropped by the regex.
    return q


def normalise_model(model: str | None) -> NormModel:
    if not model or not model.strip():
        return NormModel(None, None, None, None)
    text = re.sub(r"\s+", " ", model.strip())
    text = re.sub(r"\bmostly\s+", "", text, flags=re.I)
    tokens = text.split(" ")
    family = tokens[0].lower()
    size = None
    for tok in tokens[1:]:
        m = _SIZE.match(tok)
        if m:
            if m.group(1) == "?":
                size = None
            else:
                size = m.group(1).replace(".", "p") + "b"
                if m.group(2):
                    size = f"{m.group(1).replace('.', 'p')}b-a{m.group(2).replace('.', 'p')}b"
            break
    quant = normalise_quant(text)
    model_id = f"{family}-{size or 'unknown'}"
    return NormModel(family, size, quant, model_id)
