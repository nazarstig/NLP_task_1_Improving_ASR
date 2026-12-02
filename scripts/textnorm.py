"""Text normalization shared by corpus preparation and hypothesis scoring.

The same function MUST be applied to LM training text and to every ASR
candidate, otherwise the LM penalizes formatting differences instead of
recognition errors.

Choices:
  * all apostrophe variants (’ ʼ ‘ ` ′) -> ASCII '
  * "п ' ятирічний" -> "п'ятирічний": the ASR hypotheses split apostrophes
    with spaces while the references do not, so we re-join them for everyone
  * lowercase (headlines are title-cased inconsistently, LM is case-insensitive)
  * hyphens become word separators (нью-йорка -> нью йорка): like apostrophes,
    the hypotheses write them with spaces ("нью - йорка"), and unlike
    apostrophes a spaced hyphen cannot be safely re-joined (it may be a dash)
  * other punctuation removed
  * digits kept as tokens (numbers are rarely the site of ASR errors here)
"""
import re

_APOS = re.compile(r"[’ʼ‘`′´]")
_JOIN_APOS = re.compile(r"(\w)\s*'\s*(\w)")
_TOKEN = re.compile(r"\w+(?:'\w+)*")


def normalize(text: str) -> str:
    text = _APOS.sub("'", text)
    text = _JOIN_APOS.sub(r"\1'\2", text)
    text = text.lower().replace("_", " ")
    return " ".join(_TOKEN.findall(text))


_CYR = re.compile(r"[а-яіїєґ]")


def is_good_sentence(norm: str, min_tokens: int = 3) -> bool:
    """Keep sentences that are long enough and mostly Cyrillic."""
    toks = norm.split()
    if len(toks) < min_tokens:
        return False
    cyr = sum(1 for t in toks if _CYR.search(t))
    return cyr / len(toks) >= 0.6


if __name__ == "__main__":
    for s in ["Динамо підпише з Родрігешем п ' ятирічний контракт",
              "Вайлдер — Ортіс: «відео» нокауту!",
              "екс-президент заявив , що 20-річчя з’явилося"]:
        print(s, "->", normalize(s))
