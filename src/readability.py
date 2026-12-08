import re

_WORD = re.compile(r"[A-Za-z]+")
_SENT = re.compile(r"[.!?]+(?:\s|$)")


def count_syllables(word: str) -> int:
    w = word.lower()
    if len(w) <= 3:
        return 1
    w = re.sub(r"(?:[^laeiouy]es|ed|[^laeiouy]e)$", "", w)
    w = re.sub(r"^y", "", w)
    return max(1, len(re.findall(r"[aeiouy]{1,2}", w)))


def stats(text: str):
    words = _WORD.findall(text)
    n_words = max(1, len(words))
    n_sent = max(1, len(_SENT.findall(text)))
    n_syl = sum(count_syllables(w) for w in words)
    return n_words, n_sent, n_syl


def flesch_reading_ease(text: str) -> float:
    w, s, syl = stats(text)
    return 206.835 - 1.015 * (w / s) - 84.6 * (syl / w)


def flesch_kincaid_grade(text: str) -> float:
    w, s, syl = stats(text)
    return 0.39 * (w / s) + 11.8 * (syl / w) - 15.59
