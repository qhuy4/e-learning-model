import re
from dataclasses import dataclass, field
from difflib import SequenceMatcher

TOKEN_RE = re.compile(r"\w+|[^\w\s]")

URL_RE = re.compile(
    r"(https?://\S+|www\.\S+|[\w.+-]+@[\w-]+\.[\w.]+)", re.IGNORECASE
)
NUMBER_RE = re.compile(r"^\d+(?:[.,]\d+)*$")


def find_tokens(text: str):
    """Return list of (token, start, end) with character offsets."""
    return [(m.group(0), m.start(), m.end()) for m in TOKEN_RE.finditer(text)]


def tokenize_words(text: str):
    return TOKEN_RE.findall(text)


@dataclass
class Change:
    type: str
    original: str
    corrected: str
    start: int
    end: int
    char_start: int = -1
    char_end: int = -1
    confidence: float = 1.0
    accepted: bool = True
    reject_reason: str = ""

    def to_dict(self):
        d = {
            "type": self.type,
            "original": self.original,
            "corrected": self.corrected,
            "start": self.start,
            "end": self.end,
            "accepted": self.accepted,
        }
        if self.char_start >= 0:
            d["char_start"] = self.char_start
            d["char_end"] = self.char_end
        if not self.accepted and self.reject_reason:
            d["reject_reason"] = self.reject_reason
        return d


@dataclass
class DiffResult:
    changes: list = field(default_factory=list)

    @property
    def accepted(self):
        return [c for c in self.changes if c.accepted]

    @property
    def rejected(self):
        return [c for c in self.changes if not c.accepted]


def diff_words(original: str, corrected: str):
    orig_tokens = tokenize_words(original)
    corr_tokens = tokenize_words(corrected)
    orig_spans = [(m.start(), m.end()) for m in TOKEN_RE.finditer(original)]

    matcher = SequenceMatcher(
        a=orig_tokens, b=corr_tokens, autojunk=False
    )

    changes = []
    for op, i1, i2, j1, j2 in matcher.get_opcodes():
        if op == "equal":
            continue
        original_text = " ".join(orig_tokens[i1:i2])
        corrected_text = " ".join(corr_tokens[j1:j2])
        char_start = orig_spans[i1][0] if i1 < len(orig_spans) else len(original)
        char_end = orig_spans[i2 - 1][1] if i2 > i1 else char_start
        changes.append(
            Change(
                type=op,
                original=original_text,
                corrected=corrected_text,
                start=i1,
                end=i2,
                char_start=char_start,
                char_end=char_end,
            )
        )

    return DiffResult(changes=changes)


def protected_values(text: str):
    values = set()
    for m in URL_RE.finditer(text):
        values.add(m.group(0).lower())
    for tok in tokenize_words(text):
        if NUMBER_RE.match(tok):
            values.add(tok)
    return values


def reconstruct_from_diff(original: str, diff: DiffResult) -> str:
    """Rebuild corrected text preserving original spacing/punctuation.

    Only accepted changes are applied. Operates on character offsets so
    untouched segments of the original are copied verbatim.
    """
    applicable = sorted(
        [c for c in diff.changes if c.accepted],
        key=lambda c: (c.char_start, c.char_end),
        reverse=True,
    )

    text = original
    for ch in applicable:
        if ch.type == "delete":
            replacement = ""
            tail = text[ch.char_end:]
            if ch.char_start > 0 and tail[:1] == " " and text[ch.char_start - 1:ch.char_start] == " ":
                pass
            seg = text[:ch.char_start] + replacement + tail
            if text[ch.char_start - 1:ch.char_start] == " " and tail[:1] == " ":
                seg = text[:ch.char_start] + tail[1:]
            text = seg
        elif ch.type == "insert":
            before = text[: ch.char_start]
            after = text[ch.char_start:]
            is_punct = not any(c.isalnum() for c in ch.corrected)
            if is_punct:
                sep = ""
                suffix = "" if after.startswith(" ") or not after else ""
            else:
                sep = " " if before and not before.endswith((" ", "\n")) and not after.startswith(" ") else ""
                suffix = "" if after.startswith(" ") or not after else " "
            text = before + sep + ch.corrected + suffix + after
        else:
            text = text[: ch.char_start] + ch.corrected + text[ch.char_end :]

    return text
