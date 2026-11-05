import os
from pathlib import Path


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


class Settings:
    model_path: Path = Path(
        _env("GEC_MODEL_PATH", "grammar/models/gec-production")
    )

    prompt_prefix: str = _env(
        "GEC_PROMPT_PREFIX",
        "Correct grammatical errors in the following sentence: ",
    )

    max_input_tokens: int = int(_env("GEC_MAX_INPUT_TOKENS", "128"))
    max_new_tokens: int = int(_env("GEC_MAX_NEW_TOKENS", "128"))
    num_beams: int = int(_env("GEC_NUM_BEAMS", "4"))

    device: str = _env("GEC_DEVICE", "auto")

    # Conservative gating — FROZEN after dev sweep (gating_sweep.json):
    # best dev F0.5 among gated configs at max_change_ratio=1.0 (0.4716 vs
    # 0.4721 raw); min_confidence=0.60 was non-binding on dev (all
    # confidences >= 0.9). Never tuned after test was touched.
    min_confidence: float = float(_env("GEC_MIN_CONFIDENCE", "0.60"))
    max_change_ratio: float = float(_env("GEC_MAX_CHANGE_RATIO", "1.0"))
    max_length_ratio_delta: float = float(
        _env("GEC_MAX_LENGTH_RATIO_DELTA", "0.50")
    )
    min_change_confidence: float = float(
        _env("GEC_MIN_CHANGE_CONFIDENCE", "0.55")
    )

    max_text_chars: int = int(_env("GEC_MAX_TEXT_CHARS", "4000"))

    @classmethod
    def reload(cls) -> "Settings":
        return cls()


settings = Settings()
