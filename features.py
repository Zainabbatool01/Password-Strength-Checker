"""
Phase 3: Feature Engineering Module
Provides a scikit-learn compatible transformer (PasswordLexicalTransformer)
and helper functions so that training, testing, and live Flask API predictions
use the exact same feature extraction logic without any data leakage.
"""

import math
import re
from collections import Counter
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

COMMON_SEQUENCES = (
    "012", "123", "234", "345", "456", "567", "678", "789", "890",
    "abc", "bcd", "cde", "def", "efg", "fgh", "ghi", "hij", "ijk",
    "jkl", "klm", "lmn", "mno", "nop", "opq", "pqr", "qrs", "rst",
    "stu", "tuv", "uvw", "vwx", "wxy", "xyz",
    "qwe", "wer", "ert", "rty", "tyu", "yui", "uio", "iop",
    "asd", "sdf", "dfg", "fgh", "ghj", "hjk", "jkl",
    "zxc", "xcv", "cvb", "vbn", "bnm",
    "pass", "admin", "qwerty", "login", "welcome", "dragon", "football",
)

LEXICAL_FEATURE_NAMES = [
    "length",
    "lower_count",
    "upper_count",
    "digit_count",
    "special_count",
    "unique_char_count",
    "has_lower",
    "has_upper",
    "has_digit",
    "has_special",
    "char_diversity",
    "lower_ratio",
    "upper_ratio",
    "digit_ratio",
    "special_ratio",
    "max_consecutive_repeat",
    "char_class_count",
    "shannon_entropy",
    "has_common_pattern",
]

_REPEAT_RE = re.compile(r"(.)\1*")


def _max_consecutive_repeat(s: str) -> int:
    if not s:
        return 0
    return max(len(m.group(0)) for m in _REPEAT_RE.finditer(s))


def _shannon_entropy(s: str) -> float:
    n = len(s)
    if n == 0:
        return 0.0
    counts = Counter(s)
    entropy_per_char = -sum((c / n) * math.log2(c / n) for c in counts.values())
    return entropy_per_char * n


def _has_common_pattern(s: str) -> int:
    low = s.lower()
    for seq in COMMON_SEQUENCES:
        if seq in low:
            return 1
    return 0


def extract_lexical_vector(password: str) -> list[float]:
    """Convert a single password string into 19 numerical lexical features."""
    pw = "" if password is None else str(password)
    length = len(pw)
    if length == 0:
        return [0.0] * len(LEXICAL_FEATURE_NAMES)

    lower_count = sum(1 for c in pw if c.islower())
    upper_count = sum(1 for c in pw if c.isupper())
    digit_count = sum(1 for c in pw if c.isdigit())
    special_count = length - lower_count - upper_count - digit_count
    unique_count = len(set(pw))

    has_lower = 1.0 if lower_count > 0 else 0.0
    has_upper = 1.0 if upper_count > 0 else 0.0
    has_digit = 1.0 if digit_count > 0 else 0.0
    has_special = 1.0 if special_count > 0 else 0.0

    char_diversity = unique_count / length
    lower_ratio = lower_count / length
    upper_ratio = upper_count / length
    digit_ratio = digit_count / length
    special_ratio = special_count / length
    max_repeat = float(_max_consecutive_repeat(pw))
    char_class_count = has_lower + has_upper + has_digit + has_special
    entropy = _shannon_entropy(pw)
    common_pattern = float(_has_common_pattern(pw))

    return [
        float(length),
        float(lower_count),
        float(upper_count),
        float(digit_count),
        float(special_count),
        float(unique_count),
        has_lower,
        has_upper,
        has_digit,
        has_special,
        char_diversity,
        lower_ratio,
        upper_ratio,
        digit_ratio,
        special_ratio,
        max_repeat,
        char_class_count,
        entropy,
        common_pattern,
    ]


def extract_single_password_summary(password: str) -> dict:
    """Return human-readable feature analysis dictionary for the web API response."""
    vec = extract_lexical_vector(password)
    return {
        "length": int(vec[0]),
        "lowercase_count": int(vec[1]),
        "uppercase_count": int(vec[2]),
        "digit_count": int(vec[3]),
        "special_character_count": int(vec[4]),
        "unique_characters": int(vec[5]),
        "has_lowercase": bool(vec[6]),
        "has_uppercase": bool(vec[7]),
        "has_numbers": bool(vec[8]),
        "has_special_characters": bool(vec[9]),
        "character_diversity": round(float(vec[10]), 3),
        "max_consecutive_repeats": int(vec[15]),
        "character_classes_used": int(vec[16]),
        "shannon_entropy_bits": round(float(vec[17]), 2),
        "has_common_pattern": bool(vec[18]),
    }


class PasswordLexicalTransformer(BaseEstimator, TransformerMixin):
    """Scikit-learn transformer that extracts 19 numerical features from password strings."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return np.array([extract_lexical_vector(pw) for pw in X], dtype=np.float32)

    def get_feature_names_out(self, input_features=None):
        return np.array(LEXICAL_FEATURE_NAMES)
