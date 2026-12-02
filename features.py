"""
Reusable password feature extraction module.

Used identically during:
- Google Colab model training and evaluation
- Local Flask backend inference
- Automated unit and integration testing
"""

from __future__ import annotations

import math
from collections import Counter
from typing import Any, Dict, List, Sequence

FEATURE_NAMES: List[str] = [
    "length",
    "lowercase_count",
    "uppercase_count",
    "digit_count",
    "special_count",
    "lowercase_ratio",
    "uppercase_ratio",
    "digit_ratio",
    "special_ratio",
    "char_class_count",
    "unique_char_count",
    "unique_char_ratio",
    "entropy",
    "longest_repeat_run",
    "sequential_pattern_count",
]

LABEL_MAP: Dict[int, str] = {
    0: "Weak",
    1: "Medium",
    2: "Strong",
}

FEATURE_DESCRIPTIONS: Dict[str, str] = {
    "length": "Total number of characters in the password.",
    "lowercase_count": "Count of ASCII lowercase letters (a-z).",
    "uppercase_count": "Count of ASCII uppercase letters (A-Z).",
    "digit_count": "Count of ASCII numerical digits (0-9).",
    "special_count": "Count of non-alphanumeric characters (length - lowercase - uppercase - digit).",
    "lowercase_ratio": "Proportion of lowercase letters relative to total length.",
    "uppercase_ratio": "Proportion of uppercase letters relative to total length.",
    "digit_ratio": "Proportion of numerical digits relative to total length.",
    "special_ratio": "Proportion of special characters relative to total length.",
    "char_class_count": "Number of distinct character classes present (0 to 4).",
    "unique_char_count": "Number of unique characters in the password.",
    "unique_char_ratio": "Proportion of unique characters relative to total length.",
    "entropy": "Shannon character entropy in bits per character.",
    "longest_repeat_run": "Length of the longest consecutive run of identical characters.",
    "sequential_pattern_count": "Count of 3-character ascending or descending alphanumeric sequences (e.g., abc, 123, cba).",
}


def compute_shannon_entropy(password: str) -> float:
    """Compute Shannon character entropy (bits per character)."""
    length = len(password)
    if length == 0:
        return 0.0
    counts = Counter(password)
    entropy = 0.0
    for count in counts.values():
        p = count / length
        entropy -= p * math.log2(p)
    return round(entropy, 6)


def compute_longest_repeat_run(password: str) -> int:
    """Return the length of the longest consecutive repeated character run."""
    if not password:
        return 0
    longest = 1
    current = 1
    for i in range(1, len(password)):
        if password[i] == password[i - 1]:
            current += 1
            if current > longest:
                longest = current
        else:
            current = 1
    return longest


def compute_sequential_pattern_count(password: str) -> int:
    """Count 3-character ascending or descending alphanumeric sequences (case-insensitive)."""
    if len(password) < 3:
        return 0
    lower = password.lower()
    count = 0
    for i in range(len(lower) - 2):
        c1, c2, c3 = lower[i], lower[i + 1], lower[i + 2]
        if (c1.isdigit() and c2.isdigit() and c3.isdigit()) or (
            "a" <= c1 <= "z" and "a" <= c2 <= "z" and "a" <= c3 <= "z"
        ):
            d1 = ord(c2) - ord(c1)
            d2 = ord(c3) - ord(c2)
            if (d1 == 1 and d2 == 1) or (d1 == -1 and d2 == -1):
                count += 1
    return count


def extract_features_dict(password: str) -> Dict[str, Any]:
    """Extract all password features as an ordered dictionary."""
    if not isinstance(password, str):
        raise ValueError("Password must be a string.")

    length = len(password)
    lowercase = sum(1 for c in password if "a" <= c <= "z")
    uppercase = sum(1 for c in password if "A" <= c <= "Z")
    digits = sum(1 for c in password if "0" <= c <= "9")
    special = length - lowercase - uppercase - digits

    if length > 0:
        lowercase_ratio = lowercase / length
        uppercase_ratio = uppercase / length
        digit_ratio = digits / length
        special_ratio = special / length
        unique_count = len(set(password))
        unique_ratio = unique_count / length
    else:
        lowercase_ratio = 0.0
        uppercase_ratio = 0.0
        digit_ratio = 0.0
        special_ratio = 0.0
        unique_count = 0
        unique_ratio = 0.0

    char_class_count = (
        int(lowercase > 0)
        + int(uppercase > 0)
        + int(digits > 0)
        + int(special > 0)
    )

    entropy = compute_shannon_entropy(password)
    longest_repeat_run = compute_longest_repeat_run(password)
    sequential_pattern_count = compute_sequential_pattern_count(password)

    return {
        "length": length,
        "lowercase_count": lowercase,
        "uppercase_count": uppercase,
        "digit_count": digits,
        "special_count": special,
        "lowercase_ratio": round(lowercase_ratio, 6),
        "uppercase_ratio": round(uppercase_ratio, 6),
        "digit_ratio": round(digit_ratio, 6),
        "special_ratio": round(special_ratio, 6),
        "char_class_count": char_class_count,
        "unique_char_count": unique_count,
        "unique_char_ratio": round(unique_ratio, 6),
        "entropy": entropy,
        "longest_repeat_run": longest_repeat_run,
        "sequential_pattern_count": sequential_pattern_count,
    }


def extract_features_vector(password: str) -> List[float]:
    """Extract features in the exact column order defined by FEATURE_NAMES."""
    feats = extract_features_dict(password)
    return [float(feats[name]) for name in FEATURE_NAMES]


def extract_features_batch(passwords: Sequence[str]) -> List[List[float]]:
    """Extract feature vectors for a sequence of passwords."""
    return [extract_features_vector(pw) for pw in passwords]


def get_feature_config() -> Dict[str, Any]:
    """Return serializable feature extraction configuration."""
    return {
        "version": "1.0.0",
        "feature_names": list(FEATURE_NAMES),
        "feature_count": len(FEATURE_NAMES),
        "label_map": {str(k): v for k, v in LABEL_MAP.items()},
        "feature_descriptions": dict(FEATURE_DESCRIPTIONS),
        "character_policy": "UTF-8 printable characters (control characters removed during training; ASCII a-z, A-Z, 0-9 counted explicitly and all other printable characters counted as special).",
    }
