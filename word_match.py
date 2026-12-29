"""Whole-word matching for required-word, topic and DPO word checks.

Plain substring tests count 'man' inside 'many' and 'be' inside 'because'.
"""
import re


def contains_word(text: str, word: str) -> bool:
    pattern = r'(?<![A-Za-z])' + re.escape(word.strip().lower()) + r'(?![A-Za-z])'
    return re.search(pattern, text.lower()) is not None
