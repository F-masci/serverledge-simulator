"""Funzioni di hash deterministiche per il consistent hashing degli anelli."""


def fnv1a_32(key: str) -> int:
    """Calcola l'hash FNV-1a sui byte UTF-8 con aritmetica a 32 bit senza segno."""
    value = 2166136261
    for byte in key.encode('utf-8'):
        value = ((value ^ byte) * 16777619) & 0xFFFFFFFF
    return value
