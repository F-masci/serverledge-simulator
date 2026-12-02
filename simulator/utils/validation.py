"""Validatori condivisi per parametri numerici, interi, stringhe, booleani, domini e collezioni."""

import math
from collections.abc import Callable, Collection, Mapping, Sequence
from enum import Enum
from numbers import Integral, Real
from types import MappingProxyType
from typing import Any


##########################
### Numeric validators ###
##########################

def finite_number(value: float, name: str) -> float:
    """Verifica che il valore sia un numero reale finito (escludendo i booleani)."""
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
        raise ValueError(f'{name} deve essere un numero finito')
    return float(value)


def nonnegative_number(value: float, name: str) -> float:
    """Verifica che il valore sia un numero reale finito e non negativo (>= 0)."""
    number = finite_number(value, name)
    if number < 0:
        raise ValueError(f'{name} deve essere un numero finito e non negativo')
    return number


def positive_number(value: float, name: str) -> float:
    """Verifica che il valore sia un numero reale finito e strettamente positivo (> 0)."""
    number = finite_number(value, name)
    if number <= 0:
        raise ValueError(f'{name} deve essere finito e positivo')
    return number


def probability(value: float, name: str, *, upper_inclusive: bool = False) -> float:
    """Verifica che il valore sia una probabilità in [0, 1) oppure in [0, 1]."""
    number = nonnegative_number(value, name)
    if number > 1.0 or (not upper_inclusive and number >= 1.0):
        interval = '[0, 1]' if upper_inclusive else '[0, 1)'
        raise ValueError(f'{name} deve essere in {interval}')
    return number


##########################
### Integer validators ###
##########################

def integer(value: int, name: str) -> int:
    """Verifica che il valore sia un intero (escludendo i booleani)."""
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise ValueError(f'{name} deve essere un intero')
    return int(value)


def nonnegative_integer(value: int, name: str) -> int:
    """Verifica che il valore sia un intero non negativo (>= 0)."""
    number = integer(value, name)
    if number < 0:
        raise ValueError(f'{name} deve essere un intero non negativo')
    return number


def positive_integer(value: int, name: str) -> int:
    """Verifica che il valore sia un intero strettamente positivo (> 0)."""
    number = nonnegative_integer(value, name)
    if number == 0:
        raise ValueError(f'{name} deve essere positivo')
    return number


####################################
### String and domain validators ###
####################################

def string(value: object, name: str) -> str:
    """Verifica che il valore sia una stringa (anche vuota)."""
    if not isinstance(value, str):
        raise ValueError(f'{name} deve essere una stringa')
    return value


def nonempty_string(value: object, name: str) -> str:
    """Verifica che il valore sia una stringa non vuota (esclusi soli spazi)."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f'{name} deve essere una stringa non vuota')
    return value


def boolean(value: object, name: str) -> bool:
    """Verifica che il valore sia un booleano."""
    if not isinstance(value, bool):
        raise ValueError(f'{name} deve essere un booleano')
    return value


def one_of[T](value: T, allowed: Sequence[T], name: str) -> T:
    """Verifica che il valore appartenga alla sequenza dei valori ammessi."""
    if value not in allowed:
        choices = ', '.join(map(str, allowed))
        raise ValueError(f'{name} deve essere uno tra {choices}')
    return value


def enum_value[E: Enum](value: object, enum_cls: type[E], name: str) -> E:
    """Converte e valida il valore rispetto ai membri dell'enumerazione indicata."""
    if isinstance(value, enum_cls):
        return value
    try:
        return enum_cls(value)
    except ValueError as error:
        choices = ', '.join(str(member.value) for member in enum_cls)
        raise ValueError(f'{name} deve essere uno tra {choices}') from error


#########################################
### Collection and mapping validators ###
#########################################

def mapping(value: object, name: str) -> Mapping[str, object]:
    """Verifica che il valore sia una tabella/dizionario (Mapping)."""
    if not isinstance(value, Mapping):
        raise ValueError(f'{name} deve essere una tabella')
    return value


def validate_mapping(
    data: object,
    name: str,
    *,
    required: Collection[str] = (),
    optional: Collection[str] = (),
) -> Mapping[str, object]:
    """Valida una tabella verificando la presenza dei campi obbligatori e l'assenza di campi sconosciuti."""
    table = mapping(data, name)

    # Verifica la presenza di tutti i campi obbligatori.
    required_set = set(required)
    if missing := required_set - table.keys():
        raise ValueError(f'{name}: campi obbligatori mancanti: {sorted(missing)}')

    # Verifica che non siano presenti chiavi non ammesse.
    allowed_set = required_set | set(optional)
    if unknown := table.keys() - allowed_set:
        raise ValueError(f'{name}: campi sconosciuti: {sorted(map(str, unknown))}')

    return table


def string_sequence(
    value: object,
    name: str,
    *,
    allow_empty: bool = False,
    allow_tuple: bool = False,
    unique: bool = False,
) -> tuple[str, ...]:
    """Valida una lista (o tupla, se ammessa) di stringhe non vuote."""
    expected_types: type[object] | tuple[type[object], ...] = (list, tuple) if allow_tuple else list
    if not isinstance(value, expected_types):
        raise ValueError(f'{name} deve essere una lista di stringhe')

    if not allow_empty and not value:
        raise ValueError(f'{name} deve essere una lista non vuota')

    items = tuple(nonempty_string(item, name) for item in value)
    if unique and len(items) != len(set(items)):
        raise ValueError(f'{name} contiene valori duplicati')

    return items


def nonnegative_float_mapping(value: object, name: str) -> MappingProxyType[str, float]:
    """Valida una mappa da stringhe non vuote a numeri non negativi e la restituisce immutabile."""
    table = mapping(value, name)
    parsed = {
        key_name: nonnegative_number(raw_val, f'{name}.{key_name}')
        for raw_key, raw_val in table.items()
        for key_name in (nonempty_string(raw_key, name),)
    }
    return MappingProxyType(parsed)


def optional_value[T](value: object, validator: Callable[[Any, str], T], name: str) -> T | None:
    """Applica il validatore solo se il valore non è None."""
    if value is None:
        return None
    return validator(value, name)


###############
### Aliases ###
###############

# Alias semantici per istanti temporali e ritardi del motore a eventi discreti.
finite_time = finite_number
finite_delay = nonnegative_number
