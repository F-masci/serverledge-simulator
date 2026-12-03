"""Configurazione della funzione di reward a due termini della rev-1.

Esempio TOML nello scenario (tutti i parametri sono opzionali):

    [regions.edge.scaler.reward]
    w_k = 1.0                # opzionale (default: 1.0, peso costo energetico K_t)
    w_t = 1.0                # opzionale (default: 1.0, peso costo temporale D_t)
    k_ref = 0.01             # opzionale (default: 1.0, scala positiva di riferimento per K_t in kWh)
    d_ref = 10.0             # opzionale (default: 1.0, scala positiva di riferimento per D_t in req*s)
    timeout_penalty_s = 10.0 # opzionale (default: 10.0 s, T_timeout equivalente per rifiuti)
"""

from dataclasses import dataclass

from ._validation import nonnegative_number, positive_number, validate_mapping

# Prefisso canonico e campi opzionali ammessi nella sezione [*.reward].
_PREFIX = 'scaler.reward'
_OPTIONAL_FIELDS = ('w_k', 'w_t', 'k_ref', 'd_ref', 'timeout_penalty_s')


############################
### Reward configuration ###
############################

@dataclass(frozen=True)
class RewardConfig:
    """Parametri della reward a due termini: r_t = -[w_K * K_t / K_ref + w_T * D_t / D_ref]."""

    w_k: float = 1.0
    w_t: float = 1.0
    k_ref: float = 1.0
    d_ref: float = 1.0
    timeout_penalty_s: float = 10.0

    def __post_init__(self) -> None:
        """Valida e normalizza pesi, scale di riferimento e penalità di timeout della reward."""
        object.__setattr__(self, 'w_k', nonnegative_number(self.w_k, f'{_PREFIX}.w_k'))
        object.__setattr__(self, 'w_t', nonnegative_number(self.w_t, f'{_PREFIX}.w_t'))
        object.__setattr__(self, 'k_ref', positive_number(self.k_ref, f'{_PREFIX}.k_ref'))
        object.__setattr__(self, 'd_ref', positive_number(self.d_ref, f'{_PREFIX}.d_ref'))
        object.__setattr__(
            self,
            'timeout_penalty_s',
            nonnegative_number(self.timeout_penalty_s, f'{_PREFIX}.timeout_penalty_s'),
        )

    ### Parsing ###

    @classmethod
    def parse(cls, data: object, *, prefix: str = _PREFIX) -> 'RewardConfig':
        """Parse e validazione della configurazione della funzione di reward."""
        if data is None:
            return cls()

        # Verifica la struttura della tabella e le chiavi ammesse; la validazione dei valori avviene in __post_init__.
        table = validate_mapping(data, prefix, optional=_OPTIONAL_FIELDS)
        try:
            return cls(**table)  # type: ignore[arg-type]
        except ValueError as error:
            if prefix != _PREFIX:
                raise ValueError(str(error).replace(_PREFIX, prefix, 1)) from error
            raise
