from .base import DomainRandomizer
from .no_randomization import NoDomainRandomization

# register all domain randomizers
NoDomainRandomization.register()
