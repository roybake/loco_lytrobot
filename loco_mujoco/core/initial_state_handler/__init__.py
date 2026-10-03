from .base import InitialStateHandler
from .default import DefaultInitialStateHandler

# register the initial state handlers
DefaultInitialStateHandler.register()
