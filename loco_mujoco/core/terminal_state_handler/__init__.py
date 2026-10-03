from .base import TerminalStateHandler
from .no_terminal import NoTerminalStateHandler

# register all terminal state handlers
NoTerminalStateHandler.register()
