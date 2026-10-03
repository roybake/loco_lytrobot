from .base import Reward
from .default import NoReward
from .utils import *

# register all rewards
NoReward.register()
