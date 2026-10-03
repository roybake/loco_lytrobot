from .base import Observation, ObservationIndexContainer, ObservationContainer, ObservationType, StatefulObservation
from .goals import Goal, NoGoal

# register all goals
NoGoal.register()
