from typing import Union, Any, Tuple, Dict
from types import ModuleType
import numpy as np
import jax.numpy as jnp
from mujoco import MjSpec, MjModel, MjData
from mujoco.mjx import Model, Data
from loco_mujoco.core.observations.base import StatefulObservation, Observation
from loco_mujoco.core.stateful_object import StatefulObject


class Goal(StatefulObservation):
    """
    Base class representing a goal in the environment.

    Args:
        info_props (Dict): Information properties required for initialization.
        visualize_goal (bool): Whether to visualize the goal.
        n_visual_geoms (int): Number of visual geometries for visualization.
    """

    def __init__(self, info_props: Dict, visualize_goal: bool = False, n_visual_geoms: int = 0, **kwargs):
        self._initialized_from_traj = False
        self._info_props = info_props
        if visualize_goal:
            assert self.has_visual, (
                f"{self.__class__.__name__} does not support visualization. "
                f"Please set visualize_goal to False."
            )
        self.visualize_goal = visualize_goal
        Observation.__init__(self, obs_name=self.__class__.__name__, **kwargs)
        StatefulObject.__init__(self, n_visual_geoms)

    @property
    def has_visual(self) -> bool:
        """Check if the goal supports visualization. Needs to be implemented in subclasses."""
        raise NotImplementedError

    @property
    def requires_trajectory(self) -> bool:
        """Check if the goal requires a trajectory."""
        return False

    @classmethod
    def data_type(cls) -> Any:
        """Return the data type used by this goal."""
        return None

    def reset_state(self,
                    env: Any,
                    model: Union[MjModel, Model],
                    data: Union[MjData, Data],
                    carry: Any,
                    backend: ModuleType) -> Tuple[Union[MjData, Any], Any]:
        """
        Reset the state of the goal.

        Args:
            env (Any): The environment instance.
            model (Union[MjModel, Model]): The Mujoco model.
            data (Union[MjData, Data]): The Mujoco data.
            carry (Any): Carry object.
            backend (ModuleType): The backend (numpy or jax).

        Returns:
            Tuple[Union[MjData, Any], Any]: Updated data and carry.
        """
        assert self.initialized
        return data, carry

    def is_done(self,
                env: Any,
                model: Union[MjModel, Model],
                data: Union[MjData, Data],
                carry: Any,
                backend: ModuleType) -> bool:
        """
        Check if the goal is completed.

        Args:
            env (Any): The environment instance.
            model (Union[MjModel, Any]): The Mujoco model.
            data (Union[MjData, Any]): The Mujoco data.
            carry (Any): Carry object.
            backend (ModuleType): The backend (numpy or jax).

        Returns:
            bool: Whether the goal is done.
        """
        return False

    def mjx_is_done(self,
                    env: Any,
                    model: Union[MjModel, Model],
                    data: Union[MjData, Data],
                    carry: Any,
                    backend: ModuleType) -> bool:
        """
        Check if the goal is done (jax-compatible version).

        Args:
            env (Any): The environment instance.
            model (Union[MjModel, Model]): The Mujoco model.
            data (Union[MjData, Data]): The Mujoco data.
            carry (Any): Carry object.
            backend (ModuleType): The backend (numpy or jax).

        Returns:
            bool: Whether the goal is done.
        """
        return False

    def apply_spec_modifications(self,
                                 spec: MjSpec,
                                 info_props: Dict) -> MjSpec:
        """
        Apply modifications to the Mujoco XML specification to include the goal.

        Args:
            spec (MjSpec): Mujoco specification.
            info_props (Dict): Information properties.

        Returns:
            MjSpec: Modified Mujoco specification.
        """
        return spec

    def set_attr_compat(self,
                        data: Union[MjData, Data],
                        backend: ModuleType,
                        attr: str,
                        arr: Union[np.ndarray, jnp.ndarray],
                        ind: Union[np.ndarray, jnp.ndarray, None] = None) -> Union[MjData, Any]:
        """
        Set attributes in a backend-compatible manner.

        Args:
            data (Union[MjData, Data]): Data object to modify.
            backend (ModuleType): Backend to use (numpy or jax).
            attr (str): Attribute name to modify.
            arr (Union[np.ndarray, jnp.ndarray]): Array to set.
            ind (Union[np.ndarray, jnp.ndarray, None]): Indices to modify.

        Returns:
            Union[MjData, Any]: Modified data.
        """
        if ind is None:
            ind = backend.arange(len(arr))

        if backend == np:
            getattr(data, attr)[ind] = arr
        elif backend == jnp:
            data = data.replace(**{attr: getattr(data, attr).at[ind].set(arr)})
        else:
            raise NotImplementedError
        return data

    @property
    def initialized(self) -> bool:
        """Check if the goal is initialized."""
        init_from_traj = True if not self.requires_trajectory else self._initialized_from_traj
        return self._initialized_from_mj and init_from_traj

    @property
    def dim(self) -> int:
        """Get the dimension of the goal."""
        raise NotImplementedError

    @property
    def requires_spec_modification(self) -> bool:
        """Check if the goal requires specification modification."""
        return self.__class__.apply_spec_modifications != Goal.apply_spec_modifications

    @classmethod
    def list_goals(cls) -> list:
        """List all subclasses of Goal."""
        return [goal for goal in Goal.__subclasses__()]


class NoGoal(Goal):
    """
    Empty goal class.
    """

    def _init_from_mj(self,
                      env: Any,
                      model: Union[MjModel, Any],
                      data: Union[MjData, Any],
                      current_obs_size: int):
        """
        Initialize the class from Mujoco model and data.

        Args:
            env (Any): The environment instance.
            model (Union[MjModel, Any]): The Mujoco model.
            data (Union[MjData, Any]): The Mujoco data.
            current_obs_size (int): Current observation size.
        """
        self.min = [-np.inf] * self.dim
        self.max = [np.inf] * self.dim
        self.data_type_ind = np.array([])
        self.obs_ind = np.array([])
        self._initialized_from_mj = True

    def get_obs_and_update_state(self,
                                 env: Any,
                                 model: Union[MjModel, Model],
                                 data: Union[MjData, Data],
                                 carry: Any,
                                 backend: ModuleType) -> Tuple[Union[np.ndarray, jnp.ndarray], Any]:
        """
        Get the observation and update the state. Always returns an empty array for NoGoal.

        Args:
            env (Any): The environment instance.
            model (Union[MjModel, Any]): The Mujoco model.
            data (Union[MjData, Any]): The Mujoco data.
            carry (Any): Carry object.
            backend (ModuleType): The backend (numpy or jax).

        Returns:
            Tuple[Union[np.ndarray, jnp.ndarray], Any]: Empty observation and unchanged carry.
        """
        return backend.array([]), carry

    @property
    def has_visual(self) -> bool:
        """Check if the goal supports visualization. Always False for NoGoal."""
        return False

    @property
    def dim(self) -> int:
        """Get the dimension of the goal. Always 0 for NoGoal."""
        return 0

