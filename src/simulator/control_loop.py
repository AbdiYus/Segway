"""
The segway's brain: an observer and a controller, each swappable at runtime.

Role in the system
------------------
Owned by a Segway, which calls update() once per control sample with the
latest measurement. Holds every controller and observer the segway can use,
but only one of each is active. Knows nothing about the true state, the
plant or rendering.
"""

import numpy as np

from ..controllers import Controller, ControllerType
from ..models import CONFIG
from ..observers import Observer, ObserverType


class ControlLoop:
    """Observer + controller, run once per control sample."""

    def __init__(
        self,
        controllers: dict[ControllerType, Controller],
        observers: dict[ObserverType, Observer],
        active_controller: ControllerType,
        active_observer: ObserverType,
    ) -> None:
        self.controllers = controllers
        self.observers = observers
        self.active_controller = active_controller
        self.active_observer = active_observer
        self.first_update = True
        self.goal = np.zeros(2)
        # Dead-reckoned [x, y], kept here so it survives a controller switch.
        # Same formula and same estimates as inside the MPCs, so the two agree.
        self.position = np.zeros(2)

    @property
    def controller(self) -> Controller:
        return self.controllers[self.active_controller]

    @property
    def observer(self) -> Observer:
        return self.observers[self.active_observer]

    # ============================== Switching ============================
    def switch_controller_to(self, chosen_controller: ControllerType) -> None:
        """The new controller starts from where the robot is, not from the origin."""
        controller = self.controllers[chosen_controller]
        controller.reset()
        if hasattr(controller, "set_position"):
            controller.set_position(self.position)
        self.active_controller = chosen_controller
        self._push_goal()

    def switch_observer_to(self, chosen_observer: ObserverType) -> None:
        """The new observer starts from the old estimate, with its initial uncertainty."""
        self.observers[chosen_observer].reset_to(self.observer.states.copy())
        self.active_observer = chosen_observer

    def reset(self, states: np.ndarray) -> None:
        """Start over from this state, as if just switched on."""
        self.controller.reset()
        self.observer.reset_to(states.copy())
        self.first_update = True
        self.position[:] = 0.0

    # ============================== Running ==============================
    def update(self, measurement: np.ndarray, applied_torque: np.ndarray) -> np.ndarray:
        """Estimate the state from the latest measurement and return the commanded torque."""
        if not self.first_update:  # nothing to predict at t = 0
            self.observer.predict(applied_torque)
        self.first_update = False
        self.observer.update(measurement, applied_torque)
        estimate = self.observer.states
        self.position += (
            CONFIG.mpc.T
            * estimate[1]
            * np.array([np.cos(estimate[2]), np.sin(estimate[2])])
        )
        return self.controller.compute(estimate)

    def set_goal(self, x: float, y: float) -> None:
        self.goal[:] = (x, y)
        self._push_goal()

    def _push_goal(self) -> None:
        controller = self.controllers[self.active_controller]
        if hasattr(controller, "set_target"):
            controller.set_target(*self.goal)

    # ============================== Utiltiy ==============================
    def get_names(self) -> list[str]:
        names: list[str] = []
        for controller in self.controllers:
            names.append(controller.name)
        return names
