"""Repair the solar panels, deploy them and allow the energy gauge to fill."""
import cv2
import numpy as np
from gga.protocol import Action
from v39b_focus import Agent as FlightBase


class Agent(FlightBase):
    def reset_game(self, info):
        super().reset_game(info)
        self.cockpit_button = 0
        self.cockpit_next = 0.

    def step(self, obs, tools):
        info = obs.info or {}
        if "quasi-3d space lane" not in info.get("description", "").lower():
            return super().step(obs, tools)
        now = obs.elapsed_s
        if now <= self.last_elapsed or not hasattr(self, "cockpit_button"):
            self.reset_game(info)
        self.last_elapsed = now
        # Coordinates are from a 1600x1000 saved screenshot. The round
        # overhead energy switch sits immediately below the ENERGY caption.
        buttons = [(800, 250, "splash", 3.), (832, 872, "repair_solar", 13.),
                   (832, 872, "stop_repair", 1.), (710, 40, "deploy_solar", 0.)]
        if self.cockpit_button >= len(buttons) or now < self.cockpit_next:
            return Action("skip")
        image = cv2.imdecode(np.frombuffer(obs.image, np.uint8), cv2.IMREAD_REDUCED_COLOR_4)
        if image is None:
            return Action("skip")
        height, width = image.shape[:2]
        x, y, label, delay = buttons[self.cockpit_button]
        self.cockpit_button += 1
        self.cockpit_next = now + delay
        # The control panels keep their CSS-pixel dimensions as the screen changes.
        target_x = 2 * width + x - 800
        target_y = 4 * height + y - 1000 if y == 872 else (height if label == "splash" else y)
        return Action("click", {"x": target_x, "y": target_y},
                      {"event": label})
