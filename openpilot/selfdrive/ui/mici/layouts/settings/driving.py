from openpilot.cereal import log
from openpilot.common.params import UnknownKeyName

from openpilot.system.ui.widgets.scroller import NavScroller
from openpilot.selfdrive.ui.mici.widgets.button import BigParamControl, BigMultiParamToggle
from openpilot.system.ui.lib.application import gui_app
from openpilot.selfdrive.ui.layouts.settings.common import restart_needed_callback
from openpilot.selfdrive.ui.ui_state import ui_state
from openpilot.selfdrive.ui.mici.layouts.settings.initial_cruise_speed import InitialCruiseSpeedButton

PERSONALITY_TO_INT = log.LongitudinalPersonality.schema.enumerants


class DrivingLayoutMici(NavScroller):
  def __init__(self):
    super().__init__()

    self._personality_toggle = BigMultiParamToggle("driving personality", "LongitudinalPersonality", ["aggressive", "standard", "relaxed"],
                                                   description="Standard is recommended.\n" +
                                                               "Aggressive follows closer, with firmer gas and braking.\n" +
                                                               "Relaxed follows at the same distance as Standard, with gentler acceleration.\n" +
                                                               "Use the steering wheel distance button on supported cars.")
    self._initial_cruise_speed = InitialCruiseSpeedButton()
    self._initial_cruise_speed.set_visible(lambda: ui_state.CP is not None and ui_state.has_longitudinal_control and not ui_state.CP.pcmCruise)
    ldw_toggle = BigParamControl("lane departure warnings", "IsLdwEnabled",
                                 description="Warn when you drift across a detected lane line.\n" +
                                             "Only above 31 mph (50 km/h), with no turn signal.")
    lateral_buffer_toggle = BigParamControl("adjacent-vehicle buffer", "HelioraLateralBuffer",
                                            description="Gently shift away (up to 0.25 m) from a vehicle in your blind spot.\n" +
                                                        "Active above 40 km/h when the opposite lane line has safe clearance.")
    keep_right_toggle = BigParamControl("keep right without lines", "HelioraKeepRight",
                                        description="On roads without lane markings, move over to the right-hand side.\n" +
                                                    "Up to 60 km/h, with room for the road edge and parked cars.")
    long_safety_toggle = BigParamControl("longitudinal safety", "HelioraLongitudinalSafety",
                                         description="Brake earlier for cut-ins, crossing pedestrians, and stationary leads.\n" +
                                                     "Uses the full Tesla allowed decel range in emergencies.")
    detector_toggle = BigParamControl("road object detector", "HelioraObjectDetector",
                                      description="Detect pedestrians, cyclists, vehicles, animals, debris and cones on the road and wide cameras.\n" +
                                                  "Falls back to stock lead vehicles if the detector is unavailable.")
    stop_signs_toggle = BigParamControl("stop at stop signs", "HelioraStopSigns",
                                        description="Stop at stop signs the road camera sees, until you tap the accelerator.\n" +
                                                    "Slows for give way signs, and stops for a school bus with its stop sign out.\n" +
                                                    "Works only when openpilot controls the speed.")
    fsd_toggle = BigParamControl("FSD parity overlays", "HelioraFSD",
                                 description="The indicator alone starts a lane change, or a turn below 32 km/h.\n" +
                                             "Stopping for lights, speed limits and other speed changes also need alpha longitudinal, " +
                                             "in the developer settings. Supervision is required.")
    always_on_dm_toggle = BigParamControl("always-on driver monitor", "AlwaysOnDM", description="Monitor the driver even when openpilot is not engaged.")
    enable_openpilot = BigParamControl("enable openpilot", "OpenpilotEnabledToggle", toggle_callback=restart_needed_callback,
                                       description="Enable to use openpilot driver assistance.\n" +
                                                   "Disable to use your car's stock driver assistance.")

    self._scroller.add_widgets([
      self._personality_toggle,
      self._initial_cruise_speed,
      always_on_dm_toggle,
      ldw_toggle,
      lateral_buffer_toggle,
      keep_right_toggle,
      long_safety_toggle,
      detector_toggle,
      stop_signs_toggle,
      fsd_toggle,
      enable_openpilot,
    ])

    # Toggle lists
    self._refresh_toggles = (
      ("IsLdwEnabled", ldw_toggle),
      ("HelioraLateralBuffer", lateral_buffer_toggle),
      ("HelioraKeepRight", keep_right_toggle),
      ("HelioraLongitudinalSafety", long_safety_toggle),
      ("HelioraObjectDetector", detector_toggle),
      ("HelioraStopSigns", stop_signs_toggle),
      ("HelioraFSD", fsd_toggle),
      ("AlwaysOnDM", always_on_dm_toggle),
      ("OpenpilotEnabledToggle", enable_openpilot),
    )

    # Only with a params library that knows this option. Older prebuilt libraries leave it off.
    try:
      ui_state.params.get_bool("HelioraEarlyRoadworks")
    except UnknownKeyName:
      pass
    else:
      roadworks_toggle = BigParamControl("slow early for roadworks", "HelioraEarlyRoadworks",
                                         description="Slow down earlier and gently for confirmed cones, barrels, tapers and debris.\n" +
                                                     "Requires the road object detector. The accelerator always overrides.")
      self._scroller.add_widgets([roadworks_toggle])
      self._refresh_toggles += (("HelioraEarlyRoadworks", roadworks_toggle),)

    enable_openpilot.set_enabled(lambda: not ui_state.engaged)
    always_on_dm_toggle.set_enabled(not ui_state.params.get_bool("AlwaysOnDMLock"))

    if ui_state.params.get_bool("ShowDebugInfo"):
      gui_app.set_show_touches(True)
      gui_app.set_show_fps(True)

    ui_state.add_engaged_transition_callback(self._update_toggles)

  def _update_state(self):
    super()._update_state()

    if ui_state.sm.updated["selfdriveState"]:
      personality = PERSONALITY_TO_INT[ui_state.sm["selfdriveState"].personality]
      if personality != ui_state.personality and ui_state.started:
        self._personality_toggle.set_value(self._personality_toggle._options[personality])
      ui_state.personality = personality

  def show_event(self):
    super().show_event()
    self._update_toggles()

  def _update_toggles(self):
    ui_state.update_params()
    self._initial_cruise_speed.refresh()

    if ui_state.CP is not None:
      self._personality_toggle.set_visible(ui_state.has_longitudinal_control)

    # Refresh toggles from params to mirror external changes
    for key, item in self._refresh_toggles:
      item.set_checked(ui_state.params.get_bool(key))
