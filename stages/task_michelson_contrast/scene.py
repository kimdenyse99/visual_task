"""Gabor detection task with hit / miss / correct-rejection scoring.

1. Fixation: gaze must stay in the fixation window for fixation_dwell_ms
   within fixation_timeout_ms, otherwise the trial is aborted (no_fixation:
   no reward, not a timeout) and the next trial starts.
2. Delay (fixation_delay_*): losing fixation here aborts the trial
   (broke_fixation). The fixation point stays visible from here on.
3. Response window (stimulus_duration_ms, from the onset): a Gabor at one
   of the stimulus_locations (up to four: the corners of a rectangle
   centred on the fixation point), or nothing at 0% contrast (the window
   still runs).
   * Contrast > 0: the first entry into a location's window decides - the
     Gabor's location is a hit (full reward + GIF there), any other
     location is wrong (no reward). With no entry, fixation held for the whole window
     is a miss (small reward), anything else a timeout.
   * 0%: fixation held for the whole window is a correct rejection (full
     reward + GIF at the fixation point); entering any location's window
     is a false alarm;
     anything else a timeout.
   "Held" means gaze stayed in the fixation window throughout; losing the
   eye signal counts as leaving it (dwell_grace_ms tolerates short exits
   when dwell_grace_enabled).
4. Feedback: after a hit or correct rejection the GIF shows for
   feedback_gif_duration_ms.
5. Inter-trial: inter_trial_duration_ms of blank screen.
"""

import math
from collections.abc import Callable
from pathlib import Path
from random import choice, choices, uniform
from shutil import copy2
from time import monotonic, time, time_ns
from typing import TYPE_CHECKING, ClassVar, Literal, Protocol

import pygame
from loguru import logger
from mxbiflow import get_mxbiflow
from mxbiflow.assets import (
    Corner,
    CornerButton,
    ResultWidget,
    create_background,
)
from mxbiflow.core import ConfigStore
from mxbiflow.core.context import GazeEventKind
from mxbiflow.infra import DataLogger
from mxbiflow.scene import Scene
from pygame import (
    FINGERDOWN,
    MOUSEBUTTONDOWN,
    MOUSEBUTTONUP,
    MOUSEMOTION,
    QUIT,
    SRCALPHA,
    Event,
    Surface,
    event,
)
from pygame.draw import circle as draw_circle
from pygame.draw import line as draw_line
from pygame.sprite import Group, Sprite
from pydantic import JsonValue
from rich.pretty import pprint

from animated_gif_sprite import AnimatedGifSprite, load_gif_frames
from assets import GIF_STIMULUS_DIR
from dwell import DwellTracker
from gabor_sprite import GaborSprite
from gaze_input import GAZE_TOUCH_ID, GazeDwellDriver, GazeSample
from models import TouchEvent
from stimulus_events import StimulusEvents
from trial_events import write_target_shown_event

from .models import (
    LEVEL_TABLE,
    PATH,
    RESPONSE_RESULTS,
    RewardKind,
    Config,
    Response,
    Result,
    ResultEnum,
    Screen,
    StimulusSide,
    StoredConfigs,
    TrialResults,
)

if TYPE_CHECKING:
    from mxbiflow.core import MXBIFlow
    from mxbiflow.driver.eyetracker.eyetracker import EyeSample
    from mxbiflow.models import Animal
    from pygame.surface import Surface as SurfaceType

type Phase = Literal["blank", "fixation", "delay", "stimulus", "reward"]
type Window = Literal["fixation", "lower_left", "lower_right", "upper_left", "upper_right"]


class _CancellableTask(Protocol):
    """What FrameTimer.after() returns (its own type is private)."""

    def cancel(self) -> None: ...


class FixationPoint(Sprite):
    """A green circle with a small black circle in its center."""

    def __init__(
        self,
        center: tuple[int, int],
        radius: int,
        inner_radius_ratio: float,
    ) -> None:
        super().__init__()

        diameter = radius * 2
        self.image = pygame.Surface((diameter, diameter), pygame.SRCALPHA)
        outer_center = (radius, radius)
        pygame.draw.circle(self.image, (0, 200, 0), outer_center, radius)
        inner_radius = max(1, round(radius * inner_radius_ratio))
        pygame.draw.circle(self.image, (0, 0, 0), outer_center, inner_radius)

        self.rect = self.image.get_rect(center=center)


# Touch/gaze hand-off between consecutive trials of this stage - same rules
# as visual_3pt_calibration_v2: only stashed when a trial ends normally.
_pending_touch_positions: dict[int, tuple[int, int]] | None = None

# Area layouts already warned about, so the warning shows once per run.
_overlap_warnings_shown: set[str] = set()


class TaskMichelsonContrast(Scene):
    level_table: ClassVar[dict[str, list[int]]] = LEVEL_TABLE
    _trials_context_key: ClassVar[str] = "task_michelson_contrast.trials"
    _trace_color: ClassVar[tuple[int, int, int]] = (220, 0, 0)
    _tolerance_area_color: ClassVar[tuple[int, int, int]] = (0, 200, 0)
    _tolerance_area_width_px: ClassVar[int] = 2

    # region initialization
    def __init__(self) -> None:
        super().__init__()

        self._running = False
        self._phase: Phase = "blank"

        self._mxbiflow = get_mxbiflow()
        self._stimulus_events = StimulusEvents(self._mxbiflow)
        self._rewarder = self._mxbiflow.mxbi.rewarder
        self._timer = self._mxbiflow.timer
        self._phase_task: _CancellableTask | None = None
        self._fixation_shown_at_ms = 0.0
        self._stimulus_onset_ms = 0.0
        self._stimulus_onset_ns: int | None = None
        self._gaze_sample: EyeSample | None = None
        self._gaze_lost: bool | None = None
        self._inside_fixation = False
        self._inside_side_windows: dict[int, set[StimulusSide]] = {}
        self._outside_fixation_since_ms: float | None = None
        # Whether gaze has left the fixation window during the response
        # window (decides miss / correct rejection vs timeout).
        self._left_fixation_in_window = False

        self._animal = self._mxbiflow.session.require_current_animal()
        self._config = self._init_config(self._animal, self._mxbiflow)
        self._data_logger = self._init_data_logger(self._mxbiflow, self._animal)
        self._control_buttons = self._init_control_buttons()

        self._warn_if_areas_overlap(self._config)
        self._init_visual_stimulus(self._config)

        self._trackers: dict[int, DwellTracker] = {}
        self._trajectories: dict[int, list[tuple[int, int, float]]] = {}
        self._claim_pending_touches()

        self._trace_points: list[tuple[int, int, float]] = []

        def _get_gaze_sample() -> GazeSample | None:
            return self._gaze_sample

        self._gaze_driver = GazeDwellDriver(
            _get_gaze_sample,
            self,
            # The scene handles missing gaze without abandoning the trial.
            lost_grace_ms=math.inf,
            already_down=GAZE_TOUCH_ID in self._trackers,
        )

        self._mxbiflow.session.add_trial()
        self._result = self._init_result(self._animal)
        self._result_widget = self._init_result_widget()

        self._print_trial_config()

    # region config

    def _init_config(self, animal: Animal, mxbiflow: MXBIFlow) -> Config:
        snapshot_path = self._config_snapshot_path(mxbiflow, animal)
        if not snapshot_path.exists():
            snapshot_path.parent.mkdir(parents=True, exist_ok=True)
            copy2(PATH, snapshot_path)

        stored_configs = ConfigStore(
            snapshot_path,
            StoredConfigs,
            create_default=False,
        ).value
        stored_config = stored_configs.root.get(animal.name) or stored_configs.root.get(
            "default"
        )

        if stored_config is None:
            raise ValueError(f"No config found for animal {animal.name}")

        level = animal.current_stage.level
        if level not in stored_config.levels:
            raise ValueError(
                f"No config found for animal {animal.name} at level {level}"
            )

        screen_size = mxbiflow.mxbi.screen_size

        return Config(
            animal=animal.name,
            level=level,
            screen_size=Screen(screen_size.width, screen_size.height),
            stored=stored_config,
        )

    def _claim_pending_touches(self) -> None:
        global _pending_touch_positions

        positions = _pending_touch_positions
        _pending_touch_positions = None

        if not positions:
            return

        # Gaze can vanish between trials, so only reinstate it if a fresh
        # sample exists right now (see visual_3pt_calibration).
        current_gaze_sample = self._mxbiflow.eye_sample
        for touch_id, pos in positions.items():
            if touch_id == GAZE_TOUCH_ID and current_gaze_sample is None:
                continue
            tracker = DwellTracker(touch_id=touch_id)
            tracker.last_pos = pos
            self._trackers[touch_id] = tracker
            self._trajectories[touch_id] = []

    def _config_snapshot_path(self, mxbiflow: MXBIFlow, animal: Animal) -> Path:
        return (
            mxbiflow.session.absolute_animal_data_path(animal.name)
            / self.name()
            / "config.json"
        )

    # endregion config

    # region data

    def _init_result(self, animal: Animal) -> Result:
        now = time()
        return Result(
            animal=animal.base_info,
            result=ResultEnum.PENDING,
            trial_start_time=now,
            trial_end_time=now,
            stimulus_side=self._stimulus_side,
            stimulus_center=self._positions[self._stimulus_side],
            contrast_percent=self._contrast_percent,
            orientation_deg=self._orientation_deg,
            phase_deg=self._phase_deg,
            spatial_frequency_cpcm=self._config.stored.spatial_frequency_cpcm,
        )

    def _init_data_logger(self, mxbiflow: MXBIFlow, animal: Animal) -> DataLogger:
        return DataLogger(
            session=mxbiflow.session,
            animal=animal.name,
            stage=self.name(),
        )

    def _load_trials(self) -> TrialResults:
        trials = self._animal.current_stage.get_context(
            self._trials_context_key,
            TrialResults,
        )
        return trials if trials is not None else TrialResults(root={})

    def _save_trials(self, trials: TrialResults) -> None:
        self._mxbiflow.session.set_stage_context(
            self._trials_context_key,
            trials,
            animal=self._animal.name,
            stage=self._animal.current_stage.stage_name,
        )

    # endregion data

    # region views

    def _init_result_widget(self) -> ResultWidget:
        return ResultWidget(
            self._result_summary(),
            border_width=self._config.stored.border_width,
            color=(0, 0, 0),
        )

    def _init_control_buttons(self) -> Group[CornerButton]:
        border_width = self._config.stored.border_width
        button_size = border_width // 2
        return Group(
            CornerButton(
                Corner.TOP_RIGHT,
                button_size,
                border_width,
                self._give_manual_reward,
                color=(0, 160, 0),
            ),
            CornerButton(
                Corner.BOTTOM_RIGHT,
                button_size,
                border_width,
                self._request_game_quit,
                color=(200, 0, 0),
            ),
        )

    # endregion views

    # region stimulus

    @staticmethod
    def _stimulus_positions(config: Config) -> dict[str, tuple[int, int]]:
        """Fixation ("center") and the four Gabor locations, in pygame
        pixels: the corners of a rectangle centred on the fixation point.
        The lower two are visual_3pt_calibration_v2's left/right positions;
        the upper two mirror them above the fixation point (larger pygame
        x is higher on the rotated screen)."""
        screen_size = config.screen_size
        center = (int(screen_size.width * 2.8 // 4), screen_size.height // 2)
        offset_x_px = round(config.cm_to_px(config.stored.position_distance_x_cm))
        offset_y_px = round(config.cm_to_px(config.stored.position_distance_y_cm))
        return {
            "center": center,
            "lower_left": (center[0] - offset_x_px, center[1] - offset_y_px),
            "lower_right": (center[0] - offset_x_px, center[1] + offset_y_px),
            "upper_left": (center[0] + offset_x_px, center[1] - offset_y_px),
            "upper_right": (center[0] + offset_x_px, center[1] + offset_y_px),
        }

    @staticmethod
    def _pick_contrast_percent(config: Config) -> float:
        options = config.level_config.contrasts
        return choices(options, weights=[option.weight for option in options])[0].contrast_percent

    def _init_visual_stimulus(self, config: Config) -> None:
        stored = config.stored
        self._background = create_background(
            (config.screen_size.width, config.screen_size.height),
            border_width=stored.border_width,
            background_color=stored.background_color,
        )

        self._sprites: Group[Sprite] = Group()
        self._positions = self._stimulus_positions(config)

        self._fixation_point = FixationPoint(
            self._positions["center"],
            round(config.fixation_point_radius_px),
            stored.fixation_point_inner_radius_ratio,
        )

        self._stimulus_side: StimulusSide = choice(stored.stimulus_locations)
        self._contrast_percent = self._pick_contrast_percent(config)
        self._orientation_deg = round(
            uniform(stored.gabor_orientation_min_deg, stored.gabor_orientation_max_deg),
            2,
        )
        self._phase_deg = round(
            uniform(stored.gabor_phase_min_deg, stored.gabor_phase_max_deg), 2
        )
        size_px = max(1, round(config.target_size_px))
        self._gabor = GaborSprite(
            self._positions[self._stimulus_side],
            size_px,
            cycles_per_px=stored.spatial_frequency_cpcm / stored.pixels_per_cm,
            contrast=self._contrast_percent / 100,
            background=stored.background_color,
            orientation_deg=self._orientation_deg,
            phase_deg=self._phase_deg,
        )

        # Decode every reward GIF now - only the first trial of a run pays
        # for it - so neither showing the GIF nor setting up the next trial
        # stalls (load_gif_frames caches them for the rest of the run).
        for name in stored.reward_gifs:
            load_gif_frames(GIF_STIMULUS_DIR / name, size_px)
        self._reward_asset_name = choice(stored.reward_gifs)
        # A hit shows the GIF where the Gabor was; a correct rejection
        # (0%) shows it at the fixation point.
        reward_center = (
            self._positions["center"]
            if self._contrast_percent == 0
            else self._positions[self._stimulus_side]
        )
        self._reward_gif = AnimatedGifSprite(
            GIF_STIMULUS_DIR / self._reward_asset_name, size_px, reward_center
        )

    @classmethod
    def _warn_if_areas_overlap(cls, config: Config) -> None:
        """Log a warning (once per layout per run) when tolerance windows
        overlap: the fixation window with a location's window (gaze held in
        the overlap scores for that location as soon as the onset), or two
        locations' windows with each other (one gaze sample enters both)."""
        positions = cls._stimulus_positions(config)
        locations = config.stored.stimulus_locations
        radius = {"center": config.fixation_tolerance_distance_px} | {
            loc: config.stimulus_tolerance_distance_px for loc in locations
        }
        names = ["center", *locations]
        overlaps: list[str] = []
        for i, a in enumerate(names):
            for b in names[i + 1 :]:
                overlap = radius[a] + radius[b] - math.dist(positions[a], positions[b])
                if overlap > 0:
                    overlaps.append(f"{a}/{b} by {overlap:.0f} px")
        key = ", ".join(overlaps)
        if not overlaps or key in _overlap_warnings_shown:
            return
        _overlap_warnings_shown.add(key)
        logger.warning(
            "Tolerance windows overlap ({}): gaze in an overlap counts for "
            "both windows. Reduce fixation_tolerance_cm / stimulus_tolerance_cm "
            "or move the positions apart (position_distance_x_cm / _y_cm).",
            key,
        )

    # endregion stimulus

    # region console

    def _print_trial_config(self) -> None:
        print()
        print("=" * 60)
        print(
            f"Beginning level {self._animal.current_stage.level}, "
            f"trial {self._animal.trial_id}, "
            f"for monkey {self._animal.name}, "
            f"in the {self.name()} stage: {self._contrast_percent}% contrast "
            f"on the {self._stimulus_side}, {self._orientation_deg} deg"
        )
        print("=" * 60)
        pprint(self._config)
        print("=" * 60)

    # endregion console

    # endregion initialization

    # region public api
    def start(self) -> None:
        self._result_widget.set_text(self._result_summary())
        self._running = True
        self._on_trial_start()

    def quit(self) -> None:
        self._stimulus_events.clear()
        ended_normally = self._result.result != ResultEnum.PENDING

        self._cancel_unfinished_trial()
        self._result.trial_end_time = time()

        is_level_up = self._settlement()
        self._print_result(is_level_up)

        self._data_logger.save(self._result.model_dump())
        self._timer.cancel_all()

        if ended_normally:
            self._stash_pending_touches()
        else:
            self._clear_pending_touches()

        self._gaze_driver.discard()

        self._running = False

    def _stash_pending_touches(self) -> None:
        global _pending_touch_positions
        positions = {
            touch_id: tracker.last_pos
            for touch_id, tracker in self._trackers.items()
            if tracker.last_pos is not None
        }
        _pending_touch_positions = positions or None

    def _clear_pending_touches(self) -> None:
        global _pending_touch_positions
        _pending_touch_positions = None

    def handle_event(self, event: Event) -> None:
        if event.type == MOUSEBUTTONDOWN and event.button == 1:
            if any(button.handle_event(event) for button in self._control_buttons):
                return
            self._on_press(-1, event.pos)

        elif event.type == MOUSEBUTTONUP and event.button == 1:
            self._on_release(-1, event.pos)

        elif event.type == MOUSEMOTION and -1 in self._trackers:
            self._on_motion(-1, event.pos)

        elif event.type == FINGERDOWN:
            # Gaze is the response channel; a touchscreen touch abandons
            # the trial (mouse input stays available for testing).
            self._on_touch_penalized()

    def update(self, dt_s: float) -> None:
        self._control_buttons.update(dt_s)
        self._poll_gaze()
        self._gaze_driver.update()
        self._check_all_trackers()
        if self._phase == "delay":
            self._check_fixation_held()
        elif self._phase == "stimulus":
            self._track_fixation_in_window()
        elif self._phase == "reward":
            self._reward_gif.update(dt_s)
        self._prune_trace()

    def _poll_gaze(self) -> None:
        self._gaze_sample = self._mxbiflow.eye_sample
        gaze_lost = self._gaze_sample is None
        if self._phase in ("fixation", "delay", "stimulus") and gaze_lost != self._gaze_lost:
            if gaze_lost:
                self._log_gaze_event("gaze_lost")
            elif self._gaze_lost:
                self._log_gaze_event("gaze_recovered")
        self._gaze_lost = gaze_lost

    def draw(self, screen: SurfaceType) -> None:
        screen.blit(self._background, (0, 0))

        self._sprites.draw(screen)
        if self._phase == "reward":
            self._stimulus_events.present(
                self._sprites,
                self._fixation_point,
                self._reward_gif,
                self._reward_asset_name,
                fixation_metadata=self._fixation_event_metadata(),
            )
        else:
            self._stimulus_events.present(
                self._sprites,
                self._fixation_point,
                self._gabor,
                target_type="gabor",
                target_metadata={
                    "contrast_percent": self._contrast_percent,
                    "orientation_deg": self._orientation_deg,
                    "phase_deg": self._phase_deg,
                    "spatial_frequency_cpcm": self._config.stored.spatial_frequency_cpcm,
                    "side": self._stimulus_side,
                    # Every location's window: any of them can be entered
                    # while the Gabor is shown.
                    "tolerance_area": [
                        {
                            "radius": self._area_radius_px(side),
                            "unit": "px",
                            "position": list(self._positions[side]),
                        }
                        for side in self._config.stored.stimulus_locations
                    ],
                },
                fixation_metadata=self._fixation_event_metadata(),
            )
        if self._config.stored.show_tolerance_areas:
            self._draw_tolerance_areas(screen)
        if self._config.stored.show_gaze_trace:
            self._draw_trace(screen)
        self._result_widget.draw(screen)
        for button in self._control_buttons:
            button.layout(screen)
        self._control_buttons.draw(screen)

    # endregion public api

    # region life cycle
    def _start_phase_timer(self, delay_ms: int, callback: Callable[[], None]) -> None:
        self._cancel_phase_timer()
        self._phase_task = self._timer.after(delay_ms, callback)

    def _cancel_phase_timer(self) -> None:
        if self._phase_task is not None:
            self._phase_task.cancel()
            self._phase_task = None

    def _on_trial_start(self) -> None:
        self._result.trial_start_time = time()
        self._phase = "fixation"
        self._sprites.add(self._fixation_point)
        self._fixation_shown_at_ms = monotonic() * 1000
        self._reset_trackers()
        self._start_phase_timer(
            self._config.stored.fixation_timeout_ms, self._on_fixation_timeout
        )

    def _on_fixation_timeout(self) -> None:
        self._phase_task = None
        if self._phase == "fixation":
            self._finish("no_fixation")

    def _on_fixation_acquired(self) -> None:
        self._result.fixation_latency_ms = max(
            0.0, monotonic() * 1000 - self._fixation_shown_at_ms
        )
        self._phase = "delay"
        if not self._config.stored.keep_fixation_point_after_fixation:
            self._sprites.remove(self._fixation_point)
        stored = self._config.stored
        delay_ms = round(uniform(stored.fixation_delay_min_ms, stored.fixation_delay_max_ms))
        self._result.fixation_delay_ms = delay_ms
        if delay_ms:
            self._start_phase_timer(delay_ms, self._start_stimulus_phase)
        else:
            self._start_stimulus_phase()

    def _is_gaze_lost(self) -> bool:
        return bool(self._gaze_lost and GAZE_TOUCH_ID in self._trackers)

    def _check_fixation_held(self) -> None:
        if self._is_gaze_lost():
            return
        if any(tracker.last_pos is not None and self._is_in_area(tracker.last_pos, "center")
               for tracker in self._trackers.values()):
            self._outside_fixation_since_ms = None
            return
        now_ms = monotonic() * 1000
        if self._outside_fixation_since_ms is None:
            self._outside_fixation_since_ms = now_ms
        if now_ms - self._outside_fixation_since_ms >= self._config.dwell_grace_ms:
            self._finish("broke_fixation")

    def _start_stimulus_phase(self) -> None:
        if self._phase != "delay":
            return
        if self._is_gaze_lost():
            self._result.ended_by_blink = True
            self._finish("broke_fixation")
            return
        self._check_fixation_held()
        if self._phase != "delay":
            return
        self._cancel_phase_timer()
        self._phase = "stimulus"
        # At 0% nothing is drawn; the response window still starts at the
        # next display flip, as it would for a visible Gabor.
        if self._contrast_percent > 0:
            self._sprites.add(self._gabor)
        self._mxbiflow.after_next_display_flip(self._on_stimulus_presented)

    def _on_stimulus_presented(self, timestamp_ns: int, monotonic_ns: int) -> None:
        if not self._running or self._phase != "stimulus":
            return
        self._stimulus_onset_ns = timestamp_ns
        self._stimulus_onset_ms = monotonic_ns / 1_000_000
        # A window already occupied at onset is eligible for an immediate response.
        self._inside_side_windows.clear()
        self._left_fixation_in_window = False
        self._outside_fixation_since_ms = None
        self._start_phase_timer(
            self._config.stored.stimulus_duration_ms, self._on_stimulus_ended
        )
        self._track_fixation_in_window()
        self._poll_gaze()
        sample = self._gaze_sample
        if sample is not None:
            self._check_response(GAZE_TOUCH_ID, (round(sample.x), round(sample.y)))
        for touch_id, tracker in self._trackers.items():
            if self._phase == "stimulus" and touch_id != GAZE_TOUCH_ID and tracker.last_pos is not None:
                self._check_response(touch_id, tracker.last_pos)
        if self._contrast_percent == 0 or self._phase != "stimulus":
            return
        assert self._gabor.rect is not None
        center = self._gabor.rect.center
        write_target_shown_event(
            self._mxbiflow,
            self._animal,
            self.name(),
            self._animal.trial_id,
            (round(center[0]), round(center[1])),
            timestamp_ns=timestamp_ns,
        )
    def _track_fixation_in_window(self) -> None:
        """During the response window: note whether gaze has left the
        fixation window (for longer than the dwell grace, if enabled). A
        lost eye signal counts as having left it."""
        if self._left_fixation_in_window:
            return
        inside = not self._is_gaze_lost() and any(
            tracker.last_pos is not None and self._is_in_area(tracker.last_pos, "center")
            for tracker in self._trackers.values()
        )
        if inside:
            self._outside_fixation_since_ms = None
            return
        now_ms = monotonic() * 1000
        if self._outside_fixation_since_ms is None:
            self._outside_fixation_since_ms = now_ms
        if now_ms - self._outside_fixation_since_ms >= self._config.dwell_grace_ms:
            self._left_fixation_in_window = True

    def _on_stimulus_ended(self) -> None:
        """The response window closed without a side entry."""
        if self._phase != "stimulus":
            return
        self._track_fixation_in_window()
        held = not self._left_fixation_in_window
        self._result.fixation_held = held
        if not held:
            self._finish("timeout")
        elif self._contrast_percent == 0:
            self._finish("correct_rejection")
        else:
            self._finish("miss")

    def _finish(self, response: Response) -> None:
        """End the trial with this outcome: store it, give the matching
        reward and feedback, then start the inter-trial period."""
        if self._result.result != ResultEnum.PENDING:
            return
        self._result.result = RESPONSE_RESULTS[response]
        self._result.response = response
        logger.info(
            "Trial {}: {}, {}% contrast on the {}, latency {} ms",
            self._animal.trial_id,
            response,
            self._contrast_percent,
            self._stimulus_side,
            self._result.response_latency_ms,
        )
        self._cancel_phase_timer()
        self._sprites.empty()

        if response in ("hit", "correct_rejection"):
            # The GIF replaces the Gabor (hit) or appears at the fixation
            # point (correct rejection) while the full reward runs; the
            # inter-trial period starts once the GIF is gone.
            self._phase = "reward"
            self._sprites.add(self._reward_gif)
            self._result.reward_asset = self._reward_asset_name
            self._give_reward("full")
            self._start_phase_timer(
                self._config.stored.feedback_gif_duration_ms, self._on_reward_finished
            )
            return
        if response == "miss":
            self._give_reward("small")
        self._start_inter_trial()

    def _on_reward_finished(self) -> None:
        self._phase_task = None
        self._sprites.empty()
        self._start_inter_trial()

    def _start_inter_trial(self) -> None:
        self._phase = "blank"
        self._start_phase_timer(self._config.stored.inter_trial_duration_ms, self.quit)

    def _settlement(self) -> bool:
        trials = self._load_trials()
        trials.root[self._result.animal.trial_id] = self._result
        self._save_trials(trials)

        level = self._result.animal.level
        level_correct = 0
        level_valid = 0
        for trial in trials.root.values():
            if trial.animal.level != level or not trial.counts_toward_rate:
                continue
            level_valid += 1
            if trial.result is ResultEnum.CORRECT:
                level_correct += 1

        # Correct rate over trials where a visible Gabor was shown: incorrect
        # and timeouts (early, late, missed) count against it. 0% contrast
        # trials and trials that ended before the Gabor appeared (no
        # fixation, broke fixation) are left out.
        level_correct_rate = level_correct / level_valid if level_valid else 0

        is_level_up = (
            self._result.result != ResultEnum.CANCELLED
            and self._animal.current_stage.level < self._config.total_levels
            and level_valid > self._config.stored.level_up_trial_count_threshold
            and level_correct_rate >= self._config.stored.level_up_threshold
        )
        if is_level_up:
            self._mxbiflow.session.level_up(
                animal=self._animal.name,
                stage=self._animal.current_stage.stage_name,
            )

        return is_level_up

    def _print_result(self, is_level_up: bool) -> None:
        trial_level = self._result.animal.level

        print()
        print("=" * 60)
        print(
            f"Trial result for level {trial_level}, "
            f"trial {self._animal.trial_id}, "
            f"for monkey {self._animal.name}, "
            f"in the {self.name()} stage"
        )
        print("=" * 60)
        if is_level_up:
            print(f"Settlement: level up from {trial_level} to {trial_level + 1}")
        else:
            print(f"Settlement: remain at level {trial_level}")
        pprint(self._result)
        print("=" * 60)

    # endregion life cycle

    # region views
    def _result_summary(self) -> str:
        level = self._result.animal.level
        level_hits = 0
        level_valid = 0
        responses: dict[str, int] = {}
        cancelled = 0
        reward = 0
        for trial in self._load_trials().root.values():
            reward += trial.trial_reward_count + trial.trial_manual_reward_count
            if trial.response is not None:
                responses[trial.response] = responses.get(trial.response, 0) + 1
            elif trial.result is ResultEnum.CANCELLED:
                cancelled += 1
            if trial.animal.level == level and trial.counts_toward_rate:
                level_valid += 1
                level_hits += trial.response == "hit"

        def n(*names: str) -> int:
            return sum(responses.get(name, 0) for name in names)

        hit_rate = level_hits / level_valid if level_valid else 0
        return (
            f"Level {level}/{self._config.total_levels} | "
            f"Animal {self._animal.name} | Trial {self._animal.trial_id} | "
            f"Hit rate {hit_rate:.1%} | "
            f"Hit {n('hit')} | Wrong {n('wrong')} | Miss {n('miss')} | "
            f"0%: CR {n('correct_rejection')} FA {n('false_alarm')} | "
            f"Timeout {n('timeout')} | "
            f"Aborted {n('no_fixation', 'broke_fixation')} | "
            f"Reward {reward} | "
            f"Cancelled {cancelled}"
        )

    def _fixation_event_metadata(self) -> dict[str, object]:
        """The fixation tolerance area, used in the fixation and delay
        phases, for the fixation point's MX Eye events."""
        return {
            "tolerance_area": {"radius": self._area_radius_px("center"), "unit": "px"}
        }

    def _draw_tolerance_areas(self, screen: SurfaceType) -> None:
        """Outline every tolerance area (fixation and each location) in
        every phase, so their sizes and any overlap are always visible."""
        for area in ("center", *self._config.stored.stimulus_locations):
            draw_circle(
                screen,
                self._tolerance_area_color,
                self._positions[area],
                round(self._area_radius_px(area)),
                self._tolerance_area_width_px,
            )

    # endregion views

    # region touch handling helpers
    def _reset_trackers(self) -> None:
        for tracker in self._trackers.values():
            tracker.reset()

    def _on_press(self, touch_id: int, pos: tuple[int, int]) -> None:
        now_ms = monotonic() * 1000
        self._trackers[touch_id] = DwellTracker(touch_id=touch_id)
        self._trajectories[touch_id] = [(pos[0], pos[1], now_ms)]
        self._evaluate_tracker(touch_id, pos)

    def _on_motion(self, touch_id: int, pos: tuple[int, int]) -> None:
        if touch_id not in self._trackers:
            return

        now_ms = monotonic() * 1000
        self._trajectories.setdefault(touch_id, []).append((pos[0], pos[1], now_ms))

        self._evaluate_tracker(touch_id, pos)

    def _on_release(self, touch_id: int, pos: tuple[int, int]) -> None:
        tracker = self._trackers.pop(touch_id, None)
        if tracker is None:
            return
        self._inside_side_windows.pop(touch_id, None)

        now_ms = monotonic() * 1000
        trajectory = self._trajectories.pop(touch_id, [])
        trajectory.append((pos[0], pos[1], now_ms))
        self._trace_points.extend(trajectory)

        self._result.touch_event.append(
            TouchEvent(x=pos[0], y=pos[1], timestamp=time())
        )

    def _check_all_trackers(self) -> None:
        """Re-evaluate every active input each frame, so a stationary
        gaze/mouse (which produces no motion events) still completes its
        dwell in real time."""
        for touch_id, tracker in list(self._trackers.items()):
            if tracker.last_pos is not None:
                self._evaluate_tracker(touch_id, tracker.last_pos)

    def _area_radius_px(self, area: str) -> float:
        if area == "center":
            return self._config.fixation_tolerance_distance_px
        return self._config.stimulus_tolerance_distance_px

    def _is_in_area(self, pos: tuple[int, int], area: str) -> bool:
        return math.dist(pos, self._positions[area]) <= self._area_radius_px(area)

    def _log_gaze_event(
        self,
        kind: GazeEventKind,
        *,
        window: Window | None = None,
        reason: str | None = None,
    ) -> None:
        metadata: dict[str, JsonValue] = {"phase": self._phase}
        if window is not None:
            metadata["window"] = window
        if reason is not None:
            metadata["reason"] = reason
        sample = self._gaze_sample
        position = None
        if sample is not None:
            metadata["acquisition_ns"] = sample.timestamp_ns
            position = (round(sample.x), round(sample.y))
        self._mxbiflow.gaze_event(kind, time_ns(), position=position, metadata=metadata)

    def _side_windows(self, pos: tuple[int, int]) -> set[StimulusSide]:
        return {
            side
            for side in self._config.stored.stimulus_locations
            if self._is_in_area(pos, side)
        }

    def _log_fixation_window(self, is_inside: bool) -> None:
        if is_inside != self._inside_fixation:
            self._inside_fixation = is_inside
            kind = "window_entered" if is_inside else "window_exited"
            self._log_gaze_event(kind, window="fixation")

    def _check_response(self, touch_id: int, pos: tuple[int, int]) -> None:
        if self._stimulus_onset_ns is None:
            return
        if touch_id == GAZE_TOUCH_ID:
            sample = self._gaze_sample
            if sample is None:
                return
            latency_ms = max(0.0, (sample.timestamp_ns - self._stimulus_onset_ns) / 1_000_000)
        else:
            latency_ms = max(0.0, monotonic() * 1000 - self._stimulus_onset_ms)
        stored = self._config.stored
        if latency_ms > stored.stimulus_duration_ms:
            self._on_stimulus_ended()
            return

        before = self._inside_side_windows.get(touch_id, set())
        inside = self._side_windows(pos)
        self._inside_side_windows[touch_id] = inside
        entered = inside - before
        if touch_id == GAZE_TOUCH_ID:
            self._log_fixation_window(self._is_in_area(pos, "center"))
            for side in sorted(before - inside):
                self._log_gaze_event("window_exited", window=side)
            for side in sorted(entered):
                self._log_gaze_event("window_entered", window=side)
        if not entered:
            return

        # The first entry into either side window decides the trial.
        self._result.response_latency_ms = latency_ms
        if self._contrast_percent == 0:
            self._finish("false_alarm")
        elif self._stimulus_side in entered:
            self._finish("hit")
        else:
            self._finish("wrong")

    def _evaluate_tracker(self, touch_id: int, pos: tuple[int, int]) -> None:
        tracker = self._trackers.get(touch_id)
        if tracker is None:
            return
        is_gaze = touch_id == GAZE_TOUCH_ID
        if is_gaze and self._gaze_lost:
            if self._phase == "fixation" and tracker.inside_since_ms is not None:
                tracker.reset()
                self._log_gaze_event("fixation_dwell_reset", window="fixation", reason="gaze_lost")
            return
        tracker.last_pos = pos
        if self._phase == "stimulus":
            self._check_response(touch_id, pos)
            return
        if self._phase == "delay" and is_gaze:
            self._log_fixation_window(self._is_in_area(pos, "center"))
        if self._phase != "fixation" or tracker.fired:
            return

        is_inside = self._is_in_area(pos, "center")
        if is_gaze:
            self._log_fixation_window(is_inside)
        was_dwelling = tracker.inside_since_ms is not None
        fired_now = tracker.update(
            pos,
            is_inside,
            self._config.stored.fixation_dwell_ms,
            self._config.dwell_grace_ms,
        )
        if is_gaze and was_dwelling and tracker.inside_since_ms is None:
            self._log_gaze_event("fixation_dwell_reset", window="fixation", reason="window_exit")
        if fired_now:
            self._on_fixation_acquired()

    def _prune_trace(self) -> None:
        max_age_ms = self._config.stored.gaze_trace_duration_ms
        if max_age_ms <= 0:
            self._trace_points.clear()
            return
        now_ms = monotonic() * 1000
        self._trace_points = [
            point for point in self._trace_points if now_ms - point[2] <= max_age_ms
        ]

    def _draw_trace(self, screen: SurfaceType) -> None:
        max_age_ms = self._config.stored.gaze_trace_duration_ms

        point_groups: list[list[tuple[int, int, float]]] = []
        if max_age_ms > 0 and self._trace_points:
            point_groups.append(sorted(self._trace_points, key=lambda p: p[2]))
        for trajectory in self._trajectories.values():
            if trajectory:
                point_groups.append(trajectory)

        if not point_groups:
            return

        overlay = Surface(screen.get_size(), SRCALPHA)

        now_ms = monotonic() * 1000
        active_trajectory_ids = {id(t) for t in self._trajectories.values()}

        for points in point_groups:
            is_live = id(points) in active_trajectory_ids
            last_index = len(points) - 1

            for i, (x, y, fired_ms) in enumerate(points):
                if is_live and i == last_index:
                    alpha = 255
                else:
                    age_ms = now_ms - fired_ms
                    alpha = max(0, 255 - int(255 * age_ms / max_age_ms))
                if alpha <= 0:
                    continue
                draw_circle(overlay, (*self._trace_color, alpha), (x, y), 4)

            for i in range(1, len(points)):
                x0, y0, t0 = points[i - 1]
                x1, y1, t1 = points[i]
                if abs(t1 - t0) > 150:
                    continue
                if is_live and i == last_index:
                    alpha = 255
                else:
                    age_ms = now_ms - t1
                    alpha = max(0, 255 - int(255 * age_ms / max_age_ms))
                if alpha <= 0:
                    continue
                draw_line(overlay, (*self._trace_color, alpha), (x0, y0), (x1, y1), 3)

        screen.blit(overlay, (0, 0))

    # endregion touch handling helpers

    # region events handler

    def _cancel_unfinished_trial(self) -> None:
        if self._result.result != ResultEnum.PENDING:
            return

        self._result.result = ResultEnum.CANCELLED

    def _request_game_quit(self) -> None:
        event.post(Event(QUIT))

    def on_gaze_abandoned(self) -> None:
        """Required by GazeDwellDriver, but never called here: the driver
        is given an infinite lost-signal grace, and each phase handles a
        lost signal itself (see _on_gaze_signal_lost)."""

    def _on_touch_penalized(self) -> None:
        """A touchscreen touch abandons an unresolved trial with no
        reward (CANCELLED)."""
        if self._running and self._result.result == ResultEnum.PENDING:
            self.quit()

    # endregion events handler

    # region reward
    def _give_reward(self, kind: RewardKind) -> None:
        stored = self._config.stored
        duration_ms = (
            stored.reward_duration_ms if kind == "full" else stored.miss_reward_duration_ms
        )
        self._result.reward_kind = kind
        if duration_ms <= 0:
            return
        self._rewarder.give_reward(duration_ms)
        self._result.trial_reward_count += 1

    def _give_manual_reward(self) -> None:
        self._rewarder.give_reward(self._config.stored.reward_duration_ms)
        self._result.trial_manual_reward_count += 1

    # endregion reward

