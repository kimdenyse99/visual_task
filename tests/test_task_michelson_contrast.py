# pyright: reportPrivateUsage=false, reportUnknownLambdaType=false

import json
import math
import unittest
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Self
from unittest.mock import Mock, patch

import numpy as np
from mxbiflow.driver.eyetracker.eyetracker import EyeSample
from mxbiflow.models.animal import AnimalBaseInfo
from pydantic import ValidationError
from pygame import Surface
from pygame.sprite import Group

from animated_gif_sprite import AnimatedGifSprite, load_gif_frames
from assets import GIF_STIMULUS_DIR, MARMOSET_IMAGE_PATHS
from gabor_sprite import GaborSprite, gabor_pixels
from gaze_input import GazeDwellDriver
from stages.task_michelson_contrast import TaskMichelsonContrast
from stages.task_michelson_contrast.models import (
    STIMULUS_LOCATIONS,
    Config,
    ContrastOption,
    LevelConfig,
    Result,
    ResultEnum,
    Screen,
    StoredConfig,
    StoredConfigs,
    TrialResults,
)
from stimulus_events import StimulusEvents

CONFIG_PATH = Path("stages/task_michelson_contrast/config.json")
SCENE = "stages.task_michelson_contrast.scene"

# Writing the target-shown CSV needs a real session; tests that care about
# it patch it again to inspect the call.
_target_shown_patch = patch(f"{SCENE}.write_target_shown_event")


def setUpModule() -> None:
    _target_shown_patch.start()


def tearDownModule() -> None:
    _target_shown_patch.stop()


def make_level(*contrasts: tuple[float, float]) -> LevelConfig:
    pairs = contrasts or ((50.0, 1.0),)
    return LevelConfig(
        contrasts=[ContrastOption(contrast_percent=c, weight=w) for c, w in pairs]
    )


def make_stored_config(**overrides: Any) -> StoredConfig:
    values: dict[str, Any] = {
        "border_width": 40,
        "level_up_threshold": 0.8,
        "level_up_trial_count_threshold": 3,
        "fixation_delay_min_ms": 0,
        "fixation_delay_max_ms": 0,
        "stimulus_duration_ms": 500,
        "levels": {1: make_level()},
    }
    values.update(overrides)
    return StoredConfig(**values)


def make_config(level: int = 1, **overrides: Any) -> Config:
    return Config(
        animal="test-animal",
        level=level,
        screen_size=Screen(width=1920, height=1080),
        stored=make_stored_config(**overrides),
    )


def make_result(
    level: int = 1, trial_id: int = 1, contrast: float = 50.0, **fields: Any
) -> Result:
    return Result(
        animal=AnimalBaseInfo(
            animal="test-animal",
            trial_id=trial_id,
            level=level,
            level_trial_id=trial_id,
            animal_session_id=1,
            animal_session_trial_id=trial_id,
        ),
        trial_start_time=0.0,
        trial_end_time=0.0,
        stimulus_side="lower_left",
        stimulus_center=(0, 0),
        contrast_percent=contrast,
        orientation_deg=0.0,
        spatial_frequency_cpcm=4.0,
        **fields,
    )


def make_scene(
    side: str = "lower_left", contrast: float = 50.0, **config_overrides: Any
) -> Any:
    """A scene with real stimuli and dwell logic but mocked hardware."""
    scene: Any = TaskMichelsonContrast.__new__(TaskMichelsonContrast)
    scene._config = make_config(**config_overrides)
    scene._timer = Mock()
    scene._rewarder = Mock()
    scene._mxbiflow = Mock()
    scene._stimulus_events = StimulusEvents(scene._mxbiflow)
    scene._animal = Mock()
    scene._animal.trial_id = 1
    scene._animal.current_stage.level = 1
    scene._animal.name = "test-animal"
    scene._running = True
    scene._phase = "blank"
    scene._phase_task = None
    scene._fixation_shown_at_ms = 0.0
    scene._stimulus_onset_ms = 0.0
    scene._stimulus_onset_ns = None
    scene._gaze_sample = None
    scene._gaze_lost = None
    scene._inside_fixation = False
    scene._inside_side_windows = {}
    scene._outside_fixation_since_ms = None
    scene._left_fixation_in_window = False
    scene._mxbiflow.eye_sample = None
    scene._trackers = {}
    scene._trajectories = {}
    scene._trace_points = []
    scene._control_buttons = Group()
    scene._gaze_driver = GazeDwellDriver(
        lambda: scene._gaze_sample, scene, lost_grace_ms=float("inf")
    )
    with (
        patch(f"{SCENE}.choice", side_effect=lambda seq: side if "lower_left" in seq else seq[0]),
        patch.object(
            TaskMichelsonContrast, "_pick_contrast_percent", return_value=contrast
        ),
    ):
        scene._init_visual_stimulus(scene._config)
    scene._result = make_result(contrast=contrast)
    return scene


class Clock:
    """Drives time.monotonic in both the scene and dwell.DwellTracker."""

    def __init__(self) -> None:
        self.now_s = 1000.0
        self._patches = [
            patch("dwell.monotonic", self),
            patch(f"{SCENE}.monotonic", self),
        ]

    def __call__(self) -> float:
        return self.now_s

    def advance_ms(self, ms: float) -> None:
        self.now_s += ms / 1000

    def __enter__(self) -> Self:
        for p in self._patches:
            p.start()
        return self

    def __exit__(self, *_: object) -> None:
        for p in self._patches:
            p.stop()


def last_timer(scene: Any) -> tuple[int, Any]:
    """The most recent timer.after(delay, callback) call."""
    call = scene._timer.after.call_args
    return (call.args[0], call.args[1])


WALL_CLOCK_NS = 1_700_000_000_000_000_000


def fixate(scene: Any, clock: Clock) -> None:
    scene._on_trial_start()
    scene._on_press(-1, scene._positions["center"])
    clock.advance_ms(101)
    scene._check_all_trackers()
    assert scene._phase == "stimulus"


def display_gabor(scene: Any, clock: Clock) -> int:
    presented_ns = int(round(clock() * 1_000_000_000))
    wall_ns = WALL_CLOCK_NS + presented_ns
    callback = scene._mxbiflow.after_next_display_flip.call_args.args[0]
    callback(wall_ns, presented_ns)
    return wall_ns


def start_stimulus_phase(scene: Any, clock: Clock) -> None:
    fixate(scene, clock)
    display_gabor(scene, clock)


def look(scene: Any, clock: Clock, area: str, at_ms: float) -> None:
    clock.advance_ms(at_ms)
    scene._on_motion(-1, scene._positions[area])


def feed_gaze(
    scene: Any, clock: Clock, pos: tuple[int, int] | None, *, acquisition_ns: int | None = None
) -> None:
    timestamp = WALL_CLOCK_NS + int(round(clock() * 1_000_000_000))
    if acquisition_ns is None:
        acquisition_ns = timestamp
    scene._mxbiflow.eye_sample = None if pos is None else EyeSample(acquisition_ns, *pos)
    scene.update(0.0)


class GaborTests(unittest.TestCase):
    def test_grating_amplitude_is_the_contrast(self) -> None:
        bg = 127
        pixels = gabor_pixels(201, 0.05, 0.5, (bg, bg, bg)).astype(float)[:, :, 0]
        peak = pixels[100, 100]
        trough = pixels[110, 100]  # half a cycle from the center
        self.assertAlmostEqual(peak, bg * 1.5, delta=1)
        self.assertAlmostEqual((peak - trough) / (peak + trough), 0.5, delta=0.03)

    def test_edges_fade_to_background(self) -> None:
        pixels = gabor_pixels(69, 4 / 46, 0.5, (127, 127, 127)).astype(int)
        self.assertTrue(np.all(np.abs(pixels[0, :, :] - 127) <= 1))

    def test_zero_contrast_is_uniform_background(self) -> None:
        pixels = gabor_pixels(31, 0.1, 0.0, (120, 130, 140))
        self.assertTrue(np.all(pixels == np.array([120, 130, 140])))

    def test_orientation_rotates_the_grating(self) -> None:
        along_x = gabor_pixels(61, 0.1, 0.5, (127, 127, 127), orientation_deg=0)
        along_y = gabor_pixels(61, 0.1, 0.5, (127, 127, 127), orientation_deg=90)
        np.testing.assert_allclose(along_x[:, :, 0], along_y[:, :, 0].T, atol=1)

    def test_rejects_bad_parameters(self) -> None:
        with self.assertRaises(ValueError):
            gabor_pixels(0, 0.1, 0.5, (127, 127, 127))
        with self.assertRaises(ValueError):
            gabor_pixels(10, 0.1, 1.5, (127, 127, 127))

    def test_sprite_is_centered(self) -> None:
        sprite = GaborSprite((100, 200), 69, 0.1, 0.5, (127, 127, 127))
        assert sprite.rect is not None
        self.assertEqual(sprite.rect.center, (100, 200))


class AssetTests(unittest.TestCase):
    def test_gif_folder_was_renamed(self) -> None:
        self.assertEqual(GIF_STIMULUS_DIR.name, "gifs_stimulus")
        self.assertEqual(len(MARMOSET_IMAGE_PATHS), 10)
        self.assertTrue(all(p.parent == GIF_STIMULUS_DIR for p in MARMOSET_IMAGE_PATHS))


class ConfigFileTests(unittest.TestCase):
    def _data(self) -> dict[str, Any]:
        return json.loads(CONFIG_PATH.read_text())["default"]

    def test_shipped_config_is_valid_and_complete(self) -> None:
        # Values are tuned on the rig, so only check that the file loads
        # (all validation rules pass) and sets every stage-wide setting
        # explicitly rather than relying on code defaults.
        data = self._data()
        stored = StoredConfigs.model_validate({"default": data}).root["default"]
        self.assertEqual(list(stored.levels), [1, 2, 3, 4])
        for key in (
            "fixation_timeout_ms",
            "fixation_dwell_ms",
            "fixation_delay_min_ms",
            "fixation_delay_max_ms",
            "inter_trial_duration_ms",
            "reward_duration_ms",
            "reward_gifs",
            "target_size_cm",
            "gabor_orientation_min_deg",
            "gabor_orientation_max_deg",
        ):
            self.assertIn(key, data)

    def test_general_settings_are_not_per_level(self) -> None:
        data = self._data()
        for key in (
            "fixation_tolerance_cm",
            "stimulus_tolerance_cm",
            "stimulus_duration_ms",
            "miss_reward_duration_ms",
            "feedback_gif_duration_ms",
            "fixation_dwell_ms",
            "spatial_frequency_cpcm",
        ):
            self.assertIn(key, data)
        for level in data["levels"].values():
            self.assertEqual(set(level), {"contrasts"})
            for option in level["contrasts"]:
                self.assertEqual(set(option), {"contrast_percent", "weight"})

    def test_dwell_grace_switch_and_defaults(self) -> None:
        data = self._data()
        self.assertIs(data["dwell_grace_enabled"], False)
        self.assertEqual(data["dwell_grace_ms"], 150)
        self.assertNotIn("gaze_lost_grace_enabled", data)
        self.assertNotIn("gaze_lost_grace_ms", data)

    def test_dwell_grace_in_effect_follows_the_switch(self) -> None:
        self.assertEqual(make_config(dwell_grace_enabled=False).dwell_grace_ms, 0)
        on = make_config(dwell_grace_enabled=True, dwell_grace_ms=200)
        self.assertEqual(on.dwell_grace_ms, 200)

    def test_dwell_grace_must_be_positive(self) -> None:
        with self.assertRaises(ValidationError):
            make_stored_config(dwell_grace_ms=0)

    def test_invalid_settings_are_rejected(self) -> None:
        bad_settings: list[dict[str, Any]] = [
            {"fixation_dwell_ms": -1},
            {"response_window_max_ms": 0},
            {"fixation_delay_min_ms": 300, "fixation_delay_max_ms": 200},
            {"response_window_min_ms": 300, "response_window_max_ms": 200},
            {"response_window_max_ms": 500, "stimulus_duration_ms": 400},
            {"gabor_orientation_min_deg": 90, "gabor_orientation_max_deg": 0},
            {"spatial_frequency_cpcm": 30},  # > 23 cycles/cm at 46 px/cm
            {"reward_gifs": ["missing.gif"]},
            {"reward_gifs": []},
            {"fixation_tolerance_cm": -1},
        ]
        for bad in bad_settings:
            with self.subTest(bad=bad), self.assertRaises(ValidationError):
                make_stored_config(**bad)

    def test_invalid_contrasts_are_rejected(self) -> None:
        for bad in ((150.0, 1.0), (-5.0, 1.0), (50.0, 0.0)):
            with self.subTest(bad=bad), self.assertRaises(ValidationError):
                make_level(bad)
        with self.assertRaises(ValidationError):
            LevelConfig(contrasts=[])

    def test_contrast_weights_set_proportions(self) -> None:
        config = make_config(levels={1: make_level((0, 1), (50, 3))})
        picks = [TaskMichelsonContrast._pick_contrast_percent(config) for _ in range(4000)]
        share_50 = picks.count(50) / len(picks)
        self.assertEqual(set(picks), {0, 50})
        self.assertAlmostEqual(share_50, 0.75, delta=0.04)

    def test_configured_fixation_dwell_delay_and_response_timing_are_used(self) -> None:
        scene = make_scene(fixation_dwell_ms=140, fixation_delay_min_ms=125,
                           fixation_delay_max_ms=125, stimulus_duration_ms=500)
        with Clock() as clock:
            scene._on_trial_start()
            scene._on_press(-1, scene._positions["center"])
            clock.advance_ms(120)
            scene._check_all_trackers()
            self.assertEqual(scene._phase, "fixation")
            clock.advance_ms(21)
            scene._check_all_trackers()
            self.assertEqual(scene._phase, "delay")
            self.assertEqual(scene._result.fixation_delay_ms, 125)
            self.assertEqual(last_timer(scene), (125, scene._start_stimulus_phase))
            clock.advance_ms(125)
            last_timer(scene)[1]()
            display_gabor(scene, clock)
            self.assertEqual(last_timer(scene), (500, scene._on_stimulus_ended))
            look(scene, clock, "lower_left", at_ms=450)
        self.assertEqual(scene._result.response, "hit")

    def test_tolerances_are_measured_from_the_edges(self) -> None:
        config = make_config(
            pixels_per_cm=40.0,
            fixation_point_radius_cm=0.5,
            target_size_cm=1.5,
            fixation_tolerance_cm=1.0,
            stimulus_tolerance_cm=0.5,
        )
        self.assertAlmostEqual(config.fixation_tolerance_distance_px, 60)
        self.assertAlmostEqual(config.stimulus_tolerance_distance_px, 50)


class TrialSetupTests(unittest.TestCase):
    def test_name(self) -> None:
        self.assertEqual(TaskMichelsonContrast.name(), "task_michelson_contrast")

    def test_gabor_at_its_side_with_contrast_and_random_orientation(self) -> None:
        orientations: set[float] = set()
        for side in ("lower_left", "lower_right"):
            for _ in range(5):
                scene = make_scene(side, contrast=25)
                self.assertEqual(scene._gabor.rect.center, scene._positions[side])
                self.assertTrue(0 <= scene._orientation_deg <= 180)
                orientations.add(scene._orientation_deg)
        self.assertGreater(len(orientations), 1)

    def test_both_sides_occur(self) -> None:
        sides: set[str] = set()
        for _ in range(50):
            scene: Any = TaskMichelsonContrast.__new__(TaskMichelsonContrast)
            scene._init_visual_stimulus(make_config())
            sides.add(scene._stimulus_side)
        self.assertEqual(sides, set(STIMULUS_LOCATIONS))

    def test_reward_gif_is_one_of_the_configured_ones(self) -> None:
        names: set[str] = set()
        for _ in range(40):
            names.add(make_scene()._reward_asset_name)
        self.assertLessEqual(names, {"m001.gif", "m006.gif", "m007.gif", "m009.gif"})

    def test_reward_gif_replaces_gabor(self) -> None:
        scene = make_scene("lower_right", contrast=50)
        self.assertEqual(scene._reward_gif.rect.center, scene._positions["lower_right"])


class FixationTests(unittest.TestCase):
    def test_no_fixation_within_the_limit_aborts_without_a_timeout(self) -> None:
        scene = make_scene()
        scene._on_trial_start()
        self.assertEqual(last_timer(scene), (5000, scene._on_fixation_timeout))
        scene._on_fixation_timeout()
        self.assertEqual(scene._result.result, ResultEnum.CANCELLED)
        self.assertEqual(scene._result.response, "no_fixation")
        self.assertFalse(scene._result.counts_toward_rate)
        scene._rewarder.give_reward.assert_not_called()
        self.assertEqual(last_timer(scene), (500, scene.quit))

    def test_losing_fixation_before_the_onset_aborts(self) -> None:
        scene = make_scene(fixation_delay_min_ms=200, fixation_delay_max_ms=200)
        with Clock() as clock:
            scene._on_trial_start()
            scene._on_press(-1, scene._positions["center"])
            clock.advance_ms(51)
            scene._check_all_trackers()
            self.assertEqual(scene._phase, "delay")
            scene._on_motion(-1, (0, 0))
            scene.update(0.0)
        self.assertEqual(scene._result.result, ResultEnum.CANCELLED)
        self.assertEqual(scene._result.response, "broke_fixation")
        scene._rewarder.give_reward.assert_not_called()
        self.assertEqual(last_timer(scene), (500, scene.quit))

    def test_response_clock_starts_on_the_display_flip(self) -> None:
        scene = make_scene()
        tasks: list[Mock] = []
        scene._timer.after.side_effect = lambda *_: tasks.append(Mock()) or tasks[-1]
        with Clock() as clock:
            fixate(scene, clock)
            tasks[0].cancel.assert_called_once_with()
            self.assertEqual(scene._timer.after.call_count, 1)
            self.assertIn(scene._gabor, scene._sprites)
            clock.advance_ms(120)
            with patch(f"{SCENE}.write_target_shown_event") as target_event:
                shown_ns = display_gabor(scene, clock)
            self.assertEqual(target_event.call_args.kwargs["timestamp_ns"], shown_ns)
            self.assertEqual(last_timer(scene), (500, scene._on_stimulus_ended))
            look(scene, clock, "lower_left", at_ms=499)
        self.assertEqual(scene._result.response, "hit")
        self.assertAlmostEqual(scene._result.response_latency_ms, 499)

    def test_leaving_the_area_resets_the_dwell_without_grace(self) -> None:
        scene = make_scene()
        x, y = scene._positions["center"]
        outside = round(scene._config.fixation_tolerance_distance_px) + 2
        with Clock() as clock:
            scene._on_trial_start()
            scene._on_press(-1, (x, y))
            clock.advance_ms(90)
            scene._on_motion(-1, (x + outside, y))
            clock.advance_ms(5)
            scene._on_motion(-1, (x, y))
            clock.advance_ms(20)
            scene._check_all_trackers()
            self.assertEqual(scene._phase, "fixation")  # restarted at 95 ms
            clock.advance_ms(80)
            scene._check_all_trackers()
        self.assertEqual(scene._phase, "stimulus")

    def test_fixation_point_kept_or_removed(self) -> None:
        for keep in (True, False):
            scene = make_scene(keep_fixation_point_after_fixation=keep)
            with Clock() as clock:
                start_stimulus_phase(scene, clock)
            self.assertEqual(scene._fixation_point in scene._sprites, keep)


class VisibleContrastTests(unittest.TestCase):
    """Contrast > 0: the first side entry decides; otherwise fixation held
    for the whole response window is a miss, anything else a timeout."""

    def test_hit_gives_full_reward_and_gif_at_the_gabor(self) -> None:
        scene = make_scene("lower_left")
        with Clock() as clock:
            start_stimulus_phase(scene, clock)
            look(scene, clock, "lower_left", at_ms=30)
        self.assertEqual(scene._result.result, ResultEnum.CORRECT)
        self.assertEqual(scene._result.response, "hit")
        self.assertEqual(scene._result.reward_kind, "full")
        scene._rewarder.give_reward.assert_called_once_with(500)
        self.assertEqual(scene._phase, "reward")
        self.assertEqual(scene._sprites.sprites(), [scene._reward_gif])
        self.assertEqual(scene._reward_gif.rect.center, scene._positions["lower_left"])
        self.assertEqual(scene._result.reward_asset, scene._reward_asset_name)
        self.assertEqual(last_timer(scene), (500, scene._on_reward_finished))

        scene._on_reward_finished()
        self.assertEqual(scene._sprites.sprites(), [])
        self.assertEqual(scene._phase, "blank")
        self.assertEqual(last_timer(scene), (500, scene.quit))

    def test_feedback_gif_duration_is_its_own_setting(self) -> None:
        scene = make_scene("lower_left", feedback_gif_duration_ms=700, reward_duration_ms=300)
        with Clock() as clock:
            start_stimulus_phase(scene, clock)
            look(scene, clock, "lower_left", at_ms=30)
        scene._rewarder.give_reward.assert_called_once_with(300)
        self.assertEqual(last_timer(scene), (700, scene._on_reward_finished))

    def test_wrong_side_gives_no_reward(self) -> None:
        scene = make_scene("lower_left")
        with Clock() as clock:
            start_stimulus_phase(scene, clock)
            look(scene, clock, "lower_right", at_ms=300)
        self.assertEqual(scene._result.result, ResultEnum.INCORRECT)
        self.assertEqual(scene._result.response, "wrong")
        scene._rewarder.give_reward.assert_not_called()
        self.assertEqual(scene._sprites.sprites(), [])
        self.assertEqual(last_timer(scene), (500, scene.quit))

    def test_first_entry_decides(self) -> None:
        scene = make_scene("lower_left")
        with Clock() as clock:
            start_stimulus_phase(scene, clock)
            look(scene, clock, "lower_right", at_ms=100)
            look(scene, clock, "lower_left", at_ms=100)
        self.assertEqual(scene._result.response, "wrong")

    def test_fixation_held_for_the_whole_window_is_a_miss(self) -> None:
        scene = make_scene("lower_left")
        with Clock() as clock:
            start_stimulus_phase(scene, clock)
            self.assertEqual(last_timer(scene), (500, scene._on_stimulus_ended))
            for _ in range(5):
                clock.advance_ms(100)
                scene.update(0.0)  # gaze stays on the fixation point
            scene._on_stimulus_ended()
        self.assertEqual(scene._result.result, ResultEnum.INCORRECT)
        self.assertEqual(scene._result.response, "miss")
        self.assertIs(scene._result.fixation_held, True)
        self.assertEqual(scene._result.reward_kind, "small")
        scene._rewarder.give_reward.assert_called_once_with(150)
        self.assertEqual(scene._sprites.sprites(), [])  # no GIF
        self.assertEqual(last_timer(scene), (500, scene.quit))

    def test_zero_small_reward_gives_nothing(self) -> None:
        scene = make_scene("lower_left", miss_reward_duration_ms=0)
        with Clock() as clock:
            start_stimulus_phase(scene, clock)
            scene._on_stimulus_ended()
        self.assertEqual(scene._result.response, "miss")
        scene._rewarder.give_reward.assert_not_called()
        self.assertEqual(scene._result.trial_reward_count, 0)

    def test_leaving_fixation_without_a_side_entry_is_a_timeout(self) -> None:
        scene = make_scene("lower_left")
        with Clock() as clock:
            start_stimulus_phase(scene, clock)
            look(scene, clock, "center", at_ms=100)
            scene._on_motion(-1, (0, 0))  # off fixation, not in a side window
            scene.update(0.0)
            look(scene, clock, "center", at_ms=100)  # back, but too late
            scene.update(0.0)
            scene._on_stimulus_ended()
        self.assertEqual(scene._result.result, ResultEnum.TIMEOUT)
        self.assertEqual(scene._result.response, "timeout")
        self.assertIs(scene._result.fixation_held, False)
        scene._rewarder.give_reward.assert_not_called()

    def test_gaze_already_in_a_side_window_at_onset_counts(self) -> None:
        scene = make_scene("lower_left", fixation_tolerance_cm=1.8, stimulus_tolerance_cm=1.8,
                           fixation_point_radius_cm=0.3, target_size_cm=2)
        x, y = scene._positions["center"]
        left_x, left_y = scene._positions["lower_left"]
        overlap = ((x + left_x) // 2, (y + left_y) // 2)
        with Clock() as clock:
            scene._on_trial_start()
            feed_gaze(scene, clock, overlap)
            clock.advance_ms(101)
            feed_gaze(scene, clock, overlap)
            clock.advance_ms(1)
            display_gabor(scene, clock)
        self.assertEqual(scene._result.response, "hit")
        self.assertEqual(scene._result.response_latency_ms, 0)


class ZeroContrastTests(unittest.TestCase):
    """0%: no Gabor is drawn, but the same response window runs."""

    def test_nothing_is_drawn_but_the_window_runs(self) -> None:
        scene = make_scene(contrast=0)
        with Clock() as clock:
            fixate(scene, clock)
            self.assertNotIn(scene._gabor, scene._sprites)
            self.assertIn(scene._fixation_point, scene._sprites)
            with patch(f"{SCENE}.write_target_shown_event") as target_event:
                display_gabor(scene, clock)
            target_event.assert_not_called()
            self.assertEqual(last_timer(scene), (500, scene._on_stimulus_ended))

    def test_fixation_held_is_a_correct_rejection_with_gif_at_fixation(self) -> None:
        scene = make_scene(contrast=0)
        with Clock() as clock:
            start_stimulus_phase(scene, clock)
            clock.advance_ms(500)
            scene.update(0.0)
            last_timer(scene)[1]()
        self.assertEqual(scene._result.result, ResultEnum.CORRECT)
        self.assertEqual(scene._result.response, "correct_rejection")
        self.assertEqual(scene._result.reward_kind, "full")
        scene._rewarder.give_reward.assert_called_once_with(500)
        self.assertEqual(scene._sprites.sprites(), [scene._reward_gif])
        self.assertEqual(scene._reward_gif.rect.center, scene._positions["center"])
        self.assertEqual(last_timer(scene), (500, scene._on_reward_finished))

    def test_saccade_to_either_side_is_a_false_alarm(self) -> None:
        for side in ("lower_left", "lower_right"):
            scene = make_scene("lower_left", contrast=0)
            with Clock() as clock:
                start_stimulus_phase(scene, clock)
                look(scene, clock, side, at_ms=120)
            self.assertEqual(scene._result.result, ResultEnum.INCORRECT)
            self.assertEqual(scene._result.response, "false_alarm")
            scene._rewarder.give_reward.assert_not_called()

    def test_leaving_fixation_without_a_side_entry_is_a_timeout(self) -> None:
        scene = make_scene(contrast=0)
        with Clock() as clock:
            start_stimulus_phase(scene, clock)
            scene._on_motion(-1, (0, 0))
            scene.update(0.0)
            scene._on_stimulus_ended()
        self.assertEqual(scene._result.response, "timeout")
        scene._rewarder.give_reward.assert_not_called()


class DwellGraceTests(unittest.TestCase):
    def test_brief_exit_keeps_fixation_dwell_when_enabled(self) -> None:
        scene = make_scene(dwell_grace_enabled=True, dwell_grace_ms=150)
        with Clock() as clock:
            scene._on_trial_start()
            scene._on_press(-1, scene._positions["center"])
            clock.advance_ms(60)
            scene._on_motion(-1, scene._positions["lower_left"])
            clock.advance_ms(30)
            scene._on_motion(-1, scene._positions["center"])
            clock.advance_ms(11)
            scene._check_all_trackers()
        self.assertEqual(scene._phase, "stimulus")



class LostGazeSignalTests(unittest.TestCase):
    def _gaze_fixate(self, scene: Any, clock: Clock) -> None:
        scene._on_trial_start()
        feed_gaze(scene, clock, scene._positions["center"])
        clock.advance_ms(101)
        feed_gaze(scene, clock, scene._positions["center"])
        self.assertEqual(scene._phase, "stimulus")

    def test_missing_gaze_resets_only_the_fixation_dwell_and_is_logged(self) -> None:
        scene = make_scene(fixation_dwell_ms=100)
        with Clock() as clock:
            scene._on_trial_start()
            feed_gaze(scene, clock, scene._positions["center"])
            clock.advance_ms(60)
            feed_gaze(scene, clock, None)
            feed_gaze(scene, clock, None)
            clock.advance_ms(100)
            feed_gaze(scene, clock, scene._positions["center"])
            clock.advance_ms(90)
            feed_gaze(scene, clock, scene._positions["center"])
            self.assertEqual(scene._phase, "fixation")
            clock.advance_ms(11)
            feed_gaze(scene, clock, scene._positions["center"])
        self.assertEqual(scene._phase, "stimulus")
        calls = scene._mxbiflow.gaze_event.call_args_list
        self.assertEqual([call.args[0] for call in calls], [
            "window_entered", "gaze_lost", "fixation_dwell_reset", "gaze_recovered",
        ])
        self.assertEqual(calls[2].kwargs["metadata"]["reason"], "gaze_lost")

    def test_fixation_exit_and_dwell_reset_are_logged(self) -> None:
        scene = make_scene()
        with Clock() as clock:
            scene._on_trial_start()
            feed_gaze(scene, clock, scene._positions["center"])
            clock.advance_ms(20)
            feed_gaze(scene, clock, (0, 0))
        calls = scene._mxbiflow.gaze_event.call_args_list
        self.assertEqual([call.args[0] for call in calls], [
            "window_entered", "window_exited", "fixation_dwell_reset",
        ])
        self.assertEqual(calls[2].kwargs["metadata"]["reason"], "window_exit")

    def test_dropout_keeps_gabor_visible_and_accepts_recovered_gaze(self) -> None:
        scene = make_scene("lower_left")
        with Clock() as clock:
            self._gaze_fixate(scene, clock)
            onset_ns = display_gabor(scene, clock)
            clock.advance_ms(30)
            feed_gaze(scene, clock, None)
            clock.advance_ms(300)
            feed_gaze(scene, clock, None)
            self.assertIn(scene._gabor, scene._sprites)
            self.assertEqual(scene._result.result, ResultEnum.PENDING)
            clock.advance_ms(10)
            feed_gaze(scene, clock, scene._positions["lower_left"],
                      acquisition_ns=onset_ns + 340 * 1_000_000)
        self.assertEqual(scene._result.response, "hit")
        self.assertEqual(scene._result.response_latency_ms, 340)
        calls = scene._mxbiflow.gaze_event.call_args_list
        self.assertEqual([call.args[0] for call in calls[-4:]], [
            "gaze_lost", "gaze_recovered", "window_exited", "window_entered",
        ])
        self.assertEqual(calls[-1].kwargs["metadata"]["window"], "lower_left")

    def test_invalid_gaze_at_stimulus_onset_does_not_score(self) -> None:
        scene = make_scene("lower_left")
        with Clock() as clock:
            self._gaze_fixate(scene, clock)
            display_gabor(scene, clock)
            feed_gaze(scene, clock, None)
            self.assertEqual(scene._result.result, ResultEnum.PENDING)
            clock.advance_ms(10)
            feed_gaze(scene, clock, scene._positions["lower_left"])
        self.assertEqual(scene._result.response, "hit")

    def test_lost_signal_means_fixation_was_not_held(self) -> None:
        scene = make_scene()
        with Clock() as clock:
            self._gaze_fixate(scene, clock)
            display_gabor(scene, clock)
            feed_gaze(scene, clock, None)
            clock.advance_ms(500)
            feed_gaze(scene, clock, None)
            last_timer(scene)[1]()
        self.assertEqual(scene._result.response, "timeout")
        self.assertIs(scene._result.fixation_held, False)
        scene._rewarder.give_reward.assert_not_called()

    def test_short_blink_is_tolerated_with_dwell_grace(self) -> None:
        scene = make_scene(dwell_grace_enabled=True, dwell_grace_ms=150)
        with Clock() as clock:
            self._gaze_fixate(scene, clock)
            display_gabor(scene, clock)
            clock.advance_ms(100)
            feed_gaze(scene, clock, None)
            clock.advance_ms(100)
            feed_gaze(scene, clock, None)
            feed_gaze(scene, clock, scene._positions["center"])
            clock.advance_ms(300)
            feed_gaze(scene, clock, scene._positions["center"])
            last_timer(scene)[1]()
        self.assertEqual(scene._result.response, "miss")


class FixationDwellSettingTests(unittest.TestCase):
    def test_old_setting_name_is_rejected_with_a_message(self) -> None:
        with self.assertRaisesRegex(ValidationError, "fixation_dwell_ms"):
            make_stored_config(min_touch_duration_ms=100)

    def test_config_uses_the_new_name(self) -> None:
        data = json.loads(CONFIG_PATH.read_text())["default"]
        self.assertIn("fixation_dwell_ms", data)
        self.assertNotIn("min_touch_duration_ms", data)

    def test_leaving_the_point_early_restarts_the_count_and_trial_goes_on(
        self,
    ) -> None:
        scene = make_scene(fixation_dwell_ms=100)
        with Clock() as clock:
            scene._on_trial_start()
            for _ in range(3):  # look, then leave before 100 ms, three times
                scene._on_press(-1, scene._positions["center"])
                clock.advance_ms(80)
                scene._on_motion(-1, scene._positions["lower_left"])
                clock.advance_ms(30)
                scene._check_all_trackers()
            self.assertEqual(scene._phase, "fixation")
            self.assertEqual(scene._result.result, ResultEnum.PENDING)
            scene._on_motion(-1, scene._positions["center"])
            clock.advance_ms(101)
            scene._check_all_trackers()
        self.assertEqual(scene._phase, "stimulus")


class AreaOverlapWarningTests(unittest.TestCase):
    def _warnings(self, **overrides: Any) -> list[str]:
        config = make_config(**overrides)
        with patch(f"{SCENE}.logger") as log, patch(
            f"{SCENE}._overlap_warnings_shown", set[str]()
        ):
            TaskMichelsonContrast._warn_if_areas_overlap(config)
            TaskMichelsonContrast._warn_if_areas_overlap(config)
        return [c.args[0] for c in log.warning.call_args_list]

    def test_overlapping_areas_warn_once(self) -> None:
        # main's settings at the time: 1.8 cm tolerances, 2 cm Gabor,
        # 0.3 cm fixation point -> the areas overlap by about 71 px.
        warnings = self._warnings(
            fixation_point_radius_cm=0.3,
            fixation_tolerance_cm=1.8,
            stimulus_tolerance_cm=1.8,
            target_size_cm=2.0,
        )
        self.assertEqual(len(warnings), 1)
        self.assertIn("overlap", warnings[0])

    def test_separate_areas_do_not_warn(self) -> None:
        self.assertEqual(self._warnings(), [])


class RewardGifCacheTests(unittest.TestCase):
    def test_gifs_are_decoded_once_and_shared(self) -> None:
        path = GIF_STIMULUS_DIR / "m009.gif"
        first = load_gif_frames(path, 50)
        self.assertIs(load_gif_frames(path, 50), first)
        a = AnimatedGifSprite(path, 50, (0, 0))
        b = AnimatedGifSprite(path, 50, (10, 10))
        self.assertIs(a._frames, b._frames)
        # Playback position is still per sprite.
        a.update(1.0)
        self.assertEqual(b._current_index, 0)

    def test_sizes_are_cached_separately(self) -> None:
        path = GIF_STIMULUS_DIR / "m009.gif"
        self.assertEqual(load_gif_frames(path, 20)[0][0].get_size(), (20, 20))
        self.assertEqual(load_gif_frames(path, 40)[0][0].get_size(), (40, 40))

    def test_first_trial_decodes_every_reward_gif(self) -> None:
        from animated_gif_sprite import _load_gif_frames

        scene = make_scene()  # runs _init_visual_stimulus
        size = max(1, round(scene._config.target_size_px))
        misses = _load_gif_frames.cache_info().misses
        for name in scene._config.stored.reward_gifs:
            load_gif_frames(GIF_STIMULUS_DIR / name, size)
        # Every reward GIF was already decoded, whichever one was picked.
        self.assertEqual(_load_gif_frames.cache_info().misses, misses)


class ToleranceAreaEventTests(unittest.TestCase):
    """The fixation point and Gabor events carry their gaze tolerance areas
    for MX Eye."""

    def _draw(self, scene: Any) -> None:
        scene._result_widget = Mock()
        scene.draw(Surface((1920, 1080)))

    def _event(self, scene: Any, stimulus_id: str) -> dict[str, Any]:
        calls = [
            c for c in scene._mxbiflow.stimulus_event.call_args_list
            if c.args[1] == stimulus_id
        ]
        return calls[-1].kwargs["metadata"]

    def test_fixation_event_carries_its_tolerance_area(self) -> None:
        scene = make_scene()
        scene._on_trial_start()
        self._draw(scene)
        self.assertEqual(
            self._event(scene, "fixation")["tolerance_area"],
            {"radius": scene._config.fixation_tolerance_distance_px, "unit": "px"},
        )

    def test_gabor_event_carries_both_side_areas(self) -> None:
        scene = make_scene("lower_right", contrast=50)
        with Clock() as clock:
            start_stimulus_phase(scene, clock)
        self._draw(scene)
        metadata = self._event(scene, "target")
        radius = scene._config.stimulus_tolerance_distance_px
        self.assertEqual(
            metadata["tolerance_area"],
            [
                {"radius": radius, "unit": "px", "position": list(scene._positions[loc])}
                for loc in STIMULUS_LOCATIONS
            ],
        )
        self.assertEqual(metadata["side"], "lower_right")
        self.assertEqual(metadata["contrast_percent"], 50)

    def test_redrawing_sends_no_extra_events(self) -> None:
        scene = make_scene()
        with Clock() as clock:
            start_stimulus_phase(scene, clock)
        for _ in range(5):
            self._draw(scene)
        kinds = [c.args[0] for c in scene._mxbiflow.stimulus_event.call_args_list]
        self.assertNotIn("stimulus_changed", kinds)
        self.assertEqual(kinds.count("stimulus_shown"), 2)  # fixation + Gabor


class GaborPhaseTests(unittest.TestCase):
    def test_phase_is_random_within_the_range_and_saved(self) -> None:
        phases: set[float] = set()
        for _ in range(20):
            scene = make_scene(gabor_phase_min_deg=30, gabor_phase_max_deg=120)
            scene._animal.base_info = make_result().animal
            self.assertTrue(30 <= scene._phase_deg <= 120)
            phases.add(scene._phase_deg)
            scene._result = scene._init_result(scene._animal)
            self.assertEqual(scene._result.phase_deg, scene._phase_deg)
        self.assertGreater(len(phases), 1)

    def test_phase_is_used_to_draw_the_gabor(self) -> None:
        with patch(f"{SCENE}.GaborSprite") as sprite:
            make_scene(gabor_phase_min_deg=90, gabor_phase_max_deg=90)
        self.assertEqual(sprite.call_args.kwargs["phase_deg"], 90)

    def test_fixed_phase_when_min_equals_max(self) -> None:
        scene = make_scene(gabor_phase_min_deg=45, gabor_phase_max_deg=45)
        self.assertEqual(scene._phase_deg, 45)

    def test_old_and_invalid_phase_settings_are_rejected(self) -> None:
        with self.assertRaisesRegex(ValidationError, "gabor_phase_min_deg"):
            make_stored_config(gabor_phase_deg=0)
        with self.assertRaises(ValidationError):
            make_stored_config(gabor_phase_min_deg=200, gabor_phase_max_deg=100)

    def test_shipped_config_randomizes_the_full_cycle(self) -> None:
        data = json.loads(CONFIG_PATH.read_text())["default"]
        self.assertEqual((data["gabor_phase_min_deg"], data["gabor_phase_max_deg"]), (0, 360))
        self.assertNotIn("gabor_phase_deg", data)

    def test_phase_is_sent_to_mx_eye(self) -> None:
        scene = make_scene(gabor_phase_min_deg=10, gabor_phase_max_deg=10)
        scene._result_widget = Mock()
        with Clock() as clock:
            start_stimulus_phase(scene, clock)
        scene.draw(Surface((1920, 1080)))
        target = [
            c for c in scene._mxbiflow.stimulus_event.call_args_list if c.args[1] == "target"
        ][-1]
        self.assertEqual(target.kwargs["metadata"]["phase_deg"], 10)


class FourLocationTests(unittest.TestCase):
    """Up to four Gabor locations: the corners of a rectangle centred on
    the fixation point."""

    def test_locations_form_a_rectangle_centred_on_fixation(self) -> None:
        config = make_config(
            position_distance_x_cm=1.5, position_distance_y_cm=3.0, pixels_per_cm=46.0
        )
        p = TaskMichelsonContrast._stimulus_positions(config)
        cx, cy = p["center"]
        # Larger pygame x is higher on the rotated screen.
        self.assertEqual(p["lower_left"], (cx - 69, cy - 138))
        self.assertEqual(p["lower_right"], (cx - 69, cy + 138))
        self.assertEqual(p["upper_left"], (cx + 69, cy - 138))
        self.assertEqual(p["upper_right"], (cx + 69, cy + 138))
        distances = {round(math.dist(p["center"], p[loc]), 6) for loc in STIMULUS_LOCATIONS}
        self.assertEqual(len(distances), 1)  # all equally far from fixation

    def test_shipped_config_uses_all_four_locations(self) -> None:
        data = json.loads(CONFIG_PATH.read_text())["default"]
        self.assertEqual(data["stimulus_locations"], list(STIMULUS_LOCATIONS))

    def test_gabor_and_reward_gif_at_an_upper_location(self) -> None:
        scene = make_scene("upper_right")
        self.assertEqual(scene._gabor.rect.center, scene._positions["upper_right"])
        self.assertEqual(scene._reward_gif.rect.center, scene._positions["upper_right"])
        with Clock() as clock:
            start_stimulus_phase(scene, clock)
            look(scene, clock, "upper_right", at_ms=200)
        self.assertEqual(scene._result.response, "hit")

    def test_any_other_location_is_wrong(self) -> None:
        for other in ("lower_left", "lower_right", "upper_left"):
            scene = make_scene("upper_right")
            with Clock() as clock:
                start_stimulus_phase(scene, clock)
                look(scene, clock, other, at_ms=200)
            self.assertEqual(scene._result.response, "wrong", other)

    def test_any_location_is_a_false_alarm_at_zero_contrast(self) -> None:
        for loc in STIMULUS_LOCATIONS:
            scene = make_scene("lower_left", contrast=0)
            with Clock() as clock:
                start_stimulus_phase(scene, clock)
                look(scene, clock, loc, at_ms=200)
            self.assertEqual(scene._result.response, "false_alarm", loc)

    def test_only_configured_locations_are_used(self) -> None:
        two = ["lower_left", "lower_right"]
        config = make_config(stimulus_locations=two)
        seen: set[str] = set()
        for _ in range(60):
            scene: Any = TaskMichelsonContrast.__new__(TaskMichelsonContrast)
            scene._init_visual_stimulus(config)
            seen.add(scene._stimulus_side)
        self.assertEqual(seen, set(two))
        # And only their windows score: an upper location is just "outside".
        scene = make_scene("lower_left", stimulus_locations=two)
        with Clock() as clock:
            start_stimulus_phase(scene, clock)
            look(scene, clock, "upper_left", at_ms=200)
        self.assertEqual(scene._result.result, ResultEnum.PENDING)

    def test_invalid_location_lists_are_rejected(self) -> None:
        for bad in ([], ["lower_left", "lower_left"], ["middle"]):
            with self.subTest(bad=bad), self.assertRaises(ValidationError):
                make_stored_config(stimulus_locations=bad)

    def test_upper_and_lower_windows_overlap_is_warned(self) -> None:
        config = make_config(
            fixation_point_radius_cm=0.3,
            fixation_tolerance_cm=1.5,
            stimulus_tolerance_cm=0.6,
            target_size_cm=2.0,
        )
        with patch(f"{SCENE}.logger") as log, patch(
            f"{SCENE}._overlap_warnings_shown", set[str]()
        ):
            TaskMichelsonContrast._warn_if_areas_overlap(config)
        message = log.warning.call_args.args[1]
        self.assertIn("lower_left/upper_left by 9 px", message)


class EndOfTrialTests(unittest.TestCase):
    def test_driver_giving_up_on_the_gaze_never_ends_a_trial(self) -> None:
        for result in (ResultEnum.PENDING, ResultEnum.CORRECT):
            scene = make_scene()
            scene.quit = Mock()
            scene._result.result = result
            scene.on_gaze_abandoned()
            scene.quit.assert_not_called()

    def test_manual_reward_counted_once(self) -> None:
        scene = make_scene()
        scene._give_manual_reward()
        self.assertEqual(scene._result.trial_reward_count, 0)
        self.assertEqual(scene._result.trial_manual_reward_count, 1)


# Level-up needs a level to move to; the fixtures default to a single level.
TWO_LEVELS = {1: make_level(), 2: make_level()}


class SettlementTests(unittest.TestCase):
    def _settle(
        self, scene: Any, previous: Sequence[tuple[ResultEnum, float]]
    ) -> bool:
        trials = TrialResults(
            root={
                i: make_result(trial_id=i, result=r, contrast=c)
                for i, (r, c) in enumerate(previous, 2)
            }
        )
        scene._load_trials = Mock(return_value=trials)
        scene._save_trials = Mock()
        return scene._settlement()

    def test_levels_up_at_threshold(self) -> None:
        scene = make_scene(levels=TWO_LEVELS)
        scene._result.result = ResultEnum.CORRECT
        self.assertTrue(self._settle(scene, [(ResultEnum.CORRECT, 50)] * 3))
        scene._mxbiflow.session.level_up.assert_called_once()

    def test_zero_contrast_trials_are_left_out_of_the_rate(self) -> None:
        scene = make_scene(levels=TWO_LEVELS)
        scene._result.result = ResultEnum.CORRECT
        # Only 1 visible-contrast trial besides this one: not enough to level
        # up, however many 0% trials were rewarded.
        previous = [(ResultEnum.CORRECT, 50)] + [(ResultEnum.CORRECT, 0)] * 10
        self.assertFalse(self._settle(scene, previous))
        # And failed 0% trials don't lower the rate.
        scene = make_scene(levels=TWO_LEVELS)
        scene._result.result = ResultEnum.CORRECT
        previous = [(ResultEnum.CORRECT, 50)] * 3 + [(ResultEnum.INCORRECT, 0)] * 10
        self.assertTrue(self._settle(scene, previous))

    def test_fixation_failures_are_left_out_of_the_rate(self) -> None:
        scene = make_scene(levels=TWO_LEVELS)
        scene._result.result = ResultEnum.CORRECT
        trials = TrialResults(
            root={
                **{
                    i: make_result(trial_id=i, result=ResultEnum.CORRECT)
                    for i in (2, 3, 4)
                },
                **{
                    i: make_result(
                        trial_id=i, result=ResultEnum.CANCELLED, response=response
                    )
                    for i, response in ((5, "no_fixation"), (6, "broke_fixation"))
                },
            }
        )
        scene._load_trials = Mock(return_value=trials)
        scene._save_trials = Mock()
        self.assertTrue(scene._settlement())

    def test_incorrect_and_timeouts_count_against_the_rate(self) -> None:
        scene = make_scene(levels=TWO_LEVELS)
        scene._result.result = ResultEnum.CORRECT
        previous = [
            (ResultEnum.CORRECT, 50),
            (ResultEnum.CORRECT, 50),
            (ResultEnum.INCORRECT, 50),
            (ResultEnum.TIMEOUT, 50),
        ]
        self.assertFalse(self._settle(scene, previous))

    def test_summary_shows_each_outcome(self) -> None:
        scene = make_scene()
        outcomes = [
            ("hit", ResultEnum.CORRECT, 50),
            ("hit", ResultEnum.CORRECT, 50),
            ("wrong", ResultEnum.INCORRECT, 50),
            ("miss", ResultEnum.INCORRECT, 50),
            ("timeout", ResultEnum.TIMEOUT, 50),
            ("correct_rejection", ResultEnum.CORRECT, 0),
            ("false_alarm", ResultEnum.INCORRECT, 0),
            ("timeout", ResultEnum.TIMEOUT, 0),
            ("no_fixation", ResultEnum.CANCELLED, 50),
            ("broke_fixation", ResultEnum.CANCELLED, 0),
        ]
        trials = TrialResults(
            root={
                i: make_result(trial_id=i, result=r, response=resp, contrast=c)
                for i, (resp, r, c) in enumerate(outcomes, 1)
            }
            | {99: make_result(trial_id=99, result=ResultEnum.CANCELLED)}
        )
        scene._load_trials = Mock(return_value=trials)
        summary = scene._result_summary()
        # Hit rate: 2 hits among the 5 visible trials that reached the window.
        self.assertIn("Hit rate 40.0%", summary)
        self.assertIn("Hit 2 | Wrong 1 | Miss 1", summary)
        self.assertIn("0%: CR 1 FA 1", summary)
        self.assertIn("Timeout 2", summary)
        self.assertIn("Aborted 2", summary)
        self.assertIn("Cancelled 1", summary)


class ToleranceAreaOutlineTests(unittest.TestCase):
    def _circles(self, scene: Any) -> list[Any]:
        scene._result_widget = Mock()
        with patch(f"{SCENE}.draw_circle") as circle:
            scene.draw(Surface((1920, 1080)))
        return circle.call_args_list

    def test_all_three_areas_are_shown_in_every_phase(self) -> None:
        scene = make_scene(show_tolerance_areas=True)
        expected = {
            (scene._positions[area], round(scene._area_radius_px(area)))
            for area in ("center", *STIMULUS_LOCATIONS)
        }
        for phase in ("fixation", "delay", "stimulus", "reward", "blank"):
            scene._phase = phase
            drawn = {(c.args[2], c.args[3]) for c in self._circles(scene)}
            self.assertEqual(drawn, expected, phase)

    def test_nothing_is_drawn_when_the_setting_is_off(self) -> None:
        scene = make_scene(show_tolerance_areas=False)
        for phase in ("fixation", "stimulus", "blank"):
            scene._phase = phase
            self.assertEqual(self._circles(scene), [], phase)


if __name__ == "__main__":
    unittest.main()
