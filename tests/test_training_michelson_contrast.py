# pyright: reportPrivateUsage=false, reportUnknownLambdaType=false

import json
import unittest
from pathlib import Path
from typing import Any, Self
from unittest.mock import Mock, patch

from mxbiflow.driver.eyetracker.eyetracker import EyeSample
from mxbiflow.models.animal import AnimalBaseInfo
from pydantic import ValidationError
from pygame import Surface
from pygame.sprite import Group

from gaze_input import GazeDwellDriver
from stages.training_michelson_contrast import TrainingMichelsonContrast
from stages.training_michelson_contrast.models import (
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

CONFIG_PATH = Path("stages/training_michelson_contrast/config.json")
SCENE = "stages.training_michelson_contrast.scene"
WALL_CLOCK_NS = 1_700_000_000_000_000_000

# Writing the target-shown CSV needs a real session.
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
        "stimulus_duration_ms": 2000,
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
        stimulus_side="left",
        stimulus_center=(0, 0),
        contrast_percent=contrast,
        orientation_deg=0.0,
        spatial_frequency_cpcm=4.0,
        **fields,
    )


def make_scene(
    side: str = "left", contrast: float = 50.0, **config_overrides: Any
) -> Any:
    """A scene with real stimuli and gaze logic but mocked hardware."""
    scene: Any = TrainingMichelsonContrast.__new__(TrainingMichelsonContrast)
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
    scene._mxbiflow.eye_sample = None
    scene._trackers = {}
    scene._trajectories = {}
    scene._trace_points = []
    scene._control_buttons = Group()
    scene._gaze_driver = GazeDwellDriver(
        lambda: scene._gaze_sample, scene, lost_grace_ms=float("inf")
    )
    with (
        patch(f"{SCENE}.choice", side_effect=lambda seq: side if "left" in seq else seq[0]),
        patch.object(
            TrainingMichelsonContrast, "_pick_contrast_percent", return_value=contrast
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
    call = scene._timer.after.call_args
    return (call.args[0], call.args[1])


def start_stimulus_phase(scene: Any, clock: Clock) -> None:
    """Fixate with the mouse, then present the Gabor (display flip)."""
    scene._on_trial_start()
    scene._on_press(-1, scene._positions["center"])
    clock.advance_ms(101)
    scene._check_all_trackers()
    assert scene._phase == "stimulus"
    presented_ns = round(clock() * 1_000_000_000)
    callback = scene._mxbiflow.after_next_display_flip.call_args.args[0]
    callback(WALL_CLOCK_NS + presented_ns, presented_ns)


def look(scene: Any, clock: Clock, area: str, after_ms: float) -> None:
    clock.advance_ms(after_ms)
    scene._on_motion(-1, scene._positions[area])


def feed_gaze(scene: Any, clock: Clock, pos: tuple[int, int]) -> None:
    acquisition_ns = WALL_CLOCK_NS + round(clock() * 1_000_000_000)
    scene._mxbiflow.eye_sample = EyeSample(acquisition_ns, *pos)
    scene.update(0.0)


class StageTests(unittest.TestCase):
    def test_name_and_separate_trial_history(self) -> None:
        self.assertEqual(TrainingMichelsonContrast.name(), "training_michelson_contrast")
        self.assertEqual(
            TrainingMichelsonContrast._trials_context_key,
            "training_michelson_contrast.trials",
        )

    def test_shipped_config_is_valid_without_a_reward_window(self) -> None:
        data = json.loads(CONFIG_PATH.read_text())
        stored = StoredConfigs.model_validate(data).root["default"]
        # Levels are tuned on the rig; the model already checks they are
        # numbered 1..n, so only require at least one.
        self.assertGreaterEqual(len(stored.levels), 1)
        self.assertNotIn("response_window_min_ms", data["default"])
        self.assertNotIn("response_window_max_ms", data["default"])
        self.assertIn("stimulus_duration_ms", data["default"])

    def test_reward_window_settings_are_rejected_with_a_message(self) -> None:
        for key in ("response_window_min_ms", "response_window_max_ms"):
            with self.subTest(key=key), self.assertRaisesRegex(
                ValidationError, "stimulus_duration_ms"
            ):
                make_stored_config(**{key: 500})


class GaborScoringTests(unittest.TestCase):
    def test_reaching_the_gabor_is_rewarded(self) -> None:
        scene = make_scene("left")
        with Clock() as clock:
            start_stimulus_phase(scene, clock)
            look(scene, clock, "left", after_ms=300)
        self.assertEqual(scene._result.result, ResultEnum.CORRECT)
        self.assertEqual(scene._result.response, "reached_gabor")
        self.assertEqual(scene._result.wrong_side_entries, 0)
        scene._rewarder.give_reward.assert_called_once()
        self.assertEqual(scene._phase, "reward")

    def test_any_time_while_on_screen_counts(self) -> None:
        scene = make_scene("right", stimulus_duration_ms=2000)
        with Clock() as clock:
            start_stimulus_phase(scene, clock)
            look(scene, clock, "right", after_ms=1900)
        self.assertEqual(scene._result.result, ResultEnum.CORRECT)
        self.assertAlmostEqual(scene._result.response_latency_ms, 1900, places=1)

    def test_wrong_side_is_counted_but_trial_goes_on(self) -> None:
        scene = make_scene("left")
        with Clock() as clock:
            start_stimulus_phase(scene, clock)
            look(scene, clock, "right", after_ms=200)
        self.assertEqual(scene._result.result, ResultEnum.PENDING)
        self.assertEqual(scene._phase, "stimulus")
        self.assertIn(scene._gabor, scene._sprites)
        self.assertEqual(scene._result.wrong_side_entries, 1)
        self.assertAlmostEqual(scene._result.first_wrong_side_latency_ms, 200, places=1)
        scene._rewarder.give_reward.assert_not_called()

    def test_wrong_side_then_gabor_is_rewarded(self) -> None:
        scene = make_scene("left")
        with Clock() as clock:
            start_stimulus_phase(scene, clock)
            look(scene, clock, "right", after_ms=200)
            look(scene, clock, "left", after_ms=300)
        self.assertEqual(scene._result.result, ResultEnum.CORRECT)
        self.assertEqual(scene._result.response, "reached_gabor")
        self.assertEqual(scene._result.wrong_side_entries, 1)
        self.assertAlmostEqual(scene._result.first_wrong_side_latency_ms, 200, places=1)
        self.assertAlmostEqual(scene._result.response_latency_ms, 500, places=1)
        scene._rewarder.give_reward.assert_called_once()

    def test_each_new_entry_into_the_wrong_side_is_counted(self) -> None:
        scene = make_scene("left")
        with Clock() as clock:
            start_stimulus_phase(scene, clock)
            look(scene, clock, "right", after_ms=100)
            look(scene, clock, "right", after_ms=50)  # still there: same entry
            look(scene, clock, "center", after_ms=50)
            look(scene, clock, "right", after_ms=50)
        self.assertEqual(scene._result.wrong_side_entries, 2)
        self.assertEqual(scene._result.result, ResultEnum.PENDING)

    def test_only_wrong_side_until_the_end_is_a_timeout(self) -> None:
        scene = make_scene("left")
        with Clock() as clock:
            start_stimulus_phase(scene, clock)
            self.assertEqual(last_timer(scene), (2000, scene._on_stimulus_ended))
            look(scene, clock, "right", after_ms=200)
        scene._on_stimulus_ended()
        self.assertEqual(scene._result.result, ResultEnum.TIMEOUT)
        self.assertEqual(scene._result.response, "no_response")
        self.assertEqual(scene._result.wrong_side_entries, 1)
        scene._rewarder.give_reward.assert_not_called()

    def test_gaze_samples_score_the_same_way(self) -> None:
        scene = make_scene("right")
        with Clock() as clock:
            scene._on_trial_start()
            feed_gaze(scene, clock, scene._positions["center"])
            clock.advance_ms(101)
            feed_gaze(scene, clock, scene._positions["center"])
            self.assertEqual(scene._phase, "stimulus")
            presented_ns = round(clock() * 1_000_000_000)
            callback = scene._mxbiflow.after_next_display_flip.call_args.args[0]
            callback(WALL_CLOCK_NS + presented_ns, presented_ns)
            clock.advance_ms(150)
            feed_gaze(scene, clock, scene._positions["left"])
            self.assertEqual(scene._result.result, ResultEnum.PENDING)
            clock.advance_ms(250)
            feed_gaze(scene, clock, scene._positions["right"])
        self.assertEqual(scene._result.result, ResultEnum.CORRECT)
        self.assertEqual(scene._result.wrong_side_entries, 1)
        self.assertAlmostEqual(scene._result.first_wrong_side_latency_ms, 150, places=1)
        self.assertAlmostEqual(scene._result.response_latency_ms, 400, places=1)


class ZeroContrastTests(unittest.TestCase):
    """0% trials are scored like visible ones (the Gabor is just invisible)."""

    def test_gaze_on_the_gabors_side_is_rewarded(self) -> None:
        scene = make_scene("left", contrast=0)
        with Clock() as clock:
            start_stimulus_phase(scene, clock)
            look(scene, clock, "left", after_ms=300)
        self.assertEqual(scene._result.result, ResultEnum.CORRECT)
        self.assertEqual(scene._result.response, "reached_gabor")
        scene._rewarder.give_reward.assert_called_once()
        # The reward GIF appears where the (invisible) Gabor was.
        self.assertEqual(scene._reward_gif.rect.center, scene._positions["left"])

    def test_gaze_on_the_other_side_is_counted_and_trial_goes_on(self) -> None:
        scene = make_scene("left", contrast=0)
        with Clock() as clock:
            start_stimulus_phase(scene, clock)
            look(scene, clock, "right", after_ms=300)
        self.assertEqual(scene._result.result, ResultEnum.PENDING)
        self.assertEqual(scene._result.wrong_side_entries, 1)
        scene._rewarder.give_reward.assert_not_called()

    def test_no_look_is_a_timeout(self) -> None:
        scene = make_scene("left", contrast=0)
        with Clock() as clock:
            start_stimulus_phase(scene, clock)
        scene._on_stimulus_ended()
        self.assertEqual(scene._result.result, ResultEnum.TIMEOUT)
        self.assertEqual(scene._result.response, "no_response")
        scene._rewarder.give_reward.assert_not_called()

    def test_zero_contrast_trials_are_still_counted_separately(self) -> None:
        scene = make_scene()
        trials = TrialResults(
            root={
                1: make_result(trial_id=1, result=ResultEnum.CORRECT, contrast=50),
                2: make_result(trial_id=2, result=ResultEnum.CORRECT, contrast=0),
                3: make_result(trial_id=3, result=ResultEnum.TIMEOUT, contrast=0),
            }
        )
        scene._load_trials = Mock(return_value=trials)
        summary = scene._result_summary()
        self.assertIn("Correct 1", summary)
        self.assertIn("Timeout 0", summary)
        self.assertIn("0% 1/2", summary)


class CountingTests(unittest.TestCase):
    def test_summary_counts_wrong_side_trials_as_error_even_if_correct(self) -> None:
        scene = make_scene()
        trials = TrialResults(
            root={
                1: make_result(trial_id=1, result=ResultEnum.CORRECT),
                2: make_result(
                    trial_id=2, result=ResultEnum.CORRECT, wrong_side_entries=1
                ),
                3: make_result(
                    trial_id=3, result=ResultEnum.TIMEOUT, wrong_side_entries=3
                ),
                4: make_result(trial_id=4, result=ResultEnum.TIMEOUT),
            }
        )
        scene._load_trials = Mock(return_value=trials)
        summary = scene._result_summary()
        self.assertIn("Correct 2", summary)
        self.assertIn("Error 2", summary)
        self.assertIn("Timeout 2", summary)
        self.assertIn("Rate 50.0%", summary)

    def test_wrong_then_correct_counts_as_correct_for_level_up(self) -> None:
        scene = make_scene(levels={1: make_level(), 2: make_level()})
        scene._result.result = ResultEnum.CORRECT
        scene._result.wrong_side_entries = 1
        trials = TrialResults(
            root={
                i: make_result(
                    trial_id=i, result=ResultEnum.CORRECT, wrong_side_entries=1
                )
                for i in (2, 3, 4)
            }
        )
        scene._load_trials = Mock(return_value=trials)
        scene._save_trials = Mock()
        self.assertTrue(scene._settlement())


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
            for area in ("center", "left", "right")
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



class ToleranceAreaEventTests(unittest.TestCase):
    """Same MX Eye tolerance-area metadata as task_michelson_contrast."""

    def _metadata(self, scene: Any, stimulus_id: str) -> dict[str, Any]:
        scene._result_widget = Mock()
        scene.draw(Surface((1920, 1080)))
        calls = [
            c for c in scene._mxbiflow.stimulus_event.call_args_list
            if c.args[1] == stimulus_id
        ]
        return calls[-1].kwargs["metadata"]

    def test_fixation_and_gabor_events_carry_their_areas(self) -> None:
        scene = make_scene("right")
        with Clock() as clock:
            start_stimulus_phase(scene, clock)
        target = self._metadata(scene, "target")
        radius = scene._config.stimulus_tolerance_distance_px
        self.assertEqual(
            target["tolerance_area"],
            [
                {"radius": radius, "unit": "px", "position": list(scene._positions[s])}
                for s in ("left", "right")
            ],
        )
        self.assertEqual(
            self._metadata(scene, "fixation")["tolerance_area"],
            {"radius": scene._config.fixation_tolerance_distance_px, "unit": "px"},
        )

if __name__ == "__main__":
    unittest.main()
