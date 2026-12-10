from collections.abc import Mapping
from typing import Literal, Self

from mxbiflow.models.animal import AnimalBaseInfo
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    NonNegativeInt,
    PositiveFloat,
    PositiveInt,
    RootModel,
    field_validator,
    model_validator,
)

from assets import GIF_STIMULUS_DIR
from models import (
    AnimalName,
    LevelID,
    ResultEnum,
    Screen,
    TouchEvent,
    load_level_table,
    path,
    validate_level_ids,
)

__all__ = [
    "Config",
    "ContrastOption",
    "LevelConfig",
    "Result",
    "ResultEnum",
    "Screen",
    "StoredConfig",
    "StoredConfigs",
]

PATH = path(__file__)
LEVEL_TABLE = load_level_table(PATH)

type RGBColor = tuple[int, int, int]
# Gabor locations, named by where they appear on the physical (rotated)
# screen: the corners of a rectangle centred on the fixation point.
type StimulusSide = Literal["lower_left", "lower_right", "upper_left", "upper_right"]
STIMULUS_LOCATIONS: tuple[StimulusSide, ...] = (
    "lower_left",
    "lower_right",
    "upper_left",
    "upper_right",
)

# How a trial ended. The response window is the time the Gabor is on
# screen (stimulus_duration_ms); at 0% nothing is drawn but the same window
# runs from the scheduled onset.
#   Contrast > 0 (first entry into a side window decides):
#     hit                gaze entered the Gabor's window (full reward + GIF)
#     wrong              gaze entered another location's window (no reward)
#     miss               gaze stayed in the fixation window for the whole
#                        response window (small reward, no GIF)
#   0% contrast:
#     correct_rejection  gaze stayed in the fixation window for the whole
#                        response window (full reward + GIF at fixation)
#     false_alarm        gaze entered any location's window (no reward)
#   Either:
#     timeout            gaze neither entered a side window nor stayed in
#                        the fixation window for the whole window
#   Aborted before the response window (no reward, not a timeout):
#     no_fixation        no full fixation dwell within fixation_timeout_ms
#     broke_fixation     fixation lost after the dwell, before the onset
type Response = Literal[
    "hit",
    "wrong",
    "miss",
    "correct_rejection",
    "false_alarm",
    "timeout",
    "no_fixation",
    "broke_fixation",
]
type RewardKind = Literal["full", "small"]

# The coarse ResultEnum stored with each response. Aborted trials are
# CANCELLED, so they never count as timeouts or toward the level-up rate.
RESPONSE_RESULTS: dict[Response, ResultEnum] = {
    "hit": ResultEnum.CORRECT,
    "correct_rejection": ResultEnum.CORRECT,
    "wrong": ResultEnum.INCORRECT,
    "false_alarm": ResultEnum.INCORRECT,
    "miss": ResultEnum.INCORRECT,
    "timeout": ResultEnum.TIMEOUT,
    "no_fixation": ResultEnum.CANCELLED,
    "broke_fixation": ResultEnum.CANCELLED,
}


class Result(BaseModel):
    version: Literal["1.0.0"] = "1.0.0"
    animal: AnimalBaseInfo

    result: ResultEnum = ResultEnum.PENDING
    response: Response | None = None

    trial_start_time: float
    trial_end_time: float

    stimulus_side: StimulusSide
    stimulus_center: tuple[int, int]
    contrast_percent: float
    orientation_deg: float
    # Grating phase at the Gabor's centre (0 = bright stripe through it).
    phase_deg: float = 0.0
    spatial_frequency_cpcm: float

    # Fixation point onset -> gaze accepted on it.
    fixation_latency_ms: float | None = Field(default=None, ge=0)
    # Randomized gap between fixation and the Gabor appearing.
    fixation_delay_ms: int | None = Field(default=None, ge=0)
    # Onset -> gaze first entered a side window (hit, wrong, false_alarm).
    response_latency_ms: float | None = Field(default=None, ge=0)
    # Whether gaze stayed in the fixation window for the whole response
    # window (None if the trial ended before the window closed).
    fixation_held: bool | None = None

    # Reward given by the task (full or small) and the GIF shown, if any.
    reward_kind: RewardKind | None = None
    reward_asset: str | None = None

    # True when losing the eye signal (a blink) ended the trial: the eye
    # still missing when the Gabor was due (response "broke_fixation").
    ended_by_blink: bool = False

    trial_reward_count: int = 0
    trial_manual_reward_count: int = 0

    touch_event: list[TouchEvent] = Field(default_factory=list[TouchEvent])

    @property
    def is_zero_contrast(self) -> bool:
        return self.contrast_percent == 0

    @property
    def is_fixation_failure(self) -> bool:
        """Aborted before the response window: never fixated, or lost
        fixation after the dwell but before the onset."""
        return self.response in ("no_fixation", "broke_fixation")

    @property
    def counts_toward_rate(self) -> bool:
        """Whether this trial is part of the level-up rate (hits among
        visible-contrast trials that reached the response window)."""
        return not (
            self.result is ResultEnum.CANCELLED
            or self.is_zero_contrast
            or self.is_fixation_failure
        )


class ContrastOption(BaseModel):
    # Michelson contrast of the Gabor's grating, in percent (0 = invisible).
    contrast_percent: float = Field(ge=0, le=100)
    # Relative share of trials at this contrast (need not sum to 1).
    weight: PositiveFloat


class LevelConfig(BaseModel):
    contrasts: list[ContrastOption] = Field(min_length=1)


class StoredConfig(BaseModel):
    # Blank screen after each trial, counted from when the reward GIF
    # disappears (rewarded trials) or from the trial's end (others).
    inter_trial_duration_ms: PositiveInt = 500

    # Full reward (hit, correct rejection): pump duration.
    reward_duration_ms: PositiveInt = 500
    # Small reward for a miss (fixation held through a visible Gabor's
    # window). 0 gives no reward.
    miss_reward_duration_ms: NonNegativeInt = 150
    # How long the feedback GIF is shown after a hit or correct rejection;
    # the inter-trial period starts once it is gone.
    feedback_gif_duration_ms: PositiveInt = 500
    # Reward GIFs (files in assets/visual_stimulus/gifs_stimulus), one
    # picked at random per reward and shown in the Gabor's place.
    # Which locations a Gabor can appear at (picked at random per trial).
    # Only these locations have response windows.
    stimulus_locations: list[StimulusSide] = Field(
        default_factory=lambda: list(STIMULUS_LOCATIONS), min_length=1
    )
    reward_gifs: list[str] = Field(
        default_factory=lambda: ["m001.gif", "m006.gif", "m007.gif", "m009.gif"],
        min_length=1,
    )

    # Gaze must complete the fixation dwell within this time, or the trial
    # is aborted (no_fixation; not counted as a timeout).
    fixation_timeout_ms: PositiveInt = 5000
    # Random gap between fixation and the Gabor, drawn uniformly per trial.
    # Gaze must stay on the fixation point throughout it, or the trial is
    # aborted (broke_fixation).
    fixation_delay_min_ms: NonNegativeInt = 100
    fixation_delay_max_ms: NonNegativeInt = 200
    # Whether the fixation point stays on screen once gaze is accepted on
    # it (through the delay and while the Gabor is shown).
    keep_fixation_point_after_fixation: bool = True

    # The response window: how long the Gabor is on screen, from its onset
    # (at 0% nothing is drawn, but the window runs the same). A side entry
    # within it decides the trial; otherwise it is scored when it closes.
    stimulus_duration_ms: PositiveInt = 500

    # Tolerance areas, measured outward from each shape's edge: the
    # fixation point's circle, and the Gabor (a circle of diameter
    # target_size_cm). 0 accepts only the shape itself.
    fixation_tolerance_cm: float = Field(default=1.0, ge=0)
    stimulus_tolerance_cm: float = Field(default=0.5, ge=0)

    # Gabor patch: side of its square (the Gaussian window's standard
    # deviation is a sixth of this), spatial frequency, and the ranges a
    # random orientation (0 = stripes horizontal on the rotated physical
    # screen, 90 = vertical) and grating phase (0 = bright stripe through
    # the centre, 180 = dark stripe) are drawn from, uniformly per trial.
    # Set min = max for a fixed value.
    target_size_cm: float = Field(default=1.5, gt=0)
    spatial_frequency_cpcm: float = Field(default=4.0, gt=0)
    gabor_orientation_min_deg: float = 0.0
    gabor_orientation_max_deg: float = 180.0
    gabor_phase_min_deg: float = 0.0
    gabor_phase_max_deg: float = 360.0

    border_width: int = Field(ge=2)
    level_up_threshold: float = Field(ge=0, le=1)
    level_up_trial_count_threshold: PositiveInt

    background_color: RGBColor = (127, 127, 127)
    pixels_per_cm: float = Field(default=46.0, gt=0)

    fixation_point_radius_cm: float = Field(default=0.5, gt=0)
    fixation_point_inner_radius_ratio: float = Field(default=0.40, gt=0, lt=1)

    # The Gabor locations are the corners of a rectangle centred on the
    # fixation point: position_distance_x_cm above / below it and
    # position_distance_y_cm left / right of it. The screen is rotated 90
    # degrees counter-clockwise: pygame x is vertical on the physical screen
    # (larger = higher), y is horizontal.
    position_distance_x_cm: float = Field(default=1.5, ge=0)
    position_distance_y_cm: float = Field(default=3.0, ge=0)

    # Gaze must stay inside the initial fixation window this long to count.
    # (The Gabor's side windows score on first entry, with no dwell.)
    fixation_dwell_ms: NonNegativeInt = 50
    # Dwell grace: when enabled, gaze may leave a tolerance area for up to
    # dwell_grace_ms without resetting the dwell, or (during the delay)
    # without breaking fixation. When disabled, leaving resets / breaks it
    # at once.
    dwell_grace_enabled: bool = False
    dwell_grace_ms: PositiveInt = 150
    # Blinks (the eye tracker losing the gaze) have fixed rules per phase,
    # with no setting: see the scene module's docstring.

    show_gaze_trace: bool = False
    gaze_trace_duration_ms: NonNegativeInt = 500
    # Outline all three tolerance areas (fixation, left, right) on screen
    # in every phase of the trial (setup aid; no effect on scoring).
    show_tolerance_areas: bool = False

    levels: dict[LevelID, LevelConfig]

    @field_validator("levels")
    @classmethod
    def validate_levels(
        cls, levels: dict[LevelID, LevelConfig]
    ) -> dict[LevelID, LevelConfig]:
        validate_level_ids(levels)
        return levels

    @field_validator("stimulus_locations")
    @classmethod
    def validate_stimulus_locations(cls, locations: list[StimulusSide]) -> list[StimulusSide]:
        if len(set(locations)) != len(locations):
            raise ValueError("stimulus_locations lists a location more than once")
        return locations

    @field_validator("reward_gifs")
    @classmethod
    def validate_reward_gifs(cls, names: list[str]) -> list[str]:
        missing = [name for name in names if not (GIF_STIMULUS_DIR / name).is_file()]
        if missing:
            raise ValueError(f"reward GIFs not found in {GIF_STIMULUS_DIR}: {missing}")
        return names

    @model_validator(mode="before")
    @classmethod
    def reject_renamed_settings(cls, data: object) -> object:
        # Unknown keys are otherwise ignored silently, which would quietly
        # fall back to the default dwell.
        for key in ("response_window_min_ms", "response_window_max_ms"):
            if _has_key(data, key):
                raise ValueError(
                    f"{key} is no longer used: the response window is the "
                    "time the Gabor is on screen (stimulus_duration_ms); "
                    "remove it from config.json"
                )
        if _has_key(data, "gabor_phase_deg"):
            raise ValueError(
                "gabor_phase_deg was replaced by gabor_phase_min_deg and "
                "gabor_phase_max_deg (the phase is now random per trial; set "
                "both to the same value for a fixed phase)"
            )
        if _has_key(data, "min_touch_duration_ms"):
            raise ValueError(
                "min_touch_duration_ms was renamed fixation_dwell_ms; "
                "rename it in config.json"
            )
        return data

    @model_validator(mode="after")
    def validate_cross_fields(self) -> Self:
        pairs = (
            ("fixation_delay", self.fixation_delay_min_ms, self.fixation_delay_max_ms),
            (
                "gabor_orientation",
                self.gabor_orientation_min_deg,
                self.gabor_orientation_max_deg,
            ),
            ("gabor_phase", self.gabor_phase_min_deg, self.gabor_phase_max_deg),
        )
        for name, low, high in pairs:
            if high < low:
                raise ValueError(f"{name}_max must be greater than or equal to the min")
        # Above half a cycle per pixel the grating can't be drawn (aliasing).
        if self.spatial_frequency_cpcm > self.pixels_per_cm / 2:
            raise ValueError(
                f"spatial_frequency_cpcm is above {self.pixels_per_cm / 2:g} "
                "cycles/cm, the most this display (pixels_per_cm) can draw"
            )
        return self


def _has_key(data: object, key: str) -> bool:
    return isinstance(data, Mapping) and key in data


class StoredConfigs(RootModel[dict[AnimalName, StoredConfig]]):
    model_config = ConfigDict(frozen=True)


class Config(BaseModel):
    model_config = ConfigDict(frozen=True)

    animal: AnimalName
    level: LevelID
    screen_size: Screen

    stored: StoredConfig = Field(repr=False, exclude=True)

    @property
    def level_config(self) -> LevelConfig:
        return self.stored.levels[self.level]

    @property
    def total_levels(self) -> int:
        return len(self.stored.levels)

    def cm_to_px(self, cm: float) -> float:
        return cm * self.stored.pixels_per_cm

    @property
    def dwell_grace_ms(self) -> float:
        """The dwell grace in effect (0 when disabled)."""
        stored = self.stored
        return stored.dwell_grace_ms if stored.dwell_grace_enabled else 0.0

    @property
    def fixation_point_radius_px(self) -> float:
        return self.cm_to_px(self.stored.fixation_point_radius_cm)

    @property
    def target_size_px(self) -> float:
        return self.cm_to_px(self.stored.target_size_cm)

    @property
    def fixation_tolerance_distance_px(self) -> float:
        """Max distance from the fixation point's center that counts."""
        return self.fixation_point_radius_px + self.cm_to_px(
            self.stored.fixation_tolerance_cm
        )

    @property
    def stimulus_tolerance_distance_px(self) -> float:
        """Max distance from the Gabor's center that counts."""
        return self.target_size_px / 2 + self.cm_to_px(self.stored.stimulus_tolerance_cm)


class TrialResults(RootModel[dict[int, Result]]):
    model_config = ConfigDict(frozen=True)
