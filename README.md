# visual_task

Visual fixation and gaze/touch tasks for marmosets, built on
[`mxbiflow`](https://github.com/PJendritza/mxbiflow). The stages accept both
touchscreen input and live gaze from MX Eye, and report what was on screen to
MX Eye so stimulus timing can be aligned with eye-camera recordings.

## Stages

Registered in `main.py` and run in this order by `mxbiflow`'s scene manager:

| Stage | Class | Purpose |
| --- | --- | --- |
| `visual_stability_training` | `VisualStabilityTraining` | Fixation point, then a single target (static image or animated marmoset GIF) at a fixed, known position. Rewards stable, engaged posture. |
| `visual_3pt_calibration` | `Visual3ptCalibration` | Fixation → randomized blank gap → target at one of three positions. Used to collect calibration data. |
| `visual_3pt_calibration_v2` | `Visual3ptCalibrationV2` | Fixation point at one of three positions; gaze dwelling within a configurable radius of it gives an immediate reward while a random marmoset GIF plays in its place. No gaze within `fixation_timeout_ms` (default 5 s) is a timeout. |
| `visual_tracing` | `VisualTracing` | Fixation → a circular target placed at a random position in the right half of the screen. |
| `task_michelson_contrast` | `TaskMichelsonContrast` | Gabor detection with signal-detection scoring. Fixate (50 ms dwell, 5 s limit, else the trial is aborted), then a 500 ms response window with a Gabor at one of up to four locations (`stimulus_locations`: the corners of a rectangle centred on the fixation point), or nothing at 0% contrast. Contrast > 0: the first entry into a location's window decides — the Gabor's location is a hit (full reward + GIF), any other wrong; fixation held for the whole window is a miss (small reward). 0%: fixation held is a correct rejection (full reward + GIF at fixation), entering any location a false alarm. Anything else is a timeout. |
| `training_michelson_contrast` | `TrainingMichelsonContrast` | Training version of `task_michelson_contrast`: same flow and settings, but gaze reaching the Gabor at any point while it is on screen is rewarded. Looking at the wrong side is counted ("Error") but doesn't end the trial, so the animal can still go to the Gabor. |

Each stage has its own `config.json` (per-animal levels, timings, sizes,
reward durations, level-up thresholds) and `models.py` (Pydantic config and
result models).

## Michelson contrast: task vs training

Both stages share the fixation step, blink handling, tolerance windows,
Gabor drawing, reward GIFs and per-level contrast weights. Each has its own
`config.json` and trial history. They differ in where the Gabor can appear
and how gaze is scored while it is on screen (`stimulus_duration_ms`, which
is also the response window):

| | `task_michelson_contrast` | `training_michelson_contrast` |
| --- | --- | --- |
| Gabor locations | Up to four (`stimulus_locations`): corners of a rectangle centred on the fixation point | Two: left and right |
| Gabor phase | Random per trial (`gabor_phase_min_deg`..`max_deg`) | Fixed (`gabor_phase_deg`) |
| Gaze enters the Gabor's window | **Hit**: full reward + GIF at the Gabor; the first entry decides | Correct: reward + GIF, at any point while the Gabor is shown |
| Gaze enters another location's window | **Wrong**: no reward, trial ends | Counted (`wrong_side_entries`); the Gabor stays up, so the animal can still reach it |
| Gaze stays in the fixation window the whole time | **Miss**: small reward (`miss_reward_duration_ms`), no GIF | Timeout (`no_response`) |
| Anything else (no side entry, fixation not held) | Timeout | Timeout (`no_response`) |
| 0% contrast | Nothing drawn, same window: fixation held is a **correct rejection** (full reward + GIF at the fixation point); any side entry a **false alarm** | Scored like a visible Gabor (looking at its side is rewarded) |
| No fixation within the limit / fixation lost before onset | **Aborted**: no reward, not a timeout | Timeout (shown under "No fix") |
| On-screen counts | Hit rate, Hit / Wrong / Miss, 0%: CR / FA, Timeout, Aborted | Rate, Correct, Error (trials with a wrong-side entry), Timeout, 0%, No fix |

In both stages 0% trials and aborted / no-fixation trials are left out of
the level-up rate.

## Project layout

```
main.py                   Entry point: setup wizard → game loop → session summary
stages/                   One package per stage (scene.py, models.py, config.json)
models.py                 Shared types: results, screen, touch events, level tables
dwell.py                  Dwell tracking: "has the input stayed inside the shape long enough"
gaze_input.py             Feeds MX Eye gaze samples into the touch/dwell logic as a synthetic touch
stimulus_events.py        Reports fixation/target onset and offset to MX Eye
trial_events.py           Per-trial CSV sidecar files (e.g. target shown) with CLOCK_REALTIME timestamps
animated_gif_sprite.py    Looping animated-GIF sprite (decoded with Pillow)
gabor_sprite.py           Gabor patch sprite (grating under a Gaussian window)
assets/                   Visual (marmoset GIFs, synthetic images) and auditory stimuli
analysis/                 Plotting helpers for trial results
scripts/                  chrony NTP server install/check scripts for clock sync with MX Eye
docs/mx-eye-events.md     How stimulus events are sent to and stored by MX Eye
tests/                    unittest test suite
```

## Requirements

- Python 3.14+
- [uv](https://docs.astral.sh/uv/)
- PortAudio system library (needed by the audio stack, e.g.
  `sudo apt install libportaudio2` on Debian/Raspberry Pi OS)
- Access to the `mxbiflow` and `mx_eye` forks referenced in
  `pyproject.toml` (installed from Git by uv)

## Setup

```bash
uv sync --locked
```

## Running

```bash
uv run python main.py
```

On the Windows lab machine, `run_visual_task.bat` does the same from the
checkout directory (edit the hard-coded path in it if your checkout lives
elsewhere).

The run starts the `mxbiflow` setup wizard, runs the session at 60 FPS, then
shows a session summary and runs post-processing. Results are written by
`mxbiflow`'s data logger in the session's data directory.

## MX Eye integration

To send stimulus events and record visits in MX Eye, enable these fields on
the `mx_eye` eyetracker entry in `mxbi.json`:

```json
{"send_experiment_events": true, "record_on_animal": true}
```

When the task and MX Eye run on separate machines, their clocks must be
synchronized. This machine acts as the NTP server:

```bash
sudo scripts/install-chrony-server.sh <mx-eye-ip-or-subnet>
```

```bash
scripts/check-chrony-server.sh
```

See [`docs/mx-eye-events.md`](docs/mx-eye-events.md) for event contents and a
manual verification checklist.

## Development

Run the tests:

```bash
uv run python -m unittest discover tests
```

Type checking and linting:

```bash
uv run pyright
```

```bash
uv run ruff check .
```
