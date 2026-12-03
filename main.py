#For object-oriented programming
from pathlib import Path

#Importing tools
from loguru import logger #logging for debugging

#Importing from mxbiflow library
from mxbiflow import get_mxbiflow, set_base_path
from mxbiflow.bootstrap import init_gameloop
from mxbiflow.infra import send_crash_report
from mxbiflow.infra.post_processing import StagePostProcessor
from mxbiflow.models.session import Session
from mxbiflow.scene import SceneManager
from mxbiflow.ui import run_session_post_processing, run_session_summary, run_wizard
from mxbiflow.utils.logger import setup_logging

#Import different modules for actual game
from stages.visual_3pt_calibration import Visual3ptCalibration
from stages.visual_3pt_calibration_v2 import Visual3ptCalibrationV2
from stages.visual_stability_training import VisualStabilityTraining
from stages.task_michelson_contrast import TaskMichelsonContrast
from stages.training_michelson_contrast import TrainingMichelsonContrast
from stages.visual_tracing import VisualTracing

#Game code
STAGE_POST_PROCESSORS: dict[str, StagePostProcessor] = {}
FRAMES_PER_SECOND = 60


def main() -> None:
    set_base_path(Path.cwd())
    setup_logging()

    logger.info("starting 2ac-vocalization-discriminate")

    scene_manager = SceneManager()
    scene_manager.register(
        [
            VisualStabilityTraining,
            Visual3ptCalibration,
            Visual3ptCalibrationV2,
            VisualTracing,
            TaskMichelsonContrast,
            TrainingMichelsonContrast,
        ]
    )

    session: Session | None = None

    try:
        if not run_wizard(scene_manager):
            return

        # 60 frames per second: gaze is checked once per frame, so at 30 a
        # completed dwell could wait up to 33 ms before the screen changed.
        init_gameloop(scene_manager, FRAMES_PER_SECOND).play()

        session = get_mxbiflow().session

        if not run_session_summary():
            return

        run_session_post_processing(session, STAGE_POST_PROCESSORS)

    except Exception as exc:
        logger.exception("experiment crashed")
        send_crash_report(exc, session)
        raise


if __name__ == "__main__":
    main()