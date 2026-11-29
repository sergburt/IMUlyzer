"""Bounded disposable 3D-only profile; blank image, no movie or whole-app load.

Pass a disposable snapshot directory. Numerical archives are read unchanged;
the image is deliberately blank, so this is not a visual/scientific acceptance.
"""

import cProfile
import json
import os
import pstats
import sys
import tempfile
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from PySide6.QtWidgets import QApplication

from cervical_imu_lab.persistence.video_history import load_video_history
from cervical_imu_lab.ui.model3d_workspace import Model3DWorkspace
from cervical_imu_lab.ui.video_workbench import VideoTrackingWorkbench


def main():
    root = Path(sys.argv[1]).resolve()
    annotation_path = root / "video_annotation.json"
    annotation = json.loads(annotation_path.read_text(encoding="utf-8"))
    metadata = annotation["video_metadata"]
    graph = load_video_history(root / "video_tracking_history.json")
    app = QApplication([])
    with tempfile.TemporaryDirectory(prefix="model3d-show-profile-") as scratch:
        video = VideoTrackingWorkbench(Path(scratch), open_default_source=False)
        video._video_sha256 = metadata["source_sha256"]
        video._video_path = Path(metadata["source_path"])
        video._timestamps = np.asarray(metadata["presentation_timestamps_s"], float)
        video._tracking_result = graph["current"]
        video._tracking_results_by_backend = graph["by_backend"]
        video._tapnext_result_revisions = graph["tapnext_revisions"]
        video._tapnext_mode_history = graph["tapnext_mode_history"]
        video._session_tracking_catalogue = graph["_history_catalogue"]
        video._reader = SimpleNamespace(
            frame=lambda i: SimpleNamespace(
                index=i, pts=metadata["presentation_pts"][i], timestamp_s=video._timestamps[i],
                image_rgb=np.zeros((metadata["height_px"], metadata["width_px"], 3), np.uint8)),
            close=lambda: None, metadata=SimpleNamespace(**metadata))
        panel = Model3DWorkspace(video)
        video._restore_model3d_artifact(annotation["ui_state"], session_path=annotation_path)
        assert video._model3d_bundle is not None
        panel.resize(1200, 900)
        profile = cProfile.Profile()
        start = perf_counter()
        profile.enable()
        panel.show()
        app.processEvents()
        profile.disable()
        print("3D-only first-show seconds:", perf_counter() - start, flush=True)
        pstats.Stats(profile).sort_stats("cumulative").print_stats(28)
        panel.shutdown()
        video.shutdown()
        panel.close()
        video.close()


if __name__ == "__main__":
    main()
