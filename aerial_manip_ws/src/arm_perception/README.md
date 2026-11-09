# arm_perception

Perception of the assarm for the drone, copied from CoVip. Plain scripts (cv2 + numpy, onnxruntime for the
detector); no ROS node of ours yet. Run from the source tree, e.g.
`python3 src/arm_perception/arm_perception/objects3d.py --self-test` (paths resolve against the package root).

## Source

| | |
|---|---|
| repo | `~/CoVip` (kept unchanged) |
| commit at copy time | `02a1d71ed2c225da41a0a1348e92cc31fd579595` (2026-11-09) |
| paths | `perception/scripts/`, `perception/calib/`, `perception/config/`, `perception/weights/` |

| copy | source | changed? |
|---|---|---|
| `arm_perception/detect_objects.py` | `perception/scripts/detect_objects.py` | no |
| `arm_perception/objects3d.py` | `perception/scripts/objects3d.py` | no |
| `arm_perception/board_detect.py` | `perception/scripts/board_detect.py` | no (dependency of objects3d: `make_detect_fn`, `_square`, `_to_T`) |
| `arm_perception/calibrate_camera.py` | `perception/scripts/calibrate_camera.py` | no |
| `calib/c930e_720p.npz`, `.yaml`, `chessboard_pattern.png` | `perception/calib/` | no |
| `config/test_objects.yaml` | `perception/config/test_objects.yaml` | no |
| `weights/*.onnx` | `perception/weights/` | not in git, see below |

Scaffolding (`package.xml`, `setup.py`, `setup.cfg`, `resource/`, this README, `weights/.gitignore`,
`weights/SHA256SUMS`) is new.

Not copied (on purpose): `assarm_link.py` (RL / hand-eye link to rl_arm5), `calib_cam_assarm.py` (hand-eye),
`ik_grasp_loop.py`, `live_objects.py`, `autolabel_objects.py`, `train_objects.py`, `udp_fake_target.py`,
`setup_pi5.sh`, everything RL (`assarm_rl_*`, `assarm_deploy`, `assarm_gazebo`, `models/`, `rl_deploy_tracker.py`),
`determine_depth/main.py`, `calibrate_hand_eye.py`, `baseline_ik_pi4b.py`, hand-copied FK.
Consequences: the `detect_objects.py` options `--hand-eye`, `--cam-pose`, `--udp`, `--web` import `assarm_link` /
`core.web_streamer` and fail here (they are the RL integration of CoVip); detection, `--bench`, `--no-ros`, the ROS
topics `/detector/objects` and `/detector/image/compressed` work. `board_detect.py --self-test` needs a board image
from another repo (`visual_servoing/aruco_markers`), absent in CoVip as well. `objects3d.py --self-test` passes
(2026-11-09: box / cylinders, centre error 1.3-1.9 mm).

## Weights

YOLOv8n-seg, 4 objects (`objects4_v1`), trained in CoVip (`train_objects.py`, dataset on the CoVip GitHub
Releases). There is no git-lfs on this machine, so the files are copied into `weights/` locally and ignored by git;
`weights/SHA256SUMS` is tracked:

| file | size | sha256 |
|---|---|---|
| `objects4_v1_320.onnx` | 14 MB | `5b833654c05a8735d8e88e4e598189ddae6c94b6506babe36d27b9da972b4cd4` |
| `objects4_v1_640.onnx` | 14 MB | `98d97c11fcdb1791782a00a927a39aa4943c0db75a625615aa84c410f07e8936` |

Restore: `cp ~/CoVip/perception/weights/*.onnx src/arm_perception/weights/ && (cd src/arm_perception/weights && sha256sum -c SHA256SUMS)`.
The model was trained on side views of 4 table objects (C930e); for the drone's top-down camera and the ball see
`indi_sim/results/COVIP_INTEGRATION.md` (item 7).
