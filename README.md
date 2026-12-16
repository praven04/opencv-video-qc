# opencv-video-qc

Automated video QC with OpenCV. It finds scene cuts, black segments and frozen (stuck) segments, and checks resolution and FPS against a spec.

## Run
```
pip install opencv-python numpy
python video_qc.py --selftest
python video_qc.py my_video.mp4 --width 1080 --height 1920 --fps 30
```
Exit code 0 = pass, 1 = fail.

## Self-test
`--selftest` builds a 215-frame clip with known defects (a cut at frame 50, black at frames 100-124, frozen at frames 125-164) and checks that all three are detected. Result: PASS.

## How it works
Each frame is shrunk to 160x90 grayscale. A cut is a large frame-to-frame difference. Black is a very low mean brightness. Frozen is near-zero difference for at least 10 frames. Thresholds are constants at the top of the file.
