# Optical Flow Pipeline — XFeat + MEMFOF

Side-by-side comparison of optical flow tracking on aerial/drone video:
- **Panel 1**: XFeat (init) + MEMFOF (tracking) + MAGSAC++
- **Panel 2**: XFeat (init) + MEMFOF (initial guess) + Lucas-Kanade (refinement) + MAGSAC++

Result: MEMFOF alone produces ~4-28x fewer outliers than MEMFOF + LK.

## Installation

```bash
python3.12 -m venv venv_flow
source venv_flow/bin/activate
pip install -r requirements.txt
```

> **Note**: `requirements.txt` uses PyTorch 2.4.1 + CUDA 11.8 (compatible with GTX 1060 / Pascal / sm_61).
> For a newer GPU (RTX 20xx+), you can install PyTorch >=2.5 directly:
> ```bash
> pip install git+https://github.com/msu-video-group/memfof opencv-python numpy
> ```

## Videos

Place your `.mp4` videos in this folder. By default the script looks for `Video №2.mp4`.
To change it, edit `VIDEO_PATH` at the top of `optical_flow_pipeline.py`.

## Mask

`overlay_mask.png` defines the zones to **exclude** from tracking (white = exclude, black = track).

## Run

```bash
python optical_flow_pipeline.py
```

Output: `flow_comparison.mp4` (2 panels side-by-side, 30 seconds from the middle of the video).

## Config

All settings are at the top of `optical_flow_pipeline.py`:
- `MAX_SECONDS`: duration to process
- `PROCESS_H, PROCESS_W`: processing resolution (448x800 by default, adjust based on VRAM)
- `XFEAT_TOP_K`: number of keypoints
- `TRAIL_LENGTH`: length of visual trails
- `REINJECT_EVERY`: how often to re-inject fresh keypoints
