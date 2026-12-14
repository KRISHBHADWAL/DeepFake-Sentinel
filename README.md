# DeepFake Sentinel

DeepFake Sentinel checks images and videos for signs of face manipulation. It runs locally on CPU or CUDA, draws boxes around detected faces and lets you inspect individual video samples before exporting a JSON report.

## Run locally

Use an isolated Python environment. The following commands run from the repository root with Python 3.12.

```bash
conda create -n sentinel python=3.12
conda activate sentinel
python -m pip install -r requirements.txt
python app.py
```

For GPU support, install CUDA builds of PyTorch 2.7.1 and torchvision 0.22.1 before installing the requirements.

**Scans require a trained checkpoint.** Place a trusted EfficientNetV2-S state dictionary at `models/best_deepfake_model.pth` and restart the server. You can also train one as described below. This repository excludes model weights, training data and face crops. If loading fails, the interface explains the problem and scans remain disabled.

Open [the analyzer](http://127.0.0.1:8000) and choose an image or video up to 200 MiB. The interface uses local assets. The server processes one scan at a time and removes its temporary copy after processing. The browser keeps the current preview and a history of summaries in memory until you refresh. Exported reports contain the filename, scores and detection boxes without embedded images.

## How to read a scan

- **Sampling** uses up to 64 frames spread across the video when its frame count is available. The preview plays these samples in sequence. Use the score timeline to jump to a frame or select the peak frame mean. Gray marks indicate samples without faces. If fewer than one in four samples contains a face, a coverage warning appears. This is a review reminder and does not change the model score.
- **Detection** uses MTCNN. Faces smaller than 30 pixels or with detection scores below 0.85 are skipped. Face numbers refer only to the current frame.
- **Classification** uses EfficientNetV2-S with 300 × 300 RGB inputs. The manipulation score is the mean of all accepted face scores. A mean of at least 0.5 flags possible manipulation. If no faces qualify, the result is inconclusive and the score is null.
- **Limitations** include missed brief edits, poor lighting and scores from multiple people averaging together. Treat the result as a reason to review the source. It cannot establish authenticity or identify who made an edit.

## Train and evaluate

Place labeled videos under `dataset/DFDC_Dataset/Real/` and `dataset/DFDC_Dataset/Fake/`. Use distinct video filenames. Back up any existing checkpoint and matching split manifest before training. The first training run may download pretrained backbone weights.

```bash
python src/extract_faces.py
python src/train.py
python evaluate_model.py
```

Skip extraction if you already have `processed_data/train/real/` and `processed_data/train/fake/` populated with crops named `<video>_f<frame>_face<index>.jpg` or `<video>_frame_<frame>.jpg`. Adjust model settings in [src/config.py](src/config.py) and training options in [src/train.py](src/train.py).

The training script holds out 15% of video IDs by default. Crops from the same video stay together. Validation uses deterministic transforms. The best checkpoint is paired with `models/best_deepfake_model.split.json`, which records the validation IDs, a digest of crop paths and the checkpoint checksum. Evaluation checks this file before writing `models/evaluation_results.json`. Legacy checkpoints without a manifest still support inference.

These are validation metrics for model selection. To measure generalization, use an independent test set and keep related originals, edited copies and identities together. The filename grouping cannot infer these relationships or detect changed crop contents under identical names.

## API and checks

The [interactive API docs](http://127.0.0.1:8000/docs) cover `GET /api/status` and `POST /api/analyze`. Send a multipart field named `file`. Video results list detections in `frames` with frame indices and timestamps. The separate desktop viewer, `python src/predict.py --video path/to/video.mp4`, uses Tk and processes every frame until the video ends or you press Q.

Run the tests without a dataset or trained model.

```bash
python -m pip install -r requirements-dev.txt
python -m unittest discover -s tests -v
```
