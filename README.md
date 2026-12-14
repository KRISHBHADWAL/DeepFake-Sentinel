# DeepFake Sentinel

DeepFake Sentinel is a local web app for checking images and videos for signs of face manipulation. Upload a file to see annotated faces, individual scores and an overall prediction. For videos, the browser also shows sampled frames and a preview with detection boxes.

## How it works

1. FastAPI accepts a file at `POST /api/analyze`. OpenCV reads the image or samples up to 64 video frames.
2. MTCNN locates faces. A PyTorch EfficientNetV2-S classifier (`tf_efficientnetv2_s`) scores each detected face.
3. The app averages the scores across detections and labels the result `FAKE` at 0.5 or above. The score estimates how closely the input resembles manipulated examples from training.

## Run locally

Use Python 3.10 or later in an isolated environment. From the repository root, install the dependencies.

```bash
conda create -n deepfake python=3.10
conda activate deepfake
python -m pip install -r requirements.txt
```

**Trained weights are required for meaningful results.** Place a trusted EfficientNetV2-S checkpoint at `models/best_deepfake_model.pth` or train one using the steps below. The repository excludes weights, source media and extracted faces.

```bash
python app.py
```

Open [the web app](http://127.0.0.1:8000) and check [the model status](http://127.0.0.1:8000/api/status). Verify that both `weights_found` and `model_loaded` are true. If the checkpoint is missing, the server can still start with random weights. Disregard any predictions from that session.

## Train a model

Use labeled videos in `dataset/DFDC_Dataset/Real/` and `dataset/DFDC_Dataset/Fake/`. Run the following commands from the repository root. If you already have face crops in `processed_data/train/real/` and `processed_data/train/fake/`, skip the extraction command.

```bash
cd src
python extract_faces.py
python train.py
cd ..
```

Training writes the best checkpoint to `models/best_deepfake_model.pth`. Back up any existing checkpoint before training. The separate `src/predict.py` command uses EfficientNet-B4 and requires different weights.

## Interpreting results

- If no face is found, the app scores the whole image. For a video with no detected faces it returns 0.5 and displays `FAKE`. Treat that video result as inconclusive.
- Video face IDs follow the detection order within each frame. Different people can share an ID across frames.
- Training and evaluation use 300 × 300 inputs. The web app uses 224 × 224 inputs. Some interface labels still refer to the older B4 model.
- `python evaluate_model.py` creates a new split of face crops. Training does not save its split, so evaluation may include training examples. For a reliable estimate on unseen videos, keep all crops from each source video together and reserve separate videos for testing.
