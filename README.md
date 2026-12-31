---
title: ISL Alphabet Recognizer
emoji: 🤟
colorFrom: blue
colorTo: green
sdk: docker
app_port: 7860
---

# ISL Alphabet Recognizer

A camera-based Indian Sign Language (ISL) alphabet recognizer built with Flask,
OpenCV, PyTorch transfer learning and ONNX Runtime. It is a **fingerspelling
demonstrator**, not a continuous word- or sentence-level ISL translator.

![Local ISL app interface with camera off](docs/app-demo.jpg)

*Actual local application screenshot (camera off, no recognition result implied).*

## Run the existing model locally

Prerequisites: Python 3.12 (matching the Dockerfile), Git, and [Git LFS](https://git-lfs.com/).
The pretrained ONNX weights are stored in Git LFS (~6.2 MB), not as an ordinary Git file.
No GPU, API key, external inference service or training dataset is needed to run the existing model.

```bash
git lfs install
git clone https://github.com/Hafiz-alt/Sign-Language-Translator.git
cd Sign-Language-Translator
git lfs pull
python -m venv .venv
```

Activate the environment with `.venv\Scripts\Activate.ps1` on Windows PowerShell
or `source .venv/bin/activate` on macOS/Linux, then:

```bash
python -m pip install -r requirements.txt
python app.py
```

Open <http://127.0.0.1:7860>, select **Launch App**, and allow camera access when
prompted. Keep the hand(s) inside the guide box, hold the supported pose until
confirmed, then briefly release to a neutral pose. The app sends the camera crop
from the browser to the Flask server for inference. When using a hosted copy,
only grant camera access if you trust the server. Collection mode is disabled by
default and intended only for local data collection.

If the model fails to load, check that `isl_model.onnx` is ~6.2 MB rather than a
small Git LFS text pointer, and run `git lfs pull` from the cloned repository.

## Architecture and safeguards

```mermaid
flowchart LR
    A[Webcam guide-box crop] --> B[Flask /predict_frame]
    B --> C[OpenCV resize and RGB normalization]
    C --> D[MobileNetV3-small ONNX model]
    D --> E[Confidence and margin gate]
    E --> F[Browser stable-frame confirmation]
    F --> G[Spelled text]
```

- Inference runs on CPU with ONNX Runtime, using a 224 × 224 RGB input and
  ImageNet mean/std normalization. Labels contain the 26 letters plus `no_sign`.
- Low-confidence or ambiguous frames are rejected instead of written as text.
  Defaults: 0.70 top-class confidence and 0.15 top-two probability margin.
- The UI requires three stable accepted frames to append a letter and two
  rejected/no-sign frames before accepting another. This reduces duplicate letters;
  it does not guarantee correct recognition.
- Training uses a MobileNetV3-small backbone with transfer learning and ONNX export.

## Reproduce smoke checks

After the local setup above:

```bash
python -m unittest discover -s tests -v
```

The tests cover model input/output and labels, controlled confidence/margin
checks, the real Flask homepage and prediction endpoint, disabled collection
mode, and real ONNX inference on three uniform blank JPEG frames. They do not
require a camera. These are functional regression tests, **not** a benchmark of
recognition accuracy with human signers.

Verified locally on 31 Dec 2026: **7 tests passed** with the bundled model on
Linux x86-64 / Python 3.12.16, ONNX Runtime 1.32.0, OpenCV headless 5.1.0.95,
NumPy 2.6.0 and Flask 3.1.3. The homepage and Launch App control were also
verified in a local Chromium session; the interface opened with camera off and
no JavaScript exceptions.

## Prepare and train (optional)

The dataset is not included in Git. Obtain a permitted labeled data source of
segmented light hands on nearly black backgrounds; organize JPEG source images
as `dataset/a/`, `dataset/b/`, …, `dataset/z/`. The default preparation settings
require at least 430 source images per letter (350 training + 80 validation).
`prepare_dataset.py` creates synthetic backgrounds and an explicit `no_sign`
class. **It replaces the existing output directory** (`prepared_dataset/` by
default), so choose a separate output path if you need to preserve earlier data.

```bash
python -m pip install -r requirements-dev.txt
# Install a compatible torch / torchvision pair for your host using the official guide.
python prepare_dataset.py
python train.py --epochs 8
```

See the [PyTorch installation guide](https://pytorch.org/get-started/locally/) for
CPU or CUDA-specific install commands. The training script uses CUDA if available
and CPU otherwise. It saves new model weights and class labels, replacing the
bundled files unless alternative `--output` / `--labels` paths are supplied.

For optional webcam collection, use the following from PowerShell:

```powershell
$env:ISL_COLLECTION_MODE="1"
python app.py
```

Or in a POSIX shell: `ISL_COLLECTION_MODE=1 python app.py`. The UI captures
labeled crops into `dataset/<label>/`. Raw webcam crops and `dataset/no_sign/`
require a dedicated dataset integration/preprocessing step; the current
compositing script is designed for segmented dark-background source images and
generates its own synthetic `no_sign` class. Keep raw webcam material separate
from source images before running preparation. Use diverse consenting signers,
poses, neutral frames, backgrounds and lighting to improve future training.

## Evaluate

After preparing the dataset and installing the development requirements:

```bash
python plot_confusion_matrix.py
```

This evaluates raw model argmax predictions on `prepared_dataset/validation/`,
prints measured validation accuracy and a classification report, and writes
`confusion_matrix.png`. `plot_quick_cm.py` invokes the same evaluation. No verified
accuracy figure is provided here because the original evaluation data is not
included. Alphabet validation source images are separate from alphabet training
images, but the current synthetic `no_sign` validation examples can reuse
training sources. Independent held-out webcam data from unseen signers and tests
of the confidence gate are needed before claiming real-world reliability.

## Limitations and roadmap

- Supports only the trained alphabet labels, with the quality of individual pose
  recognition depending on camera conditions and training data.
- Does not model motion, context, grammar, words or sentence-level ISL.
- Current smoke checks use synthetic blank frames; they do not validate accuracy,
  signer diversity, accessibility outcomes or live webcam performance.
- Future work: independently held-out webcam data and labeled video/landmark
  sequences for motion, neutral transitions, words and phrases.
