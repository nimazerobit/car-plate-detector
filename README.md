# Iranian License Plate Detector

[![Hugging Face Models](https://img.shields.io/badge/Hugging%20Face-Models-FFD21E?logo=huggingface&logoColor=FFD21E)](https://huggingface.co/nimazerobit/iranian-license-plate-yolo26)

Find Iranian license plates in vehicle photos and label the individual characters. The plate detector finds, crops, and straightens each plate. The character reader takes a cropped plate and saves an image with a box and label around each digit or letter code.

## Run your first example

You’ll need Git, Python 3.12, and an internet connection for installation and the first model download. The example runs on a CPU. You can use the public models without an account.

### 1. Download the project

Open a terminal and run these commands.

```shell
git clone https://github.com/nimazerobit/car-plate-detector.git
cd car-plate-detector
```

### 2. Install the dependencies

On Windows, run these commands in PowerShell. The virtual environment keeps the project’s packages separate from your other Python projects.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

On macOS or Linux, use these commands instead.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

If PowerShell blocks activation, use `.\.venv\Scripts\python.exe` in place of `python` in the remaining commands, including the dependency install.

### 3. Detect a plate and read its characters

Start with the included sample car photo. The first command saves the plate crop. The second command reads that crop.

```shell
python -m plate_recognition.detect_plates hf-space/samples/car_sample_1.jpg
python -m plate_recognition.read_characters plate-detector/outputs/car_sample_1_plate_1.jpg
```

Open `plate-char-reader/outputs/character_predictions.jpg` to see the result. When there are several plates, the detector saves a numbered crop for each one. The first run downloads the required weights from Hugging Face and stores them in the local cache.

## Try your own photo

Replace the sample path in the first command with your image path. Use quotes around paths that contain spaces. Pass the crop saved by the detector to the second command. If you already have a close-up of a plate, run `read_characters` directly on that image.

If the detector reports `No plates were detected`, try a photo where the plate occupies more of the frame. Run either command with `--help` to see output options, the `--conf` confidence threshold, and the `--model` option for an existing local weights file.

## Models and validation results

The model files are hosted on [Hugging Face](https://huggingface.co/nimazerobit/iranian-license-plate-yolo26) in PyTorch (`.pt`) and ONNX (`.onnx`) formats. The Python commands use the corresponding weights in `runs/detect/` when they are available.

| Model | Hub folder | Training size | Best epoch | Precision | Recall | mAP@50 | mAP@50–95 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Plate detector (`yolo26n`) | `plate_detector/` | 800 | 104 | 99.86% | 100.00% | 99.50% | 76.01% |
| Character reader (`yolo26s`) | `plate_character_yolo/` | 800 | 158 | 99.09% | 98.60% | 98.96% | 86.16% |

The character model recognizes 37 classes, including digits `0–9` and 27 Iranian letter and symbol codes. The [Hugging Face model card](https://huggingface.co/nimazerobit/iranian-license-plate-yolo26) lists the codes and weight files.

## Project files

| Path | What you’ll find |
| --- | --- |
| `plate_recognition/` | Python commands for detecting plates, reading characters, and loading models |
| `plate-detector/` | Plate detector training and ONNX export |
| `plate-char-reader/` | Character reader training and ONNX export |
| `hf-space/` | Browser demo source and sample photos |
| `hf-model/` | Hugging Face model card |
| `scripts/` | Hugging Face publishing commands |
| `dataset/`, `runs/` | Local datasets and training outputs, ignored by Git |

## Train or export a model

The training scripts check for `dataset/<stage>/data.yaml`. If you want the scripts to download the datasets from Roboflow, copy `.env.example` to `.env` and set `ROBOFLOW_API_KEY`. The [Iranian Plate Character dataset](https://universe.roboflow.com/nima-osybd/iranian-plate-character/dataset/dataset) is used for the character reader.

```shell
python plate-detector/train.py
python plate-char-reader/train.py
```

The default training runs are `runs/detect/license_plate_yolo/` and `runs/detect/plate_character_yolo/`. Ultralytics adds a suffix when a run directory already exists. Each export script reads `weights/best.pt` from the default run and saves `best.onnx` beside it.

```shell
python plate-detector/convert_to_onnx.py
python plate-char-reader/convert_to_onnx.py
```

## Publish model weights

Maintainers with write access to the Hugging Face repository can publish both models and the model card in a single commit. Run these commands with the virtual environment active and both model formats in the default run folders.

```shell
hf auth login
python -m scripts.publish_model
```
