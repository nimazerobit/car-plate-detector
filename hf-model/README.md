---
license: cc-by-4.0
tags:
- yolo
- ultralytics
- object-detection
- license-plate-detection
- alpr
- anpr
- ocr
- onnx
- iranian-license-plate
pipeline_tag: object-detection
library_name: ultralytics
language:
- fa
---

# Iranian License Plate Detection and Character Recognition

Use the YOLO26n plate detector on a vehicle image, then use the YOLO26s character reader on the resulting plate crop. The character reader detects digits and Iranian letter or symbol codes. Both models have PyTorch and ONNX weights.

| Model | PyTorch | ONNX |
| --- | --- | --- |
| Plate detector | `plate_detector/best.pt` | `plate_detector/best.onnx` |
| Character reader | `plate_character_yolo/best.pt` | `plate_character_yolo/best.onnx` |

## Quick start

To run both steps on the included car photo, follow the [GitHub quick start](https://github.com/nimazerobit/car-plate-detector#run-your-first-example). For a plate image you have already cropped, install `ultralytics` and `huggingface-hub`, then pass that image to the character reader.

```python
from huggingface_hub import hf_hub_download
from ultralytics import YOLO

weights = hf_hub_download(
    repo_id="nimazerobit/iranian-license-plate-yolo26",
    filename="plate_character_yolo/best.pt",
)
model = YOLO(weights, task="detect")
result = model.predict("cropped_plate.jpg", conf=0.25)[0]
result.save(filename="characters.jpg")
```

## Validation results

These metrics come from the best checkpoints. Both models were trained with an image size of 800.

| Model | Best epoch | Precision | Recall | mAP@50 | mAP@50–95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Plate detector (`yolo26n`) | 104 | 99.86% | 100.00% | 99.50% | 76.01% |
| Character reader (`yolo26s`) | 158 | 99.09% | 98.60% | 98.96% | 86.16% |

The character reader completed 208 epochs. Its class labels cover the ten digits `0–9` and these 27 letter and symbol codes.

```text
AA AW BB DD DP FF GG GH HH JJ KK LL ML MM NN PP SD SE SH SI SS TA TS TT VV YY ZZ
```

## Datasets and attribution

- Plate detector training used the Roboflow `zahra-bubwt/drhoseinpur` dataset, version 1.
- Character reader training used [Iranian Plate Character](https://universe.roboflow.com/nima-osybd/iranian-plate-character/dataset/dataset) on Roboflow.

The model repository uses CC BY 4.0. Please credit the model and dataset authors when reusing the weights. The [earlier model card](https://huggingface.co/nimazerobit/iranian-license-plate-yolo26/blob/97c209a1b96fbdbd5643790a54e86fcecf539516/README.md) documents the 30-class weights still used by older clients.
