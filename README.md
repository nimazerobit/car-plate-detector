# Iranian License Plate Detector

Detect Iranian license plates in vehicle photos and read their characters. A YOLO26n model locates the plate, then a YOLO26s model reads the digits, letters, and symbols in the crop. Run both stages in the browser or use the Python commands on individual images.

## Try the browser demo

Choose **Car 1** to try plate detection and character recognition together, or **Plate crop** to try the character reader on its own. You can also select an image from your device or capture a photo with your camera. The demo shows detection boxes, character confidence scores, and the registration when it can assemble one. Use **Download image** to save the annotated result.

To try it locally, install Python 3.12 and Node.js 24, then run these commands from the repository root. Use `python3` if that is how your system invokes Python.

```sh
npm ci --prefix web --ignore-scripts
python -m http.server 8000 --bind 127.0.0.1
```

Open the demo in your browser. [Local demo](http://127.0.0.1:8000/web/)

The hosted demo will be available after the first successful deployment. [GitHub Pages demo](https://nimazerobit.github.io/car-plate-detector/)

## Run your first example in Python

Clone the repository with Git and run the sample with Python 3.12. The commands use local weights and require no API key.

```sh
git clone https://github.com/nimazerobit/car-plate-detector.git
cd car-plate-detector
```

Use the commands for your operating system to install dependencies and run both stages.

**Windows PowerShell**

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m plate_recognition.detect_plates web/samples/car_sample_1.jpg --output-dir outputs
.\.venv\Scripts\python.exe -m plate_recognition.read_characters outputs/car_sample_1_plate_1.jpg --output outputs/characters.jpg
```

**macOS or Linux**

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m plate_recognition.detect_plates web/samples/car_sample_1.jpg --output-dir outputs
python -m plate_recognition.read_characters outputs/car_sample_1_plate_1.jpg --output outputs/characters.jpg
```

`detect_plates` saves an aligned JPEG crop for each plate it finds. `read_characters` draws boxes and class labels on a crop and saves the result to `outputs/characters.jpg`. To start with an image you already cropped, pass it directly to `read_characters`.

Both commands accept `--model` to use a different local weights file and `--conf` to set the minimum confidence. Run either command with `--help` for all options.

## Models

Both models were trained with an image size of 800. The browser uses the ONNX exports for both stages. The Python commands use ONNX for plate detection and PyTorch for character recognition by default.

| Model | Purpose | PyTorch | ONNX |
| --- | --- | --- | --- |
| YOLO26n | Find license plates | [best.pt](runs/detect/license_plate_yolo/weights/best.pt) | [best.onnx](runs/detect/license_plate_yolo/weights/best.onnx) |
| YOLO26s | Read characters in a plate crop | [best.pt](runs/detect/plate_character_yolo/weights/best.pt) | [best.onnx](runs/detect/plate_character_yolo/weights/best.onnx) |

The character reader supports 37 classes, covering the digits `0–9` and these 27 letter and symbol codes.

```text
AA AW BB DD DP FF GG GH HH JJ KK LL ML MM NN PP SD SE SH SI SS TA TS TT VV YY ZZ
```

### Validation results

| Model | Best epoch | Precision | Recall | mAP@50 | mAP@50–95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Plate detector | 104 | 99.86% | 100.00% | 99.50% | 76.01% |
| Character reader | 158 | 99.09% | 98.60% | 98.96% | 86.16% |

![Validation examples showing character boxes and confidence scores on Iranian plate crops](runs/detect/plate_character_yolo/val_batch0_pred.jpg)

## Datasets and attribution

<<<<<<< HEAD
- Plate detector training used `zahra-bubwt/drhoseinpur`, version 1, on Roboflow.
- Character reader training used Iranian Plate Character on Roboflow. [Iranian Plate Character dataset](https://universe.roboflow.com/nima-osybd/iranian-plate-character)
=======
- Plate detector training used the Roboflow `zahra-bubwt/drhoseinpur` dataset, version 1.
- Character reader training used [**Iranian Plate Character**](https://universe.roboflow.com/nima-osybd/iranian-plate-character) on Roboflow.
>>>>>>> 813c3aedd29ab96cb748892656d96b39e97a61a1
