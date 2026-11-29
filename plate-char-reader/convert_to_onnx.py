from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ultralytics import YOLO

from plate_recognition.models import CHARACTER_READER


if __name__ == "__main__":
    checkpoint = CHARACTER_READER.weights_dir / "best.pt"
    if not checkpoint.is_file():
        raise SystemExit(f"Local training checkpoint not found: {checkpoint}")

    model = YOLO(checkpoint)
    model.export(format="onnx", imgsz=800, opset=17, simplify=False)
