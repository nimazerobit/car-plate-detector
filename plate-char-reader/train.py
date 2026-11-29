import os
import torch
import yaml
from pathlib import Path
from getpass import getpass
from dotenv import load_dotenv
from roboflow import Roboflow
from ultralytics import YOLO

load_dotenv()
load_dotenv(Path(__file__).resolve().parent.parent / ".env")

def main():
    repository_root = Path(__file__).resolve().parent.parent
    dataset_dir = repository_root / "dataset" / "plate-char-reader"
    data_yaml = dataset_dir / "data.yaml"

    # Export dataset without generating a Roboflow version
    if not data_yaml.is_file():
        api_key = os.getenv("ROBOFLOW_API_KEY")

        if not api_key:
            api_key = getpass("Please enter your Roboflow API Key: ")

        workspace_id = "nima-osybd"
        project_id = "iranian-plate-character"

        rf = Roboflow(api_key=api_key)
        workspace = rf.workspace(workspace_id)

        dataset_dir.mkdir(parents=True, exist_ok=True)

        print("Exporting original annotated images...")

        export_path = workspace.search_export(
            query="split:train OR split:valid OR split:test",
            format="yolo26",
            dataset=project_id,
            location=str(dataset_dir),
            extract_zip=True
        )

        data_yaml = Path(export_path) / "data.yaml"

    else:
        print("Using existing local dataset.")

    # Validate dataset configuration
    if not data_yaml.is_file():
        raise FileNotFoundError(
            f"Dataset configuration not found: {data_yaml}"
        )

    with open(data_yaml, "r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    if not config.get("train") or not config.get("val"):
        raise ValueError(
            "Dataset requires separate training and validation splits."
        )

    print(f"Dataset: {data_yaml}")
    print(f"Number of classes: {len(config['names'])}")

    # Select training device
    device = 0 if torch.cuda.is_available() else "cpu"

    print(f"Starting character detector training on device: {device}")

    model = YOLO("yolo26s.pt")

    results = model.train(
        data=str(data_yaml),
        project=str(repository_root / "runs/detect"),
        epochs=250,
        imgsz=800,
        batch=-1 if device == 0 else 8,
        device=device,
        name="plate_character_yolo",
        plots=True,
        patience=50,
        workers=4,
        rect=True,
        cos_lr=True,

        # OCR essential augmentations
        fliplr=0.0,
        flipud=0.0,
        mosaic=0.0,
        erasing=0.0,

        # Loss balance for fine-grained character detection
        cls=0.5,
        box=7.5
    )


if __name__ == "__main__":
    main()
