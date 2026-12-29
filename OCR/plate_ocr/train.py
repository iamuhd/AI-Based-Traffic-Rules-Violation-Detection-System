"""Train the YOLO plate detector from a dataset YAML or YOLO-format ZIP."""

from pathlib import Path
import zipfile


def _extract_dataset(archive, destination):
    destination = destination.resolve()
    with zipfile.ZipFile(archive) as zipped:
        for member in zipped.infolist():
            target = (destination / member.filename).resolve()
            if target != destination and destination not in target.parents:
                raise ValueError(f"Unsafe dataset archive path: {member.filename}")
        zipped.extractall(destination)


def train_plate_detector(
    dataset,
    project="runs",
    name="plate",
    epochs=50,
    image_size=640,
    base_model="yolov8n.pt",
):
    """Train and return the resulting ``best.pt`` model path."""
    dataset_path = Path(dataset)
    project_path = Path(project)
    if dataset_path.suffix.lower() == ".zip":
        extraction_dir = project_path / "datasets" / name
        extraction_dir.mkdir(parents=True, exist_ok=True)
        _extract_dataset(dataset_path, extraction_dir)
        yaml_files = sorted(extraction_dir.rglob("data.yaml"))
        if len(yaml_files) != 1:
            raise ValueError(
                f"Expected exactly one data.yaml in {dataset_path}, found {len(yaml_files)}"
            )
        data_yaml = yaml_files[0]
    else:
        data_yaml = dataset_path
        if not data_yaml.is_file():
            raise FileNotFoundError(f"Dataset YAML does not exist: {data_yaml}")

    if epochs < 1 or image_size < 1:
        raise ValueError("epochs and image_size must be positive")

    from ultralytics import YOLO

    model = YOLO(base_model)
    model.train(
        data=str(data_yaml),
        epochs=epochs,
        imgsz=image_size,
        project=str(project_path),
        name=name,
        exist_ok=True,
    )
    model_path = project_path / name / "weights" / "best.pt"
    if not model_path.is_file():
        raise FileNotFoundError(f"Training completed without producing {model_path}")
    return model_path
