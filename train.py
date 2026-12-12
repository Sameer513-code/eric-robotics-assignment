import shutil
from pathlib import Path
import pandas as pd
from ultralytics import YOLO

import config
from data_utils import download_and_extract_dataset, update_data_yaml

DRIVE_RUNS_DIR = config.DRIVE_OUTPUT_DIR / "runs"
DRIVE_RUNS_DIR.mkdir(parents=True, exist_ok=True)


def train_and_validate(
    weights_name: str,
    imgsz: int,
    epochs: int = config.EPOCHS,
) -> dict:
    """Train with per-epoch Google Drive checkpoints and automatic mid-run resume."""
    model_stem = Path(weights_name).stem
    run_name = f"{model_stem}_img{imgsz}_ep{epochs}"
    batch_size = config.BATCH_SIZE_640 if imgsz <= 640 else config.BATCH_SIZE_960

    drive_best = config.WEIGHTS_DIR / f"{run_name}_best.pt"
    run_weights_dir = DRIVE_RUNS_DIR / run_name / "weights"
    drive_run_best = run_weights_dir / "best.pt"
    drive_run_last = run_weights_dir / "last.pt"

    if drive_best.exists():
        print(f"\n[SKIP] Completed checkpoint already on Drive: {drive_best}")
    elif drive_run_best.exists() and not drive_run_last.exists():
        shutil.copy2(drive_run_best, drive_best)
        print(f"\n[SKIP] Copied completed checkpoint to Drive weights: {drive_best}")
    else:
        print("\n" + "=" * 80)
        if drive_run_last.exists():
            print(f"RESUMING FROM EPOCH CHECKPOINT: {drive_run_last}")
            print("=" * 80)
            model = YOLO(str(drive_run_last))
            model.train(resume=True)
        else:
            print(f"STARTING NEW RUN (SAVING EVERY EPOCH TO DRIVE): {run_name}")
            print("=" * 80)
            model = YOLO(weights_name)
            model.train(
                data=str(config.DATA_YAML_PATH),
                epochs=epochs,
                imgsz=imgsz,
                batch=batch_size,
                device=config.DEVICE,
                workers=config.WORKERS,
                seed=config.SEED,
                project=str(DRIVE_RUNS_DIR),
                name=run_name,
                exist_ok=True,
                patience=15,
                save=True,
                save_period=1,
            )

        if drive_run_best.exists():
            shutil.copy2(drive_run_best, drive_best)
            print(f"Saved final best checkpoint to Google Drive: {drive_best}")

    best_model = YOLO(str(drive_best))
    val_metrics = best_model.val(
        data=str(config.DATA_YAML_PATH),
        imgsz=imgsz,
        split="val",
        device=config.DEVICE,
    )

    return {
        "run_name": run_name,
        "backbone": model_stem,
        "imgsz": imgsz,
        "epochs": epochs,
        "weights_path": str(drive_best),
        "mAP50": round(float(val_metrics.box.map50), 4),
        "mAP50_95": round(float(val_metrics.box.map), 4),
        "per_class_AP50": str({best_model.names[i]: round(float(ap), 4) for i, ap in enumerate(val_metrics.box.ap50)}),
    }


def run_training_experiments(
    models: list[str] = config.MODELS_TO_TRAIN,
    img_sizes: list[int] = config.IMAGE_SIZES,
    epochs: int = config.EPOCHS,
) -> pd.DataFrame:
    download_and_extract_dataset()
    update_data_yaml()
    records = [train_and_validate(w, sz, epochs) for w in models for sz in img_sizes]
    df_summary = pd.DataFrame(records)
    df_summary.to_csv(config.RESULTS_DIR / "training_metrics.csv", index=False)
    with open(config.RESULTS_DIR / "training_metrics.md", "w", encoding="utf-8") as f:
        f.write("# YOLO Training & Resolution Comparison (640 vs 960)\n\n")
        f.write(df_summary.to_markdown(index=False) + "\n")
    print("\n" + df_summary.to_markdown(index=False))
    return df_summary


if __name__ == "__main__":
    run_training_experiments()
