from __future__ import annotations

import argparse
import csv
import json
import shutil
from pathlib import Path
from typing import Any

from ultralytics import YOLO


REPORT_DEFAULTS = {
    "model": "yolov8n.pt",  # nano - nhẹ nhất, phù hợp CPU yếu
    "imgsz": 320,           # giảm từ 640 -> 320, tiết kiệm RAM 4x
    "epochs": 2,
    "batch": 4,             # giảm từ 32 -> 4, tránh bị kill process
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Train plate detector following Nhom 8 report flow "
            "(Transfer Learning YOLOv8m, imgsz=640, epochs=30, batch=32)."
        )
    )
    parser.add_argument("--data", type=str, default="LP_decetion.yaml", help="Dataset YAML path.")
    parser.add_argument("--model", type=str, default=REPORT_DEFAULTS["model"], help="YOLO pretrained weight.")
    parser.add_argument("--imgsz", type=int, default=REPORT_DEFAULTS["imgsz"], help="Image size.")
    parser.add_argument("--epochs", type=int, default=REPORT_DEFAULTS["epochs"], help="Epochs.")
    parser.add_argument("--batch", type=int, default=REPORT_DEFAULTS["batch"], help="Target batch size.")
    parser.add_argument("--workers", type=int, default=0, help="Dataloader workers.")
    parser.add_argument("--name", type=str, default="model_detect_plate", help="Run name.")
    parser.add_argument("--project", type=str, default=None, help="Run project directory.")
    parser.add_argument("--device", type=str, default="cpu", help="Device: cpu, 0, 0,1...")
    parser.add_argument("--patience", type=int, default=10, help="Early stop patience.")  # giảm từ 100 -> 10
    parser.add_argument("--copy-best-to", type=str, default="model_detect_plate.pt", help="Copy best/last weights to this path.")
    parser.add_argument("--summary-name", type=str, default="training_summary.json", help="Summary JSON file name.")
    parser.add_argument("--strict-report", action="store_true", help="Force exact report batch (no fallback).")
    parser.add_argument("--batch-candidates", type=str, default="4,2,1", help="Fallback batch list.")  # giảm từ 32,16,8,4
    parser.add_argument("--clean-run-dir", action="store_true", help="Delete old run dir before training.")
    parser.add_argument("--no-resume", action="store_true", help="Disable resume if last checkpoint exists.")
    parser.add_argument("--skip-val", action="store_true", help="Skip validation after training.")
    parser.add_argument("--status-only", action="store_true", help="Only print current run status and exit.")
    parser.add_argument("--verbose", action="store_true", help="Enable verbose ultralytics logging.")
    return parser.parse_args()


def parse_batch_candidates(candidates_raw: str, requested_batch: int) -> list[int]:
    values: list[int] = []
    for part in candidates_raw.split(","):
        chunk = part.strip()
        if not chunk:
            continue
        if not chunk.isdigit():
            raise ValueError(f"Invalid batch value: {chunk}")
        value = int(chunk)
        if value < 1:
            raise ValueError(f"Batch size must be >= 1, got: {value}")
        values.append(value)

    if requested_batch not in values:
        values.insert(0, requested_batch)

    dedup: list[int] = []
    for value in values:
        if value not in dedup:
            dedup.append(value)
    return dedup


def resolve_default_run_dir(project: str | None, name: str) -> Path:
    if project:
        return Path(project) / name
    return Path("runs") / "detect" / name


def resolve_data_path(raw_path: str) -> Path:
    candidate = Path(raw_path)
    if candidate.exists():
        return candidate

    # Support common typo variants used across project/report.
    alternatives = []
    if raw_path == "LP_detection.yaml":
        alternatives.append(Path("LP_decetion.yaml"))
    elif raw_path == "LP_decetion.yaml":
        alternatives.append(Path("LP_detection.yaml"))

    for alt in alternatives:
        if alt.exists():
            print(f"[WARN] Data file not found: {candidate}. Using: {alt}")
            return alt

    raise FileNotFoundError(f"Dataset YAML not found: {candidate}")


def infer_batch_from_args_yaml(run_dir: Path, fallback_batch: int) -> int:
    args_yaml = run_dir / "args.yaml"
    if not args_yaml.exists():
        return fallback_batch

    for line in args_yaml.read_text(encoding="utf-8", errors="ignore").splitlines():
        if line.strip().startswith("batch:"):
            value = line.split(":", 1)[1].strip()
            if value.isdigit():
                return int(value)
    return fallback_batch


def resolve_weights_path(run_dir: Path) -> Path:
    best = run_dir / "weights" / "best.pt"
    if best.exists():
        return best
    last = run_dir / "weights" / "last.pt"
    if last.exists():
        return last
    raise FileNotFoundError(f"No weights found under: {run_dir / 'weights'}")


def extract_metrics(metrics_obj: Any) -> dict[str, float]:
    summary: dict[str, float] = {}
    box = getattr(metrics_obj, "box", None)
    if box is not None:
        for attr_name in ("map", "map50", "map75", "mp", "mr"):
            value = getattr(box, attr_name, None)
            if isinstance(value, (int, float)):
                summary[attr_name] = float(value)

    fitness = getattr(metrics_obj, "fitness", None)
    if isinstance(fitness, (int, float)):
        summary["fitness"] = float(fitness)
    return summary


def run_validation(weights_path: Path, args: argparse.Namespace, used_batch: int, data_path: Path) -> dict[str, float]:
    model = YOLO(str(weights_path))
    metrics = model.val(
        data=str(data_path),
        imgsz=args.imgsz,
        batch=used_batch,
        workers=args.workers,
        device=args.device,
    )
    return extract_metrics(metrics)


def save_summary(
    run_dir: Path,
    args: argparse.Namespace,
    used_batch: int,
    weights_path: Path,
    metrics: dict[str, float],
    resumed: bool,
) -> Path:
    payload = {
        "flow": "Nhom 8 report flow",
        "run_dir": str(run_dir.resolve()),
        "data": str(Path(args.data).resolve()) if Path(args.data).exists() else args.data,
        "model": args.model,
        "imgsz": args.imgsz,
        "epochs": args.epochs,
        "requested_batch": args.batch,
        "used_batch": used_batch,
        "device": args.device,
        "strict_report": args.strict_report,
        "resumed": resumed,
        "weights_path": str(weights_path.resolve()),
        "metrics": metrics,
    }
    out_path = run_dir / args.summary_name
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return out_path


def read_status_from_results(run_dir: Path) -> dict[str, str] | None:
    results_file = run_dir / "results.csv"
    if not results_file.exists():
        return None

    with results_file.open("r", encoding="utf-8", errors="ignore", newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    if not rows:
        return None

    last = rows[-1]
    epoch_val = last.get("epoch", "?")
    map50 = last.get("metrics/mAP50(B)", "?")
    map95 = last.get("metrics/mAP50-95(B)", "?")
    return {
        "epoch": epoch_val,
        "mAP50": map50,
        "mAP50-95": map95,
    }


def print_status(run_dir: Path) -> None:
    print(f"[STATUS] Run dir: {run_dir}")
    weights_dir = run_dir / "weights"
    best = weights_dir / "best.pt"
    last = weights_dir / "last.pt"
    print(f"[STATUS] best.pt: {'yes' if best.exists() else 'no'}")
    print(f"[STATUS] last.pt: {'yes' if last.exists() else 'no'}")

    status = read_status_from_results(run_dir)
    if status is None:
        print("[STATUS] results.csv: not available yet")
        return

    print(f"[STATUS] Last epoch logged: {status['epoch']}")
    print(f"[STATUS] Last mAP50: {status['mAP50']}")
    print(f"[STATUS] Last mAP50-95: {status['mAP50-95']}")


def print_flow_banner(args: argparse.Namespace, data_path: Path, run_dir: Path) -> None:
    print("[FLOW] Nhom 8 report-aligned pipeline")
    print(f"[FLOW] Step 1 - Dataset config: {data_path}")
    print(
        "[FLOW] Step 2 - Hyperparameters: "
        f"model={args.model}, imgsz={args.imgsz}, epochs={args.epochs}, batch={args.batch}"
    )
    print("[FLOW] Step 3 - Transfer Learning training")
    print("[FLOW] Step 4 - Validation")
    print("[FLOW] Step 5 - Export trained model")
    print(f"[FLOW] Output run directory: {run_dir}")


def run_fresh_training(args: argparse.Namespace, data_path: Path, batch: int) -> Path:
    model = YOLO(args.model)
    model.train(
        data=str(data_path),
        imgsz=args.imgsz,
        epochs=args.epochs,
        batch=batch,
        workers=args.workers,
        name=args.name,
        project=args.project,
        device=args.device,
        patience=args.patience,
        exist_ok=True,
        verbose=args.verbose,
    )
    return Path(model.trainer.save_dir)


def train_with_strategy(args: argparse.Namespace, data_path: Path, run_dir: Path) -> tuple[Path, int, bool]:
    resumed = False
    used_batch = args.batch

    last_checkpoint = run_dir / "weights" / "last.pt"
    if (not args.no_resume) and last_checkpoint.exists() and (not args.clean_run_dir):
        print(f"[INFO] Resume detected from checkpoint: {last_checkpoint}")
        model = YOLO(str(last_checkpoint))
        model.train(resume=True)
        resumed = True
        used_batch = infer_batch_from_args_yaml(run_dir, args.batch)
        return run_dir, used_batch, resumed

    candidates = [args.batch]
    if not args.strict_report:
        candidates = parse_batch_candidates(args.batch_candidates, args.batch)

    last_error: Exception | None = None
    for candidate in candidates:
        try:
            print(f"[INFO] Train attempt with batch={candidate}")
            run_path = run_fresh_training(args, data_path, candidate)
            return run_path, candidate, resumed
        except Exception as exc:  # pragma: no cover - runtime-dependent failures
            last_error = exc
            print(f"[WARN] Training failed with batch={candidate}: {exc}")
            if args.strict_report:
                break

    if last_error is not None:
        raise RuntimeError("Training failed for all candidate batch sizes.") from last_error
    raise RuntimeError("Training failed for unknown reason.")


def copy_export_weights(weights_path: Path, copy_target_raw: str) -> Path:
    target = Path(copy_target_raw)
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(weights_path, target)
    return target


def main() -> None:
    args = parse_args()
    data_path = resolve_data_path(args.data)
    run_dir = resolve_default_run_dir(args.project, args.name)

    print_flow_banner(args, data_path, run_dir)

    if args.status_only:
        print_status(run_dir)
        return

    if args.clean_run_dir and run_dir.exists():
        print(f"[INFO] Removing old run dir: {run_dir}")
        shutil.rmtree(run_dir)

    run_dir, used_batch, resumed = train_with_strategy(args, data_path, run_dir)
    weights_path = resolve_weights_path(run_dir)

    metrics: dict[str, float] = {}
    if not args.skip_val:
        metrics = run_validation(weights_path, args, used_batch, data_path)

    export_path = copy_export_weights(weights_path, args.copy_best_to)
    summary_path = save_summary(run_dir, args, used_batch, weights_path, metrics, resumed)

    print(f"[INFO] Training completed. Run dir: {run_dir}")
    print(f"[INFO] Export model: {export_path}")
    print(f"[INFO] Summary file: {summary_path}")
    if metrics:
        print("[INFO] Validation metrics:")
        for key, value in metrics.items():
            print(f"  - {key}: {value:.6f}")


if __name__ == "__main__":
    main()
