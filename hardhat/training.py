import json
import os
import shutil

from .config import CLASSES, DATASET, RUNS, SEED


def head_scores(metrics):
    box = metrics.box
    indices = list(box.ap_class_index)
    if CLASSES["head"] not in indices:
        return {"head_ap50": 0.0, "head_ap50_95": 0.0, "head_recall": 0.0}
    _, recall, ap50, ap = box.class_result(indices.index(CLASSES["head"]))
    return {"head_ap50": float(ap50), "head_ap50_95": float(ap), "head_recall": float(recall)}


def train(args):
    import mlflow
    from ultralytics import YOLO, settings

    settings.update({"mlflow": False})
    if not DATASET.exists():
        raise SystemExit("Сначала выполни prepare.")
    manifest = json.loads(DATASET.with_name("split.json").read_text())
    if any(not split["boxes"]["head"] for split in manifest.values()):
        raise SystemExit("В каждой выборке нужны примеры класса head.")
    RUNS.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", (RUNS / "mlruns").as_uri()))
    mlflow.set_experiment("hard-hat-detection")

    with mlflow.start_run(run_name=args.name) as run:
        run_id = run.info.run_id
        output = RUNS / run_id
        initial = RUNS / "yolov8n.pt"
        if not initial.exists():
            from ultralytics.utils.downloads import attempt_download_asset
            attempt_download_asset(str(initial))
        model = YOLO(str(initial))
        config = dict(data=str(DATASET), epochs=args.epochs, imgsz=args.imgsz,
                      batch=args.batch, device=args.device, workers=0, seed=SEED,
                      project=str(output), name="train", plots=True, amp=False)
        mlflow.log_params({"model": "yolov8n.pt", "dataset": "andrewmvd/hard-hat-detection", **config})
        mlflow.log_artifact(str(DATASET.with_name("split.json")))
        best_ap = -1.0
        selected = output / "model.pt"

        def log_epoch(trainer):
            nonlocal best_ap
            scores = head_scores(trainer.validator.metrics)
            values = {**trainer.label_loss_items(trainer.tloss), **trainer.metrics, **scores}
            mlflow.log_metrics({key.replace("(B)", ""): float(value) for key, value in values.items()},
                               step=trainer.epoch)

            score = scores["head_ap50_95"]
            if score > best_ap:
                shutil.copyfile(trainer.last, selected)
                best_ap = score
                mlflow.set_tag("selected_epoch", trainer.epoch + 1)

        model.add_callback("on_model_save", log_epoch)
        model.train(**config)
        test = YOLO(str(selected)).val(data=str(DATASET), split="test", imgsz=args.imgsz,
                                      device=args.device, workers=0, batch=args.batch,
                                      project=str(output), name="test", plots=True)
        scores = {"validation_head_ap50_95": best_ap, **{
            "test_" + key.replace("(B)", ""): float(value)
            for key, value in {**test.results_dict, **head_scores(test)}.items()
        }}
        mlflow.log_metrics(scores)
        for name in ("args.yaml", "results.csv", "results.png"):
            path = output / "train" / name
            if path.exists():
                mlflow.log_artifact(str(path))
        mlflow.log_artifact(str(selected))
        metadata = {"run_id": run_id, "weights": str(selected.relative_to(RUNS)),
                    "imgsz": args.imgsz, "metrics": scores}
        (output / "summary.json").write_text(json.dumps(metadata, indent=2))
        mlflow.log_artifact(str(output / "summary.json"))
        latest = output / "latest.tmp"
        latest.write_text(json.dumps(metadata, indent=2))
        latest.replace(RUNS / "latest.json")
        print(json.dumps(metadata, indent=2))
