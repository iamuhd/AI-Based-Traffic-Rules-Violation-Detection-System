# Evaluation artifacts

Store each Ultralytics validation output in a run-specific directory, named
with the checkpoint, epoch, and evaluated split, for example:

```text
outputs/evaluation/<checkpoint>_epoch<NN>_<split>/
```

When adding the contents of `runs/detect/val`, copy the complete folder into
the corresponding run directory. Keep its plots and reports together with
the metrics, and do not overwrite results from a different checkpoint or
split. The checkpoint used and dataset/split details should be recorded in
the run's metrics or a short metadata file.
