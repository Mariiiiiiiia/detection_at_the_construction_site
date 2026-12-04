exp08 outputs

Protocol: Construction-PPE, train for training, val for model selection, test for reporting only.
Folders: <run id>/ -> weights/, results.csv (per epoch), args.yaml, confusion matrices, PR curves, detector_test.csv (AP per class),
pipeline_calibration.csv (person-level log-loss/AUC with and without bare-part evidence), reliability.png, person_item_samples.csv.
summary/ -> detector_ap50_by_class.csv, pipeline_calibration_all.csv, coupling_lift_kappa1.csv, plots.

Runs: R1_sh17_init_m960: yolo11m 960, init = SH17 model I3; R2_negemph_m960: yolo11m 960, COCO init, no_*/none images x3 + cls=1.0; R7_strongaug_m960: yolo11m 960, COCO init, strong augmentation; R3_cls7_m960: yolo11m 960, COCO init, 7 classes; R4_baseline_seed1_m960: yolo11m 960, COCO init, native classes, seed 1 (noise estimate); R5_m640: yolo11m 640, COCO init; R6_s640: yolo11s 640, COCO init
FAST mode: False

RUN_LOG.txt has the timeline and tracebacks of failed runs.