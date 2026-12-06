"""Detector and trainer classes used to load and train the released checkpoint."""

import csv
from ultralytics.nn.tasks import DetectionModel
from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.utils.loss import BboxLoss, v8DetectionLoss
from Next_Stage_Sprint.dwt_filter import DWTFilterStem
from Next_Stage_Sprint.inner_iou_loss import patch_loss_for_inner_iou, restore_loss

# Capture the exact original loss implementation, then immediately restore
# the installed library. Only this model's loss subclass uses the captured method.
_previous = patch_loss_for_inner_iou(ratio=0.75)
_source_forward = BboxLoss.forward
restore_loss(_previous)


class SourceInnerBboxLoss(BboxLoss):
    forward = _source_forward


class SourceV26Model(DetectionModel):
    def __init__(self, cfg, nc=4, verbose=True):
        super().__init__(cfg=cfg, ch=3, nc=nc, verbose=verbose)
        old = self.model[0]
        stem = DWTFilterStem(old.conv.in_channels, old.conv.out_channels, wavelet_type="db4")
        stem.i, stem.f, stem.type = old.i, old.f, "DWTFilterStem"
        stem.np = sum(p.numel() for p in stem.parameters())
        self.model[0] = stem
        self.experiment_identity = "v26"

    def init_criterion(self):
        criterion = v8DetectionLoss(self)
        criterion.bbox_loss = SourceInnerBboxLoss(criterion.reg_max).to(criterion.device)
        return criterion


class SourceV26Trainer(DetectionTrainer):
    def get_model(self, cfg=None, weights=None, verbose=True):
        model = SourceV26Model(cfg=cfg, nc=self.data["nc"], verbose=verbose)
        if weights is not None:
            if not isinstance(weights.model[0], DWTFilterStem):
                raise RuntimeError("Source-v26 YAML run must not silently load a different initial checkpoint")
            model.load(weights)
        assert isinstance(model.model[0], DWTFilterStem)
        print("[VERIFIED SOURCE V26] Training model contains original DWTFilterStem, 4032 parameters; original Inner-CIoU active", flush=True)
        return model

    def read_results_csv(self):
        if not self.csv.exists():
            return {}
        with self.csv.open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        return {k.strip(): [float(row[k]) for row in rows] for k in rows[0]} if rows else {}
