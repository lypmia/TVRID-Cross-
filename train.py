import hydra
import lightning as L
from omegaconf import DictConfig

import torch

from utils.data import DataConfig, UnifiedReIDDataModule
from utils.models import (
    CrossModalBaselineLightning,
    DepthDistillLightning,
    DualStreamAlignmentLightning,
    ReIDLightning,
    SharedPrivateLightning,
    TwoStreamReIDLightning,
)


TRACK_MODALITIES = {
    "rgb": {"data_modality": "rgb", "anchor": "rgb", "positive": "rgb", "negative": "rgb"},
    "depth": {"data_modality": "depth", "anchor": "depth", "positive": "depth", "negative": "depth"},
    "cross": {"data_modality": "rgbd", "anchor": "rgb", "positive": "depth", "negative": "depth"},
    "saai": {"data_modality": "rgbd", "anchor": "rgbd", "positive": "rgbd", "negative": "rgbd"},
}


@hydra.main(config_path="config", config_name="train", version_base=None)
def main(cfg: DictConfig):
    L.seed_everything(cfg.seed)

    track_cfg = TRACK_MODALITIES[cfg.track]

    data_root = cfg.data.get("data_root", cfg.data.get("root"))
    labels_csv = cfg.data.get("labels_csv", cfg.data.get("train_csv"))
    crop_cfg = cfg.data.get("transforms", {}).get("crop", [384, 192])
    crop = (int(crop_cfg[0]), int(crop_cfg[1]))
    data_cfg = DataConfig(
        data_root=data_root,
        labels_csv=labels_csv,
        batch_size=int(cfg.data.get("batch_size", 16)),
        num_workers=int(cfg.data.get("num_workers", 2)),
        crop=crop,
        modality=track_cfg["data_modality"],
        depth_pseudo_color=bool(cfg.data.get("depth_pseudo_color", True)),
        depth_suppress_background=bool(cfg.data.get("depth_suppress_background", True)),
        depth_wavelet_input=bool(cfg.data.get("depth_wavelet_input", False)),
        depth_hha_encoding=bool(cfg.data.get("depth_hha_encoding", False)),
        depth_3ch_encoding=bool(cfg.data.get("depth_3ch_encoding", True)),
        depth_mask_threshold=float(cfg.data.get("depth_mask_threshold", 0.2)),
        depth_scale_mode=str(cfg.data.get("depth_scale_mode", "auto")),
        depth_scale_value=float(cfg.data.get("depth_scale_value", 10000.0)),
        pk_sampler_enable=bool(cfg.data.get("pk_sampler_enable", True)),
        pk_sampler_p=int(cfg.data.get("pk_sampler_p", 2)),
        pk_sampler_k=int(cfg.data.get("pk_sampler_k", 2)),
        pk_sampler_drop_last=bool(cfg.data.get("pk_sampler_drop_last", True)),
    )
    if str(cfg.model.get("fusion_mode", "reid_lightning")) == "depth_distill":
        data_cfg.modality = "rgbd"

    dm = UnifiedReIDDataModule(data_cfg)
    dm.setup("fit")
    cls_col = "person_id" if "person_id" in dm.df.columns else "label"
    num_classes = int(dm.df[cls_col].max()) + 1

    fusion_mode = str(cfg.model.get("fusion_mode", "reid_lightning"))
    lr = float(cfg.model.get("lr", 1.5e-4))
    margin = float(cfg.model.get("margin", 0.3))
    warmup_epochs = int(cfg.model.get("warmup_epochs", 10))
    weight_decay = float(cfg.model.get("weight_decay", 0.05))
    align_weight = float(cfg.model.get("align_weight", 1.0))
    ortho_weight = float(cfg.model.get("ortho_weight", 0.1))

    if fusion_mode == "shared_private":
        model = SharedPrivateLightning(
            num_classes=num_classes,
            lr=lr,
            margin=margin,
            warmup_epochs=warmup_epochs,
            weight_decay=weight_decay,
            align_weight=align_weight,
            ortho_weight=ortho_weight,
        )
    elif fusion_mode == "cross_modal":
        model = CrossModalBaselineLightning(
            num_classes=num_classes,
            lr=lr,
            margin=margin,
            warmup_epochs=warmup_epochs,
            weight_decay=weight_decay,
            align_weight=align_weight,
        )
    elif fusion_mode == "alignment":
        model = DualStreamAlignmentLightning(
            num_classes=num_classes,
            lr=lr,
            margin=margin,
            warmup_epochs=warmup_epochs,
            weight_decay=weight_decay,
            align_weight=align_weight,
        )
    elif fusion_mode == "two_stream":
        model = TwoStreamReIDLightning(
            num_classes=num_classes,
            lr=lr,
            margin=margin,
            warmup_epochs=warmup_epochs,
            weight_decay=weight_decay,
            use_rgb_loss=bool(cfg.model.get("use_rgb_loss", True)),
            align_low=bool(cfg.model.get("align_low", False)),
            align_high=bool(cfg.model.get("align_high", False)),
            patch_grid=tuple(int(x) for x in cfg.model.get("patch_grid", [2, 2])),
            lambda_low=float(cfg.model.get("lambda_low", 0.2)),
            lambda_high=float(cfg.model.get("lambda_high", 0.8)),
            normalize_tokens=bool(cfg.model.get("normalize_tokens", True)),
            compensate_high=bool(cfg.model.get("compensate_high", False)),
        )
    elif fusion_mode == "depth_distill":
        model = DepthDistillLightning(
            num_classes=num_classes,
            lr=lr,
            margin=margin,
            warmup_epochs=warmup_epochs,
            weight_decay=weight_decay,
            kd_weight=float(cfg.model.get("kd_weight", cfg.model.get("rgb_teacher_weight", 1.0))),
            teacher_ckpt=str(cfg.model.get("rgb_teacher_ckpt", "")),
            depth_use_resnet50=bool(cfg.model.get("depth_use_resnet50", True)),
        )
    else:
        model = ReIDLightning(
            embedding_size=cfg.model.embedding_size,
            lr=cfg.model.lr,
            margin=cfg.model.margin,
            anchor_modality=track_cfg["anchor"],
            positive_modality=track_cfg["positive"],
            negative_modality=track_cfg["negative"],
            rgb_layers_not_frozen=cfg.model.rgb_layers_not_frozen,
            num_classes=num_classes,
        )

    if fusion_mode == "reid_lightning":
        checkpoint_callback = L.pytorch.callbacks.ModelCheckpoint(
            monitor="val/mAP",
            mode="max",
            save_top_k=1,
            save_last=True,
            filename="best-checkpoint-{epoch:02d}-{val/mAP:.2f}",
            verbose=True,
        )
    else:
        checkpoint_callback = L.pytorch.callbacks.ModelCheckpoint(
            monitor="train/loss",
            mode="min",
            save_top_k=1,
            save_last=True,
            filename="best-checkpoint-{epoch:02d}-{step:06d}",
            auto_insert_metric_name=False,
            verbose=True,
        )

    trainer_args = dict(cfg.trainer)
    trainer_args["callbacks"] = [checkpoint_callback]

    trainer = L.Trainer(**trainer_args)
    
    # Support resuming/finetuning from checkpoint via config
    ckpt_path = cfg.get("ckpt_path", None)
    if ckpt_path:
        print(f"🔄 Resuming/Finetuning from checkpoint: {ckpt_path}")
        checkpoint = torch.load(ckpt_path, map_location="cpu")
        ckpt_epoch = checkpoint.get("epoch", -1)
        if ckpt_epoch >= trainer_args["max_epochs"]:
            model.on_load_checkpoint(checkpoint)
            model.load_state_dict(checkpoint["state_dict"], strict=False)
            ckpt_path = None

    trainer.fit(model=model, datamodule=dm, ckpt_path=ckpt_path)


if __name__ == "__main__":
    main()
