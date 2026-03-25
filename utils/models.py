import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import lightning as L
from torchvision import models
from torch.optim import Adam, AdamW, SGD
from torch.optim.lr_scheduler import LambdaLR, MultiStepLR, CosineAnnealingLR

class GeM(nn.Module):
    def __init__(self, p=3, eps=1e-6):
        super(GeM, self).__init__()
        self.p = nn.Parameter(torch.ones(1) * p)
        self.eps = eps

    def forward(self, x):
        return F.avg_pool2d(x.clamp(min=self.eps).pow(self.p), (x.size(-2), x.size(-1))).pow(1. / self.p)

class HaarWaveletDecoupling(nn.Module):
    # REMOVED: Performance degradation observed in ablation study.
    # See Technical Report Section 4.2 for details.
    pass

class ReIDEncoder(nn.Module):
    def __init__(self, use_resnet50: bool = True, embedding_size: int = 128, pretrain: bool = True, reduction_dim: int = 1024):
        super().__init__()
        if use_resnet50:
            print("Initializing ResNet50 backbone...")
            base = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2 if pretrain else None)
            self.in_planes = base.fc.in_features
            self.backbone = nn.Sequential(*list(base.children())[:-2])
            self.is_swin = False
        else:
            print("Initializing Swin Transformer Tiny backbone...")
            base = models.swin_t(weights=models.Swin_T_Weights.IMAGENET1K_V1 if pretrain else None)
            self.in_planes = 768
            self.backbone = nn.Sequential(base.features, base.norm)
            self.is_swin = True
        self.global_pool = GeM()
        self.bottleneck = nn.BatchNorm1d(self.in_planes)
        self.bottleneck.bias.requires_grad_(False)
        self.embedding_head = nn.Linear(self.in_planes, embedding_size, bias=False)
        
    def forward(self, x):
        if x.shape[1] == 1:
            x = x.repeat(1, 3, 1, 1)
        if self.is_swin:
            x = self.backbone[0](x)
            x = self.backbone[1](x)
            x = x.permute(0, 3, 1, 2)
        else:
            x = self.backbone(x)
        feat_map = x
        global_feat = self.global_pool(feat_map).flatten(1)
        feat = self.bottleneck(global_feat)
        return global_feat, feat, feat_map

class TripletMarginLoss(nn.Module):
    def __init__(self, margin=0.3):
        super(TripletMarginLoss, self).__init__()
        self.margin = margin
        self.ranking_loss = nn.MarginRankingLoss(margin=margin)

    def forward(self, inputs, targets):
        n = inputs.size(0)
        dist = torch.pow(inputs, 2).sum(dim=1, keepdim=True).expand(n, n)
        dist = dist + dist.t()
        dist.addmm_(inputs, inputs.t(), beta=1, alpha=-2)
        dist = dist.clamp(min=1e-12).sqrt()
        
        mask = targets.expand(n, n).eq(targets.expand(n, n).t())
        dist_ap, dist_an = [], []
        for i in range(n):
            pos = dist[i][mask[i]]
            neg = dist[i][mask[i] == 0]
            if pos.numel() <= 1 or neg.numel() == 0:
                continue
            dist_ap.append(pos.max().unsqueeze(0))
            dist_an.append(neg.min().unsqueeze(0))
        if len(dist_ap) == 0 or len(dist_an) == 0:
            return inputs.sum() * 0.0
        dist_ap = torch.cat(dist_ap)
        dist_an = torch.cat(dist_an)
        y = torch.ones_like(dist_an)
        return self.ranking_loss(dist_an, dist_ap, y)

class WaveletSplitAlign(nn.Module):
    def __init__(self, in_channels: int, patch_grid=(2, 2), proj_dim: int = None, normalize_tokens: bool = True, compensate_high: bool = False):
        super().__init__()
        self.patch_grid = patch_grid
        self.normalize_tokens = normalize_tokens
        self.compensate_high = compensate_high
        out_channels = proj_dim or in_channels
        self.high_comp = None
        if self.compensate_high:
            self.high_comp = nn.Conv2d(in_channels * 3, in_channels * 3, kernel_size=3, padding=1, groups=3, bias=False)
        self.high_proj = nn.Conv2d(in_channels * 3, out_channels, kernel_size=1, bias=False)

    def forward(self, feat_map):
        ll, lh, hl, hh = self._haar_dwt(feat_map)
        low_tokens = F.adaptive_avg_pool2d(ll, (1, 1)).flatten(1)
        hf = torch.cat([lh, hl, hh], dim=1)
        if self.high_comp is not None:
            hf = self.high_comp(hf)
        hf = self.high_proj(hf)
        high_tokens = self._patch_pool(hf, self.patch_grid)
        if self.normalize_tokens:
            low_tokens = F.normalize(low_tokens, dim=-1)
            high_tokens = F.normalize(high_tokens, dim=-1)
        return {
            "low_tokens": low_tokens,
            "high_tokens": high_tokens,
            "low_map": ll,
            "high_map": hf,
        }

    def _haar_dwt(self, x):
        x00 = x[:, :, 0::2, 0::2]
        x01 = x[:, :, 0::2, 1::2]
        x10 = x[:, :, 1::2, 0::2]
        x11 = x[:, :, 1::2, 1::2]
        ll = (x00 + x01 + x10 + x11) * 0.5
        lh = (x00 - x01 + x10 - x11) * 0.5
        hl = (x00 + x01 - x10 - x11) * 0.5
        hh = (x00 - x01 - x10 + x11) * 0.5
        return ll, lh, hl, hh

    def _patch_pool(self, x, patch_grid):
        b, c, h, w = x.shape
        ph, pw = patch_grid
        h_step = h // ph
        w_step = w // pw
        tokens = []
        for i in range(ph):
            for j in range(pw):
                patch = x[:, :, i * h_step:(i + 1) * h_step, j * w_step:(j + 1) * w_step]
                token = patch.mean(dim=[2, 3])
                tokens.append(token)
        return torch.stack(tokens, dim=1)

class TwoStreamReIDLightning(L.LightningModule):
    def __init__(
        self,
        num_classes: int,
        lr: float = 3.5e-4,
        margin: float = 0.3,
        warmup_epochs: int = 10,
        weight_decay: float = 0.05,
        use_rgb_loss: bool = True,
        align_low: bool = False,
        align_high: bool = False,
        patch_grid=(2, 2),
        lambda_low: float = 0.2,
        lambda_high: float = 0.8,
        normalize_tokens: bool = True,
        compensate_high: bool = False,
    ):
        super().__init__()
        self.save_hyperparameters()
        self.rgb_encoder = ReIDEncoder(use_resnet50=True)
        self.depth_encoder = ReIDEncoder(use_resnet50=True) # Will process RGB-as-Depth
        
        feature_dim = self.rgb_encoder.in_planes
        self.classifier_rgb = nn.Linear(feature_dim, num_classes, bias=False)
        self.classifier_depth = nn.Linear(feature_dim, num_classes, bias=False)
        
        self.id_loss = nn.CrossEntropyLoss()
        self.triplet_loss = TripletMarginLoss(margin=margin)
        self.use_rgb_loss = use_rgb_loss
        self.align_low = align_low
        self.align_high = align_high
        self.lambda_low = lambda_low
        self.lambda_high = lambda_high
        self.wavelet_align = None
        if self.align_low or self.align_high:
            self.wavelet_align = WaveletSplitAlign(
                feature_dim,
                patch_grid=patch_grid,
                normalize_tokens=normalize_tokens,
                compensate_high=compensate_high,
            )

    def forward(self, x, modality="rgb"):
        if modality == "rgb":
            return self.rgb_encoder(x)[1]
        elif modality == "depth":
            return self.depth_encoder(x)[1]
        else:
            return self.rgb_encoder(x)[1] # Default

    def training_step(self, batch, batch_idx):
        rgb, depth = batch['rgb'], batch['depth']
        labels = batch['label']
        
        loss_id_rgb = torch.tensor(0.0, device=depth.device)
        loss_tri_rgb = torch.tensor(0.0, device=depth.device)
        if self.use_rgb_loss:
            g_rgb, f_rgb, _ = self.rgb_encoder(rgb)
            cls_score_rgb = self.classifier_rgb(f_rgb)
            loss_id_rgb = self.id_loss(cls_score_rgb, labels)
            loss_tri_rgb = self.triplet_loss(f_rgb, labels)
        
        g_depth, f_depth, depth_map = self.depth_encoder(depth)
        cls_score_depth = self.classifier_depth(f_depth)
        loss_id_depth = self.id_loss(cls_score_depth, labels)
        loss_tri_depth = self.triplet_loss(f_depth, labels)
        
        loss_align = torch.tensor(0.0, device=depth.device)
        loss_low = torch.tensor(0.0, device=depth.device)
        loss_high = torch.tensor(0.0, device=depth.device)
        if self.wavelet_align is not None:
            tokens = self.wavelet_align(depth_map)
            if self.align_low:
                loss_low = self._pair_align(tokens["low_tokens"], labels)
            if self.align_high:
                loss_high = self._pair_align(tokens["high_tokens"], labels)
            loss_align = self.lambda_low * loss_low + self.lambda_high * loss_high
        
        total_loss = loss_id_rgb + loss_tri_rgb + loss_id_depth + loss_tri_depth + loss_align
        
        self.log('train/loss', total_loss, prog_bar=True)
        self.log('train/loss_rgb', loss_id_rgb + loss_tri_rgb)
        self.log('train/loss_depth', loss_id_depth + loss_tri_depth)
        if self.align_low or self.align_high:
            self.log('train/loss_align', loss_align)
            if self.align_low:
                self.log('train/loss_low', loss_low)
            if self.align_high:
                self.log('train/loss_high', loss_high)
        
        return total_loss

    def _pair_align(self, tokens, labels):
        pairs = []
        for i in range(labels.size(0)):
            same = (labels == labels[i]).nonzero(as_tuple=False).view(-1)
            same = same[same != i]
            if same.numel() == 0:
                continue
            pairs.append((i, same[0].item()))
        if len(pairs) == 0:
            return tokens.sum() * 0.0
        losses = []
        for i, j in pairs:
            losses.append(F.mse_loss(tokens[i], tokens[j], reduction="mean"))
        return torch.stack(losses).mean()

    def configure_optimizers(self):
        optimizer = AdamW(self.parameters(), lr=self.hparams.lr, weight_decay=self.hparams.weight_decay)
        max_epochs = getattr(self.trainer, "max_epochs", 120)
        total_steps = getattr(self.trainer, "estimated_stepping_batches", 0)
        if not total_steps:
            total_steps = max_epochs * 1000
        warmup_steps = int(self.hparams.warmup_epochs * total_steps / max_epochs)

        def lr_lambda(step: int):
            if step < warmup_steps:
                return float(step) / float(max(1, warmup_steps))
            progress = (step - warmup_steps) / float(max(1, total_steps - warmup_steps))
            return 0.5 * (1.0 + math.cos(math.pi * progress))

        scheduler = LambdaLR(optimizer, lr_lambda=lr_lambda)
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "step",
            },
        }


class SharedPrivateLightning(L.LightningModule):
    """
    Shared-Private Architecture for Cross-Modal ReID.
    - Two Shared encoders (one for RGB, one for Depth, with shared weights or strong alignment)
    - Two Private encoders (one for RGB, one for Depth)
    - Shared classifier + Private classifiers
    - Cosine alignment for Shared features
    - Orthogonal loss between Shared and Private features
    """
    def __init__(self, num_classes: int, lr: float = 3.5e-4, margin: float = 0.3, warmup_epochs: int = 10, weight_decay: float = 0.05, align_weight: float = 0.5, ortho_weight: float = 0.1):
        super().__init__()
        self.save_hyperparameters()
        self.align_weight = align_weight
        self.ortho_weight = ortho_weight
        
        # Shared Encoders (extract modality-agnostic features)
        self.shared_rgb_encoder = ReIDEncoder(use_resnet50=True)
        self.shared_depth_encoder = ReIDEncoder(use_resnet50=True)
        
        # Private Encoders (extract modality-specific features)
        self.private_rgb_encoder = ReIDEncoder(use_resnet50=True)
        self.private_depth_encoder = ReIDEncoder(use_resnet50=True)
        
        # ⚠️ CRITICAL FIX: The features used for retrieval MUST be strongly supervised.
        # In a Shared-Private architecture, the final retrieval feature is often the CONCATENATION
        # of the shared and private features, OR just the shared features if we want a pure common space.
        # Let's supervise them properly.
        feature_dim = self.shared_rgb_encoder.in_planes
        
        # Classifiers
        self.shared_classifier = nn.Linear(feature_dim, num_classes, bias=False)
        self.private_rgb_classifier = nn.Linear(feature_dim, num_classes, bias=False)
        self.private_depth_classifier = nn.Linear(feature_dim, num_classes, bias=False)
        
        self.id_loss = nn.CrossEntropyLoss()
        self.triplet_loss = TripletMarginLoss(margin=margin)

    def forward(self, rgb, depth=None, modality='rgb'):
        if modality == 'rgb':
            s = self.shared_rgb_encoder(rgb)[1]
            p = self.private_rgb_encoder(rgb)[1]
            return s + p # 融合特征作为评测输出
        elif modality == 'depth':
            s = self.shared_depth_encoder(rgb)[1] # Note: the input variable is named 'rgb' in forward for single modality calls
            p = self.private_depth_encoder(rgb)[1]
            return s + p
        return self.shared_rgb_encoder(rgb)[1]

    def training_step(self, batch, batch_idx):
        rgb = batch['rgb']
        depth = batch['depth']
        labels = batch['label']

        # The ReIDEncoder outputs: g (global feature), f (bn feature), x (feature map)
        # We need BOTH the raw feature (for triplet loss) and the BN feature (for classifier)
        
        # 1. Extract raw features (before BN) and BN features (after BN)
        # RGB Stream
        g_s_rgb, f_s_rgb, _ = self.shared_rgb_encoder(rgb)
        g_p_rgb, f_p_rgb, _ = self.private_rgb_encoder(rgb)
        
        # Depth Stream
        g_s_depth, f_s_depth, _ = self.shared_depth_encoder(depth)
        g_p_depth, f_p_depth, _ = self.private_depth_encoder(depth)

        # 2. Classification (using BN features)
        cls_s_rgb = self.shared_classifier(f_s_rgb)
        cls_s_depth = self.shared_classifier(f_s_depth)
        cls_p_rgb = self.private_rgb_classifier(f_p_rgb)
        cls_p_depth = self.private_depth_classifier(f_p_depth)

        # 3. ID Loss (Cross Entropy on logits)
        loss_id_shared = (self.id_loss(cls_s_rgb, labels) + self.id_loss(cls_s_depth, labels)) / 2.0
        loss_id_private = (self.id_loss(cls_p_rgb, labels) + self.id_loss(cls_p_depth, labels)) / 2.0
        loss_id = loss_id_shared + 0.5 * loss_id_private # Give private a slightly weaker supervision

        # 4. Triplet Loss (using BN features to match Baseline-CM and standard practices)
        # Standard ReID usually applies triplet on raw features, but Baseline-CM applies it on f (BN feature).
        # We'll use the fused feature (shared + private) for the main triplet loss
        # to ensure the final retrieval representation is discriminative.
        fused_rgb = f_s_rgb + f_p_rgb
        fused_depth = f_s_depth + f_p_depth
        loss_tri = (self.triplet_loss(fused_rgb, labels) + self.triplet_loss(fused_depth, labels)) / 2.0

        # 5. Cosine Alignment Loss (pull shared features together)
        # Apply on BN features
        cos_sim = F.cosine_similarity(f_s_rgb, f_s_depth, dim=1)
        loss_align = (1.0 - cos_sim).mean()

        # 6. Orthogonal Loss (push shared and private features apart)
        # Apply on BN features
        s_rgb_norm = F.normalize(f_s_rgb, p=2, dim=1)
        p_rgb_norm = F.normalize(f_p_rgb, p=2, dim=1)
        s_depth_norm = F.normalize(f_s_depth, p=2, dim=1)
        p_depth_norm = F.normalize(f_p_depth, p=2, dim=1)
        
        ortho_rgb = torch.abs(torch.sum(s_rgb_norm * p_rgb_norm, dim=1)).mean()
        ortho_depth = torch.abs(torch.sum(s_depth_norm * p_depth_norm, dim=1)).mean()
        loss_ortho = (ortho_rgb + ortho_depth) / 2.0
        
        total_loss = loss_id + loss_tri + self.align_weight * loss_align + self.ortho_weight * loss_ortho

        self.log('train/loss', total_loss, prog_bar=True)
        self.log('train/loss_id', loss_id)
        self.log('train/loss_tri', loss_tri)
        self.log('train/loss_align', loss_align)
        self.log('train/loss_ortho', loss_ortho)

        return total_loss

    def configure_optimizers(self):
        optimizer = AdamW(
            self.parameters(),
            lr=self.hparams.lr,
            weight_decay=self.hparams.weight_decay
        )
        max_epochs = getattr(self.trainer, "max_epochs", 120)
        total_steps = getattr(self.trainer, "estimated_stepping_batches", 0)
        if not total_steps:
            total_steps = max_epochs * 1000
        warmup_steps = int(self.hparams.warmup_epochs * total_steps / max_epochs)

        def lr_lambda(step: int):
            if step < warmup_steps:
                return float(step) / float(max(1, warmup_steps))
            progress = (step - warmup_steps) / float(max(1, total_steps - warmup_steps))
            return 0.5 * (1.0 + math.cos(math.pi * progress))

        scheduler = LambdaLR(optimizer, lr_lambda=lr_lambda)
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "step",
            },
        }


class DualStreamLateFusionLightning(L.LightningModule):
    def __init__(
        self,
        num_classes: int,
        lr: float = 3.5e-4,
        margin: float = 0.3,
        warmup_epochs: int = 10,
        weight_decay: float = 0.05,
    ):
        super().__init__()
        self.save_hyperparameters()
        self.rgb_encoder = ReIDEncoder(use_resnet50=True)
        self.depth_encoder = ReIDEncoder(use_resnet50=True)
        feature_dim = self.rgb_encoder.in_planes
        self.classifier = nn.Linear(feature_dim * 2, num_classes, bias=False)
        self.id_loss = nn.CrossEntropyLoss()
        self.triplet_loss = TripletMarginLoss(margin=margin)

    def forward(self, rgb, depth):
        f_rgb = self.rgb_encoder(rgb)[1]
        f_depth = self.depth_encoder(depth)[1]
        return torch.cat([f_rgb, f_depth], dim=1)

    def training_step(self, batch, batch_idx):
        rgb, depth = batch['rgb'], batch['depth']
        labels = batch['label']
        fused = self.forward(rgb, depth)
        cls_score = self.classifier(fused)
        loss_id = self.id_loss(cls_score, labels)
        loss_tri = self.triplet_loss(fused, labels)
        total_loss = loss_id + loss_tri
        self.log('train/loss', total_loss, prog_bar=True)
        self.log('train/loss_id', loss_id)
        self.log('train/loss_tri', loss_tri)
        return total_loss

    def configure_optimizers(self):
        optimizer = AdamW(self.parameters(), lr=self.hparams.lr, weight_decay=self.hparams.weight_decay)
        max_epochs = getattr(self.trainer, "max_epochs", 120)
        total_steps = getattr(self.trainer, "estimated_stepping_batches", 0)
        if not total_steps:
            total_steps = max_epochs * 1000
        warmup_steps = int(self.hparams.warmup_epochs * total_steps / max_epochs)

        def lr_lambda(step: int):
            if step < warmup_steps:
                return float(step) / float(max(1, warmup_steps))
            progress = (step - warmup_steps) / float(max(1, total_steps - warmup_steps))
            return 0.5 * (1.0 + math.cos(math.pi * progress))

        scheduler = LambdaLR(optimizer, lr_lambda=lr_lambda)
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "step",
            },
        }


class SingleStreamReIDLightning(L.LightningModule):
    def __init__(
        self,
        num_classes: int,
        stream: str = "rgb",
        lr: float = 3.5e-4,
        margin: float = 0.3,
        warmup_epochs: int = 10,
        weight_decay: float = 0.05,
    ):
        super().__init__()
        self.save_hyperparameters()
        self.stream = stream
        self.rgb_encoder = ReIDEncoder(use_resnet50=True)
        self.depth_encoder = ReIDEncoder(use_resnet50=True)
        feature_dim = self.rgb_encoder.in_planes
        self.classifier = nn.Linear(feature_dim, num_classes, bias=False)
        self.id_loss = nn.CrossEntropyLoss()
        self.triplet_loss = TripletMarginLoss(margin=margin)

    def forward(self, x):
        if self.stream == "depth":
            return self.depth_encoder(x)[1]
        return self.rgb_encoder(x)[1]

    def training_step(self, batch, batch_idx):
        x = batch['depth'] if self.stream == "depth" else batch['rgb']
        labels = batch['label']
        feat = self.forward(x)
        cls_score = self.classifier(feat)
        loss_id = self.id_loss(cls_score, labels)
        loss_tri = self.triplet_loss(feat, labels)
        total_loss = loss_id + loss_tri
        self.log('train/loss', total_loss, prog_bar=True)
        self.log('train/loss_id', loss_id)
        self.log('train/loss_tri', loss_tri)
        return total_loss

    def configure_optimizers(self):
        optimizer = AdamW(self.parameters(), lr=self.hparams.lr, weight_decay=self.hparams.weight_decay)
        max_epochs = getattr(self.trainer, "max_epochs", 120)
        total_steps = getattr(self.trainer, "estimated_stepping_batches", 0)
        if not total_steps:
            total_steps = max_epochs * 1000
        warmup_steps = int(self.hparams.warmup_epochs * total_steps / max_epochs)

        def lr_lambda(step: int):
            if step < warmup_steps:
                return float(step) / float(max(1, warmup_steps))
            progress = (step - warmup_steps) / float(max(1, total_steps - warmup_steps))
            return 0.5 * (1.0 + math.cos(math.pi * progress))

        scheduler = LambdaLR(optimizer, lr_lambda=lr_lambda)
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "step",
            },
        }

class ReIDLightning(L.LightningModule):
    def __init__(self, embedding_size: int = 128, use_resnet50: bool = True, pretrain: bool = True, **kwargs):
        super().__init__()
        self.rgb_encoder = ReIDEncoder(use_resnet50=use_resnet50, embedding_size=embedding_size, pretrain=pretrain)
        self.depth_encoder = ReIDEncoder(use_resnet50=use_resnet50, embedding_size=embedding_size, pretrain=pretrain)
        self.encoder = self.rgb_encoder
        self.use_saai = True

    def encode(self, x, modality: str, x_depth=None):
        if modality in ("rgb", "saai_rgb_zero"):
            return self.rgb_encoder(x)[1]
        if modality in ("depth", "saai_zero_depth"):
            return self.depth_encoder(x)[1]
        if modality in ("rgbd", "saai"):
            if x_depth is None:
                return self.rgb_encoder(x)[1]
            rgb_feat = self.rgb_encoder(x)[1]
            depth_feat = self.depth_encoder(x_depth)[1]
            return (rgb_feat + depth_feat) / 2.0
        return self.rgb_encoder(x)[1]

    def encode_with_gate(self, x, x_depth):
        rgb_feat = self.rgb_encoder(x)[1]
        depth_feat = self.depth_encoder(x_depth)[1]
        gate = torch.full((rgb_feat.shape[0], 1), 0.5, device=rgb_feat.device, dtype=rgb_feat.dtype)
        fused = (rgb_feat + depth_feat) / 2.0
        return fused, rgb_feat, depth_feat, gate

    def forward(self, x):
        return self.encode(x, "rgb")

class DepthDistillLightning(L.LightningModule):
    def __init__(
        self,
        num_classes: int,
        lr: float = 3.5e-4,
        margin: float = 0.3,
        warmup_epochs: int = 10,
        weight_decay: float = 0.05,
        kd_weight: float = 1.0,
        teacher_ckpt: str = "",
        depth_use_resnet50: bool = True,
    ):
        super().__init__()
        self.save_hyperparameters()
        self.depth_encoder = ReIDEncoder(use_resnet50=depth_use_resnet50)
        self.teacher_rgb_encoder = ReIDEncoder(use_resnet50=True)
        self.classifier_depth = nn.Linear(self.depth_encoder.in_planes, num_classes, bias=False)
        self.id_loss = nn.CrossEntropyLoss()
        self.triplet_loss = TripletMarginLoss(margin=margin)
        self.kd_weight = kd_weight
        self._load_teacher(teacher_ckpt)

    def _load_teacher(self, teacher_ckpt: str):
        if not teacher_ckpt:
            self.teacher_rgb_encoder.requires_grad_(False)
            self.teacher_rgb_encoder.eval()
            return
        checkpoint = torch.load(teacher_ckpt, map_location="cpu")
        state_dict = checkpoint.get("state_dict", checkpoint)
        teacher_sd = {}
        for k, v in state_dict.items():
            if k.startswith("rgb_encoder."):
                teacher_sd[k[len("rgb_encoder."):]] = v
        if teacher_sd:
            self.teacher_rgb_encoder.load_state_dict(teacher_sd, strict=False)
        self.teacher_rgb_encoder.requires_grad_(False)
        self.teacher_rgb_encoder.eval()

    def encode(self, x, modality: str, x_depth=None):
        if modality in ("depth", "saai_zero_depth"):
            return self.depth_encoder(x)[1]
        if modality in ("rgb", "saai_rgb_zero"):
            with torch.no_grad():
                return self.teacher_rgb_encoder(x)[1]
        if modality in ("rgbd", "saai"):
            if x_depth is None:
                return self.depth_encoder(x)[1]
            depth_feat = self.depth_encoder(x_depth)[1]
            with torch.no_grad():
                rgb_feat = self.teacher_rgb_encoder(x)[1]
            return (rgb_feat + depth_feat) / 2.0
        return self.depth_encoder(x)[1]

    def forward(self, x, modality="depth"):
        return self.encode(x, modality)

    def training_step(self, batch, batch_idx):
        rgb = batch["rgb"]
        depth = batch["depth"]
        labels = batch["label"]

        with torch.no_grad():
            teacher_feat = self.teacher_rgb_encoder(rgb)[1]
            teacher_feat = F.normalize(teacher_feat, dim=1)

        _, student_feat, _ = self.depth_encoder(depth)
        cls_score = self.classifier_depth(student_feat)
        loss_id = self.id_loss(cls_score, labels)
        loss_tri = self.triplet_loss(student_feat, labels)
        student_norm = F.normalize(student_feat, dim=1)
        loss_kd = F.mse_loss(student_norm, teacher_feat)
        total_loss = loss_id + loss_tri + self.kd_weight * loss_kd

        self.log("train/loss", total_loss, prog_bar=True)
        self.log("train/loss_id", loss_id)
        self.log("train/loss_tri", loss_tri)
        self.log("train/loss_kd", loss_kd)
        return total_loss

    def configure_optimizers(self):
        optimizer = AdamW(self.parameters(), lr=self.hparams.lr, weight_decay=self.hparams.weight_decay)
        max_epochs = getattr(self.trainer, "max_epochs", 120)
        total_steps = getattr(self.trainer, "estimated_stepping_batches", 0)
        if not total_steps:
            total_steps = max_epochs * 1000
        warmup_steps = int(self.hparams.warmup_epochs * total_steps / max_epochs)

        def lr_lambda(step: int):
            if step < warmup_steps:
                return float(step) / float(max(1, warmup_steps))
            progress = (step - warmup_steps) / float(max(1, total_steps - warmup_steps))
            return 0.5 * (1.0 + math.cos(math.pi * progress))

        scheduler = LambdaLR(optimizer, lr_lambda=lr_lambda)
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "step",
            },
        }

class DualStreamAlignmentLightning(DualStreamLateFusionLightning):
    def __init__(self, num_classes: int, lr: float = 3.5e-4, margin: float = 0.3, warmup_epochs: int = 10, weight_decay: float = 0.05, align_weight: float = 1.0):
        super().__init__(num_classes, lr, margin, warmup_epochs, weight_decay)
        self.align_weight = align_weight

    def training_step(self, batch, batch_idx):
        rgb = batch['rgb']
        depth = batch['depth']
        labels = batch['label']

        # Get features
        rgb_global, f_rgb, _ = self.rgb_encoder(rgb)
        depth_global, f_depth, _ = self.depth_encoder(depth)

        # Concatenate for classification
        feat = torch.cat([f_rgb, f_depth], dim=1)
        cls_score = self.classifier(feat)

        # Basic ReID losses
        loss_id = self.id_loss(cls_score, labels)
        loss_tri = self.triplet_loss(feat, labels)
        
        # ⭐️ 核心魔法：Cosine Alignment Loss ⭐️
        # F.cosine_similarity 返回 [-1, 1]，1表示完全同向。
        # 我们希望同向，所以用 1 减去相似度作为 Loss。
        cos_sim = F.cosine_similarity(f_rgb, f_depth, dim=1)
        loss_align = (1.0 - cos_sim).mean()
        
        total_loss = loss_id + loss_tri + self.align_weight * loss_align

        self.log('train/loss', total_loss, prog_bar=True)
        self.log('train/loss_id', loss_id)
        self.log('train/loss_tri', loss_tri)
        self.log('train/loss_align', loss_align)

        return total_loss

class CrossModalBaselineLightning(L.LightningModule):
    """
    True Cross-Modal Baseline (Baseline-CM).
    - Dual-stream encoders.
    - No feature concatenation.
    - Shared ID classifier to enforce shared semantic space.
    - Cosine alignment between f_rgb and f_depth.
    """
    def __init__(self, num_classes: int, lr: float = 3.5e-4, margin: float = 0.3, warmup_epochs: int = 10, weight_decay: float = 0.05, align_weight: float = 0.5):
        super().__init__()
        self.save_hyperparameters()
        self.align_weight = align_weight
        
        self.rgb_encoder = ReIDEncoder(use_resnet50=True)
        self.depth_encoder = ReIDEncoder(use_resnet50=True)
        
        feature_dim = self.rgb_encoder.in_planes
        
        # Shared classifier for both modalities
        self.classifier = nn.Linear(feature_dim, num_classes, bias=False)
        
        self.id_loss = nn.CrossEntropyLoss()
        self.triplet_loss = TripletMarginLoss(margin=margin)

    def forward(self, rgb, depth=None, modality='rgb'):
        if modality == 'rgb':
            return self.rgb_encoder(rgb)[1]
        elif modality == 'depth':
            return self.depth_encoder(rgb)[1] # here 'rgb' actually holds depth tensor
        return self.rgb_encoder(rgb)[1]

    def training_step(self, batch, batch_idx):
        rgb = batch['rgb']
        depth = batch['depth']
        labels = batch['label']

        f_rgb = self.rgb_encoder(rgb)[1]
        f_depth = self.depth_encoder(depth)[1]

        # Shared classifier
        cls_rgb = self.classifier(f_rgb)
        cls_depth = self.classifier(f_depth)

        # ID Loss
        loss_id_rgb = self.id_loss(cls_rgb, labels)
        loss_id_depth = self.id_loss(cls_depth, labels)
        loss_id = (loss_id_rgb + loss_id_depth) / 2.0

        # Triplet Loss
        loss_tri_rgb = self.triplet_loss(f_rgb, labels)
        loss_tri_depth = self.triplet_loss(f_depth, labels)
        loss_tri = (loss_tri_rgb + loss_tri_depth) / 2.0
        
        # Cosine Alignment Loss
        cos_sim = F.cosine_similarity(f_rgb, f_depth, dim=1)
        loss_align = (1.0 - cos_sim).mean()
        
        total_loss = loss_id + loss_tri + self.align_weight * loss_align

        self.log('train/loss', total_loss, prog_bar=True)
        self.log('train/loss_id', loss_id)
        self.log('train/loss_tri', loss_tri)
        self.log('train/loss_align', loss_align)

        return total_loss

    def configure_optimizers(self):
        optimizer = AdamW(self.parameters(), lr=self.hparams.lr, weight_decay=self.hparams.weight_decay)
        max_epochs = getattr(self.trainer, "max_epochs", 120)
        total_steps = getattr(self.trainer, "estimated_stepping_batches", 0)
        if not total_steps:
            total_steps = max_epochs * 1000
        warmup_steps = int(self.hparams.warmup_epochs * total_steps / max_epochs)

        def lr_lambda(step: int):
            if step < warmup_steps:
                return float(step) / float(max(1, warmup_steps))
            progress = (step - warmup_steps) / float(max(1, total_steps - warmup_steps))
            return 0.5 * (1.0 + math.cos(math.pi * progress))

        scheduler = LambdaLR(optimizer, lr_lambda=lr_lambda)
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "step",
            },
        }
