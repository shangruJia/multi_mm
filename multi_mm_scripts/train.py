# -*- coding: utf-8 -*-
"""
Training Module for Dynamic-t Survival Analysis

Main training loop with curriculum learning, early stopping, and validation.
"""

import os
import json
import re
import time
from collections import deque
from typing import Dict, List, Optional, Tuple, Any, Callable
from functools import partial

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Sampler
try:
    from torch.amp import autocast as _amp_autocast, GradScaler
    def autocast():
        return _amp_autocast('cuda')
except ImportError:
    from torch.cuda.amp import autocast, GradScaler

from .config import Config
from .utils import (
    CoxPHLoss, BreslowEstimator, KaplanMeierEstimator,
    compute_c_index, compute_c_index_counts, compute_c_index_overall,
    compute_time_dependent_auc_ipcw,
    compute_brier_score_ipcw, compute_brier_score_with_breslow, fit_censoring_km,
    compute_bin_weighted_metrics, _split_t_bins,
    EarlyStopping, WarmupCosineScheduler, MetricTracker,
    save_checkpoint, load_checkpoint, to_device, set_seed, worker_init_fn,
    save_normalization_stats, load_normalization_stats,
    assert_t_fixed_batch, assert_positive_residual,
    create_survival_loss, SurvivalCriterion,
)
from .risk import RiskStratifier, save_thresholds as _save_thresholds_contract


# Data loader creation functions
def create_multi_t_val_loaders(
    cfg: Config,
    train_dataset=None,
    t_list: Optional[List[int]] = None,
    split: str = 'val',
    patient_subset: Optional[set] = None,
) -> Dict[int, DataLoader]:
    """Create fixed-t validation loaders."""
    from .dataset import DynamicSurvivalDataset

    if t_list is None:
        t_list = list(cfg.MONITOR_T_LIST)

    lab_stats, age_scaler = None, None
    if train_dataset is not None:
        norm_stats = train_dataset.get_normalization_stats()
        lab_stats = norm_stats.get('lab_stats')
        age_scaler = norm_stats.get('age_scaler')
    else:
        try:
            lab_stats, age_scaler = load_normalization_stats(cfg)
        except FileNotFoundError:
            pass
    actual_split = split
    if patient_subset is not None:
        actual_split = 'train'  # CV: val is a subset of train

    val_loaders = {}
    for t in t_list:
        val_dataset = DynamicSurvivalDataset(
            cfg, split=actual_split, fixed_t_month=int(t),
            lab_stats=lab_stats, age_scaler=age_scaler,
            patient_subset=patient_subset,
        )
        if len(val_dataset) == 0:
            continue
        val_loaders[int(t)] = DataLoader(
            val_dataset, batch_size=cfg.BATCH_SIZE, shuffle=False,
            num_workers=cfg.NUM_WORKERS, worker_init_fn=worker_init_fn
        )
    return val_loaders


def create_fixed_t_eval_loaders(cfg: Config, train_dataset, split: str = 'train') -> Dict[int, DataLoader]:
    """Create fixed-t evaluation loaders for Breslow fitting."""
    from .dataset import DynamicSurvivalDataset

    t_list = cfg.get_breslow_t_list()
    norm_stats = train_dataset.get_normalization_stats()

    loaders = {}
    for t in t_list:
        try:
            dataset_t = DynamicSurvivalDataset(
                cfg, split=split, fixed_t_month=t,
                lab_stats=norm_stats['lab_stats'],
                age_scaler=norm_stats['age_scaler']
            )
            if len(dataset_t) >= cfg.BRESLOW.MIN_SAMPLES_FOR_FIT:
                loaders[t] = DataLoader(
                    dataset_t, batch_size=min(128, len(dataset_t)),
                    shuffle=False, num_workers=0
                )
        except Exception as e:
            print(f"  [WARNING] Failed to create eval loader for t={t}: {e}")
            continue
    return loaders


# ==================== Curriculum T-Weight Computer ====================

class CurriculumTWeightComputer:
    """Computes t-sampling weights based on curriculum phase.

    Adds LANDMARK_MIXTURE_PROB to ensure evaluation landmarks (e.g. t=6,12,18)
    receive sufficient training coverage. Without this, strategies like 'balanced' or
    'events' can systematically underweight t=12 when it sits at the upper edge of a
    bin (7-12) where events decrease with higher t.
    """

    def __init__(
        self,
        cfg: Config,
        n_patients_by_t: Dict[int, int],
        n_events_by_t: Dict[int, int],
        min_events_per_batch: int = 2
    ):
        self.cfg = cfg
        self.n_patients_by_t = n_patients_by_t
        self.n_events_by_t = n_events_by_t
        self.default_min_events = min_events_per_batch
        self.t_list = list(n_patients_by_t.keys())
        self.landmark_mixture_prob = getattr(cfg, 'LANDMARK_MIXTURE_PROB', 0.3)
        self.primary_landmarks = list(getattr(cfg, 'PRIMARY_LANDMARKS', [6, 12, 18]))

        self.min_events_by_t = {}
        for t in self.t_list:
            self.min_events_by_t[t] = cfg.get_min_events_for_t(t)

        self.t_meeting_threshold = {}
        for t in self.t_list:
            n_events = n_events_by_t.get(t, 0)
            min_required = self.min_events_by_t.get(t, self.default_min_events)
            self.t_meeting_threshold[t] = n_events >= min_required

    def get_weights(self, epoch: int) -> Dict[int, float]:
        """Get t-sampling weights for given epoch.
    Applies landmark mixture to ensure evaluation points (t=6,12,18)
        receive at least LANDMARK_MIXTURE_PROB fraction of total probability.
        """
        cs = self.cfg.CURRICULUM_SAMPLING

        if not cs.ENABLED:
            valid_ts = [t for t, meets in self.t_meeting_threshold.items() if meets]
            return {t: 1.0 / len(valid_ts) for t in valid_ts} if valid_ts else {}

        if epoch <= cs.PHASE1_END_EPOCH:
            phase = 1
            strategy = cs.PHASE1_STRATEGY
            min_t = cs.PHASE1_MIN_T
        elif epoch <= cs.PHASE2_END_EPOCH:
            phase = 2
            strategy = cs.PHASE2_STRATEGY
            min_t = cs.PHASE2_MIN_T
        else:
            phase = 3
            strategy = cs.PHASE3_STRATEGY
            min_t = cs.PHASE3_MIN_T

        valid_ts = [t for t in self.t_list
                    if t >= min_t and self.t_meeting_threshold.get(t, False)]

        if not valid_ts:
            valid_ts = [t for t in self.t_list if self.t_meeting_threshold.get(t, False)]

        if not valid_ts:
            return {}

        weights = {}

        if strategy == 'uniform':
            weights = {t: 1.0 for t in valid_ts}

        elif strategy == 'events':
            for t in valid_ts:
                weights[t] = float(self.n_events_by_t.get(t, 0))

        elif strategy == 'patients':
            for t in valid_ts:
                weights[t] = float(self.n_patients_by_t.get(t, 0))

        elif strategy == 'balanced':
            alpha = cs.PHASE2_BALANCED_WEIGHT if phase == 2 else 0.5
            for t in valid_ts:
                n_events = self.n_events_by_t.get(t, 0)
                n_patients = self.n_patients_by_t.get(t, 0)
                weights[t] = alpha * n_events + (1 - alpha) * n_patients

        else:
            weights = {t: 1.0 for t in valid_ts}

        # Apply early-t suppression
        for t in weights:
            if t < cs.EARLY_T_THRESHOLD:
                weights[t] *= cs.EARLY_T_MAX_PROB

        # Normalize base weights
        total = sum(weights.values())
        if total > 0:
            weights = {t: w / total for t, w in weights.items()}
        if self.landmark_mixture_prob > 0 and strategy != 'uniform':
            valid_landmarks = [t for t in self.primary_landmarks
                               if t in valid_ts and self.t_meeting_threshold.get(t, False)]
            if valid_landmarks:
                lm_prob = self.landmark_mixture_prob
                non_lm_prob = 1.0 - lm_prob
                lm_weight_each = lm_prob / len(valid_landmarks)

                # Scale non-landmark weights
                non_lm_total = sum(w for t, w in weights.items() if t not in valid_landmarks)
                new_weights = {}
                for t, w in weights.items():
                    if t in valid_landmarks:
                        # Landmark: gets at least lm_weight_each, plus proportional share of non-landmark
                        new_weights[t] = lm_weight_each + (w / total * non_lm_prob if total > 0 else 0)
                    else:
                        # Non-landmark: scaled to non_lm_prob fraction
                        new_weights[t] = (w / non_lm_total * non_lm_prob) if non_lm_total > 0 else 0

                # Re-normalize
                new_total = sum(new_weights.values())
                if new_total > 0:
                    weights = {t: w / new_total for t, w in new_weights.items()}

        return weights


# ==================== T-Fixed Batch Sampler ====================

class TFixedBatchSampler(Sampler):
    """Batch sampler that ensures each batch has samples from the same t."""

    def __init__(
        self,
        pair_indices_by_t: Dict[int, List[int]],
        pair_indices_by_t_event: Dict[int, List[int]],
        pair_indices_by_t_censor: Dict[int, List[int]],
        curriculum_computer: CurriculumTWeightComputer,
        batch_size: int = 64,
        num_batches: int = 110,
        min_events_per_batch: int = 4,
        current_epoch: int = 1
    ):
        super().__init__(pair_indices_by_t)

        self.pair_indices_by_t = pair_indices_by_t
        self.pair_indices_by_t_event = pair_indices_by_t_event
        self.pair_indices_by_t_censor = pair_indices_by_t_censor
        self.curriculum_computer = curriculum_computer
        self.batch_size = batch_size
        self.num_batches = num_batches
        self.min_events_per_batch = min_events_per_batch
        self.current_epoch = current_epoch

    def set_epoch(self, epoch: int):
        self.current_epoch = epoch

    def __iter__(self):
        weights = self.curriculum_computer.get_weights(self.current_epoch)
        valid_ts = list(weights.keys())

        if len(valid_ts) == 0:
            return

        probs = np.array([weights.get(t, 0) for t in valid_ts])
        if probs.sum() == 0:
            probs = np.ones(len(valid_ts))
        probs = probs / probs.sum()
        # For Cox loss, batches with 0 events cause degenerate partial likelihood.
        ts_with_events = [t for t in valid_ts if len(self.pair_indices_by_t_event.get(t, [])) > 0]
        if len(ts_with_events) == 0:
            # All t's are event-free; fall back to full list (discrete head can still learn)
            ts_with_events = valid_ts

        probs_event = np.array([weights.get(t, 0) for t in ts_with_events])
        if probs_event.sum() == 0:
            probs_event = np.ones(len(ts_with_events))
        probs_event = probs_event / probs_event.sum()

        max_retries = 3  # retries if a sampled t yields too few events

        for _ in range(self.num_batches):
            for attempt in range(max_retries + 1):
                if attempt < max_retries:
                    t = np.random.choice(ts_with_events, p=probs_event)
                else:
                    # Last resort: sample from all valid t's
                    t = np.random.choice(valid_ts, p=probs)

                event_indices = self.pair_indices_by_t_event.get(t, [])
                censor_indices = self.pair_indices_by_t_censor.get(t, [])

                n_events = min(self.min_events_per_batch, len(event_indices))

                if n_events > 0 and len(event_indices) >= n_events:
                    selected_events = np.random.choice(event_indices, size=n_events, replace=False).tolist()
                else:
                    selected_events = list(event_indices)

                remaining = self.batch_size - len(selected_events)
                if remaining > 0 and len(censor_indices) >= remaining:
                    selected_censor = np.random.choice(censor_indices, size=remaining, replace=False).tolist()
                elif remaining > 0:
                    selected_censor = list(censor_indices)
                    if len(selected_censor) < remaining and len(event_indices) > n_events:
                        extra_needed = remaining - len(selected_censor)
                        extra_available = [i for i in event_indices if i not in selected_events]
                        extra = np.random.choice(extra_available, size=min(extra_needed, len(extra_available)), replace=False).tolist()
                        selected_censor.extend(extra)
                else:
                    selected_censor = []

                batch = selected_events + selected_censor
                n_events_in_batch = len(selected_events)
                if n_events_in_batch >= self.min_events_per_batch:
                    break  # good batch
                elif n_events_in_batch > 0:
                    break  # at least some events, accept
                # else: 0 events, retry with different t

            if len(batch) > 0:
                np.random.shuffle(batch)
                yield batch

    def __len__(self):
        return self.num_batches


# ==================== Model Weight EMA (Polyak Averaging) ====================

class ModelEMA:
    """Exponential Moving Average of model weights for better generalization.

    This is the single most effective technique for small-dataset survival models.
    Instead of using the last/best checkpoint directly, maintains a running average
    of model weights. This implicitly ensembles models from different epochs.

    Usage:
        ema = ModelEMA(model, decay=0.999)
        # In training loop, after optimizer.step():
        ema.update(model)
        # For validation:
        ema.apply_shadow(model)   # swap in EMA weights
        # ... validate ...
        ema.restore(model)        # swap back training weights
    """

    def __init__(self, model: nn.Module, decay: float = 0.999, warmup_steps: int = 100):
        self.decay = decay
        self.warmup_steps = warmup_steps
        self.step_count = 0
        # Store shadow (EMA) parameters
        self.shadow = {}
        self.backup = {}
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.data.clone()

    def update(self, model: nn.Module):
        """Update EMA weights after optimizer step."""
        self.step_count += 1
        # Linear warmup of decay: start at 0.5, ramp to target decay
        if self.step_count <= self.warmup_steps:
            d = 0.5 + (self.decay - 0.5) * self.step_count / self.warmup_steps
        else:
            d = self.decay

        for name, param in model.named_parameters():
            if param.requires_grad and name in self.shadow:
                self.shadow[name].mul_(d).add_(param.data, alpha=1 - d)

    def apply_shadow(self, model: nn.Module):
        """Swap in EMA weights for validation/inference."""
        self.backup = {}
        for name, param in model.named_parameters():
            if param.requires_grad and name in self.shadow:
                self.backup[name] = param.data.clone()
                param.data.copy_(self.shadow[name])

    def restore(self, model: nn.Module):
        """Restore training weights after validation."""
        for name, param in model.named_parameters():
            if name in self.backup:
                param.data.copy_(self.backup[name])
        self.backup = {}

    @property
    def initialized(self):
        return len(self.shadow) > 0


# ==================== Feature Noise Injection ====================

def apply_feature_noise(batch: Dict[str, torch.Tensor], cfg, epoch: int) -> Dict[str, torch.Tensor]:
    """Add Gaussian noise to continuous features during training.

    Prevents overfitting to specific feature values. Noise scale decays
    linearly over training epochs.

    Only applies to lab_values and drug_usage (continuous features).
    """
    noise_cfg = getattr(cfg, 'FEATURE_NOISE', None)
    if noise_cfg is None:
        # Use defaults suitable for small datasets
        enabled = getattr(cfg, 'FEATURE_NOISE_ENABLED', True)
        base_scale = getattr(cfg, 'FEATURE_NOISE_SCALE', 0.05)
        decay_epochs = getattr(cfg, 'FEATURE_NOISE_DECAY_EPOCHS', 100)
    else:
        enabled = getattr(noise_cfg, 'ENABLED', True)
        base_scale = getattr(noise_cfg, 'SCALE', 0.05)
        decay_epochs = getattr(noise_cfg, 'DECAY_EPOCHS', 100)

    if not enabled or base_scale <= 0:
        return batch

    # Linear decay: full noise at epoch 1, zero at decay_epochs
    scale = base_scale * max(0, 1.0 - epoch / decay_epochs)
    if scale <= 0:
        return batch

    batch = dict(batch)  # shallow copy to avoid mutating original

    # Add noise to lab values (masked by lab_mask to only affect observed values)
    if 'lab_values' in batch and batch['lab_values'] is not None:
        lab_noise = torch.randn_like(batch['lab_values']) * scale
        if 'lab_mask' in batch and batch['lab_mask'] is not None:
            lab_noise = lab_noise * batch['lab_mask']  # only noise where data exists
        batch['lab_values'] = batch['lab_values'] + lab_noise

    # Add noise to drug usage
    if 'drug_usage' in batch and batch['drug_usage'] is not None:
        drug_noise = torch.randn_like(batch['drug_usage']) * scale * 0.5  # less noise for binary-ish features
        batch['drug_usage'] = batch['drug_usage'] + drug_noise

    return batch


# ==================== Image Augmentation ====================

def apply_image_augmentation(batch: Dict[str, torch.Tensor], cfg) -> Dict[str, torch.Tensor]:
    """Apply geometric and pixel-level augmentation to batch images.

    Bone marrow biopsy images have rotational and flip symmetry, so geometric
    augmentations are label-preserving and essentially free data.
    Critical for N≈640 where CNN would otherwise memorise textures.

    Operates on tensor images [B, C, H, W] in-place (shallow copy of batch).
    """
    aug_cfg = getattr(cfg, 'IMAGE_AUGMENT', None)
    if aug_cfg is None or not getattr(aug_cfg, 'ENABLED', False):
        return batch

    if 'image' not in batch or batch['image'] is None:
        return batch

    batch = dict(batch)  # shallow copy
    img = batch['image']  # [B, C, H, W]

    if img.dim() != 4:
        return batch

    B = img.shape[0]

    noise_std = getattr(aug_cfg, 'GAUSSIAN_NOISE_STD', 0.02)
    if noise_std > 0:
        img = img + torch.randn_like(img) * noise_std

    # Random erasing (patch dropout — simulates tissue artifacts)
    erase_prob = getattr(aug_cfg, 'RANDOM_ERASING_PROB', 0.1)
    if erase_prob > 0:
        erase_scale = getattr(aug_cfg, 'RANDOM_ERASING_SCALE', (0.02, 0.15))
        H, W = img.shape[-2], img.shape[-1]
        for i in range(B):
            if torch.rand(1).item() < erase_prob:
                area_ratio = erase_scale[0] + torch.rand(1).item() * (erase_scale[1] - erase_scale[0])
                erase_h = int((area_ratio ** 0.5) * H)
                erase_w = int((area_ratio ** 0.5) * W)
                top = torch.randint(0, max(1, H - erase_h), (1,)).item()
                left = torch.randint(0, max(1, W - erase_w), (1,)).item()
                img[i, :, top:top + erase_h, left:left + erase_w] = 0.0

    # Channel dropout: randomly zero out one channel to simulate external
    # validation where mutation data (channel 1) may be missing entirely.
    # This forces the model to not rely exclusively on any single channel.
    ch_drop_prob = getattr(aug_cfg, 'CHANNEL_DROPOUT_PROB', 0.0)
    if ch_drop_prob > 0 and img.shape[1] > 1:
        for i in range(B):
            if torch.rand(1).item() < ch_drop_prob:
                # Preferentially drop mutation channel (idx 1) since that's
                # what's missing in external validation
                if torch.rand(1).item() < 0.8:
                    ch = 1  # mutation channel
                else:
                    ch = 0  # gene expression channel (less likely)
                img[i, ch, :, :] = 0.0

    batch['image'] = img
    return batch

def apply_small_dataset_overrides(cfg, n_patients: int = 640):
    """Apply recommended config overrides for small survival datasets.

    Respects cfg.LOCKED_PARAMS — any parameter name in that set will NOT be
    overridden, allowing reproducible experiment control.

    Args:
        cfg: Config object (modified in-place)
        n_patients: Approximate number of unique patients
    """
    print("\n" + "=" * 70)
    print(f"APPLYING SMALL DATASET OVERRIDES (n≈{n_patients})")
    print("=" * 70)

    locked = getattr(cfg, 'LOCKED_PARAMS', set())
    if locked:
        print(f"  LOCKED (will not override): {sorted(locked)}")

    overrides = {}
    skipped = {}

    def _set(attr: str, value, old_value=None, label=None):
        """Set attribute if not locked."""
        if attr in locked:
            skipped[attr] = f'LOCKED (kept {getattr(cfg, attr, "?")})'
            return
        if old_value is not None:
            overrides[attr] = f'{old_value} → {value}'
        else:
            overrides[attr] = value
        setattr(cfg, attr, value)

    # --- Early Stopping ---
    if hasattr(cfg, 'EARLY_STOPPING'):
        old_patience = getattr(cfg.EARLY_STOPPING, 'PATIENCE', 20)
        if old_patience < 60 and 'EARLY_STOPPING.PATIENCE' not in locked:
            cfg.EARLY_STOPPING.PATIENCE = 80
            overrides['EARLY_STOPPING.PATIENCE'] = f'{old_patience} → 80'

        old_min = getattr(cfg.EARLY_STOPPING, 'MIN_EPOCH', 40)
        if old_min < 80 and 'EARLY_STOPPING.MIN_EPOCH' not in locked:
            cfg.EARLY_STOPPING.MIN_EPOCH = 80
            overrides['EARLY_STOPPING.MIN_EPOCH'] = f'{old_min} → 80'

        old_alpha = getattr(cfg.EARLY_STOPPING, 'EMA_ALPHA', 0.3)
        if old_alpha > 0.3 and 'EARLY_STOPPING.EMA_ALPHA' not in locked:
            cfg.EARLY_STOPPING.EMA_ALPHA = 0.25
            overrides['EARLY_STOPPING.EMA_ALPHA'] = f'{old_alpha} → 0.25'

        if 'EARLY_STOPPING.MONITOR' not in locked:
            if not hasattr(cfg.EARLY_STOPPING, 'MONITOR') or \
               cfg.EARLY_STOPPING.MONITOR in ('val_c_weighted', 'val_auc_1y'):
                cfg.EARLY_STOPPING.MONITOR = 'val_c_overall_landmarks'
                overrides['EARLY_STOPPING.MONITOR'] = 'val_c_overall_landmarks'

    # --- Training epochs ---
    old_epochs = getattr(cfg, 'NUM_EPOCHS', 200)
    if old_epochs < 350:
        _set('NUM_EPOCHS', 400, old_epochs)

    # --- Learning rate ---
    old_lr = getattr(cfg, 'LEARNING_RATE', 1e-3)
    if old_lr > 1.5e-4:
        _set('LEARNING_RATE', 1e-4, f'{old_lr:.1e}', 'LEARNING_RATE')

    # --- Warmup ---
    old_warmup = getattr(cfg, 'WARMUP_EPOCHS', 5)
    if old_warmup < 25:
        _set('WARMUP_EPOCHS', 30, old_warmup)

    # --- Weight decay ---
    old_wd = getattr(cfg, 'WEIGHT_DECAY', 0.01)
    if old_wd < 0.02:
        _set('WEIGHT_DECAY', 0.03, old_wd)

    # --- Model Weight EMA ---
    _set('MODEL_EMA_ENABLED', True)
    _set('MODEL_EMA_DECAY', 0.998)

    # --- Feature noise (reduced: deploy-aware dropout already perturbs clinical) ---
    _set('FEATURE_NOISE_ENABLED', True)
    _set('FEATURE_NOISE_SCALE', 0.03)
    _set('FEATURE_NOISE_DECAY_EPOCHS', 150)
    overrides['FEATURE_NOISE'] = 'scale=0.03, decay=150 epochs'

    # --- Ranking loss (conservative: aux heads already optimize concordance) ---
    _set('RANKING_LOSS_ENABLED', True)
    _set('RANKING_LOSS_WEIGHT', 0.05)

    # --- Modality dropout ---
    old_mod_drop = getattr(cfg, 'MODALITY_DROPOUT_PROB', 0.0)
    if old_mod_drop < 0.1:
        _set('MODALITY_DROPOUT_PROB', 0.15, old_mod_drop)

    # --- Demographics ---
    if getattr(cfg, 'USE_DEMOGRAPHICS', True) and 'USE_DEMOGRAPHICS' not in locked:
        cfg.USE_DEMOGRAPHICS = False
        overrides['USE_DEMOGRAPHICS'] = 'True → False (2-dim noise in fusion)'

    # --- Image encoder (respect locked params) ---
    if getattr(cfg, 'USE_IMAGE', True):
        encoder_type = getattr(cfg, 'IMAGE_ENCODER', 'resnet18')

        if encoder_type in ('lightweight_cnn', 'simple_cnn'):
            # Lightweight CNN: no freeze needed, but reduce image LR to prevent overfitting
            if 'IMAGE_FREEZE_MODE' not in locked:
                cfg.IMAGE_FREEZE_MODE = 'none'
                cfg.FREEZE_IMAGE_BACKBONE = False
                overrides['IMAGE_FREEZE_MODE'] = f'→ none (lightweight_cnn, no pretrained weights)'

            if 'IMAGE_LR_MULT' not in locked:
                old_img_lr = getattr(cfg, 'IMAGE_LR_MULT', 1.0)
                cfg.IMAGE_LR_MULT = 0.3
                overrides['IMAGE_LR_MULT'] = f'{old_img_lr} → 0.3 (lightweight_cnn anti-overfit)'

            if 'CNN_DROPOUT' not in locked:
                old_cnn_drop = getattr(cfg, 'CNN_DROPOUT', 0.3)
                if old_cnn_drop < 0.35:
                    cfg.CNN_DROPOUT = 0.35
                    overrides['CNN_DROPOUT'] = f'{old_cnn_drop} → 0.35'
        else:
            # ResNet / Timm: progressive freeze + low backbone LR
            if 'IMAGE_FREEZE_MODE' not in locked:
                old_freeze = getattr(cfg, 'IMAGE_FREEZE_MODE', 'partial')
                if old_freeze not in ('full', 'progressive'):
                    cfg.IMAGE_FREEZE_MODE = 'progressive'
                    overrides['IMAGE_FREEZE_MODE'] = f'{old_freeze} → progressive'

            if 'IMAGE_BACKBONE_LR_MULT' not in locked:
                cfg.IMAGE_BACKBONE_LR_MULT = 0.01
                overrides['IMAGE_BACKBONE_LR_MULT'] = '→ 0.01'

            if 'IMAGE_LR_MULT' not in locked:
                old_img_lr = getattr(cfg, 'IMAGE_LR_MULT', 1.0)
                if old_img_lr > 0.5:
                    cfg.IMAGE_LR_MULT = 0.5
                    overrides['IMAGE_LR_MULT'] = f'{old_img_lr} → 0.5'

        if 'IMAGE_DROPOUT_PROB' not in locked:
            # Respect deploy_aware mode: don't override dropout probs
            if getattr(cfg, 'MODALITY_DROPOUT_MODE', '') == 'deploy_aware':
                pass  # preserve deploy-aware config
            else:
                old_img_drop = getattr(cfg, 'IMAGE_DROPOUT_PROB', 0.3)
                if old_img_drop < 0.35:
                    cfg.IMAGE_DROPOUT_PROB = 0.35
                    overrides['IMAGE_DROPOUT_PROB'] = f'{old_img_drop} → 0.35'

        if 'CNN_DROPOUT' not in locked:
            old_cnn_drop = getattr(cfg, 'CNN_DROPOUT', 0.3)
            if old_cnn_drop < 0.3:
                cfg.CNN_DROPOUT = 0.3
                overrides['CNN_DROPOUT'] = f'{old_cnn_drop} → 0.3'

        if 'IMAGE_OUT_DIM' not in locked:
            old_img_dim = getattr(cfg, 'IMAGE_OUT_DIM', 128)
            if old_img_dim > 64:
                cfg.IMAGE_OUT_DIM = 64
                overrides['IMAGE_OUT_DIM'] = f'{old_img_dim} → 64'

    # --- Landmark mixture sampling ---
    _set('LANDMARK_MIXTURE_PROB', 0.35)

    for k, v in overrides.items():
        print(f"  {k}: {v}")
    for k, v in skipped.items():
        print(f"  {k}: {v}")

    print("=" * 70)
    return cfg


# ==================== Patient-Level Trainer ====================

class PatientLevelTrainer:
    """
 Patient-level trainer with configurable monitor metric for early stopping.

 Key design:
 - PRIMARY ES metric: Configurable via cfg.EARLY_STOPPING.MONITOR
   Default: val_auc_1y_avg_landmarks (landmark-based)
   Recommended alternatives: val_c_overall_landmarks (best for KM stratification)
 - Landmark metrics (6/12/18 C-index, AUC@1y) are the PRIMARY evaluation
 - Binned/pooled metrics (val_c_weighted, val_auc_1y) are DIAGNOSTIC ONLY
 - Training C-index computed per-t then averaged (no cross-t inflation)

 WARNING: Do NOT use binned/pooled metrics (val_c_weighted, val_auc_1y) as
 the monitor metric. They can appear optimistic while KM stratification
 and holdout validation degrade — a known selection bias pattern.
 """

    def __init__(
        self,
        cfg: Config,
        model: nn.Module,
        train_dataset,  # PatientSurvivalDataset
        val_loaders: Dict[int, DataLoader],
        optimizer: torch.optim.Optimizer,
        device: str = 'cuda',
        val_patient_subset: Optional[set] = None,
    ):
        self.cfg = cfg
        self.model = model.to(device)
        self.train_dataset = train_dataset
        self.val_loaders = val_loaders
        self.optimizer = optimizer
        self.device = device
        self.val_patient_subset = val_patient_subset

        self.t_list = list(val_loaders.keys())
        print(f"\nMonitoring t values: {self.t_list}")

        # Highlight PRIMARY_LANDMARKS
        self.primary_landmarks = list(cfg.PRIMARY_LANDMARKS)
        print(f"Primary landmarks (for val_c_avg_landmarks): {self.primary_landmarks}")

        self.criterion = SurvivalCriterion(cfg)
        print(f"Loss: {self.criterion._inner.__class__.__name__} "
              f"(head={cfg.SURVIVAL_HEAD_TYPE}, patient-level t-fixed batches)")

        self.grad_accum_steps = getattr(cfg, 'GRAD_ACCUM_STEPS', 1)
        print(f"Gradient accumulation: {self.grad_accum_steps} steps")

        # Scheduler
        self.scheduler = WarmupCosineScheduler(
            optimizer,
            warmup_epochs=cfg.WARMUP_EPOCHS,
            total_epochs=cfg.NUM_EPOCHS,
            min_lr=cfg.MIN_LR
        )

        # Early stopping - use configured monitor metric with whitelist validation
        MONITOR_WHITELIST_LANDMARK = {
            'val_auc_1y_avg_landmarks',   # Mean AUC@1y across PRIMARY_LANDMARKS
            'val_auc_1y_avg_es',          # Mean AUC@1y across EARLY_STOP_LANDMARKS
            'val_c_overall_landmarks',    # Comparable-pairs-weighted C-index (best for KM)
            'val_c_avg_landmarks',        # Simple mean C-index across landmarks
        }
        MONITOR_BLACKLIST_BINNED = {
            'val_c_weighted',    # Binned/pooled — can cause selection bias
            'val_auc_1y',        # Binned/pooled — can cause selection bias
            'val_auc_2y',        # Binned/pooled — can cause selection bias
        }

        self.monitor_metric = getattr(cfg.EARLY_STOPPING, 'MONITOR', 'val_auc_1y_avg_landmarks')

        if self.monitor_metric in MONITOR_BLACKLIST_BINNED:
            print(f"\n  *** WARNING: Monitor metric '{self.monitor_metric}' is a binned/pooled metric. ***")
            print(f"  *** Binned metrics can cause selection bias (KM looks bad while AUX looks good). ***")
            print(f"  *** Recommended: val_c_overall_landmarks or val_auc_1y_avg_landmarks ***")
            print(f"  *** Proceeding anyway, but consider changing cfg.EARLY_STOPPING.MONITOR ***\n")
        elif self.monitor_metric not in MONITOR_WHITELIST_LANDMARK:
            # Per-t metrics like val_c_t12 or val_auc1y_t6 are allowed but warned
            if not (self.monitor_metric.startswith('val_c_t') or
                    self.monitor_metric.startswith('val_auc1y_t') or
                    self.monitor_metric.startswith('val_auc2y_t')):
                print(f"\n  *** WARNING: Monitor metric '{self.monitor_metric}' is not in the landmark whitelist. ***")
                print(f"  *** Whitelisted: {sorted(MONITOR_WHITELIST_LANDMARK)} ***\n")

        self.early_stopping = EarlyStopping(
            patience=cfg.EARLY_STOPPING.PATIENCE,
            mode=cfg.EARLY_STOPPING.MODE,
            min_epoch=getattr(cfg.EARLY_STOPPING, 'MIN_EPOCH', 0)
        )

        # Tracking
        self.tracker = MetricTracker()
        self.scaler = GradScaler() if cfg.AMP else None

        self.breslow_estimators = {}
        self.stratifiers = {}

        self.best_model_path = cfg.get_best_model_path()
        self._backbone_unfrozen = False
        self._progressive_stage = 0  # for progressive unfreeze tracking

        smoothing_window = getattr(cfg, 'MONITOR_SMOOTHING_WINDOW', 5)
        self._monitor_history = deque(maxlen=smoothing_window)

        self._low_event_warnings = 0
        self._best_auc_2y = -np.inf
        self._guardrail_2y_enabled = getattr(cfg, 'GUARDRAIL_2Y_ENABLED', False)
        self._guardrail_2y_threshold = getattr(cfg, 'GUARDRAIL_2Y_DROP_THRESHOLD', 0.03)
        self._guardrail_2y_warnings = 0
        self._guardrail_2y_ema = None
        self._guardrail_2y_ema_alpha = getattr(cfg, 'GUARDRAIL_2Y_EMA_ALPHA', 0.3)
        self._guardrail_2y_consec_drops = 0
        self._guardrail_2y_consec_required = getattr(cfg, 'GUARDRAIL_2Y_CONSEC_DROPS', 2)
        self._es_ema_value = None
        self._es_ema_alpha = getattr(cfg.EARLY_STOPPING, 'EMA_ALPHA', 0.3)
        self._es_use_ema = getattr(cfg.EARLY_STOPPING, 'USE_EMA_FOR_ES', True)
        self._es_min_epoch = getattr(cfg.EARLY_STOPPING, 'MIN_EPOCH', 40)
        self._es_raw_history = []

        # Validation dataset cache
        self._val_dataset_cache = {}
        self._base_val_cache = None

        # Model Weight EMA (Polyak averaging) — key for small-dataset generalization
        self._ema_enabled = getattr(cfg, 'MODEL_EMA_ENABLED', False)
        self._ema = None
        if self._ema_enabled:
            ema_decay = getattr(cfg, 'MODEL_EMA_DECAY', 0.998)
            ema_warmup = getattr(cfg, 'MODEL_EMA_WARMUP_STEPS', 200)
            self._ema = ModelEMA(self.model, decay=ema_decay, warmup_steps=ema_warmup)
            print(f"\n  Model Weight EMA: ENABLED (decay={ema_decay}, warmup={ema_warmup})")
        else:
            print(f"\n  Model Weight EMA: disabled (enable with cfg.MODEL_EMA_ENABLED=True)")

        # Feature noise injection
        self._feature_noise_enabled = getattr(cfg, 'FEATURE_NOISE_ENABLED', False)
        if self._feature_noise_enabled:
            print(f"  Feature noise: scale={getattr(cfg, 'FEATURE_NOISE_SCALE', 0.05)}")

        # Ranking loss
        self._ranking_loss_enabled = getattr(cfg, 'RANKING_LOSS_ENABLED', False)
        self._ranking_loss_weight = getattr(cfg, 'RANKING_LOSS_WEIGHT', 0.1)
        if self._ranking_loss_enabled:
            print(f"  Ranking loss: weight={self._ranking_loss_weight}")

        # Auxiliary image-specific loss (direct CNN supervision)
        self._aux_image_enabled = getattr(cfg, 'AUX_IMAGE_LOSS_ENABLED', False) and cfg.USE_IMAGE
        if self._aux_image_enabled:
            from .utils import CoxPHLoss
            self._aux_image_cox_loss = CoxPHLoss()
            print(f"  Aux image loss: weight={cfg.AUX_IMAGE_LOSS_WEIGHT}, "
                  f"warmup={cfg.AUX_IMAGE_WARMUP_EPOCHS}, rampdown={cfg.AUX_IMAGE_LOSS_RAMPDOWN}")

        # Auxiliary tabular survival loss (monitors clinical branch)
        self._aux_tabular_enabled = getattr(cfg, 'AUX_TABULAR_LOSS_ENABLED', False)
        self._aux_tabular_weight = getattr(cfg, 'AUX_TABULAR_LOSS_WEIGHT', 0.1)
        if self._aux_tabular_enabled:
            from .utils import CoxPHLoss
            self._aux_tabular_cox_loss = CoxPHLoss()
            print(f"  Aux tabular loss: weight={self._aux_tabular_weight}")

        # OGM-GE gradient modulation
        self._ogm_ge_enabled = getattr(cfg, 'OGM_GE_ENABLED', False)
        self._ogm_ge_alpha = getattr(cfg, 'OGM_GE_ALPHA', 0.3)
        self._ogm_ge_noise = getattr(cfg, 'OGM_GE_NOISE_SCALE', 0.0)
        self._ogm_ge_start_epoch = getattr(cfg, 'OGM_GE_START_EPOCH', 10)
        self._ogm_ge_suppress_count = 0
        self._ogm_ge_total_count = 0
        if self._ogm_ge_enabled:
            print(f"  OGM-GE: alpha={self._ogm_ge_alpha}, start_epoch={self._ogm_ge_start_epoch}")

        # Deploy-aware dropout tracking
        self._deploy_mode = getattr(cfg, 'MODALITY_DROPOUT_MODE', '') == 'deploy_aware'
        self._deploy_upweight = getattr(cfg, 'DEPLOY_LOSS_UPWEIGHT', 1.0)
        self._deploy_prob = getattr(cfg, 'DEPLOY_SIMULATE_PROB', 0.50)
        self._deploy_degraded_batches = 0
        self._deploy_total_batches = 0
        if self._deploy_mode:
            print(f"  Deploy-aware dropout: prob={self._deploy_prob}, "
                  f"loss_upweight={self._deploy_upweight}")

        # Curriculum weight computer
        self._curriculum_computer = CurriculumTWeightComputer(
            cfg,
            n_patients_by_t=train_dataset.get_n_patients_by_t(),
            n_events_by_t=train_dataset.get_n_events_by_t(),
            min_events_per_batch=cfg.MIN_EVENTS_PER_BATCH
        )

        # Patient epoch sampler
        from .dataset import PatientEpochSampler
        self._epoch_sampler = PatientEpochSampler(
            dataset=train_dataset,
            cfg=cfg,
            batch_size=cfg.BATCH_SIZE,
            min_events_per_batch=cfg.MIN_EVENTS_PER_BATCH,
            random_seed=cfg.PATIENT_LEVEL_TRAINING.RANDOM_SEED
        )

        n_patients = len(train_dataset)
        n_batches_per_epoch = cfg.get_effective_batches_per_epoch(n_patients)

        print(f"\n--- Patient-Level Training ---")
        print(f"Patients: {n_patients}")
        print(f"Estimated batches/epoch: ~{n_batches_per_epoch}")
        print(f"T assignment strategy: {cfg.PATIENT_LEVEL_TRAINING.T_ASSIGNMENT_STRATEGY}")
        print(f"Resample t each epoch: {cfg.PATIENT_LEVEL_TRAINING.RESAMPLE_T_EACH_EPOCH}")

        # Highlight that primary metric is AUC@1y avg (or configured monitor)
        print(f"\n--- Primary Monitoring Metric ---")
        print(f"Monitor: {self.monitor_metric}")
        if 'auc' in self.monitor_metric.lower():
            print(f"  = mean(val_auc1y_t{', val_auc1y_t'.join(map(str, self.primary_landmarks))})")
        elif 'weighted' in self.monitor_metric.lower():
            print(f"  = bin-stratified C-index across all t values")
        elif 'overall' in self.monitor_metric.lower():
            print(f"  = comparable-pairs-weighted C-index across landmarks")
        else:
            print(f"  = {self.monitor_metric}")
        print(f"Binned validation is DIAGNOSTIC only (not driving ES)")

    def train(self, *, fit_breslow: bool = True, save_artifacts: bool = True) -> Dict[str, Any]:
        """Complete training loop with patient-level training."""
        print("\n" + "=" * 80)
        print("STARTING TRAINING")
        print("=" * 80)
        print(f"Model: {self.model.__class__.__name__}")
        print(f"Device: {self.device}")
        print(f"Epochs: {self.cfg.NUM_EPOCHS}")
        print(f"Early stop metric: {self.monitor_metric}")
        print(f"Landmarks {self.primary_landmarks} for observation")
        print(f"Binned metrics: DIAGNOSTIC only (not driving ES)")
        print("=" * 80 + "\n")

        start_time = time.time()

        for epoch in range(1, self.cfg.NUM_EPOCHS + 1):
            self._current_epoch = epoch
            self._epoch_sampler.set_epoch(epoch)
            self._check_backbone_unfreeze(epoch)
            if epoch == 1 or epoch % max(self.cfg.NUM_EPOCHS // 10, 10) == 0:
                t_dist = self._epoch_sampler.get_t_sample_distribution()
                if t_dist:
                    bins_def = self.cfg.PATIENT_POOLED.BINS_MONTHS
                    bin_counts = {}
                    for bi, (tlo, thi) in enumerate(bins_def):
                        bin_counts[f"{tlo}-{thi}m"] = sum(
                            v for t, v in t_dist.items() if tlo <= t <= thi
                        )
                    total = sum(t_dist.values())
                    dist_str = " | ".join(
                        f"{k}: {v} ({100*v/total:.0f}%)" for k, v in bin_counts.items()
                    )
                    print(f"  [t-dist epoch {epoch}] {dist_str}  (total={total})")

            train_metrics = self._train_epoch_patient_level(epoch)

            # Swap in EMA weights for validation (key for generalization)
            if self._ema is not None:
                self._ema.apply_shadow(self.model)

            val_metrics = self._combined_validation(epoch)

            # Restore training weights
            if self._ema is not None:
                self._ema.restore(self.model)

            self.scheduler.step(epoch)

            all_metrics = {**train_metrics, **val_metrics}
            self.tracker.update(all_metrics, epoch)

            # Use configured monitor metric for early stopping
            raw_metric = val_metrics.get(self.monitor_metric, np.nan)

            self._monitor_history.append(raw_metric)
            self._es_raw_history.append(raw_metric)
            if np.isnan(raw_metric):
                monitor_metric = self._es_ema_value if self._es_ema_value is not None else np.nan
            elif self._es_use_ema:
                if self._es_ema_value is None:
                    self._es_ema_value = raw_metric
                else:
                    self._es_ema_value = (self._es_ema_alpha * raw_metric +
                                          (1 - self._es_ema_alpha) * self._es_ema_value)
                monitor_metric = self._es_ema_value
            else:
                monitor_metric = np.mean(self._monitor_history)
            improved = self.early_stopping(monitor_metric, epoch)
            current_auc_2y = val_metrics.get('val_auc2y_guardrail', np.nan)
            guardrail_enabled_this_epoch = val_metrics.get('val_auc2y_guardrail_enabled', 0) == 1
            guardrail_vetoed = False

            if not np.isnan(current_auc_2y) and guardrail_enabled_this_epoch:
                if self._guardrail_2y_ema is None:
                    self._guardrail_2y_ema = current_auc_2y
                else:
                    alpha = self._guardrail_2y_ema_alpha
                    self._guardrail_2y_ema = alpha * current_auc_2y + (1 - alpha) * self._guardrail_2y_ema

                smoothed = self._guardrail_2y_ema

                if smoothed > self._best_auc_2y:
                    self._best_auc_2y = smoothed
                    self._guardrail_2y_consec_drops = 0
                elif self._guardrail_2y_enabled and improved:
                    drop = self._best_auc_2y - smoothed
                    if drop > self._guardrail_2y_threshold:
                        self._guardrail_2y_consec_drops += 1
                        if self._guardrail_2y_consec_drops >= self._guardrail_2y_consec_required:
                            self._guardrail_2y_warnings += 1
                            guardrail_vetoed = True
                        # else: minor drop, allow
                    else:
                        self._guardrail_2y_consec_drops = 0
            saved = improved and not guardrail_vetoed
            veto_reason = ""
            if improved and guardrail_vetoed:
                g_t = val_metrics.get('val_auc2y_guardrail_t', '?')
                veto_reason = (f"2y guardrail veto (t={g_t}, "
                               f"ema={self._guardrail_2y_ema:.4f}, "
                               f"best={self._best_auc_2y:.4f}, "
                               f"consec={self._guardrail_2y_consec_drops})")

            if saved:
                # Store metrics at best epoch for CV summary
                self._last_best_val_c_weighted = val_metrics.get('val_c_weighted', np.nan)
                self._last_best_val_auc_1y_avg = val_metrics.get('val_auc_1y_avg_landmarks', np.nan)
                self._last_train_c_index = train_metrics.get('train_c_index', np.nan)

                norm_stats = self.train_dataset.get_normalization_stats()
                save_normalization_stats(
                    self.cfg,
                    norm_stats['lab_stats'],
                    norm_stats['age_scaler']
                )

                # If EMA enabled, save EMA weights (they generalize better)
                if self._ema is not None:
                    self._ema.apply_shadow(self.model)

                save_checkpoint(
                    self.model, self.optimizer, epoch,
                    {'c_index': monitor_metric,
                     'val_auc_1y_avg_landmarks': val_metrics.get('val_auc_1y_avg_landmarks', 0),
                     'val_auc_1y_avg_es': val_metrics.get('val_auc_1y_avg_es', 0),
                     'val_auc2y_guardrail': val_metrics.get('val_auc2y_guardrail', np.nan),
                     'val_auc2y_guardrail_t': val_metrics.get('val_auc2y_guardrail_t', -1),
                     'val_c_overall_landmarks': val_metrics.get('val_c_overall_landmarks', np.nan),
                     'val_c_avg_landmarks': val_metrics.get('val_c_avg_landmarks', 0),
                     **{f'val_c_t{t}': val_metrics.get(f'val_c_t{t}', np.nan)
                        for t in self.cfg.PRIMARY_LANDMARKS},
                     **{f'val_auc1y_t{t}': val_metrics.get(f'val_auc1y_t{t}', np.nan)
                        for t in self.cfg.PRIMARY_LANDMARKS},
                     **{f'val_auc2y_t{t}': val_metrics.get(f'val_auc2y_t{t}', np.nan)
                        for t in self.cfg.PRIMARY_LANDMARKS},
                     'val_c_weighted': val_metrics.get('val_c_weighted', np.nan),
                     'val_auc_1y': val_metrics.get('val_auc_1y', np.nan),
                     'val_auc_2y': val_metrics.get('val_auc_2y', np.nan),
                     'ema_enabled': self._ema is not None},
                    self.best_model_path, self.cfg
                )

                # Restore training weights after saving
                if self._ema is not None:
                    self._ema.restore(self.model)

            if epoch % self.cfg.LOG_EPOCH_INTERVAL == 0:
                self._log_epoch(epoch, train_metrics, val_metrics,
                                saved=saved, veto_reason=veto_reason)

            if self.early_stopping.early_stop:
                print(f"\nEarly stopping at epoch {epoch}")
                break

        if fit_breslow and self.cfg.is_cox_head():
            print("\n" + "=" * 80)
            print("POST-TRAINING: Fitting Per-t Breslow")
            print("=" * 80)
            self._load_best_checkpoint()
            self._fit_per_t_breslow_and_stratifier()
        elif fit_breslow and self.cfg.is_discrete_head():
            # Discrete head: no Breslow needed, but still fit stratifiers
            print("\n[INFO] Discrete head: skipping Breslow fitting (not needed)")
            self._fit_stratifier_only()

        if save_artifacts:
            self._save_final_artifacts()

        total_time = time.time() - start_time
        print(f"\nTraining completed in {total_time/60:.1f} minutes")
        print(f"Best epoch: {self.early_stopping.best_epoch}")
        print(f"Best metric ({self.monitor_metric}, {'EMA' if self._es_use_ema else 'windowed'}): {self.early_stopping.best_score:.4f}")
        if self._es_ema_value is not None:
            print(f"Final EMA: {self._es_ema_value:.4f} (alpha={self._es_ema_alpha}, min_epoch={self._es_min_epoch})")
        print(f"Low-event batch warnings: {self._low_event_warnings}")
        if self._guardrail_2y_enabled:
            print(f"2y guardrail vetoes: {self._guardrail_2y_warnings}")
            print(f"Best AUC@2y (smoothed): {self._best_auc_2y:.4f}")
            if self._guardrail_2y_ema is not None:
                print(f"Final AUC@2y EMA: {self._guardrail_2y_ema:.4f}")

        return {
            'history': self.tracker.history,
            'best_epoch': self.early_stopping.best_epoch,
            'best_score': self.early_stopping.best_score,
            'total_time': total_time,
            'low_event_warnings': self._low_event_warnings,
            'guardrail_2y_warnings': self._guardrail_2y_warnings,
            'best_auc_2y': self._best_auc_2y,
            'val_c_weighted': getattr(self, '_last_best_val_c_weighted', np.nan),
            'val_auc_1y_avg_landmarks': getattr(self, '_last_best_val_auc_1y_avg', np.nan),
            'train_c_index': getattr(self, '_last_train_c_index', np.nan),
        }

    def _train_epoch_patient_level(self, epoch: int) -> Dict[str, float]:
        """Train one epoch using patient-level batching."""
        self.model.train()

        # Re-freeze backbone each epoch (skip for progressive mode & lightweight_cnn)
        freeze_mode = getattr(self.cfg, 'IMAGE_FREEZE_MODE', 'full')
        encoder_type = getattr(self.cfg, 'IMAGE_ENCODER', 'resnet18')
        if freeze_mode != 'progressive' and encoder_type not in ('lightweight_cnn', 'simple_cnn'):
            if self.cfg.FREEZE_IMAGE_BACKBONE and not self._backbone_unfrozen:
                if hasattr(self.model, 'image_encoder') and self.model.image_encoder is not None:
                    self.model.image_encoder.set_backbone_trainable(False)

        total_loss = 0
        n_batches = 0
        n_events_total = 0
        n_patients_total = 0

        # Collectors for epoch-level train C-index (per-t to avoid cross-t inflation)
        epoch_hazards_by_t: Dict[int, List[np.ndarray]] = {}
        epoch_times_by_t: Dict[int, List[np.ndarray]] = {}
        epoch_events_by_t: Dict[int, List[np.ndarray]] = {}

        self.optimizer.zero_grad()

        # Get batches for this epoch
        batches = self._epoch_sampler.get_batches()

        for batch_idx, batch_items in enumerate(batches):
            # Collate batch
            samples = [self.train_dataset.get_sample_at_t(patient_idx, t_month)
                       for patient_idx, t_month in batch_items]

            batch = self._collate_samples(samples)
            batch = to_device(batch, self.device)

            n_events_batch = batch['os_status'].sum().item()
            # (A): Only skip 0-event batches for Cox (needs events for partial likelihood).
            # Discrete hazard learns from ALL bins (survival=0 labels are informative).
            if n_events_batch < 1 and not self.cfg.is_discrete_head():
                self._low_event_warnings += 1
                if self._low_event_warnings <= 5:
                    print(f"  [WARNING] 0-event batch at epoch {epoch}, batch {batch_idx} — skipping (Cox requires events)")
                continue
            if not self.cfg.is_discrete_head():
                assert n_events_batch > 0, (
                    f"BUG: Cox batch has 0 events at epoch={epoch}, batch={batch_idx}. "
                    f"This should have been caught by the sampler or the skip above."
                )

            # Validate t-fixed batch
            if 't_month' in batch:
                assert_t_fixed_batch(batch['t_month'], context=f"epoch={epoch}, batch={batch_idx}")
            assert_positive_residual(batch['os_days'], context=f"epoch={epoch}, batch={batch_idx}")

            # Apply modality dropout
            if self.cfg.should_use_modality_dropout(epoch):
                batch = self._apply_mask_aware_modality_dropout(batch)

            # Check if this batch was degraded (clinical dropped)
            is_degraded = batch.pop('_deploy_degraded', False)
            loss_multiplier = self._deploy_upweight if is_degraded else 1.0
            if is_degraded:
                self._deploy_degraded_batches += 1
            self._deploy_total_batches += 1

            # Apply feature noise injection (anti-overfitting)
            if self._feature_noise_enabled and self.model.training:
                batch = apply_feature_noise(batch, self.cfg, epoch)

            # Apply image augmentation (geometric + pixel-level)
            if self.model.training:
                batch = apply_image_augmentation(batch, self.cfg)

            # Forward pass
            if self.cfg.AMP and self.scaler is not None:
                with autocast():
                    output = self.model(batch)
                    loss = self.criterion(output, batch['os_days'], batch['os_status'])

                    # Add pairwise ranking loss if enabled
                    if self._ranking_loss_enabled:
                        rank_loss = self._compute_ranking_loss(
                            output, batch['os_days'], batch['os_status'])
                        loss = loss + self._ranking_loss_weight * rank_loss

                    # Add auxiliary image-specific survival loss
                    if self._aux_image_enabled and 'aux_image_risk' in output:
                        aux_w = self.cfg.get_aux_image_weight(epoch, self.cfg.NUM_EPOCHS)
                        if aux_w > 0:
                            aux_img_risk = output['aux_image_risk'].squeeze()
                            aux_img_loss = self._aux_image_cox_loss(
                                aux_img_risk, batch['os_days'], batch['os_status'])
                            loss = loss + aux_w * aux_img_loss

                    # Add auxiliary tabular survival loss
                    if self._aux_tabular_enabled and 'aux_tabular_risk' in output:
                        aux_tab_risk = output['aux_tabular_risk'].squeeze()
                        aux_tab_loss = self._aux_tabular_cox_loss(
                            aux_tab_risk, batch['os_days'], batch['os_status'])
                        loss = loss + self._aux_tabular_weight * aux_tab_loss

                    # Deploy-aware loss upweighting
                    loss = loss * loss_multiplier

                    loss = loss / self.grad_accum_steps
                self.scaler.scale(loss).backward()

                # OGM-GE gradient modulation (after backward, before step)
                if self._ogm_ge_enabled and epoch >= self._ogm_ge_start_epoch:
                    self._apply_ogm_ge_modulation(output, batch)
            else:
                output = self.model(batch)
                loss = self.criterion(output, batch['os_days'], batch['os_status'])

                # Add pairwise ranking loss if enabled
                if self._ranking_loss_enabled:
                    rank_loss = self._compute_ranking_loss(
                        output, batch['os_days'], batch['os_status'])
                    loss = loss + self._ranking_loss_weight * rank_loss

                # Add auxiliary image-specific survival loss
                if self._aux_image_enabled and 'aux_image_risk' in output:
                    aux_w = self.cfg.get_aux_image_weight(epoch, self.cfg.NUM_EPOCHS)
                    if aux_w > 0:
                        aux_img_risk = output['aux_image_risk'].squeeze()
                        aux_img_loss = self._aux_image_cox_loss(
                            aux_img_risk, batch['os_days'], batch['os_status'])
                        loss = loss + aux_w * aux_img_loss

                # Add auxiliary tabular survival loss
                if self._aux_tabular_enabled and 'aux_tabular_risk' in output:
                    aux_tab_risk = output['aux_tabular_risk'].squeeze()
                    aux_tab_loss = self._aux_tabular_cox_loss(
                        aux_tab_risk, batch['os_days'], batch['os_status'])
                    loss = loss + self._aux_tabular_weight * aux_tab_loss

                # Deploy-aware loss upweighting
                loss = loss * loss_multiplier

                loss = loss / self.grad_accum_steps
                loss.backward()

                # OGM-GE gradient modulation (after backward, before step)
                if self._ogm_ge_enabled and epoch >= self._ogm_ge_start_epoch:
                    self._apply_ogm_ge_modulation(output, batch)

            # Collect risk scores for C-index per-t (detached, no grad)
            with torch.no_grad():
                risk = output.get('risk_score', output.get('log_hazard', None))
                if risk is not None:
                    # Get the t_month for this batch (all same t in t-fixed batch)
                    batch_t = int(batch['t_month'][0].item()) if 't_month' in batch else 0
                    if batch_t not in epoch_hazards_by_t:
                        epoch_hazards_by_t[batch_t] = []
                        epoch_times_by_t[batch_t] = []
                        epoch_events_by_t[batch_t] = []
                    epoch_hazards_by_t[batch_t].append(risk.detach().cpu().numpy().flatten())
                    epoch_times_by_t[batch_t].append(batch['os_days'].detach().cpu().numpy().flatten())
                    epoch_events_by_t[batch_t].append(batch['os_status'].detach().cpu().numpy().flatten())

            total_loss += loss.item() * self.grad_accum_steps
            n_batches += 1
            n_events_total += n_events_batch
            n_patients_total += len(batch_items)

            # Track aux loss if present
            if hasattr(self.criterion, 'last_aux_loss'):
                total_aux_loss = getattr(self, '_total_aux_loss', 0.0)
                self._total_aux_loss = total_aux_loss + self.criterion.last_aux_loss

            # Track aux image loss
            if self._aux_image_enabled and 'aux_image_risk' in output:
                _ail = getattr(self, '_total_aux_image_loss', 0.0)
                self._total_aux_image_loss = _ail + (aux_img_loss.item() if aux_w > 0 else 0.0)

            # Optimizer step
            if (batch_idx + 1) % self.grad_accum_steps == 0:
                if self.cfg.AMP and self.scaler is not None:
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.GRAD_CLIP)
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.GRAD_CLIP)
                    self.optimizer.step()

                # Update Model Weight EMA after each optimizer step
                if self._ema is not None:
                    self._ema.update(self.model)

                self.optimizer.zero_grad()

        avg_loss = total_loss / max(n_batches, 1)

        # Compute epoch-level train C-index (per-t, then average — avoids cross-t inflation)
        train_c = np.nan
        if epoch_hazards_by_t:
            try:
                per_t_c = []
                for t_val in sorted(epoch_hazards_by_t.keys()):
                    h = np.concatenate(epoch_hazards_by_t[t_val])
                    t_arr = np.concatenate(epoch_times_by_t[t_val])
                    e = np.concatenate(epoch_events_by_t[t_val])
                    if e.sum() >= 2 and len(h) >= 4:
                        c = compute_c_index(h, t_arr, e)
                        if not np.isnan(c):
                            per_t_c.append(c)
                if per_t_c:
                    train_c = float(np.mean(per_t_c))
            except Exception:
                train_c = np.nan

        metrics = {
            'train_loss': avg_loss,
            'train_c_index': train_c,
            'train_n_batches': n_batches,
            'train_n_events': n_events_total,
            'train_n_patients': n_patients_total,
            'lr': max(pg['lr'] for pg in self.optimizer.param_groups)
        }

        # Add aux loss if tracked
        if hasattr(self, '_total_aux_loss') and n_batches > 0:
            metrics['train_aux_1y_loss'] = self._total_aux_loss / n_batches
            self._total_aux_loss = 0.0

        # Add aux image loss if tracked
        if hasattr(self, '_total_aux_image_loss') and n_batches > 0:
            metrics['train_aux_image_loss'] = self._total_aux_image_loss / n_batches
            metrics['aux_image_weight'] = self.cfg.get_aux_image_weight(epoch, self.cfg.NUM_EPOCHS)
            self._total_aux_image_loss = 0.0

        # OGM-GE stats
        if self._ogm_ge_enabled and self._ogm_ge_total_count > 0:
            suppress_rate = self._ogm_ge_suppress_count / max(self._ogm_ge_total_count, 1)
            metrics['ogm_ge_suppress_rate'] = suppress_rate
            if epoch % 10 == 0:
                print(f"  [OGM-GE] suppress_rate={suppress_rate:.2f} "
                      f"({self._ogm_ge_suppress_count}/{self._ogm_ge_total_count})")
            self._ogm_ge_suppress_count = 0
            self._ogm_ge_total_count = 0

        # Deploy-aware stats
        if self._deploy_mode and self._deploy_total_batches > 0:
            deg_rate = self._deploy_degraded_batches / self._deploy_total_batches
            metrics['deploy_degraded_rate'] = deg_rate
            if epoch % 10 == 0:
                print(f"  [Deploy] degraded_rate={deg_rate:.2f} "
                      f"({self._deploy_degraded_batches}/{self._deploy_total_batches})")
            self._deploy_degraded_batches = 0
            self._deploy_total_batches = 0

        return metrics

    def _collate_samples(self, samples: List[Dict]) -> Dict[str, torch.Tensor]:
        """Collate a list of samples into a batch."""
        batch = {}

        for key in samples[0].keys():
            values = [s[key] for s in samples]

            if isinstance(values[0], torch.Tensor):
                batch[key] = torch.stack(values, dim=0)
            elif isinstance(values[0], (int, float)):
                batch[key] = torch.tensor(values)
            else:
                batch[key] = values

        return batch

    def _compute_ranking_loss(self, output: Dict, durations: torch.Tensor,
                               events: torch.Tensor) -> torch.Tensor:
        """Pairwise concordance ranking loss.

        Directly optimizes the ranking order of risk scores, which is what
        C-index and KM stratification depend on. This is complementary to
        the likelihood-based main loss.

        For each valid pair (i, j) where i has an event and time_i < time_j:
            loss += log(1 + exp(-(risk_i - risk_j)))

        Higher risk_i (the one who died earlier) should have higher risk score.
        Uses efficient sampling (max 128 pairs per batch) to limit compute.
        """
        risk = output.get('risk_score', output.get('log_hazard', None))
        if risk is None:
            return torch.tensor(0.0, device=durations.device, requires_grad=True)

        risk = risk.squeeze()
        durations = durations.squeeze()
        events = events.squeeze()

        if risk.dim() == 0 or len(risk) < 4:
            return torch.tensor(0.0, device=risk.device, requires_grad=True)

        # Find event indices
        event_mask = (events > 0.5)
        if event_mask.sum() < 1:
            return torch.tensor(0.0, device=risk.device, requires_grad=True)

        event_idx = torch.where(event_mask)[0]

        # Build pairs: (i=event, j=survived_longer)
        # i has event, j has time > time_i
        pairs_i, pairs_j = [], []
        max_pairs = 128

        for idx in event_idx:
            t_i = durations[idx]
            # j candidates: time > time_i (regardless of censoring status)
            j_candidates = torch.where(durations > t_i)[0]
            if len(j_candidates) == 0:
                continue
            # Sample up to a few per event
            n_sample = min(len(j_candidates), max(2, max_pairs // max(len(event_idx), 1)))
            if len(j_candidates) > n_sample:
                perm = torch.randperm(len(j_candidates), device=risk.device)[:n_sample]
                j_sel = j_candidates[perm]
            else:
                j_sel = j_candidates

            for j in j_sel:
                pairs_i.append(idx)
                pairs_j.append(j)

        if len(pairs_i) == 0:
            return torch.tensor(0.0, device=risk.device, requires_grad=True)

        pairs_i = torch.stack(pairs_i)
        pairs_j = torch.stack(pairs_j)

        # Truncate to max_pairs
        if len(pairs_i) > max_pairs:
            perm = torch.randperm(len(pairs_i), device=risk.device)[:max_pairs]
            pairs_i = pairs_i[perm]
            pairs_j = pairs_j[perm]

        # Ranking loss: risk_i should be > risk_j (person i died first)
        diff = risk[pairs_i] - risk[pairs_j]
        loss = torch.nn.functional.softplus(-diff).mean()

        return loss

    def _combined_validation(self, epoch: int) -> Dict[str, float]:
        """
 Combined validation: landmark metrics (PRIMARY) + binned metrics (DIAGNOSTIC).

 Landmark metrics drive early stopping and are the primary evaluation:
   - val_auc_1y_avg_landmarks: Mean AUC@1y across PRIMARY_LANDMARKS
   - val_c_overall_landmarks: Comparable-pairs-weighted C-index
   - val_c_avg_landmarks: Simple mean C-index

 Binned metrics are DIAGNOSTIC ONLY (computed for monitoring, never for selection):
   - val_c_weighted: Bin-stratified C-index across all t values
   - val_auc_1y, val_auc_2y: IPCW from binned validation
 """
        metrics = {}

        # Always compute fixed-t validation for PRIMARY_LANDMARKS
        landmark_metrics = self._landmark_validation()
        metrics.update(landmark_metrics)

        # Compute val_auc_1y_avg_landmarks (PRIMARY METRIC — all landmarks)
        auc_list = []
        for t in self.primary_landmarks:
            auc = landmark_metrics.get(f'val_auc1y_t{t}', float('nan'))
            if auc == auc:  # not nan
                auc_list.append(auc)

        if auc_list:
            metrics['val_auc_1y_avg_landmarks'] = sum(auc_list) / len(auc_list)
        else:
            metrics['val_auc_1y_avg_landmarks'] = np.nan

        es_landmarks = getattr(self.cfg, 'EARLY_STOP_LANDMARKS', self.primary_landmarks)
        es_auc_list = []
        for t in es_landmarks:
            auc = landmark_metrics.get(f'val_auc1y_t{t}', float('nan'))
            if auc == auc:
                es_auc_list.append(auc)
        if es_auc_list:
            metrics['val_auc_1y_avg_es'] = sum(es_auc_list) / len(es_auc_list)
        else:
            metrics['val_auc_1y_avg_es'] = np.nan
        # From PRIMARY_LANDMARKS ascending, pick first t where AUC2y is valid
        # with sufficient case/ctrl counts
        min_case_2y = getattr(self.cfg, 'GUARDRAIL_2Y_MIN_CASES', 5)
        min_ctrl_2y = getattr(self.cfg, 'GUARDRAIL_2Y_MIN_CONTROLS', 5)
        guardrail_landmarks = getattr(self.cfg, 'GUARDRAIL_2Y_LANDMARKS', self.primary_landmarks)

        guardrail_t = None
        guardrail_auc2y = np.nan
        for t in sorted(guardrail_landmarks):
            auc1_val = landmark_metrics.get(f'val_auc1y_t{t}', np.nan)
            if np.isnan(auc1_val):
                continue
            auc2_val = landmark_metrics.get(f'val_auc2y_t{t}', np.nan)
            if np.isnan(auc2_val):
                continue
            n_case_2y = landmark_metrics.get(f'val_auc2y_t{t}_n_case', 0)
            n_ctrl_2y = landmark_metrics.get(f'val_auc2y_t{t}_n_ctrl', 0)
            if n_case_2y >= min_case_2y and n_ctrl_2y >= min_ctrl_2y:
                guardrail_t = t
                guardrail_auc2y = auc2_val
                break  # first reliable t wins

        metrics['val_auc2y_guardrail'] = guardrail_auc2y
        metrics['val_auc2y_guardrail_t'] = guardrail_t if guardrail_t is not None else -1
        metrics['val_auc2y_guardrail_enabled'] = 1 if guardrail_t is not None else 0

        # Compute val_c_overall_landmarks (comparable pairs weighted)
        total_num = 0.0
        total_den = 0.0
        for t in self.primary_landmarks:
            num = landmark_metrics.get(f'val_num_t{t}', 0)
            den = landmark_metrics.get(f'val_den_t{t}', 0)
            total_num += num
            total_den += den

        if total_den > 0:
            metrics['val_c_overall_landmarks'] = total_num / total_den
        else:
            metrics['val_c_overall_landmarks'] = np.nan

        # Compute val_c_avg_landmarks (simple mean)
        c_list = []
        for t in self.primary_landmarks:
            c = landmark_metrics.get(f'val_c_t{t}', float('nan'))
            if c == c:  # not nan
                c_list.append(c)

        if c_list:
            metrics['val_c_avg_landmarks'] = sum(c_list) / len(c_list)
        else:
            metrics['val_c_avg_landmarks'] = np.nan

        # Binned validation (DIAGNOSTIC — provides auxiliary metrics, NOT for early stopping)
        if self.cfg.PATIENT_POOLED.ENABLED:
            binned_results, binned_meta = self._binned_validation()

            # PRIMARY metric for early stopping
            metrics['val_c_weighted'] = binned_results.get('val_c_weighted', np.nan)
            for key, val in binned_results.items():
                if key.startswith(('val_c_bin_', 'val_den_bin_', 'val_ev_bin_', 'val_pts_bin_',
                                   'val_c_prefix_', 'val_den_prefix_', 'val_ev_prefix_', 'val_pts_prefix_')):
                    metrics[key] = val
            bins_def = self.cfg.PATIENT_POOLED.BINS_MONTHS
            if bins_def == ((1, 9), (10, 18)) or bins_def == ((0, 9), (10, 18)):
                metrics['val_c_bin_0_9'] = binned_results.get('val_c_bin_0_9', np.nan)
                metrics['val_c_bin_9_18'] = binned_results.get('val_c_bin_9_18', np.nan)

            # IPCW AUC if enabled
            if self.cfg.PATIENT_POOLED.COMPUTE_IPCW_AUC:
                metrics['val_auc_1y'] = binned_results.get('val_auc_1y', np.nan)
                metrics['val_auc_2y'] = binned_results.get('val_auc_2y', np.nan)

            # Metadata
            metrics['val_pooled_n_patients'] = binned_meta.get('n_patients', 0)
            metrics['val_pooled_n_events'] = binned_meta.get('n_events', 0)

        # Fallback
        if 'val_c_weighted' not in metrics or np.isnan(metrics.get('val_c_weighted', np.nan)):
            # Fallback: use val_c_overall_landmarks if binned validation unavailable
            metrics['val_c_weighted'] = metrics.get('val_c_overall_landmarks', metrics.get('val_c_avg_landmarks', np.nan))
        metrics['val_patient_pooled_c'] = metrics.get('val_c_weighted', metrics['val_c_avg_landmarks'])
        metrics['val_c_avg'] = metrics['val_c_avg_landmarks']

        # Brier score (averaged across landmarks)
        try:
            brier_scores = []
            for t in self.primary_landmarks:
                try:
                    if t not in self.val_loaders:
                        continue
                    loader = self.val_loaders[t]
                    times_list, events_list, preds_list = [], [], []
                    with torch.no_grad():
                        for batch in loader:
                            batch = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v
                                     for k, v in batch.items()}
                            output = self.model(batch)
                            # Get survival probability at ~1 year
                            if isinstance(output, dict) and 'surv_curve' in output:
                                surv_curve = output['surv_curve']
                                bin_width = getattr(self.cfg, 'MAX_T_MONTHS', 18) * 30.44 / surv_curve.shape[1]
                                bin_idx = min(int(365.25 / bin_width), surv_curve.shape[1] - 1)
                                surv_1y = surv_curve[:, bin_idx]
                            elif isinstance(output, dict):
                                h = output.get('log_hazard', output.get('risk_score', output.get('logits', None)))
                                if h is None:
                                    raise KeyError(f"Model output has no hazard key. Keys: {list(output.keys())}")
                                logits = h.squeeze(-1)
                                surv_1y = torch.sigmoid(-logits)
                            else:
                                logits = output.squeeze(-1)
                                surv_1y = torch.sigmoid(-logits)
                            preds_list.append(surv_1y.cpu().numpy())
                            times_list.append(batch['os_days'].cpu().numpy())
                            events_list.append(batch['os_status'].cpu().numpy())
                    if len(preds_list) == 0:
                        continue
                    all_times = np.concatenate(times_list)
                    all_events = np.concatenate(events_list)
                    all_preds = np.concatenate(preds_list)
                    tau = 365.25  # 1-year horizon
                    bs = compute_brier_score_ipcw(all_preds, all_times, all_events, tau)
                    if bs is not None and not np.isnan(bs):
                        brier_scores.append(bs)
                except Exception:
                    continue
            if brier_scores:
                metrics['val_brier_score'] = float(np.mean(brier_scores))
            else:
                metrics['val_brier_score'] = np.nan
        except Exception:
            metrics['val_brier_score'] = np.nan

        return metrics

    def _landmark_validation(self) -> Dict[str, float]:
        """
 Validate at fixed PRIMARY_LANDMARKS (t=6/12/18) — PRIMARY evaluation metrics.

 These metrics are the primary evaluation and can drive early stopping.
 Binned metrics (val_c_weighted etc.) are DIAGNOSTIC ONLY.

 Computes:
 - C-index with counts for comparable pairs weighted aggregation
 - IPCW AUC@1y for reporting

 Returns:
 val_c_t{t}: C-index per landmark (t from PRIMARY_LANDMARKS)
 val_num_t{t}, val_den_t{t}, etc.: Counts for C-index aggregation
 val_auc1y_t{t}: 1-year AUC per landmark (t from PRIMARY_LANDMARKS)
 """
        self.model.eval()

        c_indices = {}
        c_counts = {}  # Store counts for weighted aggregation
        auc_1y = {}    # Store 1-year AUC
        auc_2y = {}
        auc_diag = {}
        n_samples = {}
        n_events = {}

        with torch.no_grad():
            for t in self.primary_landmarks:
                if t not in self.val_loaders:
                    continue

                loader = self.val_loaders[t]
                hazards, times, events = [], [], []
                risk_1y_scores = []  # (A): horizon-specific for discrete head
                risk_2y_scores = []

                for batch in loader:
                    batch = to_device(batch, self.device)
                    output = self.model(batch)

                    h = output['risk_score'].squeeze().cpu().numpy()
                    if h.ndim == 0:
                        h = np.array([h])

                    hazards.extend(h.tolist())
                    times.extend(batch['os_days'].cpu().numpy().tolist())
                    events.extend(batch['os_status'].cpu().numpy().tolist())

                    # Collect risk_1y for discrete head (semantic AUC@1y)
                    if 'risk_1y' in output and output['risk_1y'] is not None:
                        r1 = output['risk_1y'].squeeze().cpu().numpy()
                        if r1.ndim == 0:
                            r1 = np.array([r1])
                        risk_1y_scores.extend(r1.tolist())
                    if 'risk_2y' in output and output['risk_2y'] is not None:
                        r2 = output['risk_2y'].squeeze().cpu().numpy()
                        if r2.ndim == 0:
                            r2 = np.array([r2])
                        risk_2y_scores.extend(r2.tolist())

                if len(hazards) == 0:
                    continue

                hazards = np.array(hazards)
                times = np.array(times)
                events = np.array(events)

                n_ev = int(events.sum())
                n_events[t] = n_ev
                n_samples[t] = len(hazards)

                if n_ev >= self.cfg.MIN_EVENTS_FOR_METRIC:
                    # Compute C-index with counts
                    counts = compute_c_index_counts(hazards, times, events)
                    c_indices[t] = counts['c_index']
                    c_counts[t] = counts

                    # (A): Use risk_1y for AUC@1y when available (discrete head)
                    auc_scores = np.array(risk_1y_scores) if len(risk_1y_scores) == len(hazards) else hazards

                    # Compute IPCW AUC@1y (365 days from prediction point)
                    try:
                        censor_km = fit_censoring_km(times, events)
                        from .utils import compute_auc_with_diagnostics
                        auc, diag = compute_auc_with_diagnostics(
                            auc_scores, times, events,
                            horizon=365.0,
                            censor_km=censor_km,
                            min_cases=5, min_controls=5,
                        )
                        auc_1y[t] = float(auc) if not np.isnan(auc) else np.nan
                        # Store diagnostics for logging
                        auc_diag[t] = {
                            'auc1y_n_case': diag.get('n_case', -1),
                            'auc1y_n_control': diag.get('n_control', -1),
                            'auc1y_n_excluded': diag.get('n_excluded', -1),
                        }
                        if np.isnan(auc) and 'reason' in diag:
                            auc_diag[t]['auc1y_reason'] = diag['reason']
                    except Exception as e:
                        auc_1y[t] = np.nan
                        metrics_extra = {}
                    auc_2y_scores = np.array(risk_2y_scores) if len(risk_2y_scores) == len(hazards) else hazards
                    try:
                        censor_km_2y = fit_censoring_km(times, events)
                        from .utils import compute_auc_with_diagnostics
                        auc2, diag2 = compute_auc_with_diagnostics(
                            auc_2y_scores, times, events,
                            horizon=730.0,
                            censor_km=censor_km_2y,
                            min_cases=5, min_controls=5,
                        )
                        auc_2y[t] = float(auc2) if not np.isnan(auc2) else np.nan
                        if t not in auc_diag:
                            auc_diag[t] = {}
                        auc_diag[t]['auc2y_n_case'] = diag2.get('n_case', -1)
                        auc_diag[t]['auc2y_n_control'] = diag2.get('n_control', -1)
                        auc_diag[t]['auc2y_n_excluded'] = diag2.get('n_excluded', -1)
                        if np.isnan(auc2) and 'reason' in diag2:
                            auc_diag[t]['auc2y_reason'] = diag2['reason']
                    except Exception:
                        auc_2y[t] = np.nan
                else:
                    c_indices[t] = np.nan
                    c_counts[t] = {'numerator': 0, 'denominator': 0, 'c_index': np.nan}
                    auc_1y[t] = np.nan
                    auc_2y[t] = np.nan

        metrics = {}
        for t in self.primary_landmarks:
            metrics[f'val_c_t{t}'] = c_indices.get(t, np.nan)
            metrics[f'val_n_t{t}'] = n_samples.get(t, 0)
            metrics[f'val_ev_t{t}'] = n_events.get(t, 0)

            # Add counts for aggregation
            counts = c_counts.get(t, {'numerator': 0, 'denominator': 0})
            metrics[f'val_num_t{t}'] = counts.get('numerator', 0)
            metrics[f'val_den_t{t}'] = counts.get('denominator', 0)

            # Add AUC@1y
            metrics[f'val_auc1y_t{t}'] = auc_1y.get(t, np.nan)
            t_diag = auc_diag.get(t, {})
            if t_diag:
                metrics[f'val_auc1y_t{t}_n_case'] = t_diag.get('auc1y_n_case', -1)
                metrics[f'val_auc1y_t{t}_n_ctrl'] = t_diag.get('auc1y_n_control', -1)
                metrics[f'val_auc1y_t{t}_n_excl'] = t_diag.get('auc1y_n_excluded', -1)
                metrics[f'val_auc2y_t{t}_n_case'] = t_diag.get('auc2y_n_case', -1)
                metrics[f'val_auc2y_t{t}_n_ctrl'] = t_diag.get('auc2y_n_control', -1)
                metrics[f'val_auc2y_t{t}_n_excl'] = t_diag.get('auc2y_n_excluded', -1)
            metrics[f'val_auc2y_t{t}'] = auc_2y.get(t, np.nan)

        return metrics

    def _multi_t_validation(self, epoch: int) -> Dict[str, float]:
        """Validate across multiple t values (fixed-t, for detailed logging)."""
        self.model.eval()

        c_indices = {}
        n_samples = {}
        n_events = {}

        with torch.no_grad():
            for t, loader in self.val_loaders.items():
                hazards, times, events = [], [], []

                for batch in loader:
                    batch = to_device(batch, self.device)
                    output = self.model(batch)

                    h = output['risk_score'].squeeze().cpu().numpy()
                    if h.ndim == 0:
                        h = np.array([h])

                    hazards.extend(h.tolist())
                    times.extend(batch['os_days'].cpu().numpy().tolist())
                    events.extend(batch['os_status'].cpu().numpy().tolist())

                if len(hazards) == 0:
                    continue

                hazards = np.array(hazards)
                times = np.array(times)
                events = np.array(events)

                n_ev = int(events.sum())
                n_events[t] = n_ev
                n_samples[t] = len(hazards)

                if n_ev >= self.cfg.MIN_EVENTS_FOR_METRIC:
                    c = compute_c_index(hazards, times, events)
                    c_indices[t] = float(c)
                else:
                    c_indices[t] = np.nan

        metrics = {}
        for t in c_indices:
            metrics[f'val_c_t{t}'] = c_indices[t]
            metrics[f'val_n_t{t}'] = n_samples.get(t, 0)
            metrics[f'val_ev_t{t}'] = n_events.get(t, 0)

        valid_c = [c for c in c_indices.values() if not np.isnan(c)]
        if valid_c:
            metrics['val_c_avg'] = float(np.mean(valid_c))
            metrics['val_c_std'] = float(np.std(valid_c))
            metrics['val_c_min'] = float(np.min(valid_c))
            metrics['val_c_max'] = float(np.max(valid_c))
        else:
            metrics['val_c_avg'] = np.nan

        return metrics

    def _binned_validation(self) -> Tuple[Dict[str, float], Dict[str, Any]]:
        """
 Bin-stratified validation (PRIMARY ES metric).

 Computes C-index WITHIN each bin to avoid cross-t comparison bias.
 val_c_weighted from this module is now the primary early stopping metric.
 """
        from .dataset import DynamicSurvivalDataset

        self.model.eval()

        cfg = self.cfg
        pp_cfg = cfg.PATIENT_POOLED
        bins_def = pp_cfg.BINS_MONTHS
        n_bins = len(bins_def)

        norm_stats = self.train_dataset.get_normalization_stats()

        # Load validation dataset (all patients)
        if self._base_val_cache is None:
            if self.val_patient_subset is not None:
                self._base_val_cache = DynamicSurvivalDataset(
                    cfg, split='train', fixed_t_month=None,
                    lab_stats=norm_stats['lab_stats'],
                    age_scaler=norm_stats['age_scaler'],
                    patient_subset=self.val_patient_subset,
                )
            else:
                self._base_val_cache = DynamicSurvivalDataset(
                    cfg, split='val', fixed_t_month=None,
                    lab_stats=norm_stats['lab_stats'],
                    age_scaler=norm_stats['age_scaler']
                )

        base_val = self._base_val_cache

        if len(base_val) == 0:
            return {'val_c_weighted': 0.5}, {'n_patients': 0, 'n_events': 0, 'status': 'no_val_data'}

        # Config parameters
        time_bin_days = cfg.TIME_BIN_SIZE_DAYS
        buffer = cfg.POST_T_BUFFER_DAYS
        max_t = cfg.MAX_T_MONTHS
        min_t = cfg.MIN_T_MONTHS
        strategy = pp_cfg.T_SELECTION

        patient_ids = base_val.patient_ids
        os_days_original = base_val.os_days_original
        os_status_original = base_val.os_status_original

        # Step 1: Assign t to each patient
        random_state = np.random.RandomState(pp_cfg.RANDOM_SEED)
        t_assignments = {}
        n_excluded_low_os = 0

        for idx, pid in enumerate(patient_ids):
            os_days = os_days_original[idx]

            max_valid_t = int((os_days - buffer) // time_bin_days)
            max_valid_t = min(max_valid_t, max_t)

            if max_valid_t < min_t:
                n_excluded_low_os += 1
                continue

            if strategy == 'latest':
                t_assignments[idx] = max_valid_t
            elif strategy == 'random_fixed_seed':
                valid_ts = list(range(min_t, max_valid_t + 1))
                t_assignments[idx] = int(random_state.choice(valid_ts))
            elif strategy == 'median':
                median_t = (min_t + max_valid_t) // 2
                t_assignments[idx] = median_t
            else:
                t_assignments[idx] = max_valid_t

        if len(t_assignments) == 0:
            return {'val_c_weighted': 0.5}, {
                'n_patients': 0,
                'n_events': 0,
                'status': 'no_valid_patients',
                'n_excluded_low_os': n_excluded_low_os
            }

        # Step 2: Group by t for efficient batching
        t_to_indices: Dict[int, List[int]] = {}
        for idx, t in t_assignments.items():
            if t not in t_to_indices:
                t_to_indices[t] = []
            t_to_indices[t].append(idx)

        # Step 3: Collect predictions
        all_hazards_by_idx: Dict[int, float] = {}
        all_times_by_idx: Dict[int, float] = {}
        all_events_by_idx: Dict[int, int] = {}
        all_t_by_idx: Dict[int, int] = {}
        all_risk1y_by_idx: Dict[int, float] = {}
        all_risk2y_by_idx: Dict[int, float] = {}

        is_discrete = self.cfg.is_discrete_head()

        with torch.no_grad():
            for t_month, indices in sorted(t_to_indices.items()):
                if t_month not in self._val_dataset_cache:
                    _val_split = 'train' if self.val_patient_subset is not None else 'val'
                    self._val_dataset_cache[t_month] = DynamicSurvivalDataset(
                        cfg, split=_val_split, fixed_t_month=t_month,
                        lab_stats=norm_stats['lab_stats'],
                        age_scaler=norm_stats['age_scaler'],
                        patient_subset=self.val_patient_subset,
                    )

                val_ds = self._val_dataset_cache[t_month]

                if len(val_ds) == 0:
                    continue

                val_pid_to_ds_idx = {pid: i for i, pid in enumerate(val_ds.patient_ids)}

                val_loader = DataLoader(
                    val_ds, batch_size=cfg.BATCH_SIZE, shuffle=False, num_workers=0
                )

                t_hazards = []
                t_times = []
                t_events = []
                t_risk1y = []
                t_risk2y = []

                for batch in val_loader:
                    batch = to_device(batch, self.device)
                    output = self.model(batch)

                    hazard = output['risk_score'].squeeze().cpu().numpy()
                    if hazard.ndim == 0:
                        hazard = np.array([hazard])

                    t_hazards.extend(hazard.tolist())
                    t_times.extend(batch['os_days'].cpu().numpy().tolist())
                    t_events.extend(batch['os_status'].cpu().numpy().tolist())
                    if is_discrete:
                        r1y = output.get('risk_1y')
                        if r1y is not None:
                            r1y_np = r1y.squeeze().cpu().numpy()
                            if r1y_np.ndim == 0:
                                r1y_np = np.array([r1y_np])
                            t_risk1y.extend(r1y_np.tolist())
                        r2y = output.get('risk_2y')
                        if r2y is not None:
                            r2y_np = r2y.squeeze().cpu().numpy()
                            if r2y_np.ndim == 0:
                                r2y_np = np.array([r2y_np])
                            t_risk2y.extend(r2y_np.tolist())

                for orig_idx in indices:
                    orig_pid = patient_ids[orig_idx]
                    if orig_pid in val_pid_to_ds_idx:
                        ds_idx = val_pid_to_ds_idx[orig_pid]
                        if ds_idx < len(t_hazards):
                            all_hazards_by_idx[orig_idx] = t_hazards[ds_idx]
                            all_times_by_idx[orig_idx] = t_times[ds_idx]
                            all_events_by_idx[orig_idx] = int(t_events[ds_idx])
                            all_t_by_idx[orig_idx] = t_month
                            if is_discrete and ds_idx < len(t_risk1y):
                                all_risk1y_by_idx[orig_idx] = t_risk1y[ds_idx]
                            if is_discrete and ds_idx < len(t_risk2y):
                                all_risk2y_by_idx[orig_idx] = t_risk2y[ds_idx]

        if len(all_hazards_by_idx) == 0:
            return {'val_c_weighted': 0.5}, {'n_patients': 0, 'n_events': 0, 'status': 'empty_predictions'}

        # Convert to arrays
        all_indices = sorted(all_hazards_by_idx.keys())
        all_hazards = np.array([all_hazards_by_idx[i] for i in all_indices])
        all_times = np.array([all_times_by_idx[i] for i in all_indices])
        all_events = np.array([all_events_by_idx[i] for i in all_indices])
        all_t_months = np.array([all_t_by_idx[i] for i in all_indices])

        n_patients = len(all_hazards)
        n_events = int(all_events.sum())

        # Step 4: Compute bin-stratified C-index
        bin_results = compute_bin_weighted_metrics(
            all_hazards, all_times, all_events, all_t_months,
            bins=bins_def, min_events=2
        )

        results = {
            'val_c_weighted': bin_results['overall_weighted']
        }
        for i, bin_info in enumerate(bin_results['per_bin']):
            t_min, t_max = bins_def[i]
            results[f'val_c_bin_{t_min}_{t_max}'] = bin_info['c_index']
            results[f'val_den_bin_{t_min}_{t_max}'] = bin_info.get('denominator', 0)
            results[f'val_ev_bin_{t_min}_{t_max}'] = bin_info.get('n_events', 0)
            results[f'val_pts_bin_{t_min}_{t_max}'] = bin_info.get('n', 0)
        if bins_def == ((1, 9), (10, 18)) or bins_def == ((0, 9), (10, 18)):
            if len(bins_def) >= 1:
                results['val_c_bin_0_9'] = bin_results['per_bin'][0]['c_index']
            if len(bins_def) >= 2:
                results['val_c_bin_9_18'] = bin_results['per_bin'][1]['c_index']
        # Prefix = cumulative from t=1 up to T; captures "information accumulation"
        prefix_thresholds = sorted(set(t_max for _, t_max in bins_def))
        for T in prefix_thresholds:
            prefix_mask = all_t_months <= T
            if prefix_mask.sum() < 4:
                results[f'val_c_prefix_{T}'] = np.nan
                results[f'val_den_prefix_{T}'] = 0
                results[f'val_ev_prefix_{T}'] = 0
                results[f'val_pts_prefix_{T}'] = 0
                continue

            h_pf = all_hazards[prefix_mask]
            t_pf = all_times[prefix_mask]
            e_pf = all_events[prefix_mask]
            tm_pf = all_t_months[prefix_mask]

            # T-stratified counts within prefix (same logic as bin)
            pf_num, pf_den = 0.0, 0.0
            for t_val in np.unique(tm_pf):
                t_m = tm_pf == t_val
                if t_m.sum() < 2 or e_pf[t_m].sum() < 1:
                    continue
                counts = compute_c_index_counts(h_pf[t_m], t_pf[t_m], e_pf[t_m])
                pf_num += counts['numerator']
                pf_den += counts['denominator']

            results[f'val_c_prefix_{T}'] = pf_num / pf_den if pf_den > 0 else np.nan
            results[f'val_den_prefix_{T}'] = pf_den
            results[f'val_ev_prefix_{T}'] = int(e_pf.sum())
            results[f'val_pts_prefix_{T}'] = int(prefix_mask.sum())

        # Step 5: IPCW AUC at horizons
        if pp_cfg.COMPUTE_IPCW_AUC:
            try:
                censor_km = fit_censoring_km(all_times, all_events)

                for horizon in pp_cfg.HORIZONS_DAYS:
                    horizon_name = f'{int(horizon / 365)}y'
                    try:
                        if is_discrete and horizon <= 365.5 and len(all_risk1y_by_idx) == len(all_hazards_by_idx):
                            auc_scores = np.array([all_risk1y_by_idx[i] for i in all_indices])
                        elif is_discrete and horizon > 365.5 and len(all_risk2y_by_idx) == len(all_hazards_by_idx):
                            auc_scores = np.array([all_risk2y_by_idx[i] for i in all_indices])
                        else:
                            auc_scores = all_hazards  # fallback
                        from .utils import compute_auc_with_diagnostics
                        auc, diag = compute_auc_with_diagnostics(
                            auc_scores, all_times, all_events, horizon, censor_km,
                            min_cases=5, min_controls=5,
                        )
                        results[f'val_auc_{horizon_name}'] = float(auc) if not np.isnan(auc) else np.nan
                        # Log diagnostics when AUC is NaN
                        if np.isnan(auc) and 'reason' in diag:
                            results[f'val_auc_{horizon_name}_reason'] = diag['reason']
                    except Exception:
                        results[f'val_auc_{horizon_name}'] = np.nan
            except Exception:
                for horizon in pp_cfg.HORIZONS_DAYS:
                    horizon_name = f'{int(horizon / 365)}y'
                    results[f'val_auc_{horizon_name}'] = np.nan

        metadata = {
            'n_patients': n_patients,
            'n_events': n_events,
            'mean_t': float(np.mean(all_t_months)),
            'median_t': float(np.median(all_t_months)),
            'n_excluded_low_os': n_excluded_low_os,
            'bin_n_patients': [b['n'] for b in bin_results['per_bin']],
            'bin_n_events': [b['n_events'] for b in bin_results['per_bin']],
            'status': 'ok'
        }

        return results, metadata

    # ==================== OGM-GE Gradient Modulation ====================

    @staticmethod
    def _fast_concordance(risk: np.ndarray, time: np.ndarray, event: np.ndarray) -> float:
        """Fast O(n²) concordance index for per-batch OGM-GE."""
        n = len(risk)
        if n < 4:
            return 0.5
        concordant = 0
        total = 0
        for i in range(n):
            if event[i] == 0:
                continue
            for j in range(n):
                if i == j:
                    continue
                if time[j] > time[i]:
                    total += 1
                    if risk[j] < risk[i]:
                        concordant += 1
                    elif risk[j] == risk[i]:
                        concordant += 0.5
        if total == 0:
            return 0.5
        return concordant / total

    def _apply_ogm_ge_modulation(self, output: Dict, batch: Dict):
        """Suppress dominant modality encoder gradients after backward().

        Compares per-modality C-index via aux heads; if tabular >> image,
        scales down tabular encoder gradients and injects noise.
        """
        has_img_aux = 'aux_image_risk' in output and output['aux_image_risk'] is not None
        has_tab_aux = 'aux_tabular_risk' in output and output['aux_tabular_risk'] is not None
        if not (has_img_aux and has_tab_aux):
            return

        with torch.no_grad():
            time_np = batch['os_days'].detach().cpu().numpy().flatten()
            event_np = batch['os_status'].detach().cpu().numpy().flatten()
            img_risk = output['aux_image_risk'].detach().cpu().numpy().flatten()
            tab_risk = output['aux_tabular_risk'].detach().cpu().numpy().flatten()
            if event_np.sum() < 2:
                return
            c_img = self._fast_concordance(img_risk, time_np, event_np)
            c_tab = self._fast_concordance(tab_risk, time_np, event_np)

        self._ogm_ge_total_count += 1
        c_max = max(c_tab, c_img, 0.501)
        rho = (c_tab - c_img) / c_max

        if rho <= 0:
            return  # image is not lagging

        import math
        k = 1.0 - math.tanh(self._ogm_ge_alpha * rho)
        self._ogm_ge_suppress_count += 1

        for name, param in self.model.named_parameters():
            if param.grad is None:
                continue
            if any(tag in name for tag in ['lab_encoder', 'drug_encoder', 'drug_lab_cross']):
                param.grad.mul_(k)
                if self._ogm_ge_noise > 0:
                    noise = torch.randn_like(param.grad) * self._ogm_ge_noise * param.grad.abs().mean()
                    param.grad.add_(noise)

    def _apply_mask_aware_modality_dropout(self, batch: Dict) -> Dict:
        """ Apply modality dropout with mask awareness.

 Notes:
 - Supports cfg.MODALITY_DROPOUT_MODE:
 * 'independent': drop each modality independently (previous behavior)
 * 'single': drop at most ONE modality per batch, while matching the per-modality marginal
 probabilities when (p_img + p_lab + p_drug) <= 1.
 - Uses per-modality dropout probabilities (IMAGE_DROPOUT_PROB / LABS_DROPOUT_PROB / DRUGS_DROPOUT_PROB).
 - Avoids dropping a modality that is already absent for the whole batch.
 - Safeguard: never drop all three (image/labs/drugs) simultaneously.
 """

        mode = getattr(self.cfg, 'MODALITY_DROPOUT_MODE', 'independent')

        # Per-modality probabilities
        img_p = float(getattr(self.cfg, 'IMAGE_DROPOUT_PROB', self.cfg.MODALITY_DROPOUT_PROB))
        lab_p = float(getattr(self.cfg, 'LABS_DROPOUT_PROB', self.cfg.MODALITY_DROPOUT_PROB))
        drug_p = float(getattr(self.cfg, 'DRUGS_DROPOUT_PROB', self.cfg.MODALITY_DROPOUT_PROB))

        # Batch-level availability checks (so dropout has an effect)
        def _any_true(x):
            return bool(x.bool().any().item())

        image_available = ('image_mask' in batch) and _any_true(batch['image_mask'])

        if 'lab_attn_mask' in batch and isinstance(batch['lab_attn_mask'], torch.Tensor):
            labs_available = _any_true(batch['lab_attn_mask'])
        elif 'lab_any' in batch and isinstance(batch['lab_any'], torch.Tensor):
            labs_available = _any_true(batch['lab_any'])
        elif 'lab_mask' in batch and isinstance(batch['lab_mask'], torch.Tensor):
            labs_available = _any_true(batch['lab_mask'].sum(dim=-1) > 0)
        else:
            labs_available = False

        if 'drug_attn_mask' in batch and isinstance(batch['drug_attn_mask'], torch.Tensor):
            drugs_available = _any_true(batch['drug_attn_mask'])
        elif 'drug_any' in batch and isinstance(batch['drug_any'], torch.Tensor):
            drugs_available = _any_true(batch['drug_any'])
        elif 'drug_usage' in batch and isinstance(batch['drug_usage'], torch.Tensor):
            drugs_available = _any_true(batch['drug_usage'].sum(dim=-1) > 0)
        else:
            drugs_available = False

        allow_img = bool(getattr(self.cfg, 'ALLOW_DROP_IMAGE', True)) and image_available
        allow_lab = bool(getattr(self.cfg, 'ALLOW_DROP_LABS', True)) and labs_available
        allow_drug = bool(getattr(self.cfg, 'ALLOW_DROP_DRUGS', True)) and drugs_available

        def _drop_image():
            batch['image'] = torch.zeros_like(batch['image'])
            batch['image_mask'] = torch.zeros_like(batch['image_mask'])

        def _drop_labs():
            if 'lab_values' in batch:
                batch['lab_values'] = torch.zeros_like(batch['lab_values'])
            if 'lab_mask' in batch:
                batch['lab_mask'] = torch.zeros_like(batch['lab_mask'])
            for k in ['lab_attn_mask', 'lab_tslo', 'lab_density', 'lab_any']:
                if k in batch and isinstance(batch[k], torch.Tensor):
                    batch[k] = torch.zeros_like(batch[k])

        def _drop_drugs():
            if 'drug_usage' in batch:
                batch['drug_usage'] = torch.zeros_like(batch['drug_usage'])
            if 'drug_attn_mask' in batch and isinstance(batch['drug_attn_mask'], torch.Tensor):
                batch['drug_attn_mask'] = torch.zeros_like(batch['drug_attn_mask'])
            for k in ['drug_tslo', 'drug_density', 'drug_any']:
                if k in batch and isinstance(batch[k], torch.Tensor):
                    batch[k] = torch.zeros_like(batch[k])

        # Decide which modalities to drop
        drop_img = drop_lab = drop_drug = False
        batch['_deploy_degraded'] = False  # flag for loss upweighting

        if mode == 'deploy_aware':
            # Joint clinical drop: simulate external validation (image-only)
            deploy_prob = float(getattr(self.cfg, 'DEPLOY_SIMULATE_PROB', 0.50))
            if np.random.random() < deploy_prob:
                # Drop ALL clinical (labs + drugs) simultaneously
                drop_lab = True
                drop_drug = True
                batch['_deploy_degraded'] = True
            # Image is NEVER dropped in deploy_aware mode

        elif mode == 'single':
            candidates = []
            weights = []
            if allow_img and img_p > 0:
                candidates.append('image'); weights.append(img_p)
            if allow_lab and lab_p > 0:
                candidates.append('labs'); weights.append(lab_p)
            if allow_drug and drug_p > 0:
                candidates.append('drugs'); weights.append(drug_p)

            total = sum(weights)
            if total > 0:
                # If total<=1, this matches marginal probabilities exactly.
                # If total>1, we cap at 1 and effectively scale down marginals.
                p_any = min(1.0, total)
                if np.random.random() < p_any:
                    probs = [w / total for w in weights]
                    chosen = np.random.choice(candidates, p=probs)
                    if chosen == 'image':
                        drop_img = True
                    elif chosen == 'labs':
                        drop_lab = True
                    else:
                        drop_drug = True

        else:  # 'independent' (default)
            if allow_img and (np.random.random() < img_p):
                drop_img = True
            if allow_lab and (np.random.random() < lab_p):
                drop_lab = True
            if allow_drug and (np.random.random() < drug_p):
                drop_drug = True

            # Safeguard: never drop all three simultaneously
            if drop_img and drop_lab and drop_drug:
                # Prefer keeping labs (most clinically informative), then drugs, then image.
                if allow_lab:
                    drop_lab = False
                elif allow_drug:
                    drop_drug = False
                else:
                    drop_img = False

        # Apply drops
        if drop_img:
            _drop_image()
        if drop_lab:
            _drop_labs()
        if drop_drug:
            _drop_drugs()

        return batch


    def _check_backbone_unfreeze(self, epoch: int):
        """Progressive or single-shot backbone unfreezing."""
        has_image_encoder = (
            hasattr(self.model, 'image_encoder') and self.model.image_encoder is not None
        )
        if not has_image_encoder:
            return

        freeze_mode = getattr(self.cfg, 'IMAGE_FREEZE_MODE', 'full')

        if freeze_mode == 'progressive':
            prog = getattr(self.cfg, 'PROGRESSIVE_UNFREEZE', None)
            if prog is None or not getattr(prog, 'ENABLED', True):
                return

            keep_bn = getattr(prog, 'KEEP_BN_FROZEN', True)
            current_stage = getattr(self, '_progressive_stage', 0)

            if current_stage < 1 and epoch >= prog.STAGE1_EPOCH:
                print(f"\n  [Epoch {epoch}] Progressive unfreeze → Stage 1 (layer4)")
                self.model.unfreeze_image_stage(1, keep_bn_frozen=keep_bn)
                self._progressive_stage = 1
                self._update_optimizer_lr_for_stage(1, prog)

            elif current_stage < 2 and epoch >= prog.STAGE2_EPOCH:
                print(f"\n  [Epoch {epoch}] Progressive unfreeze → Stage 2 (layer3+layer4)")
                self.model.unfreeze_image_stage(2, keep_bn_frozen=keep_bn)
                self._progressive_stage = 2
                self._update_optimizer_lr_for_stage(2, prog)

            elif current_stage < 3 and epoch >= prog.STAGE3_EPOCH:
                print(f"\n  [Epoch {epoch}] Progressive unfreeze → Stage 3 (full backbone)")
                self.model.unfreeze_image_stage(3, keep_bn_frozen=keep_bn)
                self._progressive_stage = 3
                self._update_optimizer_lr_for_stage(3, prog)

        else:
            # Single-shot unfreeze
            if self._backbone_unfrozen:
                return
            if not self.cfg.FREEZE_IMAGE_BACKBONE:
                return
            if epoch >= self.cfg.UNFREEZE_EPOCH:
                print(f"\n  [Epoch {epoch}] Unfreezing backbone")
                self.model.set_image_backbone_trainable(True)
                self._backbone_unfrozen = True

    def _update_optimizer_lr_for_stage(self, stage: int, prog):
        """Update optimizer LR for newly unfrozen backbone parameters."""
        stage_mult = {
            1: prog.STAGE1_LR_MULT,
            2: prog.STAGE2_LR_MULT,
            3: prog.STAGE3_LR_MULT,
        }
        mult = stage_mult.get(stage, 0.01)
        base_lr = self.cfg.LEARNING_RATE

        # Rebuild optimizer with new param groups
        new_groups = self.model.get_parameter_groups(base_lr)
        for group in new_groups:
            if group.get('name') == 'backbone':
                group['lr'] = base_lr * mult

        self.optimizer = torch.optim.AdamW(
            new_groups, weight_decay=self.cfg.WEIGHT_DECAY
        )
        # Re-create scheduler with remaining epochs
        current_epoch = getattr(self, '_current_epoch', 0)
        remaining = max(1, self.cfg.NUM_EPOCHS - current_epoch)
        self.scheduler = WarmupCosineScheduler(
            self.optimizer,
            warmup_epochs=min(5, remaining // 4),
            total_epochs=remaining,
            min_lr=self.cfg.MIN_LR
        )
        print(f"    Backbone LR = {base_lr * mult:.2e} (mult={mult})")

    def _log_epoch(self, epoch: int, train_metrics: Dict, val_metrics: Dict,
                   saved: bool = False, veto_reason: str = ""):
        """Log epoch with simplified metrics: c-index, auc_1y(6/12), auc_avg, auc_2y, brier."""
        loss = train_metrics.get('train_loss', 0)
        train_c = train_metrics.get('train_c_index', np.nan)

        # Val C-index (overall)
        val_c = val_metrics.get('val_c_overall_landmarks',
                    val_metrics.get('val_c_weighted', np.nan))

        auc_avg = val_metrics.get('val_auc_1y_avg_landmarks', np.nan)

        auc_2y = val_metrics.get('val_auc2y_guardrail', np.nan)

        brier = val_metrics.get('val_brier_score', np.nan)

        log_parts = [
            f"Epoch {epoch:3d}",
            f"Loss:{loss:.4f}",
            f"TrC:{train_c:.3f}" if not np.isnan(train_c) else "TrC:NaN",
            f"ValC:{val_c:.3f}" if not np.isnan(val_c) else "ValC:NaN",
        ]
        for t in self.primary_landmarks:
            auc_t = val_metrics.get(f'val_auc1y_t{t}', np.nan)
            if not np.isnan(auc_t):
                log_parts.append(f"AUC@{t}m:{auc_t:.3f}")
        if not np.isnan(auc_avg):
            log_parts.append(f"AUCavg:{auc_avg:.4f}")
        if not np.isnan(auc_2y):
            log_parts.append(f"AUC2y:{auc_2y:.3f}")
        if not np.isnan(brier):
            log_parts.append(f"Brier:{brier:.4f}")
        log_parts.append(f"save={saved}")

        print(" | ".join(log_parts))
        if saved:
            _display_best = self.early_stopping.best_score if self.early_stopping.best_score is not None else float('nan')
            print(f"  -> BEST SAVED (smoothed monitor={_display_best:.4f})")
        elif veto_reason:
            print(f"  -> NOT SAVED: {veto_reason}")

    def _load_best_checkpoint(self):
        """Load best model checkpoint."""
        if os.path.exists(self.best_model_path):
            checkpoint = torch.load(self.best_model_path, map_location=self.device, weights_only=False)
            self.model.load_state_dict(checkpoint['model_state_dict'])
            print(f"Loaded best model from epoch {checkpoint.get('epoch', '?')}")

    def _fit_per_t_breslow_and_stratifier(self):
        """Fit Breslow and stratifier for each t in PRIMARY_LANDMARKS."""
        loaders = create_fixed_t_eval_loaders(self.cfg, self.train_dataset, split='train')

        breslow_t_list = self.cfg.get_breslow_t_list()

        print(f"\nFitting Breslow for t={breslow_t_list}:")

        for t in breslow_t_list:
            if t not in loaders:
                print(f"  t={t:2d}m: No loader available (skipped)")
                continue

            loader = loaders[t]
            all_hazards, all_times, all_events = [], [], []

            with torch.no_grad():
                for batch in loader:
                    batch = to_device(batch, self.device)
                    output = self.model(batch)

                    hazard = output['risk_score'].squeeze().cpu().numpy()
                    if hazard.ndim == 0:
                        hazard = np.array([hazard])

                    all_hazards.append(hazard)
                    all_times.append(batch['os_days'].cpu().numpy())
                    all_events.append(batch['os_status'].cpu().numpy())

            if not all_hazards:
                continue

            hazards = np.concatenate(all_hazards)
            times = np.concatenate(all_times)
            events = np.concatenate(all_events)

            n_events = int(events.sum())

            if n_events < self.cfg.BRESLOW.MIN_EVENTS_FOR_FIT:
                print(f"  t={t:2d}m: {n_events} events < {self.cfg.BRESLOW.MIN_EVENTS_FOR_FIT} (skipped)")
                continue

            try:
                breslow = BreslowEstimator()
                breslow.fit(hazards, times, events, t_month=t)
                self.breslow_estimators[t] = breslow

                breslow_path = self.cfg.get_breslow_path(t_month=t)
                os.makedirs(os.path.dirname(breslow_path), exist_ok=True)
                breslow.save(breslow_path)

                print(f"  t={t:2d}m: Breslow fitted ({n_events} events)")

            except Exception as e:
                print(f"  t={t:2d}m: Breslow fitting failed - {e}")

            try:
                stratifier = RiskStratifier(self.cfg.RISK_STRATIFICATION)
                stratifier.fit(hazards, t_month=t, meta={'n_samples': len(hazards), 'n_events': n_events})
                self.stratifiers[t] = stratifier

            except Exception as e:
                print(f"  t={t:2d}m: Stratifier fitting failed - {e}")

        self._save_unified_thresholds()

    def _save_unified_thresholds(self):
        """Save unified thresholds file (float schema, contract-compliant)."""
        thresholds_by_t = {}
        for t, strat in self.stratifiers.items():
            thresholds_by_t[t] = strat.get_threshold(t)

        unified_path = self.cfg.get_unified_thresholds_path()
        _save_thresholds_contract(
            path=unified_path,
            thresholds_by_t=thresholds_by_t,
            method=self.cfg.RISK_STRATIFICATION.THRESHOLD_METHOD,
            meta={'fit_split': 'train', 'n': len(self.train_dataset) if hasattr(self, 'train_dataset') else 0},
        )
        print(f"\nUnified thresholds saved to: {unified_path}")

    def _fit_stratifier_only(self):
        """Fit risk stratifiers for discrete head (no Breslow needed).

        Uses risk_score from model output directly for stratification.
        """
        from .dataset import DynamicSurvivalDataset

        loaders = create_fixed_t_eval_loaders(self.cfg, self.train_dataset, split='train')
        breslow_t_list = self.cfg.get_breslow_t_list()

        print(f"\nFitting stratifiers only (discrete head, no Breslow) for t={breslow_t_list}:")

        for t in breslow_t_list:
            if t not in loaders:
                print(f"  t={t:2d}m: No loader available (skipped)")
                continue

            loader = loaders[t]
            all_scores = []
            all_events = []

            with torch.no_grad():
                for batch in loader:
                    batch = to_device(batch, self.device)
                    output = self.model(batch)
                    scores = output['risk_score'].squeeze().cpu().numpy()
                    if scores.ndim == 0:
                        scores = np.array([scores])
                    all_scores.append(scores)
                    all_events.append(batch['os_status'].cpu().numpy())

            if not all_scores:
                continue

            scores = np.concatenate(all_scores)
            events = np.concatenate(all_events)
            n_events = int(events.sum())

            try:
                stratifier = RiskStratifier(self.cfg.RISK_STRATIFICATION)
                stratifier.fit(scores, t_month=t, meta={'n_samples': len(scores), 'n_events': n_events})
                self.stratifiers[t] = stratifier
                print(f"  t={t:2d}m: Stratifier fitted ({n_events} events)")
            except Exception as e:
                print(f"  t={t:2d}m: Stratifier fitting failed - {e}")

        self._save_unified_thresholds()

    def _save_final_artifacts(self):
        """Save final training artifacts."""
        os.makedirs(self.cfg.TRAINING_HISTORY_DIR, exist_ok=True)
        history_path = os.path.join(self.cfg.TRAINING_HISTORY_DIR, 'training_history.json')
        with open(history_path, 'w') as f:
            json.dump(self.tracker.history, f, indent=2, default=str)
        print(f"Training history saved to: {history_path}")

        self.cfg.dump_effective_config()

def check_os_days_column(cfg: Config):
    """Check os_days_original exists."""
    train_info_path = os.path.join(cfg.TRAIN_DATA_PATH, 'patient_info.csv')

    if not os.path.exists(train_info_path):
        print(f"[WARNING] Cannot find {train_info_path}")
        return

    df = pd.read_csv(train_info_path)
    has_original = 'os_days_original' in df.columns

    print("\n" + "="*70)
    print("OS DAYS COLUMN CHECK")
    print("="*70)
    print(f"os_days_original present: {has_original}")
    print("="*70)


# ==================== Knowledge Distillation Training ====================

def train_student_distillation(cfg: Config, device: str = 'cuda') -> Dict[str, Any]:
    """Train image-only student model via knowledge distillation from teacher.

    Implements Step 4 from the modality collapse prevention strategy:
    - Cox head: MSE on teacher vs student risk scores (output distillation)
    - Discrete head: per-bin BCE on hazard probabilities (output distillation)
    - Feature-level: cosine similarity on fused representations
    - Supervised: direct survival loss on ground-truth labels

    Loss: L = α_surv * L_surv + α_output * L_output_distill + α_feature * L_feature_distill

    Args:
        cfg: Configuration object (must have DISTILLATION settings and teacher checkpoint)
        device: Device string ('cuda' or 'cpu')

    Returns:
        Dict with best_epoch, best_score, student_model_path, history
    """
    from .model import create_model, create_student_model
    from .dataset import PatientSurvivalDataset

    device = torch.device(device if torch.cuda.is_available() else 'cpu')
    dist_cfg = cfg.DISTILLATION
    expression_only = getattr(dist_cfg, 'EXPRESSION_ONLY_MODE', False)
    use_expression = getattr(dist_cfg, 'STUDENT_USE_EXPRESSION', False)

    # Clinical-aware mode: student receives image + summary clinical
    use_summary_clinical = getattr(dist_cfg, 'STUDENT_USE_SUMMARY_CLINICAL', False)
    if expression_only:
        use_summary_clinical = False  # expression-only: no labs

    # Always zero mutation channel for student (external data lacks mutation info)
    zero_mutation_channel = True

    if expression_only:
        student_type = "Expression-Only (1-channel, no clinical)"
    elif use_summary_clinical and not use_expression:
        student_type = "DeepInsight CNN + Baseline Clinical"
    elif use_expression:
        student_type = "Dual-Path (Expression MLP + Image CNN)"
    elif use_summary_clinical:
        student_type = "Image + Summary Clinical"
    else:
        student_type = "Image-Only"

    print("\n" + "=" * 80)
    print(f"KNOWLEDGE DISTILLATION: Teacher -> {student_type} Student")
    print("=" * 80)
    print(f"  α_surv={dist_cfg.ALPHA_SURV}, α_output={dist_cfg.ALPHA_OUTPUT}, "
          f"α_feature={dist_cfg.ALPHA_FEATURE}")
    print(f"  Student epochs={dist_cfg.STUDENT_EPOCHS}, LR={dist_cfg.STUDENT_LR}")
    print(f"  Init from teacher: {dist_cfg.INIT_FROM_TEACHER}")
    print(f"  Head type: {cfg.SURVIVAL_HEAD_TYPE}")
    if use_summary_clinical:
        lab_names = getattr(dist_cfg, 'SUMMARY_CLINICAL_LAB_NAMES', [])
        lab_indices = getattr(dist_cfg, 'SUMMARY_CLINICAL_LAB_INDICES', [])
        print(f"  Summary clinical features: {dist_cfg.STUDENT_NUM_CLINICAL_FEATURES}")
        print(f"  Clinical labs: {lab_names} (indices: {lab_indices})")
    if zero_mutation_channel:
        print(f"  Mutation channel (ch1): ZEROED for student (simulates external deployment)")
    if expression_only:
        print(f"  EXPRESSION-ONLY MODE: ch1 zeroed 100%, no clinical features")
    if cfg.is_discrete_head():
        print(f"  Temperature (KL): {dist_cfg.TEMPERATURE}")

    # ---- 1. Load teacher model ----
    teacher_path = dist_cfg.TEACHER_CHECKPOINT or cfg.get_best_model_path()
    print(f"\n  Loading teacher from: {teacher_path}")
    checkpoint = torch.load(teacher_path, map_location='cpu', weights_only=False)
    teacher = create_model(cfg)
    teacher_sd = checkpoint.get('model_state_dict', checkpoint.get('state_dict', checkpoint))
    teacher.load_state_dict(teacher_sd)
    teacher = teacher.to(device)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad = False
    print(f"  Teacher loaded ({teacher.count_parameters(trainable_only=False):,} params, frozen)")

    # ---- 2. Create student model ----
    # Auto-detect n_genes from dataset for dual-path student
    use_expression = getattr(dist_cfg, 'STUDENT_USE_EXPRESSION', False)
    if use_expression:
        # Need dataset first to get n_genes
        _probe_dataset = PatientSurvivalDataset(cfg, split='train')
        n_genes = getattr(_probe_dataset, '_n_genes', 0)
        if n_genes > 0:
            dist_cfg.STUDENT_N_GENES = n_genes
            print(f"  Dual-path mode: detected {n_genes} genes from expression data")
        else:
            print(f"  [WARN] Expression data not found, falling back to image-only")
            dist_cfg.STUDENT_USE_EXPRESSION = False
            use_expression = False
        del _probe_dataset  # free memory

    student = create_student_model(cfg)

    # Initialize student image encoder from teacher's image encoder
    if dist_cfg.INIT_FROM_TEACHER and hasattr(teacher, 'image_encoder') and teacher.image_encoder is not None:
        teacher_img_sd = teacher.image_encoder.state_dict()
        missing, unexpected = student.image_encoder.load_state_dict(teacher_img_sd, strict=False)
        n_loaded = len(teacher_img_sd) - len(missing)
        print(f"  Student image encoder initialized from teacher "
              f"({n_loaded} params loaded, {len(missing)} missing, {len(unexpected)} unexpected)")

        # Also copy t_embedding if available
        if student.t_embedding is not None and hasattr(teacher, 't_embedding') and teacher.t_embedding is not None:
            try:
                student.t_embedding.load_state_dict(teacher.t_embedding.state_dict())
                print(f"  Student t_embedding initialized from teacher")
            except Exception as e:
                print(f"  [WARN] Could not copy t_embedding: {e}")

    student = student.to(device)
    trainable = student.count_parameters(trainable_only=True)
    total = student.count_parameters(trainable_only=False)
    print(f"  Student created ({total:,} total, {trainable:,} trainable)")

    # ---- 3. Dataset and loaders ----
    print("\n  Loading datasets...")
    train_dataset = PatientSurvivalDataset(cfg, split='train')
    student_landmarks = dist_cfg.STUDENT_LANDMARKS or list(cfg.PRIMARY_LANDMARKS)
    val_loaders = create_multi_t_val_loaders(cfg, train_dataset, t_list=student_landmarks)
    print(f"  Train patients: {len(train_dataset)}, Val t-values: {list(val_loaders.keys())}")
    print(f"  Student landmarks: {student_landmarks}")

    # ---- 4. Optimizer and scheduler ----
    param_groups = student.get_parameter_groups(dist_cfg.STUDENT_LR)
    optimizer = torch.optim.AdamW(param_groups, weight_decay=dist_cfg.STUDENT_WEIGHT_DECAY)
    scheduler = WarmupCosineScheduler(
        optimizer,
        warmup_epochs=dist_cfg.STUDENT_WARMUP_EPOCHS,
        total_epochs=dist_cfg.STUDENT_EPOCHS,
        min_lr=getattr(cfg, 'MIN_LR', 1e-6)
    )

    # ---- 5. Loss functions ----
    survival_criterion = SurvivalCriterion(cfg)
    early_stopping = EarlyStopping(
        patience=dist_cfg.STUDENT_PATIENCE,
        mode='max',
        min_epoch=dist_cfg.STUDENT_MIN_EPOCH
    )

    ema_decay = getattr(dist_cfg, 'STUDENT_EMA_DECAY', 0.998)
    student_ema = ModelEMA(student, decay=ema_decay, warmup_steps=100)

    student_es_ema_value = None
    student_es_ema_alpha = getattr(cfg.EARLY_STOPPING, 'EMA_ALPHA', 0.35)

    # Epoch sampler (reuse patient-level approach)
    from .dataset import PatientEpochSampler
    epoch_sampler = PatientEpochSampler(
        dataset=train_dataset,
        cfg=cfg,
        batch_size=dist_cfg.STUDENT_BATCH_SIZE,
        min_events_per_batch=cfg.MIN_EVENTS_PER_BATCH,
        random_seed=cfg.RANDOM_SEED
    )

    # ---- 6. Training loop ----
    student_path = cfg.get_student_model_path()
    best_score = -np.inf
    best_epoch = 0
    history = []

    scaler = GradScaler() if cfg.AMP else None
    grad_accum = dist_cfg.STUDENT_GRAD_ACCUM

    print(f"\n  Starting distillation training ({dist_cfg.STUDENT_EPOCHS} epochs)...")
    print(f"  Grad accumulation: {grad_accum} steps")
    print(f"  Batch size: {dist_cfg.STUDENT_BATCH_SIZE}")
    print(f"  Monitor: val_auc_1y_avg (EMA alpha={student_es_ema_alpha})")
    print(f"  min_epoch={dist_cfg.STUDENT_MIN_EPOCH}, patience={dist_cfg.STUDENT_PATIENCE}")
    print(f"  Model Weight EMA: decay={ema_decay}")
    print(f"  Student landmarks: {student_landmarks}")
    print("=" * 80 + "\n")

    for epoch in range(1, dist_cfg.STUDENT_EPOCHS + 1):
        student.train()
        epoch_sampler.set_epoch(epoch)

        total_loss = 0.0
        total_surv_loss = 0.0
        total_output_loss = 0.0
        total_feature_loss = 0.0
        n_batches = 0

        optimizer.zero_grad()
        batches = epoch_sampler.get_batches()

        for batch_idx, batch_items in enumerate(batches):
            samples = [train_dataset.get_sample_at_t(patient_idx, t_month)
                       for patient_idx, t_month in batch_items]
            batch = _collate_student_batch(samples)
            batch = to_device(batch, str(device))

            # Extract summary clinical features for partial-modality student
            if use_summary_clinical and 'lab_values' in batch:
                batch = _extract_summary_clinical(batch, cfg)

            n_events = batch['os_status'].sum().item()
            if n_events < 1 and not cfg.is_discrete_head():
                continue

            # Validate t-fixed batch
            if 't_month' in batch:
                assert_t_fixed_batch(batch['t_month'],
                                     context=f"distill epoch={epoch}, batch={batch_idx}")

            # Image augmentation for student training
            batch = apply_image_augmentation(batch, cfg)

            if getattr(cfg, 'FEATURE_NOISE_ENABLED', False):
                batch = apply_feature_noise(batch, cfg, epoch)

            if zero_mutation_channel and 'image' in batch and batch['image'].dim() == 4:
                student_image = batch['image'].clone()
                if student_image.shape[1] > 1:
                    student_image[:, 1, :, :] = 0.0
                batch['_student_image'] = student_image

            # --- Forward passes ---
            with torch.no_grad():
                teacher_out = teacher(batch)

            # Swap image for student forward (zero mutation channel)
            if '_student_image' in batch:
                _orig_image = batch['image']
                batch['image'] = batch['_student_image']

            if cfg.AMP and scaler is not None:
                with autocast():
                    student_out = student(batch)
                    loss, surv_l, out_l, feat_l = _distillation_loss(
                        cfg, dist_cfg, survival_criterion,
                        student_out, teacher_out,
                        batch['os_days'], batch['os_status']
                    )
                    loss = loss / grad_accum
                scaler.scale(loss).backward()
            else:
                student_out = student(batch)
                loss, surv_l, out_l, feat_l = _distillation_loss(
                    cfg, dist_cfg, survival_criterion,
                    student_out, teacher_out,
                    batch['os_days'], batch['os_status']
                )
                loss = loss / grad_accum
                loss.backward()

            # Restore original image after student forward
            if '_student_image' in batch:
                batch['image'] = _orig_image
                del batch['_student_image']

            total_loss += loss.item() * grad_accum
            total_surv_loss += surv_l
            total_output_loss += out_l
            total_feature_loss += feat_l
            n_batches += 1

            # Optimizer step
            if (batch_idx + 1) % grad_accum == 0:
                if cfg.AMP and scaler is not None:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(student.parameters(), cfg.GRAD_CLIP)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(student.parameters(), cfg.GRAD_CLIP)
                    optimizer.step()
                student_ema.update(student)
                optimizer.zero_grad()

        if len(batches) % grad_accum != 0:
            if cfg.AMP and scaler is not None:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(student.parameters(), cfg.GRAD_CLIP)
                scaler.step(optimizer)
                scaler.update()
            else:
                torch.nn.utils.clip_grad_norm_(student.parameters(), cfg.GRAD_CLIP)
                optimizer.step()
            student_ema.update(student)
            optimizer.zero_grad()

        scheduler.step(epoch)

        student_ema.apply_shadow(student)
        student.eval()
        val_metrics = _validate_student(student, val_loaders, cfg, str(device))
        student_ema.restore(student)

        c_vals = [val_metrics.get(f'val_c_t{t}', np.nan) for t in student_landmarks]
        c_avg = np.nanmean(c_vals) if any(not np.isnan(v) for v in c_vals) else 0.5

        auc_vals = [val_metrics.get(f'val_auc1y_t{t}', np.nan) for t in student_landmarks]
        auc_avg = np.nanmean(auc_vals) if any(not np.isnan(v) for v in auc_vals) else np.nan

        avg_loss = total_loss / max(n_batches, 1)
        avg_surv = total_surv_loss / max(n_batches, 1)
        avg_out = total_output_loss / max(n_batches, 1)
        avg_feat = total_feature_loss / max(n_batches, 1)

        if not np.isnan(auc_avg):
            if student_es_ema_value is None:
                student_es_ema_value = auc_avg
            else:
                student_es_ema_value = (student_es_ema_alpha * auc_avg +
                                        (1 - student_es_ema_alpha) * student_es_ema_value)
            monitor_val = student_es_ema_value
        else:
            monitor_val = c_avg

        epoch_record = {
            'epoch': epoch,
            'train_loss': avg_loss,
            'train_surv_loss': avg_surv,
            'train_output_loss': avg_out,
            'train_feature_loss': avg_feat,
            'val_c_avg_landmarks': c_avg,
            'val_auc_1y_avg_landmarks': auc_avg,
            'monitor_val': monitor_val,
            **val_metrics,
        }
        history.append(epoch_record)

        if epoch <= 5 or epoch % 10 == 0 or epoch == dist_cfg.STUDENT_EPOCHS:
            auc_str = f", AUC@1y={auc_avg:.4f}" if not np.isnan(auc_avg) else ""
            ema_str = f", EMA={monitor_val:.4f}" if student_es_ema_value is not None else ""
            print(f"  [Distill E{epoch:3d}] loss={avg_loss:.4f} "
                  f"(surv={avg_surv:.4f}, out={avg_out:.4f}, feat={avg_feat:.4f}) | "
                  f"val_C_avg={c_avg:.4f}{auc_str}{ema_str}")

        improved = early_stopping(monitor_val, epoch)
        if improved:
            best_score = monitor_val
            best_epoch = epoch
            student_ema.apply_shadow(student)
            save_checkpoint(student, optimizer, epoch,
                            {'val_c_avg_landmarks': c_avg,
                             'val_auc_1y_avg_landmarks': auc_avg,
                             'monitor_val': monitor_val,
                             'ema_enabled': True,
                             **val_metrics},
                            student_path, config=cfg)
            student_ema.restore(student)

        if early_stopping.early_stop:
            print(f"\n  Early stopping at epoch {epoch} "
                  f"(best={best_epoch}, monitor={best_score:.4f})")
            break

    print(f"\n  Distillation complete. Best epoch={best_epoch}, monitor={best_score:.4f}")
    print(f"  Student saved to: {student_path}")

    return {
        'best_epoch': best_epoch,
        'best_score': best_score,
        'student_model_path': student_path,
        'history': history,
    }


def _collate_student_batch(samples: list) -> Dict[str, torch.Tensor]:
    """Collate a list of dataset samples into a batch dict.

    Handles variable keys across samples by only including keys present in all samples.
    """
    if not samples:
        return {}

    # Find common keys (all samples must have these)
    common_keys = set(samples[0].keys())
    for s in samples[1:]:
        common_keys &= set(s.keys())

    batch = {}
    for key in common_keys:
        vals = [s[key] for s in samples]
        if isinstance(vals[0], torch.Tensor):
            batch[key] = torch.stack(vals, dim=0)
        elif isinstance(vals[0], (int, float)):
            batch[key] = torch.tensor(vals)
        elif isinstance(vals[0], np.ndarray):
            batch[key] = torch.tensor(np.stack(vals, axis=0))
        else:
            batch[key] = vals  # keep as list for non-numeric
    return batch


def _extract_summary_clinical(batch: Dict[str, torch.Tensor], cfg) -> Dict[str, torch.Tensor]:
    """Extract baseline lab values as summary clinical features for student.

    Uses SUMMARY_CLINICAL_LAB_INDICES to select specific labs available
    in external datasets (e.g., HGB, CREAT, ALB, LDH, B2M).

    If the dataset already provides 'summary_clinical' in the batch
    (from PatientSurvivalDataset._extract_summary_clinical), uses that directly.
    Otherwise, extracts from lab_values on the fly.

    Args:
        batch: Dict with 'lab_values' [B, T, num_labs] and 'lab_mask' [B, T, num_labs]
        cfg: Config with DISTILLATION settings

    Returns:
        batch with added 'summary_clinical' [B, num_features]
    """
    batch = dict(batch)  # shallow copy

    # If dataset already provides summary_clinical, use it directly
    if 'summary_clinical' in batch and batch['summary_clinical'].shape[-1] == cfg.DISTILLATION.STUDENT_NUM_CLINICAL_FEATURES:
        return batch

    lab_values = batch.get('lab_values')
    lab_mask = batch.get('lab_mask')
    dist_cfg = cfg.DISTILLATION
    n_feats = dist_cfg.STUDENT_NUM_CLINICAL_FEATURES
    lab_indices = getattr(dist_cfg, 'SUMMARY_CLINICAL_LAB_INDICES', list(range(n_feats)))

    if lab_values is None:
        # No labs available — provide zeros
        B = batch['image'].shape[0] if 'image' in batch else 1
        device = batch.get('image', torch.zeros(1)).device
        batch['summary_clinical'] = torch.zeros(B, n_feats, device=device)
        return batch

    B, T, L = lab_values.shape

    # For each patient, find the last observed value within window for each selected lab
    if 't_month' in batch:
        t_idx = batch['t_month'].long()  # [B], 1-indexed months
        # Build summary by searching backwards for last observed value
        summary = torch.zeros(B, n_feats, device=lab_values.device)
        for feat_i, lab_i in enumerate(lab_indices):
            if lab_i >= L:
                continue
            for b in range(B):
                t_max = min(int(t_idx[b].item()), T)
                for t in range(t_max - 1, -1, -1):
                    if lab_mask is not None and lab_mask[b, t, lab_i] > 0:
                        summary[b, feat_i] = lab_values[b, t, lab_i]
                        break
    else:
        # Fallback: use last timepoint
        all_labs = lab_values[:, -1, :]  # [B, L]
        if lab_mask is not None:
            all_labs = all_labs * lab_mask[:, -1, :]
        # Select specific lab indices
        summary = torch.stack([
            all_labs[:, li] if li < L else torch.zeros(B, device=lab_values.device)
            for li in lab_indices
        ], dim=1)  # [B, n_feats]

    batch['summary_clinical'] = summary
    return batch


def _distillation_loss(
    cfg: Config,
    dist_cfg,
    survival_criterion: nn.Module,
    student_out: Dict[str, torch.Tensor],
    teacher_out: Dict[str, torch.Tensor],
    os_days: torch.Tensor,
    os_status: torch.Tensor,
) -> Tuple[torch.Tensor, float, float, float]:
    """Compute combined distillation loss.

    Returns:
        (total_loss, surv_loss_val, output_loss_val, feature_loss_val)
    """
    device = os_days.device
    alpha_surv = dist_cfg.ALPHA_SURV
    alpha_output = dist_cfg.ALPHA_OUTPUT
    alpha_feature = dist_cfg.ALPHA_FEATURE

    total_loss = torch.tensor(0.0, device=device, requires_grad=True)
    surv_val = 0.0
    out_val = 0.0
    feat_val = 0.0

    # --- 1. Supervised survival loss ---
    if alpha_surv > 0:
        surv_loss = survival_criterion(student_out, os_days, os_status)
        total_loss = total_loss + alpha_surv * surv_loss
        surv_val = surv_loss.item()

    # --- 2. Output-level distillation ---
    if alpha_output > 0:
        if cfg.is_discrete_head():
            # Per-bin BCE: treat teacher hazard probabilities as soft targets
            s_logits = student_out.get('hazard_logits')
            t_logits = teacher_out.get('hazard_logits')
            if s_logits is not None and t_logits is not None:
                t_probs = torch.sigmoid(t_logits / dist_cfg.TEMPERATURE).detach()
                s_probs = torch.sigmoid(s_logits / dist_cfg.TEMPERATURE)
                # Binary cross-entropy per bin
                output_loss = nn.functional.binary_cross_entropy(
                    s_probs.clamp(1e-7, 1 - 1e-7),
                    t_probs,
                    reduction='mean'
                ) * (dist_cfg.TEMPERATURE ** 2)
                total_loss = total_loss + alpha_output * output_loss
                out_val = output_loss.item()
        else:
            # Cox head: MSE on risk scores
            s_risk = student_out.get('risk_score', student_out.get('log_hazard'))
            t_risk = teacher_out.get('risk_score', teacher_out.get('log_hazard'))
            if s_risk is not None and t_risk is not None:
                t_risk = t_risk.detach()
                output_loss = nn.functional.mse_loss(s_risk, t_risk)
                total_loss = total_loss + alpha_output * output_loss
                out_val = output_loss.item()

    # --- 3. Feature-level distillation (cosine similarity) ---
    if alpha_feature > 0:
        s_feat = student_out.get('fused_features')
        t_feat = teacher_out.get('fused_features')
        if s_feat is not None and t_feat is not None:
            t_feat = t_feat.detach()
            # Project student features to teacher dim if sizes differ
            if s_feat.shape[-1] != t_feat.shape[-1]:
                # Use simple linear projection (created lazily)
                # For simplicity, use MSE on L2-normalized features
                s_norm = nn.functional.normalize(s_feat, dim=-1)
                t_norm = nn.functional.normalize(t_feat, dim=-1)
                feature_loss = 1.0 - (s_norm * t_norm).sum(dim=-1).mean()
            else:
                cos_sim = nn.functional.cosine_similarity(s_feat, t_feat, dim=-1)
                feature_loss = 1.0 - cos_sim.mean()
            total_loss = total_loss + alpha_feature * feature_loss
            feat_val = feature_loss.item()

    return total_loss, surv_val, out_val, feat_val


def _validate_student(
    student: nn.Module,
    val_loaders: Dict[int, 'DataLoader'],
    cfg: Config,
    device: str,
) -> Dict[str, float]:
    """Validate student model on multi-t validation loaders.

    Returns per-t C-index and AUC@1y metrics.
    """
    student.eval()
    metrics = {}
    expression_only = getattr(cfg.DISTILLATION, 'EXPRESSION_ONLY_MODE', False)
    use_summary_clinical = getattr(cfg.DISTILLATION, 'STUDENT_USE_SUMMARY_CLINICAL', False)
    if expression_only:
        use_summary_clinical = False

    for t_month, loader in val_loaders.items():
        all_risks = []
        all_times = []
        all_events = []

        with torch.no_grad():
            for batch in loader:
                batch = to_device(batch, device)
                if use_summary_clinical and 'lab_values' in batch:
                    batch = _extract_summary_clinical(batch, cfg)
                # Always zero mutation channel for student validation
                if 'image' in batch and batch['image'].dim() == 4:
                    if batch['image'].shape[1] > 1:
                        batch['image'] = batch['image'].clone()
                        batch['image'][:, 1, :, :] = 0.0
                output = student(batch)

                risk = output.get('risk_score', output.get('log_hazard'))
                if risk is None:
                    continue

                all_risks.append(risk.cpu().numpy().flatten())
                all_times.append(batch['os_days'].cpu().numpy().flatten())
                all_events.append(batch['os_status'].cpu().numpy().flatten())

        if not all_risks:
            continue

        risks = np.concatenate(all_risks)
        times = np.concatenate(all_times)
        events = np.concatenate(all_events)

        # C-index
        try:
            c_idx = compute_c_index(risks, times, events)
            metrics[f'val_c_t{t_month}'] = c_idx
        except Exception:
            metrics[f'val_c_t{t_month}'] = np.nan

        # AUC@1y (time-dependent)
        try:
            auc_1y = compute_time_dependent_auc_ipcw(
                risks, times, events,
                horizon=365.0,
            )
            metrics[f'val_auc1y_t{t_month}'] = auc_1y
        except Exception:
            metrics[f'val_auc1y_t{t_month}'] = np.nan

    return metrics


# ==================== Main Training Function ====================

def train_dynamic_model(cfg: Config, auto_tune_small: bool = False) -> Dict[str, Any]:
    """
 Main training entry point.

 Uses patient-level training where each patient contributes one (patient, t)
 pair per epoch, with t assigned based on curriculum strategy.

 Args:
     cfg: Configuration object
     auto_tune_small: If True, automatically applies small-dataset overrides
         (recommended for datasets with < 1000 patients). Enables Model Weight
         EMA, feature noise, ranking loss, and tighter regularization.
 """
    from .model import create_model, print_model_info
    from .dataset import PatientSurvivalDataset

    device = torch.device(cfg.DEVICE if torch.cuda.is_available() else 'cpu')

    monitor_metric = getattr(cfg.EARLY_STOPPING, 'MONITOR', 'val_auc_1y_avg_landmarks')

    print("\n" + "=" * 80)
    print("TRAINING PIPELINE")
    print("=" * 80)
    print(f"Primary landmarks: {cfg.PRIMARY_LANDMARKS}")
    print(f"Monitoring metric: {monitor_metric}")

    print_model_info(cfg)
    check_os_days_column(cfg)

    cfg.create_dirs()

    # Load patient-level training dataset
    print("\nLoading training dataset...")
    train_dataset = PatientSurvivalDataset(cfg, split='train')

    # Auto-detect small dataset and apply overrides
    n_patients = len(train_dataset)
    if auto_tune_small or (n_patients < 1000 and not getattr(cfg, '_small_overrides_applied', False)):
        if auto_tune_small or getattr(cfg, 'AUTO_TUNE_SMALL_DATASET', True):
            apply_small_dataset_overrides(cfg, n_patients)
            cfg._small_overrides_applied = True

    print("\nCreating validation loaders...")
    val_loaders = create_multi_t_val_loaders(cfg, train_dataset)

    print("\nCreating model...")
    model = create_model(cfg)

    total_params = model.count_parameters(trainable_only=False)
    trainable_params = model.count_parameters(trainable_only=True)
    print(f"  Total parameters: {total_params:,}")
    print(f"  Trainable parameters: {trainable_params:,}")

    # Build optimizer (always use param groups for proper LR control per modality)
    param_groups = model.get_parameter_groups(cfg.LEARNING_RATE)
    optimizer = torch.optim.AdamW(param_groups, weight_decay=cfg.WEIGHT_DECAY)

    # Create trainer
    trainer = PatientLevelTrainer(
        cfg=cfg,
        model=model,
        train_dataset=train_dataset,
        val_loaders=val_loaders,
        optimizer=optimizer,
        device=str(device)
    )

    results = trainer.train(fit_breslow=True, save_artifacts=True)
    return results


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='Train Dynamic-t Survival Model')
    parser.add_argument('--max_t', type=int, default=18)
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--epochs', type=int, default=None)

    args = parser.parse_args()

    set_seed(args.seed)

    cfg = Config(landmark_months=args.max_t, dynamic_mode=True)
    cfg.DEVICE = args.device
    cfg.RANDOM_SEED = args.seed

    if args.epochs is not None:
        cfg.NUM_EPOCHS = args.epochs

    cfg.print_config()

    results = train_dynamic_model(cfg)

    print("\n" + "=" * 80)
    print("TRAINING COMPLETE")
    print("=" * 80)
    print(f"Best epoch: {results['best_epoch']}")
    print(f"Best metric: {results['best_score']:.4f}")
