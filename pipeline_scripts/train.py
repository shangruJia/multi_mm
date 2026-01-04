# -*- coding: utf-8 -*-
"""
Training Pipeline

Features:
- Warmup + Cosine LR schedule
- Dynamic binary loss weight
- Modality Dropout (auto-disabled for single modality)
- Mixed precision training
- Early stopping and checkpointing
"""

import os
import time
import json
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.cuda.amp import autocast, GradScaler
from torch.utils.tensorboard import SummaryWriter

from config import Config
from dataset import create_dataloaders
from model import create_model
from utils import CombinedLoss, EarlyStopping, evaluate_model, set_seed, create_modality_dropout


class WarmupCosineScheduler:
    """Learning rate scheduler with linear warmup followed by cosine annealing"""
    
    def __init__(self, optimizer, warmup_epochs: int, total_epochs: int, 
                 min_lr: float, base_lr: float):
        self.optimizer = optimizer
        self.warmup_epochs = warmup_epochs
        self.total_epochs = total_epochs
        self.min_lr = min_lr
        self.base_lr = base_lr
        self.current_epoch = 0
    
    def step(self) -> float:
        """Update learning rate for the next epoch"""
        self.current_epoch += 1
        
        if self.current_epoch <= self.warmup_epochs:
            lr = self.base_lr * self.current_epoch / self.warmup_epochs
        else:
            progress = (self.current_epoch - self.warmup_epochs) / \
                      (self.total_epochs - self.warmup_epochs)
            lr = self.min_lr + (self.base_lr - self.min_lr) * \
                 0.5 * (1.0 + np.cos(np.pi * progress))
        
        for param_group in self.optimizer.param_groups:
            param_group['lr'] = lr
        
        return lr
    
    def get_last_lr(self) -> list:
        return [group['lr'] for group in self.optimizer.param_groups]


class Trainer:
    """Main training manager for the multi-modal survival model"""
    
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.device = torch.device(cfg.DEVICE)
        cfg.create_dirs()
        set_seed(cfg.RANDOM_SEED)
        
        self.writer = SummaryWriter(cfg.LOGS_DIR) if cfg.TENSORBOARD else None
        
        self.modality_dropout = None
        if cfg.USE_MODALITY_DROPOUT:
            self.modality_dropout = create_modality_dropout(cfg)
            if self.modality_dropout is not None:
                print(f"Modality Dropout enabled: prob={cfg.MODALITY_DROPOUT_PROB}, " +
                      f"start_epoch={cfg.MODALITY_DROPOUT_START_EPOCH}")
            else:
                print("Modality Dropout auto-disabled (not enough droppable modalities)")
        else:
            print("Modality Dropout disabled by config")
        
        self.history = {
            'train_loss': [],
            'learning_rate': [],
            'binary_loss_weight': [],
            'val_c_index': [],
            'val_ipcw_auc_2y': [],
            'val_auprc': [],
            'val_brier': [],
            'modality_dropout_stats': []
        }
        
        self.best_metric = -np.inf if cfg.MONITOR_MODE == 'max' else np.inf
        self.best_epoch = 0
        
        print("\n" + "=" * 80)
        print("TRAINER INITIALIZED")
        print("=" * 80)
        print(f"Device: {self.device}")
        print(f"Warmup: {cfg.WARMUP_EPOCHS} epochs")
        print(f"Monitor: {cfg.MONITOR_METRIC} ({cfg.MONITOR_MODE})")
        print(f"Active modalities: {cfg.get_modality_config_string()}")
        print("=" * 80 + "\n")
    
    def train(self) -> Tuple[nn.Module, Dict, torch.utils.data.DataLoader, torch.utils.data.Dataset]:
        """Execute complete training pipeline"""
        cfg = self.cfg
        
        train_loader, val_loader, train_dataset, val_dataset = create_dataloaders(cfg)
        
        model = create_model(cfg)
        model = model.to(self.device)
        
        criterion = CombinedLoss(
            cox_weight=cfg.COX_LOSS_WEIGHT,
            binary_weight=cfg.BINARY_LOSS_WEIGHT_START
        )
        
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=cfg.LEARNING_RATE,
            weight_decay=cfg.WEIGHT_DECAY
        )
        
        scheduler = WarmupCosineScheduler(
            optimizer,
            warmup_epochs=cfg.WARMUP_EPOCHS,
            total_epochs=cfg.NUM_EPOCHS,
            min_lr=cfg.MIN_LR,
            base_lr=cfg.LEARNING_RATE
        )
        
        scaler = GradScaler() if cfg.AMP else None
        
        early_stopping = EarlyStopping(
            patience=cfg.EARLY_STOPPING_PATIENCE,
            mode=cfg.MONITOR_MODE
        )
        
        print("\n" + "=" * 80)
        print("STARTING TRAINING")
        print("=" * 80 + "\n")
        
        for epoch in range(1, cfg.NUM_EPOCHS + 1):
            epoch_start = time.time()
            
            current_lr = scheduler.step()
            current_binary_weight = cfg.get_binary_loss_weight(epoch)
            criterion.binary_weight = current_binary_weight
            
            use_dropout_this_epoch = (
                cfg.should_use_modality_dropout(epoch) and 
                self.modality_dropout is not None
            )
            
            train_loss, dropout_stats = self._train_epoch(
                model, train_loader, criterion, optimizer, scaler, 
                epoch, use_dropout_this_epoch
            )
            
            val_metrics = evaluate_model(
                model, val_loader, self.device,
                cfg=cfg,
                train_dataset=train_dataset,
                split='val'
            )
            
            self.history['train_loss'].append(train_loss)
            self.history['learning_rate'].append(current_lr)
            self.history['binary_loss_weight'].append(current_binary_weight)
            self.history['modality_dropout_stats'].append(dropout_stats)
            
            for k, v in val_metrics.items():
                key = f'val_{k}'
                if key in self.history:
                    self.history[key].append(v)
            
            if self.writer:
                self.writer.add_scalar('Loss/train', train_loss, epoch)
                self.writer.add_scalar('Training/lr', current_lr, epoch)
                self.writer.add_scalar('Training/binary_weight', current_binary_weight, epoch)
                
                if dropout_stats:
                    for modality, freq in dropout_stats.items():
                        self.writer.add_scalar(f'Dropout/{modality}', freq, epoch)
                
                for k, v in val_metrics.items():
                    self.writer.add_scalar(f'Metrics/{k}', v, epoch)
            
            current_metric = val_metrics.get(cfg.MONITOR_METRIC, 0.0)
            is_best = self._is_better(current_metric, self.best_metric)
            
            if is_best:
                self.best_metric = current_metric
                self.best_epoch = epoch
                self._save_checkpoint(model, optimizer, epoch, val_metrics, is_best=True)
            
            if epoch % cfg.SAVE_CHECKPOINT_EVERY == 0:
                self._save_checkpoint(model, optimizer, epoch, val_metrics, is_best=False)
            
            if epoch % cfg.LOG_EPOCH_INTERVAL == 0 or is_best:
                epoch_time = time.time() - epoch_start
                self._print_epoch_summary(
                    epoch, train_loss, val_metrics, 
                    current_lr, current_binary_weight, epoch_time, 
                    is_best, use_dropout_this_epoch, dropout_stats
                )
            
            if early_stopping(current_metric):
                print(f"\nEarly stopping triggered at epoch {epoch}")
                print(f"Best {cfg.MONITOR_METRIC}: {self.best_metric:.4f} at epoch {self.best_epoch}")
                break
        
        self._save_checkpoint(model, optimizer, epoch, val_metrics, is_best=False, final=True)
        
        best_model_path = os.path.join(cfg.CHECKPOINT_DIR, 'best_model.pth')
        if not os.path.exists(best_model_path):
            print(f"  [WARNING] No best model found, saving current as best")
            self._save_checkpoint(model, optimizer, epoch, val_metrics, is_best=True)
        
        history_path = os.path.join(cfg.RESULTS_DIR, 'training_history.json')
        with open(history_path, 'w') as f:
            json.dump(self.history, f, indent=2)
        
        if self.modality_dropout is not None:
            print("\n" + "=" * 80)
            print("MODALITY DROPOUT STATISTICS")
            print("=" * 80)
            final_stats = self.modality_dropout.get_statistics()
            print(f"Total applications: {self.modality_dropout.total_applications}")
            for modality, freq in final_stats.items():
                print(f"  {modality}: {freq:.2%}")
            print("=" * 80 + "\n")
        
        print("\n" + "=" * 80)
        print("TRAINING COMPLETE")
        print("=" * 80)
        print(f"Best {cfg.MONITOR_METRIC}: {self.best_metric:.4f} at epoch {self.best_epoch}")
        print(f"Training history saved: {history_path}")
        print("=" * 80 + "\n")
        
        if self.writer:
            self.writer.close()
        
        return model, self.history, val_loader, val_dataset
    
    def _train_epoch(self, model, dataloader, criterion, optimizer, scaler, 
                     epoch: int, use_modality_dropout: bool) -> Tuple[float, Dict]:
        """Train for one epoch"""
        model.train()
        epoch_loss = 0.0
        n_batches = len(dataloader)
        cox_skip_count = 0
        
        if self.modality_dropout is not None:
            self.modality_dropout.reset_statistics()
        
        for batch_idx, batch in enumerate(dataloader, 1):
            batch = {k: (v.to(self.device) if isinstance(v, torch.Tensor) else v)
                     for k, v in batch.items()}
            
            if use_modality_dropout and self.modality_dropout is not None:
                batch, dropout_mask = self.modality_dropout.apply(batch, training=True)
            
            optimizer.zero_grad()
            
            if scaler is not None:
                with autocast():
                    outputs = model(batch)
                    loss, loss_dict = criterion(outputs, batch)
                
                scaler.scale(loss).backward()
                
                if self.cfg.GRAD_CLIP > 0:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), self.cfg.GRAD_CLIP)
                
                scaler.step(optimizer)
                scaler.update()
            else:
                outputs = model(batch)
                loss, loss_dict = criterion(outputs, batch)
                loss.backward()
                
                if self.cfg.GRAD_CLIP > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), self.cfg.GRAD_CLIP)
                
                optimizer.step()
            
            epoch_loss += loss.item()
            
            if loss_dict.get('cox_skipped', False):
                cox_skip_count += 1
            
            if self.writer and batch_idx % self.cfg.LOG_INTERVAL == 0:
                global_step = (epoch - 1) * n_batches + batch_idx
                self.writer.add_scalar('Loss/train_batch', loss.item(), global_step)
        
        epoch_stats = {}
        if self.modality_dropout is not None:
            epoch_stats = self.modality_dropout.get_statistics()
        
        cox_skip_ratio = cox_skip_count / n_batches
        epoch_stats['cox_skip_ratio'] = cox_skip_ratio
        
        if self.writer:
            self.writer.add_scalar('Training/cox_skip_ratio', cox_skip_ratio, epoch)
        
        if cox_skip_ratio > 0.1:
            print(f"  [WARN] Cox loss skipped in {cox_skip_ratio:.1%} of batches")
        
        return epoch_loss / n_batches, epoch_stats
    
    def _is_better(self, current: float, best: float) -> bool:
        """Check if current metric is better than best"""
        if self.cfg.MONITOR_MODE == 'max':
            return current > best
        else:
            return current < best
    
    def _save_checkpoint(self, model, optimizer, epoch: int, metrics: Dict, 
                        is_best: bool = False, final: bool = False):
        """Save model checkpoint"""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'metrics': metrics,
            'history': self.history,
            'config': {
                'LEARNING_RATE': self.cfg.LEARNING_RATE,
                'BATCH_SIZE': self.cfg.BATCH_SIZE,
                'WARMUP_EPOCHS': self.cfg.WARMUP_EPOCHS,
                'NUM_EPOCHS': self.cfg.NUM_EPOCHS,
                'USE_MODALITY_DROPOUT': self.cfg.USE_MODALITY_DROPOUT,
                'MODALITY_DROPOUT_PROB': self.cfg.MODALITY_DROPOUT_PROB,
                'USE_IMAGE': self.cfg.USE_IMAGE,
                'USE_CLINICAL': self.cfg.USE_CLINICAL,
                'USE_LABS': self.cfg.USE_LABS
            }
        }
        
        if is_best:
            path = os.path.join(self.cfg.CHECKPOINT_DIR, 'best_model.pth')
            torch.save(checkpoint, path)
            print(f"  Best model saved: {path}")
        
        if final:
            path = os.path.join(self.cfg.CHECKPOINT_DIR, 'final_model.pth')
            torch.save(checkpoint, path)
            print(f"  Final model saved: {path}")
        
        if not is_best and not final:
            path = os.path.join(self.cfg.CHECKPOINT_DIR, f'checkpoint_epoch_{epoch}.pth')
            torch.save(checkpoint, path)
    
    def _print_epoch_summary(self, epoch: int, train_loss: float, val_metrics: Dict, 
                            lr: float, binary_weight: float, epoch_time: float, 
                            is_best: bool, use_dropout: bool, dropout_stats: Dict):
        """Print training progress for current epoch"""
        best_marker = " [BEST]" if is_best else ""
        dropout_marker = " [DROPOUT]" if use_dropout else ""
        
        print(f"Epoch {epoch}/{self.cfg.NUM_EPOCHS} ({epoch_time:.1f}s){best_marker}{dropout_marker}")
        print(f"  LR: {lr:.2e}")
        
        if use_dropout and dropout_stats:
            dropout_str = ", ".join([f"{k}={v:.2%}" for k, v in dropout_stats.items() 
                                     if k != 'cox_skip_ratio'])
            if dropout_str:
                print(f"  Dropout: {dropout_str}")
        
        print(f"  Train Loss: {train_loss:.4f}")
        print(f"  C-index: {val_metrics.get('c_index', 0):.4f}")
        print(f"  TD-AUC (2y): {val_metrics.get('ipcw_auc_2y', 0):.4f}")


def main():
    """Main training function"""
    cfg = Config()
    cfg.print_config()
    
    trainer = Trainer(cfg)
    model, history, val_loader, val_dataset = trainer.train()
    
    print("\n" + "=" * 80)
    print("TRAINING PIPELINE COMPLETE")
    print("=" * 80)
    print(f"\nNext steps:")
    print(f"1. Run evaluation: python evaluate.py")
    print(f"2. Run ablation study: python ablation.py")
    print("=" * 80 + "\n")


if __name__ == '__main__':
    main()