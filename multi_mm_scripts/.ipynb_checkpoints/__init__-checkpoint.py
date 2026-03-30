# -*- coding: utf-8 -*-
"""
MMRF Multimodal Survival Analysis Package

Local-only package for dynamic-t survival prediction using
multimodal data (labs, drugs, images, demographics).

Install:
    cd <repo_root> && pip install -e .

Run:
    python -m mmrf.main_pipeline --all --device cuda

Import examples:
    from mmrf.config import Config
    from mmrf.risk import RiskStratifier, ThresholdCalculator, load_thresholds
    from mmrf.train import train_dynamic_model
    from mmrf.predict import SurvivalPredictor
    from mmrf.evaluate import run_complete_evaluation
"""

__version__ = "0.10.0"
