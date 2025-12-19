# YOLO-13: Unified Multi-Task LNN Perception Engine

## Overview
YOLO-13 is a novel architecture designed for autonomous drone navigation. It fuses a CSPDarknet backbone with **Liquid Neural Network (LNN)** modules to perform 5 tasks simultaneously:
1. Object Detection
2. Semantic Segmentation
3. Monocular Depth Estimation
4. Visual SLAM (Keypoints)
5. Object Tracking (ReID)

## Key Innovations
- **LNN Temporal Injection:** Uses ODE-based layers (`LiquidBlock`) in the neck to adapt processing speed based on input complexity (noise/blur).
- **Uncertainty Loss:** Automatically balances 5 different loss functions using homoscedastic uncertainty learning.
- **Bi-FPN Neck:** Efficient feature fusion for high-res SLAM and semantic segmentation.

## Usage
1. **Train:** `python train.py`
2. **Benchmark:** `python evaluate_robustness.py` (Generates noise comparison)
3. **Export:** `python export.py` (Generates ONNX for deployment)

## Results
Preliminary benchmarks show LNN variants maintain higher attention consistency under Fog and Motion Blur compared to standard CNN baselines.
