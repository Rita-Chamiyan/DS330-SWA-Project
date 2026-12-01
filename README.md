# Stochastic Weight Averaging: Generalization and Loss-Landscape Sensitivity

**DS330 – Deep Learning**  
American University of Armenia  
Fall 2026

## Project Overview

This project investigates Stochastic Weight Averaging (SWA), introduced by Izmailov et al. (2018) in *Averaging Weights Leads to Wider Optima and Better Generalization*.

We use ResNet-20 and CIFAR-10 to study whether averaging model weights collected during SGD training improves generalization and reduces sensitivity to weight perturbations.

Our implementation is a reduced-scale investigation of the original paper rather than an exact reproduction of its experiments.

## Research Questions

- Does SWA improve generalization compared with standard SGD?
- How does weight averaging affect models trained with constant and cyclical learning rates?
- How does the number of averaged checkpoints affect validation accuracy?
- Are SWA solutions less sensitive to weight perturbations?

## Experimental Methods

| Method | Description |
|---|---|
| A | Standard SGD |
| B | Constant learning-rate SGD |
| C | Constant learning-rate SGD + SWA |
| D | Cyclical learning-rate SGD |
| E | Cyclical learning-rate SGD + SWA |

Methods B and C share the same training trajectory, as do methods D and E. This allows us to investigate the effect of weight averaging while controlling for differences in training.

## Experimental Configuration

| Parameter | Value |
|---|---|
| Dataset | CIFAR-10 |
| Architecture | ResNet-20 |
| Trainable parameters | 269,722 |
| Training images | 45,000 |
| Validation images | 5,000 |
| Test images | 10,000 |
| Optimizer | SGD |
| Momentum | 0.9 |
| Weight decay | 0.0005 |
| Batch size | 128 |
| Total epochs per method | 120 |
| Shared initial training | 90 epochs |
| Continuation phase | 30 epochs |
| Initial learning rate | 0.1 |
| Constant learning rate | 0.01 |
| Cyclical learning-rate bounds | 0.001–0.019 |
| Cycle length | 3 epochs |
| Primary SWA checkpoints | 10 |
| Random seeds | 11, 22, 33 |
| Dataset split seed | 2026 |
| Computing backend | Apple MPS |

## Training Procedure

For each random seed, ResNet-20 is trained using conventional SGD for the first 90 epochs. The resulting model weights and optimizer state are shared across three continuation trajectories.

Each trajectory continues for another 30 epochs using a conventional, constant or cyclical learning-rate schedule.

The two SWA models are constructed by averaging checkpoints from the corresponding constant and cyclical trajectories.

This design requires 180 actual training epochs per seed, resulting in 540 training epochs across all three seeds.

## Weight Averaging

The primary SWA models use ten equally weighted checkpoints collected at epochs 93, 96, 99, 102, 105, 108, 111, 114, 117 and 120.

All trainable parameters, including BatchNorm affine parameters, are included in the averaging process.

BatchNorm running statistics are recalculated using nonaugmented training images. The same recalibration procedure is applied to all five primary models.

## Additional Experiments

### Checkpoint-Window Ablation

Both SWA methods are evaluated using the last 2, 5 and 10 checkpoints, with three-epoch spacing.

An additional constant-LR diagnostic averages all 30 epoch-end checkpoints.

All ablation results are based exclusively on validation data.

### Training Dynamics

The `plot_training.py` script generates training loss, training accuracy, learning-rate schedules and training-time comparisons.

Training loss and accuracy are recorded during minibatch training with data augmentation. The figures summarize the results across three random seeds.

The learning-rate figure displays end-of-epoch values. Training-time measurements exclude model evaluation, checkpoint averaging, checkpoint storage and BatchNorm recalibration.

### Loss-Landscape Sensitivity

The `loss_landscape.py` script measures how trained models respond to normalized random perturbations of their weights.

The experiment uses:

- Three training seeds.
- Five methods per seed.
- Three random perturbation directions per seed.
- Eleven perturbation points between −0.5 and +0.5.
- Filter-wise normalization.
- Fixed biases and BatchNorm affine parameters.
- BatchNorm recalibration for nonzero perturbations.
- Validation data only.

The full experiment produces 495 recorded results, including repeated baseline entries.

The analysis measures validation loss, loss increase relative to the original model, and validation accuracy.

## Main Results

### Final Test Accuracy

| Method | Seed 11 | Seed 22 | Seed 33 | Mean accuracy |
|---|---:|---:|---:|---:|
| Standard SGD | 89.73% | 90.01% | 89.71% | 89.82% |
| Constant LR | 87.09% | 88.28% | 88.82% | 88.06% |
| Constant LR + SWA | 90.06% | 90.83% | 90.77% | 90.55% |
| Cyclical LR | 89.04% | 90.06% | 89.64% | 89.58% |
| Cyclical LR + SWA | 90.27% | 91.02% | 90.63% | 90.64% |

Both SWA methods outperform their corresponding non-averaged models in all three seeds.

### Checkpoint-Window Ablation

| Checkpoints | Constant SWA | Cyclical SWA |
|---:|---:|---:|
| 2 | 89.96% | 90.46% |
| 5 | 90.77% | 90.89% |
| 10 | 91.08% | 91.00% |

The results indicate that increasing the averaging window improves validation performance over the tested configurations.

The loss-landscape analysis also indicates that the SWA models are less sensitive to the sampled weight perturbations.

## Installation

Python 3.10 or newer is required.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Check MPS availability:

```bash
python -c "import torch; print(torch.backends.mps.is_available())"
```

CPU and CUDA are also supported by the training script.

## Running the Project

Execute the following commands from the project directory.

### 1. Automated Tests

```bash
python -m pytest -q
```

### 2. Model Training

```bash
python run.py train --device mps --seeds 11 22 33
```

### 3. Validation Analysis

```bash
python analyze.py --mode validation
```

### 4. Held-Out Test Evaluation

```bash
python run.py test --device mps --seeds 11 22 33
```

Test evaluation should only be performed after the experimental settings have been finalized.

### 5. Final Results Analysis

```bash
python analyze.py --mode test
```

### 6. Training Dynamics

```bash
python plot_training.py
```

### 7. Loss-Landscape Analysis

```bash
python loss_landscape.py --device mps --seeds 11 22 33 --directions 3 --points 11
```

The final two analysis scripts do not perform gradient-based training. Loss-landscape analysis requires saved model weights.

## Project Files

| File | Description |
|---|---|
| `run.py` | Dataset preparation, architecture, training, SWA and evaluation. |
| `analyze.py` | Statistical summaries, paired comparisons and main figures. |
| `plot_training.py` | Training dynamics and computational time figures. |
| `loss_landscape.py` | Weight perturbation analysis. |
| `requirements.txt` | Required Python packages. |
| `tests/test_core.py` | Automated implementation tests. |

Experimental outputs are stored in:

- `runs/seed_11/`
- `runs/seed_22/`
- `runs/seed_33/`
- `runs/analysis/validation/`
- `runs/analysis/test/`
- `runs/analysis/training_curves/`
- `runs/analysis/loss_landscape/`

If saved model checkpoints are excluded from the distributed archive, they must be restored or regenerated before model-dependent evaluations can be repeated.

## Generated Figures

1. Five-method accuracy comparison.
2. Checkpoint-window ablation.
3. Training loss across epochs.
4. Training accuracy across epochs.
5. Learning-rate schedules.
6. Training time by phase.
7. Validation loss under weight perturbations.
8. Increase in validation loss under weight perturbations.
9. Validation accuracy under weight perturbations.

## Limitations

The experiments use one architecture, one dataset and three random seeds. All primary models have the same fixed training budget of 120 epochs, with the continuation phase beginning after epoch 90.

The checkpoint-window experiment changes the number of checkpoints and the duration of the averaging window simultaneously.

The loss-landscape analysis measures sensitivity along selected random directions rather than the entire parameter space. Consequently, the results do not establish that SWA always finds wider minima.

Exact numerical reproducibility across hardware platforms and software versions is not guaranteed.

## References

- Izmailov et al. (2018). Averaging Weights Leads to Wider Optima and Better Generalization. https://arxiv.org/abs/1803.05407
- He et al. (2016). Deep Residual Learning for Image Recognition. https://arxiv.org/abs/1512.03385
- Krizhevsky, A. (2009). Learning Multiple Layers of Features from Tiny Images. https://www.cs.toronto.edu/~kriz/cifar.html
- PyTorch documentation. https://docs.pytorch.org/docs/stable/optim.html
