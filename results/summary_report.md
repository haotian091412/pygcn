# Optimizer Comparison Report

## Overview
This report compares the performance of different optimizers for training a Graph Convolutional Network (GCN) on the Cora dataset.

## Training Configuration
- **Epochs**: 200
- **Learning Rate**: 0.01
- **Weight Decay**: 0.0005
- **Hidden Units**: 16
- **Dropout**: 0.5

## Performance Summary

| Optimizer | Test Accuracy | Test Loss | Total Time (s) | Avg Epoch Time (s) |
|-----------|---------------|-----------|----------------|---------------------|
| SGD        | 0.3090 | 1.8824 | 1.12 | 0.0055 |
| RMSPROP    | 0.8000 | 0.7728 | 0.84 | 0.0042 |
| ADAGRAD    | 0.3170 | 1.7924 | 1.28 | 0.0063 |
| ADAM       | 0.8280 | 0.7193 | 1.33 | 0.0066 |
| ADADELTA   | 0.3070 | 1.9155 | 0.94 | 0.0047 |

## Detailed Results

### Final Training Metrics

#### SGD
- **Final Training Loss**: 1.8071
- **Final Training Accuracy**: 0.2929
- **Final Validation Loss**: 1.7985
- **Final Validation Accuracy**: 0.3500
- **Test Accuracy**: 0.3090
- **Test Loss**: 1.8824
- **Total Training Time**: 1.12 seconds

#### RMSPROP
- **Final Training Loss**: 0.5447
- **Final Training Accuracy**: 0.8929
- **Final Validation Loss**: 0.7133
- **Final Validation Accuracy**: 0.8133
- **Test Accuracy**: 0.8000
- **Test Loss**: 0.7728
- **Total Training Time**: 0.84 seconds

#### ADAGRAD
- **Final Training Loss**: 1.6573
- **Final Training Accuracy**: 0.3429
- **Final Validation Loss**: 1.6916
- **Final Validation Accuracy**: 0.3600
- **Test Accuracy**: 0.3170
- **Test Loss**: 1.7924
- **Total Training Time**: 1.28 seconds

#### ADAM
- **Final Training Loss**: 0.4069
- **Final Training Accuracy**: 0.9071
- **Final Validation Loss**: 0.6964
- **Final Validation Accuracy**: 0.8033
- **Test Accuracy**: 0.8280
- **Test Loss**: 0.7193
- **Total Training Time**: 1.33 seconds

#### ADADELTA
- **Final Training Loss**: 1.8902
- **Final Training Accuracy**: 0.2571
- **Final Validation Loss**: 1.8828
- **Final Validation Accuracy**: 0.3367
- **Test Accuracy**: 0.3070
- **Test Loss**: 1.9155
- **Total Training Time**: 0.94 seconds

## Best Optimizer Analysis

### By Test Accuracy
- **Winner**: ADAM
- **Test Accuracy**: 0.8280

### By Test Loss
- **Winner**: ADAM
- **Test Loss**: 0.7193

### By Training Speed
- **Winner**: RMSPROP
- **Total Time**: 0.84 seconds

## Recommendation

Based on the comprehensive analysis considering both model performance (accuracy, loss) and training efficiency (time):


### Overall Best Optimizer: RMSPROP

**Combined Score**: 0.9672

**Reasons for Selection**:
1. **Model Performance**: RMSPROP achieves 0.8000 test accuracy and 0.7728 test loss.
2. **Training Efficiency**: The total training time is 0.84 seconds.
3. **Balance**: RMSPROP provides the best balance between model performance and training efficiency.

## Visualizations
The following visualizations are available in the results directory:
1. `training_curves.png` - Training and validation loss/accuracy curves
2. `comparison_metrics.png` - Bar chart comparison of key metrics
3. `convergence_analysis.png` - Convergence speed and quality analysis
