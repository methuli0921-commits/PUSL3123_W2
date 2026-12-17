# Member 1 - Baseline CNN Experimental Results

## 1. Project Overview

Module: PUSL3123 - AI and Machine Learning
Coursework: W2
Task: Facial Emotion Recognition
Dataset: FER2013

The objective of this experiment is to establish a baseline
CNN model for seven-class facial emotion recognition and
provide reference results for subsequent model comparisons.

## 2. Emotion Classes

- Angry
- Disgust
- Fear
- Happy
- Neutral
- Sad
- Surprise

## 3. Dataset Preparation

- Image size: 48 x 48 pixels
- Image channels: 1 (grayscale)
- Training split: 80%
- Validation split: 20%
- Splitting method: Stratified random splitting
- Random seed: 42
- Normalization mean: 0.5
- Normalization standard deviation: 0.5
- Batch size: 64

The training and validation subsets were created from
data/train. The independent test dataset was not used
by this training script.

## 4. Model Configuration

| Parameter | Value |
|---|---|
| Model | BaselineCNN |
| Total parameters | 1,274,375 |
| Optimizer | Adam |
| Learning rate | 0.001 |
| Loss function | CrossEntropyLoss |
| Epochs | 30 |
| Batch size | 64 |
| Output classes | 7 |

## 5. Experimental Results

Final epoch: 30/30

| Metric | Result |
|---|---:|
| Training accuracy | 98.70% |
| Validation accuracy | 54.27% |
| Training loss | 0.0415 |
| Validation loss | 4.1591 |
| Accuracy gap | 44.43 percentage points |

## 6. Experimental Graphs

### Class Distribution

![Class Distribution](../results/class_distribution.png)

### Training and Validation Accuracy

![Accuracy Graph](../results/accuracy_graph.png)

### Training and Validation Loss

![Loss Graph](../results/loss_graph.png)

## 7. Discussion

The baseline CNN achieved high training accuracy but
substantially lower validation accuracy.

Training loss decreased throughout the experiment,
whereas validation loss increased after the initial epochs.

These results indicate severe overfitting and limited
generalization to unseen validation images.

The original baseline results are retained as a reference
for comparison with subsequent improved models.

## 8. Model Integrity Verification

The saved checkpoint passed the following tests:

- Successful checkpoint loading.
- Correct input dimensions: [2, 1, 48, 48].
- Correct output dimensions: [2, 7].
- All output values are finite.

Total model integrity tests passed: 3/3.

These tests verify checkpoint compatibility and basic
forward-pass functionality, not predictive accuracy.

## 9. Limitations

- Severe overfitting.
- The final epoch checkpoint was saved instead of the best
  validation checkpoint.
- Epoch losses are calculated using batch averages.
- Numerical epoch histories were not exported to CSV.
- Cross-split image duplication was not verified.
- Independent test accuracy was not measured in this run.

## 10. Reproduction

From the repository root, prepare the required Python
environment and dataset before running:

    python src/train.py

The training script saves the baseline model checkpoint
and generates the loss and accuracy graphs.

## 11. Deliverables

- src/class_distribution.py
- src/dataset.py
- src/models.py
- src/train.py
- results/class_distribution.png
- results/accuracy_graph.png
- results/loss_graph.png
- baseline_cnn.pth

The model checkpoint is excluded from Git by the
repository's *.pth ignore rule and must be supplied
separately in the handover package.

## 12. Conclusion

The baseline CNN training experiment was completed
successfully, and the saved model passed all integrity
tests. The observed overfitting provides a useful
motivation for evaluating improved architectures and
regularization techniques.

The reported validation accuracy must not be interpreted
as independent test accuracy.
