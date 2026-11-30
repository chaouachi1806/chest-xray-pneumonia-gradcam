# Chest X-Ray Pneumonia Detection with Grad-CAM Explainability

Educational deep-learning project: binary classification (NORMAL vs PNEUMONIA) of paediatric chest X-rays, with a CNN baseline, MobileNetV2 transfer learning, Grad-CAM explanations and a Gradio demo.

> **Disclaimer:** research/educational prototype. It is **not** a medical device and must not be used for diagnosis.

## Demo

| Pneumonia detected | Normal | Limitation: false alarm |
|---|---|---|
| ![pneumonia](images/demo_pneumonia.png) | ![normal](images/demo_normal.png) | ![false alarm](images/demo_false_alarm.png) |

## Dataset

[Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia) (Kermany et al.), 5,856 images.
Train: 1,341 NORMAL / 3,875 PNEUMONIA (about 26% / 74%). Test: 234 NORMAL / 390 PNEUMONIA.
The dataset is **not** included in this repository.

## Method

1. **CNN baseline**: 3 convolution blocks + dense layer, grayscale 224x224, class weights to handle the imbalance.
2. **Transfer learning**: MobileNetV2 (ImageNet weights), data augmentation (rotation, zoom, shifts, brightness), two phases: train the head, then fine-tune the last 30 layers (learning rate 1e-5).
3. **Explainability**: Grad-CAM heatmaps on the last convolutional layer.
4. **Demo**: Gradio app (upload an X-ray, get probabilities, heatmap and decision).

## Results (test set, 624 images)

| Model | Accuracy | Recall (pneumonia) | Specificity (normal) | AUC |
|---|---|---|---|---|
| CNN baseline (threshold 0.5) | 0.79 | 0.99 | 0.46 | - |
| MobileNetV2 (threshold 0.5) | 0.85 | 0.99 | 0.62 | 0.968 |
| MobileNetV2 (threshold 0.7) | 0.88 | 0.98 | 0.71 | 0.968 |

At threshold 0.7: 7 missed pneumonia cases (false negatives) and 68 false alarms (false positives).
The threshold was explored on the test set, so these numbers are slightly optimistic (see limitations).

![confusion matrix](images/confusion_matrix.png)

## Limitations (important)

- **Validation leakage:** the validation split (20%) is taken from the training folder; several images of the same patient can appear on both sides, so validation scores (about 0.97 accuracy) are optimistic. The test set is the reference.
- **Threshold chosen on the test set**: no separate patient-wise validation set was used.
- **High false-alarm rate on normal images** (specificity 0.62-0.71).
- **Possible subgroup bias:** 58 of the 68 false alarms at threshold 0.7 come from images named `NORMAL2-IM-*`, which are 165 of the 234 normal test images (false-alarm rate about 35% versus about 14% for the other normal images). This suggests the model may be sensitive to acquisition/appearance differences between image batches, not only to pathology. This is an observation on a small sample and needs further analysis.
- Single paediatric dataset from one source, no external or clinical validation.

## Next steps

- Patient-wise split and a proper validation set; external validation.
- Stronger augmentation / normalisation to reduce batch effects; other backbones (DenseNet121, EfficientNet).
- Robustness and security of the model (adversarial examples, e.g. FGSM) and protection of health data.

## Run it

Open the notebook in Google Colab (GPU runtime), mount Google Drive, place the dataset zip in your project folder and run the cells in order.

## Author

Amel Chaouachi, Software Engineering student, IPSAS (Sfax, Tunisia).
GitHub: [chaouachi1806](https://github.com/chaouachi1806)
