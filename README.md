<div align="center">

# Brain Tumor MRI Classification: ResNet50 vs YOLOv8

Comparing a transfer-learning classifier (ResNet50) with a one-stage object detector (YOLOv8n)
for four-class brain tumor classification on MRI images, with Gaussian Naive Bayes as a classical baseline.

[![Python](https://img.shields.io/badge/Python-3.12-B4235C?style=for-the-badge&logo=python&logoColor=white)](#tech-stack)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-C2457E?style=for-the-badge&logo=tensorflow&logoColor=white)](#tech-stack)
[![Ultralytics](https://img.shields.io/badge/Ultralytics-YOLOv8-A0407E?style=for-the-badge)](#tech-stack)
[![Kaggle](https://img.shields.io/badge/Open_in-Kaggle-8E4FB8?style=for-the-badge&logo=kaggle&logoColor=white)](https://www.kaggle.com/code/claraangelita/comparison-of-resnet50-and-yolov8-for-multi-class)
[![Colab](https://img.shields.io/badge/Open_in-Colab-7A4AA8?style=for-the-badge&logo=googlecolab&logoColor=white)](https://colab.research.google.com/github/claraanjelitakd/brain-tumor-mri-resnet50-vs-yolov8/blob/main/comparison_of_resnet50_and_yolov8_for_multi_class_(2).ipynb)

<img src="docs/assets/sample-prediction.jpg" alt="The same MRI slice predicted by Gaussian Naive Bayes, ResNet50 and YOLOv8. YOLOv8 also draws a bounding box around the pituitary tumor." width="100%">

</div>

## Contents

- [Problem](#problem)
- [Key results](#key-results)
- [Dataset](#dataset)
- [Method](#method)
- [Results in detail](#results-in-detail)
- [Which notebook is final](#which-notebook-is-final)
- [How to run](#how-to-run)
- [Limitations](#limitations)
- [Author](#author)

## Problem

Reading brain MRI scans to tell tumor types apart is slow and depends on the radiologist's experience.
Most deep learning studies treat it as plain image classification: one label per scan, with no indication of *where* the tumor is.

This project asks a practical question: **if the dataset already has bounding-box annotations, is an object detector a better choice than a classifier?**
It trains both on the same 80:20 split and compares them on classification metrics, detection metrics and inference speed.

Classes: **Glioma**, **Meningioma**, **Pituitary** and **No Tumor**.

## Key results

Final run, test set of 1,050 images, Tesla T4 GPU (notebook `comparison_of_resnet50_and_yolov8_for_multi_class_(2).ipynb`):

| Model | Accuracy | Error rate | Precision | Recall | F1-score | Specificity | ROC-AUC | Inference / image |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Gaussian Naive Bayes | 56.00% | 44.00% | 0.5857 | 0.5600 | 0.5173 | 0.8534 | 0.7455 | 0.4 ms |
| ResNet50 | 97.05% | 2.95% | 0.9708 | 0.9705 | 0.9705 | 0.9896 | **0.9977** | 90.5 ms |
| **YOLOv8n** | **98.00%** | **2.00%** | **0.9806** | **0.9800** | **0.9800** | **0.9934** | 0.9873 | 10.3 ms |

- **YOLOv8n is the most accurate model** and the only one that localizes the tumor. It misclassified 21 of 1,050 test images, against 31 for ResNet50.
- **YOLOv8n is about 9x faster than ResNet50** at inference (10.3 ms vs 90.5 ms per image) despite doing detection, because it is a small one-stage model (3.0M parameters).
- **ResNet50 has the highest ROC-AUC.** Its softmax gives a full probability distribution, while YOLOv8's image-level score comes from a single box confidence (see [Limitations](#limitations)).
- **Gaussian Naive Bayes** on raw pixels is the fastest model but misclassifies 44% of the test set, which shows the task needs learned spatial features.

Precision, recall and F1 are weighted averages. Specificity is the mean of the per-class one-vs-rest specificity.

## Dataset

[MRI for Brain Tumor with Bounding Boxes](https://www.kaggle.com/datasets/ahmedsorour1/mri-for-brain-tumor-with-bounding-boxes) by Ahmed Sorour on Kaggle.
Each image sits in a class folder and has a YOLO-format label file with the tumor bounding box.

The original `Train` and `Val` folders are merged and re-split 80:20, stratified by class (`random_state=42`), so every model sees exactly the same images:

| Class | Train | Test | Total |
|---|---:|---:|---:|
| Glioma | 1,031 | 258 | 1,289 |
| Meningioma | 1,271 | 318 | 1,589 |
| No Tumor | 649 | 162 | 811 |
| Pituitary | 1,248 | 312 | 1,560 |
| **Total** | **4,199** | **1,050** | **5,249** |

<img src="docs/assets/dataset-samples.jpg" alt="Eight random training images with their class labels" width="100%">

## Method

```mermaid
flowchart LR
    A[Kaggle MRI dataset<br/>Train + Val merged] --> B[Stratified 80:20 split<br/>seed 42]
    B --> C1[64x64 grayscale<br/>flattened pixels]
    B --> C2[224x224 RGB<br/>ResNet50 preprocess]
    B --> C3[416x416 images<br/>+ YOLO box labels]
    C1 --> D1[Gaussian Naive Bayes]
    C2 --> D2[ResNet50 ImageNet<br/>frozen + dense head]
    C3 --> D3[YOLOv8n pretrained<br/>fine-tuned 20 epochs]
    D3 --> E3[Highest-confidence box<br/>= image label]
    D1 --> F[Same metrics on the<br/>same 1,050 test images]
    D2 --> F
    E3 --> F
```

| | Gaussian Naive Bayes | ResNet50 | YOLOv8n |
|---|---|---|---|
| Type | Classical ML baseline | Deep learning classifier | One-stage object detector |
| Input | 64x64 grayscale, scaled to 0-1, flattened (4,096 features) | 224x224 RGB, `resnet50.preprocess_input` | 416x416, Ultralytics default augmentation |
| Model | `sklearn.naive_bayes.GaussianNB` | ImageNet ResNet50 backbone (frozen) + global average pooling, BatchNorm, Dense 256 (dropout 0.4), Dense 128 (dropout 0.3), softmax 4 | `yolov8n.pt` pretrained, head resized to 4 classes |
| Training | Single fit, 0.23 s on CPU | Adam, lr 1e-4, sparse categorical cross-entropy, batch 32, up to 20 epochs, EarlyStopping (patience 4) and ReduceLROnPlateau | 20 epochs, batch 8, default optimizer and loss, about 15 minutes on a T4 |
| Output | Class probabilities | Class probabilities | Boxes with class and confidence |

To compare YOLOv8 with the classifiers, each image takes the class of its highest-confidence box (confidence threshold 0.25). An image with no box is labelled **No Tumor**.

Evaluation covers accuracy, error rate, precision, recall, F1-score, specificity, ROC-AUC (one-vs-rest), confusion matrices, ROC curves, YOLO detection metrics (precision, recall, mAP), average inference time over 50 test images after warm-up, and a visual review of correct and wrong predictions.

## Results in detail

### Confusion matrices

<table>
  <tr>
    <td><img src="docs/assets/confusion-resnet50.png" alt="ResNet50 confusion matrix"></td>
    <td><img src="docs/assets/confusion-yolov8.png" alt="YOLOv8 confusion matrix"></td>
  </tr>
</table>

ResNet50's main error is **Glioma predicted as Meningioma** (12 images). YOLOv8 removes almost all of these, classifies every No Tumor image correctly, and its remaining errors are scattered.

### ROC curves and speed

<table>
  <tr>
    <td><img src="docs/assets/roc-comparison.png" alt="ROC curves for the three models"></td>
    <td><img src="docs/assets/accuracy-vs-inference-time.png" alt="Accuracy against inference time for the three models"></td>
  </tr>
</table>

### YOLOv8n detection metrics

| Class | Images | Boxes | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 |
|---|---:|---:|---:|---:|---:|---:|
| All | 1,050 | 1,196 | 0.937 | 0.920 | 0.959 | 0.750 |
| Glioma | 258 | 307 | 0.889 | 0.835 | 0.910 | 0.685 |
| Meningioma | 317 | 326 | 0.979 | 0.978 | 0.992 | 0.843 |
| No Tumor | 161 | 161 | 0.986 | 1.000 | 0.991 | 0.778 |
| Pituitary | 366 | 402 | 0.896 | 0.868 | 0.942 | 0.695 |

Glioma is the hardest class to localize, which matches it being the class both models confuse most often.

### Training curves

<details>
<summary>ResNet50 accuracy and loss</summary>

<img src="docs/assets/training-resnet50.png" alt="ResNet50 training and validation accuracy and loss">
</details>

<details>
<summary>YOLOv8n precision, recall, mAP and losses</summary>

<img src="docs/assets/training-yolov8.png" alt="YOLOv8 training metrics per epoch">
</details>

## Which notebook is final

The repository holds four exports of the same notebook. **Use `comparison_of_resnet50_and_yolov8_for_multi_class_(2).ipynb`.**

| File | Date | What it contains |
|---|---|---|
| `comparison_of_resnet50_and_yolov8_for_multi_class.ipynb` | 25 May 2026 | First version: ResNet50 vs YOLOv8 only (26 cells). |
| `comparison_of_resnet50_and_yolov8_for_multi_class_(1).ipynb` | 25 May 2026 | Adds the Gaussian Naive Bayes baseline, three-model ROC and the inference-time comparison (34 cells). |
| `comparison-of-resnet50-and-yolov8-for-multi-class.ipynb` | 25 May 2026 | Kaggle export (Version 2) of the same 34-cell notebook, run on Kaggle. |
| **`comparison_of_resnet50_and_yolov8_for_multi_class_(2).ipynb`** | **26 May 2026** | **Final (50 cells).** Adds side-by-side predictions for all three models, wrong-prediction analysis, error rate, dataset, training and preprocessing specification tables, the accuracy vs time plot and a written interpretation. All numbers in this README come from this file. |

The earlier versions are kept for history. ResNet50 numbers differ slightly between them (96.5% to 97.0% accuracy) because GPU training is not fully deterministic. YOLOv8 results are identical in every run.

## How to run

The notebooks expect the Kaggle dataset path, so Kaggle is the easiest place to run them.

**Kaggle (recommended)**

1. Open the [Kaggle notebook](https://www.kaggle.com/code/claraangelita/comparison-of-resnet50-and-yolov8-for-multi-class), or upload the final notebook to a new Kaggle notebook.
2. Add the dataset `ahmedsorour1/mri-for-brain-tumor-with-bounding-boxes` as input.
3. Under Settings, turn on **GPU T4** and **Internet** (needed for `pip install ultralytics` and the pretrained weights).
4. Run all cells. A full run takes around half an hour on a T4.

**Google Colab or local**

1. Download the dataset from Kaggle and change `BASE_PATH` in the third code cell to where you extracted it.
2. YOLO files are written under `/kaggle/working/`. Change `YOLO_SPLIT_PATH`, `yaml_path`, the `project` argument of `yolo_model.train` and `best_yolo_path` to a writable folder.
3. Install the dependencies and run all cells:

```bash
pip install ultralytics tensorflow opencv-python scikit-learn pandas matplotlib seaborn pyyaml
```

A CUDA GPU is strongly recommended. The notebook falls back to CPU for YOLOv8, but training then takes hours.

<a id="tech-stack"></a>
**Tech stack:** Python 3.12, TensorFlow / Keras (ResNet50), Ultralytics 8.4 on PyTorch 2.10 (YOLOv8n), scikit-learn (Gaussian Naive Bayes, metrics), OpenCV, pandas, Matplotlib, seaborn.

## Limitations

- **No separate validation set.** The 20% test split is also used as `validation_data` for ResNet50 early stopping and learning-rate scheduling, and as the YOLO `val` set for picking `best.pt`. Reported scores may be slightly optimistic for both deep models. A train / validation / test split would make the comparison stricter.
- **YOLOv8 ROC-AUC is approximate.** Its image-level probability is a one-hot vector holding only the top box's confidence, so its ROC curve has few thresholds. Accuracy, F1 and specificity are the fairer comparison for YOLOv8.
- **"No box" means No Tumor.** A tumor that YOLOv8 misses entirely is counted as No Tumor, which matters in a medical setting where false negatives are costly.
- **ResNet50 is not fine-tuned.** The backbone stays frozen. Unfreezing the last blocks would likely narrow the gap with YOLOv8.
- **Single dataset, single run.** Results have not been checked on scans from another hospital or across several random seeds. This is a research comparison, not a diagnostic tool.

## Author

**Clara Angelita Karunia Dewi** ([@claraanjelitakd](https://github.com/claraanjelitakd), [Kaggle](https://www.kaggle.com/claraangelita))

Designed the comparison and built everything in this repository: data preparation and the shared 80:20 split, the ResNet50 and YOLOv8 training pipelines, the Gaussian Naive Bayes baseline, the evaluation and specificity metrics, the inference-time benchmark and the analysis of results.

Dataset by Ahmed Sorour on Kaggle. Pretrained weights from Keras Applications (ImageNet ResNet50) and Ultralytics (YOLOv8n).
