<div align="center">

# Brain Tumor MRI Classification

### Gaussian Naive Bayes vs ResNet50 vs YOLOv8

A controlled comparison of three very different approaches to four-class brain tumor classification on MRI:
a classical probabilistic classifier, a deep transfer-learning classifier, and a one-stage object detector that also localizes the tumor.

[![Python](https://img.shields.io/badge/Python-3.12-B4235C?style=for-the-badge&logo=python&logoColor=white)](#tech-stack)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-C2457E?style=for-the-badge&logo=tensorflow&logoColor=white)](#tech-stack)
[![Ultralytics](https://img.shields.io/badge/Ultralytics-YOLOv8-A0407E?style=for-the-badge)](#tech-stack)
[![Kaggle](https://img.shields.io/badge/Open_in-Kaggle-8E4FB8?style=for-the-badge&logo=kaggle&logoColor=white)](https://www.kaggle.com/code/claraangelita/comparison-of-resnet50-and-yolov8-for-multi-class)
[![Colab](https://img.shields.io/badge/Open_in-Colab-7A4AA8?style=for-the-badge&logo=googlecolab&logoColor=white)](https://colab.research.google.com/github/claraanjelitakd/brain-tumor-mri-resnet50-vs-yolov8/blob/main/comparison_of_resnet50_and_yolov8_for_multi_class_(2).ipynb)

**Clara Angelita Karunia Dewi** and **Jong Jek Siang**
<br>Information Technology Department, Universitas Kristen Duta Wacana, Indonesia

<img src="docs/assets/sample-prediction.jpg" alt="The same MRI slice predicted by Gaussian Naive Bayes, ResNet50 and YOLOv8. YOLOv8 also draws a bounding box around the pituitary tumor." width="100%">

</div>

## Contents

1. [Abstract](#abstract)
2. [Background and motivation](#background-and-motivation)
3. [Research questions](#research-questions)
4. [Dataset](#dataset)
5. [Research framework](#research-framework)
6. [Preprocessing](#preprocessing)
7. [Models](#models)
8. [Training setup](#training-setup)
9. [Evaluation metrics](#evaluation-metrics)
10. [Results](#results)
11. [Discussion](#discussion)
12. [Conclusion](#conclusion)
13. [Limitations and future work](#limitations-and-future-work)
14. [Repository guide: which notebook is final](#repository-guide-which-notebook-is-final)
15. [How to run](#how-to-run)
16. [Reproducibility note](#reproducibility-note)
17. [Authors and citation](#authors-and-citation)
18. [References](#references)

## Abstract

This study compares **Gaussian Naive Bayes**, **ResNet50** and **YOLOv8** for multiclass brain tumor classification on Magnetic Resonance Imaging (MRI).
A public Kaggle dataset of **5,249 MRI images** is grouped into four classes: glioma, meningioma, pituitary tumor and no tumor.
The data is split 80:20 with stratified sampling, and each model receives the preprocessing its architecture expects.
Models are evaluated with Accuracy, Precision, Recall, F1-score, Specificity, ROC-AUC, Error Rate and Inference Time.

| | Gaussian Naive Bayes | ResNet50 | YOLOv8 |
|---|---:|---:|---:|
| Accuracy | 56.00% | 95.43% | **98.00%** |
| F1-score | 0.5173 | 0.9543 | **0.9800** |
| Error rate | 44.00% | 4.57% | **2.00%** |
| Inference time | **0.0004 s/img** | 0.0869 s/img | 0.0092 s/img |
| Tumor localization | No | No | **Yes** |

YOLOv8 gives the best classification performance while staying fast and adding bounding-box localization.
Deep feature extraction and localization information both help brain tumor MRI classification without making it impractically slow.

## Background and motivation

Brain tumor diagnosis from MRI drives treatment planning, but reading scans by hand is slow and depends on the radiologist's experience.
Convolutional Neural Networks (CNNs) learn image features automatically and are now widely used for this task [1], [2].
Recent work has pushed accuracy further with data augmentation and hyperparameter optimization [4], transfer learning from ImageNet models [5], [6], [9], [16], hybrid CNN and Vision Transformer models [7], and alternative backbones such as AlexNet, VGG16, EfficientNet and InceptionResNetV2 [8], [17], [22].

Two gaps motivated this project:

1. **Complexity is rarely justified against a simple baseline.** Most studies compare complex deep models with each other [1].
   Few ask whether that complexity actually pays off compared with a simple machine learning algorithm [10], [11].
2. **Classification alone says nothing about *where* the tumor is.** Object detectors such as YOLO can classify and localize at the same time [10],
   which is what a clinician needs to visually check a prediction.

So instead of comparing models of the same family, this study puts three **contrasting** approaches under the same experimental setting.

| Model | Represents | Why it was chosen |
|---|---|---|
| Gaussian Naive Bayes | Classical probabilistic machine learning | Baseline that uses only pixel intensities, with no spatial structure, to see how far a simple model can go [11]. |
| ResNet50 | Deep learning classification | Residual CNN with strong deep features, needed to separate tumors with overlapping texture and shape [6], [12], [13]. |
| YOLOv8 | Object detection | Predicts the tumor class *and* its bounding box in one forward pass, so the tumor location can be verified visually [10]. |

## Research questions

1. Does a model with high architectural complexity give enough extra accuracy to justify its computational cost?
2. How large is the gap between a pixel-based classical classifier and deep learning models on MRI?
3. Can an object detector act as an effective *classifier* while also providing localization?
4. What is the trade-off between accuracy, error rate, inference time and interpretability across the three approaches?

## Dataset

**Source:** [MRI for Brain Tumor with Bounding Boxes](https://www.kaggle.com/datasets/ahmedsorour1/mri-for-brain-tumor-with-bounding-boxes) by Ahmed Sorour on Kaggle [14].
Besides the class label, every tumor image comes with a bounding-box annotation in YOLO format, which is what makes the YOLOv8 experiment possible.

<p align="center">
  <img src="docs/assets/class-samples.png" alt="One sample MRI image from each class: glioma, meningioma, no tumor, pituitary" width="85%">
  <br><sub>Glioma, Meningioma, No Tumor, Pituitary</sub>
</p>

| Parameter | Specification |
|---|---|
| Dataset type | Brain MRI images |
| Classes | 4: Glioma, Meningioma, Pituitary, No Tumor |
| Total images | 5,249 |
| Training / testing | 4,199 / 1,050 |
| Split | 80:20, stratified (`random_state=42`) |
| Annotations | Class label + tumor bounding box |

The dataset's original `Train` and `Val` folders are merged first, then re-split.
Stratified sampling keeps the class proportions identical in both subsets, and **the same split is used for all three models** so the comparison is fair.

| Class | Training | Testing | Share |
|---|---:|---:|---:|
| Glioma | 1,031 | 258 | 24.6% |
| Meningioma | 1,271 | 318 | 30.3% |
| No Tumor | 649 | 162 | 15.5% |
| Pituitary | 1,248 | 312 | 29.7% |
| **Total** | **4,199** | **1,050** | 100% |

The dataset is not perfectly balanced (No Tumor is the smallest class), but no class dominates.

## Research framework

<p align="center">
  <img src="docs/assets/research-framework.jpg" alt="Research framework: dataset, preprocessing, 80:20 split, three models, performance evaluation and result analysis" width="90%">
</p>

1. **Collect** brain MRI images from the public Kaggle dataset.
2. **Preprocess** each image according to the model that will consume it.
3. **Split** 80:20 with stratified sampling.
4. **Train** Gaussian Naive Bayes, ResNet50 and YOLOv8 on the same training subset.
5. **Evaluate** all three on the same 1,050 test images with classification metrics, plus detection metrics for YOLOv8.
6. **Analyse** the results: metric table, confusion matrices, representative predictions and inference time.

## Preprocessing

Each model gets the input it was designed for. The goal is to compare each approach **under its recommended operating conditions**, not to force identical inputs.

| Process | Gaussian Naive Bayes | ResNet50 | YOLOv8 |
|---|---|---|---|
| Resize | 64 x 64 | 224 x 224 | 416 x 416 |
| Grayscale conversion | Yes | No (RGB) | No (RGB) |
| Normalization | Scale to 0-1 | `resnet50.preprocess_input` | Ultralytics pipeline |
| Flattening | Yes (4,096 features) | No | No |
| Transfer learning | No | ImageNet weights | YOLOv8 pretrained weights |
| Bounding-box labels | No | No | Yes |
| Train-test split | 80:20 | 80:20 | 80:20 |

- **Gaussian Naive Bayes, 64 x 64 grayscale.** Naive Bayes needs a numeric feature vector. A small image keeps the flattened vector at 4,096 features; a larger one would explode the dimensionality and hurt probability estimation.
- **ResNet50, 224 x 224 RGB.** This is ResNet50's native ImageNet resolution, so pretrained features can be reused without changing the architecture.
- **YOLOv8, 416 x 416 with box annotations.** A higher resolution keeps the spatial detail needed to place tight boxes around tumor boundaries. Images and labels are copied into the Ultralytics folder layout and a dataset YAML is generated.

## Models

| Component | Gaussian Naive Bayes | ResNet50 | YOLOv8 |
|---|---|---|---|
| Category | Classical machine learning | Deep learning classification | Object detection |
| Input | 64 x 64 grayscale | 224 x 224 RGB | 416 x 416 RGB |
| Feature extraction | Raw flattened pixels | ResNet50 backbone | YOLOv8 backbone + neck |
| Transfer learning | No | ImageNet | YOLOv8n pretrained (COCO) |
| Localization | No | No | Yes |
| Output | 4 classes | 4 classes | 4 classes + bounding boxes + confidence |

### Gaussian Naive Bayes

`sklearn.naive_bayes.GaussianNB` fitted on the flattened pixel vectors.
It models each pixel as an independent Gaussian per class and picks the class with the highest posterior probability.
There is no iterative training, so there are no epochs, optimizer or loss curves.

### ResNet50

Transfer learning on an ImageNet-pretrained ResNet50 backbone (frozen), followed by a new classification head:

```
ResNet50 (ImageNet, include_top=False, frozen)
  -> GlobalAveragePooling2D
  -> BatchNormalization
  -> Dense(256, ReLU) -> Dropout(0.4)
  -> Dense(128, ReLU) -> Dropout(0.3)
  -> Dense(4, Softmax)
```

24,153,860 parameters in total: **562,052 trainable** (the head) and 23,591,808 frozen (the backbone).

### YOLOv8

Ultralytics YOLOv8n (nano, about 3.0M parameters, 8.1 GFLOPs), starting from pretrained weights with its head resized to 4 classes.
It has three parts: the **backbone** extracts features, the **neck** aggregates them across scales, and the **detection head** outputs class, confidence and box coordinates in a single forward pass.

To score YOLOv8 as a classifier, each image takes the class of its **highest-confidence box** (confidence threshold 0.25). If no box is detected, the image is labelled **No Tumor**.

## Training setup

| Parameter | Gaussian Naive Bayes | ResNet50 | YOLOv8 |
|---|---|---|---|
| Epochs | - | 20 (max, with early stopping) | 20 |
| Batch size | - | 32 | 8 |
| Optimizer | - | Adam | Ultralytics default |
| Learning rate | - | 0.0001 | Ultralytics default |
| Loss | - | Sparse categorical cross-entropy | Box + classification + DFL loss |
| Callbacks | - | EarlyStopping (val loss, patience 4), ReduceLROnPlateau (factor 0.5, patience 2) | - |
| Framework | scikit-learn | TensorFlow / Keras | Ultralytics / PyTorch |
| Hardware | CPU | GPU (Tesla T4) | GPU (Tesla T4) |

### Learning curves

<p align="center">
  <img src="docs/assets/training-resnet50.png" alt="ResNet50 training and validation accuracy and loss per epoch" width="90%">
  <br><sub>ResNet50 accuracy and loss. Used to check convergence and overfitting.</sub>
</p>

<p align="center">
  <img src="docs/assets/training-yolov8.png" alt="YOLOv8 precision, recall, mAP and losses per epoch" width="80%">
  <br><sub>YOLOv8 precision, recall, mAP@0.50, mAP@0.50:0.95, box loss and classification loss over 20 epochs.</sub>
</p>

## Evaluation metrics

**Primary metrics:** Accuracy, F1-score, Error Rate and Inference Time, which cover both predictive quality and speed.
**Supporting metrics:** Precision, Recall, Specificity and ROC-AUC, for a fuller picture across classes.
**Detection metrics (YOLOv8 only):** box Precision, Recall, mAP@0.50 and mAP@0.50:0.95.

With TP, TN, FP and FN computed one-vs-rest for each class:

| Metric | Formula | What it tells you |
|---|---|---|
| Accuracy | $\frac{TP + TN}{TP + TN + FP + FN}$ | Share of test images classified correctly |
| Precision | $\frac{TP}{TP + FP}$ | How often a predicted class is right |
| Recall (sensitivity) | $\frac{TP}{TP + FN}$ | How many real cases of a class are found |
| F1-score | $2 \cdot \frac{Precision \cdot Recall}{Precision + Recall}$ | Balance of precision and recall |
| Specificity | $\frac{TN}{TN + FP}$ | How well other classes are kept out (fewer false positives) |
| ROC-AUC | Area under the ROC curve, one-vs-rest | Ranking quality across thresholds |
| Error rate | $100\% - Accuracy$ | Share of misclassified images |
| Inference time | Mean seconds per image | Practical speed (after warm-up) |

Precision, Recall and F1 are weighted by class support; Specificity is averaged over the four classes.

## Results

### Performance comparison

| Metric | Gaussian Naive Bayes | ResNet50 | YOLOv8 |
|---|---:|---:|---:|
| Accuracy (%) | 56.00 | 95.43 | **98.00** |
| Precision | 0.5857 | 0.9549 | **0.9806** |
| Recall | 0.5600 | 0.9543 | **0.9800** |
| F1-score | 0.5173 | 0.9543 | **0.9800** |
| ROC-AUC | 0.7455 | **0.9963** | 0.9873 |
| Specificity | 0.8534 | 0.9841 | **0.9934** |
| Error rate (%) | 44.00 | 4.57 | **2.00** |
| Inference time (s/img) | **0.0004** | 0.0869 | 0.0092 |

Performance improves step by step from Gaussian Naive Bayes to ResNet50 to YOLOv8 on every main metric.
YOLOv8 is the most accurate; Gaussian Naive Bayes is the fastest.

### Confusion matrices

<p align="center">
  <img src="docs/assets/confusion-matrices.png" alt="Confusion matrices of Gaussian Naive Bayes, ResNet50 and YOLOv8 on the 1,050 test images" width="100%">
</p>

| Correct per class | Glioma (258) | Meningioma (318) | No Tumor (162) | Pituitary (312) |
|---|---:|---:|---:|---:|
| Gaussian Naive Bayes | 240 | **30** | 89 | 229 |
| ResNet50 | 235 | 302 | 158 | 307 |
| YOLOv8 | **245** | **312** | **162** | **310** |

- **Gaussian Naive Bayes** collapses on meningioma: only 30 of 318 are correct, and **234 meningiomas are predicted as glioma**. No Tumor is also heavily confused (32 as glioma, 35 as meningioma), and 76 pituitary tumors are called glioma.
- **ResNet50** concentrates predictions on the diagonal. Its main remaining error is **glioma predicted as meningioma (21 images)**, the two classes that look most alike.
- **YOLOv8** has the strongest diagonal and the fewest errors. **Every No Tumor image is classified correctly**, and the remaining mistakes are spread thinly across classes.

### Representative predictions

<p align="center">
  <img src="docs/assets/representative-predictions.jpg" alt="Five MRI samples predicted by Gaussian Naive Bayes, ResNet50 and YOLOv8, including correct and wrong cases" width="80%">
</p>

- All three models get the pituitary and glioma samples in the first two rows right; only YOLOv8 shows where the tumor is.
- In the meningioma row, Gaussian Naive Bayes predicts glioma, while ResNet50 and YOLOv8 are correct.
- In the No Tumor row, ResNet50 predicts meningioma, while Gaussian Naive Bayes and YOLOv8 are correct.
- In the last row, YOLOv8 finds no box on a glioma and therefore predicts No Tumor. No model is perfect; images with overlapping visual characteristics stay hard.

### YOLOv8 detection performance

| Class | Images | Boxes | Precision | Recall | mAP@0.50 | mAP@0.50:0.95 |
|---|---:|---:|---:|---:|---:|---:|
| **All** | 1,050 | 1,196 | 0.937 | 0.920 | **0.959** | **0.750** |
| Glioma | 258 | 307 | 0.889 | 0.835 | 0.910 | 0.685 |
| Meningioma | 317 | 326 | 0.979 | 0.978 | 0.992 | 0.843 |
| No Tumor | 161 | 161 | 0.986 | 1.000 | 0.991 | 0.778 |
| Pituitary | 366 | 402 | 0.896 | 0.868 | 0.942 | 0.695 |

Glioma is the hardest class to localize, which matches it being the class most often confused in classification.

### Computational efficiency

| Model | Inference time (s/img) | Relative to YOLOv8 | Output |
|---|---:|---:|---|
| Gaussian Naive Bayes | 0.0004 | about 23x faster | Class |
| YOLOv8 | 0.0092 | 1x | Class + box + confidence |
| ResNet50 | 0.0869 | about 9.4x slower | Class |

ResNet50 is the slowest because of its deep 50-layer backbone at 224 x 224. YOLOv8n stays fast despite doing detection because it is a small one-stage model.
These timings reflect each model **with its own input size and preprocessing**, so they show practical speed, not pure algorithmic efficiency.

## Discussion

**Why Gaussian Naive Bayes fails.** Flattening an image throws away the spatial relationships between neighbouring pixels, so the model cannot capture tumor shape or anatomical context.
Pixel intensities alone are not enough to separate visually similar tumors, which is why meningioma is mostly predicted as glioma.
This matches the systematic review by Bouhafra and El Bahi [1], which found deep learning generally outperforms conventional machine learning on brain tumor MRI,
and Triadyaksa et al. [11], who found Naive Bayes less effective than other methods for brain tumor detection.

**Why ResNet50 does well.** Deep convolutional features capture texture and morphology, raising accuracy from 56.00% to 95.43% and cutting the error rate to 4.57%.
The remaining glioma and meningioma confusion suggests the two classes share intensity, texture and appearance patterns.
This agrees with ResNet-based results by Musa [13] and Ali et al. [12], with transfer-learning comparisons [5], [6], [15], [16],
and with EfficientNet [17] and InceptionResNetV2 [22] studies showing that pretrained features are a strong strategy for this task.

**Why YOLOv8 is the best balance.** YOLOv8 reaches 98.00% accuracy and the lowest error rate (2.00%) at 0.0092 s per image.
The accuracy gain over ResNet50 is modest, but the bounding box and confidence score let a clinician check *where* the model is looking,
instead of trusting a label alone. This supports Indra, Satria and Supriyanto [10] on YOLO for tumor detection and localization in MRI.
Its highest specificity (0.9934) also means the fewest false positives.

**Answer to the research questions.** Complexity *is* justified here: the jump from Gaussian Naive Bayes to deep models is large,
and the object detector turns out to be both the most accurate classifier and much faster than ResNet50.
Looking at several metrics together, rather than accuracy alone, gives a clearer view of this trade-off [18].
Gaussian Naive Bayes remains useful as a very cheap baseline or for teaching, but not for complex MRI patterns.

**What is new.** Most earlier work compares models of one family (CNN vs CNN, transfer model vs transfer model, or hybrids) [4], [5], [7], [20], [21].
This study compares a probabilistic classifier, a deep classifier and an object detector under one setting, which shows the trade-off between accuracy, error rate, speed and localization.

## Conclusion

- Model architecture and feature representation strongly affect brain tumor MRI classification. Models that learn richer image representations classify better.
- Better accuracy comes with more computation, so accuracy and speed have to be balanced for real applications.
- **Gaussian Naive Bayes** is the fastest (0.0004 s/img) but the least accurate (56.00%, error rate 44.00%).
- **ResNet50** improves every classification metric through deep feature extraction (95.43%, error rate 4.57%) but is the slowest.
- **YOLOv8** performs best overall (98.00% accuracy, 0.9806 precision, 0.9800 recall and F1, 0.9934 specificity, 2.00% error rate), stays efficient, and localizes the tumor.
- Object detection frameworks can work not only as localization tools but also as effective classifiers for computer-aided brain tumor diagnosis.

## Limitations and future work

**Limitations**

- **No separate validation set.** The 20% test split is also passed as `validation_data` to ResNet50 (for early stopping and learning-rate reduction) and as the YOLO `val` set (for choosing `best.pt`). Scores for both deep models may therefore be slightly optimistic. A train / validation / test split would make the comparison stricter.
- **YOLOv8 ROC-AUC is approximate.** Its image-level probability is a one-hot vector holding only the top box's confidence, so its ROC curve has few thresholds. Accuracy, F1 and specificity compare it more fairly.
- **"No box" counts as No Tumor.** A tumor that YOLOv8 misses entirely becomes a false negative for the tumor class, which is the costly error in a clinical setting.
- **Different input sizes.** Each model uses its recommended resolution, so inference times reflect practical setups, not identical conditions.
- **Frozen ResNet50 backbone.** Only the head is trained; unfreezing the last blocks could narrow the gap with YOLOv8.
- **One dataset, one random seed.** Results are not validated on scans from other institutions. This is a research comparison, not a diagnostic tool.

**Future work**

- Larger and more diverse, multi-institutional MRI datasets.
- More object detection architectures, and foundation or multimodal models [23].
- Explainable AI such as Grad-CAM to strengthen visual interpretation and clinician trust [24].
- A held-out validation split and repeated runs with several seeds.

## Repository guide: which notebook is final

```
.
├── comparison_of_resnet50_and_yolov8_for_multi_class_(2).ipynb   <- final, use this one
├── comparison_of_resnet50_and_yolov8_for_multi_class_(1).ipynb
├── comparison-of-resnet50-and-yolov8-for-multi-class.ipynb       <- Kaggle export
├── comparison_of_resnet50_and_yolov8_for_multi_class.ipynb
├── docs/assets/                                                   <- figures used in this README
└── README.md
```

| File | Date | Contents |
|---|---|---|
| **`comparison_of_resnet50_and_yolov8_for_multi_class_(2).ipynb`** | **26 May 2026** | **Final, 50 cells.** All three models, side-by-side predictions for all three, wrong-prediction analysis, error rate, dataset / training / preprocessing specification tables, accuracy vs inference time plot, YOLOv8 detection table and written interpretation. |
| `comparison_of_resnet50_and_yolov8_for_multi_class_(1).ipynb` | 25 May 2026 | Adds Gaussian Naive Bayes, the three-model ROC comparison and the inference-time benchmark (34 cells). |
| `comparison-of-resnet50-and-yolov8-for-multi-class.ipynb` | 25 May 2026 | Kaggle export (Version 2) of the 34-cell notebook. |
| `comparison_of_resnet50_and_yolov8_for_multi_class.ipynb` | 25 May 2026 | First version: ResNet50 vs YOLOv8 only (26 cells). |

Notebook flow (final version): install and imports, dataset loading and stratified split, ResNet50 build / train / evaluate, YOLO dataset conversion and YAML, YOLOv8 train / validate / image-level evaluation, metric comparison and ROC, visual and wrong-prediction analysis, Gaussian Naive Bayes features / train / evaluate, inference-time benchmark, summary tables and interpretation.

## How to run

The notebooks read the dataset from the Kaggle input path, so Kaggle is the simplest option.

### Kaggle (recommended)

1. Open the [Kaggle notebook](https://www.kaggle.com/code/claraangelita/comparison-of-resnet50-and-yolov8-for-multi-class), or upload the final notebook to a new Kaggle notebook.
2. Add the dataset `ahmedsorour1/mri-for-brain-tumor-with-bounding-boxes` as input.
3. In Settings, turn on **GPU T4** and **Internet** (needed for `pip install ultralytics` and the pretrained weights).
4. Run all cells. A full run takes around half an hour on a T4; YOLOv8 training alone is about 15 minutes.

### Google Colab or local

1. Download the dataset from Kaggle and set `BASE_PATH` in the third code cell to the extracted folder.
2. YOLO files are written under `/kaggle/working/`. Point `YOLO_SPLIT_PATH`, `yaml_path`, the `project` argument of `yolo_model.train` and `best_yolo_path` to a writable folder.
3. Install the dependencies and run all cells:

```bash
pip install ultralytics tensorflow opencv-python scikit-learn pandas matplotlib seaborn pyyaml
```

A CUDA GPU is strongly recommended. YOLOv8 falls back to CPU, but training then takes hours.

<a id="tech-stack"></a>
**Tech stack:** Python 3.12 · TensorFlow / Keras (ResNet50) · Ultralytics 8.4 on PyTorch 2.10 (YOLOv8n) · scikit-learn (Gaussian Naive Bayes, metrics) · OpenCV · pandas · Matplotlib · seaborn

## Reproducibility note

GPU training of ResNet50 is not fully deterministic, so its scores move slightly from run to run.
The figures in the [Results](#results) section are the ones reported in the paper.
The saved outputs of the notebooks in this repository come from later re-runs on the same split, where ResNet50 scored between 96.48% and 97.05%:

| Run (saved notebook output) | GNB accuracy | ResNet50 accuracy | ResNet50 ROC-AUC | YOLOv8 accuracy |
|---|---:|---:|---:|---:|
| Paper | 56.00% | 95.43% | 0.9963 | 98.00% |
| `..._multi_class_(2).ipynb` (final) | 56.00% | 97.05% | 0.9977 | 98.00% |
| `..._multi_class_(1).ipynb` | 56.00% | 96.67% | 0.9972 | 98.00% |
| Kaggle export | 56.00% | 96.48% | 0.9974 | 98.00% |

Gaussian Naive Bayes and YOLOv8 give the same results on every run. The ranking of the three models never changes.

## Authors and citation

| | Role |
|---|---|
| **Clara Angelita Karunia Dewi** ([@claraanjelitakd](https://github.com/claraanjelitakd), [Kaggle](https://www.kaggle.com/claraangelita)) | First author. Designed the experiment and built everything in this repository: data preparation and the shared stratified split, preprocessing for each model, the Gaussian Naive Bayes, ResNet50 and YOLOv8 pipelines, the evaluation and specificity metrics, the inference-time benchmark, the visual analysis and the paper write-up. |
| **Drs. Jong Jek Siang, M.Sc.** | Co-author and supervisor (corresponding author), Universitas Kristen Duta Wacana. Guidance, suggestions and feedback throughout the research. |

If you use this work, please cite:

```bibtex
@article{dewi_jong_brain_tumor_mri,
  title   = {Comparison of Gaussian Na{\"i}ve Bayes, ResNet50, and YOLOv8 in Brain Tumor MRI Classification},
  author  = {Dewi, Clara Angelita Karunia and Jong, Jek Siang},
  note    = {Information Technology Department, Universitas Kristen Duta Wacana},
  url     = {https://github.com/claraanjelitakd/brain-tumor-mri-resnet50-vs-yolov8}
}
```

**Acknowledgments.** Universitas Kristen Duta Wacana for supporting this research; Ahmed Sorour for the Kaggle dataset;
and the scikit-learn, TensorFlow / Keras, PyTorch and Ultralytics communities for the open-source tools.

## References

1. S. Bouhafra and H. El Bahi, "Deep Learning Approaches for Brain Tumor Detection and Classification Using MRI Images (2020 to 2024): A Systematic Review," *J. Imaging Inform. Med.*, vol. 38, no. 3, pp. 1403-1433, 2025. [doi:10.1007/s10278-024-01283-8](https://doi.org/10.1007/s10278-024-01283-8)
2. D. Husen, "Klasifikasi Citra MRI Tumor Otak Menggunakan Metode Convolutional Neural Network," *bit-Tech*, vol. 7, no. 1, pp. 143-152, 2024. [doi:10.32877/bt.v7i1.1576](https://doi.org/10.32877/bt.v7i1.1576)
3. A. T. Hidayat, I. M. D. Maysanjaya, I. M. G. Sunarya, and M. W. A. Kesiman, "Application of conditional lightweight GAN for retinal fundus image synthesis based on diabetic retinopathy severity levels on the IDRiD dataset," *Matrix: Jurnal Manajemen Teknologi dan Informatika*, vol. 16, no. 1, pp. 1-11, 2026. [doi:10.31940/matrix.v16i1.1-11](https://doi.org/10.31940/matrix.v16i1.1-11)
4. P. Desiana et al., "Classification Brain Tumor in Hyperparameter-Optimization of VGG-16 Model and Data Augmentation Analysis," *JUITA: Jurnal Informatika*, vol. 14, no. 1, pp. 11-21, 2026. [doi:10.30595/juita.v14i1.27675](https://doi.org/10.30595/juita.v14i1.27675)
5. M. F. F. Mardianto, E. Pusporani, F. N. Salsabila, A. N. Nitasari, and N. Lu'lu'a, "Optimizing Brain Tumor MRI Classification with Transfer Learning: A Performance Comparison of Pre-Trained CNN Models," *JANAPATI*, vol. 14, no. 1, pp. 13-26, 2025. [doi:10.23887/janapati.v14i1.87377](https://doi.org/10.23887/janapati.v14i1.87377)
6. M. B. Kurniawan and E. Utami, "Performance Comparison of ResNet50, VGG16, and MobileNetV2 for Brain Tumor Classification on MRI Images," *Sistemasi: Jurnal Sistem Informasi*, vol. 14, no. 2, pp. 767-777, 2025. [doi:10.32520/stmsi.v14i2.5054](https://doi.org/10.32520/stmsi.v14i2.5054)
7. A. Fauzi, A. L. Fuadi, and A. H. Yunial, "Comparative Analysis of Hybrid CNN-ViT and CNN for Brain Tumor Classification," *Jurnal Informatika Sunan Kalijaga*, vol. 11, no. 1, pp. 127-142, 2026. [doi:10.14421/jiska.5860](https://doi.org/10.14421/jiska.5860)
8. A. D. K. Dewi, E. E. Julita, and R. W. Yulianti, "Analisis Kinerja Arsitektur CNN AlexNet dan VGG16 Untuk Klasifikasi Tumor Otak," *JUTIK*, vol. 11, no. 2, pp. 278-287, 2025. [doi:10.36002/jutik.v11i2.3900](https://doi.org/10.36002/jutik.v11i2.3900)
9. R. Disci, F. Gurcan, and A. Soylu, "Advanced Brain Tumor Classification in MR Images Using Transfer Learning and Pre-Trained Deep CNN Models," *Cancers*, vol. 17, no. 1, 2025. [doi:10.3390/cancers17010121](https://doi.org/10.3390/cancers17010121)
10. Z. Indra, B. Satria, and C. Supriyanto, "Detection and Localization of Brain Tumors on MRI Images Using the YOLO Algorithm," *JAIC*, vol. 9, no. 4, p. 1625, 2025. [doi:10.30871/jaic.v9i4.10047](https://doi.org/10.30871/jaic.v9i4.10047)
11. P. Triadyaksa, H. Z. Ahmad, and I. Marhaendrajaya, "Support Vector Machine, Naive Bayes, and Artificial Neural Network Back Propagation Comparison in Detecting Brain Tumor," *Diponegoro Medical Journal*, vol. 13, no. 4, pp. 221-226, 2024. [doi:10.14710/dmj.v13i4.45462](https://doi.org/10.14710/dmj.v13i4.45462)
12. R. R. Ali et al., "Learning Architecture for Brain Tumor Classification Based on Deep Convolutional Neural Network: Classic and ResNet50," *Diagnostics*, vol. 15, no. 5, pp. 1-14, 2025. [doi:10.3390/diagnostics15050624](https://doi.org/10.3390/diagnostics15050624)
13. M. N. Musa, "MRI-Based Brain Tumor Classification using ResNet-50 and Optimized Softmax Regression," *Jurnal Infotel*, vol. 16, no. 3, pp. 598-614, 2024. [doi:10.20895/infotel.v16i3.1175](https://doi.org/10.20895/infotel.v16i3.1175)
14. A. Sorour, "MRI for Brain Tumor with Bounding Boxes," Kaggle. [kaggle.com/datasets/ahmedsorour1/mri-for-brain-tumor-with-bounding-boxes](https://www.kaggle.com/datasets/ahmedsorour1/mri-for-brain-tumor-with-bounding-boxes)
15. Noviyanto and S. D. Pamuja, "Perbandingan Model CNN Transfer Learning untuk Deteksi Tumor Otak Berbasis Citra MRI," *JKTI*, vol. 1, no. 2, pp. 47-53, 2025. [doi:10.61902/jkti.v1i2.2185](https://doi.org/10.61902/jkti.v1i2.2185)
16. M. A. Khan et al., "Transfer learning for accurate brain tumor classification in MRI: a step forward in medical diagnostics," *Discover Oncology*, vol. 16, no. 1, 2025. [doi:10.1007/s12672-025-02671-4](https://doi.org/10.1007/s12672-025-02671-4)
17. A. Ishaq, F. U. M. Ullah, P. Hamandawana, D. J. Cho, and T. S. Chung, "Improved EfficientNet Architecture for Multi-Grade Brain Tumor Detection," *Electronics*, vol. 14, no. 4, 2025. [doi:10.3390/electronics14040710](https://doi.org/10.3390/electronics14040710)
18. F. Ainurrahman, H. Farisi, and D. Kurnianingtyas, "Model creation for Denial of Service (DoS) attack classification using an ensemble learning approach on multi-dataset network traffic," *Matrix: Jurnal Manajemen Teknologi dan Informatika*, vol. 16, no. 1, pp. 49-61, 2026. [doi:10.31940/matrix.v16i1.49-61](https://doi.org/10.31940/matrix.v16i1.49-61)
19. N. Sasita, F. Z. Ray, M. A. Wildan, T. Hutagalung, and R. Febrianto, "Deep Learning-Based Brain Tumor Classification Using Convolutional Neural Network," *Jurnal Elektro*, vol. 18, no. 1, pp. 20-27, 2025. [doi:10.25170/jurnalelektro.v18i1.6658](https://doi.org/10.25170/jurnalelektro.v18i1.6658)
20. S. M. Rasa et al., "Brain tumor classification using fine-tuned transfer learning models on magnetic resonance imaging (MRI) images," *Digital Health*, vol. 10, pp. 1-31, 2024. [doi:10.1177/20552076241286140](https://doi.org/10.1177/20552076241286140)
21. M. A. Zaidan and L. B. Handoko, "Classification of Brain Tumors Using a Hybrid VGG16-ResNet50 Architecture with SVM," *JAIC*, vol. 10, no. 2, pp. 1359-1368, 2026. [doi:10.30871/jaic.v10i2.12309](https://doi.org/10.30871/jaic.v10i2.12309)
22. V. A. T. Kurniawan, E. C. Niswary, C. S. K. Aditya, and D. R. Chandranegara, "Brain Tumor Classification Using InceptionResNet-V2 And Transfer Learning Approach," *JITK*, vol. 10, no. 1, pp. 91-99, 2024. [doi:10.33480/jitk.v10i1.5223](https://doi.org/10.33480/jitk.v10i1.5223)
23. F. J. Dorfner, J. B. Patel, J. Kalpathy-Cramer, E. R. Gerstner, and C. P. Bridge, "A review of deep learning for brain tumor analysis in MRI," *npj Precision Oncology*, vol. 9, no. 1, 2025. [doi:10.1038/s41698-024-00789-2](https://doi.org/10.1038/s41698-024-00789-2)
24. I. R. Putra, Zulrahmadi, A. Swandi, Yulia, and T. D. Putri, "Enhanced Classification of Brain MRI Images for Tumor Detection Using Transfer Learning and Grad-CAM-Based Explainable Convolutional Neural Network (CNN)," *Journal of ICT Applications and System*, vol. 4, no. 2, pp. 76-88, 2025. [doi:10.56313/jictas.v4i2.454](https://doi.org/10.56313/jictas.v4i2.454)
