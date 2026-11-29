# Dual-Backbone-Moringa-Leaf-Disease-Classification
# Dual-Backbone Moringa Leaf Disease Classification with Complementary HSV Colour Encoding and CBAM Attention

![Python](https://img.shields.io/badge/Python-3776AB?style=flat&logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?style=flat&logo=tensorflow&logoColor=white)
![Deep Learning](https://img.shields.io/badge/Deep%20Learning-CNN-orange)
![Computer Vision](https://img.shields.io/badge/Domain-Computer%20Vision-blue)
![IEEE](https://img.shields.io/badge/Conference-IEEE%20ICCIT%202026-00629B)
![Agriculture AI](https://img.shields.io/badge/AI-Precision%20Agriculture-green)

## Conference Recognition

This research paper has been **accepted for presentation** at the 2026 29th International Conference on Computer and Information Technology (ICCIT), organized under IEEE.

| Information | Details |
|---|---|
| Conference | 2026 29th International Conference on Computer and Information Technology (ICCIT) |
| Date | 18–20 December 2026 |
| Venue | Cox's Bazar, Bangladesh |
| Publisher | IEEE |
| ISBN | 979-8-3195-0171-4/26/$31.00 ©2026 IEEE |
| Status | Accepted for Presentation |
| Conference Website | [ICCIT 2026](https://iccit.org.bd/2026/) |

## Authors

1. **Md. Nahin Munkar** — Department of Computer Science and Engineering, University of Chittagong, Bangladesh
2. **Farah Jahan** — Department of Computer Science and Engineering, University of Chittagong, Bangladesh
3. **Mohammad Khairul Islam** — Department of Computer Science and Engineering, University of Chittagong, Bangladesh
4. **Most. Sumaiya Akter Sithi** — Department of Computer Science and Engineering, Daffodil International University, Bangladesh

## About the Research

Moringa oleifera, commonly known as the drumstick tree, is an important nutritional and medicinal plant widely cultivated across South Asia and other regions. Leaf diseases can significantly affect its agricultural value, making accurate and timely disease identification important for effective crop management.

This research proposes a **dual-backbone deep learning framework with complementary HSV colour encoding and CBAM attention** for automated multi-class Moringa leaf disease classification.

The study focuses on a particularly challenging classification problem: distinguishing bacterial leaf spot from yellow leaf disease. These two conditions can exhibit similar yellowish appearances, making their differentiation difficult using conventional image classification approaches.

To address this challenge, the proposed architecture combines:

- **MobileNetV3-Small:** Extracts global and discriminative visual features.
- **EfficientNetB3 with CBAM:** Captures important spatial and channel-wise features, particularly small necrotic regions.
- **HSV Colour Branch:** Explicitly learns hue and saturation information to distinguish visually similar disease symptoms.

The three feature representations are fused into a unified 2,176-dimensional representation for final classification.

The proposed model achieved **95.74% test accuracy, 96.03% macro F1-score, and 0.9974 macro AUC** on a duplicate-aware, group-wise held-out test set.

## Research Objectives

The primary objectives of this research are:

- Develop a multi-branch deep learning architecture for Moringa leaf disease classification.
- Improve discrimination between bacterial leaf spot and yellow leaf disease.
- Integrate complementary colour-space information through an HSV-based feature extraction branch.
- Enhance spatial and channel-wise feature representation using CBAM attention.
- Reduce potential data leakage through exact and perceptual duplicate detection.
- Evaluate the contribution of individual architectural components through controlled ablation experiments.
- Compare the proposed framework with existing MoringaLeafNet classification benchmarks.

## Dataset Overview

This study utilizes **MoringaLeafNet (Fifth Release)**, a publicly available multi-class Moringa leaf disease image dataset.

The dataset contains 2,817 images distributed across four categories.

### Dataset Distribution

| Class | Number of Images |
|---|---:|
| Bacterial Leaf Spot | 857 |
| Cercospora Leaf Spot | 568 |
| Healthy | 597 |
| Yellow Leaf | 795 |
| **Total** | **2,817** |

### Classification Categories

1. **Bacterial Leaf Spot:** Characterized by dark lesions and surrounding chlorotic tissue.
2. **Cercospora Leaf Spot:** A fungal disease associated with rounded necrotic patches.
3. **Healthy:** Leaves without visible disease symptoms.
4. **Yellow Leaf:** General leaf yellowing associated with conditions such as nutrient deficiency, water stress, or senescence.

## Data Preparation and Leakage Control

A major contribution of this research is the implementation of a duplicate-aware dataset preparation and splitting pipeline.

### 1. Leaf-Region Cropping

HSV-based colour thresholding was used to identify and crop the leaf region, reducing unnecessary background information while preserving important visual features.

### 2. Duplicate Detection

Two complementary duplicate detection techniques were applied:

- **SHA-256 Hashing:** Identified byte-identical images.
- **Perceptual Hashing (pHash) and SSIM:** Detected visually similar images and confirmed potential near-duplicate pairs.

The audit identified 36 near-duplicate merges, resulting in 2,781 image groups from the original 2,817 images.

### 3. Group-Wise Dataset Splitting

The dataset was partitioned at the group level to prevent detected near-duplicates from appearing across different splits.

| Split | Images | Percentage |
|---|---:|---:|
| Training | 1,975 | 70% |
| Validation | 419 | 15% |
| Testing | 423 | 15% |
| **Total** | **2,817** | **100%** |

The partition was generated using random seed 42.

### 4. Class Balancing

Class balancing was performed only on the training split using augmented samples.

| Class | Original Training Images | Balanced Images |
|---|---:|---:|
| Bacterial Leaf Spot | 599 | 599 |
| Cercospora Leaf Spot | 400 | 599 |
| Healthy | 419 | 599 |
| Yellow Leaf | 557 | 599 |
| **Total** | **1,975** | **2,396** |

Validation and test sets retained their original class distributions.

## Proposed Architecture: Dual-Backbone with HSV and CBAM

<img width="1033" height="283" alt="image" src="https://github.com/user-attachments/assets/7a037877-7e45-4436-b7c3-50bf0cc956b8" />


The proposed architecture consists of three parallel feature extraction branches.

### 1. MobileNetV3-Small Branch

MobileNetV3-Small serves as the first pretrained backbone.

- Extracts global visual representations.
- Uses efficient inverted residual blocks.
- Provides a compact 576-dimensional feature descriptor through Global Average Pooling.

### 2. CBAM-Enhanced EfficientNetB3 Branch

EfficientNetB3 is used as the second pretrained backbone and enhanced with a Convolutional Block Attention Module (CBAM).

CBAM performs two complementary attention operations:

- **Channel Attention:** Identifies the most informative feature channels.
- **Spatial Attention:** Highlights important spatial regions within feature maps.

The attention-refined feature maps are passed through Global Average Pooling to produce a 1,536-dimensional descriptor.

### 3. HSV Colour Encoding Branch

A lightweight third branch processes the RGB input through an in-graph RGB-to-HSV transformation.

The branch explicitly learns colour-related information, particularly hue and saturation, which are important for distinguishing bacterial leaf spot from yellow leaf disease.

Its architecture includes:

- RGB-to-HSV transformation
- 1 × 1 Convolution
- Batch Normalization
- 3 × 3 Convolution
- Max Pooling
- Additional 3 × 3 Convolution
- Global Average Pooling
- Fully Connected Layer
- Dropout

The resulting feature descriptor contains 64 dimensions.

### 4. Feature Fusion and Classification

The three feature descriptors are concatenated:

| Feature Branch | Dimensions |
|---|---:|
| MobileNetV3-Small | 576 |
| CBAM-Enhanced EfficientNetB3 | 1,536 |
| HSV Colour Branch | 64 |
| **Fused Representation** | **2,176** |

The fused representation passes through:

- Dropout (0.35)
- Dense Layer (256 units, ReLU)
- Dropout (0.25)
- Softmax Classification Layer

The final output predicts one of the four Moringa leaf categories.

## Training Strategy

A two-phase transfer learning strategy was employed.

### Phase 1: Feature Extraction

- Both pretrained backbones were frozen.
- The fusion head and HSV branch were trained.
- Learning rate: 3 × 10⁻⁴.
- Early stopping was applied based on validation loss.

### Phase 2: Fine-Tuning

- The upper 25% of both backbones were selectively unfrozen.
- Batch normalization layers remained frozen.
- Learning rate: 1 × 10⁻⁵.
- Fine-tuning improved the learned feature representations.

### Training Configuration

| Parameter | Configuration |
|---|---|
| Framework | TensorFlow / Keras |
| Optimizer | AdamW |
| Weight Decay | 10⁻⁴ |
| Loss Function | Categorical Cross-Entropy |
| Label Smoothing | 0.05 |
| Batch Size | 16 |
| Input Resolution | 300 × 300 |
| Random Seed | 42 |
| Hardware | 2 × NVIDIA Tesla T4 GPUs |

## Experimental Results

### Overall Performance

The proposed tri-branch architecture achieved strong classification performance on the 423-image held-out test dataset.

| Evaluation Metric | Result |
|---|---:|
| Test Accuracy | **95.74%** |
| Macro Precision | 96.07% |
| Macro Recall | 96.02% |
| Macro F1-Score | **96.03%** |
| Macro ROC-AUC | **0.9974** |
| Test Loss | 0.3057 |
| Correct Predictions | 405 |
| Misclassifications | 18 |

### Per-Class Classification Performance

| Class | Precision | Recall | F1-Score |
|---|---:|---:|---:|
| Bacterial Leaf Spot | 94.57% | 93.85% | 94.21% |
| Cercospora Leaf Spot | 98.77% | 95.24% | 96.97% |
| Healthy | 96.74% | 100.00% | 98.34% |
| Yellow Leaf | 94.21% | 95.00% | 94.61% |
| **Macro Average** | **96.07%** | **96.02%** | **96.03%** |

## Ablation Study: Understanding the Contribution of HSV and CBAM

A seven-configuration ablation study was conducted to investigate the individual and combined contributions of the architectural components.

### Ablation Results

| Configuration | CBAM | HSV | Accuracy | Macro F1 |
|---|:---:|:---:|---:|---:|
| MobileNetV2 | — | — | 91.02% | 91.64% |
| EfficientNetB3 | — | — | 92.20% | 92.70% |
| DenseNet121 | — | — | 93.14% | 93.51% |
| Dual Backbone | — | — | 94.09% | 94.43% |
| Dual Backbone + CBAM | ✓ | — | 94.09% | 94.55% |
| Dual Backbone + HSV | — | ✓ | 94.33% | 94.82% |
| **Proposed Model: Both Components** | **✓** | **✓** | **95.74%** | **96.03%** |

### Key Findings

- The dual-backbone architecture achieved 94.09% accuracy.
- Adding CBAM alone did not improve overall accuracy.
- Adding the HSV colour branch alone improved accuracy by 0.24 percentage points.
- Combining CBAM and HSV achieved 95.74% accuracy.
- The combined approach improved accuracy by 1.65 percentage points over the plain dual-backbone model.

These findings provide preliminary evidence of an interaction between spatial attention and explicit colour representation.

## Targeted Error Analysis: Bacterial Leaf Spot vs. Yellow Leaf

One of the central motivations of this research was to reduce confusion between bacterial leaf spot and yellow leaf disease.

These conditions can exhibit similar yellowish appearances, especially when bacterial infection causes chlorosis around lesions.

### Pairwise Confusion Comparison

| Configuration | Bacterial ↔ Yellow Errors |
|---|---:|
| Dual Backbone | 17 |
| Dual Backbone + CBAM | 19 |
| Dual Backbone + HSV | 19 |
| **Proposed Model** | **13** |

The proposed model reduced bacterial-yellow confusion from 19 to 13 compared with the CBAM-only configuration.

This result suggests that explicit colour representation combined with spatial attention can help address a difficult visual classification problem.

## Comparison with Published Results

The proposed model was compared with previously published MobileNetV3-Small configurations evaluated on MoringaLeafNet.

| Model | Accuracy | Macro F1 |
|---|---:|---:|
| MobileNetV3-Small-050 | 87.47% | 87.82% |
| MobileNetV3-Small-075 | 89.36% | 89.83% |
| MobileNetV3-Small-100 | 93.62% | 94.17% |
| **Proposed Tri-Branch Model** | **95.74%** | **96.03%** |

The proposed architecture achieved 2.12 percentage points higher accuracy than the published MobileNetV3-Small-100 result.

The comparison should be interpreted in the context of differences in input resolution and dataset partitioning. The controlled ablation study provides the primary evidence for the proposed architectural contributions.

## Key Research Contributions

The main contributions of this study include:

1. **Leakage-Controlled Evaluation:** An exact-hash and perceptual-hash-based duplicate audit followed by group-wise dataset partitioning.
2. **Dual-Backbone Feature Extraction:** Integration of MobileNetV3-Small and EfficientNetB3 for complementary visual representation.
3. **CBAM Attention Integration:** Enhancement of channel-wise and spatial feature selection.
4. **Complementary HSV Colour Encoding:** Introduction of a parallel colour branch to explicitly capture hue and saturation information.
5. **Feature-Level Fusion:** Combination of global, attention-refined, and chromatic representations into a 2,176-dimensional feature vector.
6. **Ablation-Based Analysis:** Investigation of the interaction between CBAM and HSV colour encoding.
7. **Targeted Error Reduction:** Reduction of bacterial leaf spot and yellow leaf classification confusion.

## Limitations and Future Research

Despite the promising results, several limitations remain:

- The experiments were conducted using a single random seed and require repeated multi-seed evaluation.
- The dataset contains detached leaves photographed against relatively plain backgrounds.
- Performance under real-world field conditions and varying illumination remains unverified.
- The bacterial-yellow classification boundary may involve ambiguity in disease severity and visual symptoms.
- The study does not include transformer-based image classifiers such as Vision Transformer (ViT) or Swin Transformer.
- Further explainability analysis is needed to verify the learned attention patterns.

Future research may explore:

- Multi-seed experiments with confidence intervals.
- Field-based evaluation under diverse environmental and illumination conditions.
- Colour constancy and illumination-aware augmentation.
- Severity-aware or hierarchical disease classification.
- Transformer-based architectures.
- Additional explainable AI methods.

## Conclusion

This research presents a dual-backbone, tri-branch deep learning framework for multi-class Moringa leaf disease classification.

By integrating MobileNetV3-Small, CBAM-enhanced EfficientNetB3, and a complementary HSV colour encoding branch, the proposed model captures global visual features, localized disease patterns, and chromatic information.

The framework achieved **95.74% test accuracy, 96.03% macro F1-score, and 0.9974 macro AUC** on a duplicate-aware held-out test set.

The ablation experiments suggest that combining CBAM attention with explicit HSV colour representation provides a meaningful improvement over using either component independently, particularly for reducing confusion between bacterial leaf spot and yellow leaf disease.

These findings highlight the potential of complementary feature learning for agricultural image classification and precision agriculture research.

## Publication Information

**Paper Title:** Dual-Backbone Moringa Leaf Disease Classification with Complementary HSV Colour Encoding and CBAM Attention

**Conference:** 2026 29th International Conference on Computer and Information Technology (ICCIT)

**Conference Date:** 18–20 December 2026

**Venue:** Cox's Bazar, Bangladesh

**Publisher:** IEEE

**ISBN:** 979-8-3195-0171-4/26/$31.00 ©2026 IEEE

**Publication Status:** Accepted for Presentation

---

**Disclaimer:** This repository presents an experimental research framework for Moringa leaf disease classification. The reported results are based on the specified dataset and experimental setup and should not be interpreted as guaranteed performance under real-world agricultural field conditions.
