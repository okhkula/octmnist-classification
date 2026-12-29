# 👁️ Retinal OCT Image Classification Under Class Imbalance

![Python](https://img.shields.io/badge/Python-3-3776AB?logo=python&logoColor=white) ![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white) ![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white) ![MedMNIST](https://img.shields.io/badge/MedMNIST-OCTMNIST-2E8B57)

A **convolutional neural network (CNN)** built in PyTorch that sorts retinal OCT scans into four classes (**CNV, DME, Drusen and Normal**) when the training data is heavily imbalanced.

Team project for **BAI301 Deep and Reinforcement Learning Lab** (Ajman University, Fall 2026–2027).

## 📊 Results (test set)

| Model | Accuracy | Macro precision | Macro recall | Macro F1 |
|-------|----------|-----------------|--------------|----------|
| Majority-class baseline | 0.250 | 0.063 | 0.250 | 0.100 |
| **CNN** 🏆 | **0.683** | **0.723** | **0.683** | **0.653** |

Macro F1 is the main metric because it gives all four classes equal weight.

| Class | Precision | Recall | F1 | Share of training data |
|-------|-----------|--------|----|------------------------|
| Normal | 0.673 | 0.904 | 0.771 | 47.2% |
| DME | 0.899 | 0.644 | 0.751 | 10.5% |
| CNV | 0.584 | 0.936 | 0.719 | 34.4% |
| Drusen | 0.738 | 0.248 | 0.371 | 8.0% |

![CNN confusion matrix on the test set](images/confusion-matrix.png)

**What we learned**

- The CNN clearly beats the baseline, but it leans towards the two largest classes: CNV and Normal receive 737 of the 1,000 test predictions.
- **Drusen**, the smallest class, is the hardest. Only 24.8% of Drusen images are found; most are mistaken for CNV (97) or Normal (88).
- Macro F1 falls from 0.80 on validation to 0.65 on test. The validation set is imbalanced like the training set, while the test set is balanced, so weak Drusen results count for more.
- Adjusting predictions for class frequency raised validation recall but lowered macro F1 (0.752 vs 0.800), so the standard highest-probability rule was kept.

## 🗃️ Dataset

[OCTMNIST](https://medmnist.com/) from MedMNIST: grayscale 28×28 retinal scans with official splits.

| Class | Training | Validation | Test |
|-------|----------|------------|------|
| CNV (choroidal neovascularization) | 33,484 | 3,721 | 250 |
| DME (diabetic macular edema) | 10,213 | 1,135 | 250 |
| Drusen (deposits beneath the retina) | 7,754 | 862 | 250 |
| Normal | 46,026 | 5,114 | 250 |
| **Total** | **97,477** | **10,832** | **1,000** |

![Sample training scans from each class](images/sample-scans.png)

## 🔍 How it works

1. **Prepare:** scale pixel values to 0–1 and convert the images to PyTorch tensors
2. **Baseline:** always predict the largest training class (Normal)
3. **Model:** two convolution blocks (16 and 32 filters, ReLU, max pooling), then fully connected layers of 128 and 4 units
4. **Train:** 15 epochs with Adam (learning rate 0.001, batch size 64) and cross-entropy loss, keeping the checkpoint with the best validation macro F1 (epoch 14)
5. **Choose a decision rule:** compare two rules on validation data only
6. **Evaluate:** score the final model once on the test set

## 🚧 Limitations and next steps

- 28×28 images lose fine retinal detail, and results come from a single run with one random seed.
- The loss was not weighted by class. Class weights, oversampling, data augmentation, higher-resolution images and a deeper network such as ResNet-18 are the next things to try.

## 📁 Contents

- [`octmnist_classification.ipynb`](octmnist_classification.ipynb): the full notebook with code, charts and analysis

## ▶️ Running it

[Open the notebook in Google Colab](https://colab.research.google.com/github/okhkula/Multiclass-Classification-Under-Class-Imbalance-Using-OCTMNIST/blob/main/octmnist_classification.ipynb) and select **Runtime → Run all**. The dataset (about 55 MB) downloads automatically.

To run it in Jupyter, install the libraries first:

```bash
pip install -r requirements.txt
```

## 👥 Team

- Shahd Abdullah Abdo
- Shaima Hamid Ali
- Bibi Ekhkla Hashimi

## ⚠️ Disclaimer

This is a student project for learning only. It must not be used for medical diagnosis.

## 📄 License

The code is under the [MIT License](LICENSE). OCTMNIST is licensed separately under CC BY 4.0:

> Yang, J., Shi, R., Wei, D., Liu, Z., Zhao, L., Ke, B., Pfister, H., & Ni, B. (2023). MedMNIST v2 – A large-scale lightweight benchmark for 2D and 3D biomedical image classification. *Scientific Data*, 10, 41.
