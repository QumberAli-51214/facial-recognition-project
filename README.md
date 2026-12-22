# End-to-End Facial Recognition System on LFW

## 1. Project Summary

This project focuses on developing a deep learning-based facial recognition and verification system using the **Labeled Faces in the Wild (LFW)** dataset.

The project uses a ResNet18-based architecture to generate 128-dimensional face embeddings. Metric learning with Batch-Hard Triplet Loss is used to learn meaningful facial representations.

The project includes dataset exploration, preprocessing, identity-level splitting, model training, verification evaluation, and planned application development.

## 2. Folder Structure

```text
facial-recognition-project/
│
├── backend/
├── data/
├── docs/
├── frontend/
├── gallery/
├── notebooks/
│   └── explore_lfw.py
├── results/
├── saved_model/
├── src/
│   └── preprocess.py
├── .gitignore
├── README.md
└── requirements.txt
```

## 3. Installation

Clone the repository:

```bash
git clone https://github.com/QumberAli-51214/facial-recognition-project.git
cd facial-recognition-project
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows:

```bash
.venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## 4. Dataset

The project uses the **Labeled Faces in the Wild (LFW)** dataset.

Dataset statistics:

| Description | Count |
|---|---:|
| Total identities | 5,749 |
| Total images | 13,233 |
| Image dimensions | 250 × 250 |
| Single-image identities | 4,069 |
| Identities with multiple images | 1,680 |

The dataset is kept locally and is not uploaded to GitHub.

### Preprocessing

- Images converted to RGB.
- Images resized to 160 × 160 pixels.
- Processed images stored separately.
- Preprocessing summary generated.

### Identity-Level Dataset Split

Only identities with at least two images were selected for the initial metric-learning experiments.

| Split | Identities | Images |
|---|---:|---:|
| Training | 1,176 | 6,702 |
| Validation | 252 | 1,360 |
| Testing | 252 | 1,102 |
| **Total** | **1,680** | **9,164** |

Random seed: 42.

Identity-level splitting ensures that the same identity does not appear across training, validation, and testing sets.

## 5. Model Training

Model training was performed using Google Colab.

### Architecture

- Backbone: ResNet18 (pretrained)
- Embedding dimension: 128
- Embedding normalization: L2 normalization
- Loss function: Batch-Hard Triplet Loss
- Batch sampling: P-K sampling (16 identities × 2 images)
- Optimizer: AdamW
- Training epochs: 5

### Training Loss

| Epoch | Average Loss |
|---|---:|
| 1 | 0.3184 |
| 2 | 0.2501 |
| 3 | 0.1896 |
| 4 | 0.1373 |
| 5 | 0.1087 |

## 6. Testing and Evaluation

The trained model was evaluated using genuine and impostor image pairs from previously unseen test identities.

Cosine similarity was used to compare face embeddings.

The verification threshold was selected using validation data and kept fixed during final test evaluation.

### Validation Results

| Metric | Result |
|---|---:|
| ROC-AUC | 0.9378 |
| Accuracy | 84.93% |
| Balanced Accuracy | 87.04% |
| Precision | 1.22% |
| Recall | 89.17% |
| F1 Score | 0.0241 |
| EER | 14.19% |

### Final Test Results

| Metric | Result |
|---|---:|
| ROC-AUC | 0.9268 |
| PR-AUC | 0.1803 |
| Accuracy | 84.49% |
| Balanced Accuracy | 85.22% |
| Precision | 4.01% |
| Recall | 85.97% |
| F1 Score | 0.0767 |
| EER | 14.91% |

The test evaluation contained 606,651 image pairs, including 4,547 genuine pairs and 602,104 impostor pairs.

**Evaluation observation:** Although ROC-AUC indicates promising ranking performance, low precision and F1 scores highlight the challenge of class imbalance and false-positive predictions. Further improvements are required before considering the system suitable for reliable real-world verification.

## 7. Running the Application

Backend and frontend development are planned.

Application execution instructions will be added after implementation and integration are completed.

## 8. Current Project Progress

- [x] GitHub repository setup
- [x] Dataset download and extraction
- [x] Dataset exploration
- [x] Image preprocessing
- [x] Identity-level train/validation/test splitting
- [x] Google Colab training setup
- [x] ResNet18 model implementation
- [x] Metric learning preparation
- [x] Model training
- [x] Validation evaluation
- [x] Final test evaluation
- [x] Model and evaluation results saved
- [ ] Performance visualization
- [ ] Backend development
- [ ] Frontend development
- [ ] Model integration
- [ ] End-to-end testing

## 9. Technologies Used

- Python
- PyTorch
- Torchvision
- NumPy
- Pandas
- Matplotlib
- Scikit-learn
- OpenCV
- Google Colab
- Git and GitHub

## 10. Future Work

- Analyze and improve false-positive predictions.
- Explore threshold calibration and class imbalance.
- Improve model generalization.
- Develop a FastAPI backend.
- Build a frontend interface.
- Integrate the trained model into the application.
- Perform end-to-end testing.
