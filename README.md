# facial-recognition-project

End-to-end face recognition: a custom Siamese CNN trained with triplet loss on LFW, a separate test
script, a FastAPI backend and a web front end (image, video, live webcam, enrolment, gallery).
No pretrained face-recognition model is used. OpenCV's Haar cascade only **finds** faces.

## Folder structure
```
src/         config, preprocess, model, loss, mining, dataset, prepare_data, explore, train, compare_mining, gallery
test.py      separate testing script (no training code)
backend/     FastAPI app (main.py) and recognizer + tracker (recognizer.py)
frontend/    index.html, js/app.js, css/ (custom + compiled Tailwind), vendor/ (jQuery, Bootstrap)
tailwind/    Tailwind config used to build css/tailwind.css
models/      face_embedding.pth (weights) and config.json (preprocessing, thresholds)
results/     plots, tables and the evaluation report
tests/       automated tests
```

## Install (Windows, Python 3.10 - 3.12)
Double-click `setup.bat`, or:
```
py -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Run the app (the trained model is included; no dataset needed)
Double-click `start.bat`, or:
```
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```
Open http://127.0.0.1:8000. Enrol yourself first (**Enrol** tab, 5-10 webcam photos), then use
**Webcam**. Frame skipping (2-4) and the Unknown threshold can be changed on screen
(or set `FACE_FRAME_STRIDE` before starting).

## Explore, train and test
Run in this order. The first command downloads LFW (about 230 MB).
```
python -m src.explore            # dataset plots
python -m src.prepare_data       # detect and crop faces -> data/lfw_faces.npz
python test.py                   # test the saved model
python -m src.train              # train again (overwrites models/; back it up first)
python -m src.compare_mining --epochs 3
python -m pytest -q
```
After training, run `python test.py` again: it recalibrates the thresholds.

## Method
* **Split (identity-disjoint):** the 1680 people with 2+ images are divided into train / validation /
  test by person (`results/identity_split.csv`). People with more than 50 images are kept in train.
  The 4069 people with one image cannot form an anchor-positive pair and are not used.
* **Preprocessing:** Haar detection, square crop (x1.10), 96 px, centre 80 px, scaled to [-1, 1].
  Training and the app share the same code (`src/preprocess.py`).
* **Network:** small residual CNN (width 32), 128-D L2-normalised embedding, shared weights.
* **Loss:** hand-written `max(0, ||a-p||^2 - ||a-n||^2 + 0.2)`; margin and 128-D follow FaceNet.
* **Training:** 36 warm-up epochs with a temporary margin-softmax head on training identities
  (discarded afterwards), then 24 epochs of triplet loss with online semi-hard mining.
  The warm-up is an addition to FaceNet, used because LFW is very small for training from scratch.
  `--warmup-epochs 0` trains with triplet loss only.
* **Identification:** class centroid per enrolled person, distance above the threshold = Unknown.
  Nearest neighbour, centroid and k-NN are compared on validation (`results/identification_methods.csv`).

## Results (test people never seen in training)
| Metric | Value |
|---|---|
| Verification accuracy (3000 same + 3000 different pairs) | 88.50 % |
| ROC-AUC | 0.9543 |
| 10-person gallery: rank-1 | 90.45 % |
| 10-person gallery: known accepted and correctly named | 75.80 % |
| 10-person gallery: unknown rejected | 85.12 % |
| Large gallery: known accepted and correctly named | 72.45 % |
| Large gallery: unknown rejected | 50.85 % |

This is not the official LFW 10-fold protocol. The identification threshold is calibrated on validation
people for a 10-person gallery; that choice was made after a first test run with a stricter,
large-gallery threshold, so identification figures are slightly less independent than verification.

### Mining comparison (from random weights, 3 epochs, triplet loss only)
| Mining | Validation AUC | What happens |
|---|---|---|
| Easy | 0.626 | loss is 0, so the network barely learns |
| Semi-hard | 0.838 | best; stable |
| Hard | 0.806 | high loss, learns more slowly |

See `results/` for loss curves, ROC, distance histograms, t-SNE/PCA and correct/wrong examples.

## Limitations
Small dataset and model; strong side poses, poor light, glasses changes or very small faces reduce
accuracy. There is no liveness check (a photo of a person is recognised as that person).
`backend/gallery.json` holds biometric data: it is git-ignored; enrol only people who agree.
