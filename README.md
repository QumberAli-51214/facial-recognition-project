# FaceDesk: A Face Recognition Project with a Siamese Network

The FaceDesk recognizes faces in photos, video files and in a live webcam. I built the embedding network myself and trained it from random weights on the LFW dataset using triplet loss and No pretrained face recognition model is used.

### What This Model can do:
1. Recognise faces in an uploaded image or video
2. Recognise faces live from a webcam, with boxes and names
3. Enrol a new person from photos or webcam shots, without retraining
4. View and remove people in the gallery
5. Label strangers as Unknown
6. Change frame skipping and the Unknown threshold while the app is running
7. Quick start (Windows)

Note: "You need Python 3.10 to 3.12 and a modern browser. The trained model is included, so you do not need the dataset to run the app."



### To run the project:

1. py -m venv .venv

2. .venv\Scripts\activate

3. pip install -r requirements.txt

4. python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000

use these commands in cmd.


### How to use this?
#### Enrol first:

The gallery starts empty. Open Enrol, type a name and add atleast 10 photos with exactly one face in each. Vary the angle, expression and lighting.

#### Then recognise:

Select the Tab	What you want to do

a. Image;	Choose a photo and press Recognize image

b. Video;	Choose a video, press Analyze video, then play or seek through it

c. Webcam;	Press Start camera and allow camera access

d. Gallery;	See enrolled people or remove them

#### Tune if needed.

Every Nth frame (2 to 4): a higher number is faster but updates names less often. You can also set FACE_FRAME_STRIDE before starting.
Unknown threshold: lower is stricter. If strangers get named, lower it. If enrolled people show as Unknown, raise it or add more photos.


The percentage next to a name is a match score based on distance. It is not a probability.


### How it works ?

1. Detects the face with the Haar cascade.

2. Crop a square around it, resize to 96 px, take the centre 80 px and scale to [-1, 1].

3. Embed it: a small residual CNN turns the face into 128 numbers, normalised to length 1.

4. Compare with the average embedding of each enrolled person.

5. Decide: if the closest distance is within the threshold, show that name, otherwise Unknown.

6. For video and webcam, a small tracker follows each face and averages its embeddings so that names flicker less.


### Dataset Details:

LFW has 13,233 images of 5,749 people. It is very imbalanced that 4,069 people have only one image, while George W Bush has 530. A triplet needs two photos of the same person, so I used the 1,680 people with at least two.

The split is by person, so test identities are never seen in training.

| Split      | People | Images |
|------------|--------|--------|
| Train      | 1,311  | 7,413  |
| Validation | 134    | 578    |
| Test       | 235    | 1,173  |


Loss Function: max(0, d(a,p) - d(a,n) + 0.2), using squared distances

Margin is 0.2 and 128-D embedding: taken from the FaceNet paper

Stage 1, 36 epochs: warm-up with a temporary classification head, which is thrown away afterwards. LFW is small, so this gives the network a better starting point.

Stage 2, 24 epochs: triplet loss with online semi-hard mining, using batches of 32 people with 4 images each

I also compared three mining strategies (3 epochs each, triplet loss only, from random weights):

### Metric Verification:

Verification accuracy (3,000 same and 3,000 different pairs)	88.50%

ROC-AUC	0.9543

10-person gallery: rank-1 accuracy	90.45%

10-person gallery: known person accepted and correctly named	75.80%

10-person gallery: unknown person rejected	85.12%

Large gallery: known person accepted and correctly named	72.45%

Large gallery: unknown person rejected	50.85%

Reproducing the results

### Run these in order, inside the virtual environment:

python -m src.explore         # downloads LFW (about 230 MB) and makes the plots

python -m src.prepare_data    # detects and crops faces

python test.py                # tests the saved model

test.py contains no training code. It rewrites files in results file and updates the thresholds in models/config.json.

### To train again (back up models/ first, as it gets overwritten):

python -m src.train

python test.py

python -m src.compare_mining --epochs 3


### Automated tests:

python -m pytest -q


## Project structure

```
src/         data, model, loss, mining, training and gallery logic
test.py      separate evaluation script
backend/     FastAPI app (main.py), recogniser and tracker (recognizer.py)
frontend/    HTML, JavaScript (jQuery), Bootstrap, Tailwind and custom CSS
models/      trained weights and settings
results/     plots, tables and the evaluation report
tests/       automated tests
```

## API

| Method    | Path               | Purpose                                   |
|-----------|--------------------|-------------------------------------------|
| GET       | `/health`          | Server status and number of enrolled people |
| POST      | `/recognize`       | Recognise faces in an image (up to 10 MB) |
| POST      | `/recognize-video` | Process a video (up to 200 MB)            |
| WebSocket | `/ws/live`         | Live webcam frames                        |
| POST      | `/enroll`          | Add a person (up to 20 photos at a time)  |
| GET       | `/gallery`         | List enrolled people                      |
| DELETE    | `/gallery/{name}`  | Remove a person                           |
| GET, POST | `/settings`        | Read or change frame stride and threshold |

FastAPI's interactive docs are at http://127.0.0.1:8000/docs.

### Limitations
1. The dataset and model are small. Side poses, poor light, very small faces or a big change in appearance reduce accuracy.
2. Unknown rejection gets much weaker as the gallery grows.
3. There is no liveness check: a photo of a person can be recognised as that person. Do not use this for security.

### Privacy
Enrolled face data (embeddings and a small thumbnail) is stored locally in backend/gallery.json, which is not pushed to GitHub. Only enrol people who have agreed to it.
