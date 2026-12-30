<a href="https://handwritten-recognition.streamlit.app/"><img src="docs/banner.svg" alt="The word HOME is written by hand, cut into letters, and marked right by the network" width="100%"></a>

# Handwritten Character & Word Recognition

Write a letter or a whole word by hand, or upload a photo of one, and a convolutional network reads it back. I trained it on EMNIST, and it also chooses where to cut a word into letters.

**[Open the app](https://handwritten-recognition.streamlit.app/)** · **[Try it on my portfolio](https://mohamedrefaee.vercel.app/#work)**, where it runs inside the browser

## Key Features

### A whole word
- Write a word on a wide canvas, or upload a photo of one, and read it back as text.
- Letters may be made of several strokes (H, K, E) and may lightly touch each other.
- Decides between letters and digits, and between capitals and small letters, for the word as a whole.
- Shows how the word was cut, and how sure the model is of every letter.

### One letter
- Draw a letter or a digit anywhere on the canvas, at any size, or upload a photo of one.
- Shows the best answer and the next two guesses with their probabilities.

*Words must be written in separate letters. Joined-up (cursive) writing and full pages are not supported.*

## How a word is read

```text
Canvas or photo
      ↓
Ink mask
      ↓
Cut into more pieces than there are letters   (connected ink, plus the thin places of wide shapes)
      ↓
Try every run of 1 to 5 neighbouring pieces as one letter
      ↓
CharNet with a 48th answer: "this is not a letter"
      ↓
The best covering of the whole word wins   (dynamic programming)
      ↓
Letters or digits, capitals or small letters: decided once for the word
```

Cutting first and classifying later fails on handwriting: an M looks like two letters, and the bars of
an H look like three. Here the classifier itself chooses the cuts. For that it must know what a wrong
cut looks like, so `src/train_words.py` fine-tunes CharNet on words built from EMNIST training letters
and teaches it the extra class.

## Results

| | Before | Now |
| --- | ---: | ---: |
| One letter, drawn at any size and place | 52.2% | **89.0%** |
| Whole word right, letters spaced | 41.8% | **79.0%** |
| Whole word right, letters close together | 33.0% | **76.0%** |
| Whole word right, letters touching | 5.0% | **53.2%** |

Test words are built from real EMNIST **test** letters, which neither model has seen, each letter by a
different random writer. A word only counts when every letter is right (capitals and small letters count
as equal).

On the full EMNIST Balanced test set (18,800 letters and digits, 47 classes) the model in the app is right on 89.4%.

## Machine Learning Approach
- **Dataset:** EMNIST Balanced dataset (47 classes: digits, uppercase, and lowercase letters).
- **Model:** `CharNet`, a custom lightweight VGG-style CNN.
- **Input:** 28x28 grayscale images.
- **Output:** Probability distribution over 47 character classes.
- **Training:** The model is trained to minimize categorical cross-entropy loss, utilizing Batch Normalization, Dropout, and Global Average Pooling to prevent overfitting.

## Project Structure
- `app.py`: The Streamlit web application.
- `src/`: Core Python modules for ML logic (`model.py`, `data_loader.py`, `preprocessing.py`, etc.). `reader.py` reads letters and words; `train_words.py` trains the model it uses.
- `notebooks/`: Jupyter notebooks used for data exploration and model training (e.g., `01_pipeline.ipynb`).
- `models/`: Directory storing the saved, compiled `.keras` models.
- `tests/`: Pytest unit tests validating the data pipelines and model architecture.

*Note: The repository also contains an earlier experiment (`02_iam_crnn.ipynb` and `models/iam_crnn_best.keras`) for word-level CRNN/CTC recognition using the IAM dataset. This is a separate historical experiment and does not power the current Streamlit application.*

## Installation

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. (Optional) Run tests to verify the environment:
```bash
pytest tests/
```

3. Start the Streamlit application:
```bash
streamlit run app.py
```
