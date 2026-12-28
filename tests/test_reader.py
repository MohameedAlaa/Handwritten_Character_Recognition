import cv2
import numpy as np
import pytest
import tensorflow as tf

from src.config import WORD_MODEL_PATH
from src.reader import frame_letter, ink_from_photo, read_letter, read_word, CLASSES

# Letters drawn with a pen, as strokes in a box 100 wide and 100 high.
STROKES = {
    "M": [[(5, 100), (15, 0), (50, 60), (85, 0), (95, 100)]],
    "O": [[(50 + 45 * np.sin(a), 50 - 50 * np.cos(a)) for a in np.linspace(0, 2 * np.pi, 30)]],
    "H": [[(10, 0), (10, 100)], [(80, 0), (80, 100)], [(10, 50), (80, 50)]],
    "A": [[(5, 100), (45, 0), (85, 100)], [(20, 62), (70, 62)]],
    "T": [[(5, 0), (85, 0)], [(45, 0), (45, 100)]],
    "K": [[(10, 0), (10, 100)], [(75, 0), (14, 55), (78, 100)]],
    "W": [[(0, 0), (22, 100), (48, 30), (74, 100), (96, 0)]],
    "E": [[(75, 0), (10, 0), (10, 100), (75, 100)], [(10, 50), (65, 50)]],
    "I": [[(40, 0), (42, 100)]],
    "L": [[(10, 0), (10, 100), (70, 100)]],
}


@pytest.fixture(scope="module")
def model():
    return tf.keras.models.load_model(WORD_MODEL_PATH, compile=False)


def write(word, size=1.0, gap=22, pen=10):
    ink, x = np.zeros((260, 1200), np.uint8), 40
    for letter in word:
        for stroke in STROKES[letter]:
            points = np.array([(x + px * size, 60 + py * size) for px, py in stroke], np.int32)
            cv2.polylines(ink, [points], False, 255, pen, cv2.LINE_AA)
        x += int((100 + gap) * size)
    return ink


@pytest.mark.parametrize("word", ["MO", "HAT", "WALK", "HOME", "HELLO", "TEAM", "AI", "MAMMOTH", "LILI"])
def test_reads_words(model, word):
    text, letters = read_word(model, write(word))
    assert text == word
    assert len(letters) == len(word)
    assert [box[0] for _, _, box in letters] == sorted(box[0] for _, _, box in letters)


@pytest.mark.parametrize("letter", list("MOHATKWEL"))
@pytest.mark.parametrize("size", [0.5, 1.5])
def test_reads_a_letter_of_any_size_off_centre(model, letter, size):
    probabilities = read_letter(model, write(letter, size))
    assert CLASSES[probabilities.argmax()] in (letter, letter.lower(), {"O": "0"}.get(letter))
    assert probabilities.sum() == pytest.approx(1)


def test_blank_canvas(model):
    blank = np.zeros((200, 800), np.uint8)
    assert read_word(model, blank) == ("", [])
    assert read_letter(model, blank) is None


def test_letter_fills_the_frame_like_emnist():
    image = frame_letter(write("H", 2.0))
    rows = np.nonzero(image.max(axis=1) > 60)[0]
    assert image.shape == (28, 28)
    assert 23 <= rows[-1] - rows[0] + 1 <= 26


def test_reads_a_photo_of_dark_ink_under_a_shadow(model):
    paper = np.tile(np.linspace(235, 150, 1200), (260, 1))
    photo = np.where(write("HOME") > 0, paper * 0.25, paper).astype(np.uint8)
    assert read_word(model, ink_from_photo(photo))[0] == "HOME"
    assert not ink_from_photo(np.full((200, 300), 230, np.uint8)).any()
