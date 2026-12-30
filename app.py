import cv2
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image, UnidentifiedImageError
from streamlit_drawable_canvas import st_canvas

from src.config import WORD_MODEL_PATH
from src.reader import CLASSES, ink_from_photo, read_letter, read_word

st.set_page_config(page_title="Handwriting Recognition", page_icon=":material/draw:", layout="wide")


@st.cache_resource
def load_model():
    return tf.keras.models.load_model(WORD_MODEL_PATH, compile=False)


def get_ink(key, width, height, pen):
    """Let the visitor draw or upload. Returns a mask of ink, or None while there is none."""
    if st.radio("How do you want to write?", ("Draw", "Upload a photo"), horizontal=True, key=f"{key}_source") == "Draw":
        canvas = st_canvas(
            fill_color="black", stroke_width=pen, stroke_color="white", background_color="black",
            width=width, height=height, drawing_mode="freedraw", key=key, return_image_data=True,
        )
        if canvas.image_data is None:
            return None
        gray = cv2.cvtColor(canvas.image_data.astype(np.uint8), cv2.COLOR_RGBA2GRAY)
        ink = np.where(gray > 60, 255, 0).astype(np.uint8)
    else:
        file = st.file_uploader("Dark writing on light paper, or the other way round", type=["png", "jpg", "jpeg"], key=f"{key}_file")
        if file is None:
            return None
        try:
            photo = Image.open(file).convert("L")
        except (UnidentifiedImageError, OSError):
            st.error("This file is not a picture I can open.")
            return None
        st.image(photo, width=300)
        ink = ink_from_photo(np.array(photo))
    return ink if ink.any() else None


def letter_mode(model):
    st.header("One letter")
    st.write("Draw a letter or a digit. Any size and any place on the canvas will do.")
    left, right = st.columns(2)
    with left:
        ink = get_ink("letter", 280, 280, 18)
    with right:
        probabilities = None if ink is None else read_letter(model, ink)
        if probabilities is None:
            st.info("Your answer appears here.")
            return
        best = np.argsort(probabilities)[::-1][:3]
        st.markdown(f"# {CLASSES[best[0]]}")
        st.write(f"{probabilities[best[0]]:.1%} sure")
        st.write("Next guesses: " + ", ".join(f"{CLASSES[i]} ({probabilities[i]:.1%})" for i in best[1:]))


def word_mode(model):
    st.header("A whole word")
    st.write("Write one word in separate letters, with a small gap between them.")
    ink = get_ink("word", 800, 220, 10)
    text, letters = ("", []) if ink is None else read_word(model, ink)
    if not text:
        st.info("Your word appears here.")
        return
    st.markdown(f"# {text}")
    st.write("Letter by letter: " + ", ".join(f"{c} ({p:.0%})" for c, p, _ in letters))
    with st.expander("See how the word was cut into letters"):
        preview = cv2.cvtColor(ink, cv2.COLOR_GRAY2RGB)
        for _, _, (x, y, w, h) in letters:
            cv2.rectangle(preview, (x, y), (x + w, y + h), (0, 200, 90), 2)
        st.image(preview)


st.title("Handwriting Recognition")
model = load_model()
word_tab, letter_tab = st.tabs(["A whole word", "One letter"])
with word_tab:
    word_mode(model)
with letter_tab:
    letter_mode(model)
