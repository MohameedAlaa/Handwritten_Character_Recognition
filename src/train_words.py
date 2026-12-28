"""
Teach CharNet to say "this is not a letter".

Reading a word means trying many cuts, and most of them are half a letter or two letters stuck
together. The character model has only ever seen whole letters, so it names those with confidence.
Here it gets a 48th class for them, made from words built out of EMNIST training letters.

Run: python -m src.train_words   (needs the EMNIST files in data/raw/EMNIST)
"""
import multiprocessing
import os

import cv2
import numpy as np

from src.config import BEST_MODEL_PATH, NUM_CLASSES, WORD_MODEL_PATH
from src.data_loader import load_emnist_data
from src.reader import CLASSES, candidates, frame_letter

NOT_A_LETTER = NUM_CLASSES
SHORT = "acemnorsuvwxz"
TAILS = "gjpqy"


def build_word(rng, letters, by_class):
    """Draw a random word. Returns its ink, a map of letter numbers, and the class of each."""
    kind = rng.choice(["upper", "lower", "digits"], p=[0.45, 0.4, 0.15])
    symbols = {"upper": "ABCDEFGHIJKLMNOPQRSTUVWXYZ", "lower": "abcdefghijklmnopqrstuvwxyz", "digits": "0123456789"}[kind]
    height = int(rng.integers(50, 130))
    gap = rng.choice([rng.uniform(0.1, 0.5), rng.uniform(-0.05, 0.12)])
    owner, x, truth = np.zeros((230, 1500), np.uint8), 20, []
    for symbol in rng.choice(list(symbols), rng.integers(1, 8)):
        label = CLASSES.index(symbol) if symbol in CLASSES else CLASSES.index(symbol.upper())
        image = letters[rng.choice(by_class[label])]
        ys, xs = np.nonzero(image > 60)
        image = image[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
        h = int(height * (0.68 if symbol in SHORT and kind == "lower" else 1) * rng.uniform(0.85, 1.1))
        w = int(np.clip(image.shape[1] * h / image.shape[0], 6, height * 1.5))
        image = np.where(cv2.resize(image, (w, h), interpolation=cv2.INTER_CUBIC) > rng.integers(60, 170), 255, 0).astype(np.uint8)
        y = int(165 - h + rng.integers(-6, 7) + (height * 0.3 if symbol in TAILS and kind == "lower" else 0))
        y = int(np.clip(y, 0, 230 - h))
        x = max(0, x)
        truth.append(label)
        owner[y:y + h, x:x + w][image > 0] = len(truth)
        x += w + int(height * (gap + rng.uniform(-0.05, 0.05)))
    owner = owner[:, :x + height * 2]
    return np.where(owner > 0, 255, 0).astype(np.uint8), owner, truth


def word_samples(args):
    """Every cut the reader would try on some random words, labelled by what it really holds."""
    seed, count, letters, by_class = args
    cv2.setNumThreads(1)
    rng = np.random.default_rng(seed)
    images, labels = [], []
    for _ in range(count):
        ink, owner, truth = build_word(rng, letters, by_class)
        sizes = np.bincount(owner.ravel(), minlength=len(truth) + 1)[1:]
        for image, mask, (x, _, w, _) in candidates(ink)[2]:
            shared = np.bincount(owner[:, x:x + w][mask > 0], minlength=len(truth) + 1)[1:]
            overlaps = shared / np.maximum(1, np.count_nonzero(mask) + sizes - shared)
            overlap = overlaps.max()
            if overlap > 0.85:
                images.append(image)
                labels.append(truth[overlaps.argmax()])
            elif overlap < 0.72:
                images.append(image)
                labels.append(NOT_A_LETTER)
    return np.array(images, np.uint8), np.array(labels)


def jitter(images, rng):
    """Small turns, slants and stretches, framed again exactly as the reader frames ink."""
    out = np.empty_like(images)
    for i, image in enumerate(images):
        turn, slant, stretch = rng.normal(0, 0.09), rng.normal(0, 0.12), rng.uniform(0.85, 1.15)
        m = np.array([[stretch * np.cos(turn), slant - np.sin(turn)], [np.sin(turn), np.cos(turn)]])
        shift = 28 - m @ [14, 14]
        big = cv2.warpAffine(image, np.column_stack([m, shift]), (56, 56), flags=cv2.INTER_LINEAR)
        out[i] = frame_letter(np.where(big > 25, big, 0).astype(np.uint8))
    return out


def main(epochs=5, words_per_epoch=5000, workers=4):
    import tensorflow as tf

    tf.config.threading.set_intra_op_parallelism_threads(8)
    (letters, labels), _ = load_emnist_data("balanced")
    letters = np.ascontiguousarray(letters.transpose(0, 2, 1))
    order = np.random.default_rng(0).permutation(len(labels))
    train, held = order[6000:], order[:6000]
    by_class = [train[labels[train] == c] for c in range(NUM_CLASSES)]

    old = tf.keras.models.load_model(BEST_MODEL_PATH, compile=False)
    output = tf.keras.layers.Dense(NUM_CLASSES + 1, activation="softmax", name="letter_or_not")(old.layers[-2].output)
    model = tf.keras.Model(old.input, output)
    kernel, bias = old.layers[-1].get_weights()
    model.layers[-1].set_weights([np.column_stack([kernel, np.zeros(len(kernel))]), np.append(bias, 0.0)])

    steps = None
    best = np.inf
    with multiprocessing.Pool(workers) as pool:
        def fresh(seed, count):
            parts = pool.map(word_samples, [(seed * 100 + i, count // workers, letters, by_class) for i in range(workers)])
            return np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])

        check_x, check_y = fresh(999, 600)
        for epoch in range(epochs):
            rng = np.random.default_rng(epoch)
            word_x, word_y = fresh(epoch + 1, words_per_epoch)
            junk = np.nonzero(word_y == NOT_A_LETTER)[0]
            keep = np.concatenate([np.nonzero(word_y != NOT_A_LETTER)[0], rng.permutation(junk)[:35000]])
            plain, turned = np.split(rng.permutation(train)[:80000], [50000])
            x = np.concatenate([letters[plain], jitter(letters[turned], rng), word_x[keep]])
            y = np.concatenate([labels[plain], labels[turned], word_y[keep]])
            mix = rng.permutation(len(y))
            if steps is None:
                steps = epochs * (len(y) // 256)
                rate = tf.keras.optimizers.schedules.CosineDecay(1e-3, steps, alpha=0.02)
                model.compile(tf.keras.optimizers.Adam(rate), "sparse_categorical_crossentropy", metrics=["accuracy"])
            model.fit(x[mix][..., None].astype("float32") / 255.0, y[mix], batch_size=256, epochs=1, verbose=2)

            probabilities = model.predict(letters[held][..., None] / 255.0, batch_size=512, verbose=0)[:, :NUM_CLASSES]
            alone = (probabilities.argmax(1) == labels[held]).mean()
            loss, cuts = model.evaluate(check_x[..., None] / 255.0, check_y, batch_size=512, verbose=0)
            print(f"epoch {epoch + 1}: held-out letters {alone:.4f}, cuts of words {cuts:.4f} (loss {loss:.4f}), {len(y)} samples", flush=True)
            score = loss + (1 - alone)
            if score < best:
                best = score
                model.save(WORD_MODEL_PATH)


if __name__ == "__main__":
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    main()
