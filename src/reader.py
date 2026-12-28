"""Read one handwritten letter, or a whole word, from a mask of ink (white on black)."""
import cv2
import numpy as np

CLASSES = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabdefghnqrt"
DIGITS = "0123456789"
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
# Adds the probability of "a" to "A", and so on: case is decided once for the whole word.
_FOLD = {
    symbols: np.array([[float(c.upper() == s) for c in CLASSES] for s in symbols])
    for symbols in (LETTERS, DIGITS)
}
MAX_PIECES = 7  # a letter is made of at most this many neighbouring pieces
BAR = 0.3  # narrower than this, compared with its height, a letter is only a bar
SPACING = 0.15  # least distance between two cuts, as a share of the word height


def frame_letter(ink: np.ndarray):
    """Crop to the ink and place it as EMNIST does: longest side 24 of 28 pixels, centred."""
    points = cv2.findNonZero(ink)
    if points is None:
        return None
    x, y, w, h = cv2.boundingRect(points)
    side = max(w, h)
    size = max(1, round(side * 28 / 24))
    square = np.zeros((size, size), np.uint8)
    top, left = (size - h) // 2, (size - w) // 2
    square[top:top + h, left:left + w] = ink[y:y + h, x:x + w]
    return cv2.resize(square, (28, 28), interpolation=cv2.INTER_AREA if size > 28 else cv2.INTER_LINEAR)


def ink_from_photo(gray: np.ndarray) -> np.ndarray:
    """Separate the ink from the paper of a grayscale photo, whichever of the two is darker."""
    longest = max(gray.shape)
    if longest > 1200:
        gray = cv2.resize(gray, None, fx=1200 / longest, fy=1200 / longest, interpolation=cv2.INTER_AREA)
    border = np.concatenate([gray[0], gray[-1], gray[:, 0], gray[:, -1]])
    if np.median(border) > 127:
        gray = 255 - gray
    if int(gray.max()) - int(gray.min()) < 40:  # blank paper: noise only
        return np.zeros_like(gray)
    # Take away the paper, so a shadow across the photo is not read as ink.
    if min(gray.shape) > 100:
        gray = cv2.subtract(gray, cv2.GaussianBlur(cv2.erode(gray, np.ones((25, 25), np.uint8)), (0, 0), 25))
    return cv2.threshold(cv2.GaussianBlur(gray, (3, 3), 0), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]


def _classify(model, images) -> np.ndarray:
    batch = np.asarray(images, np.float32)[..., None] / 255.0
    return np.asarray(model.predict(batch, verbose=0))


def read_letter(model, ink: np.ndarray):
    """Return the 47 class probabilities, or None when there is no ink."""
    image = frame_letter(ink)
    if image is None:
        return None
    probabilities = _classify(model, [image])[0, :len(CLASSES)]
    return probabilities / probabilities.sum()


def _cut_columns(piece: np.ndarray, height: int):
    """Columns where a wide piece could be two touching letters: the thinnest crossings."""
    ink = (piece > 0).sum(axis=0)
    width, reach = len(ink), max(3, height // 10)
    pen = np.median(ink[ink > 0])
    cuts = []
    for x in range(int(height * 0.18), width - int(height * 0.18)):
        near = ink[max(0, x - reach):x + reach + 1]
        if ink[x] == near.min() and ink[x] <= min(pen * 1.3, height * 0.35):
            if not cuts or x - cuts[-1] >= height * SPACING:
                cuts.append(x)
    return cuts


def _pieces(ink: np.ndarray):
    """Split the ink into pieces, left to right. Each is part of a letter or a whole one."""
    count, labels, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    keep = [i for i in range(1, count) if stats[i, 4] >= max(12, stats[1:, 4].max() * 0.01)]
    if not keep:
        return [], 0
    height = max(stats[i, 3] for i in keep)
    pieces = []
    for i in keep:
        x, y, w, h = stats[i, :4]
        mask = np.where(labels[y:y + h, x:x + w] == i, 255, 0).astype(np.uint8)
        cuts = _cut_columns(mask, height) if w > height * 0.7 else []
        edges = [0, *cuts, w]
        for a, b in zip(edges, edges[1:]):
            pieces.append((x + a, x + b, y, mask[:, a:b]))
    pieces.sort(key=lambda p: p[0] + p[1])
    return pieces, height


def _best_path(count, segments, scores):
    """Cheapest way to cover every piece with letters."""
    best = [(0.0, [])] + [(-np.inf, [])] * count
    for end in range(1, count + 1):
        for (start, stop), score in zip(segments, scores):
            if stop == end and best[start][0] + score > best[end][0]:
                best[end] = (best[start][0] + score, best[start][1] + [(start, stop)])
    return best[count][1]


def _with_twins(chance, probabilities, symbols, bars):
    """An O and a zero are one shape, and so are a plain I, l and 1: count their votes together."""
    zero, one, big_i, big_l, big_o = (probabilities[:, CLASSES.index(c)] for c in "01ILO")
    chance = chance.copy()
    if symbols is DIGITS:
        chance[:, 0] += big_o
        chance[bars, 1] += (big_i + big_l)[bars]
    else:
        chance[:, LETTERS.index("O")] += zero
        i, l = LETTERS.index("I"), LETTERS.index("L")
        winner = np.where(chance[:, i] >= chance[:, l], i, l)
        both = chance[:, i] + chance[:, l] + one
        chance[bars, i] = chance[bars, l] = 0
        chance[np.nonzero(bars)[0], winner[bars]] = both[bars]
    return chance


def candidates(ink: np.ndarray):
    """Every run of neighbouring pieces that could be one letter: (pieces, word height, runs, details)."""
    ink = np.where(ink > 0, 255, 0).astype(np.uint8)
    pieces, height = _pieces(ink)
    runs, details = [], []
    for start in range(len(pieces)):
        for stop in range(start + 1, min(len(pieces), start + MAX_PIECES) + 1):
            run = pieces[start:stop]
            left, right = min(p[0] for p in run), max(p[1] for p in run)
            if stop - start > 1 and right - left > height * 1.7:
                continue
            canvas = np.zeros((ink.shape[0], right - left), np.uint8)
            for a, b, y, mask in run:
                area = canvas[y:y + mask.shape[0], a - left:b - left]
                np.maximum(area, mask, out=area)
            x, y, w, h = cv2.boundingRect(cv2.findNonZero(canvas))
            reach = np.maximum.accumulate([p[1] for p in run])
            gap = max([0] + [run[i + 1][0] - reach[i] for i in range(len(run) - 1)])
            runs.append((frame_letter(canvas), canvas[:, x:x + w], (left + x, y, w, h)))
            details.append((start, stop, gap / height))
    return len(pieces), height, runs, details


def read_word(model, ink: np.ndarray):
    """
    Read a word of separate or lightly touching letters.

    The ink is cut into more pieces than there are letters, the classifier scores every
    run of neighbouring pieces, and the best covering of the word wins.

    Returns (text, letters) where letters is a list of (character, probability, (x, y, w, h)).
    """
    count, height, runs, details = candidates(ink)
    if not runs:
        return "", []
    probabilities = _classify(model, [image for image, _, _ in runs])[:, :len(CLASSES)]
    segments = [(start, stop) for start, stop, _ in details]
    results = []
    bars = np.array([w < BAR * h for _, _, (_, _, w, h) in runs])
    for symbols, fold in _FOLD.items():
        plain = probabilities @ fold.T
        chance = _with_twins(plain, probabilities, symbols, bars)
        scores = [_score(c.max(), d, box, height) for c, d, (_, _, box) in zip(chance, details, runs)]
        picked = [segments.index(p) for p in _best_path(count, segments, scores)]
        # Twins look the same, so they must not help to choose between letters and digits.
        fit = sum(_score(plain[i].max(), details[i], runs[i][2], height) for i in picked)
        results.append((fit, picked, symbols, chance))
    _, picked, symbols, chance = max(results, key=lambda r: r[0])

    text = "".join(symbols[chance[i].argmax()] for i in picked)
    if symbols is LETTERS:
        text = _case(text, probabilities[picked])
        # EMNIST files a plain bar under both I and l. Among capitals it can only be an I.
        text = "".join("I" if c == "L" and bars[i] else c for c, i in zip(text, picked))
    # How sure, given that the word is made of letters (or of digits): an O is no longer half a zero.
    sure = [float(chance[i].max() / chance[i].sum()) for i in picked]
    return text, [(c, p, runs[i][2]) for c, p, i in zip(text, sure, picked)]


def _score(chance, detail, box, height):
    (start, stop, gap), (_, _, w, h) = detail, box
    a, merge, letter, wide_gap, scrap, wide, floor = WEIGHTS
    score = a * np.log(chance + floor) * (1 + merge * (stop - start - 1))
    score -= letter                               # every extra letter must earn its place
    score -= wide_gap * max(0.0, gap - 0.05)      # a letter rarely has a wide gap inside
    score -= scrap * max(0.0, 0.35 - h / height)  # a scrap is rarely a letter
    return score - wide * max(0.0, w / height - 1.1)


WEIGHTS = (1.0, 0.5, 0.1, 40.0, 60.0, 0.5, 0.003)


def _case(text, probabilities):
    """Lower case when the letters whose two shapes differ say so."""
    lower = np.array([c.islower() for c in CLASSES])
    pairs = [CLASSES.index(c.lower()) if c.lower() in CLASSES else None for c in text]
    vote = [p[i] - p[CLASSES.index(c)] for p, i, c in zip(probabilities, pairs, text) if i is not None]
    if not vote or sum(vote) <= 0:
        return text
    first = pairs[0] is not None and vote[0] < 0
    return (text[0] if first else text[0].lower()) + text[1:].lower()
