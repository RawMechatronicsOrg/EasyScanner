"""The code beside a printed board that says which board it is, with its sizes as they were measured on the print.

A printer may make a sheet a few per cent smaller than it was drawn, and then every size of every scan is wrong by as much. So the print is
measured once, and a QR code with what came out is stuck on its white border: whoever sees the board can read it. In the code there are
words that a person can read as well: `EASYSCANNER BOARD 8X10 43.8 32.41 5`, that is the squares across and down, the side of a square and
of a marker, mm, and the number of OpenCV's dictionary. `charuco/make_board.py --code` prints them.
"""

import re

import cv2
import numpy as np

SAYS = re.compile(r"EASYSCANNER BOARD (\d{1,2})X(\d{1,2}) (\d{1,3}(?:\.\d{1,3})?) (\d{1,3}(?:\.\d{1,3})?) (\d{1,2})")


def text(squares_x, squares_y, square_mm, marker_mm, dict):  # noqa: A002  (the engine's settings call it so)
    return f"EASYSCANNER BOARD {squares_x}X{squares_y} {square_mm:g} {marker_mm:g} {dict}"


def told(words):
    """The board as the engine's settings have it, or None where the words are not of one."""
    m = SAYS.fullmatch(words.strip())
    if not m:
        return None
    x, y, d = int(m[1]), int(m[2]), int(m[5])
    square, marker = float(m[3]), float(m[4])
    if min(x, y) < 3 or not 5 <= square <= 300 or not 0.3 * square < marker < square or d > cv2.aruco.DICT_APRILTAG_36h11:  # OpenCV takes any number, and gives another dictionary
        return None
    if x * y // 2 > len(cv2.aruco.getPredefinedDictionary(d).bytesList):
        return None
    return {"squares_x": x, "squares_y": y, "square_mm": square, "marker_mm": marker, "dict": d}


def read(picture):
    """The board that a code in the picture tells of; None where there is none, or where two tell of different ones."""
    g = picture if picture.ndim == 2 else cv2.cvtColor(picture, cv2.COLOR_BGR2GRAY)
    try:
        words = cv2.QRCodeDetectorAruco().detectAndDecodeMulti(g)[1]  # the older detector loses the code among the board's own squares
    except cv2.error:  # it fails on some pictures of no code
        return None
    boards = [b for b in map(told, words or ()) if b]
    return boards[0] if boards and all(b == boards[0] for b in boards) else None


def drawn(words):
    """The code, a byte for each of its squares: 0 is black. Without the white about it, of which it wants four squares."""
    p = cv2.QRCodeEncoder.Params()
    p.mode, p.correction_level = cv2.QRCodeEncoder_MODE_ALPHANUMERIC, cv2.QRCodeEncoder_CORRECT_LEVEL_M
    x = cv2.QRCodeEncoder.create(p).encode(words)
    x = x if x.ndim == 2 else x[..., 0]
    y, z = np.nonzero(x < 128)
    return x[y.min():y.max() + 1, z.min():z.max() + 1]
