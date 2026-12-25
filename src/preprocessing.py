"""Membaca foto dan menyeragamkan framing-nya sebelum masuk model."""
import cv2
import numpy as np

from .config import IMAGE_SIZE


class EggCropper:
    """Potong foto pada telur lalu jadikan persegi.

    Perlu karena foto fertil di dataset diambil jauh lebih dekat daripada kelas lain. Tanpa crop,
    model bisa menebak dari jarak foto, bukan dari isi telur.
    """

    def __init__(self, size=IMAGE_SIZE, min_area=0.02):
        self.size = size
        # Area terang terbesar harus menutupi minimal 2% foto agar dianggap telur, bukan pantulan kecil.
        self.min_area = min_area

    @staticmethod
    def decode(data):
        """Byte berkas ke array RGB. None bila berkas bukan gambar yang bisa dibaca."""
        try:
            bgr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        except cv2.error:
            return None
        return None if bgr is None else cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    def letterbox(self, img):
        """Beri bingkai hitam sampai persegi lalu ubah ukurannya, tanpa memotong isi foto."""
        h, w = img.shape[:2]
        s = max(h, w)
        canvas = np.zeros((s, s, 3), np.uint8)
        canvas[(s - h) // 2:(s - h) // 2 + h, (s - w) // 2:(s - w) // 2 + w] = img
        return cv2.resize(canvas, (self.size, self.size), interpolation=cv2.INTER_AREA)

    def crop(self, img):
        """Mengembalikan (gambar persegi, telur_ketemu).

        Telur dicari sebagai area paling terang (ambang Otsu). Bila tidak ada area terang yang cukup
        besar, telur_ketemu False dan foto dipakai utuh.
        """
        bright = img.max(axis=2)
        _, mask = cv2.threshold(bright, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        n, _, stats, _ = cv2.connectedComponentsWithStats(mask)
        found = False
        if n > 1:
            i = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
            x, y, w, h, area = stats[i]
            if area > self.min_area * mask.size:
                img = img[y:y + h, x:x + w]
                found = True
        return self.letterbox(img), found
