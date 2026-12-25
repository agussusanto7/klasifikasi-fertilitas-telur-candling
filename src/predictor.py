"""Alur prediksi untuk aplikasi: foto masuk, tebakan dan peta Grad-CAM keluar."""
import json
from dataclasses import dataclass

import numpy as np

from .config import CLASSES, ENSEMBLE, LABEL_ID, MODEL_NAMES, Paths
from .ensemble import SoftVotingEnsemble
from .gradcam import GradCAM
from .model import EggClassifier
from .preprocessing import EggCropper


@dataclass
class Prediction:
    image: np.ndarray   # foto setelah crop, 224x224 RGB
    egg_found: bool
    probs: np.ndarray   # peluang tiga kelas, urutan CLASSES
    cams: dict          # nama model -> peta Grad-CAM

    @property
    def label(self):
        return LABEL_ID[CLASSES[int(self.probs.argmax())]]

    @property
    def confidence(self):
        return float(self.probs.max())


class EggPredictor:
    """Memuat model dari outputs/models dan menjalankan crop, Grad-CAM, dan ensemble untuk satu foto."""

    choices = MODEL_NAMES + [ENSEMBLE]

    def __init__(self, paths=Paths()):
        self.paths = paths
        self.cropper = EggCropper()
        self._cams = {}

    def missing_files(self):
        needed = [self.paths.weights(n) for n in MODEL_NAMES] + [self.paths.best_model_info]
        return [p for p in needed if not p.exists()]

    def info(self):
        """Isi terbaik.json: model bawaan, konfigurasi terpilih, dan penanda mode uji cepat."""
        return json.loads(self.paths.best_model_info.read_text(encoding="utf-8"))

    @staticmethod
    def members(choice):
        return MODEL_NAMES if choice == ENSEMBLE else [choice]

    def load(self, name):
        if name not in self._cams:
            self._cams[name] = GradCAM(EggClassifier.from_weights(name, self.paths.weights(name)))
        return self._cams[name]

    def predict(self, data, choice):
        """Byte foto ke Prediction. None bila berkas bukan gambar."""
        img = self.cropper.decode(data)
        if img is None:
            return None
        img, found = self.cropper.crop(img)
        cams, probs = {}, []
        for name in self.members(choice):
            cam, prob = self.load(name).compute(img)
            cams[name] = cam
            probs.append(prob)
        return Prediction(img, found, SoftVotingEnsemble.combine(probs), cams)
