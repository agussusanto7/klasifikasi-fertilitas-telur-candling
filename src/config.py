"""Konstanta proyek dan letak semua folder. Modul lain mengambil nilainya dari sini."""
from dataclasses import dataclass
from pathlib import Path

CLASSES = ["dead", "fertile", "infertile"]
LABEL_ID = {"dead": "Mati", "fertile": "Fertil", "infertile": "Infertil"}
MODEL_NAMES = ["MobileNetV2", "ResNet50"]
ENSEMBLE = "Ensemble"
IMAGE_SIZE = 224
SEED = 42

# Kode konfigurasi tuning: (jumlah lapisan base yang dilepas di fase 2, dropout kepala). A adalah bawaan.
TUNING_CONFIGS = {"A": (30, 0.3), "B": (60, 0.3), "C": (30, 0.5)}

PROJECT_ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Paths:
    """Letak folder proyek. Notebook menulis ke outputs/, aplikasi membaca dari sana."""

    root: Path = PROJECT_ROOT

    @property
    def outputs(self):
        return self.root / "outputs"

    @property
    def models(self):
        return self.outputs / "models"

    @property
    def figures(self):
        return self.outputs / "figures"

    @property
    def metrics(self):
        return self.outputs / "metrics"

    @property
    def samples(self):
        return self.outputs / "samples"

    @property
    def checkpoints(self):
        return self.root / "checkpoints"

    @property
    def dataset(self):
        """ZIP dari Kaggle bila ada, kalau tidak folder hasil ekstraknya."""
        archive = self.root / "dataset" / "archive.zip"
        return archive if archive.exists() else self.root / "dataset"

    @property
    def best_model_info(self):
        return self.models / "terbaik.json"

    def weights(self, model_name):
        return self.models / f"{model_name}.weights.h5"

    def make_output_dirs(self):
        for folder in (self.models, self.figures, self.metrics, self.samples):
            folder.mkdir(parents=True, exist_ok=True)
