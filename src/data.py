"""Dataset foto candling: memuat, membagi, mengaudit, dan menambah data latih."""
import os
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .config import CLASSES, LABEL_ID, SEED
from .preprocessing import EggCropper

KAGGLE_URL = "https://www.kaggle.com/datasets/hlnkmb/chicken-egg-analysis-dataset"


class CandlingDataset:
    """Foto candling dari ZIP Kaggle atau folder hasil ekstraknya.

    Label diambil dari awalan nama berkas, misalnya fertile.123.jpg. Setelah load(), tiap foto ada
    dalam dua versi: X (dipotong pada telur, untuk model utama) dan X_full (utuh, untuk ablasi).
    """

    def __init__(self, source, cropper=None, per_class=None, seed=SEED):
        self.source = Path(source)
        self.cropper = cropper or EggCropper()
        self.per_class = per_class  # None berarti semua foto; angka berarti sampel per kelas (uji cepat)
        self.seed = seed
        if zipfile.is_zipfile(self.source):
            self._zip = zipfile.ZipFile(self.source)
            self._files = self._zip.namelist()
        else:
            self._zip = None
            self._files = sorted(os.path.relpath(os.path.join(r, f), self.source)
                                 for r, _, fs in os.walk(self.source) for f in fs)

    @staticmethod
    def label_of(name):
        return os.path.basename(name).split(".")[0]

    def read_bytes(self, name):
        if self._zip is not None:
            return self._zip.read(name)
        return (self.source / name).read_bytes()

    @staticmethod
    def dhash(img):
        """Sidik jari 64 bit dari pola terang-gelap. Foto kembar menghasilkan sidik jari yang sama."""
        g = cv2.resize(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY), (9, 8), interpolation=cv2.INTER_AREA)
        return np.packbits(g[:, 1:] > g[:, :-1]).tobytes().hex()

    def load(self):
        names = [n for n in self._files if self.label_of(n) in CLASSES]
        if self.per_class:
            rng = np.random.default_rng(self.seed)
            names = [str(n) for c in CLASSES
                     for n in rng.choice([m for m in names if self.label_of(m) == c], self.per_class, replace=False)]
        X, X_full, y, groups, sizes, found, kept = [], [], [], [], [], [], []
        self.unreadable = 0
        for n in names:
            img = self.cropper.decode(self.read_bytes(n))
            if img is None:
                self.unreadable += 1
                continue
            crop, ok = self.cropper.crop(img)
            X.append(crop)
            X_full.append(self.cropper.letterbox(img))
            found.append(ok)
            groups.append(self.dhash(img))
            sizes.append(img.shape[:2])
            y.append(CLASSES.index(self.label_of(n)))
            kept.append(n)
        self.X, self.X_full = np.stack(X), np.stack(X_full)
        self.y, self.groups, self.names = np.array(y), np.array(groups), np.array(kept)
        self.sizes, self.egg_found = sizes, np.array(found)
        return self

    def summary(self):
        return {
            "Total foto": len(self.y),
            "Per kelas": dict(zip(CLASSES, np.bincount(self.y, minlength=len(CLASSES)).tolist())),
            "Foto yang punya kembaran": len(self.groups) - len(set(self.groups)),
            "Telur tidak terdeteksi (foto dipakai utuh)": int((~self.egg_found).sum()),
            "Berkas tidak terbaca": self.unreadable,
        }

    def split(self, test_folds=7, val_folds=6):
        """Satu dari 7 lipatan jadi data uji, lalu satu dari 6 lipatan sisanya jadi validasi.

        StratifiedGroupKFold menjaga foto kembar (dhash sama) di bagian yang sama, supaya soal ujian
        tidak bocor ke data latihan.
        """
        idx = np.arange(len(self.y))
        rest, self.test_idx = self._fold(idx, test_folds)
        self.train_idx, self.val_idx = self._fold(rest, val_folds)
        assert not set(self.groups[self.train_idx]) & set(self.groups[self.test_idx])
        assert not set(self.groups[self.train_idx]) & set(self.groups[self.val_idx])
        return self

    def _fold(self, idx, n_folds):
        splitter = StratifiedGroupKFold(n_folds, shuffle=True, random_state=self.seed)
        a, b = next(splitter.split(idx, self.y[idx], self.groups[idx]))
        return idx[a], idx[b]

    def audit_size_shortcut(self):
        """Akurasi uji regresi logistik yang hanya melihat lebar, tinggi, dan rasio foto asli.

        Jauh di atas 0,33 (tebakan acak) berarti ukuran foto ikut membocorkan kelas.
        """
        feats = np.array([[w, h, w / h] for h, w in self.sizes])
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
        clf.fit(feats[self.train_idx], self.y[self.train_idx])
        return clf.score(feats[self.test_idx], self.y[self.test_idx])

    def common_sizes(self, top=3):
        df = pd.DataFrame({"kelas": [CLASSES[i] for i in self.y], "ukuran": [f"{w}x{h}" for h, w in self.sizes]})
        return df.groupby("kelas")["ukuran"].agg(lambda s: s.value_counts().head(top).to_dict())

    @staticmethod
    def augment(img, rng):
        """Cermin, putar dan zoom ringan, geser warna lampu, ubah terang-gelap."""
        size = img.shape[0]
        if rng.random() < 0.5:
            img = img[:, ::-1]
        M = cv2.getRotationMatrix2D((size / 2, size / 2), rng.uniform(-30, 30), rng.uniform(0.9, 1.1))
        img = cv2.warpAffine(np.ascontiguousarray(img), M, (size, size))
        hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV).astype(np.int16)
        hsv[..., 0] = (hsv[..., 0] + rng.integers(-8, 9)) % 180
        hsv[..., 2] = np.clip(hsv[..., 2] * rng.uniform(0.75, 1.25), 0, 255)
        return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)

    def augmented_train(self, images, target_total):
        """Data latih ditambah hasil augmentasi sampai total seluruh dataset mencapai target_total.

        images adalah X atau X_full. Seed selalu sama, jadi kedua versi mendapat foto dan transformasi
        yang sama. Validasi dan uji tidak disentuh.
        """
        rng = np.random.default_rng(self.seed)
        per_class = max(target_total - len(self.y), 0) // len(CLASSES)
        extra, extra_y = [], []
        for c in range(len(CLASSES)):
            pool = self.train_idx[self.y[self.train_idx] == c]
            for i in rng.choice(pool, per_class, replace=per_class > len(pool)):
                extra.append(self.augment(images[i], rng))
                extra_y.append(c)
        X, y = images[self.train_idx], self.y[self.train_idx]
        if not extra:
            return X, y
        return np.concatenate([X, np.stack(extra)]), np.concatenate([y, extra_y]).astype(int)

    def export_samples(self, out_dir, per_class=3, seed=7):
        """Salin foto acak dari data uji sebagai contoh aplikasi, dengan atribusi di SUMBER.md."""
        out_dir = Path(out_dir)
        rng = np.random.default_rng(seed)
        rows = []
        for c in range(len(CLASSES)):
            pool = self.test_idx[self.y[self.test_idx] == c]
            for k, i in enumerate(rng.choice(pool, per_class, replace=False), 1):
                target = out_dir / f"{LABEL_ID[CLASSES[c]].lower()}_{k}.jpg"
                target.write_bytes(self.read_bytes(self.names[i]))
                rows.append(f"| {target.name} | {CLASSES[c]} | {os.path.basename(self.names[i])} |")
        (out_dir / "SUMBER.md").write_text(
            "# Sumber foto contoh\n\n"
            f"Foto berasal dari data uji [Chicken Egg Analysis Dataset]({KAGGLE_URL}) di Kaggle, pengunggah "
            "hlnkmb, lisensi tertulis \"Unknown\". Foto ini tidak dipakai untuk melatih model.\n\n"
            "| Berkas | Kelas | Nama asli di dataset |\n|---|---|---|\n" + "\n".join(rows) + "\n",
            encoding="utf-8")
        return rows
