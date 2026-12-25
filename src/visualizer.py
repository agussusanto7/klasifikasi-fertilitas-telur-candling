"""Gambar untuk laporan dan tab Performa aplikasi, semuanya dengan gaya yang sama."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import ConfusionMatrixDisplay

from .config import CLASSES, ENSEMBLE, LABEL_ID
from .gradcam import GradCAM


def _label(class_index):
    return LABEL_ID[CLASSES[int(class_index)]]


class Visualizer:
    """Simpan tiap gambar ke folder figures lalu tampilkan di notebook."""

    TEXT, TEXT_MUTED, GRID = "#191919", "#666666", "#e6e6e6"
    # Dua warna pertama palet kategorikal yang sudah diuji aman untuk buta warna.
    SERIES = {"latih": "#257de0", "validasi": "#f47230"}

    def __init__(self, out_dir):
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        plt.rcParams.update({
            "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
            "grid.color": self.GRID, "grid.linewidth": 0.8, "axes.edgecolor": "#999999",
            "text.color": self.TEXT, "axes.labelcolor": self.TEXT_MUTED, "axes.titlecolor": self.TEXT,
            "xtick.color": self.TEXT_MUTED, "ytick.color": self.TEXT_MUTED, "lines.linewidth": 2,
            "axes.formatter.useoffset": False,
        })

    def _save(self, fig, filename, dpi=110):
        fig.tight_layout()
        fig.savefig(self.out_dir / filename, dpi=dpi)
        plt.show()

    def crop_examples(self, X_full, X, y, seed=0):
        """Tiga foto per kelas, versi utuh di samping versi crop."""
        fig, ax = plt.subplots(3, 6, figsize=(14, 7.5))
        rng = np.random.default_rng(seed)
        for r, c in enumerate(CLASSES):
            for k, i in enumerate(rng.choice(np.where(y == r)[0], 3, replace=False)):
                for j, (img, version) in enumerate([(X_full[i], "utuh"), (X[i], "crop")]):
                    a = ax[r, 2 * k + j]
                    a.imshow(img)
                    a.set_title(f"{LABEL_ID[c]}, {version}", fontsize=10)
                    a.axis("off")
        fig.suptitle("Foto sebelum dan sesudah crop: framing tiap kelas jadi seragam")
        self._save(fig, "contoh_setelah_crop.png")

    def confusion_matrix(self, cm, name):
        fig, a = plt.subplots(figsize=(4.8, 4.2))
        ConfusionMatrixDisplay(cm, display_labels=[LABEL_ID[c] for c in CLASSES]).plot(
            ax=a, cmap="Blues", colorbar=False)
        a.grid(False)
        a.set_xlabel("Tebakan model")
        a.set_ylabel("Label asli")
        a.set_title(f"{name}: {np.trace(cm)} dari {cm.sum()} benar")
        self._save(fig, f"cm_{'ensemble' if name == ENSEMBLE else name}.png", dpi=120)

    def training_curves(self, histories, chosen):
        """histories: nama model -> meta dari Trainer.train. chosen: nama model -> kode konfigurasi."""
        names = list(histories)
        fig, ax = plt.subplots(len(names), 2, figsize=(12, 4.2 * len(names)), squeeze=False)
        for r, name in enumerate(names):
            meta = histories[name]
            h = meta["riwayat"]
            ep = np.arange(1, len(h["loss"]) + 1)
            for c, (key, title) in enumerate([("accuracy", "Akurasi"), ("loss", "Loss")]):
                a = ax[r, c]
                for series, k in [("latih", key), ("validasi", "val_" + key)]:
                    a.plot(ep, h[k], color=self.SERIES[series], label=series, marker="o", markersize=4)
                    a.annotate(series, (ep[-1], h[k][-1]), xytext=(6, 0), textcoords="offset points",
                               va="center", fontsize=9, color=self.TEXT)
                a.axvline(meta["fase1"] + 0.5, ls="--", lw=1, color=self.TEXT_MUTED)
                a.text(meta["fase1"] + 0.6, 1.01, "mulai fine-tuning", transform=a.get_xaxis_transform(),
                       va="bottom", fontsize=9, color=self.TEXT_MUTED)
                a.set_title(f"{name} (konfigurasi {chosen[name]}): {title.lower()}", pad=18)
                a.set_xlabel("Epoch")
                a.set_ylabel(title)
                a.set_xlim(0.5, len(ep) + 1.2)
                a.xaxis.set_major_locator(plt.MaxNLocator(integer=True))
        ax[0, 0].legend(frameon=False, loc="lower right")
        self._save(fig, "kurva.png", dpi=120)

    def crop_ablation(self, cam_crop, cam_full, X, X_full, y, test_idx):
        """Satu foto uji per kelas: Grad-CAM model yang dilatih dengan crop di atas, tanpa crop di bawah."""
        fig, ax = plt.subplots(2, 3, figsize=(10, 7.5))
        for c in range(len(CLASSES)):
            i = test_idx[y[test_idx] == c][0]
            for r, (gc, images, version) in enumerate([(cam_crop, X, "dengan crop"), (cam_full, X_full, "tanpa crop")]):
                cam, p = gc.compute(images[i])
                ax[r, c].imshow(GradCAM.overlay(images[i], cam))
                ax[r, c].axis("off")
                ax[r, c].set_title(f"{version}\nasli {_label(c)}, tebakan {_label(p.argmax())}", fontsize=10)
        fig.suptitle("Grad-CAM MobileNetV2: dengan dan tanpa crop telur")
        self._save(fig, "ablasi_crop.png")

    def gradcam_grid(self, cams, X, y, test_idx, prob_test):
        """Satu baris per model: dua tebakan benar per kelas, lalu sampai tiga tebakan salah."""
        fig, ax = plt.subplots(len(cams), 9, figsize=(20, 3.2 * len(cams)), squeeze=False)
        yt = y[test_idx]
        for r, (name, gc) in enumerate(cams.items()):
            pred = prob_test[name].argmax(1)
            correct = [i for c in range(len(CLASSES)) for i in test_idx[(yt == c) & (pred == c)][:2]]
            wrong = list(test_idx[pred != yt][:3])
            for a in ax[r]:
                a.axis("off")
            for a, i in zip(ax[r], correct + wrong):
                cam, p = gc.compute(X[i])
                status = "benar" if p.argmax() == y[i] else "SALAH"
                a.imshow(GradCAM.overlay(X[i], cam))
                a.set_title(f"{name}, {status}\nasli {_label(y[i])}, tebakan {_label(p.argmax())}", fontsize=9)
        self._save(fig, "gradcam.png")

    def misclassified(self, X, y, test_idx, prob, name, limit=12):
        """Foto uji yang salah ditebak. Mengembalikan daftar (indeks dataset, kelas tebakan)."""
        yt = y[test_idx]
        pred = prob.argmax(1)
        wrong = np.where(pred != yt)[0]
        fig, ax = plt.subplots(2, 6, figsize=(16, 6.2))
        for a in ax.flat:
            a.axis("off")
        for a, j in zip(ax.flat, wrong[:limit]):
            i = test_idx[j]
            a.imshow(X[i])
            a.set_title(f"asli {_label(y[i])}\ntebakan {_label(pred[j])} ({prob[j].max():.0%})", fontsize=9)
        if len(wrong) == 0:
            ax[0, 0].text(0, 0.5, "Tidak ada foto uji yang salah ditebak.", fontsize=12)
        fig.suptitle(f"Foto uji yang salah ditebak {name}: {len(wrong)} dari {len(yt)} "
                     f"(maksimal {limit} ditampilkan)")
        self._save(fig, "salah_tebak.png")
        return [(int(test_idx[j]), int(pred[j])) for j in wrong]
