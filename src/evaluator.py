"""Metrik evaluasi pada data uji dan pengukuran waktu inferensi di CPU."""
import time

import pandas as pd
import tensorflow as tf
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix, f1_score,
                             precision_score, recall_score)

from .config import CLASSES


class Evaluator:
    """Kumpulkan metrik tiap model dan ensemble ke satu tabel, yang disimpan sebagai hasil.csv."""

    def __init__(self, y_test, y_val):
        self.y_test = y_test
        self.y_val = y_val
        self.rows = []
        self.reports = []

    def add(self, name, prob_test, prob_val, params, size_mb, cpu_ms):
        """Catat satu baris metrik. Mengembalikan confusion matrix data uji."""
        pred = prob_test.argmax(1)
        labels = list(range(len(CLASSES)))
        self.rows.append({
            "Model": name,
            "Accuracy": accuracy_score(self.y_test, pred),
            "F1 (macro)": f1_score(self.y_test, pred, average="macro"),
            "Precision (macro)": precision_score(self.y_test, pred, average="macro", zero_division=0),
            "Recall (macro)": recall_score(self.y_test, pred, average="macro", zero_division=0),
            "Val accuracy": accuracy_score(self.y_val, prob_val.argmax(1)),
            "Parameter": params,
            "Ukuran bobot (MB)": size_mb,
            "Waktu CPU per foto (ms)": cpu_ms,
        })
        self.reports.append(f"{name}\n" + classification_report(self.y_test, pred, labels=labels,
                                                                target_names=CLASSES, digits=4, zero_division=0))
        return confusion_matrix(self.y_test, pred, labels=labels)

    def table(self):
        return pd.DataFrame(self.rows)

    def best_model(self):
        """Dipilih dari akurasi validasi, bukan data uji. Kalau seri, yang bobotnya lebih kecil."""
        ranked = self.table().sort_values(["Val accuracy", "Ukuran bobot (MB)"], ascending=[False, True])
        return ranked.iloc[0]["Model"]

    def report_text(self, notes=()):
        """Laporan per kelas semua model, ditambah catatan audit di bagian bawah."""
        return "\n\n".join(self.reports) + "".join(f"\n{note}" for note in notes) + "\n"

    @staticmethod
    def cpu_time_ms(classifiers, images, n=20):
        """Rata-rata milidetik per foto di CPU. Beberapa model sekaligus berarti waktu ensemble.

        Model perlu dibangun di dalam tf.device("/CPU:0") agar bobotnya memang berada di CPU.
        """
        sample = images[:n]
        with tf.device("/CPU:0"):
            for clf in classifiers:
                clf.predict_proba(sample[:1])  # pemanasan, supaya waktu kompilasi tidak ikut terhitung
            start = time.perf_counter()
            for i in range(len(sample)):
                for clf in classifiers:
                    clf.predict_proba(sample[i:i + 1])
        return (time.perf_counter() - start) / len(sample) * 1000
