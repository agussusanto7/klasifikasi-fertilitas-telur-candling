"""Pelatihan dua fase dengan checkpoint, supaya run Colab yang putus bisa dilanjutkan."""
import json
from pathlib import Path

import keras
import tensorflow as tf

from .config import SEED
from .model import EggClassifier


class Trainer:
    """Fase 1 melatih kepala baru saja. Fase 2 melepas lapisan terakhir base dengan learning rate kecil.

    Hasil tiap konfigurasi disimpan ke checkpoint_dir. Bila berkasnya sudah ada, model dimuat dari sana
    dan tidak dilatih ulang. Hapus folder itu untuk melatih dari awal.
    """

    def __init__(self, checkpoint_dir, epochs=8, pretrained=True, batch_size=32, patience=3,
                 lr_head=1e-3, lr_finetune=1e-5):
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.epochs = epochs
        self.pretrained = pretrained
        self.batch_size = batch_size
        self.patience = patience
        self.lr_head = lr_head
        self.lr_finetune = lr_finetune

    def checkpoint_weights(self, key):
        return self.checkpoint_dir / f"{key}.weights.h5"

    def _dataset(self, clf, X, y, shuffle):
        d = tf.data.Dataset.from_tensor_slices((X, y))
        if shuffle:
            d = d.shuffle(len(X), seed=SEED)
        # Prapemrosesan per batch, jadi tidak ada salinan float32 seluruh data di RAM.
        return d.batch(self.batch_size).map(lambda a, b: (clf.preprocess(a), b)).prefetch(tf.data.AUTOTUNE)

    def _early_stopping(self):
        return [keras.callbacks.EarlyStopping(monitor="val_loss", patience=self.patience, restore_best_weights=True)]

    def train(self, key, name, unfreeze, dropout, X_train, y_train, X_val, y_val):
        """Mengembalikan (EggClassifier, meta).

        meta berisi riwayat loss dan akurasi per epoch, jumlah epoch fase 1 (untuk penanda di kurva),
        dan akurasi validasi akhir.
        """
        weights, meta_file = self.checkpoint_weights(key), self.checkpoint_dir / f"{key}.json"
        if meta_file.exists():
            print(key, "dimuat dari checkpoint")
            clf = EggClassifier(name, dropout, pretrained=False)
            clf.keras_model.load_weights(weights)
            return clf, json.loads(meta_file.read_text())

        clf = EggClassifier(name, dropout, pretrained=self.pretrained)
        train = self._dataset(clf, X_train, y_train, shuffle=True)
        val = self._dataset(clf, X_val, y_val, shuffle=False)

        clf.compile(self.lr_head)
        h1 = clf.keras_model.fit(train, validation_data=val, epochs=self.epochs,
                                 callbacks=self._early_stopping(), verbose=2)
        clf.unfreeze_top(unfreeze)
        clf.compile(self.lr_finetune)
        h2 = clf.keras_model.fit(train, validation_data=val, epochs=self.epochs,
                                 callbacks=self._early_stopping(), verbose=2)

        meta = {"riwayat": {k: [float(v) for v in h1.history[k] + h2.history[k]] for k in h1.history},
                "fase1": len(h1.history["loss"]),
                "val_acc": float(clf.keras_model.evaluate(val, verbose=0)[1])}
        clf.save_weights(weights)
        meta_file.write_text(json.dumps(meta))
        return clf, meta
