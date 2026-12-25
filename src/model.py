"""Model klasifikasi: base ImageNet (MobileNetV2 atau ResNet50) ditambah kepala tiga kelas."""
import keras
import numpy as np
import tensorflow as tf

from .config import CLASSES, IMAGE_SIZE

_BASES = {
    "MobileNetV2": (keras.applications.MobileNetV2, keras.applications.mobilenet_v2.preprocess_input),
    "ResNet50": (keras.applications.ResNet50, keras.applications.resnet50.preprocess_input),
}


class EggClassifier:
    """Satu model transfer learning beserta cara memproses, melatih, dan menyimpannya."""

    def __init__(self, name, dropout=0.3, pretrained=True):
        if name not in _BASES:
            raise ValueError(f"Model {name} tidak dikenal. Pilihan: {list(_BASES)}")
        self.name = name
        self.dropout = dropout
        self.keras_model = self._build("imagenet" if pretrained else None)

    @classmethod
    def from_weights(cls, name, path):
        """Bangun arsitektur tanpa unduh bobot ImageNet, lalu isi dengan bobot hasil latihan."""
        clf = cls(name, pretrained=False)
        clf.keras_model.load_weights(path)
        return clf

    def _build(self, weights):
        base_cls, _ = _BASES[self.name]
        base = base_cls(include_top=False, weights=weights, input_shape=(IMAGE_SIZE, IMAGE_SIZE, 3))
        base.trainable = False
        inp = keras.Input((IMAGE_SIZE, IMAGE_SIZE, 3))
        x = base(inp, training=False)
        x = keras.layers.GlobalAveragePooling2D()(x)
        x = keras.layers.Dropout(self.dropout)(x)
        # Logit dipisah dari softmax supaya Grad-CAM bisa memakai skor sebelum softmax.
        x = keras.layers.Dense(len(CLASSES), name="logit")(x)
        out = keras.layers.Activation("softmax")(x)
        return keras.Model(inp, out, name=self.name)

    @property
    def base(self):
        return self.keras_model.layers[1]

    def preprocess(self, x):
        """Skala piksel mengikuti cara bobot ImageNet model ini dilatih."""
        return _BASES[self.name][1](tf.cast(x, tf.float32))

    def predict_proba(self, X, batch_size=32):
        """Peluang tiga kelas untuk banyak foto, per batch supaya RAM tidak penuh."""
        out = [self.keras_model.predict_on_batch(self.preprocess(X[i:i + batch_size]))
               for i in range(0, len(X), batch_size)]
        return np.concatenate(out)

    def compile(self, learning_rate):
        self.keras_model.compile(keras.optimizers.Adam(learning_rate), "sparse_categorical_crossentropy",
                                 metrics=["accuracy"])

    def unfreeze_top(self, n_layers):
        """Lepas n lapisan terakhir base untuk fine-tuning; sisanya tetap beku."""
        self.base.trainable = True
        for layer in self.base.layers[:-n_layers]:
            layer.trainable = False

    def save_weights(self, path):
        """Simpan lewat salinan tanpa data optimizer, supaya berkas bobot tetap kecil."""
        compact = EggClassifier(self.name, self.dropout, pretrained=False)
        compact.keras_model.set_weights(self.keras_model.get_weights())
        compact.keras_model.save_weights(path)

    def count_params(self):
        return self.keras_model.count_params()
