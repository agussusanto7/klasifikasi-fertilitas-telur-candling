"""Grad-CAM: peta bagian foto yang paling memengaruhi tebakan model."""
import cv2
import numpy as np
import tensorflow as tf


class GradCAM:
    """Hitung peta Grad-CAM dari peta fitur terakhir base sebuah EggClassifier."""

    def __init__(self, classifier):
        self.classifier = classifier

    def compute(self, img):
        """Mengembalikan (peta 0 sampai 1 seukuran foto, peluang tiga kelas).

        Skornya logit kelas tebakan, bukan peluang softmax: saat model sangat yakin, gradien softmax
        mendekati nol dan petanya jadi kosong.
        """
        model = self.classifier.keras_model
        x = self.classifier.preprocess(img[None])
        with tf.GradientTape() as tape:
            feat = self.classifier.base(x, training=False)
            tape.watch(feat)
            logit = feat
            for layer in model.layers[2:-1]:
                logit = layer(logit, training=False)
            score = logit[0, tf.argmax(logit[0])]
        grad = tape.gradient(score, feat)
        weights = tf.reduce_mean(grad, axis=(1, 2), keepdims=True)
        cam = tf.nn.relu(tf.reduce_sum(feat * weights, axis=-1))[0].numpy()
        cam = cv2.resize(cam / (cam.max() + 1e-8), img.shape[1::-1])
        return cam, tf.nn.softmax(logit[0]).numpy()

    @staticmethod
    def overlay(img, cam, alpha=0.4):
        """Tempel peta berwarna (biru = kecil, merah = besar) di atas foto dengan porsi alpha."""
        heat = cv2.cvtColor(cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
        return cv2.addWeighted(img, 1 - alpha, heat, alpha, 0)
