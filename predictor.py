from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np


_CATEGORY_ICONS = {
    "World": "🌍",
    "Sports": "⚽",
    "Business": "📈",
    "Sci/Tech": "💡",
}


class PredictionError(RuntimeError):
    """Raised when the saved classifier cannot be loaded or used."""


@dataclass(frozen=True)
class Prediction:
    category: str
    confidence: float

    @property
    def icon(self) -> str:
        return _CATEGORY_ICONS[self.category]


def _attention_pooling_class(tf) -> type:
    class AttentionPooling(tf.keras.layers.Layer):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self.supports_masking = True
            self.score_layer = tf.keras.layers.Dense(
                1,
                activation="tanh",
                name="score_layer",
            )

        def build(self, input_shape):
            self.score_layer.build(input_shape)
            super().build(input_shape)

        def call(self, inputs, mask=None):
            scores = self.score_layer(inputs)
            if mask is not None:
                expanded_mask = tf.cast(mask[..., tf.newaxis], tf.bool)
                scores = tf.where(
                    expanded_mask,
                    scores,
                    tf.cast(-1e9, scores.dtype),
                )
            weights = tf.nn.softmax(scores, axis=1)
            return tf.reduce_sum(inputs * weights, axis=1)

        def compute_mask(self, inputs, mask=None):
            del inputs, mask
            return None

    AttentionPooling.__name__ = "AttentionPooling"
    return AttentionPooling


class NewsClassifier:
    def __init__(self, model_dir: Path | None = None) -> None:
        self.model_dir = model_dir or Path(__file__).parent / "News_Classification"
        self.preprocessor_path = self.model_dir / "text_preprocessor.keras"
        self.model_path = self.model_dir / "LSTM_plus_Attention.keras"
        self.class_names_path = self.model_dir / "class_names.json"

        try:
            import tensorflow as tf
        except ModuleNotFoundError as error:
            raise PredictionError(
                "TensorFlow is not installed. Run `python -m pip install -r requirements.txt`."
            ) from error

        missing_paths = [
            path
            for path in (
                self.preprocessor_path,
                self.model_path,
                self.class_names_path,
            )
            if not path.is_file()
        ]
        if missing_paths:
            missing = ", ".join(str(path) for path in missing_paths)
            raise PredictionError(f"Required classifier file(s) not found: {missing}")

        self._tf = tf
        self.class_names = self._load_class_names()
        attention_pooling = _attention_pooling_class(tf)

        try:
            self.preprocessor = tf.keras.models.load_model(
                self.preprocessor_path,
                compile=False,
            )
            self.model = tf.keras.models.load_model(
                self.model_path,
                custom_objects={"AttentionPooling": attention_pooling},
                compile=False,
            )
        except (ImportError, OSError, TypeError, ValueError) as error:
            raise PredictionError(
                "Could not load the saved Keras preprocessor or classifier. "
                f"Check that the model files are intact and compatible: {error}"
            ) from error

        self._validate_model_shapes()

    def _load_class_names(self) -> list[str]:
        try:
            class_names = json.loads(
                self.class_names_path.read_text(encoding="utf-8")
            )
        except (OSError, json.JSONDecodeError) as error:
            raise PredictionError(
                f"Could not read the category mapping at {self.class_names_path}: {error}"
            ) from error

        expected = set(_CATEGORY_ICONS)
        if (
            not isinstance(class_names, list)
            or len(class_names) != len(expected)
            or any(not isinstance(name, str) for name in class_names)
            or set(class_names) != expected
        ):
            raise PredictionError(
                "class_names.json must contain World, Sports, Business, and Sci/Tech."
            )
        return class_names

    def _validate_model_shapes(self) -> None:
        preprocessor_shape = tuple(self.preprocessor.output_shape)
        model_input_shape = tuple(self.model.input_shape)
        model_output_shape = tuple(self.model.output_shape)

        if (
            len(preprocessor_shape) != 2
            or preprocessor_shape[-1] != 100
            or len(model_input_shape) != 2
            or model_input_shape[-1] != 100
            or preprocessor_shape[-1] != model_input_shape[-1]
        ):
            raise PredictionError(
                "The saved preprocessor and classifier must both use sequences "
                "of 100 tokens; found "
                f"{preprocessor_shape} and {model_input_shape}."
            )
        if (
            len(model_output_shape) != 2
            or model_output_shape[-1] != len(self.class_names)
        ):
            raise PredictionError(
                "The classifier output size does not match class_names.json: "
                f"{model_output_shape} vs {len(self.class_names)} categories."
            )

    def predict(self, text: str) -> Prediction:
        if not text.strip():
            raise PredictionError("Enter a headline or article before predicting.")

        text_tensor = self._tf.convert_to_tensor([text], dtype=self._tf.string)
        token_ids = self.preprocessor(text_tensor, training=False)
        scores = self.model(token_ids, training=False).numpy()

        if scores.shape != (1, len(self.class_names)):
            raise PredictionError(
                "The classifier returned an unexpected output shape: "
                f"{scores.shape}."
            )
        if not np.isfinite(scores).all():
            raise PredictionError("The classifier returned non-finite confidence scores.")

        probabilities = scores[0]
        class_index = int(np.argmax(probabilities))
        confidence = float(probabilities[class_index])
        if not 0.0 <= confidence <= 1.0:
            raise PredictionError(
                f"The classifier returned an invalid confidence score: {confidence}."
            )
        return Prediction(
            category=self.class_names[class_index],
            confidence=confidence,
        )
