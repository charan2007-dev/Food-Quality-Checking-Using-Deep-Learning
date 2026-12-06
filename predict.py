"""
Dual-Model Food Identification & Quality Prediction Engine (predict.py)
-----------------------------------------------------------------------
1. Validates image format, readability, dimensions, and blurriness.
2. Preprocesses image identically to training: EXIF-transposed RGB, bilinear
   resize to 224x224, float32 [0..255] passed into MobileNetV2 preprocess_input.
3. Model 1 (Food Identification): predicts food item, category, and recognition
   confidence. Rejects unsupported/non-food/blurry images without guessing.
4. Model 2 (Food Quality Classification): computes:
   - Quality Score (0-100%) from P(Fresh) * 100
   - 5-tier Condition (Excellent, Good, Average, Poor, Rotten)
   - Freshness Level (Very Fresh, Fresh, Moderate, Low, Spoiled)
   - Quality Prediction Confidence = max(P(Fresh), P(Rotten)) * 100 (separate from Quality Score!)
5. Generates Grad-CAM attention heatmap overlay.
"""

import os
import io
import json
import uuid
import threading
from datetime import datetime, timezone

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
import cv2
import numpy as np
from PIL import Image, ImageOps
import tensorflow as tf

from food_catalog import (
    MANDATORY_SAFETY_DISCLAIMER,
    QUALITY_TRAINED_CATEGORIES,
    classify_quality_tier,
    format_display_name,
    format_quality_label,
    get_food_category,
    get_food_quality_criteria,
    get_quality_recommendations,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")
GRADCAM_DIR = os.path.join(BASE_DIR, "static", "gradcam")

TARGET_IMAGE_SIZE = (224, 224)
RECOGNITION_CONFIDENCE_THRESHOLD = 0.30
QUALITY_CONFIDENCE_THRESHOLD = 0.55
BLUR_VARIANCE_THRESHOLD = 15.0

MANDATORY_DISCLAIMER = MANDATORY_SAFETY_DISCLAIMER
CONFIDENCE_THRESHOLD = QUALITY_CONFIDENCE_THRESHOLD


class UniversalFoodPredictor:
    def __init__(self, models_dir: str = MODELS_DIR):
        self.models_dir = models_dir
        self._lock = threading.Lock()
        self.recognition_model = None
        self.quality_model = None
        self.recognition_classes = []
        self.quality_classes = []
        os.makedirs(GRADCAM_DIR, exist_ok=True)
        self.reload_models()

    def reload_models(self):
        with self._lock:
            rec_model_path = os.path.join(self.models_dir, "food_recognition_model.keras")
            rec_cls_path = os.path.join(self.models_dir, "food_recognition_classes.json")
            qual_model_path = os.path.join(self.models_dir, "food_quality_model.keras")
            qual_cls_path = os.path.join(self.models_dir, "food_quality_classes.json")

            if os.path.exists(rec_cls_path):
                with open(rec_cls_path, "r", encoding="utf-8") as f:
                    m = json.load(f)
                self.recognition_classes = [k for k, _ in sorted(m.items(), key=lambda x: int(x[1]))]

            if os.path.exists(qual_cls_path):
                with open(qual_cls_path, "r", encoding="utf-8") as f:
                    m = json.load(f)
                self.quality_classes = [k for k, _ in sorted(m.items(), key=lambda x: int(x[1]))]

            if os.path.exists(rec_model_path):
                self.recognition_model = tf.keras.models.load_model(rec_model_path)
            else:
                self.recognition_model = None

            if os.path.exists(qual_model_path):
                self.quality_model = tf.keras.models.load_model(qual_model_path)
            else:
                self.quality_model = None

    @property
    def is_ready(self) -> bool:
        return self.recognition_model is not None and self.quality_model is not None

    def preprocess_image(self, image_input):
        try:
            if isinstance(image_input, str):
                if not os.path.exists(image_input):
                    raise ValueError(f"Image file does not exist: {image_input}")
                pil_img = Image.open(image_input)
            elif isinstance(image_input, (bytes, bytearray)):
                pil_img = Image.open(io.BytesIO(image_input))
            else:
                raise ValueError("Unsupported image input type.")

            pil_img = ImageOps.exif_transpose(pil_img).convert("RGB")
        except Exception as e:
            raise ValueError(f"Failed to decode image. File may be corrupted or unsupported ({e}).")

        w, h = pil_img.size
        if w < 32 or h < 32:
            raise ValueError("Image resolution is too small (minimum 32x32 pixels).")

        # Bilinear resize matching tf.keras.utils.image_dataset_from_directory
        pil_resized = pil_img.resize(TARGET_IMAGE_SIZE, Image.Resampling.BILINEAR)
        img_rgb = np.array(pil_resized, dtype=np.uint8)
        img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)

        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        blur_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())

        input_tensor = np.expand_dims(img_rgb.astype("float32"), axis=0)
        return input_tensor, img_rgb, img_bgr, blur_var

    def extract_visual_observations(self, img_bgr: np.ndarray, blur_var: float) -> list:
        """Purely descriptive computer vision surface observations."""
        obs = []
        hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
        _, s, v = cv2.split(hsv)
        dark_spot_ratio = float(np.mean((v < 65) & (s > 15))) * 100.0
        brown_ratio = float(np.mean((hsv[:, :, 0] <= 22) & (s > 30) & (v < 110))) * 100.0
        mean_sat = float(np.mean(s))
        texture_std = float(np.std(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)))

        if blur_var < BLUR_VARIANCE_THRESHOLD:
            obs.append(f"Image appears blurry (sharpness {blur_var:.1f} < {BLUR_VARIANCE_THRESHOLD}).")
        if dark_spot_ratio > 8.0:
            obs.append(f"Dark/brownish regions detected across ~{dark_spot_ratio:.1f}% of the image.")
        elif brown_ratio > 10.0:
            obs.append(f"Mild surface browning/discoloration (~{brown_ratio:.1f}% of frame).")
        if mean_sat < 35.0:
            obs.append("Low color vibrancy/saturation observed.")
        if texture_std > 65.0:
            obs.append("High surface texture variation (wrinkling, blemishes, or background detail).")
        if not obs:
            obs.append("Uniform surface coloration and clear sharpness observed.")
        return obs

    def _generate_gradcam(self, input_tensor: np.ndarray, orig_rgb: np.ndarray, class_idx: int) -> str | None:
        try:
            if self.quality_model is None:
                return None
            backbone = next(
                (l for l in self.quality_model.layers if isinstance(l, tf.keras.Model) and "mobilenet" in l.name.lower()),
                None,
            )
            if backbone is None:
                return None
            last_conv_name = next(
                (l.name for l in reversed(backbone.layers) if isinstance(l, tf.keras.layers.Conv2D)),
                None,
            )
            if last_conv_name is None:
                return None

            img_tensor = tf.cast(input_tensor, tf.float32)
            preprocessed = tf.keras.applications.mobilenet_v2.preprocess_input(img_tensor)

            conv_model = tf.keras.Model(
                inputs=backbone.input,
                outputs=[backbone.get_layer(last_conv_name).output, backbone.output],
            )
            backbone_idx = self.quality_model.layers.index(backbone)
            head_layers = self.quality_model.layers[backbone_idx + 1:]

            with tf.GradientTape() as tape:
                conv_outputs, backbone_out = conv_model(preprocessed, training=False)
                tape.watch(conv_outputs)
                x = backbone_out
                for hl in head_layers:
                    x = hl(x, training=False)
                class_channel = x[:, class_idx]

            grads = tape.gradient(class_channel, conv_outputs)
            if grads is None:
                return None
            pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
            heatmap = tf.reduce_sum(conv_outputs[0] * pooled_grads, axis=-1)
            heatmap = tf.maximum(heatmap, 0) / (tf.reduce_max(heatmap) + 1e-8)

            heatmap_resized = cv2.resize(heatmap.numpy(), (orig_rgb.shape[1], orig_rgb.shape[0]))
            heatmap_color = cv2.applyColorMap(np.uint8(255 * heatmap_resized), cv2.COLORMAP_JET)
            orig_bgr = cv2.cvtColor(orig_rgb, cv2.COLOR_RGB2BGR)
            overlay = cv2.addWeighted(orig_bgr, 0.62, heatmap_color, 0.38, 0)

            fname = f"gradcam_{uuid.uuid4().hex[:12]}.jpg"
            cv2.imwrite(os.path.join(GRADCAM_DIR, fname), overlay)
            return f"/static/gradcam/{fname}"
        except Exception as e:
            print(f"[WARNING] Grad-CAM skipped: {e}")
            return None

    def predict(self, image_input, generate_cam: bool = True) -> dict:
        if not self.is_ready:
            return {
                "error": True,
                "message": "Models are not yet trained. Run train_food_recognition.py and train_food_quality.py first.",
                "food_name": "Unavailable",
                "food_category": "Unknown",
                "quality_class": "Unknown",
                "quality_condition": "Unknown",
                "freshness_level": "Unknown",
                "quality_score": 0.0,
                "quality_label": "Unavailable",
                "recognition_confidence": 0.0,
                "quality_confidence": 0.0,
                "is_uncertain": True,
                "is_supported": False,
                "disclaimer": MANDATORY_SAFETY_DISCLAIMER,
            }

        try:
            input_tensor, img_rgb, img_bgr, blur_var = self.preprocess_image(image_input)
            observations = self.extract_visual_observations(img_bgr, blur_var)
            is_blurry = blur_var < BLUR_VARIANCE_THRESHOLD

            with self._lock:
                rec_probs = self.recognition_model.predict(input_tensor, verbose=0)[0]
                qual_probs = self.quality_model.predict(input_tensor, verbose=0)[0]

            rec_idx = int(np.argmax(rec_probs))
            rec_conf = float(rec_probs[rec_idx])
            rec_conf_pct = round(rec_conf * 100.0, 2)
            raw_food_name = self.recognition_classes[rec_idx]

            rec_prob_map = {
                self.recognition_classes[i]: round(float(rec_probs[i]) * 100.0, 2)
                for i in range(len(self.recognition_classes))
            }
            sorted_rec = sorted(rec_prob_map.items(), key=lambda x: x[1], reverse=True)
            top_3_predictions = [
                {
                    "food_name": name,
                    "category": get_food_category(name),
                    "confidence": pct,
                }
                for name, pct in sorted_rec[:3]
            ]

            is_supported = rec_conf >= RECOGNITION_CONFIDENCE_THRESHOLD and not is_blurry

            if not is_supported:
                food_name = "Unknown / Unsupported"
                food_category = "Unknown"
                quality_class = "Unknown"
                quality_condition = "Unknown"
                freshness_level = "Unknown"
                quality_score = 0.0
                quality_label = "Food Identification Uncertain"
                qual_conf_pct = 0.0
                qual_prob_map = {}
                is_uncertain = True
                badge_color = "grey"
                gradcam_url = None
                if is_blurry:
                    analysis_summary = (
                        "Food identification uncertain. Please upload a clearer image. "
                        f"(Image sharpness {blur_var:.1f} is below {BLUR_VARIANCE_THRESHOLD})."
                    )
                else:
                    analysis_summary = (
                        "Food identification uncertain. Please upload a clearer image. "
                        f"(Top confidence {rec_conf_pct:.1f}% is below {RECOGNITION_CONFIDENCE_THRESHOLD*100:.0f}% threshold)."
                    )
                recommendations = get_quality_recommendations(food_name, quality_condition, is_uncertain=True)
            else:
                food_name = raw_food_name
                food_category = get_food_category(food_name)
                display_name = format_display_name(food_name)
                quality_criteria = get_food_quality_criteria(food_name, food_category)

                if food_category not in QUALITY_TRAINED_CATEGORIES:
                    # Do NOT invent a quality percentage for categories without a trained spoilage model
                    quality_score = 0.0
                    quality_condition = "Quality Assessment Unavailable"
                    freshness_level = "Untrained Category (Visual Criteria Only)"
                    quality_class = "Unavailable"
                    quality_label = f"{display_name} (Quality Model Untrained)"
                    qual_conf_pct = 0.0
                    qual_prob_map = {}
                    is_uncertain = False
                    badge_color = "grey"
                    gradcam_url = None
                    analysis_summary = (
                        f"Identified as {display_name} ({food_category}) with {rec_conf_pct:.1f}% confidence. "
                        f"Automated quality percentage is unavailable for {food_category} because no dedicated "
                        "spoilage dataset is trained for this category yet; review the visual criteria below."
                    )
                    recommendations = get_quality_recommendations(
                        food_name, quality_condition, is_uncertain=False, category=food_category
                    )
                else:
                    # Quality Score (0-100%) from P(Fresh) * 100, distinct from Prediction Confidence
                    fresh_idx = self.quality_classes.index("Fresh") if "Fresh" in self.quality_classes else 0
                    p_fresh = float(qual_probs[fresh_idx])
                    quality_score = round(p_fresh * 100.0, 1)

                    qual_idx = int(np.argmax(qual_probs))
                    qual_conf = float(qual_probs[qual_idx])
                    qual_conf_pct = round(qual_conf * 100.0, 2)
                    raw_quality_class = self.quality_classes[qual_idx]

                    qual_prob_map = {
                        self.quality_classes[i]: round(float(qual_probs[i]) * 100.0, 2)
                        for i in range(len(self.quality_classes))
                    }

                    quality_condition, freshness_level, badge_color = classify_quality_tier(quality_score)
                    quality_class = raw_quality_class
                    quality_label = format_quality_label(food_name, quality_condition, food_category)
                    is_uncertain = qual_conf < QUALITY_CONFIDENCE_THRESHOLD

                    analysis_summary = (
                        f"Identified as {display_name} ({food_category}) with {rec_conf_pct:.1f}% confidence. "
                        f"Estimated visual quality score is {quality_score:.1f}% ({quality_condition} — {freshness_level}) "
                        f"with {qual_conf_pct:.1f}% model confidence."
                    )

                    gradcam_url = self._generate_gradcam(input_tensor, img_rgb, qual_idx) if generate_cam else None
                    recommendations = get_quality_recommendations(food_name, quality_condition, is_uncertain=False)

            return {
                "error": False,
                "food_name": food_name,
                "food_category": food_category,
                "recognition_confidence": rec_conf_pct,
                "recognition_probabilities": rec_prob_map,
                "top_3_predictions": top_3_predictions,
                "quality_score": quality_score,
                "quality_condition": quality_condition,
                "freshness_level": freshness_level,
                "quality_class": quality_class,
                "quality_label": quality_label,
                "quality_confidence": qual_conf_pct,
                "quality_probabilities": qual_prob_map,
                "quality_criteria": quality_criteria if is_supported else [],
                "badge_color": badge_color,
                "is_uncertain": is_uncertain,
                "is_supported": is_supported,
                "is_blurry": is_blurry,
                "blur_score": round(blur_var, 2),
                "defect_observations": observations,
                "analysis_summary": analysis_summary,
                "recommendations": recommendations,
                "gradcam_url": gradcam_url,
                "gradcam_note": "Grad-CAM highlights image regions influencing the quality model's attention; it is not proof of invisible spoilage.",
                "inspected_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "supported_foods": list(self.recognition_classes),
                "disclaimer": MANDATORY_SAFETY_DISCLAIMER,
            }
        except Exception as e:
            return {
                "error": True,
                "message": f"Image inspection failed: {str(e)}",
                "food_name": "Error",
                "food_category": "Unknown",
                "quality_score": 0.0,
                "quality_condition": "Unknown",
                "freshness_level": "Unknown",
                "quality_class": "Unknown",
                "quality_label": "Error",
                "recognition_confidence": 0.0,
                "quality_confidence": 0.0,
                "is_uncertain": True,
                "is_supported": False,
                "disclaimer": MANDATORY_SAFETY_DISCLAIMER,
            }


predictor = UniversalFoodPredictor()
