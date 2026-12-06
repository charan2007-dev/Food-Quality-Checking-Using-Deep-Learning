"""
AI-Powered Universal Food Quality Inspection System
Flask Backend Server (app.py)
---------------------------------------------------
Provides web UI routes and REST APIs for:
- Image upload & live camera inspection (/predict, /api/camera-predict)
- Inspection history (/history, /api/history)
- User feedback & corrections (/api/feedback)
- Admin-authenticated feedback approval, controlled background retraining,
  model versioning, and rollback (/learning, /api/admin/*)
- Model status & evaluation metrics (/api/status, /api/metrics)
"""

import os
import re
import json
import uuid
import base64
import threading
from functools import wraps
from flask import (
    Flask,
    jsonify,
    render_template,
    request,
    send_from_directory,
    session,
    url_for,
)
from werkzeug.utils import secure_filename

import database as db
import learning_manager as lm
from food_catalog import (
    EXPANSION_DATASET_SOURCES,
    FOOD_TO_CATEGORY,
    MANDATORY_SAFETY_DISCLAIMER,
    get_food_category,
)
from predict import (
    QUALITY_CONFIDENCE_THRESHOLD,
    RECOGNITION_CONFIDENCE_THRESHOLD,
    predictor,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_FOLDER = os.path.join(BASE_DIR, "static", "uploads")
MODELS_DIR = os.path.join(BASE_DIR, "models")
ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png", "webp"}
MAX_CONTENT_LENGTH = 16 * 1024 * 1024  # 16 MB

ADMIN_PASSCODE = os.environ.get("FOOD_INSPECT_ADMIN_KEY", "admin2026")

app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = MAX_CONTENT_LENGTH
app.config["SECRET_KEY"] = os.environ.get("FLASK_SECRET_KEY", "universal-food-quality-secret-2026")

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
db.init_db()
lm.ensure_initial_versions_recorded()


def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def is_admin_authenticated() -> bool:
    if session.get("is_admin"):
        return True
    token = request.headers.get("X-Admin-Token", "")
    return bool(token and token == ADMIN_PASSCODE)


def admin_required(fn):
    @wraps(fn)
    def wrapper(*args, **kwargs):
        if not is_admin_authenticated():
            return jsonify({"error": True, "message": "Admin authentication required."}), 401
        return fn(*args, **kwargs)
    return wrapper


def _save_and_predict(saved_path: str, image_url: str, orig_name: str, source_type: str):
    result = predictor.predict(saved_path, generate_cam=True)
    result["image_url"] = image_url
    result["original_filename"] = orig_name
    result["source_type"] = source_type

    if not result.get("error"):
        insp_id = db.insert_inspection(
            {
                "user_id": session.get("user_id", "guest"),
                "image_filename": os.path.basename(saved_path),
                "image_path": saved_path,
                "image_url": image_url,
                "gradcam_url": result.get("gradcam_url"),
                "food_name": result["food_name"],
                "food_category": result["food_category"],
                "recognition_confidence": result["recognition_confidence"],
                "quality_class": result["quality_class"],
                "quality_label": result["quality_label"],
                "quality_confidence": result["quality_confidence"],
                "quality_score": result.get("quality_score", 0.0),
                "freshness_level": result.get("freshness_level", "Unknown"),
                "is_uncertain": result["is_uncertain"],
                "is_supported": result["is_supported"],
                "defect_observations": result.get("defect_observations", []),
                "recommendations": result.get("recommendations", []),
                "source_type": source_type,
                "created_at": result.get("inspected_at"),
            }
        )
        result["inspection_id"] = insp_id
    return result


# ---------------------------------------------------------------------------
# Page Routes
# ---------------------------------------------------------------------------

@app.route("/", methods=["GET"])
def index():
    return render_template(
        "index.html",
        model_loaded=predictor.is_ready,
        supported_foods=predictor.recognition_classes,
        quality_classes=predictor.quality_classes,
        food_to_category=FOOD_TO_CATEGORY,
        disclaimer=MANDATORY_SAFETY_DISCLAIMER,
    )


@app.route("/history", methods=["GET"])
def history_page():
    inspections = db.list_inspections(limit=100)
    return render_template(
        "history.html",
        inspections=inspections,
        supported_foods=predictor.recognition_classes,
        quality_classes=predictor.quality_classes,
    )


@app.route("/learning", methods=["GET"])
def learning_page():
    return render_template(
        "learning.html",
        is_admin=is_admin_authenticated(),
        supported_foods=predictor.recognition_classes,
        quality_classes=predictor.quality_classes,
        expansion_sources=EXPANSION_DATASET_SOURCES,
    )


# ---------------------------------------------------------------------------
# Prediction APIs
# ---------------------------------------------------------------------------

@app.route("/predict", methods=["POST"])
def predict_route():
    if "food_image" not in request.files:
        msg = "No file part in the upload request."
        if request.headers.get("X-Requested-With") == "XMLHttpRequest":
            return jsonify({"error": True, "message": msg}), 400
        return render_template("index.html", error=msg, model_loaded=predictor.is_ready)

    file = request.files["food_image"]
    if not file or file.filename == "":
        msg = "No image selected. Please select a valid food image file."
        if request.headers.get("X-Requested-With") == "XMLHttpRequest":
            return jsonify({"error": True, "message": msg}), 400
        return render_template("index.html", error=msg, model_loaded=predictor.is_ready)

    if not allowed_file(file.filename):
        msg = "Unsupported file format. Please upload JPG, JPEG, PNG, or WEBP images."
        if request.headers.get("X-Requested-With") == "XMLHttpRequest":
            return jsonify({"error": True, "message": msg}), 400
        return render_template("index.html", error=msg, model_loaded=predictor.is_ready)

    try:
        sec_name = secure_filename(file.filename) or "upload.jpg"
        unique_name = f"{uuid.uuid4().hex}_{sec_name}"
        saved_path = os.path.join(app.config["UPLOAD_FOLDER"], unique_name)
        file.save(saved_path)

        image_url = url_for("static", filename=f"uploads/{unique_name}")
        result = _save_and_predict(saved_path, image_url, file.filename, source_type="upload")

        if request.headers.get("X-Requested-With") == "XMLHttpRequest" or request.is_json:
            return jsonify(result)
        return render_template("result.html", result=result)
    except Exception as e:
        msg = f"Failed to process image: {str(e)}"
        if request.headers.get("X-Requested-With") == "XMLHttpRequest":
            return jsonify({"error": True, "message": msg}), 500
        return render_template("index.html", error=msg, model_loaded=predictor.is_ready)


@app.route("/api/camera-predict", methods=["POST"])
def camera_predict_route():
    try:
        if "food_image" in request.files:
            file = request.files["food_image"]
            unique_name = f"cam_{uuid.uuid4().hex}.jpg"
            saved_path = os.path.join(app.config["UPLOAD_FOLDER"], unique_name)
            file.save(saved_path)
        else:
            payload = request.get_json(silent=True) or {}
            data_url = payload.get("image_data", "")
            m = re.match(r"^data:image/(png|jpeg|jpg|webp);base64,(.+)$", data_url, re.DOTALL)
            if not m:
                return jsonify({"error": True, "message": "Invalid camera image payload."}), 400
            ext = "jpg" if m.group(1) in ("jpeg", "jpg") else m.group(1)
            raw_bytes = base64.b64decode(m.group(2))
            if len(raw_bytes) > MAX_CONTENT_LENGTH:
                return jsonify({"error": True, "message": "Camera image exceeds 16MB limit."}), 413
            unique_name = f"cam_{uuid.uuid4().hex}.{ext}"
            saved_path = os.path.join(app.config["UPLOAD_FOLDER"], unique_name)
            with open(saved_path, "wb") as f:
                f.write(raw_bytes)

        image_url = url_for("static", filename=f"uploads/{unique_name}")
        result = _save_and_predict(saved_path, image_url, unique_name, source_type="camera")
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": True, "message": f"Camera prediction failed: {str(e)}"}), 500


# ---------------------------------------------------------------------------
# Status, History, Metrics & Feedback APIs
# ---------------------------------------------------------------------------

@app.route("/status", methods=["GET"])
@app.route("/api/status", methods=["GET"])
def status_route():
    return jsonify(
        {
            "model_loaded": predictor.is_ready,
            "recognition_loaded": predictor.recognition_model is not None,
            "quality_loaded": predictor.quality_model is not None,
            "supported_foods": predictor.recognition_classes,
            "quality_classes": predictor.quality_classes,
            "food_to_category": {
                f: get_food_category(f) for f in predictor.recognition_classes
            },
            "recognition_threshold": RECOGNITION_CONFIDENCE_THRESHOLD,
            "quality_threshold": QUALITY_CONFIDENCE_THRESHOLD,
            "stats": db.get_dashboard_stats(),
        }
    )


@app.route("/api/history", methods=["GET"])
def api_history():
    limit = min(int(request.args.get("limit", 50)), 200)
    offset = max(int(request.args.get("offset", 0)), 0)
    return jsonify({"error": False, "items": db.list_inspections(limit=limit, offset=offset)})


@app.route("/api/model-plot/<path:filename>", methods=["GET"])
def model_plot(filename: str):
    if not filename.endswith(".png"):
        return jsonify({"error": True, "message": "Invalid plot file."}), 400
    return send_from_directory(MODELS_DIR, filename)


@app.route("/api/metrics", methods=["GET"])
def api_metrics():
    eval_path = os.path.join(MODELS_DIR, "evaluation_report.json")
    rec_hist_path = os.path.join(MODELS_DIR, "food_recognition_history.json")
    qual_hist_path = os.path.join(MODELS_DIR, "food_quality_history.json")

    eval_data = {}
    rec_hist = {}
    qual_hist = {}
    if os.path.exists(eval_path):
        with open(eval_path, "r", encoding="utf-8") as f:
            eval_data = json.load(f)
    if os.path.exists(rec_hist_path):
        with open(rec_hist_path, "r", encoding="utf-8") as f:
            rec_hist = json.load(f)
    if os.path.exists(qual_hist_path):
        with open(qual_hist_path, "r", encoding="utf-8") as f:
            qual_hist = json.load(f)

    return jsonify(
        {
            "error": False,
            "evaluation": eval_data,
            "recognition_history": rec_hist,
            "quality_history": qual_hist,
            "stats": db.get_dashboard_stats(),
            "versions": db.list_model_versions(),
            "training_runs": db.list_training_runs(),
        }
    )


@app.route("/api/feedback", methods=["POST"])
def submit_feedback():
    payload = request.get_json(silent=True)
    if payload is None:
        payload = request.form.to_dict()
    try:
        raw_insp_id = payload.get("inspection_id")
        if raw_insp_id is None or str(raw_insp_id).strip() == "":
            return jsonify({"error": True, "message": "inspection_id is required."}), 400
        inspection_id = int(raw_insp_id)
        if inspection_id <= 0:
            return jsonify({"error": True, "message": "inspection_id must be a positive integer."}), 400

        insp = db.get_inspection(inspection_id)
        if not insp:
            return jsonify({"error": True, "message": f"Inspection #{inspection_id} not found."}), 404

        feedback_type = (payload.get("feedback_type") or "").strip()
        if not feedback_type:
            is_corr_flag = str(payload.get("is_correct", "false")).lower() in ("1", "true", "yes")
            feedback_type = "Correct Prediction" if is_corr_flag else "Incorrect Food Identification"

        if feedback_type not in db.VALID_FEEDBACK_TYPES:
            return jsonify({
                "error": True,
                "message": f"Invalid feedback_type. Allowed: {list(db.VALID_FEEDBACK_TYPES)}"
            }), 400

        feedback_description = (
            payload.get("feedback_description")
            or payload.get("user_notes")
            or ""
        ).strip()
        if feedback_type != "Correct Prediction" and len(feedback_description) > 1000:
            return jsonify({"error": True, "message": "Feedback description must be under 1000 characters."}), 400

        is_correct = feedback_type == "Correct Prediction"
        corrected_food = (payload.get("corrected_food") or "").strip() or None
        corrected_quality = (payload.get("corrected_quality") or "").strip() or None
        corrected_cat = get_food_category(corrected_food) if corrected_food else None
        user_id = session.get("user_id", "guest")

        fb_id = db.insert_feedback(
            inspection_id=inspection_id,
            feedback_type=feedback_type,
            feedback_description=feedback_description,
            is_correct=is_correct,
            corrected_food=corrected_food,
            corrected_category=corrected_cat,
            corrected_quality=corrected_quality,
            user_id=user_id,
        )
        created = db.get_feedback_by_id(fb_id)
        return jsonify(
            {
                "error": False,
                "feedback_id": fb_id,
                "status": "Pending",
                "item": created,
                "message": "Feedback submitted successfully with status 'Pending' for admin review.",
            }
        ), 201
    except ValueError as ve:
        msg = str(ve)
        code = 409 if "already been submitted" in msg else 400
        return jsonify({"error": True, "message": msg}), code
    except Exception as e:
        return jsonify({"error": True, "message": f"Failed to submit feedback: {str(e)}"}), 500


@app.route("/api/feedback", methods=["GET"])
def api_list_feedback():
    status = request.args.get("status")
    search = request.args.get("q")
    try:
        items = db.list_feedback(status=status, search=search, limit=100)
        return jsonify({"error": False, "items": items})
    except ValueError as ve:
        return jsonify({"error": True, "message": str(ve)}), 400


@app.route("/api/feedback/<int:feedback_id>", methods=["GET"])
def api_get_feedback(feedback_id: int):
    item = db.get_feedback_by_id(feedback_id)
    if not item:
        return jsonify({"error": True, "message": f"Feedback #{feedback_id} not found."}), 404
    return jsonify({"error": False, "item": item})


@app.route("/api/feedback/inspection/<int:inspection_id>", methods=["GET"])
def api_get_feedback_by_inspection(inspection_id: int):
    items = db.get_feedback_by_inspection(inspection_id)
    return jsonify({"error": False, "inspection_id": inspection_id, "items": items})


# ---------------------------------------------------------------------------
# Admin Training, Approval & Rollback APIs
# ---------------------------------------------------------------------------

@app.route("/api/admin/login", methods=["POST"])
def admin_login():
    payload = request.get_json(silent=True) or {}
    passcode = payload.get("passcode", "")
    if passcode == ADMIN_PASSCODE:
        session["is_admin"] = True
        return jsonify({"error": False, "is_admin": True, "message": "Admin authenticated."})
    return jsonify({"error": True, "message": "Invalid admin passcode."}), 401


@app.route("/api/admin/logout", methods=["POST"])
def admin_logout():
    session.pop("is_admin", None)
    return jsonify({"error": False, "is_admin": False})


@app.route("/api/admin/feedback", methods=["GET"])
@admin_required
def admin_list_feedback():
    status = request.args.get("status")
    search = request.args.get("q")
    try:
        items = db.list_feedback(status=status, search=search, limit=200)
        return jsonify({"error": False, "items": items, "stats": db.get_dashboard_stats()})
    except ValueError as ve:
        return jsonify({"error": True, "message": str(ve)}), 400


@app.route("/api/admin/feedback/<int:feedback_id>/status", methods=["POST", "PUT", "PATCH"])
@app.route("/api/admin/feedback/<int:feedback_id>/review", methods=["POST", "PUT", "PATCH"])
@admin_required
def admin_update_feedback_status(feedback_id: int):
    payload = request.get_json(silent=True) or {}
    new_status = (payload.get("status") or payload.get("decision") or "").strip()
    admin_response = payload.get("admin_response")
    if not new_status:
        return jsonify({"error": True, "message": "New status is required."}), 400
    try:
        updated = db.update_feedback_status(
            feedback_id=feedback_id,
            status=new_status,
            admin_response=admin_response,
            reviewer="admin",
        )
        if not updated:
            return jsonify({"error": True, "message": f"Feedback #{feedback_id} not found."}), 404
        return jsonify({
            "error": False,
            "feedback_id": feedback_id,
            "status": updated["status"],
            "item": updated,
            "message": f"Feedback #{feedback_id} updated to '{updated['status']}'.",
        })
    except ValueError as ve:
        return jsonify({"error": True, "message": str(ve)}), 400


@app.route("/api/admin/feedback/<int:feedback_id>", methods=["DELETE"])
@admin_required
def admin_delete_feedback(feedback_id: int):
    deleted = db.delete_feedback(feedback_id)
    if not deleted:
        return jsonify({"error": True, "message": f"Feedback #{feedback_id} not found."}), 404
    return jsonify({"error": False, "feedback_id": feedback_id, "message": f"Feedback #{feedback_id} deleted."})


@app.route("/api/admin/retrain", methods=["POST"])
@admin_required
def admin_retrain():
    payload = request.get_json(silent=True) or {}
    async_mode = bool(payload.get("async", True))
    approved = db.list_feedback(status="Approved", limit=500)
    if not approved:
        return jsonify({"error": True, "message": "No approved feedback samples available for retraining."}), 400

    if async_mode:
        t = threading.Thread(
            target=lm.run_controlled_retraining,
            kwargs={"on_promoted_callback": predictor.reload_models, "min_approved": 1},
            daemon=True,
        )
        t.start()
        return jsonify(
            {
                "error": False,
                "started": True,
                "message": f"Controlled retraining started in background with {len(approved)} approved sample(s).",
            }
        )
    res = lm.run_controlled_retraining(on_promoted_callback=predictor.reload_models, min_approved=1)
    return jsonify({"error": False, **res})


@app.route("/api/admin/rollback/<int:version_id>", methods=["POST"])
@admin_required
def admin_rollback(version_id: int):
    res = lm.rollback_model(version_id, on_rollback_callback=predictor.reload_models)
    code = 200 if res.get("success") else 400
    return jsonify({"error": not res.get("success"), **res}), code


# ---------------------------------------------------------------------------
# Error Handlers
# ---------------------------------------------------------------------------

@app.errorhandler(413)
def file_too_large(e):
    msg = "File size exceeds maximum limit of 16MB."
    if request.headers.get("X-Requested-With") == "XMLHttpRequest":
        return jsonify({"error": True, "message": msg}), 413
    return render_template("index.html", error=msg, model_loaded=predictor.is_ready), 413


@app.errorhandler(404)
def page_not_found(e):
    if request.path.startswith("/api/"):
        return jsonify({"error": True, "message": "API endpoint not found."}), 404
    return render_template("index.html", error="Page not found.", model_loaded=predictor.is_ready), 404


@app.errorhandler(500)
def internal_server_error(e):
    msg = "An internal server error occurred."
    if request.headers.get("X-Requested-With") == "XMLHttpRequest":
        return jsonify({"error": True, "message": msg}), 500
    return render_template("index.html", error=msg, model_loaded=predictor.is_ready), 500


if __name__ == "__main__":
    print("=================================================================")
    print("  AI-Powered Universal Food Quality Inspection System — Running  ")
    print("=================================================================")
    print(" Server active at: http://127.0.0.1:5000")
    print(" Recognition Model:", "LOADED" if predictor.recognition_model else "NOT LOADED")
    print(" Quality Model    :", "LOADED" if predictor.quality_model else "NOT LOADED")
    print("=================================================================")
    app.run(host="0.0.0.0", port=5000, debug=False)
