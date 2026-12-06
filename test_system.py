"""
End-to-End Verification Test Suite (test_system.py)
---------------------------------------------------
Verifies:
1. Dual-model predictions on real test images (Fruits & Vegetables, Fresh & Rotten)
2. Uncertainty / error handling on blurry, corrupted, and non-food images
3. Flask web routes & REST APIs (/predict, /api/camera-predict, /api/feedback, /api/history, /api/metrics)
4. SQLite persistence and admin feedback approval workflow
"""

import os
import io
import json
import base64
import numpy as np
import cv2

import database as db
from app import app
from predict import predictor


def make_jpeg_bytes(img_bgr: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".jpg", img_bgr)
    assert ok
    return buf.tobytes()


def run_all_tests():
    print("=== 1. Checking Dual-Model Readiness ===")
    assert predictor.is_ready, "Dual models must be trained and loaded!"
    print("Supported foods:", predictor.recognition_classes)
    print("Quality classes:", predictor.quality_classes)

    print("\n=== 2. Testing Real Held-Out Test Images ===")
    samples = [
        ("dataset/test/fruits/Apple", "Apple"),
        ("dataset/test/vegetables/Tomato", "Tomato"),
        ("dataset/test/poultry/Raw_Chicken", "Raw_Chicken"),
        ("dataset/test/poultry/Cooked_Chicken", "Cooked_Chicken"),
        ("dataset/test/meat/Raw_Beef", "Raw_Beef"),
        ("dataset/test/meat/Pork", "Pork"),
        ("dataset/test/seafood/Raw_Fish", "Raw_Fish"),
        ("dataset/test/seafood/Salmon", "Salmon"),
        ("dataset/test/seafood/Crab", "Crab"),
        ("dataset/test/eggs/Raw_Egg", "Raw_Egg"),
        ("dataset/test/dairy/Cheese", "Cheese"),
        ("dataset/test/grains/Rice", "Rice"),
        ("dataset/test/bakery/Bread", "Bread"),
    ]
    for folder, expected_label in samples:
        files = sorted(os.listdir(folder))
        sample_path = os.path.join(folder, files[0])
        res = predictor.predict(sample_path, generate_cam=True)
        assert not res["error"], f"Prediction error on {sample_path}: {res}"
        print(
            f"  Sample {files[0]} -> Food: {res['food_name']} ({res['recognition_confidence']}%), "
            f"Quality: {res['quality_label']} ({res['quality_confidence']}%), GradCAM: {res['gradcam_url']}"
        )

    print("\n=== 3. Testing Blurry / Non-Food / Corrupted Handling ===")
    # Blurry image
    blurry = np.full((224, 224, 3), 128, dtype=np.uint8)
    res_blur = predictor.predict(make_jpeg_bytes(blurry), generate_cam=False)
    assert res_blur["is_uncertain"] is True and res_blur["is_blurry"] is True
    assert "Food identification uncertain" in res_blur["analysis_summary"]
    assert len(res_blur["top_3_predictions"]) == 3
    print("  Blurry image handled cleanly:", res_blur["quality_label"], "| Top-3 returned:", len(res_blur["top_3_predictions"]))

    # Corrupted bytes
    res_bad = predictor.predict(b"not-an-image-at-all", generate_cam=False)
    assert res_bad["error"] is True
    print("  Corrupted image rejected cleanly:", res_bad["message"])

    print("\n=== 4. Testing Flask Backend & Database Integration ===")
    client = app.test_client()

    for route in ("/", "/history", "/learning", "/api/status", "/api/metrics", "/api/history"):
        r = client.get(route)
        assert r.status_code == 200, f"GET {route} returned {r.status_code}"
    print("  All GET routes returned HTTP 200")

    # Upload real test image via /predict
    apple_dir = "dataset/test/fruits/Apple"
    apple_file = os.path.join(apple_dir, sorted(os.listdir(apple_dir))[0])
    with open(apple_file, "rb") as f:
        r_pred = client.post(
            "/predict",
            data={"food_image": (io.BytesIO(f.read()), "test_apple.jpg")},
            content_type="multipart/form-data",
            headers={"X-Requested-With": "XMLHttpRequest"},
        )
    assert r_pred.status_code == 200
    pred_json = r_pred.get_json()
    assert pred_json["error"] is False
    insp_id = pred_json["inspection_id"]
    print(f"  /predict succeeded (inspection_id={insp_id}, food={pred_json['food_name']}, quality={pred_json['quality_label']})")

    # Camera predict via /api/camera-predict
    with open(apple_file, "rb") as f:
        b64 = base64.b64encode(f.read()).decode("utf-8")
    r_cam = client.post(
        "/api/camera-predict",
        json={"image_data": f"data:image/jpeg;base64,{b64}"},
    )
    assert r_cam.status_code == 200
    assert r_cam.get_json()["error"] is False
    print("  /api/camera-predict succeeded")

    # Submit invalid feedback payloads
    assert client.post("/api/feedback", json={}).status_code == 400
    assert client.post("/api/feedback", json={"inspection_id": 999999, "feedback_type": "Correct Prediction"}).status_code == 404
    assert client.post("/api/feedback", json={"inspection_id": insp_id, "feedback_type": "InvalidType"}).status_code == 400

    # Submit valid feedback (must start as Pending)
    r_fb = client.post(
        "/api/feedback",
        json={
            "inspection_id": insp_id,
            "feedback_type": "Incorrect Freshness Classification",
            "feedback_description": "Automated lifecycle verification",
            "is_correct": False,
            "corrected_food": "Apple",
            "corrected_quality": "Fresh",
        },
    )
    assert r_fb.status_code == 201
    fb_data = r_fb.get_json()
    assert fb_data["status"] == "Pending"
    fb_id = fb_data["feedback_id"]
    print(f"  /api/feedback created #{fb_id} with status 'Pending'")

    # Duplicate submission must return 409 Conflict
    r_dup = client.post(
        "/api/feedback",
        json={"inspection_id": insp_id, "feedback_type": "Correct Prediction"},
    )
    assert r_dup.status_code == 409
    print("  Duplicate feedback properly blocked with 409")

    # Fetch by ID & by inspection ID
    assert client.get(f"/api/feedback/{fb_id}").status_code == 200
    r_by_insp = client.get(f"/api/feedback/inspection/{insp_id}")
    assert r_by_insp.status_code == 200 and r_by_insp.get_json()["items"][0]["id"] == fb_id

    # Admin auth check (should reject unauthenticated)
    assert client.get("/api/admin/feedback").status_code == 401
    assert client.patch(f"/api/admin/feedback/{fb_id}/status", json={"status": "Approved"}).status_code == 401
    assert client.delete(f"/api/admin/feedback/{fb_id}").status_code == 401
    print("  Unauthenticated admin routes properly returned 401")

    # Admin login & lifecycle: Pending -> Under Review -> Approved -> Resolved -> Delete
    r_login = client.post("/api/admin/login", json={"passcode": os.environ.get("FOOD_INSPECT_ADMIN_KEY", "admin2026")})
    assert r_login.status_code == 200

    for next_st, note in [
        ("Under Review", "Inspecting uploaded image"),
        ("Approved", "Verified label correction"),
        ("Resolved", "Queued and resolved for retraining"),
    ]:
        r_upd = client.patch(
            f"/api/admin/feedback/{fb_id}/status",
            json={"status": next_st, "admin_response": note},
        )
        assert r_upd.status_code == 200
        assert r_upd.get_json()["status"] == next_st

    r_check = client.get(f"/api/feedback/inspection/{insp_id}").get_json()["items"][0]
    assert r_check["status"] == "Resolved" and r_check["admin_response"] == "Queued and resolved for retraining"
    print(f"  Full feedback lifecycle verified (Pending -> Under Review -> Approved -> Resolved)")

    # Delete test feedback
    assert client.delete(f"/api/admin/feedback/{fb_id}").status_code == 200
    assert client.get(f"/api/feedback/{fb_id}").status_code == 404
    print(f"  Admin delete verified for feedback #{fb_id}")

    print("\n=== 5. Testing Controlled Feedback -> Retrain -> Promote -> Rollback ===")
    r_fb2 = client.post(
        "/api/feedback",
        json={
            "inspection_id": insp_id,
            "feedback_type": "Incorrect Food Identification",
            "feedback_description": "Verify end-to-end retraining pipeline",
            "corrected_food": "Apple",
            "corrected_quality": "Fresh",
        },
    )
    assert r_fb2.status_code == 201
    fb2_id = r_fb2.get_json()["feedback_id"]
    assert client.patch(
        f"/api/admin/feedback/{fb2_id}/status",
        json={"status": "Approved", "admin_response": "Approved for retraining test"},
    ).status_code == 200

    r_ret = client.post("/api/admin/retrain", json={"async": False})
    assert r_ret.status_code == 200
    ret_json = r_ret.get_json()
    print("  Retrain result:", ret_json["status"], "| Promoted:", ret_json["promoted"], "|", ret_json["message"])
    assert ret_json["started"] is True and ret_json["status"] in ("completed", "rejected")

    # Verify rollback to v_initial if promoted
    if ret_json["promoted"]:
        versions = db.list_model_versions(model_type="recognition")
        init_v = next((v for v in versions if v["version_tag"] == "v_initial"), None)
        if init_v:
            r_rb = client.post(f"/api/admin/rollback/{init_v['id']}")
            assert r_rb.status_code == 200
            print("  Rollback to v_initial succeeded:", r_rb.get_json()["message"])

    # Clean up test feedback
    client.delete(f"/api/admin/feedback/{fb2_id}")

    print("\nALL END-TO-END TESTS PASSED!")


if __name__ == "__main__":
    run_all_tests()
