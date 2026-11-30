"""Unit & integration tests for the FastAPI TOS/GOS REST service layer."""

from pathlib import Path

from fastapi.testclient import TestClient

from api.main import app, determine_gate_action
from data.download_data import create_synthetic_container_samples


def test_gate_action_decision_matrix() -> None:
    assert determine_gate_action("Layak Muat", "VALID") == "AUTO_GATE_PASS"
    assert determine_gate_action("Layak Muat", "UNREADABLE") == "EXCEPTION_DESK_REVIEW"
    assert determine_gate_action("Perlu Inspeksi Manual", "VALID") == "EXCEPTION_DESK_REVIEW"
    assert determine_gate_action("Tidak Layak Muat", "VALID") == "BLOCK_FOR_REPAIR"


def test_health_and_validate_bic_endpoints() -> None:
    with TestClient(app) as client:
        r_health = client.get("/health")
        assert r_health.status_code == 200
        body = r_health.json()
        assert body["status"] == "ok"
        assert body["regressor_fitted"] is True

        r_valid = client.post("/api/v1/validate-bic", json={"code": "CSQU3054383"})
        assert r_valid.status_code == 200
        assert r_valid.json()["status"] == "VALID"
        assert r_valid.json()["expected_check_digit"] == 3

        r_invalid = client.post("/api/v1/validate-bic", json={"code": "CSQU3054389"})
        assert r_invalid.status_code == 200
        assert r_invalid.json()["status"] == "INVALID_CHECK_DIGIT"


def test_inspect_endpoint_valid_and_invalid_image(tmp_path: Path) -> None:
    sample_dir = create_synthetic_container_samples(tmp_path / "samples")
    sample_img = sample_dir / "sample_rust_MSCU1234561.jpg"

    with TestClient(app) as client:
        with sample_img.open("rb") as f:
            r_ok = client.post(
                "/api/v1/inspect?conf_threshold=0.25",
                files={"file": (sample_img.name, f, "image/jpeg")},
            )
        assert r_ok.status_code == 200
        data = r_ok.json()
        assert 0.0 <= data["severity_score"] <= 100.0
        assert data["gate_action"] in {
            "AUTO_GATE_PASS",
            "EXCEPTION_DESK_REVIEW",
            "BLOCK_FOR_REPAIR",
        }
        assert "damages" in data

        r_bad = client.post(
            "/api/v1/inspect",
            files={"file": ("corrupt.jpg", b"not-an-image", "image/jpeg")},
        )
        assert r_bad.status_code == 400

        # Verify auto-saved audit history endpoint
        r_hist = client.get("/api/v1/history?limit=10")
        assert r_hist.status_code == 200
        hist = r_hist.json()
        assert hist["summary"]["total"] >= 1
        assert any(rec["source"] == sample_img.name for rec in hist["records"])

