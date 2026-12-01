import os
from mimetypes import guess_type
from pathlib import Path

import httpx
import pytest

API_URL = "http://127.0.0.1:8000"


@pytest.fixture(scope="module")
def plate_image():
    value = os.environ.get("PHAGESCAN_TEST_PLATE")
    if not value:
        pytest.skip("Set PHAGESCAN_TEST_PLATE to a local plate photo to test image processing.")
    path = Path(value).expanduser()
    if not path.is_file():
        pytest.fail(f"PHAGESCAN_TEST_PLATE does not point to a file: {path}")
    return path


@pytest.fixture(scope="module")
def client():
    with httpx.Client(base_url=API_URL) as client:
        yield client


def test_root(client):
    response = client.get("/")
    assert response.status_code == 200
    assert response.json() == {"message": "Welcome to the Well Classification API!"}


@pytest.mark.parametrize("model_type", ["binary", "rule", "multiclass"])
def test_process_image(client, model_type, plate_image):
    content_type = guess_type(plate_image.name)[0] or "application/octet-stream"
    with plate_image.open("rb") as file:
        files = {"file": (plate_image.name, file, content_type)}
        response = client.post(
            "/process/",
            files=files,
            data={"model_type": model_type},
            timeout=120,
        )

    assert response.status_code == 200, response.text
    payload = response.json()
    assert "results" in payload
    assert len(payload["results"]) > 0


if __name__ == "__main__":
    pytest.main()
