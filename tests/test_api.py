"""End-to-end API smoke test with the real fast models (downloads weights on first run)."""

import time

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from photo_studio.engine import Engine
from photo_studio.jobs import Studio
from photo_studio.server import create_app


@pytest.fixture(scope="module")
def client() -> TestClient:
    engine = Engine()
    engine.warm_up()
    return TestClient(create_app(engine, Studio()))


def synthetic_photo() -> bytes:
    rng = np.random.default_rng(7)
    image = np.full((240, 320, 3), 170, dtype=np.uint8)
    _ = cv2.circle(image, (160, 120), 60, (40, 90, 160), -1)
    noisy = np.clip(image + rng.normal(0, 10, image.shape), 0, 255).astype(np.uint8)
    ok, data = cv2.imencode(".jpg", noisy, [cv2.IMWRITE_JPEG_QUALITY, 50])
    assert ok
    return data.tobytes()


def wait(client: TestClient, job_id: str) -> dict[str, str | float | None]:
    for _ in range(600):
        job: dict[str, str | float | None] = client.get(f"/api/jobs/{job_id}").json()
        if job["state"] in {"done", "failed"}:
            return job
        time.sleep(0.1)
    raise TimeoutError(f"Job {job_id} did not finish")


def test_upload_enhance_erase_undo_download(client: TestClient) -> None:
    photo = client.post("/api/photos", files={"file": ("test.jpg", synthetic_photo(), "image/jpeg")}).json()
    assert (photo["width"], photo["height"]) == (320, 240)

    job = client.post(f"/api/photos/{photo['id']}/enhance", json={"quality": "fast", "scale": 2}).json()
    assert wait(client, job["id"])["state"] == "done"
    assert client.get(f"/api/photos/{photo['id']}").json()["width"] == 640

    mask = np.zeros((480, 640), dtype=np.uint8)
    mask[200:260, 290:350] = 255
    ok, png = cv2.imencode(".png", mask)
    assert ok
    job = client.post(
        f"/api/photos/{photo['id']}/erase", files={"mask": ("mask.png", png.tobytes(), "image/png")}
    ).json()
    assert wait(client, job["id"])["state"] == "done"
    assert client.get(f"/api/photos/{photo['id']}").json()["version"] == 2

    assert client.post(f"/api/photos/{photo['id']}/undo").json()["version"] == 1
    download = client.get(f"/api/photos/{photo['id']}/download")
    assert download.headers["content-type"] == "image/png"
    assert download.content[:8] == b"\x89PNG\r\n\x1a\n"


def test_unknown_photo_is_404(client: TestClient) -> None:
    assert client.get("/api/photos/nope").status_code == 404
