"""HTTP API and static web UI."""

import logging
from pathlib import Path
from typing import Annotated, Literal

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from photo_studio.engine import Engine, EnhanceRequest
from photo_studio.imaging import decode_image, decode_mask, encode_jpeg, encode_png, fit_within
from photo_studio.jobs import Job, Photo, Studio

logger = logging.getLogger(__name__)

WEB_DIR = Path(__file__).parent / "web"
PREVIEW_MAX_SIDE = 2560
PREVIEW_QUALITY = 90


class PhotoInfo(BaseModel):
    id: str
    name: str
    width: int
    height: int
    version: int


class JobInfo(BaseModel):
    id: str
    photo_id: str
    kind: str
    state: str
    seconds: float | None
    error: str | None


class EnhanceBody(BaseModel):
    quality: Literal["fast", "pro"]
    scale: Literal[1, 2, 4]


def photo_info(photo: Photo) -> PhotoInfo:
    latest = photo.versions[-1]
    return PhotoInfo(
        id=photo.id, name=photo.name, width=latest.shape[1], height=latest.shape[0], version=len(photo.versions) - 1
    )


def job_info(job: Job) -> JobInfo:
    seconds = None if job.started is None or job.finished is None else round(job.finished - job.started, 2)
    return JobInfo(
        id=job.id, photo_id=job.photo_id, kind=job.kind, state=job.state.value, seconds=seconds, error=job.error
    )


def create_app(engine: Engine, studio: Studio) -> FastAPI:
    app = FastAPI(title="Photo Studio")

    def find_photo(photo_id: str) -> Photo:
        try:
            return studio.photo(photo_id)
        except KeyError as error:
            raise HTTPException(status_code=404, detail=str(error)) from error

    @app.post("/api/photos")
    async def upload(file: Annotated[UploadFile, File()]) -> PhotoInfo:
        try:
            image = decode_image(await file.read())
        except ValueError as error:
            raise HTTPException(status_code=415, detail=f"{file.filename}: {error}") from error
        return photo_info(studio.add_photo(file.filename or "photo", image))

    @app.get("/api/photos/{photo_id}")
    def get_photo(photo_id: str) -> PhotoInfo:
        return photo_info(find_photo(photo_id))

    @app.delete("/api/photos/{photo_id}")
    def delete_photo(photo_id: str) -> None:
        _ = find_photo(photo_id)
        studio.remove_photo(photo_id)

    @app.get("/api/photos/{photo_id}/versions/{version}/preview.jpg")
    def preview(photo_id: str, version: int) -> Response:
        photo = find_photo(photo_id)
        if not 0 <= version < len(photo.versions):
            raise HTTPException(status_code=404, detail=f"Photo {photo_id} has no version {version}")
        body = encode_jpeg(fit_within(photo.versions[version], PREVIEW_MAX_SIDE), PREVIEW_QUALITY)
        return Response(body, media_type="image/jpeg", headers={"Cache-Control": "public, max-age=31536000, immutable"})

    @app.get("/api/photos/{photo_id}/download")
    def download(photo_id: str) -> Response:
        photo = find_photo(photo_id)
        stem = Path(photo.name).stem
        return Response(
            encode_png(photo.versions[-1]),
            media_type="image/png",
            headers={"Content-Disposition": f'attachment; filename="{stem}_clean.png"'},
        )

    @app.post("/api/photos/{photo_id}/undo")
    def undo(photo_id: str) -> PhotoInfo:
        _ = find_photo(photo_id)
        _ = studio.undo(photo_id)
        return photo_info(find_photo(photo_id))

    @app.post("/api/photos/{photo_id}/enhance")
    def enhance(photo_id: str, body: EnhanceBody) -> JobInfo:
        _ = find_photo(photo_id)
        request = EnhanceRequest(scale=body.scale)
        run = engine.enhance_pro if body.quality == "pro" else engine.enhance_fast
        return job_info(studio.submit(photo_id, f"enhance-{body.quality}", lambda image: run(image, request)))

    @app.post("/api/photos/{photo_id}/erase")
    async def erase(photo_id: str, mask: Annotated[UploadFile, File()]) -> JobInfo:
        _ = find_photo(photo_id)
        try:
            decoded = decode_mask(await mask.read())
        except ValueError as error:
            raise HTTPException(status_code=415, detail=str(error)) from error
        return job_info(studio.submit(photo_id, "erase", lambda image: engine.erase(image, decoded)))

    @app.get("/api/jobs/{job_id}")
    def get_job(job_id: str) -> JobInfo:
        try:
            return job_info(studio.job(job_id))
        except KeyError as error:
            raise HTTPException(status_code=404, detail=str(error)) from error

    if WEB_DIR.exists():
        app.mount("/assets", StaticFiles(directory=WEB_DIR / "assets"), name="assets")

        @app.get("/")
        def index() -> FileResponse:
            return FileResponse(WEB_DIR / "index.html")

    return app
