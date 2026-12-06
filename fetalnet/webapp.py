"""HTTP entry point for the FetalNet workspace."""

import logging
import os
from pathlib import Path
from urllib.parse import quote

from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.requests import ClientDisconnect, Request
from starlette.responses import FileResponse, JSONResponse, Response
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

from fetalnet.inference import analyze_image
from fetalnet.library import FileLibrary, MAX_UPLOAD

STATIC = Path(__file__).with_name("web")
CHECKPOINT = Path(os.environ.get("FETALNET_CHECKPOINT", "Models/fetalnet.pt"))
logger = logging.getLogger(__name__)


def error(message: str, status: int) -> JSONResponse:
    return JSONResponse({"error": message}, status_code=status)


def home(request: Request):
    return FileResponse(STATIC / "index.html")


def status(request: Request):
    return JSONResponse({"checkpoint_available": CHECKPOINT.is_file()})


def list_files(request: Request):
    return JSONResponse(request.app.state.library.list_files())


async def upload(request: Request):
    if request.headers.get("x-fetalnet-request") != "1":
        return error("Missing request header.", 403)
    raw = bytearray()
    try:
        async for chunk in request.stream():
            if len(raw) + len(chunk) > MAX_UPLOAD:
                return error("Files must be 16 MB or smaller.", 413)
            raw.extend(chunk)
        metadata = await run_in_threadpool(
            request.app.state.library.upload, request.query_params.get("name", ""), bytes(raw)
        )
    except ClientDisconnect:
        return error("Upload interrupted.", 400)
    except ValueError as exc:
        return error(str(exc), 400)
    return JSONResponse(metadata, status_code=201)


def serve_file(request: Request):
    preview = request.path_params["view"] == "preview"
    if not preview and request.path_params["view"] != "download":
        return error("File view not found.", 404)
    found = request.app.state.library.fetch(request.path_params["file_id"], preview=preview)
    if found is None:
        return error("File not found.", 404)
    metadata, contents = found
    headers = {"X-Content-Type-Options": "nosniff", "Cache-Control": "no-store"}
    if not preview:
        headers["Content-Disposition"] = "attachment; filename*=UTF-8''" + quote(metadata["name"], safe="")
    return Response(contents, media_type="image/jpeg" if preview else "application/octet-stream", headers=headers)


def delete(request: Request):
    if request.headers.get("x-fetalnet-request") != "1":
        return error("Missing request header.", 403)
    if not request.app.state.library.delete(request.path_params["file_id"]):
        return error("File not found.", 404)
    return Response(status_code=204)


def analyze(request: Request):
    if request.headers.get("x-fetalnet-request") != "1":
        return error("Missing request header.", 403)
    if not CHECKPOINT.is_file():
        return error("Add a trained single-image checkpoint at Models/fetalnet.pt or set FETALNET_CHECKPOINT.", 409)
    found = request.app.state.library.fetch(request.path_params["file_id"])
    if found is None or found[0]["kind"] != "image":
        return error("Select an image from your library.", 404)
    try:
        result = analyze_image(CHECKPOINT, found[1], request.query_params.get("contour") == "1")
    except ValueError as exc:
        return error(str(exc), 422)
    except Exception:
        logger.exception("FetalNet inference failed")
        return error("Analysis failed. Check that the server has a valid FetalNet checkpoint and compatible dependencies.", 422)
    return JSONResponse(result, headers={"Cache-Control": "no-store"})


def create_app():
    app = Starlette(routes=[
        Route("/", home),
        Route("/api/status", status),
        Route("/api/files", list_files),
        Route("/api/files", upload, methods=["POST"]),
        Route("/api/files/{file_id}", delete, methods=["DELETE"]),
        Route("/api/files/{file_id}/analyze", analyze, methods=["POST"]),
        Route("/api/files/{file_id}/{view}", serve_file),
        Mount("/static", app=StaticFiles(directory=STATIC)),
    ])
    app.state.library = FileLibrary(Path(os.environ.get("FETALNET_LIBRARY", "Dataset/Library/files.sqlite3")))
    return app
