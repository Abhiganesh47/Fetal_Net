"""HTTP entry point for the local FetalNet research workspace."""

import base64
import logging
import os
import secrets
from pathlib import Path
from urllib.parse import quote

from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import ClientDisconnect, Request
from starlette.responses import FileResponse, JSONResponse, Response
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

from fetalnet.accounts import WorkspaceStore
from fetalnet.inference import analyze_image
from fetalnet.library import FileLibrary, MAX_UPLOAD

STATIC = Path(__file__).with_name("web")
DEFAULT_CHECKPOINT = Path(os.environ.get("FETALNET_CHECKPOINT", "Models/fetalnet.pt"))
logger = logging.getLogger(__name__)


def error(message: str, status: int) -> JSONResponse:
    return JSONResponse({"error": message}, status_code=status)


def require_request_header(request: Request) -> JSONResponse | None:
    if request.headers.get("x-fetalnet-request") != "1":
        return error("Missing request header.", 403)
    return None


def active_checkpoint(request: Request) -> Path:
    selected = request.app.state.workspace.setting("active_checkpoint")
    return Path(selected) if selected else request.app.state.default_checkpoint


async def password_gate(request: Request, call_next):
    """HTTP Basic auth with one shared password; any username is accepted."""
    password = os.environ.get("FETALNET_PASSWORD", "")
    required = os.environ.get("FETALNET_REQUIRE_PASSWORD") == "1"
    if request.url.path == "/healthz" or not (password or required):
        return await call_next(request)
    if not password:
        return error("Set FETALNET_PASSWORD to use this deployment.", 503)
    scheme, _, encoded = request.headers.get("authorization", "").partition(" ")
    if scheme.lower() == "basic":
        try:
            _, _, given = base64.b64decode(encoded, validate=True).decode("utf-8").partition(":")
        except ValueError:
            given = ""
        if secrets.compare_digest(given.encode("utf-8"), password.encode("utf-8")):
            return await call_next(request)
    return Response("Password required.", 401, headers={"WWW-Authenticate": 'Basic realm="FetalNet", charset="UTF-8"'})


def healthz(request: Request):
    return Response("ok")


async def security_headers(request: Request, call_next):
    response = await call_next(request)
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "DENY")
    response.headers.setdefault("Referrer-Policy", "same-origin")
    response.headers.setdefault(
        "Content-Security-Policy",
        "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
        "img-src 'self' data:; connect-src 'self'; base-uri 'self'; "
        "form-action 'self'; frame-ancestors 'none'; object-src 'none'",
    )
    if request.url.path.startswith("/api/"):
        response.headers["Cache-Control"] = "no-store"
    return response


def home(request: Request):
    return FileResponse(STATIC / "index.html", headers={"Cache-Control": "no-cache"})


async def status(request: Request):
    checkpoint = active_checkpoint(request)
    return JSONResponse({
        "checkpoint_available": checkpoint.is_file(),
        "checkpoint_name": checkpoint.name,
    }, headers={"Cache-Control": "no-store"})


async def list_files(request: Request):
    return JSONResponse(request.app.state.library.list_files())


async def upload(request: Request):
    failure = require_request_header(request)
    if failure:
        return failure
    raw = bytearray()
    try:
        async for chunk in request.stream():
            if len(raw) + len(chunk) > MAX_UPLOAD:
                return error("Files must be 16 MB or smaller.", 413)
            raw.extend(chunk)
        metadata = await run_in_threadpool(
            request.app.state.library.upload,
            request.query_params.get("name", ""),
            bytes(raw),
        )
    except ClientDisconnect:
        return error("Upload interrupted.", 400)
    except ValueError as exc:
        return error(str(exc), 400)
    return JSONResponse(metadata, status_code=201)


async def serve_file(request: Request):
    view = request.path_params["view"]
    if view not in {"preview", "download"}:
        return error("File view not found.", 404)
    found = request.app.state.library.fetch(
        request.path_params["file_id"],
        preview=view == "preview",
    )
    if found is None:
        return error("File not found.", 404)
    metadata, contents = found
    headers = {"X-Content-Type-Options": "nosniff", "Cache-Control": "no-store"}
    if view == "download":
        headers["Content-Disposition"] = "attachment; filename*=UTF-8''" + quote(metadata["name"], safe="")
    return Response(contents, media_type="image/jpeg" if view == "preview" else "application/octet-stream", headers=headers)


async def delete_file(request: Request):
    failure = require_request_header(request)
    if failure:
        return failure
    file_id = request.path_params["file_id"]
    found = request.app.state.library.fetch(file_id)
    if found is None:
        return error("File not found.", 404)
    if not request.app.state.library.delete(file_id):
        return error("File not found.", 404)
    return Response(status_code=204)


async def analyze(request: Request):
    failure = require_request_header(request)
    if failure:
        return failure
    checkpoint = active_checkpoint(request)
    if not checkpoint.is_file():
        return error("No trained checkpoint is active. Configure one before starting the server.", 409)
    file_id = request.path_params["file_id"]
    found = request.app.state.library.fetch(file_id)
    if found is None or found[0]["kind"] != "image":
        return error("Select an image from your library.", 404)
    try:
        result = await run_in_threadpool(
            analyze_image, checkpoint, found[1], request.query_params.get("contour") == "1"
        )
    except ValueError as exc:
        return error(str(exc), 422)
    except Exception:
        logger.exception("FetalNet inference failed")
        return error("Analysis failed. Check that the selected checkpoint is valid and compatible.", 422)
    try:
        await run_in_threadpool(request.app.state.workspace.record_analysis, found[0], result)
    except Exception:
        logger.exception("FetalNet analysis history could not be saved")
        return error("Analysis completed but the history could not be saved.", 500)
    return JSONResponse(result, headers={"Cache-Control": "no-store"})


async def history(request: Request):
    return JSONResponse(request.app.state.workspace.analysis_history())


def create_app():
    library_path = Path(os.environ.get("FETALNET_LIBRARY", "Dataset/Library/files.sqlite3"))
    app = Starlette(routes=[
        Route("/", home),
        Route("/healthz", healthz),
        Route("/api/status", status),
        Route("/api/files", list_files),
        Route("/api/files", upload, methods=["POST"]),
        Route("/api/files/{file_id}", delete_file, methods=["DELETE"]),
        Route("/api/files/{file_id}/analyze", analyze, methods=["POST"]),
        Route("/api/files/{file_id}/{view}", serve_file),
        Route("/api/history", history),
        Mount("/static", app=StaticFiles(directory=STATIC)),
    ])
    app.state.library = FileLibrary(library_path)
    app.state.workspace = WorkspaceStore(library_path)
    app.state.default_checkpoint = DEFAULT_CHECKPOINT

    app.add_middleware(BaseHTTPMiddleware, dispatch=password_gate)
    app.add_middleware(BaseHTTPMiddleware, dispatch=security_headers)
    return app
