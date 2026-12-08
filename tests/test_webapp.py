import asyncio
import io
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from PIL import Image

from fetalnet.accounts import AccountStore
from fetalnet.webapp import STATIC, create_app


ANALYSIS_RESULT = {
    "model": "fetalnet",
    "classes": [
        {"label": "class-a", "probability": 0.75},
        {"label": "class-b", "probability": 0.25},
    ],
}


def asgi_request(app, method, path, *, headers=None, body=b""):
    request_headers = [(b"host", b"testserver")]
    request_headers.extend(
        (name.lower().encode("latin-1"), value.encode("latin-1"))
        for name, value in (headers or {}).items()
    )
    raw_path, separator, query = path.partition("?")
    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": method,
        "scheme": "http",
        "path": raw_path,
        "raw_path": raw_path.encode("ascii"),
        "query_string": query.encode("ascii") if separator else b"",
        "root_path": "",
        "headers": request_headers,
        "client": ("127.0.0.1", 50000),
        "server": ("testserver", 80),
        "state": {},
        "app": app,
    }
    messages = []
    received = False

    async def receive():
        nonlocal received
        if received:
            return {"type": "http.disconnect"}
        received = True
        return {"type": "http.request", "body": body, "more_body": False}

    async def send(message):
        messages.append(message)

    asyncio.run(app(scope, receive, send))
    start = next(message for message in messages if message["type"] == "http.response.start")
    response_body = b"".join(
        message.get("body", b"") for message in messages if message["type"] == "http.response.body"
    )
    response_headers = {
        name.decode("latin-1").lower(): value.decode("latin-1")
        for name, value in start["headers"]
    }
    return start["status"], response_headers, response_body


def local_request(app, method, path, *, body=b""):
    return asgi_request(
        app,
        method,
        path,
        headers={"X-FetalNet-Request": "1"},
        body=body,
    )


class WebWorkspaceTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.library_path = Path(self.temp.name) / "library.sqlite3"
        self.previous_library = os.environ.get("FETALNET_LIBRARY")
        os.environ["FETALNET_LIBRARY"] = str(self.library_path)
        self.app = create_app()

    def tearDown(self):
        if self.previous_library is None:
            os.environ.pop("FETALNET_LIBRARY", None)
        else:
            os.environ["FETALNET_LIBRARY"] = self.previous_library
        self.temp.cleanup()

    def test_workspace_opens_without_login_or_admin_routes(self):
        status, headers, body = asgi_request(self.app, "GET", "/")
        self.assertEqual(status, 200)
        index = (STATIC / "index.html").read_bytes()
        self.assertIn(b"Single-user local workspace", index)
        self.assertNotIn(b"Sign in", index)
        self.assertEqual(headers["x-content-type-options"], "nosniff")
        self.assertEqual(headers["x-frame-options"], "DENY")

        for path in ("/api/auth/session", "/api/auth/login", "/api/admin/users"):
            status, _, _ = asgi_request(self.app, "GET", path)
            self.assertEqual(status, 404)

        status, headers, body = asgi_request(self.app, "GET", "/api/status")
        self.assertEqual(status, 200, body.decode("utf-8"))
        self.assertEqual(headers["cache-control"], "no-store")
        status_data = json.loads(body)
        self.assertIn("checkpoint_available", status_data)
        self.assertIn("checkpoint_name", status_data)

    def test_file_library_is_available_without_accounts(self):
        status, _, body = asgi_request(self.app, "GET", "/api/files")
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body), [])

        image_buffer = io.BytesIO()
        Image.new("RGB", (2, 2), "white").save(image_buffer, format="PNG")

        status, _, _ = asgi_request(
            self.app, "POST", "/api/files?name=scan.png", body=image_buffer.getvalue()
        )
        self.assertEqual(status, 403)

        status, _, body = local_request(
            self.app, "POST", "/api/files?name=scan.png", body=image_buffer.getvalue()
        )
        self.assertEqual(status, 201, body.decode("utf-8"))
        file_id = json.loads(body)["id"]

        status, _, body = asgi_request(self.app, "GET", "/api/files")
        self.assertEqual(status, 200)
        self.assertEqual(len(json.loads(body)), 1)

        status, _, body = asgi_request(
            self.app, "GET", "/api/files/" + file_id + "/download"
        )
        self.assertEqual(status, 200)
        self.assertEqual(body, image_buffer.getvalue())

        status, _, _ = local_request(self.app, "DELETE", "/api/files/" + file_id)
        self.assertEqual(status, 204)

        status, _, body = asgi_request(self.app, "GET", "/api/files")
        self.assertEqual(json.loads(body), [])

    def test_analysis_history_includes_existing_and_local_results(self):
        legacy_accounts = AccountStore(self.library_path)
        admin = legacy_accounts.create_initial_admin(
            "legacy-admin", "LocalTestAdminPassword2026!"
        )
        legacy_accounts.record_analysis(
            admin,
            {"id": "legacy-file", "name": "legacy.png"},
            ANALYSIS_RESULT,
            "fetalnet.pt",
        )
        self.app.state.workspace.record_analysis(
            {"id": "local-file", "name": "local.png"},
            ANALYSIS_RESULT,
        )

        status, _, body = asgi_request(self.app, "GET", "/api/history")
        self.assertEqual(status, 200, body.decode("utf-8"))
        history = json.loads(body)
        self.assertEqual({item["file_name"] for item in history}, {"legacy.png", "local.png"})


if __name__ == "__main__":
    unittest.main()
