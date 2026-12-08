"""Upload and fetch research images and CSV files independently of the web UI."""

import csv
import io
import sqlite3
import uuid
from contextlib import closing
from pathlib import Path

from PIL import Image, ImageOps

MAX_UPLOAD = 16 * 1024 * 1024
MAX_IMAGE_PIXELS = 24_000_000
IMAGE_FORMATS = ("PNG", "JPEG", "BMP", "TIFF", "WEBP")
METADATA = "id, name, kind, size, created_at"


def read_image(raw: bytes) -> Image.Image:
    with Image.open(io.BytesIO(raw), formats=IMAGE_FORMATS) as image:
        if image.width * image.height > MAX_IMAGE_PIXELS:
            raise ValueError("Images must contain at most 24 megapixels.")
        return ImageOps.exif_transpose(image).convert("RGB")


def prepare_file(name: str, raw: bytes) -> tuple[str, bytes | None]:
    if not raw:
        raise ValueError("The file is empty.")
    if len(raw) > MAX_UPLOAD:
        raise ValueError("Files must be 16 MB or smaller.")
    if Path(name).suffix.lower() == ".csv":
        try:
            rows = csv.reader(io.StringIO(raw.decode("utf-8-sig"), newline=""), strict=True)
            header = next(rows, [])
            if not any(cell.strip() for cell in header):
                raise ValueError("The CSV needs a header row.")
            for row in rows:
                if row and len(row) != len(header):
                    raise ValueError("CSV rows must have the same number of columns as the header.")
        except (UnicodeDecodeError, csv.Error) as exc:
            raise ValueError("Upload a valid UTF-8 CSV file.") from exc
        return "csv", None

    try:
        image = read_image(raw)
    except (OSError, Image.DecompressionBombError, SyntaxError) as exc:
        raise ValueError("Upload a readable PNG, JPEG, BMP, TIFF, WebP, or CSV file.") from exc
    image.thumbnail((1200, 900))
    preview = io.BytesIO()
    image.save(preview, format="JPEG", quality=90)
    return "image", preview.getvalue()


class FileLibrary:
    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self.connect()) as db, db:
            db.execute("""CREATE TABLE IF NOT EXISTS files (
                id TEXT PRIMARY KEY, name TEXT NOT NULL, kind TEXT NOT NULL,
                size INTEGER NOT NULL, created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                contents BLOB NOT NULL, preview BLOB, owner_id TEXT
            )""")
            columns = {row["name"] for row in db.execute("PRAGMA table_info(files)")}
            if "owner_id" not in columns:
                db.execute("ALTER TABLE files ADD COLUMN owner_id TEXT")
            db.execute("CREATE INDEX IF NOT EXISTS files_owner_id ON files(owner_id)")

    def connect(self):
        db = sqlite3.connect(self.path)
        db.row_factory = sqlite3.Row
        return db

    def upload(self, name: str, raw: bytes, owner_id: str | None = None) -> dict:
        name = name.replace("\\", "/").rsplit("/", 1)[-1].strip()
        if not name or len(name) > 255 or any(ord(char) < 32 for char in name):
            raise ValueError("Enter a valid filename of up to 255 characters.")
        kind, preview = prepare_file(name, raw)
        file_id = uuid.uuid4().hex
        with closing(self.connect()) as db, db:
            db.execute(
                "INSERT INTO files (id, name, kind, size, contents, preview, owner_id) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (file_id, name, kind, len(raw), raw, preview, owner_id),
            )
            return dict(db.execute(f"SELECT {METADATA} FROM files WHERE id = ?", (file_id,)).fetchone())

    def list_files(self, owner_id: str | None = None, *, is_admin: bool = True) -> list[dict]:
        with closing(self.connect()) as db:
            query = f"SELECT {METADATA} FROM files"
            parameters: tuple = ()
            if not is_admin:
                query += " WHERE owner_id = ?"
                parameters = (owner_id,)
            rows = db.execute(query + " ORDER BY created_at DESC, rowid DESC", parameters)
            return [dict(row) for row in rows]

    def list_files_with_owner(self) -> list[dict]:
        with closing(self.connect()) as db:
            rows = db.execute(
                """SELECT files.id, files.name, files.kind, files.size, files.created_at,
                          COALESCE(users.username, 'Unassigned') AS owner
                   FROM files LEFT JOIN users ON users.id = files.owner_id
                   ORDER BY files.created_at DESC, files.rowid DESC"""
            )
            return [dict(row) for row in rows]

    def fetch(
        self,
        file_id: str,
        *,
        preview: bool = False,
        owner_id: str | None = None,
        is_admin: bool = True,
    ) -> tuple[dict, bytes] | None:
        column = "preview" if preview else "contents"
        query = f"SELECT {METADATA}, {column} FROM files WHERE id = ?"
        parameters: tuple = (file_id,)
        if not is_admin:
            query += " AND owner_id = ?"
            parameters += (owner_id,)
        with closing(self.connect()) as db:
            row = db.execute(query, parameters).fetchone()
        if row is None or row[column] is None:
            return None
        contents = dict(row)
        return contents, contents.pop(column)

    def delete(self, file_id: str, owner_id: str | None = None, *, is_admin: bool = True) -> bool:
        query = "DELETE FROM files WHERE id = ?"
        parameters: tuple = (file_id,)
        if not is_admin:
            query += " AND owner_id = ?"
            parameters += (owner_id,)
        with closing(self.connect()) as db, db:
            return db.execute(query, parameters).rowcount == 1
