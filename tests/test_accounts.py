import io
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from PIL import Image

from fetalnet.accounts import AccountStore
from fetalnet.library import FileLibrary


ADMIN_PASSWORD = "LocalTestAdminPassword2026!"
USER_PASSWORD = "LocalTestUserPassword2026!"


class AccountStoreTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.database = Path(self.temp.name) / "library.sqlite3"
        self.accounts = AccountStore(self.database)
        self.admin = self.accounts.create_initial_admin("research-admin", ADMIN_PASSWORD)

    def tearDown(self):
        self.temp.cleanup()

    def test_password_login_and_csrf_session(self):
        result = self.accounts.authenticate("RESEARCH-ADMIN", ADMIN_PASSWORD, "local-client")
        self.assertIsNotNone(result)
        user, token, csrf_token = result
        self.assertEqual(user["role"], "admin")
        self.assertEqual(self.accounts.identity(token)["id"], user["id"])
        self.assertEqual(self.accounts.session(token)[1], csrf_token)
        self.assertTrue(self.accounts.check_csrf(token, csrf_token))
        self.assertFalse(self.accounts.check_csrf(token, "incorrect-token"))
        self.assertIsNone(self.accounts.authenticate("research-admin", "incorrect password", "local-client"))

    def test_initial_admin_and_last_admin_protection(self):
        with self.assertRaises(ValueError):
            self.accounts.create_initial_admin("another-admin", ADMIN_PASSWORD)
        with self.assertRaises(ValueError):
            self.accounts.update_user(self.admin["id"], active=False)

        user = self.accounts.create_user("researcher", USER_PASSWORD)
        promoted = self.accounts.update_user(user["id"], role="admin")
        self.assertEqual(promoted["role"], "admin")
        self.accounts.update_user(self.admin["id"], active=False)
        with self.assertRaises(ValueError):
            self.accounts.update_user(user["id"], role="user")

    def test_password_reset_revokes_existing_sessions(self):
        user = self.accounts.create_user("researcher", USER_PASSWORD)
        session = self.accounts.authenticate("researcher", USER_PASSWORD, "client")
        self.assertIsNotNone(session)
        self.accounts.reset_password(user["id"], "ReplacementPassword2026!")
        self.assertIsNone(self.accounts.identity(session[1]))
        self.assertIsNone(self.accounts.authenticate("researcher", USER_PASSWORD, "client"))
        self.assertIsNotNone(
            self.accounts.authenticate("researcher", "ReplacementPassword2026!", "client")
        )

    def test_history_is_scoped_to_user_and_audit_details_are_readable(self):
        user = self.accounts.create_user("researcher", USER_PASSWORD)
        self.accounts.record_analysis(
            user,
            {"id": "image-1", "name": "scan.png"},
            {
                "model": "fetalnet",
                "classes": [
                    {"label": "Other", "probability": 0.75},
                    {"label": "Fetal brain", "probability": 0.25},
                ],
            },
            "fetalnet.pt",
        )
        self.accounts.add_audit_event(
            self.admin["id"], self.admin["username"], "user.create", {"username": user["username"]}
        )

        self.assertEqual(len(self.accounts.analysis_history(user_id=user["id"])), 1)
        self.assertEqual(self.accounts.analysis_history(user_id=self.admin["id"]), [])
        self.assertEqual(self.accounts.audit_events()[0]["details"]["username"], "researcher")


class FileOwnershipTests(unittest.TestCase):
    def test_users_can_only_access_their_own_files(self):
        with TemporaryDirectory() as temp:
            database = Path(temp) / "library.sqlite3"
            accounts = AccountStore(database)
            admin = accounts.create_initial_admin("research-admin", ADMIN_PASSWORD)
            user = accounts.create_user("researcher", USER_PASSWORD)
            library = FileLibrary(database)

            buffer = io.BytesIO()
            Image.new("RGB", (2, 2), "white").save(buffer, format="PNG")
            file = library.upload("scan.png", buffer.getvalue(), user["id"])

            self.assertEqual(library.list_files(user["id"], is_admin=False)[0]["id"], file["id"])
            self.assertEqual(library.list_files(admin["id"], is_admin=False), [])
            self.assertIsNone(library.fetch(
                file["id"], owner_id=admin["id"], is_admin=False
            ))
            self.assertFalse(library.delete(file["id"], admin["id"], is_admin=False))
            self.assertTrue(library.delete(file["id"], admin["id"], is_admin=True))
            self.assertEqual(len(library.list_files_with_owner()), 0)


if __name__ == "__main__":
    unittest.main()
