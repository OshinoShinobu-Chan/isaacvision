"""Publication must preserve existing names, including empty directories."""

import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from isaacvision.dataset import publication


class _DirectoryTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.staged, self.target = root / "staged", root / "target"
        self.staged.mkdir()

    def test_existing_directory_is_never_claimed(self):
        self.assert_destination_preserved()

    def assert_destination_preserved(self):
        self.target.mkdir()
        original = self.target.stat()
        with self.assertRaises(FileExistsError):
            publication.publish_directory(self.staged, self.target)
        self.assertTrue(os.path.samestat(original, self.target.stat()))
        self.assertTrue(self.staged.exists())

    @unittest.skipUnless(os.name == "posix", "POSIX without exclusive rename")
    def test_fallback_releases_only_its_reservation_and_can_retry(self):
        self.enterContext(patch.object(publication, "_linux_rename", return_value=False))
        self.assert_destination_preserved()
        self.target.rmdir()
        with patch.object(Path, "rename", side_effect=OSError("interrupted")), self.assertRaises(OSError):
            publication.publish_directory(self.staged, self.target)
        self.assertFalse(self.target.exists())
        (self.staged / "ready").touch()
        publication.publish_directory(self.staged, self.target)
        self.assertTrue((self.target / "ready").is_file())
