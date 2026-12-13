import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from lineage import verify_paired_csv


class LineageTests(unittest.TestCase):
    def test_detects_change_after_manifest_is_written(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "paired.csv"
            path.write_bytes(b"one\n")
            digest, verified = verify_paired_csv(path)
            self.assertEqual(digest, hashlib.sha256(b"one\n").hexdigest())
            self.assertFalse(verified)
            path.with_suffix(".csv.manifest.json").write_text(json.dumps({
                "paired_csv_sha256": digest,
            }))
            self.assertEqual(verify_paired_csv(path), (digest, True))
            path.write_bytes(b"two\n")
            with self.assertRaisesRegex(ValueError, "does not match"):
                verify_paired_csv(path)


if __name__ == "__main__":
    unittest.main()
