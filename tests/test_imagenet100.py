from unittest import TestCase

from PIL import Image

from data.imagenet100 import NUM_CLASSES, QUOTAS, image_hash, verify_splits


class ManifestTests(TestCase):
    def test_decoded_rgb_hash_ignores_storage_mode(self):
        grey = Image.new("L", (9, 6), 20)
        self.assertEqual(image_hash(grey), image_hash(grey.convert("RGB")))
        self.assertNotEqual(image_hash(grey), image_hash(grey.rotate(90, expand=True)))

    def test_approved_split_sizes_and_cross_split_leakage(self):
        splits = {
            split: [{"source_id": f"{split}:{label}:{index}", "label": label,
                     "decoded_sha256": f"{split}:{label}:{index}"}
                    for label in range(NUM_CLASSES) for index in range(count)]
            for split, count in QUOTAS.items()
        }
        self.assertEqual({name: len(items) for name, items in splits.items()},
                         {"train": 30_000, "val": 5_000, "test": 5_000})
        verify_splits(splits)
        splits["test"][0]["decoded_sha256"] = splits["train"][0]["decoded_sha256"]
        with self.assertRaisesRegex(ValueError, "duplicate image group"):
            verify_splits(splits)
        splits["test"].pop(0)
        with self.assertRaisesRegex(ValueError, "incorrect class counts"):
            verify_splits(splits)
