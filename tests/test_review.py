import io
import unittest


from PIL import Image


from dawaii.core import parse_items, review, score_pair
from dawaii.images import decode_image


def synthetic_image():
    data = io.BytesIO()
    Image.new("RGB", (96, 64), "white").save(data, "PNG")
    return data.getvalue()


class ReviewTests(unittest.TestCase):
    def test_document_formats(self):
        self.assertEqual(parse_items('{"items": ["Pencil"]}'), ["Pencil"])
        structured = {"items": [{"raw_text": "Pencil", "other": "ignore"},
                                {"raw_text": "Pen"}, {"item_type": "unreadable"}]}
        self.assertEqual(parse_items(structured), ["Pencil", "Pen", "UNREADABLE"])

    def test_malformed_payload(self):
        for obj in ([], None, "{", {"items": [{}]}, [""], [123], [{"item_type": "typo"}]):
            if obj == []:
                self.assertEqual(parse_items(obj), [])
            else:
                with self.assertRaises(ValueError):
                    parse_items(obj)

    def test_review_retains_original(self):
        result = review(["Blue pncil", "UNREADABLE"], ["Blue pencil", "Eraser"])
        self.assertEqual(result[0]["transcription"], "Blue pncil")
        self.assertEqual(result[0]["candidates"][0]["label"], "Blue pencil")
        self.assertTrue(result[0]["needs_review"])
        self.assertFalse(result[1]["candidates"])

    def test_duplicates_and_abstentions(self):
        stats = score_pair(["Pen", "Pen", "White chalk"], [" pen ", "White chlk", "UNREADABLE"])
        self.assertEqual((stats["exact"], stats["matched"], stats["missed"]), (1, 2, 1))
        self.assertEqual(stats["predicted_unreadable"], 1)
        self.assertEqual(score_pair([], ["Notebook"])["extra"], 1)

    def test_image_dimensions(self):
        image = decode_image(synthetic_image())
        self.assertEqual(image.size, (96, 64))
        self.assertEqual(image.info, {})
