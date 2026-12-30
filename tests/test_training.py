"""Exercise the tensor interface on CPU without loading a model or tokenizer."""

import importlib.util
import unittest
from unittest.mock import Mock, patch

from dawaii.train import collate, evaluate


class Inputs(dict):
    def to(self, device):
        return self


@unittest.skipUnless(importlib.util.find_spec("torch"), "Optional PyTorch tensor tests")
class TensorTests(unittest.TestCase):
    def setUp(self):
        import torch

        self.prefix = torch.tensor([[1, 2, 3]])
        self.full = torch.tensor([[1, 2, 3, 4, 5]])

    @patch("dawaii.train.encode")
    def test_prompt_mask_leaves_answer_and_input_unchanged(self, encode):
        encode.side_effect = [Inputs(input_ids=self.prefix), Inputs(input_ids=self.full)]
        batch = collate(None, [(None, ["Pen"])])
        self.assertEqual(batch["labels"].tolist(), [[-100, -100, -100, 4, 5]])
        self.assertEqual(batch["input_ids"].tolist(), [[1, 2, 3, 4, 5]])

    @patch("dawaii.train.encode")
    def test_template_mismatch_stops_training(self, encode):
        encode.side_effect = [Inputs(input_ids=self.prefix + 1), Inputs(input_ids=self.full)]
        with self.assertRaisesRegex(ValueError, "Template mismatch"):
            collate(None, [(None, ["Pen"])])

    @patch("dawaii.train.encode")
    def test_generated_tokens_and_invalid_response_counts(self, encode):
        encode.return_value = Inputs(input_ids=self.prefix)
        model = Mock(device="cpu")
        model.generate.return_value = self.full
        processor = Mock()
        processor.decode.side_effect = ['{"items":["Pen","UNREADABLE"]}', '{']
        counts = evaluate(model, processor, [(None, ["Pen", "Pencil"]), (None, ["Paper"])])
        self.assertEqual(processor.decode.call_args.args[0].tolist(), [4, 5])
        self.assertEqual(counts["documents"], 2)
        self.assertEqual(counts["invalid_json"], 1)
        self.assertEqual(counts["predicted_unreadable"], 1)
        self.assertEqual(counts["exact"], 1)
        self.assertEqual(counts["missed"], 2)
