# Copyright 2026 The HuggingFace Inc. team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import tempfile
import unittest

from transformers import AutoProcessor, BertTokenizer, LayoutLMConfig, LayoutLMProcessor
from transformers.testing_utils import require_pytesseract, require_tokenizers, require_vision


@require_tokenizers
class LayoutLMProcessorTest(unittest.TestCase):
    def setUp(self):
        tokens = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "what", "invoice", "##s", "number"]
        self.tokenizer = BertTokenizer(vocab={token: index for index, token in enumerate(tokens)})
        self.processor = LayoutLMProcessor(self.tokenizer)

    def test_precomputed_words_and_labels(self):
        boxes = [[10, 20, 30, 40], [50, 60, 70, 80]]
        result = self.processor(text=["invoices", "number"], boxes=boxes, word_labels=[4, 5], return_tensors="np")
        self.assertEqual(result.tokens(), ["[CLS]", "invoice", "##s", "number", "[SEP]"])
        self.assertEqual(result.bbox.tolist(), [[[0] * 4, boxes[0], boxes[0], boxes[1], [1000] * 4]])
        self.assertEqual(result.labels.tolist(), [[-100, 4, -100, 5, -100]])
        self.assertEqual(set(self.processor.model_input_names), set(result) - {"labels"})

    def test_questions_with_padding_and_overflow(self):
        words = [["invoices", "number", "invoices"], ["number"]]
        boxes = [[[i] * 4 for i in (10, 20, 30)], [[50] * 4]]
        result = self.processor(
            text=["what", "what"],
            text_pair=words,
            boxes=boxes,
            word_labels=[[1, 2, 3], [4]],
            padding="max_length",
            max_length=6,
            truncation="only_second",
            return_overflowing_tokens=True,
        )
        self.assertEqual(result.overflow_to_sample_mapping, [0, 0, 0, 1])
        self.assertEqual(result.bbox[0], [[0] * 4, [0] * 4, [1000] * 4, [10] * 4, [10] * 4, [1000] * 4])
        self.assertEqual(result.labels[0], [-100, -100, -100, 1, -100, -100])
        self.assertEqual(result.bbox[1][3:5], [[20] * 4, [30] * 4])
        self.assertEqual(result.tokens(2)[3], "##s")
        self.assertEqual(result.labels[2], [-100] * 6)
        self.assertEqual(result.bbox[-1], [[0] * 4, [0] * 4, [1000] * 4, [50] * 4, [1000] * 4, [0] * 4])

    def test_word_box_and_label_counts(self):
        with self.assertRaisesRegex(ValueError, "one bounding box"):
            self.processor(text=["invoices"], boxes=[])
        with self.assertRaisesRegex(ValueError, "one label"):
            self.processor(text=["invoices"], boxes=[[0] * 4], word_labels=[])
        with self.assertRaisesRegex(ValueError, "one question"):
            self.processor(text="what", text_pair=[["invoices"], ["number"]], boxes=[[[0] * 4], [[1] * 4]])

    def test_auto_processor_without_processor_config_and_save(self):
        with tempfile.TemporaryDirectory() as checkpoint, tempfile.TemporaryDirectory() as saved:
            LayoutLMConfig().save_pretrained(checkpoint)
            self.tokenizer.save_pretrained(checkpoint)
            processor = AutoProcessor.from_pretrained(checkpoint)
            self.assertIsInstance(processor, LayoutLMProcessor)
            processor.save_pretrained(saved)
            restored = AutoProcessor.from_pretrained(saved)
            self.assertIsInstance(restored, LayoutLMProcessor)
            inputs = {"text": ["invoices"], "boxes": [[10, 20, 30, 40]]}
            self.assertEqual(restored(**inputs), processor(**inputs))

    @require_vision
    @require_pytesseract
    def test_document_image_ocr(self):
        import numpy as np
        from PIL import Image, ImageDraw

        image = Image.new("RGB", (100, 34), "white")
        ImageDraw.Draw(image).text((12, 8), "INVOICE", fill="black")
        image = image.resize((400, 136), Image.Resampling.NEAREST)
        result = self.processor(images=image, text="what", tesseract_config="--psm 7")
        self.assertEqual(result.tokens(), ["[CLS]", "what", "[SEP]", "invoice", "[SEP]"])
        x0, y0, x1, y1 = result.bbox[0][3]
        self.assertTrue(0 < x0 < x1 < 1000)
        self.assertTrue(0 < y0 < y1 < 1000)
        self.assertEqual(set(result), set(self.processor.model_input_names))
        batched = self.processor(
            images=[image.convert("L"), np.array(image)], text=["what", "what"], tesseract_config="--psm 7"
        )
        self.assertEqual(batched.bbox, [result.bbox[0], result.bbox[0]])
