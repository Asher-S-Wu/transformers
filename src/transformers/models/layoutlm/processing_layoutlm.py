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
"""Processor for document images and word-level annotations used by LayoutLM."""

from ...image_transforms import convert_to_rgb
from ...image_utils import ImageInput, is_pil_image, make_flat_list_of_images
from ...processing_utils import ProcessorMixin
from ...tokenization_utils_base import BatchEncoding, PreTokenizedInput, TextInput
from ...utils import TensorType, auto_docstring, to_numpy


def apply_tesseract(image, lang, tesseract_config):
    from ..layoutlmv2.image_processing_pil_layoutlmv2 import apply_tesseract as apply_layoutlmv2_tesseract

    image = convert_to_rgb(image if is_pil_image(image) else to_numpy(image), return_numpy=True)
    return apply_layoutlmv2_tesseract(image, lang, tesseract_config)


@auto_docstring
class LayoutLMProcessor(ProcessorMixin):
    def __init__(self, tokenizer):
        super().__init__(tokenizer)
        if not tokenizer.is_fast:
            raise ValueError("LayoutLMProcessor requires a fast tokenizer to align bounding boxes with tokens.")

    @auto_docstring
    def __call__(
        self,
        images: ImageInput | None = None,
        text: TextInput | PreTokenizedInput | list[PreTokenizedInput] | None = None,
        text_pair: PreTokenizedInput | list[PreTokenizedInput] | None = None,
        boxes: list[list[int]] | list[list[list[int]]] | None = None,
        word_labels: list[int] | list[list[int]] | None = None,
        ocr_lang: str | None = None,
        tesseract_config: str = "",
        return_tensors: str | TensorType | None = None,
        **kwargs,
    ) -> BatchEncoding:
        r"""
        text (`str`, `list[str]` or `list[list[str]]`, *optional*):
            Document words when providing bounding boxes, or a question (one per document) when providing images
            or a separate document in `text_pair`.
        text_pair (`list[str]` or `list[list[str]]`, *optional*):
            Document words when `text` contains questions and `boxes` contains the corresponding bounding boxes.
        boxes (`list[list[int]]` or `list[list[list[int]]]`, *optional*):
            One normalized bounding box per document word in (x0, y0, x1, y1) format, on a 0–1000 scale.
            When omitted, Tesseract extracts words and boxes from the supplied images.
        word_labels (`list[int]` or `list[list[int]]`, *optional*):
            One label per supplied document word. Only the first token of each word receives its label.
        ocr_lang (`str`, *optional*):
            Tesseract language code for OCR.
        tesseract_config (`str`, *optional*, defaults to `""`):
            Additional command line options for Tesseract.
        """
        if boxes is None:
            if images is None or text_pair is not None or word_labels is not None:
                raise ValueError("Provide images for OCR, or supply document words and bounding boxes together.")
            words, boxes = zip(
                *(apply_tesseract(image, ocr_lang, tesseract_config) for image in make_flat_list_of_images(images))
            )
            questions = text
        else:
            words = text if text_pair is None else text_pair
            questions = None if text_pair is None else text
            if not isinstance(words, (list, tuple)):
                raise ValueError("Provide document words as a list of strings.")
            if not words or isinstance(words[0], str):
                words, boxes = [words], [boxes]
                if word_labels is not None:
                    word_labels = [word_labels]

            if len(words) != len(boxes) or any(len(page) != len(page_boxes) for page, page_boxes in zip(words, boxes)):
                raise ValueError("Provide one bounding box per document word.")
            if word_labels is not None and (
                len(words) != len(word_labels)
                or any(len(page) != len(labels) for page, labels in zip(words, word_labels))
            ):
                raise ValueError("Provide one label per document word.")

        if questions is not None:
            questions = [questions] if isinstance(questions, str) else questions
            if len(questions) != len(words) or not all(isinstance(question, str) for question in questions):
                raise ValueError("Provide one question string per document.")
            questions = [question.split() for question in questions]

        encoding = self.tokenizer(
            questions if questions is not None else list(words),
            text_pair=list(words) if questions is not None else None,
            is_split_into_words=True,
            **kwargs,
        )
        document_sequence = int(questions is not None)
        sample_ids = encoding.get("overflow_to_sample_mapping", range(len(words)))
        encoding["bbox"] = []
        if word_labels is not None:
            encoding["labels"] = []
        for span, sample_id in zip(encoding.encodings, sample_ids):
            token_boxes, labels = [], []
            previous_word = None
            for token, sequence, word, offset in zip(span.ids, span.sequence_ids, span.word_ids, span.offsets):
                if sequence == document_sequence:
                    token_boxes.append(boxes[sample_id][word])
                elif sequence is None and token == self.tokenizer.sep_token_id:
                    token_boxes.append([1000] * 4)
                else:
                    token_boxes.append([0] * 4)
                if word_labels is not None:
                    first_subword = sequence == document_sequence and word != previous_word and offset[0] == 0
                    labels.append(word_labels[sample_id][word] if first_subword else -100)
                previous_word = word if sequence == document_sequence else None
            encoding["bbox"].append(token_boxes)
            if word_labels is not None:
                encoding["labels"].append(labels)

        return encoding.convert_to_tensors(return_tensors)

    @property
    def model_input_names(self):
        return [*self.tokenizer.model_input_names, "bbox"]


__all__ = ["LayoutLMProcessor"]
