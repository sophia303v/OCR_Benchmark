"""OCR Engine wrapper supporting multiple backends."""

import os
import base64
import io
from pathlib import Path
from PIL import Image
import numpy as np
from dotenv import load_dotenv

load_dotenv(Path(__file__).parent / ".env")

from config import VLM_MODELS


class OCREngine:
    def __init__(self, engine_name: str = "easyocr", languages: list = None):
        self.engine_name = engine_name
        self.languages = languages or ["ch_tra", "en"]  # 繁體中文 + 英文
        self.engine = None
        self._init_engine()

    def _init_engine(self):
        if self.engine_name == "easyocr":
            import easyocr
            lang_map = {"ch_tra": "ch_tra", "ch_sim": "ch_sim", "en": "en"}
            langs = [lang_map.get(l, l) for l in self.languages]
            self.engine = easyocr.Reader(langs, gpu=False)

        elif self.engine_name == "paddleocr":
            from paddleocr import PaddleOCR
            self.engine = PaddleOCR(lang="en")

        elif self.engine_name == "tesseract":
            import pytesseract
            self.engine = pytesseract

        elif self.engine_name == "gemini":
            from google import genai
            api_key = os.getenv("GEMINI_API_KEY", "")
            if not api_key:
                raise ValueError("GEMINI_API_KEY not set")
            self.engine = genai.Client(api_key=api_key)

        elif self.engine_name in ("qwen-vl", "internvl"):
            from openai import OpenAI
            cfg = VLM_MODELS[self.engine_name]
            api_key = os.getenv(cfg["env_key"], "")
            if not api_key:
                raise ValueError(f"{cfg['env_key']} not set")
            self.engine = OpenAI(api_key=api_key, base_url=cfg["base_url"])

        elif self.engine_name in ("glm-ocr", "glm-ocr-ollama"):
            from openai import OpenAI
            cfg = VLM_MODELS[self.engine_name]
            api_key = os.getenv(cfg["env_key"], "") if cfg["env_key"] else "ollama"
            if cfg["env_key"] and not api_key:
                raise ValueError(f"{cfg['env_key']} not set")
            self.engine = OpenAI(api_key=api_key, base_url=cfg["base_url"])

        elif self.engine_name in ("got-ocr", "qwen-vl-hf"):
            from huggingface_hub import InferenceClient
            api_key = os.getenv("HF_API_KEY", "")
            if not api_key:
                raise ValueError("HF_API_KEY not set")
            model_id = VLM_MODELS[self.engine_name]["model_id"]
            self.engine = InferenceClient(model=model_id, token=api_key)

    @staticmethod
    def _image_to_base64(image: Image.Image, max_size: int = 1536) -> str:
        """Convert PIL Image to base64 data URI. Auto-resize if too large."""
        # Resize large images to avoid 413 Payload Too Large on free APIs
        w, h = image.size
        if max(w, h) > max_size:
            ratio = max_size / max(w, h)
            image = image.resize((int(w * ratio), int(h * ratio)), Image.LANCZOS)
        buf = io.BytesIO()
        image.save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode()
        return f"data:image/png;base64,{b64}"

    def recognize(self, image_input) -> dict:
        """Run OCR on an image. Returns dict with 'text', 'boxes', 'confidences'."""
        if isinstance(image_input, (str, Path)):
            image = Image.open(image_input).convert("RGB")
        else:
            image = image_input

        img_array = np.array(image)

        if self.engine_name == "easyocr":
            return self._run_easyocr(img_array)
        elif self.engine_name == "paddleocr":
            return self._run_paddleocr(img_array)
        elif self.engine_name == "tesseract":
            return self._run_tesseract(image)
        elif self.engine_name == "gemini":
            return self._run_gemini(image)
        elif self.engine_name in ("qwen-vl", "internvl"):
            return self._run_openai_vlm(image)
        elif self.engine_name in ("glm-ocr", "glm-ocr-ollama"):
            return self._run_openai_vlm(image)
        elif self.engine_name in ("got-ocr", "qwen-vl-hf"):
            return self._run_hf_vlm(image)

    def _run_gemini(self, image) -> dict:
        """Use Gemini vision to extract text from image."""
        if not isinstance(image, Image.Image):
            image = Image.fromarray(image)
        response = self.engine.models.generate_content(
            model="gemini-2.0-flash",
            contents=["Extract ALL text from this image. Return only the extracted text, nothing else.", image],
        )
        text = response.text.strip() if response.text else ""
        return {"text": text, "boxes": [], "confidences": [], "details": response}

    def gemini_qa(self, image, question: str) -> tuple[str, dict]:
        """Use Gemini vision to directly answer a question about the document image.
        Returns (answer_text, token_usage_dict).
        """
        if not isinstance(image, Image.Image):
            image = Image.fromarray(image)
        response = self.engine.models.generate_content(
            model="gemini-2.0-flash",
            contents=[image, f"Look at this document image and answer the question concisely. Give only the answer, no explanation.\nQuestion: {question}\nAnswer:"],
        )
        text = response.text.strip() if response.text else ""
        usage = {}
        if hasattr(response, "usage_metadata") and response.usage_metadata:
            um = response.usage_metadata
            usage = {
                "prompt_tokens": getattr(um, "prompt_token_count", 0),
                "completion_tokens": getattr(um, "candidates_token_count", 0),
                "total_tokens": getattr(um, "total_token_count", 0),
            }
        return text, usage

    def gemini_text_qa(self, ocr_text: str, question: str, image=None) -> tuple[str, dict]:
        """Use Gemini to answer a question based on OCR text + optionally the image.
        Returns (answer_text, token_usage_dict).
        """
        prompt = f"You are given a document image and its OCR-extracted text. Use both to answer the question concisely. Give only the answer, no explanation.\n\nOCR text:\n{ocr_text}\n\nQuestion: {question}\nAnswer:"
        if image is not None:
            if not isinstance(image, Image.Image):
                image = Image.fromarray(image)
            contents = [image, prompt]
        else:
            contents = [prompt]
        response = self.engine.models.generate_content(
            model="gemini-2.0-flash",
            contents=contents,
        )
        text = response.text.strip() if response.text else ""
        usage = {}
        if hasattr(response, "usage_metadata") and response.usage_metadata:
            um = response.usage_metadata
            usage = {
                "prompt_tokens": getattr(um, "prompt_token_count", 0),
                "completion_tokens": getattr(um, "candidates_token_count", 0),
                "total_tokens": getattr(um, "total_token_count", 0),
            }
        return text, usage

    # --- OpenAI-compatible VLM (Together AI: Qwen-VL, InternVL) ---

    def _run_openai_vlm(self, image) -> dict:
        """Use OpenAI-compatible VLM API to extract text from image."""
        if not isinstance(image, Image.Image):
            image = Image.fromarray(image)
        model_id = VLM_MODELS[self.engine_name]["model_id"]
        data_uri = self._image_to_base64(image)
        response = self.engine.chat.completions.create(
            model=model_id,
            messages=[{
                "role": "user",
                "content": [
                    {"type": "text", "text": "Extract ALL text from this image. Return only the extracted text, nothing else."},
                    {"type": "image_url", "image_url": {"url": data_uri}},
                ],
            }],
            max_tokens=2048,
        )
        text = response.choices[0].message.content.strip() if response.choices else ""
        return {"text": text, "boxes": [], "confidences": [], "details": response}

    def vlm_qa(self, image, question: str) -> tuple[str, dict]:
        """Use OpenAI-compatible VLM API to answer a question about a document image.
        Works for qwen-vl, internvl. Returns (answer_text, token_usage_dict).
        """
        if not isinstance(image, Image.Image):
            image = Image.fromarray(image)
        model_id = VLM_MODELS[self.engine_name]["model_id"]
        data_uri = self._image_to_base64(image)
        response = self.engine.chat.completions.create(
            model=model_id,
            messages=[{
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": data_uri}},
                    {"type": "text", "text": f"Look at this document image and answer the question concisely. Give only the answer, no explanation.\nQuestion: {question}\nAnswer:"},
                ],
            }],
            max_tokens=256,
        )
        text = response.choices[0].message.content.strip() if response.choices else ""
        usage = {}
        if response.usage:
            usage = {
                "prompt_tokens": response.usage.prompt_tokens or 0,
                "completion_tokens": response.usage.completion_tokens or 0,
                "total_tokens": response.usage.total_tokens or 0,
            }
        return text, usage

    # --- HuggingFace Inference API (GOT-OCR, Qwen-VL-HF, etc.) ---

    def _run_hf_vlm(self, image) -> dict:
        """Use a VLM via HuggingFace Serverless Inference API."""
        if not isinstance(image, Image.Image):
            image = Image.fromarray(image)
        data_uri = self._image_to_base64(image)
        response = self.engine.chat_completion(
            messages=[{
                "role": "user",
                "content": [
                    {"type": "text", "text": "Extract ALL text from this image. Return only the extracted text, nothing else."},
                    {"type": "image_url", "image_url": {"url": data_uri}},
                ],
            }],
            max_tokens=2048,
        )
        text = response.choices[0].message.content.strip() if response.choices else ""
        return {"text": text, "boxes": [], "confidences": [], "details": response}

    def hf_vlm_qa(self, image, question: str) -> tuple[str, dict]:
        """Use a HuggingFace VLM for document QA.
        Returns (answer_text, token_usage_dict).
        """
        if not isinstance(image, Image.Image):
            image = Image.fromarray(image)
        data_uri = self._image_to_base64(image)
        response = self.engine.chat_completion(
            messages=[{
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": data_uri}},
                    {"type": "text", "text": f"Look at this document image and answer the question concisely. Give only the answer, no explanation.\nQuestion: {question}\nAnswer:"},
                ],
            }],
            max_tokens=256,
        )
        text = response.choices[0].message.content.strip() if response.choices else ""
        usage = {}
        if hasattr(response, "usage") and response.usage:
            usage = {
                "prompt_tokens": getattr(response.usage, "prompt_tokens", 0),
                "completion_tokens": getattr(response.usage, "completion_tokens", 0),
                "total_tokens": getattr(response.usage, "total_tokens", 0),
            }
        return text, usage

    def recognize_batch(self, images: list, batch_size: int = 8) -> list[dict]:
        """Batch OCR on multiple images."""
        pil_images = []
        for img in images:
            if isinstance(img, (str, Path)):
                pil_images.append(Image.open(img).convert("RGB"))
            else:
                pil_images.append(img)

        arrays = [np.array(img) for img in pil_images]

        if self.engine_name == "easyocr":
            return self._batch_easyocr(arrays, batch_size)
        elif self.engine_name == "paddleocr":
            return self._batch_paddleocr(arrays, batch_size)
        elif self.engine_name == "tesseract":
            # Tesseract doesn't support batch natively
            return [self._run_tesseract(img) for img in pil_images]
        elif self.engine_name == "gemini":
            return [self._run_gemini(img) for img in pil_images]
        elif self.engine_name in ("qwen-vl", "internvl"):
            return [self._run_openai_vlm(img) for img in pil_images]
        elif self.engine_name in ("glm-ocr", "glm-ocr-ollama"):
            return [self._run_openai_vlm(img) for img in pil_images]
        elif self.engine_name in ("got-ocr", "qwen-vl-hf"):
            return [self._run_hf_vlm(img) for img in pil_images]

    def _batch_easyocr(self, arrays: list, batch_size: int) -> list[dict]:
        results = []
        for i in range(0, len(arrays), batch_size):
            batch = arrays[i:i + batch_size]
            for img in batch:
                results.append(self._run_easyocr(img))
            print(f"    Batch {i//batch_size + 1}/{(len(arrays) + batch_size - 1)//batch_size} done")
        return results

    def _batch_paddleocr(self, arrays: list, batch_size: int) -> list[dict]:
        import tempfile, cv2, os
        # Save all images to temp files, then batch predict
        tmp_paths = []
        for img in arrays:
            f = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
            cv2.imwrite(f.name, cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
            tmp_paths.append(f.name)
            f.close()

        all_results = []
        for i in range(0, len(tmp_paths), batch_size):
            batch_paths = tmp_paths[i:i + batch_size]
            batch_results = self.engine.ocr(batch_paths)
            for r_list in batch_results:
                if not r_list:
                    all_results.append({"text": "", "boxes": [], "confidences": [], "details": []})
                    continue
                r = r_list if not isinstance(r_list, list) else (r_list[0] if r_list else None)
                if r and hasattr(r, 'keys'):
                    texts = r.get("rec_texts", r.get("rec_text", []))
                    confidences = r.get("rec_scores", r.get("rec_score", []))
                    boxes = r.get("dt_polys", r.get("dt_poly", []))
                    all_results.append({
                        "text": "\n".join(str(t) for t in texts),
                        "boxes": list(boxes),
                        "confidences": [float(c) for c in confidences],
                        "details": r,
                    })
                elif r:
                    # Legacy format
                    lines = r if isinstance(r, list) else [r]
                    texts = [line[1][0] for line in lines]
                    confidences = [line[1][1] for line in lines]
                    boxes = [line[0] for line in lines]
                    all_results.append({
                        "text": "\n".join(texts),
                        "boxes": boxes,
                        "confidences": confidences,
                        "details": lines,
                    })
                else:
                    all_results.append({"text": "", "boxes": [], "confidences": [], "details": []})
            print(f"    Batch {i//batch_size + 1}/{(len(tmp_paths) + batch_size - 1)//batch_size} done")

        for p in tmp_paths:
            os.unlink(p)
        return all_results

    def _run_easyocr(self, img_array) -> dict:
        results = self.engine.readtext(img_array)
        boxes = [r[0] for r in results]
        texts = [r[1] for r in results]
        confidences = [r[2] for r in results]
        return {
            "text": "\n".join(texts),
            "boxes": boxes,
            "confidences": confidences,
            "details": results,
        }

    def _run_paddleocr(self, img_array) -> dict:
        import tempfile, cv2, os
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
            cv2.imwrite(f.name, cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR))
            tmp_path = f.name
        results = self.engine.ocr(tmp_path)
        os.unlink(tmp_path)
        if not results or not results[0]:
            return {"text": "", "boxes": [], "confidences": [], "details": []}
        # PaddleOCR v3.4 returns OCRResult dict-like objects
        r = results[0]
        if hasattr(r, 'keys'):
            texts = r.get("rec_texts", r.get("rec_text", []))
            confidences = r.get("rec_scores", r.get("rec_score", []))
            boxes = r.get("dt_polys", r.get("dt_poly", []))
            if not texts:
                # Try to extract from json representation
                j = r.json if hasattr(r, 'json') else {}
                texts = j.get("rec_texts", [])
                confidences = j.get("rec_scores", [])
                boxes = j.get("dt_polys", [])
            return {
                "text": "\n".join(str(t) for t in texts),
                "boxes": list(boxes),
                "confidences": [float(c) for c in confidences],
                "details": r,
            }
        # Legacy format (list of [box, (text, conf)])
        boxes = [line[0] for line in r]
        texts = [line[1][0] for line in r]
        confidences = [line[1][1] for line in r]
        return {
            "text": "\n".join(texts),
            "boxes": boxes,
            "confidences": confidences,
            "details": r,
        }

    def _run_tesseract(self, image) -> dict:
        import pytesseract
        data = pytesseract.image_to_data(image, lang="chi_tra+eng", output_type=pytesseract.Output.DICT)
        texts, boxes, confidences = [], [], []
        for i, conf in enumerate(data["conf"]):
            if int(conf) > 0:
                texts.append(data["text"][i])
                boxes.append([data["left"][i], data["top"][i],
                              data["width"][i], data["height"][i]])
                confidences.append(int(conf) / 100.0)
        return {
            "text": " ".join(t for t in texts if t.strip()),
            "boxes": boxes,
            "confidences": confidences,
            "details": data,
        }
