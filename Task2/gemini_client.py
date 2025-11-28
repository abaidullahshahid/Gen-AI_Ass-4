import os
import json

GEMINI_KEY = os.environ.get("GEMINI_API_KEY")


class GeminiClient:
    def __init__(self, model: str = "models/text-bison-001"):
        # default to a text model; you can change to Gemini model name if available
        self.model = model
        if not GEMINI_KEY:
            raise RuntimeError("GEMINI_API_KEY not set in environment. Set it and retry.")
        try:
            import google.generativeai as genai
            genai.configure(api_key=GEMINI_KEY)
            self._client = genai
            self._use_lib = True
        except Exception:
            # library not available; will fall back to raw HTTP (user must provide endpoint)
            self._client = None
            self._use_lib = False

    def generate_text(self, prompt: str, temperature: float = 0.0, max_output_tokens: int = 512) -> str:
        if self._use_lib:
            # using google.generativeai library
            response = self._client.generate_text(model=self.model, prompt=prompt, temperature=temperature, max_output_tokens=max_output_tokens)
            # library response may vary; try to extract text
            if hasattr(response, "text"):
                return response.text
            try:
                return json.dumps(response)
            except Exception:
                return str(response)
        else:
            raise RuntimeError("google-generative-ai library not installed. Install it or implement HTTP fallback in `gemini_client.py`.")
