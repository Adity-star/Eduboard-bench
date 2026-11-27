import json
import os

from google import genai

from .judge import BaseJudge, JudgeResult


class GeminiJudge(BaseJudge):
    """LLM judge using Google Gemini."""

    provider_name = "gemini"

    def __init__(
        self,
        model: str = "gemini-2.5-flash",
        api_key: str | None = None,
    ) -> None:
        self.model_name = model
        self.api_key = api_key or os.getenv("GEMINI_API_KEY")

        if not self.api_key:
            raise ValueError(
                "GEMINI_API_KEY is required to use GeminiJudge."
            )

        self.client = genai.Client(api_key=self.api_key)

    def evaluate(
        self,
        prompt: str,
        expected_steps: list[str],
        expected_draw_order: list[str],
        recognized_frame_text: list[str],
    ) -> JudgeResult:
        system_instruction = """
You are an expert educational-video evaluator.

You will receive:
1. A teaching prompt.
2. Expected teaching steps.
3. Expected drawing order.
4. OCR text extracted from frames, in chronological order.

Your task:
- Determine which expected teaching steps were completed.
- Identify missing steps.
- Infer the observed drawing order from the OCR evidence.
- Compare it with the expected drawing order.
- Score instruction following and stroke-order adherence from 0 to 100.
- Be strict, factual, and conservative.
- Do not invent steps that are not supported by OCR evidence.

Return only valid JSON.
"""

        user_prompt = f"""
TEACHING PROMPT:
{prompt}

EXPECTED TEACHING STEPS:
{json.dumps(expected_steps, ensure_ascii=False)}

EXPECTED DRAWING ORDER:
{json.dumps(expected_draw_order, ensure_ascii=False)}

OCR TEXT BY FRAME:
{json.dumps(recognized_frame_text, ensure_ascii=False)}

Return JSON with this exact structure:
{{
  "instruction_following_score": 0-100,
  "stroke_order_score": 0-100,
  "completed_steps": [],
  "missing_steps": [],
  "observed_draw_order": [],
  "order_issues": [],
  "explanation": ""
}}
"""

        response = self.client.models.generate_content(
            model=self.model_name,
            contents=user_prompt,
            config={
                "system_instruction": system_instruction,
                "response_mime_type": "application/json",
            },
        )

        raw_text = response.text or "{}"
        parsed = json.loads(raw_text)

        return JudgeResult.model_validate(parsed)