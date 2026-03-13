import google.generativeai as genai
from .base import AIPlatform
from dotenv import load_dotenv
import json
import re

load_dotenv()


class CivicModerator(AIPlatform):
    """
    Moderation layer for civic issue reporting apps.
    Detects:
    - ABUSIVE (vulgar/foul language)
    - IRRELEVANT (not a civic report)
    - LOW_QUALITY (too vague / unusable)
    - APPROVED (good to post)
    - UNSURE (admin review)
    """

    def __init__(self, api_key: str, system_prompt: str = None):
        self.api_key = api_key

        genai.configure(api_key=self.api_key)

        self.model = genai.GenerativeModel(
            "gemini-2.5-flash",
            system_instruction=system_prompt,
            generation_config={
                "temperature": 0,
                "top_p": 1,
                "top_k": 1,
                "response_mime_type": "application/json"
            }
        )

        # Very small quick filters (you can expand anytime)
        self.banned_words = [
            "fuck", "bitch", "asshole", "bastard", "motherfucker",
            "madarchod", "bhenchod", "mc", "bc", "chutiya", "gandu"
        ]

        self.irrelevant_phrases = [
            "hi", "hello", "good morning", "nice app", "test", "testing",
            "follow me", "subscribe", "like and share"
        ]

    def quick_check(self, text: str):
        """
        Returns final JSON output if clearly abusive/irrelevant.
        Else returns None and falls back to Gemini.
        """
        if not text or len(text.strip()) == 0:
            return {
                "label": "LOW_QUALITY",
                "confidence": 0.95,
                "reason": "Empty report",
                "safe_to_post": False,
                "suggested_rewrite": "Describe the issue, location, and what you observed.",
                "signals": ["empty_text"]
            }

        lower = text.lower().strip()

        # Detect vulgar words fast
        for w in self.banned_words:
            if re.search(rf"\b{re.escape(w)}\b", lower):
                return {
                    "label": "ABUSIVE",
                    "confidence": 0.98,
                    "reason": "Foul language detected",
                    "safe_to_post": False,
                    "suggested_rewrite": "Please report politely with issue details and location.",
                    "signals": ["foul_language"]
                }

        # Very short text = usually low quality
        if len(lower) < 10:
            return {
                "label": "LOW_QUALITY",
                "confidence": 0.85,
                "reason": "Too short to be a valid civic report",
                "safe_to_post": False,
                "suggested_rewrite": "Mention what happened, where it happened, and since when.",
                "signals": ["too_short"]
            }

        # Obvious irrelevant phrases
        if lower in self.irrelevant_phrases:
            return {
                "label": "IRRELEVANT",
                "confidence": 0.9,
                "reason": "Not a civic issue report",
                "safe_to_post": False,
                "suggested_rewrite": "Report a civic issue like garbage, water, roads, lights, or safety.",
                "signals": ["irrelevant_phrase"]
            }

        return None

    def chat(self, prompt: str):
        response = self.model.generate_content(prompt)
        output = "".join(p.text for p in response.candidates[0].content.parts)

        try:
            return json.loads(output)
        except Exception:
            raise ValueError(f"Model did not return valid JSON:\n{output}")

    def moderate(self, report_text: str):
        """
        Main function to use in your civic issue app.
        """
        quick = self.quick_check(report_text)
        if quick:
            return quick

        prompt = f"""
You are a civic issue report moderation system.

Your job:
1) Approve only genuine civic issue reports (roads, garbage, drainage, water, electricity, traffic, public safety, noise, street lights, potholes, illegal dumping).
2) Block ABUSIVE reports if vulgar/foul/harassing language is used.
3) Reject IRRELEVANT reports if user posts random content, promotions, memes, greetings.
4) Mark LOW_QUALITY if the report is vague or unusable (no issue context).
5) Use UNSURE only when truly unclear.

Return ONLY valid JSON in this exact schema:

{{
  "label": "APPROVED | ABUSIVE | IRRELEVANT | LOW_QUALITY | UNSURE",
  "confidence": 0.0,
  "reason": "short reason (max 15 words)",
  "safe_to_post": true,
  "suggested_rewrite": "rewrite the message politely with more civic details (or empty if approved)",
  "signals": ["short list of detected signals"]
}}

Rules:
- confidence between 0 and 1
- safe_to_post must be true only for APPROVED
- suggested_rewrite must be useful for LOW_QUALITY/IRRELEVANT/ABUSIVE
- If abusive, suggested_rewrite must remove all foul language.

User report:
{report_text}
"""
        return self.chat(prompt)
