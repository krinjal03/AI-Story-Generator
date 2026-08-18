from __future__ import annotations

import json
import logging
import os
import re
from pathlib import Path
from typing import Any, Dict, List

from dotenv import load_dotenv
from google import genai

logger = logging.getLogger("ai_story_generator.story_analyzer")


class StoryAnalyzer:
    """Analyze story scripts and extract structured metadata using Gemini."""

    def __init__(self, model_name: str = "gemini-flash-latest") -> None:
        self.model_name = model_name
        self.logger = logger
        self.api_key = self._load_api_key()
        self.client = self._initialize_client()

    def _load_api_key(self) -> str:
        """Load the Gemini API key from the nearest .env file."""
        env_candidates = [
            Path(__file__).resolve().parents[2] / ".env",
            Path(__file__).resolve().parents[3] / ".env",
        ]

        for env_path in env_candidates:
            if env_path.exists():
                load_dotenv(env_path, override=False)
                self.logger.info("Loaded environment variables from %s", env_path)

        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key or not api_key.strip():
            raise ValueError("GEMINI_API_KEY is missing. Add it to the project .env file.")

        return api_key.strip()

    def _initialize_client(self) -> genai.Client:
        """Create and return the Google GenAI client."""
        try:
            client = genai.Client(api_key=self.api_key)
            self.logger.info("Initialized Google GenAI client for model: %s", self.model_name)
            return client
        except Exception as exc:  # pragma: no cover - defensive logging
            self.logger.exception("Failed to initialize Google GenAI client for model %s", self.model_name)
            raise RuntimeError("Unable to initialize Google GenAI client.") from exc

    def analyze_story(self, script: str) -> Dict[str, Any]:
        """Extract story metadata from a script in English, Hindi, or Hinglish."""
        if not isinstance(script, str):
            raise TypeError("script must be a string.")

        cleaned_script = script.strip()
        if not cleaned_script:
            raise ValueError("script cannot be empty.")

        prompt = self._build_prompt(cleaned_script)

        try:
            print("Using model:", self.model_name)
            response = self.client.models.generate_content(
                model=self.model_name,
                contents=prompt,
                config={
                    "temperature": 0.2
                },
            )
            raw_text = self._extract_response_text(response)
            parsed_payload = json.loads(raw_text)
            normalized_payload = self._normalize_payload(parsed_payload)
            return normalized_payload
            normalized_payload = self._normalize_payload(parsed_payload)
            self.logger.info("Story analysis completed successfully.")
            return normalized_payload
        except json.JSONDecodeError as exc:
            self.logger.exception("Gemini returned non-JSON output for story analysis.")
            raise ValueError("Gemini returned invalid JSON output.") from exc
        except Exception as exc:
            self.logger.exception("Failed to analyze story script.")
            raise RuntimeError("Story analysis failed.") from exc

    def _build_prompt(self, script: str) -> str:
        """Construct a strict prompt for multilingual story parsing."""
        return f"""
You are a precise story analysis engine. Read the script below and extract the requested metadata.

Requirements:
- Support English, Hindi, and Hinglish scripts.
- Return valid JSON only.
- Do not include markdown fences or commentary.
- Ensure the output is a single JSON object.

Expected JSON structure:
{{
  "title": "Generated Story",
  "characters": [
    {{
      "name": "Arjun",
      "description": "Brave boy"
    }}
  ],
  "locations": ["Forest"],
  "objects": ["Dragon"],
  "scenes": [
    {{
      "scene_number": 1,
      "summary": "Arjun enters forest and sees dragon"
    }}
  ]
}}

Rules:
- title: short, descriptive story title
- characters: array of objects with name and description
- locations: array of place names as strings
- objects: array of important objects or items as strings
- scenes: array of scene objects with integer scene_number and a concise summary
- If a field is unknown or not present, use an empty array or a sensible default.
- Keep values concise but meaningful.

Story script:
{script}
""".strip()

    @staticmethod
    def _extract_response_text(response: Any) -> str:
        """Safely extract a JSON string from the Google GenAI response object."""
        if hasattr(response, "parsed") and response.parsed is not None:
            return json.dumps(response.parsed)

        if hasattr(response, "text") and isinstance(response.text, str):
            text = response.text.strip()
            if text:
                return StoryAnalyzer._clean_json_text(text)

        candidates = getattr(response, "candidates", None)
        if candidates:
            candidate = candidates[0]
            content = getattr(candidate, "content", None)
            if content:
                parts = getattr(content, "parts", [])
                text_chunks: List[str] = []
                for part in parts:
                    text_value = getattr(part, "text", None)
                    if text_value:
                        text_chunks.append(str(text_value))
                if text_chunks:
                    merged = "".join(text_chunks).strip()
                    return StoryAnalyzer._clean_json_text(merged)

        text = str(response).strip()
        return StoryAnalyzer._clean_json_text(text)

    @staticmethod
    def _clean_json_text(raw_text: str) -> str:
        """Remove markdown fences and normalize JSON payloads."""
        cleaned = raw_text.strip()
        cleaned = re.sub(r"^```json\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"^```\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned, flags=re.IGNORECASE)
        return cleaned.strip()

    @staticmethod
    def _normalize_payload(payload: Any) -> Dict[str, Any]:
        """Validate and normalize the Gemini output into a stable structure."""
        if not isinstance(payload, dict):
            raise ValueError("Gemini response must be a JSON object.")

        title = payload.get("title")
        characters = payload.get("characters", [])
        locations = payload.get("locations", [])
        objects = payload.get("objects", [])
        scenes = payload.get("scenes", [])

        normalized_characters: List[Dict[str, str]] = []
        if isinstance(characters, list):
            for character in characters:
                if not isinstance(character, dict):
                    continue
                name = str(character.get("name", "")).strip()
                description = str(character.get("description", "")).strip()
                if name:
                    normalized_characters.append({
                        "name": name,
                        "description": description,
                    })

        normalized_locations: List[str] = []
        if isinstance(locations, list):
            for location in locations:
                if location is not None:
                    normalized_locations.append(str(location).strip())
        normalized_locations = [loc for loc in normalized_locations if loc]

        normalized_objects: List[str] = []
        if isinstance(objects, list):
            for obj in objects:
                if obj is not None:
                    normalized_objects.append(str(obj).strip())
        normalized_objects = [obj for obj in normalized_objects if obj]

        normalized_scenes: List[Dict[str, Any]] = []
        if isinstance(scenes, list):
            for scene in scenes:
                if not isinstance(scene, dict):
                    continue
                scene_number = scene.get("scene_number")
                summary = str(scene.get("summary", "")).strip()
                try:
                    scene_number_int = int(scene_number)
                except (TypeError, ValueError):
                    scene_number_int = len(normalized_scenes) + 1
                if summary:
                    normalized_scenes.append({
                        "scene_number": scene_number_int,
                        "summary": summary,
                    })

        return {
            "title": str(title).strip() if title is not None else "Generated Story",
            "characters": normalized_characters,
            "locations": normalized_locations,
            "objects": normalized_objects,
            "scenes": normalized_scenes,
        }


__all__ = ["StoryAnalyzer"]
