from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Dict, List

from app.core.llm import LLMClient, Message
from app.core.llm import PromptRenderer


@dataclass(frozen=True)
class GeneratedAnswer:
    answer: str
    inline_citations: List[str]
    grounding_warnings: List[str]


class LLMGenerator:
    """Generates grounded answers using assembled context and citations."""

    def __init__(self, llm_client: LLMClient, prompt_renderer: PromptRenderer) -> None:
        self._llm = llm_client
        self._renderer = prompt_renderer

    def _fix_common_json_issues(self, content: str) -> str:
        """Fix common JSON formatting issues in LLM responses."""
        import re

        # Fix unescaped quotes in the answer field
        # Look for "answer": "..." and fix quotes within the content
        answer_pattern = r'"answer":\s*"([^"]*(?:\\.[^"]*)*)"'
        match = re.search(answer_pattern, content)

        if match:
            answer_content = match.group(1)
            # Escape any unescaped quotes in the answer content
            fixed_answer = answer_content.replace('"', '\\"')
            # Replace the original answer with the fixed one
            content = content.replace(match.group(0), f'"answer": "{fixed_answer}"')

        # Handle unterminated strings by finding the last complete sentence
        if '"answer":' in content and not content.strip().endswith('"'):
            # Find the start of the answer content
            answer_start = content.find('"answer": "') + len('"answer": "')
            answer_text = content[answer_start:]

            # Try to find a reasonable end point
            # Look for the last complete sentence before any trailing characters
            sentences = answer_text.split(". ")
            if len(sentences) > 1:
                # Take all but the last sentence and add proper closing
                complete_answer = ". ".join(sentences[:-1]) + "."
                # Escape quotes in the answer
                escaped_answer = complete_answer.replace('"', '\\"')
                # Replace the unterminated content
                content = content[:answer_start] + escaped_answer + '"'

        # Ensure proper JSON structure
        if not content.strip().endswith("}"):
            # Try to close the JSON properly
            if '"answer":' in content and '"inline_citations":' not in content:
                # Add missing fields
                content = content.rstrip() + '", "inline_citations": [], "grounding_warnings": []}'
            elif content.strip().endswith('"'):
                content = content.rstrip() + "}"

        return content

    def _format_answer_text(self, answer: str) -> str:
        """Convert JSON array answers to readable text format."""
        import re

        # Check if answer looks like a JSON array
        if answer.strip().startswith("[") and answer.strip().endswith("]"):
            try:
                # Parse the JSON array
                products = json.loads(answer)

                if isinstance(products, list) and len(products) > 0:
                    # Format as readable text
                    formatted_lines = []
                    for i, product in enumerate(products, 1):
                        if isinstance(product, dict):
                            name = product.get("name", f"Product {i}")
                            price = product.get("price", "Price not available")
                            material = product.get("material", "Material not specified")
                            colors = product.get("colors", "Colors not specified")
                            suitable_for = product.get(
                                "suitable_for", "Suitable for various spaces"
                            )

                            formatted_lines.append(f"{i}. **{name}**")
                            formatted_lines.append(f"   - **Price**: {price}")
                            formatted_lines.append(f"   - **Material**: {material}")
                            formatted_lines.append(f"   - **Colors**: {colors}")
                            formatted_lines.append(f"   - **Suitable for**: {suitable_for}")
                            formatted_lines.append("")  # Empty line between products

                    return "\n".join(formatted_lines).strip()

            except (json.JSONDecodeError, ValueError, TypeError):
                # If parsing fails, return original answer
                pass

        # Check if answer contains JSON-like structure with product data
        if '"name":' in answer and '"price":' in answer:
            try:
                # Try to extract product information using regex
                products = []
                # Find all product blocks
                product_pattern = r'\{[^}]*"name":\s*"([^"]+)"[^}]*"price":\s*"([^"]+)"[^}]*"material":\s*"([^"]+)"[^}]*"colors":\s*"([^"]+)"[^}]*"suitable_for":\s*"([^"]+)"[^}]*\}'
                matches = re.findall(product_pattern, answer)

                if matches:
                    formatted_lines = []
                    for i, (name, price, material, colors, suitable_for) in enumerate(matches, 1):
                        formatted_lines.append(f"{i}. **{name}**")
                        formatted_lines.append(f"   - **Price**: {price}")
                        formatted_lines.append(f"   - **Material**: {material}")
                        formatted_lines.append(f"   - **Colors**: {colors}")
                        formatted_lines.append(f"   - **Suitable for**: {suitable_for}")
                        formatted_lines.append("")

                    return "\n".join(formatted_lines).strip()

            except Exception:
                # If regex extraction fails, return original answer
                pass

        # Return original answer if no formatting needed
        return answer

    def generate(
        self,
        *,
        assembled_context: str,
        query: str,
        blogs: List[Dict[str, Any]],
        products: List[Dict[str, Any]],
        style: str = "advice",
        enforce_json: bool = False,
        max_tokens: int | None = 400,
        temperature: float = 0.4,
    ) -> GeneratedAnswer:
        spec = self._renderer.load("agents", "generator", "v1")
        context = {
            "context": assembled_context,
            "query": query,
            "blogs": blogs,
            "products": products,
            "style": style,
        }
        rendered = self._renderer.render(spec, context)

        messages = [
            Message(role="system", content=rendered.system),
            Message(role="user", content=rendered.user),
        ]
        if enforce_json:
            resp = self._llm.chat(
                messages,
                temperature=temperature,
                max_tokens=max_tokens,
                response_format={"type": "json_object"},
            )
            content = resp["message"]["content"]

            # Pre-process content to fix common JSON issues
            content = self._fix_common_json_issues(content)

            try:
                data = json.loads(content)
                answer = str(data.get("answer", ""))

                # Check if answer is a JSON array and convert to readable text
                answer = self._format_answer_text(answer)

                return GeneratedAnswer(
                    answer=answer,
                    inline_citations=[str(x) for x in data.get("inline_citations", [])],
                    grounding_warnings=[str(x) for x in data.get("grounding_warnings", [])],
                )
            except (json.JSONDecodeError, KeyError, ValueError) as exc:
                # If JSON parsing fails, try to extract answer from malformed JSON
                print(f"Warning: Failed to parse generator JSON: {exc}")
                print(f"Raw content: {content[:500]}...")  # Truncate for readability

                # Try to extract answer from malformed JSON using multiple strategies
                import re

                # Strategy 1: Look for "answer": "..." pattern
                answer_match = re.search(r'"answer":\s*"([^"]*(?:\\.[^"]*)*)"', content)
                if answer_match:
                    answer = answer_match.group(1).replace('\\"', '"').replace("\\n", "\n")
                    answer = self._format_answer_text(answer)
                    return GeneratedAnswer(
                        answer=answer, inline_citations=[], grounding_warnings=[]
                    )

                # Strategy 2: Look for "answer": "..." with unterminated string
                answer_match = re.search(r'"answer":\s*"([^"]*(?:\\.[^"]*)*)', content)
                if answer_match:
                    answer = answer_match.group(1).replace('\\"', '"').replace("\\n", "\n")
                    answer = self._format_answer_text(answer)
                    return GeneratedAnswer(
                        answer=answer, inline_citations=[], grounding_warnings=[]
                    )

                # Strategy 3: Look for any text after "answer":
                answer_match = re.search(r'"answer":\s*"([^"]*)', content)
                if answer_match:
                    answer = answer_match.group(1).replace('\\"', '"').replace("\\n", "\n")
                    answer = self._format_answer_text(answer)
                    return GeneratedAnswer(
                        answer=answer, inline_citations=[], grounding_warnings=[]
                    )

                # Strategy 4: Extract everything between first { and last } as plain text
                if content.strip().startswith("{"):
                    # Remove JSON structure and return as plain text
                    plain_text = re.sub(r'^\s*\{\s*"answer":\s*"', "", content)
                    plain_text = re.sub(r'"\s*\}.*$', "", plain_text)
                    plain_text = plain_text.replace('\\"', '"').replace("\\n", "\n")
                    plain_text = self._format_answer_text(plain_text)
                    return GeneratedAnswer(
                        answer=plain_text, inline_citations=[], grounding_warnings=[]
                    )

                # Strategy 5: Handle unterminated JSON by finding the last complete sentence
                if '"answer":' in content:
                    # Extract everything after "answer": "
                    answer_start = content.find('"answer": "') + len('"answer": "')
                    answer_text = content[answer_start:]
                    # Try to find a reasonable end point (last complete sentence)
                    sentences = answer_text.split(". ")
                    if len(sentences) > 1:
                        # Take all but the last sentence (which might be incomplete)
                        complete_answer = ". ".join(sentences[:-1]) + "."
                        complete_answer = self._format_answer_text(complete_answer)
                        return GeneratedAnswer(
                            answer=complete_answer, inline_citations=[], grounding_warnings=[]
                        )

                # Fallback: return the raw content as answer
                formatted_content = self._format_answer_text(content)
                return GeneratedAnswer(
                    answer=formatted_content, inline_citations=[], grounding_warnings=[]
                )
        else:
            # Fast path: free-form text with minimal structure; citations expected inline.
            resp = self._llm.chat(messages, temperature=temperature, max_tokens=max_tokens)
            content = resp["message"]["content"] or ""
            return GeneratedAnswer(answer=content, inline_citations=[], grounding_warnings=[])
