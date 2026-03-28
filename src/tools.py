import os
import base64
import requests
from langchain.tools import tool
from openai import OpenAI
from openai import AuthenticationError, PermissionDeniedError, APIStatusError
from io import BytesIO
from typing import List, Optional
import logging
logging.basicConfig(level=logging.INFO)

logging.info("Extracting ingredients from image...")

GITHUB_MODELS_BASE_URL = os.getenv("GITHUB_MODELS_BASE_URL", "https://models.inference.ai.azure.com")


def _parse_model_candidates(primary_var: str, list_var: str, defaults: List[str]) -> List[str]:
    primary = os.getenv(primary_var, "").strip()
    candidates: List[str] = []
    if primary:
        candidates.append(primary)

    list_value = os.getenv(list_var, "").strip()
    if list_value:
        candidates.extend([item.strip() for item in list_value.split(",") if item.strip()])

    candidates.extend(defaults)

    # Keep order while removing duplicates.
    seen = set()
    ordered: List[str] = []
    for model_name in candidates:
        if model_name not in seen:
            seen.add(model_name)
            ordered.append(model_name)
    return ordered


VISION_MODEL_CANDIDATES = _parse_model_candidates(
    "GITHUB_MODELS_VISION_MODEL",
    "GITHUB_MODELS_VISION_MODELS",
    ["gpt-4o-mini", "gpt-4.1-mini", "openai/gpt-4o-mini"],
)
TEXT_MODEL_CANDIDATES = _parse_model_candidates(
    "GITHUB_MODELS_TEXT_MODEL",
    "GITHUB_MODELS_TEXT_MODELS",
    ["gpt-4o-mini", "gpt-4.1-mini", "openai/gpt-4.1-mini"],
)


def _get_github_models_client() -> OpenAI:
    token = os.getenv("GITHUB_TOKEN")
    if not token:
        raise RuntimeError(
            "Missing GITHUB_TOKEN. Create a fine-grained GitHub token with GitHub Models access and set it as environment variable GITHUB_TOKEN."
        )

    return OpenAI(base_url=GITHUB_MODELS_BASE_URL, api_key=token)


def _chat_with_github_models(messages: List[dict], model_candidates: List[str], max_tokens: int) -> str:
    client = _get_github_models_client()
    last_error = None

    if not model_candidates:
        raise RuntimeError("No candidate models configured for GitHub Models request.")

    for model_id in model_candidates:
        try:
            response = client.chat.completions.create(
                model=model_id,
                messages=messages,
                max_tokens=max_tokens,
            )
        except AuthenticationError as exc:
            raise RuntimeError(
                "GitHub Models authentication failed (401). Verify GITHUB_TOKEN is valid and not expired."
            ) from exc
        except PermissionDeniedError as exc:
            raise RuntimeError(
                "GitHub Models permission denied (403). Your fine-grained token likely lacks Models access. Grant Models permission and retry."
            ) from exc
        except APIStatusError as exc:
            status_code = getattr(exc, "status_code", "unknown")
            response_text = ""
            if getattr(exc, "response", None) is not None:
                try:
                    response_text = exc.response.text
                except Exception:
                    response_text = ""

            # Model-specific 400 errors are common across providers; try next candidate model.
            if status_code == 400:
                last_error = (
                    f"Model '{model_id}' returned 400 Bad Request. "
                    f"Response: {response_text[:500]}"
                )
                continue

            raise RuntimeError(
                f"GitHub Models request failed with status {status_code}. Check token scope, model availability, and request payload."
            ) from exc
        except Exception as exc:
            raise RuntimeError(f"GitHub Models request failed: {exc}") from exc

        if not response.choices:
            raise RuntimeError(f"GitHub Models returned no choices for model '{model_id}'.")

        content = response.choices[0].message.content
        if not content:
            raise RuntimeError(f"GitHub Models returned empty content for model '{model_id}'.")

        return content

    tried = ", ".join(model_candidates)
    raise RuntimeError(
        "GitHub Models request failed for all candidate models. "
        f"Tried: [{tried}]. Last error: {last_error or 'unknown'}"
    )


class ExtractIngredientsTool():
    @tool("Extract ingredients")
    def extract_ingredient(image_input: str):
        """
        Extract ingredients from a food item image.
        
        :param image_input: The image file path (local) or URL (remote).
        :return: A list of ingredients extracted from the image.
        """
        if image_input.startswith("http"):  # Check if input is a URL
            # Download the image from the URL
            response = requests.get(image_input)
            response.raise_for_status()
            image_bytes = BytesIO(response.content)
        else:
            # Open the local image file in binary mode
            if not os.path.isfile(image_input):
                raise FileNotFoundError(f"No file found at path: {image_input}")
            with open(image_input, "rb") as file:
                image_bytes = BytesIO(file.read())

        # Encode the image to a base64 string
        encoded_image = base64.b64encode(image_bytes.read()).decode("utf-8")

        response_text = _chat_with_github_models(
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Extract ingredients from the food item image"},
                        {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + encoded_image}}
                    ],
                }
            ],
            model_candidates=VISION_MODEL_CANDIDATES,
            max_tokens=300,
        )

        return response_text


class FilterIngredientsTool:
    @tool("Filter ingredients")
    def filter_ingredients(raw_ingredients: str) -> List[str]:
        """
        Processes the raw ingredient data and filters out non-food items or noise.
        
        :param raw_ingredients: Raw ingredients as a string.
        :return: A list of cleaned and relevant ingredients.
        """
        # Example implementation: parse the raw ingredients string into a list
        # This can be enhanced with more sophisticated parsing as needed
        ingredients = [ingredient.strip().lower() for ingredient in raw_ingredients.split(',') if ingredient.strip()]
        return ingredients

class DietaryFilterTool:
    @tool("Filter based on dietary restrictions")
    def filter_based_on_restrictions(ingredients: List[str], dietary_restrictions: Optional[str] = None) -> List[str]:
        """
        Uses an LLM model to filter ingredients based on dietary restrictions.

        :param ingredients: List of ingredients.
        :param dietary_restrictions: Dietary restrictions (e.g., vegan, gluten-free). Defaults to None.
        :return: Filtered list of ingredients that comply with the dietary restrictions.
        """
        # If no dietary restrictions are provided, return the original ingredients
        if not dietary_restrictions:
            return ingredients

        # Create a prompt for the LLM to filter ingredients
        prompt = f"""
        You are an AI nutritionist specialized in dietary restrictions. 
        Given the following list of ingredients: {', '.join(ingredients)}, 
        and the dietary restriction: {dietary_restrictions}, 
        remove any ingredient that does not comply with this restriction. 
        Return only the compliant ingredients as a comma-separated list with no additional commentary.
        """

        response_text = _chat_with_github_models(
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt}
                    ],
                }
            ],
            model_candidates=TEXT_MODEL_CANDIDATES,
            max_tokens=150,
        )

        # Parse the response to return the filtered list
        filtered = response_text.strip().lower()
        filtered_list = [item.strip() for item in filtered.split(',') if item.strip()]
        return filtered_list

    
class NutrientAnalysisTool():
    @tool("Analyze nutritional values and calories of the dish from uploaded image")
    def analyze_image(image_input: str):
        """
        Provide a detailed nutrient breakdown and estimate the total calories of all ingredients from the uploaded image.
        
        :param image_input: The image file path (local) or URL (remote).
        :return: A string with nutrient breakdown (protein, carbs, fat, etc.) and estimated calorie information.
        """
        if image_input.startswith("http"):  # Check if input is a URL
            # Download the image from the URL
            response = requests.get(image_input)
            response.raise_for_status()
            image_bytes = BytesIO(response.content)
        else:
            # Open the local image file in binary mode
            if not os.path.isfile(image_input):
                raise FileNotFoundError(f"No file found at path: {image_input}")
            with open(image_input, "rb") as file:
                image_bytes = BytesIO(file.read())

        # Encode the image to a base64 string
        encoded_image = base64.b64encode(image_bytes.read()).decode("utf-8")

        # Assistant prompt (can be customized)
        assistant_prompt = """
            You are an expert nutritionist. Your task is to analyze the food items displayed in the image and provide a detailed nutritional assessment using the following format:
        1. **Identification**: List each identified food item clearly, one per line.
        2. **Portion Size & Calorie Estimation**: For each identified food item, specify the portion size and provide an estimated number of calories. Use bullet points with the following structure:
        - **[Food Item]**: [Portion Size], [Number of Calories] calories
        Example:
        *   **Salmon**: 6 ounces, 210 calories
        *   **Asparagus**: 3 spears, 25 calories
        3. **Total Calories**: Provide the total number of calories for all food items.
        Example:
        Total Calories: [Number of Calories]
        4. **Nutrient Breakdown**: Include a breakdown of key nutrients such as **Protein**, **Carbohydrates**, **Fats**, **Vitamins**, and **Minerals**. Use bullet points, and for each nutrient provide details about the contribution of each food item.
        Example:
        *   **Protein**: Salmon (35g), Asparagus (3g), Tomatoes (1g) = [Total Protein]
        5. **Health Evaluation**: Evaluate the healthiness of the meal in one paragraph.
        6. **Disclaimer**: Include the following exact text as a disclaimer:
        The nutritional information and calorie estimates provided are approximate and are based on general food data. 
        Actual values may vary depending on factors such as portion size, specific ingredients, preparation methods, and individual variations. 
        For precise dietary advice or medical guidance, consult a qualified nutritionist or healthcare provider.
        Format your response exactly like the template above to ensure consistency.
        """
        response_text = _chat_with_github_models(
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": assistant_prompt},
                        {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + encoded_image}}
                    ],
                }
            ],
            model_candidates=VISION_MODEL_CANDIDATES,
            max_tokens=300,
        )

        return response_text
