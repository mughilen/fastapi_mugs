import os
import json
from ai.base import AIPlatform
import google.generativeai as genai
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)


class Gemini(AIPlatform):
    def __init__(self, api_key: str, system_prompt: str = None):
        """
        Initializes the Gemini AI Platform with API key and optional system prompt.
        """
        self.api_key = api_key
        self.system_prompt = system_prompt
        genai.configure(api_key=self.api_key)
        self.model = genai.GenerativeModel("gemini-2.5-flash-preview-05-20")

    def chat(self, prompt: str, dataset_path: str = None) -> str:
        """
        Sends a prompt to the Gemini model and returns the response.

        Args:
            prompt: The user-specific prompt text.
            dataset_path: Optional path to a JSON file containing the dataset.

        Returns:
            The AI's response as a string.
        """
        full_prompt = prompt

        if self.system_prompt:
            full_prompt = f"{self.system_prompt}\n\n{full_prompt}"

        # If a dataset path is provided, load the data and add it to the prompt.
        if dataset_path:
            try:
                with open(dataset_path, 'r', encoding='utf-8') as f:
                    dataset = json.load(f)

                # Format the dataset for the prompt
                dataset_str = json.dumps(dataset, indent=2)
                full_prompt = f"{full_prompt}\n\nHere is the dataset you should use for recommendations:\n\n{dataset_str}"

                logging.info(f"Successfully loaded and added dataset from {dataset_path} to the prompt.")
            except FileNotFoundError:
                logging.error(f"Dataset file not found at {dataset_path}")
                return "Error: Dataset file not found. Please check the file path."
            except json.JSONDecodeError:
                logging.error(f"Error decoding JSON from {dataset_path}. Please check the file's format.")
                return "Error: Invalid JSON format in dataset file."
            except Exception as e:
                logging.error(f"An unexpected error occurred while processing the dataset: {e}")
                return "Error: An unexpected error occurred while processing the dataset."

        try:
            logging.info("Sending request to Gemini API...")
            response = self.model.generate_content(full_prompt)
            logging.info("Received response from Gemini API.")
            return response.text
        except Exception as e:
            logging.error(f"Error calling Gemini API: {e}")
            return f"Error: An error occurred while generating the response: {e}"