from ollama import Client
from ai.base import AIPlatform
import logging

class Ollama(AIPlatform):
    def __init__(self, model: str = "mistral"):
        self.model = model
        self.client = Client()
        logging.info(f"Model: {self.model}")

    def chat(self, prompt: str) -> str:
        try:
            logging.info(f"Prompt content: {prompt}")
            messages = [
                {"role": "user", "content": prompt}
            ]

            response_data = self.client.chat(model=self.model, messages=messages, stream=False)
            logging.info("Got response from Ollama")

            return response_data.get("message", {}).get("content", "Error: No response content")
        except Exception as e:
            logging.error(f"Error calling Ollama: {e}")
            return f"Error: An error occurred while generating the response: {e}"