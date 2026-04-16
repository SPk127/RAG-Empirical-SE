import requests
import json
from openai import OpenAI
import httpx
import time

class Generator:
    """
    A unified LLM generator that manages multiple provider and model configurations.
    """
    def __init__(self, llm_providers_config: dict, llm_models_config: dict):
        """
        Initialize the Generator with provider and model configurations.

        Args:
            llm_providers_config (dict): llm_providers section from config.
            llm_models_config (dict): llm_models section from config.
        """
        self.providers = llm_providers_config
        self.models = llm_models_config

    def generate(self, model_key: str, prompt: str, api_key_names: list = None) -> str:
        """
        Call the appropriate API for the given model key and return the generated text.
        Supports a list of API key names; automatically falls back to the next key on failure.

        Args:
            model_key (str): Key name defined in llm_models config.
            prompt (str): Full prompt string to send to the model.
            api_key_names (list): List of API key name strings, e.g. ['api_key_1', 'api_key_2'].

        Returns:
            str: The generated text response from the model.
            dict: Error info dict if all retries fail.
        """
        # 1. Look up model config
        if model_key not in self.models:
            raise ValueError(f"Model '{model_key}' not found in config.")
        model_config = self.models[model_key]
        provider_name = model_config['provider']
        model_identifier = model_config['model_identifier']

        # 2. Look up provider config
        if provider_name not in self.providers:
            raise ValueError(f"Provider '{provider_name}' for model '{model_key}' not found in config.")
        provider_config = self.providers[provider_name]
        api_url = provider_config['api_url']

        # 3. Handle providers that need no API key (Ollama)
        if provider_name == "ollama":
            return self._call_ollama(api_url, model_identifier, prompt)

        # 4. Handle providers that require an API key (with fallback)
        if provider_name in ["siliconflow", "xty"]:
            result, last_error_response = None, None
            
            # Try each key in the list
            for key_name in api_key_names:
                api_key = provider_config.get(key_name)
                if not api_key:
                    continue
                
                if provider_name == "siliconflow":
                    result = self._call_siliconflow(api_url, model_identifier, api_key, prompt)
                elif provider_name == "xty":
                    result = self._call_xty(api_url, model_identifier, api_key, prompt)
                
                # If result is a string, the call succeeded — return it
                if isinstance(result, str):
                    return result

                last_error_response = result
                print(f"Key '{key_name}' failed: {result.get('msg', 'Unknown')}. Retrying in 5s...")
                time.sleep(5)
                
            # All keys exhausted
            print(f"All API keys for provider '{provider_name}' failed.")
            
            if last_error_response:
                return last_error_response
            else:
                return {"error": True, "msg": f"All keys in {api_key_names} are invalid or missing."}
        else:
            raise ValueError(f"Unsupported provider: {provider_name}")

    def _call_ollama(self, url: str, model_id: str, prompt: str) -> str:
        """Call the Ollama API."""
        try:
            payload = {"model": model_id, "prompt": prompt, "stream": False, "options": {"temperature": 0.0}}
            response = requests.post(url, json=payload).json()
            if 'error' in response:
                error_msg = response['error']
                return {"error": True, "msg": error_msg}
            return response.get('response', '')
        except Exception as e:
            print(f"Ollama API call failed ({model_id}): {e}")
            return ""

    def _call_siliconflow(self, url: str, model_id: str, api_key: str, prompt: str) -> str:
        """Call the SiliconFlow API."""
        try:
            payload = {
                "model": model_id, "stream": False, "max_tokens": 2048, "temperature": 0,
                "messages": [{"role": "user", "content": prompt}]
            }
            headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
            response = requests.post(url, json=payload, headers=headers)
            response.raise_for_status()
            ans = response.json()
            return ans['choices'][0]['message']['content'].strip()

        except Exception as e:
            return {"error": True, "msg": str(e)}
        
    def _call_xty(self, base_url: str, model_id: str, api_key: str, prompt: str) -> str:
        """Call the xty API endpoint."""
        try:
            client = OpenAI(
                base_url=base_url,
                api_key=api_key,
                http_client=httpx.Client(
                    base_url=base_url,
                    follow_redirects=True,
                ),
            )

            completion = client.chat.completions.create(
                model=model_id,
                messages=[{"role": "user", "content": prompt}]
            )
            return completion.choices[0].message.content.strip()

        except Exception as e:
            return {"error": True, "msg": str(e)}