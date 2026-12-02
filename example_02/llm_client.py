from openai import OpenAI

# ---------------------------------------------------------------------------
# PART 1: The LLM connection
# ---------------------------------------------------------------------------


class LLMClient:
    """
    Sends prompts to the LLM and returns its text reply.

    This class knows NOTHING about tools or agents. Keeping it separate means
    we can switch to another LLM provider by changing only this class.
    """

    def __init__(self, base_url: str, api_key: str, model_name: str):
        # OpenAI's Python library can talk to Ollama too, because Ollama
        # offers an OpenAI-compatible API at http://localhost:11434/v1
        self.openai_client = OpenAI(base_url=base_url, api_key=api_key)
        self.model_name = model_name

    def send_prompt(self, system_prompt: str, user_message: str, temperature: float = 0.0) -> str:
        """
        Send one request to the LLM and return its reply as plain text.

        system_prompt : instructions that tell the LLM HOW to behave
        user_message  : the actual question or data
        temperature   : 0.0 = same answer every time (good for decisions),
                        higher = more creative wording (good for final answers)
        """
        response = self.openai_client.chat.completions.create(
            model=self.model_name,
            temperature=temperature,
            messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_message},
                     ],
        )
        reply_text = response.choices[0].message.content or ""  # content can be None
        return reply_text.strip()