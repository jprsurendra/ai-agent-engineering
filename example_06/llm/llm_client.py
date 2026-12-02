"""
llm_client.py: sends prompts to the LLM and returns its text reply.

(Same as example 05.)
    send_prompt() can also receive the recent conversation, so the LLM
    understands follow-up messages such as "and when will it arrive?".
"""
from openai import OpenAI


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

    def send_prompt(self, system_prompt: str, user_message: str, temperature: float = 0.0,
                    conversation_history: list[dict] | None = None) -> str:
        """
        Send one request to the LLM and return its reply as plain text.

        system_prompt        : instructions that tell the LLM HOW to behave
        user_message         : the current message or data
        temperature          : 0.0 = same answer every time (good for decisions),
                               higher = more varied wording (good for final answers)
        conversation_history : earlier messages, e.g.
                               [{"role": "user", "content": "..."},
                                {"role": "assistant", "content": "..."}]
                               They go BETWEEN the system prompt and the current message.
        """
        messages = [{"role": "system", "content": system_prompt}]
        messages += conversation_history or []
        messages.append({"role": "user", "content": user_message})

        response = self.openai_client.chat.completions.create(
            model=self.model_name,
            temperature=temperature,
            messages=messages,
        )
        reply_text = response.choices[0].message.content or ""  # content can be None
        return reply_text.strip()
