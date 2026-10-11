"""The LLM behind the investigation. Bedrock in production; an offline stand-in so everything runs locally."""

import json
import re


class MockLLM:
    """No model at all: answers from the best-matching manual excerpt in the prompt. Good for wiring and tests."""

    _FIRST_EXCERPT = re.compile(r"^\[1\] (?P<where>[^\n]+)\n(?P<text>.*?)(?=\n\n\[2\]|\n\nRespond|\Z)", re.S | re.M)

    def invoke(self, system: str, prompt: str) -> str:
        match = self._FIRST_EXCERPT.search(prompt)
        if not match:
            return json.dumps({"probable_cause": "No manual section matched this defect.",
                               "recommended_fix": "Follow the standard escalation procedure.", "citations": []})
        text = " ".join(match.group("text").split())
        if len(text) > 400:  # cut at a sentence end, not mid-word
            text = text[: text.rfind(". ", 0, 400) + 1] or text[:400]
        return json.dumps({
            "probable_cause": f"Offline mode (LLM_PROVIDER=mock): closest manual section is {match.group('where')}.",
            "recommended_fix": text,
            "citations": [1],
        })


class BedrockLLM:
    def __init__(self, model_id: str, region: str):
        from langchain_aws import ChatBedrockConverse

        self._chat = ChatBedrockConverse(model=model_id, region_name=region, temperature=0, max_tokens=600)

    def invoke(self, system: str, prompt: str) -> str:
        from langchain_core.messages import HumanMessage, SystemMessage

        reply = self._chat.invoke([SystemMessage(content=system), HumanMessage(content=prompt)])
        if isinstance(reply.content, str):
            return reply.content
        return "".join(block.get("text", "") for block in reply.content if isinstance(block, dict))


def make_llm(settings):
    if settings.llm_provider == "bedrock":
        if not settings.bedrock_model_id:
            raise ValueError("LLM_PROVIDER=bedrock needs BEDROCK_MODEL_ID (a chat model enabled in your account)")
        return BedrockLLM(settings.bedrock_model_id, settings.aws_region)
    return MockLLM()
