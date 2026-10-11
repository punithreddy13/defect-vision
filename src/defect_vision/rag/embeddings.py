"""Text -> vectors. Titan Embeddings on Bedrock in production; a hashing embedder offline.

The hashing embedder is keyword matching dressed up as vectors. It lets the whole flow run and be tested
without AWS, but it does not understand synonyms the way Titan does."""

import json
import re
import zlib

import numpy as np

_TOKEN = re.compile(r"[a-z0-9]+")
_STOPWORDS = {"a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "if", "in", "is", "it", "of",
              "on", "or", "the", "this", "to", "with", "any", "can", "not", "no", "that", "than"}


def _singular(word: str) -> str:
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
        return word[:-1]
    return word


def _tokens(text: str) -> list[str]:
    words = (_singular(w) for w in _TOKEN.findall(text.lower().replace("_", " ")))
    return [w for w in words if w not in _STOPWORDS]


def _normalize(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.where(norms == 0, 1, norms)


class HashEmbeddings:
    def __init__(self, dim: int = 1024):
        self.dim = dim

    def embed(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for token in _tokens(text):
                out[row, zlib.crc32(token.encode()) % self.dim] += 1.0
        return _normalize(np.log1p(out))


class TitanEmbeddings:
    def __init__(self, model_id: str, region: str):
        import boto3

        self.model_id = model_id
        self._client = boto3.client("bedrock-runtime", region_name=region)

    def embed(self, texts: list[str]) -> np.ndarray:
        vectors = []
        for text in texts:
            response = self._client.invoke_model(
                modelId=self.model_id,
                body=json.dumps({"inputText": text[:8000]}),
                contentType="application/json",
                accept="application/json",
            )
            vectors.append(json.loads(response["body"].read())["embedding"])
        return _normalize(np.asarray(vectors, dtype=np.float32))


def make_embeddings(settings):
    if settings.embeddings_provider == "titan":
        return TitanEmbeddings(settings.titan_embed_model_id, settings.aws_region)
    return HashEmbeddings()
