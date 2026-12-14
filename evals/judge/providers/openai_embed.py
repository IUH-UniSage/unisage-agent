"""OpenAI embeddings for answer_relevancy, next to a judge on another endpoint (e.g. Qwen).

The `openai_compat` adapter reads one endpoint (`JUDGE_OPENAI_*`), so a Qwen judge cannot also
embed with OpenAI through it. This adapter is the same client on its own settings:

    JUDGE_EMBED_OPENAI_BASE_URL   default https://api.openai.com/v1
    JUDGE_EMBED_OPENAI_API_KEYS   comma separated (required)
    JUDGE_EMBED_OPENAI_MODEL      default text-embedding-3-small

Pick it with JUDGE_EMBEDDING_PROVIDER=openai_embed (or --embedding-provider openai_embed).
"""

from collections.abc import Mapping

from evals.judge.providers.base import MissingSetting, Models, Options, split_keys
from evals.judge.providers.openai_compat import OpenAICompatAdapter

BASE_URL_ENV = "JUDGE_EMBED_OPENAI_BASE_URL"
KEYS_ENV = "JUDGE_EMBED_OPENAI_API_KEYS"
MODEL_ENV = "JUDGE_EMBED_OPENAI_MODEL"
DEFAULT_BASE_URL = "https://api.openai.com/v1"
DEFAULT_MODEL = "text-embedding-3-small"


class OpenAIEmbeddingAdapter(OpenAICompatAdapter):
    name = "openai_embed"

    @classmethod
    def default_models(cls, env: Mapping[str, str]) -> Models:
        return Models(
            judge="", fallback=None, embedding=env.get(MODEL_ENV, "").strip() or DEFAULT_MODEL
        )

    @classmethod
    def from_env(cls, env: Mapping[str, str], options: Options) -> "OpenAIEmbeddingAdapter":
        keys = split_keys(env.get(KEYS_ENV))
        if not keys:
            raise MissingSetting(cls.name, [KEYS_ENV])
        base_url = env.get(BASE_URL_ENV, "").strip() or DEFAULT_BASE_URL
        return cls(base_url, keys, options)
