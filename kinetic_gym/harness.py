"""prime-agent that declares the model's input media.

verifiers declares every model to prime-agent as text + image, so a text-only model is sent images it cannot read and
told it can view them. Drop this for prime-agent once verifiers has the setting (PrimeIntellect-ai/verifiers#3534).
"""

import json
from typing import Literal

from pydantic import Field
from verifiers.v1.acp import ACPHarness
from verifiers.v1.harnesses.prime_agent.harness import PrimeAgentHarness, PrimeAgentHarnessConfig


class KineticGymHarnessConfig(PrimeAgentHarnessConfig):
    model_input: list[Literal["text", "image", "video"]] = Field(default_factory=lambda: ["text", "image"])
    """The media the model accepts, written as its `input` in prime-agent's models.json. ["text"] makes prime-agent
    send the model no image parts and tells it that it cannot view images."""


# verifiers reads a harness's config type from its generic bases, so the subclass rebinds it there.
class KineticGymHarness(PrimeAgentHarness, ACPHarness[KineticGymHarnessConfig]):
    async def prepare_acp(self, ctx, trace, runtime, endpoint, secret, mcp_urls, data):
        config = await super().prepare_acp(ctx, trace, runtime, endpoint, secret, mcp_urls, data)
        path = f"{self._root(trace)}/agent/models.json"
        models = json.loads(await runtime.read(path))
        for provider in models["providers"].values():
            for model in provider["models"]:
                model["input"] = self.config.model_input
        await runtime.write(path, json.dumps(models).encode())
        secured = await runtime.run(["chmod", "600", path], {})
        if secured.exit_code != 0:
            raise RuntimeError(f"prime-agent model config chmod failed: {secured.stderr.strip()[-500:]}")
        return config
