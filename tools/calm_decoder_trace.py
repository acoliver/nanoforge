import ast
import json
import random
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "studies/calm-decoder/source"


class Tensor:
    def __init__(self, value):
        self.value = np.asarray(value)

    @property
    def shape(self):
        return self.value.shape

    def __getitem__(self, key):
        return Tensor(self.value[key])

    def reshape(self, *shape):
        return Tensor(self.value.reshape(*shape))

    def item(self):
        return self.value.item()

    def tolist(self):
        return self.value.tolist()

    def __add__(self, other):
        value = other.value if isinstance(other, Tensor) else other
        return Tensor(self.value + value)

    def __len__(self):
        return len(self.value)


class MX:
    @staticmethod
    def array(value):
        return Tensor(value)

    @staticmethod
    def argmax(value, axis=None):
        return Tensor(np.argmax(value.value, axis=axis))

    @staticmethod
    def eval(*_values):
        return None


def logits(ids, vocab=128):
    out = np.full((1, len(ids), vocab), -100.0)
    for i, token in enumerate(ids):
        out[0, i, token] = 100.0
    return Tensor(out)




class ConceptMX(MX):
    int32 = np.int32

    @staticmethod
    def zeros(shape, dtype=None):
        return Tensor(np.zeros(shape, dtype=np.int32 if dtype is not None else float))

    @staticmethod
    def concatenate(values, axis=0):
        return Tensor(np.concatenate([value.value for value in values], axis=axis))

    @staticmethod
    def mean(value, axis=None):
        return Tensor(np.mean(value.value, axis=axis))

    @staticmethod
    def repeat(value, repeats, axis=None):
        return Tensor(np.repeat(value.value, repeats, axis=axis))


class IdentityLayer:
    def __call__(self, value, mask=None):
        return value


class ConceptEmbedding:
    def __call__(self, token_ids):
        return Tensor(np.zeros((*token_ids.shape, 2)))

    def as_linear(self, hidden):
        batch, length, _ = hidden.shape
        out = np.full((batch, length, 64), -10.0)
        for position in range(length):
            out[:, position, 20 + position,] = 10.0
        return Tensor(out)


class VQ:
    codebook = Tensor(np.zeros((8, 2)))

    def __call__(self, concepts):
        indices = Tensor(np.zeros(concepts.shape[:2], dtype=np.int32))
        return concepts, indices, Tensor(0.0)

    def lookup(self, indices):
        return Tensor(np.zeros((*indices.shape, 2)))


class ConceptStub:
    def __init__(self):
        self.config = type("Config", (), {"patch_size": 4, "hidden_size": 2})()
        self.embed_tokens = ConceptEmbedding()
        self.encoder_layers = [IdentityLayer()]
        self.decoder_layers = [IdentityLayer()]
        self.concept_layers = [IdentityLayer()]
        self.encoder_norm = lambda value: value
        self.decoder_norm = lambda value: value
        self.concept_norm = lambda value: value
        self.concept_head = lambda value: Tensor(np.zeros((*value.shape[:2], 8)))
        self.concept_proj = lambda value: value
        self.vq = VQ()

    def _token_mask(self, *_args):
        return None

    def _concept_mask(self, *_args):
        return None
class Cache:
    def __init__(self, length=0):
        self.length = length

    @property
    def state(self):
        return self.length

    def __iter__(self):
        return iter([self])

    def trim(self, count):
        self.length -= count


class Verifier:
    def __init__(self, scenario):
        self.scenario = scenario
        self.cache_lengths = []
        self.calls = 0

    def __call__(self, input_ids, cache):
        ids = input_ids.value.reshape(-1).tolist()
        self.calls += 1
        self.cache_lengths.append(cache.length)
        if cache.length == 0:
            result = [10]
        elif self.scenario == "later_reject":
            result = [20, 31, 41, 50][:len(ids)]
        elif self.scenario == "all_match":
            result = [20, 30, 40, 50][:len(ids)]
        else:
            result = [20, 30, 40, 50][:len(ids)]
        cache.length += len(ids)
        return logits(result)


class Draft:
    def __init__(self, scenario):
        self.scenario = scenario
        self.model = self
        self.calls = 0

    def __call__(self, input_ids, cache=None):
        ids = input_ids.value.reshape(-1).tolist()
        self.calls += 1
        if cache is not None:
            next_by_prefix = {0: [11] if self.scenario == "first_reject" else [10],
                              1: [20], 2: [30], 3: [40], 4: [50]}
            values = next_by_prefix.get(cache.length, [10])
            cache.length += len(ids)
            return logits(values)
        return Tensor([11, 20, 30, 40] if self.scenario == "first_reject" else [10, 20, 30, 40])


def execute_source_function(filename, function_name, namespace):
    tree = ast.parse((SRC / filename).read_text())
    node = next(
        n for n in ast.walk(tree)
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == function_name
    )
    module = ast.Module(body=[node], type_ignores=[])
    exec(compile(module, str(SRC / filename), "exec"), namespace)
    return namespace[function_name]


class Embed:
    def __init__(self, scenario):
        self.scenario = scenario
        self.calls = 0

    def as_linear(self, hidden):
        self.calls += 1
        n = hidden.shape[1]
        if self.calls == 1:
            values = [10]
        elif self.scenario == "later_reject":
            values = [20, 31, 41, 50][:n]
        else:
            values = [20, 30, 40, 50][:n]
        return logits(values)


class Model:
    def __init__(self, scenario):
        self.embed_tokens = Embed(scenario)
        self.calls = 0

    def __call__(self, ids, cache=None):
        values = ids.value
        if cache is not None:
            cache.length += values.shape[1]
        self.calls += 1
        return Tensor(values.reshape(values.shape[0], values.shape[1], 1))


class Llama:
    def __init__(self, scenario):
        self.model = Model(scenario)


class Autoencoder:
    def decode(self, latent):
        tokens = latent.value.reshape(-1).tolist()
        return logits(tokens)

def run_concept_generation(prompt, max_tokens):
    namespace = {"mx": ConceptMX}
    generate = execute_source_function("concept_model.py", "generate", namespace)
    model = ConceptStub()
    output = generate(model, prompt, max_tokens=max_tokens, eos_id=2, temperature=0)
    padded = ([0] * ((4 - len(prompt) % 4) % 4)) + list(prompt)
    return {
        "prompt": prompt,
        "left_padded_prefix": padded,
        "output": output,
        "generation_rows": list(range(len(padded), len(padded) + len(output))),
        "training_target_indices_for_same_prefix": list(range(len(padded) + 1, len(padded) + len(output) + 1)),
        "prompt_contains_eos_but_generation_continued": 2 in prompt and bool(output),
    }



def run_speculative(filename, function_name, scenario, max_tokens):
    verifier = Verifier(scenario)
    draft = Draft(scenario)
    llama = Llama(scenario)
    namespace = {
        "mx": MX,
        "time": time,
        "LlamaModel": object,
        "Autoencoder": object,
        "DraftHead": object,
        "PATCH_SIZE": 4,
        "make_prompt_cache": lambda _model: Cache(),
        "_trim_cache": lambda cache, count: cache.trim(count),
    }
    fn = execute_source_function(filename, function_name, namespace)
    if filename == "speculative_token.py":
        result, stats = fn(verifier, draft, [1], eos_id=2, max_tokens=max_tokens, k=4)
        calls = {"verifier": verifier.calls, "draft": draft.calls}
        credit = stats["accepted"]
        drafted = stats["drafted"]
    else:
        result, stats = fn(llama, Autoencoder(), draft, [1], eos_id=2, max_tokens=max_tokens)
        calls = {"verifier": llama.model.calls, "draft": draft.calls}
        credit = stats["total_accepted"]
        drafted = stats["total_drafted"]
    return {
        "helper": function_name,
        "scenario": scenario,
        "max_tokens": max_tokens,
        "output": result,
        "credited": credit,
        "drafted": drafted,
        "emitted": len(result),
        "calls": calls,
        "stats": {key: value for key, value in stats.items()
                  if key not in {"time", "tok_s", "wall_time", "tokens_per_sec"}},
    }


def main():
    batch = execute_source_function(
        "train_concept.py", "make_batch",
        {"random": random, "mx": MX, "SEQ_LEN": 8},
    )([[1, 10, 11, 12, 13, 2]], 1, 0)
    inputs, targets = batch
    rows = {"concept_batch": {"inputs": inputs.tolist(), "targets": targets.tolist()}}
    rows["concept_generation"] = run_concept_generation([1, 10, 11, 12, 13, 2], 4)

    traces = []
    for source, function in [
        ("speculative_token.py", "speculative_generate"),
        ("speculative.py", "speculative_generate"),
    ]:
        for scenario, limit in [("first_reject", 4), ("later_reject", 4), ("all_match", 4), ("all_match", 2)]:
            item = run_speculative(source, function, scenario, limit)
            traces.append(item)
    rows["speculative"] = traces

    # The v1 decoder applies four position-specific heads to one unchanged latent.
    latent = np.array([0.25, -0.5])
    heads = np.array([[[1.0, 0.0], [0.0, 1.0]], [[-1.0, 0.0], [0.0, -1.0]],
                      [[0.5, 0.0], [0.0, 0.5]], [[-0.5, 0.0], [0.0, -0.5]]])
    fixed_logits = heads @ latent
    rows["fixed_latent"] = {
        "latent": latent.tolist(),
        "position_logits": fixed_logits.tolist(),
        "position_distributions_factorize": True,
        "earlier_draw_changes_later_logits_at_fixed_latent": False,
        "support_example": "positionwise independent Bernoulli draws assign positive mass to 01 and 10; they cannot enforce support only on 00 and 11",
    }
    print(json.dumps(rows, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
