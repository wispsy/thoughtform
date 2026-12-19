<table>
  <tr>
    <td><img src="https://raw.githubusercontent.com/wispsy/thoughtform/main/docs/assets/thoughtform-avatar.png" width="75" alt="Thoughtform mark" /></td>
    <td>
      <h1>thoughtform</h1>
      <a href="https://github.com/wispsy/thoughtform/actions/workflows/tests.yml"><img src="https://img.shields.io/badge/CI%20%F0%9F%8D%91-private-blue" alt="CI 🍑 | private" /></a>
      <a href="https://pypi.org/project/thoughtform/"><img src="https://img.shields.io/pypi/v/thoughtform" alt="pypi | version" /></a>
      <a href="#quickstart"><img src="https://img.shields.io/badge/python-3.14%2B-blue" alt="python | 3.14+" /></a>
    </td>
  </tr>
</table>

Initial PyPI preview: **0.1.0a1**. The selected optional adapter uses
published `thoughtformula==0.3.1`. No model weights or datasets are included.
[Wispsy Releases](https://github.com/orgs/wispsy/projects/31) distinguishes
published artifacts from current main development.

Individual model definitions and model-neutral agency. Python 3.14+.

A `ModelDefinition` names an individual model and its generation policy. A
`Being` identifies a character, environmental mind or other participant that
may share that model. `Observation`, `Action` and `Policy` work with deterministic
rules and do not require a model or orchestration framework.

## Quickstart

```sh
python -m pip install thoughtform==0.1.0a2
```

In a compatible [Evok](https://github.com/wispsy/evok) project, run
`ev add thoughtform` followed by `ev install`.

```python
from thoughtform import Being, GenerationConfig, ModelDefinition

model = ModelDefinition('alice-model', 'thoughtformula', 'caller-owned-checkpoint',
                        GenerationConfig(max_new_tokens=24))
alice = Being('alice', 'Alice', model=model, goals=('Explore the woods',))
assert alice.model is model
```

For real token inference, install `uv sync --extra thoughtformula`, construct a
compatible Thoughtformula `ModernMicroGPT` and `BPETokenizer` explicitly, then
use `thoughtform.thoughtformula.ThoughtformulaModel(model, transformer, tokenizer)`.
Its synchronous `stream(prompt)` yields `Token(token_id, text)` and closes the
underlying generator on early exit. The caller owns artifacts, weights, model
access serialization and execution resources. This adapter never loads, downloads
or trains a model. Use Hypnosis's execution adapter before consuming on a UI loop.

The initial profile rejects unknown tokenizer text and prompt-plus-output beyond
the model's declared context capacity. Zero output budget performs no inference;
EOS ends the stream. Speculative generation, persisted lineage, memories and
specialization are later owning tasks.

Verify with `PYTHONPATH=src python -m unittest discover -s tests`; the optional
profile adds actual tiny untrained Transformer tests. These prove integration,
not language quality or agent capability.

[Full implementation plan](https://github.com/wispsy/wispsy/blob/main/docs/cohesion-block-b/IMPLEMENTATION_PLAN.md)
and [Project](https://github.com/orgs/wispsy/projects/28) track the complete family.

## Hero recipes and local artifacts

The optional Thoughtformula profile provides `thoughtform.recipes.HERO` and
`HERO_CODING`: small experimental general-language and coding model identities.
Recipes describe architecture; Thoughtformula owns initialization, training,
optimizer state and checkpoints. A model identity remains separate from a Being.

`artifacts.publish_artifact` writes a new passive JSON sidecar beside a selected
native `.tft` checkpoint. `load_artifact` checks complete checkpoint and tokenizer
hashes, bounded bytes, architecture, corpus identity and parent lineage before
returning a model and synchronous inference adapter. References are local single
filenames; importing Thoughtform performs no reads, training or downloads.
`specialize` loads fresh parent weights, preserves its tokenizer/architecture and
resets Adam for a separately identified child. Exact numerical resume uses the
Thoughtformula checkpoint directly and preserves Adam instead. No weights are
distributed by this package. Hypnosis owns job policy and evaluation.

`recipes.recipe_for(model_id, profile)` selects explicit `pilot-v1` or
`balanced-v2` recipes. Balanced Hero/Hero Coding use width 64, two layers, two
experts and hidden width 128; actual parameter count depends on the frozen
vocabulary. Existing pilot constants and artifact identities are unchanged.

### Hero family scales

Scale names describe a model's size class. Model IDs and recipe versions remain
the keys used in artifacts and lineage.

| General language | Coding specialization | Recipe |
| --- | --- | --- |
| Hero Nano | Hero Coding Nano | `balanced-v2`, approximately 240,000 parameters with the session's frozen tokenizer |
| Hero Micro | Hero Coding Micro | Reserved for measured feasibility |
| Hero Mini | Hero Coding Mini | Reserved for a qualified larger recipe |
| Hero Base | Hero Coding Base | Reserved for a qualified reference recipe |

Select future scales using measured parameter counts at the selected vocabulary
size, optimizer memory, supported context length, and training throughput.
The existing `hero` and `hero-coding` IDs, `pilot-v1` and `balanced-v2` recipe
versions, and all prior checkpoint identities retain their recorded values.
