# stadeum/tinker

Train a model on [Tinker](https://thinkingmachines.ai/tinker/) from a strut
experiment's dataset, with your own Tinker key, and get back a model strut
runs.

## The story

1. **An experiment keeps its model calls.** Start it with `record` (`POST
   /trials { package, branches, n, record: true }`, or the Knowledge app's
   Experiments), then build its dataset from the samples that passed, with
   some held out (`POST /trials/:id/dataset { holdOut }`).
2. **Install this package** and set `TINKER_API_KEY` (the org's own key).
3. **Train.** Run `stadeum/tinker/train` in a job with a budget:

   ```json
   POST /workflows/stadeum%2Ftinker%2Ftrain/run
   { "job": "<job>", "input": { "trial": "<trial id>", "name": "first", "dryRun": true } }
   ```

   `dryRun` counts what would be trained and calls nothing at Tinker. Without
   it, the dataset's `split: train` lines are trained and its `split: test`
   lines give the held-out loss, before and after. The weights are saved and
   the training session closed.
4. **Use it.** The answer's `model` is the trained model's name in strut, in
   the `tinker` provider's form:

   ```
   tinker/thinkingmachines/Inkling-2-Small:peft:262144:serving;tinker://<id>:train:0/sampler_weights/<name>
   ```

   Name it as a branch's model (`POST /branches { name, params: { job: {
   model } } }`) and run the same experiment on that branch against the
   base model.

## Settings

`input`: `trial` (whose dataset), `holdOut` (whole samples held out;
absent, as the dataset was last built), `name` (of the weights; the trial's
id by default), `dryRun`.

`params` (a run's `params` override them):

| | Default | |
| --- | --- | --- |
| `model` | `thinkingmachines/Inkling-2-Small:peft:262144` | the base model, as Tinker names it for training |
| `epochs` | 1 | |
| `batch` | 8 | conversations a step |
| `maxSteps` | 0 | a cap on the steps; 0 is every step the epochs make |
| `lr` | 0 | 0 is tinker_cookbook's LoRA starting point for the model |
| `rank` | 32 | LoRA rank |
| `maxLength` | 0 | the longest conversation trained, in tokens; 0 is the context in the model's name (262,144). A longer one is left out and counted, never cut |
| `seed` | 0 | |
| `timeoutMinutes` | 240 | |

The answer: `{ model, checkpoint, heldOutLoss: { before, after }, trainLoss,
steps, conversations, datums, tokens, leftOut, batch, lr, rank }`.

## How it runs

The trainer is a Python script inside `workflows/train.yaml`, run by
strut's `exec` step with `uv run`: its header pins `tinker` 0.43.0 and
`tinker-cookbook` 0.9.0 (and the CPU build of torch), which uv installs on
the first run. Before it, strut's `knowledge/dataset` builds the trial's
dataset again as it was last built (its arms, cases and held-out samples,
the same ones each build; `holdOut` in the input changes how many) and
writes it into the run's folder (`into`). It runs only for an admin's page
or a job with a budget, never in a trial. Each
conversation is rendered with the base model's own renderer (Inkling's is
`tml_v0`), its system prompt and tools first, and only the assistant
messages the dataset marks `trainable` carry loss.

What a job's budget does not cover: the budget caps model calls, and
Tinker bills training to the key. A trained model has no price at the
gateway, so its calls count as $0 against budgets.

## On a Stadeum box

Model calls there go through the gateway, which allows the models on the
Models page. Until the box allows every trained checkpoint of a base model
it allows, an admin adds each trained model's name there by hand.

The package needs a strut whose `knowledge/dataset` takes `into` (stakwork/strut#1567).

## Test

```bash
STRUT_DIR=../strut npm test
```

It reads the package with strut's own reader and runs `train` with strut's
runner on two made-up conversations: the budget's gate, a dry run, and a
conversation too long to train. With `STRUT_TINKER_LIVE=1` and
`TINKER_API_KEY` set it also trains one step on Tinker and asks the trained
model one question through strut's `llm` step. The dry run needs `uv`, and
its first run downloads the trainer's dependencies and the tokenizer.
