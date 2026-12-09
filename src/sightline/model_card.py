"""The model card of an export, rendered from its manifest only.

Every number on the card comes from the manifest, which comes from the run record.
"""

from __future__ import annotations

CONTROL_COLUMNS = ("blank", "mismatched", "no_tokens")


def _pct(value: float) -> str:
    return f"{value:.3f}"


def g1_table(g1: dict) -> str:
    lines = [
        "| Task | Image | Blank | Mismatched | No tokens | Untrained | Chance "
        "| Vision minus best control |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for task, row in g1["report"].items():
        controls = [_pct(row["controls"][c]) for c in CONTROL_COLUMNS]
        cells = [task, _pct(row["correct"]), *controls, _pct(row.get("untrained", float("nan")))]
        cells += [_pct(row["chance"]), f"{row['vision_minus_blind']:+.3f}"]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _selection_line(selection: dict | None) -> str:
    if selection is None:
        return "Fixed schedule; the last step is exported."
    return (
        f"Selected on the {selection.get('split', 'val')} split: step "
        f"{selection['selected_step']} of {selection['trained_steps']} trained "
        f"(mean exact match {selection['selected_score']:.3f}; DECISIONS/0065)."
    )


def _instruction_line(reader: dict) -> str:
    instruction = reader.get("answer_instruction", "")
    if not instruction:
        return "The prompt is the question as given."
    return (
        f"Every prompt gets the trained answer instruction {instruction!r} appended "
        "(DECISIONS/0068), so answers are one word or number."
    )


def model_card(manifest: dict) -> str:
    cfg, g1, source = manifest["config"], manifest["g1"], manifest["source"]
    reader, tower = cfg["reader"], cfg["tower"]
    commit = (source.get("code") or {}).get("commit")
    verdict = "PASS" if g1["g1_pass"] else "FAIL"
    return f"""# Sightline: {reader["model_id"]} + {tower["name"]} tower (seed {source["seed"]})

A frozen text-only reader made to see through a small trained projector. A frozen
vision tower encodes the image; the projector maps its tokens into the reader's
embedding space, where they replace image placeholders in the prompt.

```python
from PIL import Image
from sightline.vlm import SightlineVLM

model = SightlineVLM.from_pretrained("path/to/this/directory", device="cuda")
print(model.generate(Image.open("scene.png"), "What color is the shape?"))
```

{_instruction_line(reader)}

## Components
- **Reader (frozen):** `{reader["model_id"]}` at `{reader["revision"]}`, {reader["dtype"]};
  Apache-2.0. Fetched from the hub by revision.
- **Tower (frozen):** Kimi K3 MoonViT-V2 (`{tower["name"]}`, Kimi K3 revision
  `{tower["revision"]}`), {tower["dtype"]}; Kimi K3 License. Fetched from
  `{tower.get("hub_repo")}` at `{tower.get("hub_revision")}`, SHA-256 checked.
- **Projector (trained, this directory):** `{manifest["projector"]["file"]}`, fp32,
  SHA-256 `{manifest["projector"]["sha256"]}`, step {manifest["projector"]["step"]}.

## Training
- Synthetic M1 scenes only: one question about colour, shape or count per image.
- Run `{source["run_id"]}`, commit `{commit}`, seed {source["seed"]},
  {source["gpu_hours"]} GPU-hours. LR {cfg["training"]["lr"]},
  at most {cfg["training"]["max_steps"]} steps.
- {_selection_line(manifest.get("selection"))}

## Evaluation (G1, {g1["eval_split"]} split, exact match): {verdict}
Each answer is scored with the image and under controls that remove or swap it.
A model that uses the image scores well above every control.

{g1_table(g1)}

This is one seed, so it describes this model, not the method. The method's G1
sign-off is the three-seed M1 run (DECISIONS/0062): colour and shape pass on all
three seeds; count passes on one.

## Limits
- Trained and evaluated only on synthetic single-object scenes and counting scenes.
  It is not a general-purpose vision-language model.
- Count fails on question wordings unseen in training (DECISIONS/0062).
- Answers are one or two words; long-form description was never trained.
"""
