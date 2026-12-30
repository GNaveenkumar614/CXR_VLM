# Does a Drawn Box Make a Claim More Trustworthy?

Claim-level reliability of visual grounding in chest X-ray vision-language models.

When a model reports a finding and draws a box around it, is the statement more likely to be correct? The research
plan and agreed decisions are in `knowledge_base/CXR_VLM_Project_Update_v2.docx`. The code design is explained in
[docs/architecture.md](docs/architecture.md).

## Project structure

| Folder | Responsibility |
|---|---|
| `configs/` | One YAML file per experiment, holding every setting |
| `docs/` | Code architecture and the reasons behind it |
| `knowledge_base/` | Project brief, update document and reference papers |
| `src/boxtrust/` | All project logic, as an installable package |
| `notebooks/` | Kaggle notebooks that call the package and contain no logic of their own |
| `scripts/` | Command-line helpers |
| `tests/` | Automated tests, in the same layout as `src/boxtrust/` |
| `pilot/` | Original pilot code. Kept until the run started with it is finished, then removed |

## Work on the code (laptop, no GPU)

```
python -m venv .venv
.venv\Scripts\activate
pip install -e ".[dev]"
pytest
ruff check .
```

The tests use made-up X-rays and a stand-in model. Tests of the MAIRA-2 adapter and the notebook are skipped if
`torch` is not installed. `pytest -m network` runs one more test, which downloads a public tokenizer.

## Run the pilot on Kaggle

1. Run `python scripts/build_kaggle_bundle.py`. Upload `dist/boxtrust_bundle.zip` as a **private** Kaggle dataset.
2. Join the [VinBigData competition](https://www.kaggle.com/competitions/vinbigdata-chest-xray-abnormalities-detection)
   and accept the [MAIRA-2 terms](https://huggingface.co/microsoft/maira-2) on Hugging Face.
3. Import `notebooks/01_maira2_pilot.ipynb` into Kaggle and keep it **private**.
4. Add two inputs: the competition and your bundle dataset. Choose the accelerator *GPU T4 x2* and turn the internet on.
5. Under *Add-ons → Secrets*, add a Hugging Face read token named `HF_TOKEN`.
6. Run all cells. Results are saved after every image in `/kaggle/working/maira2_records.jsonl`. To continue after a
   stopped session, put that file back in the same place and run again.

After changing the code or a config, build the bundle again and upload it as a new version of the dataset.

## Rules

- Competition images may not be shared: keep notebooks and their figures private, and never commit data.
- PhysioNet data is for the approved person only.
- Images in `pilot_image_ids.csv` must never be used in a final test.
