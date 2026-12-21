# Stylometrics analyzer

A rule-based trope detector for literary texts. It finds **similes, metaphors,
personification, hyperbole, oxymora, litotes and metonymy** (plus experimental
irony) and returns each match as a **span** with a confidence score, the rule,
and an explanation.

## Goal and agreed scenario

Input: a plain-text book, for example
`The Girl on the Train (Paula Hawkins).txt`.
Output: a report and a spreadsheet listing detected tropes.

The end-to-end pipeline follows the original plan:

```text
raw text
  │
  ▼
Preparator  ──►  cleaned text + list[str] sentences
  │
  ▼
Syntaxizer  ──►  list[Sentence] with spaCy dependency trees
  │
  ▼
Semantizer  ──►  USAS tags + WordNet supersenses/animacy
  │
  ▼
Stylomizer  ──►  TropeReport (spans, rules, confidence, evidence)
  │
  ▼
Documentizer ──►  JSON / CSV / XLSX / Markdown / TXT / HTML
```

## Quick start (clean clone)

Requirements: Python ≥ 3.10, and the downloaded NLP resources (spaCy model and
WordNet). `uv` and Docker are optional but recommended.

### Install with uv (locked)

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh   # if uv is not installed
uv sync --locked --extra dev
uv pip install --python .venv/bin/python \
  https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl
.venv/bin/python scripts/download_resources.py   # WordNet + omw-1.4
```

Or run the same steps with one command:

```bash
make install
```

`uv.lock` pins the dependency graph. Regenerate it with `make lock` after
editing `pyproject.toml`.

### Or install with pip

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
python -m spacy download en_core_web_sm
python scripts/download_resources.py
```

## Run

Sample text:

```bash
python Start.py --input data/input/sample.txt --out output --formats xlsx
```

Full novel:

```bash
python Start.py \
  --input "$HOME/Downloads/The Girl on the Train (Paula Hawkins).txt" \
  --out output --formats xlsx --no-progress
```

The script writes `output/stylometrics.xlsx`. The spreadsheet has exactly three
columns:

| name of the trope | the example of the trope | the sentence in which it was used |
| --- | --- | --- |
| metaphor | Her heart was a stone | Her heart was a stone. |
| simile | like coals | Her eyes were like coals. |

Useful options: `--limit N` (first N sentences), `--formats
json,md,csv,txt,xlsx`, `--experimental` (irony and experimental rules),
`--no-progress`.

## Checks and tests

```bash
make lint          # ruff check
make format-check  # ruff format --check
make test-unit     # fast tests; external NLP dependencies mocked
make test          # all tests (needs downloaded spaCy/WordNet)
make pre-commit    # all pre-commit hooks (needs a git checkout)
make check         # lint + format-check + pre-commit + unit tests
```

Without Make: `uv run ruff check src tests Start.py scripts`,
`uv run ruff format --check src tests Start.py scripts`,
`uv run pytest -m "not integration"`, `uv run pytest`,
`uv run pre-commit run --all-files`.

Current suite: **66 passed** (unit tests with mocked spaCy/WordNet/tagger plus
integration tests for the real NLP pipeline). See [tests/](tests/).

## Docker

The image contains Python 3.12, dependencies, the spaCy model and WordNet:

```bash
docker build -t stylometrics .
docker run --rm -p 8000:8000 stylometrics
# or
docker compose up --build
```

Check the API:

```bash
curl http://127.0.0.1:8000/ping
curl -s -X POST http://127.0.0.1:8000/analyze \
  -H "Content-Type: application/json" \
  -d '{"text":"Her heart was a stone. The wind whispered."}'
```

CLI inside the container (mount input and output):

```bash
docker run --rm \
  -v "$PWD/data/input:/app/data/input:ro" \
  -v "$PWD/output:/app/output" \
  stylometrics \
  python Start.py --input /app/data/input/sample.txt \
  --out /app/output --formats xlsx --no-progress
```

The analyzer is stateless and has no database, so one container is enough.

## API

```bash
uvicorn stylometrics.api:app --host 127.0.0.1 --port 8000
```

* `GET /ping` — liveness
* `POST /analyze` — JSON `{"text": "...", "limit": 100}` → trope report
* `GET /rules` — rule catalogue and thresholds

Empty text → `400`, oversized text → `413`, invalid `limit` → `422`, unavailable
NLP backend → `503`. Logging is configured through `STYLOMETRICS_LOG_LEVEL`.

## How each stage works

### 1. Preparator (`src/stylometrics/preparator.py`)

Reads a file or raw text, tries common encodings (UTF-8, UTF-16 with BOM,
cp1252, cp1251), normalises Unicode/apostrophes/dashes, removes HTML/URLs and
meaningless symbols, and splits sentences with abbreviation- and
decimal-awareness. It also tracks paragraphs and chapter headings.

Result: `PreparedText` with `.sentences`, `.paragraphs`, `.chapters`, `.stats`.

### 2. Syntaxizer (`src/stylometrics/syntaxizer.py`)

Runs spaCy on each sentence once and converts tokens into `Token` objects
(lemma, POS, dependency relation, head index, morphology, character offsets).
The dependency tree lets rules talk about “subject + verb” or “adjective +
noun” instead of bags of words.

### 3. Semantizer (`src/stylometrics/semantizer.py`, `semantics.py`)

PyMUSAS labels tokens with USAS semantic tags (e.g. `B1` body, `E3` emotion);
WordNet adds a supersense, animacy and concreteness. `LexicalSemantics.distance`
combines USAS field distance and supersense distance.

### 4. Stylomizer (`src/stylometrics/stylomizer.py`)

A small rule registry; each rule returns candidate spans with confidence and
evidence. Rules cover:

* **Simile**: `like + NP`, `as ADJ as NP`, `as if/though` clause.
* **Metaphor**: copular `A is B`, sensory adjective + abstract noun, physical
  verb + abstract object, concrete source + `of` + abstract target.
* **Personification**: inanimate subject + human verb, human adjective +
  inanimate noun.
* **Hyperbole**: number + quantity noun, first-person embodied extreme,
  intensifier + absolute, idiom.
* **Oxymoron**: curated contradictions and WordNet antonyms in tight spans.
* **Litotes**: negated negative adjective or curated phrase.
* **Metonymy**: institution as subject of a communication/finance verb;
  container-for-substance (experimental).
* **Irony** (experimental): positive word in a negative context.

The engine applies per-trope thresholds, removes overlapping duplicates, caps
matches per sentence, and returns a `TropeReport`. See [RULES.md](RULES.md).

### 5. Documentizer (`src/stylometrics/documentizer.py`)

Exports reports to JSON, CSV, **XLSX**, Markdown, plain text and HTML. The XLSX
export has exactly the three columns requested for the course output.

## Project layout

```text
src/stylometrics/       package: preparator, syntaxizer, semantics, semantizer,
                        stylomizer, models, documentizer, pipeline, api
src/stylometrics/resources/  USAS tagset/lexicon + curated lexicons.yaml
Start.py                end-to-end script (plan variables)
src/stylometrics/api.py FastAPI service (/ping, /analyze, /rules)
src/stylometrics/pipeline.py reusable pipeline
Dockerfile              API + CLI image
docker-compose.yml      single API service
Makefile                install / lint / format / test / pre-commit / API / Docker
.pre-commit-config.yaml ruff + unit-test hooks
pyproject.toml          dependencies, ruff/pytest configuration
uv.lock                 locked dependency graph
scripts/download_resources.py  spaCy model + WordNet download
tests/                  pytest suite
RULES.md                rule catalogue
CONTRIBUTING.md         GitHub Flow / branch / PR rules
data/input/sample.txt   example input
output/                 generated reports (for example stylometrics.xlsx)
```

## Configuration and resilience

Environment variables (copy `.env.example`; no real secrets required):

| Variable | Default | Purpose |
| --- | --- | --- |
| `STYLOMETRICS_LOG_LEVEL` | `INFO` | logging level |
| `STYLOMETRICS_NLTK_DATA` | `./data/nltk_data` | WordNet data directory |
| `STYLOMETRICS_MAX_TEXT_CHARS` | `200000` | API request size limit |

Expected errors are handled: missing input files, empty/oversized API text,
invalid limits/thresholds, missing models (`503`), and malformed files. Logging
uses the standard `logging` module (`src/stylometrics/logging_utils.py`); input
text is not logged.

## External data and technologies

* USAS semantic tagset and English lexicon: UCREL, Lancaster University —
  <https://github.com/UCREL/Multilingual-USAS>, <https://pymusas.readthedocs.io/>.
* spaCy English model `en_core_web_sm`.
* WordNet via NLTK (`wordnet`, `omw-1.4`).
* FastAPI/Uvicorn for the optional HTTP service, Docker for packaging.
* Test input `The Girl on the Train (Paula Hawkins).txt` is a local user file
  and is not redistributed with the project.

## Применение генеративных моделей

* **Цель применения:** помощь в проектировании и реализации кодовой базы
  (структура модулей, правила детекции тропов, тесты, документация, Docker,
  конфигурация линтера/pre-commit), а также анализ ошибок на примерах.
* **Модель:** DeepSeek (`deepseek-flash`) в среде DeepSeek Harness.
* **Сайт/источник доступа:** DeepSeek — <https://www.deepseek.com/>; локальный
  интерфейс DeepSeek Harness.
* **Что сгенерировано с помощью ИИ:** первоначальный каркас классов и правил,
  часть тестов и документации, Dockerfile, Makefile и конфигурации проверок.
  Код проверялся запуском тестов, линтера и форматтера, а также ручным
  чтением логики; ответственность за корректность и безопасность несут авторы.
* **Проверка результата:** `ruff check`, `ruff format --check`, `pytest`
  (unit + integration), запуск `Start.py` на образце и на тестовом романе,
  проверка API и сборка/запуск Docker-образа. Ограничения описаны ниже.

## Git workflow

The course requires GitHub Flow and a non-empty history. See
[CONTRIBUTING.md](CONTRIBUTING.md): work in topic branches from `main`, open PRs
into `main` with review, keep `exam-base` empty, and create the final PR
`submission → exam-base` before the deadline.

## Limitations

* Metaphor and irony are hard; the rules produce interpretable candidates, not
  literary truth.
* USAS tags are ambiguous and the parser makes occasional errors.
* Thresholds are hand-set, not calibrated probabilities.
* The detector is English-centric.
* No full coreference beyond a small `they/it` heuristic for personification.
