# Contributing

How to report a problem, propose a change and get it merged.

## Issues

Open an [issue](https://github.com/FaustoS88/Pydantic-AI-Pinescript-Expert/issues) and say:

- **For a wrong answer**: the question, the model, the answer and what is wrong in it.
- **For a bug**: the command, its full output and your Python version. Leave out your API keys and your database password.
- **For a large change**, such as a new feature, a new dependency or a change to the retrieval or the database schema: what it would let people do. We settle the idea in the issue, before the code.

Questions go in an issue too. A small fix needs none: open the pull request.

## Setup

You need Python 3.11 or later. The work starts from `develop`:

```bash
git clone https://github.com/FaustoS88/Pydantic-AI-Pinescript-Expert.git
cd Pydantic-AI-Pinescript-Expert
git switch --no-track -c my-change origin/develop
python -m venv venv
source venv/bin/activate  # on Windows: venv\Scripts\activate
pip install ".[dev,browser]" ruff==0.16.1
```

[Key Components](README.md#key-components) in the README says what each file does. Follow the style of the code around yours; the ruff rules are in [`pyproject.toml`](pyproject.toml).

## Checks

```bash
ruff check .
ruff format .
pytest tests/
```

The tests are offline: they need no database and no API key. The two evaluations in [`tests/README.md`](tests/README.md) call paid models, and a pull request does not need them.

The CI runs the same checks, with the tests on Python 3.11 and 3.12. Until your first pull request is merged, the maintainer approves each run.

## Pull requests

Fork the repository on GitHub, then push your branch to the fork:

```bash
git remote add fork https://github.com/YOUR-USER/Pydantic-AI-Pinescript-Expert.git
git push -u fork my-change
```

Open the pull request against `develop`: GitHub proposes `main`, so change the base. The maintainer updates `main` from `develop`.

**The title** is one short sentence that says the outcome, not the mechanism: "The crawler rebuilds the index several times faster", not "Batch the embedding requests".

**The description** has up to four sections. Leave out a section that has nothing to say.

| Section | What it says |
|---------|--------------|
| Goal | What the change gives to the people who use the project, and what stays the same |
| Changes | A few points, each one opening with its result |
| Compatibility | What changes for commands, settings, an existing index or code that imports a module, and how to migrate |
| Tests | What each test checks, with its name; a before-and-after comparison when speed or output changes, unless it takes paid calls; what is not covered |

[#19](https://github.com/FaustoS88/Pydantic-AI-Pinescript-Expert/pull/19) is a short example. Mention the issue that the pull request answers, if there is one.

**The commits** are one line each, `type(scope): description`, such as `perf(crawler): embed the chunks of a page in batches of 100`. Each pull request is squashed into one commit, with the title of the pull request in the subject and the subjects of your commits in the body.

A pull request is ready when:

- it does one thing (two unrelated changes are two pull requests)
- `ruff check .` and the tests pass, and `ruff format .` changes nothing
- a change in behavior has a test that fails without it
- the README, `docs/`, `tests/README.md` and `.env.example` match the code
