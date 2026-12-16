# AGENTS.md

Instructions for coding agents working in this repository.
Rules marked **Required** always apply.
Every other rule is a default: follow it unless there is a good reason not to, and say why when you deviate.
Apply the rules to the code you write or change; leave other code alone unless asked.

## Workflow

- Run everything through `uv`:
  - tests: `uv run --group test pytest <path>`.
    Run only the tests that cover your change, not the whole suite: integration and cross-validation tests are expensive (see the repo section), and CI runs them.
  - lint and type checks: `uv run --group test pre-commit run --all-files`
  - docs: `uv run --group doc python docs/gen_api.py`, then `uv run --group doc zensical serve -f _zensical_build.toml`
- When you change dependencies, run `uv lock`.
- **Required:** every package that `src/` imports is declared in `pyproject.toml`.
- Write each commit message as one Conventional Commits line (`fix(scope): subject`), with no body; one logical change per commit.

## Making a change

- To fix a bug, first write a test that fails because of it, then make it pass.
- **Required:** before copying or adapting code from another project, check that its licence allows it in this repository.
  Name the source, its authors and its licence next to the code and in `NOTICE.md` (create it if missing).
- Compare a change with the base branch on everything it can affect: accuracy, gradient finiteness, speed, compile time and memory, and report the numbers.
- **Required:** state every regression in your report.
  Accept one only as part of a clearly better trade-off (e.g. a large speed-up for slightly longer compile time).

## API and code

- Give each function one documented way to be called: accept a narrow input (e.g. a `(l, m)` tuple), not many alternative forms.
- Check inputs where they are given, so a mistake fails before any expensive work with a message naming the input and what is expected.
  Skip checks that would only repeat a clear, early error the code already raises.
- Name public modules and functions after what users get from them (`sort`), not after how it is computed (`mergesort`).
- Put code in the narrowest scope that uses it: a helper used by one class belongs in that class; code shared across modules goes in a shared module such as `utils`.
- **Required:** in `src/`, a `_`-prefixed name is used only inside its own module or class; to use it elsewhere, make it public or move the code that needs it.
  Tests may use private names.
- Don't use `typing.Any` or `cast`: fix the type, or, if a library stub is wrong, add `# ty: ignore[<rule>]  # <reason>`.
- Don't define classes only for typing, such as `NamedTuple`, `TypedDict` or `Protocol`.
- Add `from __future__ import annotations` only when it clearly helps, e.g. to annotate with a type that can only be imported under `TYPE_CHECKING`.

## JAX

- Code should work under `jax.jit`, `jax.vmap` and `jax.grad`; setup and I/O code are the usual exceptions.
- Use `jax.numpy` for anything that may be traced; `math` and NumPy functions fail on traced values.
  For plain Python numbers, use what the module already imports rather than adding an import.
- Loops and branches trade compile time, runtime and differentiability; in performance-critical code, choose deliberately, measure the options and report the choice.
  The JAX documentation on control flow has the details; the key points:
  - Python `for` and `if` run at trace time: loops are unrolled, so compile time grows with their length, and conditions must be static.
  - `lax.scan` and `lax.fori_loop` compile the body once; `lax.while_loop`, and `lax.fori_loop` with traced bounds, cannot be reverse-differentiated.
  - `jnp.where` and `lax.select` compute both branches, and so does `lax.cond` under `vmap`.
    A NaN or inf in the discarded branch still makes the gradient NaN, so make the input safe for both branches.

## Docstrings, comments and docs

- Docstrings use Google style and contain only what a caller needs: what the function does, how to call it, arguments, returns and raised errors.
  Leave out implementation details, derivations and history, and don't add docstring text that isn't needed.
- Public docstrings are rendered on the documentation site by mkdocstrings, which understands only Google-style sections (`Args:`, `Returns:`, `Raises:`, `Examples:`, ...) and Markdown.
  When you add or change one, build the docs and check that the page renders as intended.
- Write ASCII source.
  In docs and docstrings, write math and units in math mode (e.g. `$\mathrm{Hz}$`).
- Write no comment unless the code cannot speak for itself; then write one short line with the key point.
- **Required:** code, comments, docs and tests describe the code as it is now, not its earlier versions: no "now uses", "instead of the old" or "previously".
  History belongs in the git log and pull requests.
- In Markdown, put each sentence on its own line.
- Each docs section is for one kind of reader; write only what that reader came for, in the section they would look in.
  Extra text confuses readers, so leave out anything they don't need, even if it is true.
  - Tutorials: newcomers following one complete example.
  - Guides: users learning what a component does and how to use it.
  - How-to: users with one task; the goal and the steps, nothing else.
  - Technical Notes: readers who need conventions and implementation details, e.g. to compare with another code.
  - Development: contributors working on the internals.

## Tests

- Unit tests mirror `src/`: tests for `src/<package>/a/b.py` go in `tests/unit/a/test_b.py`.
  Behaviour that spans modules goes in `tests/integration/`.
- Don't put code in strings, such as a script passed to a subprocess; put it in a real module.
- Mark slow tests with `@pytest.mark.slow`.
  CI may skip them, so run the slow tests that cover your change yourself.

## Jim

- Pull requests target `jim-dev`.
- Don't add waveform models to Jim; they belong in ripple.
- **Required:** `jimgw.samplers` knows nothing about gravitational waves: it imports nothing from the rest of `jimgw` except `jimgw.typing`, and holds no GW-specific code.
- Don't run all of `tests/integration/`, which runs complete sampling jobs; run only the files your change affects.
  Run `tests/cross_validation/` with `uv run --group test --group cross-validation pytest <path>`.
