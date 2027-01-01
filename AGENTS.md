# AGENTS.md — Working principles for atomx

**Measurement outranks speculation. Reference source outranks secondhand
accounts. Check conventions before diagnosing a bug.**
Seek physical self-consistency, reuse shared machinery and measure performance.
Prefer small discriminating experiments. Keep contracts and
evidence in `docs/`. Query the [index](PROJECT_INDEX.md) by symbol and consult
[references](docs/AGENT_REFERENCE.md) and [insights](docs/AGENT_INSIGHTS.md).
Historical results apply only to their recorded inputs, models and source.

## 1. Work within the task

- Start with `git status --short`. Preserve other sessions' edits and untracked
  files. Never overwrite, revert, stage or commit work outside the agreed scope.
- For each update the integrator protects local work and pulls the latest target
  before editing and before publishing. Default to `origin/main` unless directed otherwise.
- Follow [CONTRIBUTING.md](CONTRIBUTING.md). Run `python scripts/agent_work.py route <files...>`.
  One contributor can handle a small change. State any self-review explicitly.
- @xiaruizhan leads K-edge XAS (algorithms, data ingestion and validation) and
  nonlocal crystal spectroscopy. [Coordinate overlaps](CONTRIBUTING.md#k-edge-xas)
  with the lead before implementation. When choosing tasks, prioritize other areas.
- For parallel work, name one integrator per shared worktree. Agree on the base,
  input identity, physical contract, acceptance tests, budget and stop conditions.
  Assign one writer per file including tests, docs and outputs. Declare read
  dependencies and a reviewer for each unit. Run `scripts/agent_work.py check`
  with Python on the joint plan before dispatch and with `--staged` before commit.
- Workers stay in scope and hand changes back with evidence and open risks.
  Pause the affected unit on overlap, upstream drift or a contract change.
  Reconcile and repeat dependent checks. Only the integrator operates shared Git
  state, edits integration files, regenerates indexes and publishes. Quiesce writers first.
- Resolve conflicts hunk by hunk using physical definitions, conventions, symmetry
  and independent evidence. Combine compatible changes. Never choose a whole
  side by default or force-push to resolve conflicts.
- Use `rg` to locate implementations, tests and references. Read relevant code
  and [architecture](docs/ARCHITECTURE_DESIGN.md) before changing a design.
  Distinguish implemented behavior from proposals. Continue within authorization
  through verification. Ask when a material contract cannot be inferred.
- Before a diagnostic, state the hypothesis, fixed conditions, distinguishing
  outcomes, acceptance criterion and stopping condition. Stop low-information
  scans. Check model and space definitions before large changes.
- Estimate state space, memory and work before allocation. Check resource caps
  and machine load before long runs. Record cap changes. Never silently shrink
  the physical model to fit a budget.

## 2. Preserve physical meaning

- Keep expansion space, orbital optimization target, observable state,
  dynamical preparation and energy reference separate. Changing one must
  never silently change another.
- Carry state, basis, Hamiltonian, metric, units and normalization identity
  through calculations, operators, results, caches and persistence.
  A column index or configuration label alone cannot identify a state.
- Respect complete symmetry and degenerate subspaces. Preserve signed amplitudes,
  off-diagonal terms and interference. Test discriminating non-diagonal cases.
- Reuse public physical operators, angular algebra, radial kernels and density
  contractions. Methods select physics. Numerical engines implement algorithms.
  Keep dependency direction explicit and abstractions justified by actual consumers.
- Declare approximations and operator coverage at the consuming interface.
  Support each result type explicitly or reject it. Never silently omit physics,
  change backends or substitute an average model via attribute fallbacks.
- Fix a failed scientific gate at the solution or representation. Never adjust
  weights, state identity, tolerances or error budgets to force a pass.
  Do not add corrections already included in the retained Hamiltonian.

## 3. Validate explanations and results

- Before comparing numbers, match Hamiltonian, nucleus, state, energy zero,
  units, normalization, averaging and operator coverage. Read fixture generators
  and reference source. Rerun the reference locally when practical.
- Anchor new formulas analytically or independently before production use.
  Test relevant off-diagonal phases and interference beyond closed shells.
- Validate derivatives and residuals in the actual constrained space and native
  metric, including state response. Energy stability, line search success or
  retained overlap does not replace a stationarity check.
- Compare lower and upper states in the same space with the same operators.
  Report individual energy changes, transition shifts and splitting separately.
  Never splice old and new states or assume space increments are additive errors.
- Separate residuals, model bounds, basis and continuum convergence, physical
  resonances, snapshots, independent references and experimental validation.
- Freeze matching and acceptance before scoring. Preserve failures and unknowns,
  strict expected failures for unmet targets and versioned protocol changes.
- Follow the [experimental database rules](docs/experimental_spectra/README.md#入库与验收).
  Record source, locator, rights, sample, scan, channel, axes, units and processing.
  Hash source bytes and numeric data separately. Keep restricted data local.
- Distinguish measurements, digitizations, proxies and predictions. Split by
  acquisition and source before fitting. Never count derived views as new data.
  Preserve signed samples. Never fit or choose models on held-out observations.
  Verify database replay, independent spectral errors and end-to-end wall time.

## 4. Measure performance without changing the problem

- Treat high performance as a standing design requirement. Estimate work,
  resident memory and data movement before scaling. Prefer scalable representations
  and contractions before adding hardware or workers.
- Profile the actual end-to-end workload and identify its dominant stage.
  Check existing optimizations and recorded failed approaches before repeating them.
- Prefer reusable angular structure, batched kernels, immutable radial snapshots
  and proven symmetry or sparsity. Remove only exact zeros and strictly unreachable
  coordinates. Small amplitudes alone never justify truncation.
- Bind caches to complete physical and representation inputs. Invalidate on
  dependency changes. Each trial requires its own snapshot identity.
- Establish correctness separately from timing with the same Hamiltonian,
  states, spaces and residual gates. Alternate paired measurements, distinguish
  cold/warm caches and report scope, load, wall time, CPU cost and peak memory.
- Separate kernel, stage and end-to-end claims. Failed load guards invalidate
  controlled timing claims. Continue correctness checks.
- Prefer existing process pools for independent tasks. Pin worker BLAS threads
  to one. Measure threading, banded solvers and matrix-free approaches before adoption.

## 5. Verify and deliver

- Use `.venv` and the [testing guide](docs/TESTING.md). Test affected consumers,
  public entry points and failure cases. Expand coverage when concerns remain.
- Physics changes require relevant live gates and refreshed measurements.
  Documentation requires factual, link and diff checks. Report only checks
  performed. Collection alone cannot establish numerical correctness.
- Check generated compiler caches before diagnosing a physics defect. Clean
  only generated artifacts. Preserve scientific evidence.
- Retain replay inputs, seeds, hashes, states, bases, operators, metrics and
  parameters. Record dirty source beyond HEAD. Source changes require an
  explicit identity chain and matched-Hamiltonian validation.
- Review code quality, physics and performance separately. Report the evidence,
  failures, unmeasured work and limitations for each applicable claim. Verify
  the combined change after handoff. Never merge degraded or unverified work.
  Revert only your own failed attempts and retain the evidence.
- Commit and push verified in-scope changes within authorization. If upstream
  advances, pull, resolve conflicts and rerun affected checks before pushing.
  Verify the remote commit. Self-consistency cannot establish experimental accuracy.

## 6. Maintain documentation and learn

- Keep the project-index hook installed. Rebuild navigation from the staged
  snapshot before every commit. Never stage unrelated work to refresh it.
  Check documentation against code independently of index generation.
- Follow the [knowledge workflow](docs/AGENT_KNOWLEDGE_WORKFLOW.md). Every logical
  change includes a [documentation review](docs/DEVELOPMENT.md#code-to-documentation-entry-points).
  Update, merge, remove or retain with a reason in the same increment.
- Search for obsolete names and behavior. Update affected examples, docstrings,
  capabilities, migration notes and incoming links. Keep one authoritative
  account per topic. Preserve unique archives and failures. Link corrections.
- After substantive work record EARS (expectation, action, results, significance
  and limits) in ignored `trace.md`. Keep durable evidence in the owning guide.
- At handoff distill the trigger, action, reason and scope. Record evidence and
  status or “no new insight.” Separate observations, inferences and user decisions.
- Merge existing guidance first. Promote only supported, actionable cross-task
  insights. Keep formulas, tables, run logs, local paths and queues out of this file.
- Revise overturned guidance, insight status, navigation and affected rules together.
  Label withdrawn claims and replacements. Never silently erase failures.
- Check links, status and rule consistency. Keep this file in English, within
  150 lines and 12 KiB UTF-8. Move detail to `docs/` instead of packing long lines.
