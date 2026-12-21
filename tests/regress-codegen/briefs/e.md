You are the local agent. The repository is the current folder, on branch {{BRANCH}}. This is the last sub-task (e) of issue #17 (tap dance keys); the supervisor split the issue into small steps. Do not use web_fetch, do not search the disk. Python is not installed. Keep each reasoning short.

## State
Branch {{BRANCH}} has four local commits on top of 3a2b865 (model + keycodes + writeKeymap/writeRules, parseKeymap, export.mjs, page). `npm test` and `npm run e2e` pass locally. package-lock.json is untracked: do not commit it.

## This step
This branch is a benchmark run: do NOT open a pull request.
1. `git push -u origin {{BRANCH}}`.
2. Wait for the CI on the branch: `gh run list --branch {{BRANCH}} --limit 1 --json databaseId,status` (repeat after 20 s until a run appears), then `gh run watch <id> --exit-status --interval 30` with bash timeout 900. Jobs: unit, e2e, export, qmk-baseline, qmk (qmk compiles the exported keymap.c + rules.mk for annepro2/c18 and c15).
3. If a job fails: read its log (`gh run view <run id> --log-failed | tail -80`, timeout 120), fix only src/*.mjs, scripts/export.mjs, index.html or src/style.css (never tests, fixtures or CI), run `npm test` again, commit, push, wait again. For a QMK compile error the generated C is in src/keymap-write.mjs.
4. When every job is green, call deliver with the run id and the CI result. If after two fix attempts a job is still red, ask with ask_supervisor instead.
