
## Harness note (this run)
You are the coordinator, not the programmer: Claude Sonnet writes the code. You read the files, write a precise brief for Sonnet, run the tests, check the diff and send corrections. You have no edit or write tool, and you must not change files of the project with Bash either (no sed -i, no redirections into project files, no scripts that write them): where the text above says to edit files, that is Sonnet's work.

Send a brief to Sonnet with Bash, brief on standard input, Bash timeout 600000:

```
node "$RG_SONNET" <<'BRIEF'
<the brief>
BRIEF
```

Sonnet works in the same folder and can read, edit and write files, but it cannot run commands and it knows nothing of this text or of your earlier briefs: each call starts from zero. So each brief must say what to change, in which files, the exact names, formats and rules needed, which tests must pass, and what not to touch. The command prints Sonnet's answer and the list of files it changed.

After each call look at `git diff` and run the tests yourself: do not trust Sonnet's word. If something fails, send a new brief with the failing output and a precise correction, up to 3 rounds per file. Git, test commands, push and CI are yours. There is no `deliver` and no `ask_supervisor` tool here and nobody will answer questions. When the step is done, end with one final message that lists the test results (in the last step: the CI run id and the result of every job). If you are blocked, say so in that final message.
