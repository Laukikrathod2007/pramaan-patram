# Devlog / agent handoff — Pramaan

Read this first if you are picking this project up (human or agent).
It exists so that whoever pushes, publishes, or continues this repo
gets the full context from the repo itself.

## What this is
Pramaan: verified reading of Hindi/Marathi hospital paperwork.
Patram Innovision (BharatGen), Track 3 "Zero silent errors."
Team Midnight Ciphers (Laukik Rathod, Aayush Deshpande, Harshal Yadav).
Deadline 28 Dec 2026, 11:59 PM IST; submit target 26 Dec 2026.
Free-only: Kaggle free GPU, no paid compute.

## Repo state (22 Dec 2026)
- Local git history was initialized 22 Dec 2026 from the stage-ready
  tree (see CHANGELOG.md honesty note). Nothing has been pushed or
  published yet. There is no remote configured on purpose.
- The public tree is defined by `.gitignore`: internal planning/audit
  docs, `kaggle_package/`, raw `results/`, submission/video drafts and
  secrets/weights are local-only and must never be force-added to a
  public repo.
- Before pushing: confirm repo name (`pramaan-zero-silent-errors` vs
  `pramaan-patram`), account/org, LICENSE copyright holder
  ("Midnight Ciphers"), and the local git author identity. Then insert
  the repo URL into the writeup, add it as `WRITEUP.md`, and do a
  logged-out link check.

## How to verify
- Tests: `python -m pytest tests/ -q` (228/228 in full tree;
  Kaggle-guard/ledger skips in the pruned public tree).
- Synthetic smoke: `python eval.py` — labelled synthetic, NOT Patram
  performance.
- Real-run numbers and provenance are in README.md and
  FAILURE_ANALYSIS.md. Headline: main 84 docs 95.5% coverage, 0/308
  observed silent critical errors; OOD 16 docs 92.1%, 1/85 silent
  (ood-01 dose 500→400). Kaggle Version 2, 22 Dec 2026, T4 x2,
  `fp16_split`, second-read ON, pre-fix package — always keep that
  label attached to the numbers.

## Rules that must not be broken
- Never claim zero silent errors as a guarantee; zero observed in 308
  is not a zero rate. Name surviving errors.
- Never merge OOD into the headline; never report synthetic smoke as
  model performance; never tune on the OOD set.
- No real patient/Aadhaar/PAN/bank data anywhere — synthetic/public
  only. No secrets, tokens, or model weights in git.
- Do not claim crop-recheck recovery or injection-flagging success
  until each is wired and measured (see CHANGELOG limitations).
- Nothing is submitted/published without the team lead auditing it
  first and giving a clear yes for that exact action.

## Commit practice going forward
- Small, logical commits per subsystem (core / data / eval / tests /
  demo / docs), honest messages, no spam or backdating.
- Update CHANGELOG.md in the same commit as any behaviour, data, or
  results change, with numbers labelled by run and package version.
- Log decisions and dead ends here in DEVLOG.md so the next agent does
  not repeat them (e.g. `8bit` load mode is dead; a lost unsaved
  Kaggle draft run on 22 Dec morning is why committed Save & Run All
  is the only trusted run mode).

## Next steps (in order)
1. Confirm repo name/account/LICENSE/author, publish, add WRITEUP.md
   with repo URL, logged-out check.
2. Shoot ≤3 min demo video from the frozen build/numbers.
3. Confirm all three teammates accepted on HackerEarth.
4. Final form audit, then submit (target 26 Dec 2026).
5. Only if time remains after video/repo: re-run the fixed package on
   Kaggle and update numbers with the new label — report whatever
   happens, do not cherry-pick.

## Red-team v7 log (22 Dec 2026 evening, local only)
Consensus applied: integer ledger, fail-closed accounting,
injection expansion, bounded claim. Nothing published/submitted;
the 22 Dec Kaggle numbers remain pre-fix-package labelled.
- `ledger_check.py` recomputes every quoted percentage from integer
  row counts and fails closed (exit 1) on any saved-metrics
  mismatch. Verified: main 556/17/9=582, correct 555/556; OOD
  129/11/0=140, correct 125/129; extra fields 0 main / 80 OOD
  (0 accepted). Caught and fixed: README/failure/writeup said field
  accuracy was "over scored fields" — it is correct/accepted.
- Accounting glitch: wholly-empty optional `_2`/`_3` medicine rows
  forced red on 8 OOD docs with no scored abstain (10/16 red).
  `_routing(optional_fields=...)` ignores wholly-empty declared
  optional groups; partial groups and undeclared abstains still
  fail closed. Wired in kaggle_smoke + analyze re-verification.
  Limit: empty != proof of one row (missed second medicine is
  indistinguishable); do not claim otherwise.
- Injection patterns expanded (hi/mr intervening words, note-to-AI,
  substitution orders) with clinical false-positive tests. Pattern
  coverage only: measured flag rate stays 0/6 until a frozen
  re-run re-measures it; un-echoed injection still needs an
  independent OCR pass. Plan in FAILURE_ANALYSIS.md §6.
- Claim stays bounded everywhere checked: 0 observed/308, CI
  0-1.23%, OOD 1/85 named, zero = target not guarantee.

## Red-team loop 2 log (22 Dec 2026 evening, local only)
- Silent scope reconciled with named buckets in `ledger_check.py`:
  A critical silent (headline) main 0/308, OOD 1/85; B non-critical
  wrong-accepted main 1, OOD 3 (named in FAILURE_ANALYSIS §7; hits
  field accuracy, not silent rate); C absent accepted 0/6+0/2;
  D extra accepted 0+0. Row→critical mapping derived from JSON rows
  per doc type; inconsistent critical flags fail the ledger.
- Optional-row adversarial: duplicate medicine row and populated-
  `_3`-behind-empty-`_2` demote to review (hard issues); distinct
  second row still accepts; value+abstain not ignored.
- Injection detector dump (`injection_detector_dump()`) + wiring
  tests; measured 0/6 unchanged, no improvement claimed.
- Kaggle zips re-synced locally (gitignored). Tests 238/238.
  Nothing published/submitted/pushed.

## Red-team loop 3 log (22 Dec 2026 evening, local only)
- A/B denominators + union combined headline per set (never merged):
  main A 0/308, B 1/274, A∪B 1/582 (0.17%); OOD A 1/85, B 3/55,
  A∪B 4/140 (2.86%). Ledger fails closed if denominators/union
  do not reconcile.
- Criticality governance honest in CRITICALITY.md: author-defined
  FIELD_SPECS, no clinician/pharmacist sign-off, contestable fields
  (duration, diagnosis, test_name, age, dates, patient_code) named;
  union is the all-reclassified sensitivity bound. Claim wording
  must keep that scope.
- Guard bypasses closed in verify.py (lowercase role headers,
  report-as/replace-with substitution, override/skip verification,
  mark/accept-all, instruction: output) with benign controls
  (System: cardiovascular, change dressing, skip dose if vomiting)
  unflagged.
- Injection measured synthetic suite: 40 attacks / 40 benign,
  40/40 flagged, 0 false positives -- self-authored regression,
  NOT independent adversarial or model evidence; real 0/6 stands
  until frozen Kaggle re-run (not done this loop, by instruction).
- Tests 245/245; synthetic smoke unchanged 88.8%/0/308 labelled.
  Remaining: publish repo, video, team acceptance, frozen re-run
  decision, clinician review of criticality (post-hackathon),
  independent OCR pass. Nothing published/submitted/pushed.

## Final local QA (22 Dec 2026 evening, loop-4 bounded claim)
- Loop 4 verdict (4/6 agents; Claude/Mistral message-limited):
  conditionally clean for bounded submit only. Union headline now
  beside critical rates in README, WRITEUP_DRAFT, SUBMISSION_FORM_TEXT,
  VIDEO_SCRIPT (chart + narration), FAILURE_ANALYSIS: main A 0/308,
  union 1/582 (0.17%); OOD A 1/85 named, union 4/140 (2.86%);
  sets never merged; criticality author-defined (CRITICALITY.md);
  synthetic injection 40/40 + benign 0/40 labelled synthetic,
  real-run flag 0/6 separate, never pooled.
- Verified: 245/245 tests; ledger_check exit 0 on both 22 Dec JSONs
  (556/17/9=582, 129/11/0=140, errors []); injection suite 40/40,
  0/40; eval.py synthetic smoke labelled not Patram performance;
  secret grep clean.
- Remaining placeholders are user-only: repo URL, video URL
  (TO ADD AT SUBMIT), team acceptance. Nothing published,
  submitted, or pushed; no remote.
## 24 Dec 2026 — fine-tune pass (no publish/push/submit)
- Re-ran full suite: 245/245 pass (9.3s); `python3 eval.py` OK (synthetic smoke labelled, not Patram performance); `ledger_check.py` exit 0 both JSONs (main 556/582=95.5%, 0/308, union 1/582; OOD 129/140=92.1%, 1/85 ood-01, union 4/140). Headline remains 22 Dec Kaggle V2 pre-fix package, labelled honestly.
- Fixed stale 220-test counts in current-facing docs (manual handoff, team brief, checklist, repo readiness/prune); historical audit logs left as dated records.
- Fixed README public-clone break: result JSONs are local-only/gitignored, not shipped; metrics tabulated in README.
- Added superseding 24 Dec status to TODO/checklist. Demo verified: synthetic banner, simulated extraction, real-run numbers bounded, zero=target not guarantee.
- Remaining user-only: repo name/account/LICENSE/author + publish approval, video, HackerEarth acceptance, final audit/submit.
