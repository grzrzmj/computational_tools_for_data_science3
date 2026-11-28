# Team

## Roles

| Stream | Owner | Code | Report section |
|---|---|---|---|
| 1. Data, labels and results | Greg | `collect.py`, `load.py`, `labels.py`, `evaluate.py`, `final.ipynb` | Summary, data and labels, evaluation |
| 2. Behaviour + Isolation Forest | Pablo | `features.py`, `isoforest.py` | Outside method |
| 3. LSH | Swastika | `lsh.py`, `test_lsh.py` | LSH |
| 4. Graph clustering | Adrien | `graph.py` | Graph clustering |

Everyone writes the discussion of their own part.

## Milestones

| Date | Milestone | Status |
|---|---|---|
| Tue 17 Nov | Data collected | Done |
| Thu 19 Nov | `load.py` and `labels.py` ready | Done |
| Thu 26 Nov | API labels fetched; all methods run on the full week; `evaluate.py` and `final.ipynb` ready | Done |
| Sunday 29 Nov | Last changes to each method | |
| Monday 30 Nov | Final run of `final.ipynb` on the full week; results frozen | |
| Wed 3 Dec | Full report draft| |
| Thu 3 Dec | Final read-through, contribution log complete | |
| **Fri 4 Dec 23:59** | **Submit on DTU Learn** | |

## Data summary

| | |
|---|---|
| Source | Wikimedia EventStreams (`recentchange`), English Wikipedia |
| Period | 10 Nov 2026 00:17 to 17 Nov 2026 ~18:00 UTC |
| Edits | 1,406,381 (34 duplicates removed) |
| Accounts | 83,639 |
| Bots | 114 accounts, 33% of all edits |
| Harmful (blocked) | 2,234 accounts (483 of them blocked after the window, found through the API on 26 Nov) |
| Block categories | sock 983, disruptive 459, vandal 409, spam 269, other 111, unapproved bot 4; not counted as harmful: username 32, self-requested 2 |
| Sockpuppet families | 61 families with 2+ accounts (258 accounts) |
| Sample for graders | `data/sample/`: 12 Nov, 240,050 edits, 19,169 accounts |

## Open tasks

- [x] Check block reasons in `other` and refine the categories (276 -> 111)
- [x] Run `fetch_sock_categories` to find sockpuppet families
- [x] Run `fetch_block_status` (26 Nov)
- [x] Make `data/sample/` for the graders
- [x] Swastika: last changes to `lsh.py`; then rerun `final.ipynb`
- [x] Check the 20 most suspicious unlabelled accounts by hand (last cell of `final.ipynb`)
- [x] Final run of `final.ipynb` on the full week, saved with outputs

## Contribution log (required in the submission)

| Member | Main responsibilities | Code written | Report sections written |
|---|---|---|---|
| Greg | Data collection, labels, evaluation, integration | `collect.py`, `load.py`, `labels.py`, `evaluate.py`, `final.ipynb`, `run_and_save` in each method (drafted with AI assistance, then tested and adapted) | |
| | | | |
| | | | |
| | | | |

## Decisions log

| Date | Decision | Reason |
|---|---|---|
| 12 Nov | Wikipedia instead of X or Reddit | Free live data with built-in labels. X's API is paid; Reddit closed self-service API access |
| 17 Nov | Target bots and harmful accounts, not only bots | Wikipedia's bot flag marks approved, useful bots. Blocks give labels for harmful accounts |
| 17 Nov | Collect one week | The stream keeps about 8 days of history; one week gives enough labelled accounts |
| 18 Nov | Keep temporary accounts | Much of the vandalism comes from them |
| 18 Nov | Keep all namespaces, not only articles | Harmful accounts act a lot on talk pages and sandboxes |
| 18 Nov | Harmful = blocked, except username-only blocks and lifted blocks | Those blocks don't mean harmful behaviour |
| 18 Nov | Isolation Forest as the outside method | File named `isoforest.py`  |
| 26 Nov | Blocks made after the window also count as harmful | Admins often block days later; checked through the API |
| 26 Nov | Self-requested blocks not harmful; block evasion counts as sockpuppetry | Refined after reading the block reasons |
| 26 Nov | One shared evaluation (`evaluate.py`); results saved to `data/processed/` | All methods judged the same way; `final.ipynb` reads saved results |
| 26 Nov | Isolation Forest main result uses behaviour features only | `reverted_rate` is too close to the label; reported separately as `isoforest_all` |
