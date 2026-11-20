# Team

## Roles

| Stream | Owner | Code | Report section |
|---|---|---|---|
| 1. Data, labels and results | Greg | `collect.py`, `load.py`, `labels.py`, `evaluate.py`, `final.ipynb` | Summary, data and labels, evaluation |
| 2. Behaviour + Isolation Forest | Pablo | `features.py`, `iforest.py` | Outside method |
| 3. LSH | Swastika | `lsh.py`, `test_lsh.py` | LSH |
| 4. Graph clustering | Adrien | `graph.py` | Graph clustering |

Everyone writes the discussion of their own part.

## Milestones

| Date | Milestone | Status |
|---|---|---|
| Tue 17 Nov | Data collected | Done |
| Thu 19 Nov | `load.py` and `labels.py` ready | Done |
| Sunday 29 Nov | All methods run on the full week; run the block-status check | |
| Monday 30 Nov | Results frozen | |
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
| Bots | 105 accounts, 33% of all edits |
| Harmful (blocked) | 1,753 accounts |
| Block categories | sock 595, vandal 361, disruptive 288, other 276, spam 233, username 25 (not counted as harmful) |

## Open tasks

- [ ] Check block reasons in `other` and refine the categories
- [ ] Run `fetch_sock_categories` to find sockpuppet families
- [ ] Run `fetch_block_status` around 26 Nov (catches blocks after the window)
- [ ] Make `data/sample/` for the graders

## Contribution log (required in the submission)

| Member | Main responsibilities | Code written | Report sections written |
|---|---|---|---|
| Greg | Data collection, labels, integration | `collect.py`; `load.py`, `labels.py` drafted with AI assistance, then tested and adapted | |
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
