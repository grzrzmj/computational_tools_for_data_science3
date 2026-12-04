# Bots and harmful accounts on Wikipedia

Group 3, 02807 Computational Tools for Data Science, DTU, Autumn 2026.
Greg, Pablo, Swastika, Adrien.

We collected one week of English Wikipedia edits and look for accounts that distort its content:
bots, and harmful accounts such as vandals, sockpuppets and spammers. Wikipedia's own bot flag and
account blocks are the labels we check our methods against.

## How to run

Everything needed is in this repository, including the collected data (`data/raw/`, one file per day)
and the labels (`data/processed/labels.csv`).

```bash
git clone https://github.com/grzrzmj/computational_tools_for_data_science3.git
cd computational_tools_for_data_science3
pip install -r requirements.txt
python -m pytest tests/          # all tests should pass
```

Then open `notebooks/final.ipynb` and run all cells. It runs on the full week and recomputes every
result from `data/raw/` and `labels.csv` in a few minutes. Figures are saved to `figures/`.

Options in the first cell of the notebook:
* `USE_SAMPLE = True`: run on one day (`data/sample/`) instead of the full week, for a quick check.
* `RECOMPUTE = False`: read saved results from `data/processed/` instead of recomputing them.

`labels.csv` was built on 26 November 2026 from the Wikipedia API (block status and sockpuppet
categories). Rebuilding it later gives different labels, because accounts keep being blocked; see
the docstring of `src/labels.py`. The data stream only keeps about a week of history, so the data
cannot be collected again for the same period (`python -m src.collect` collects a new period).

## Project structure

```
computational_tools_for_data_science3/
├── README.md
├── TEAM.md                    roles, deadlines, data summary, decisions, contribution log
├── requirements.txt           python packages
├── .gitignore
├── data/
│   ├── raw/                   the collected week (not in git)
│   ├── processed/             labels and saved results (not in git)
│   └── sample/                one day (12 Nov) for the graders (in git)
├── notebooks/
│   └── final.ipynb            submission notebook, calls code in src/
│   └── graph_analysis.ipynb   additional notebook with graph clustering results
├── src/
│   ├── collect.py             collect edits and blocks from Wikimedia EventStreams
│   ├── config.py              paths and settings
│   ├── load.py                read and clean the collected data
│   ├── labels.py              bot / harmful / normal label per account, sockpuppet families
│   ├── features.py            behaviour features per account
│   ├── isoforest.py           Isolation Forest, our own implementation   <- outside the course
│   ├── lsh.py                 MinHash + LSH to find similar accounts     <- course: similar items
│   ├── graph.py               co-edit graph, our own Louvain             <- course: graph clustering
│   ├── evaluate.py            scores every method against the labels; saves and reads results
│   └── plots.py               the figures in final.ipynb
└── tests/                     pytest tests, one file per module
```
