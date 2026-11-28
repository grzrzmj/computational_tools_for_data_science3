# Bots and harmful accounts on Wikipedia

Group 3, 02807 Computational Tools for Data Science, DTU, Autumn 2026.
Greg, Pablo, Swastika, Adrien.

We collected one week of English Wikipedia edits and look for accounts that distort its content:
bots, and harmful accounts such as vandals, sockpuppets and spammers. Wikipedia's own bot flag and
account blocks are the labels we check our methods against.

## How to run

```bash
pip install -r requirements.txt
python -m pytest tests/          # all tests should pass
```

Then open `notebooks/final.ipynb` and run all cells. By default it runs on the one-day sample in
`data/sample/`, so it works without the full data.

With the full week in `data/raw/`: set `USE_SAMPLE = False` in the notebook. Set `RECOMPUTE = False`
to read saved results from `data/processed/` instead of recomputing them.

To collect the data again (the stream only keeps about a week of history):
`python -m src.collect`. To rebuild the labels, see the docstring of `src/labels.py`.

## Project structure

```
computational_tools_for_data_science3/
├── README.md
├── TEAM.md                roles, deadlines, data summary, decisions, contribution log
├── requirements.txt       python packages
├── .gitignore
├── data/
│   ├── raw/               the collected week (not in git)
│   ├── processed/         labels and saved results (not in git)
│   └── sample/            one day (12 Nov) for the graders (in git)
├── notebooks/
│   ├── final.ipynb        submission notebook, calls code in src/
│   └── inspection.ipynb   for checking things
├── src/
│   ├── collect.py         collect edits and blocks from Wikimedia EventStreams
│   ├── config.py          paths and settings
│   ├── load.py            read and clean the collected data
│   ├── labels.py          bot / harmful / normal label per account, sockpuppet families
│   ├── features.py        behaviour features per account
│   ├── isoforest.py       Isolation Forest, our own implementation   <- outside the course
│   ├── lsh.py             MinHash + LSH to find similar accounts     <- course: similar items
│   ├── graph.py           co-edit graph, our own Louvain             <- course: graph clustering
│   ├── evaluate.py        scores every method against the labels; saves and reads results
│   └── plots.py           the figures in final.ipynb
└── tests/                 pytest tests, one file per module
```
