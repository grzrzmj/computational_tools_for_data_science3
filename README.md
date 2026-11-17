# Welcome to group 3 repo for 02807 - Computational Tools For Data Science
## Project structure

```
computational_tools_for_data_science3/
├── README.md              setup
├── requirements.txt       python packages 
├── .gitignore             
├── data/                  all data
│   ├── processed/         cleaned tables and bot labels (not in git)
│   ├── raw/               edits as collected (not in git)
│   └── sample/            small sample for the graders (in git)
├── notebooks/             where results and figures are shown
│   └── final.ipynb        submission notebook, calls code in src/
│   └── inspection.ipynb   for checking stuff
├── src/                   code 
│   ├── __init__.py        make src importable from notebooks
│   ├── collect.py         download edits from Wikimedia
│   ├── config.py          paths and setttings used by every file
│   ├── evaluate.py        score each method against the bot labels
│   ├── features.py        behaviour numbers for each user
│   ├── graph.py           co-edit graph and Louvain clustering <- course feature graph clustering algorythms
│   ├── labels.py          which accounts are flagged as bots
│   ├── load.py            read and cleans the collected data
│   ├── lsh.py             minHash and LSH to find similar editors <- course feature lsh and minhash
│   └── if.py              isolation Forest <- the thing from outside the course
└── tests/                 code tests
    ├── conftest.py        fake data shared by the tests
    ├── test_lsh.py        test for the LSH code
    └── test_pipeline.py   run the whole pipeline end to end
```