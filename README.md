# Cognitive digital twin from EEG

25 people wore a 14-channel headset while they did five kinds of puzzles. This project builds a model of each person that updates after every answer, and tests whether it can predict what they do next.

**[Open the dashboard](https://aspect022.github.io/Emotive/)**

[![Watch the demo](docs/cover.webp)](https://github.com/Aspect022/Emotive/releases/tag/demo-video)

![The dashboard for participant P01: ability in five tasks, suggestions, and a chart of every answer](docs/dashboard.webp)

## What we found

**The twin predicts answers better than a group average.** Each person was predicted by a model fitted on the other 24.

| | Group average | Twin |
| --- | --- | --- |
| Next answer, right or wrong (AUC, 0.5 is guessing) | 0.71 | 0.78 |
| Score out of 10 on a task not seen yet (average error) | 1.42 | 1.07 |

A simple Elo rating does nearly as well: 0.77 and 1.12.

**Telling the task from EEG alone doesn't yet work on new people.** There are five tasks, so guessing gets 20%.

| Test | Best model | Right |
| --- | --- | --- |
| People the model has never seen, 46 classic models | AdaBoost | 29% |
| People the model has never seen, 3 neural networks | TinyCNN | 24% |
| Windows of the same people, split at random | LightGBM | 73% |

The 73% is much too optimistic. It comes from 1-second windows that overlap by 75% and were split at random, so nearly the same window can be in both training and testing. The figures and reports in this repo that mention 73% use that split.

## How it works

1. `run_pipeline.py` inspects the recordings and lines them up with the answers from the test website. `run_full_pipeline.py` then cleans the signal and cuts it into 2,908 trials of 4 seconds.
2. `build_digital_twin.py` fits the twins, tests them and writes the data behind the dashboard.
3. `index.html` shows it all, including a simulator where you can add answers and watch a twin change.

`run_ml_models.py` and `run_final_73pct_pipeline.py` train the classic models, and `start.py` runs four larger neural networks on a GPU.

## Run it

The dashboard needs no installation:

```bash
python -m http.server
```

Then open http://localhost:8000.

To check the maths behind the twin:

```bash
pip install -r requirements.txt pytest
python -m pytest tests -q
```

Training needs the raw recordings, which aren't public.

## Privacy

Participants appear only as P01 to P25. Names, emails, recording files, original ids and session times are not in this repo or its history, and a [test](tests/test_no_personal_data.py) fails if one gets in.

## License

[MIT](LICENSE)
