# The Model They Want to Act On

I compare churn prediction with discount targeting using simulated randomized data. My analysis includes model selection, leakage checks, calibration, retention value calculations, and a comparison of risk targeting with T-learner and S-learner uplift models.

## Files

- `Econ_5200_PS5.ipynb`: executed analysis, figures, and engagement memo.
- `src/churn_pipeline.py`: preprocessing pipeline, evaluation functions, targeting calculations, and leakage assertions.
- `ai-appendix.md`: Phase 4 prompts, complete responses, revisions, and AI-use account.
- `engagement_memo.md`: a separate copy of the notebook’s memo.
- `results/`: simulated data, output tables, figures, and headline numbers.
- `requirements.txt`: package versions used to run the analysis.

## Running the notebook

Open `Econ_5200_PS5.ipynb` in Google Colab or Jupyter and run every cell from top to bottom.

The notebook generates the simulated data, creates the `src/` and `results/` folders, and writes the Python module. No API key or external dataset is required.

For a local Python environment, install the dependencies:

```bash
python -m pip install -r requirements.txt
```

To run the module’s standalone example:

```bash
python -m src.churn_pipeline
```

The example fits a model, evaluates held-out customers, calculates targeting value, and checks that the leakage assertion rejects contaminated preprocessing.

## Main findings

The churn model identifies customers who are more likely to cancel, but that ranking does not identify who would respond to a discount.

The uplift learners improve targeting relative to churn risk in the recorded simulation truth, but their estimated effects remain noisy. Neither learner produces positive expected net contribution at the evaluated 20% targeting depth.

I recommend a randomized discount experiment and independent policy evaluation before deploying discount targeting.

## Reproducibility

I use a fixed random seed. The final “Truth and headline numbers” code cell prints the simulation parameters and the numbers used in the engagement memo, together with their source sections.
