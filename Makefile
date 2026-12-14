PY := .venv/bin/python
NB := .venv/bin/jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=3600

.PHONY: setup data sql test quality readout uplift simulate all clean

setup:            ## create venv + install
	python3 -m venv .venv && .venv/bin/pip install -r requirements.txt && .venv/bin/pip install -e .

data:             ## download 13.9M-row dataset (~300 MB) and convert to Parquet
	$(PY) -m incrementality.data

sql:              ## run all BigQuery-dialect SQL locally in DuckDB
	$(PY) scripts/run_sql.py

test:             ## unit tests for stats / uplift / simulation code
	.venv/bin/pytest -q

quality:  ; $(NB) notebooks/01_data_quality.ipynb
readout:  ; $(NB) notebooks/02_experiment_readout.ipynb
uplift:   ; $(NB) notebooks/03_uplift_modeling.ipynb
simulate: ; $(NB) notebooks/04_budget_simulation.ipynb

all: data test sql quality readout uplift simulate   ## full pipeline (~30 min on a laptop)

clean:
	rm -rf reports/sql_outputs reports/figures/*.png reports/tableau/*.csv reports/metrics.json
