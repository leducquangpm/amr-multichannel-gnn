.PHONY: help test fixture clean all report
PY ?= python3
CONFIG ?= config.yaml

help:
	@echo "make test      run the whole pipeline on a synthetic fixture (~2 min)"
	@echo "make all       run the pipeline on CONFIG=$(CONFIG)"
	@echo "make report    rebuild the report from existing results"
	@echo "make clean     remove fixture output"

test:
	$(PY) tests/run_fixture_test.py

all:
	$(PY) run_all.py --config $(CONFIG)

report:
	$(PY) run_all.py --config $(CONFIG) --from 7 --to 7

clean:
	rm -rf .fixture

model_pipeline.py: tools_make_model_pipeline.py shims/*.old shims/*.new
	@echo "regenerate from the study notebook:"
	@echo "  $(PY) tools_make_model_pipeline.py --notebook <nb>.ipynb --out $@"
