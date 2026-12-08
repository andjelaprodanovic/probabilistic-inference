PY ?= python

.PHONY: all test experiments figures

all: test experiments figures

test:
	$(PY) -m pytest -q tests

experiments:        ## about 30 seconds in total
	$(PY) scripts/1_bayes_net.py
	$(PY) scripts/2_tracking.py

figures:
	$(PY) scripts/3_figures.py
