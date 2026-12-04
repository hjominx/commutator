.PHONY: install test test-fast validate

install:
	pip install -e ".[dev,train]"

test:            ## full suite (~2.5 min, phantom injections included)
	pytest -q

test-fast:       ## field, degradation, metrics (seconds)
	pytest -q tests/test_field.py tests/test_degrade.py tests/test_kappa.py

validate:        ## regenerate docs/*_validation.md and figures
	python scripts/validate_phantom.py
	python scripts/validate_degradation.py   # needs nilearn (ships the MNI152 template offline)
