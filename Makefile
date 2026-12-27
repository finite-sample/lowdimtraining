.PHONY: check ci-docker

PYTHON_IMAGE ?= python:3.13

check:
	python -m black --check *.py
	python -m isort --check-only *.py
	python -m flake8 *.py
	python -m pytest -p no:cacheprovider -q

ci-docker:
	docker run --rm -v "$(CURDIR):/work:ro" -w /work -e PYTHONDONTWRITEBYTECODE=1 \
		-e OMP_NUM_THREADS=1 -e PIP_NO_CACHE_DIR=1 $(PYTHON_IMAGE) sh -ec \
		'if [ "$$(uname -m)" = x86_64 ]; then pip install -q --index-url https://download.pytorch.org/whl/cpu torch==2.10.0; fi; \
		pip install -q -r requirements.txt pytest black==26.5.1 isort==8.0.1 flake8 && make check'
