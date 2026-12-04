IMAGE ?= lantern:local
OUT ?= $(CURDIR)/out
UV ?= uv

.PHONY: run run-local test test-fast lint typecheck bench report stress clean coverage

run:  ## THE one command: build the container and run the demo end to end, offline
	docker build -t $(IMAGE) .
	mkdir -p "$(OUT)"
	docker run --rm --network none --user "$$(id -u):$$(id -g)" -v "$(OUT):/app/out" $(IMAGE)

run-local:
	$(UV) run --frozen lantern run --out out

test:
	$(UV) run --frozen pytest

test-fast:
	$(UV) run --frozen pytest -m "not slow"

lint:
	$(UV) run --frozen ruff check src tests
	$(UV) run --frozen ruff format --check src tests

typecheck:
	$(UV) run --frozen mypy

bench:
	$(UV) run --frozen lantern bench --out bench

report:
	$(UV) run --frozen lantern run --out out

stress:
	$(UV) run --frozen lantern stress --scenario all --out out/stress

clean:
	rm -rf out .pytest_cache .mypy_cache .ruff_cache .coverage htmlcov

coverage:  ## coverage gate on the numerical core (>= 90%)
	$(UV) run --frozen pytest --cov=lantern.pricing --cov=lantern.curve --cov=lantern.model --cov=lantern.calibration --cov-report=term --cov-fail-under=90
