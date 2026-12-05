IMAGE ?= yubi-bond-pricing:1.0

.PHONY: run build test bench run-local test-local

# ONE command: build the container and run the whole demo (sample data, invariant checks, benchmark)
run: build
	docker run --rm -v "$(CURDIR)/out:/app/out" $(IMAGE)

build:
	docker build -t $(IMAGE) .

test: build
	docker run --rm $(IMAGE) python -m unittest discover -s tests -t . -v

bench: build
	docker run --rm $(IMAGE) python -m bondengine benchmark --n 100000

# Without Docker (needs Python 3.12 and `pip install -r requirements.lock`)
run-local:
	PYTHONPATH=src python3 -m bondengine demo

test-local:
	PYTHONPATH=src python3 -m unittest discover -s tests -t .
