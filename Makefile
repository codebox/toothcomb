# Load .env only for targets that actually need the secrets (e.g. `run`),
# so `make test` doesn't pull API keys into the test environment.
# Sources .env if present, no-op otherwise.
LOAD_ENV := set -a; [ -f .env ] && . ./.env; set +a;

REQUIRED_PYTHON_MINOR := 10
PYTHON_VERSION := $(shell python3 -c 'import sys; print(sys.version_info.minor)')

.PHONY: run test build clean check-python export video-setup video-prepare video-render

check-python:
	@if [ "$(PYTHON_VERSION)" -lt "$(REQUIRED_PYTHON_MINOR)" ]; then \
		echo "Error: Python 3.$(REQUIRED_PYTHON_MINOR)+ is required (found 3.$(PYTHON_VERSION))"; \
		exit 1; \
	fi

.venv: check-python
	python3 -m venv .venv
	.venv/bin/pip install --no-build-isolation -r requirements.txt

node_modules:
	npm ci

build: node_modules
	npm run build

run: .venv build
	$(LOAD_ENV) PYTHONPATH=src .venv/bin/python src/main.py

test: .venv
	PYTHONPATH=src .venv/bin/python -m pytest tests/ -v

# Export a finished analysis to JSON for the video tool: make export JOB=<job id> [OUT=file]
export: .venv
	@if [ -z "$(JOB)" ]; then echo "Usage: make export JOB=<job id> [OUT=file]"; exit 1; fi
	PYTHONPATH=src .venv/bin/python -m export $(JOB) -o $(or $(OUT),work/export/$(JOB).json)

# Video export tool (see docs/video-export-design.md). Run locally, not on the server.
video-setup: .venv
	.venv/bin/pip install -r requirements.video.txt
	.venv/bin/playwright install chromium

# make video-prepare EXPORT=work/export/<job>.json VIDEO=speech.mp4 SCRIPT=work/video/speech.yaml [BASE_URL=...]
video-prepare: .venv
	@if [ -z "$(EXPORT)" ] || [ -z "$(VIDEO)" ] || [ -z "$(SCRIPT)" ]; then echo "Usage: make video-prepare EXPORT=file VIDEO=file SCRIPT=file [BASE_URL=url]"; exit 1; fi
	$(LOAD_ENV) PYTHONPATH=src .venv/bin/python -m videoexport prepare $(EXPORT) $(VIDEO) -o $(SCRIPT) $(if $(BASE_URL),--base-url $(BASE_URL))

# make video-render SCRIPT=work/video/speech.yaml VIDEO=speech.mp4 OUT=work/video/speech.mp4
video-render: .venv
	@if [ -z "$(SCRIPT)" ] || [ -z "$(VIDEO)" ] || [ -z "$(OUT)" ]; then echo "Usage: make video-render SCRIPT=file VIDEO=file OUT=file"; exit 1; fi
	PYTHONPATH=src .venv/bin/python -m videoexport render $(SCRIPT) $(VIDEO) -o $(OUT)

clean:
	rm -rf .venv node_modules web/js/bundle.js web/js/bundle.js.map
