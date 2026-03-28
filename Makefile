.PHONY: install test run docker report infra ingest clean

install:
	pip install -e ".[dev]"

test:
	pytest tests/ -v --tb=short

run:
	python main.py --solar Solar.CSV --wind Wind.xlsx --max-curtailment 0.10

report:
	python main.py --solar Solar.CSV --wind Wind.xlsx --max-curtailment 0.10 --report

docker-build:
	docker build -t baseload-optimizer .

docker-run:
	docker run --rm -v $$(pwd):/data -v $$(pwd)/output:/app/output \
		baseload-optimizer --solar /data/Solar.CSV --wind /data/Wind.xlsx --report

# ── azure infrastructure ──

infra-plan:
	cd infra && terraform init && terraform plan

infra-apply:
	cd infra && terraform init && terraform apply -auto-approve

infra-destroy:
	cd infra && terraform destroy -auto-approve

# ── azure ingestion ──

ingest:
	python src/azure_ingest.py --solar Solar.CSV --wind Wind.xlsx --report output/report.json

ingest-results-only:
	python src/azure_ingest.py --solar Solar.CSV --wind Wind.xlsx --skip-telemetry

# ── full pipeline (local) ──

pipeline: test report ingest
	@echo "Pipeline complete: test → optimize → ingest to Azure"

clean:
	rm -rf output/*.png output/report.json __pycache__ src/__pycache__ tests/__pycache__
