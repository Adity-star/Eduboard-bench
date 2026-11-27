.PHONY: validate-prompts test

validate-prompts:
	python scripts/validate_prompts.py

test:
	pytest -q