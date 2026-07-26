UV 					:= $(HOME)/.local/bin/uv
HOME_OR_SGOINFRE	:= $(shell [ -d /sgoinfre/$(USER) ] && echo /sgoinfre/$(USER) || echo $(HOME))
UV_ENV				:= UV_CACHE_DIR=$(HOME_OR_SGOINFRE)/.cache/uv UV_PROJECT_ENVIRONMENT=$(HOME_OR_SGOINFRE)/projects/call_me_maybe/.venv HF_HOME=$(HOME_OR_SGOINFRE)/.cache/huggingface

ARGS				?=

.PHONY: install run debug lint lint-strict clean fclean test

install:
	@command -v $(UV) >/dev/null 2>&1 || curl -LsSf https://astral.sh/uv/install.sh | sh
	mkdir -p $(HOME_OR_SGOINFRE)/.venv
	mkdir -p $(HOME_OR_SGOINFRE)/.cache/uv
	mkdir -p $(HOME_OR_SGOINFRE)/.cache/huggingface
	$(UV_ENV) $(UV) sync

run: install
	$(UV_ENV) $(UV) run python -B -m src $(ARGS)

debug: install
	$(UV_ENV) $(UV) run python -B -m pdb -m src

lint: install
	$(UV_ENV) $(UV) run flake8 .
	$(UV_ENV) $(UV) run mypy . --warn-return-any --warn-unused-ignores --ignore-missing-imports --disallow-untyped-defs --check-untyped-defs

lint-strict: install
	$(UV_ENV) $(UV) run flake8 .
	$(UV_ENV) $(UV) run mypy . --strict

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} +
	find . -type d -name ".mypy_cache" -exec rm -rf {} +
	rm -rf data/output

fclean: clean
	rm -rf $(HOME_OR_SGOINFRE)/projects/call_me_maybe/.venv

test: install
	$(UV_ENV) $(UV) run pytest
