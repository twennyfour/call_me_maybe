UV_DIR					:= uv
UV 						:= $(UV_DIR)/uv

UV_PROJECT_ENVIRONMENT	:= .venv
CACHE_DIR				:= .cache
UV_CACHE_DIR			:= $(CACHE_DIR)/uv
HF_HOME					:= $(CACHE_DIR)/huggingface

UV_ENV					:= UV_CACHE_DIR=$(UV_CACHE_DIR) UV_PROJECT_ENVIRONMENT=$(UV_PROJECT_ENVIRONMENT) HF_HOME=$(HF_HOME)

ARGS					?=

.PHONY: install run debug lint lint-strict clean fclean test

install:
	@command -v $(UV) >/dev/null 2>&1 || curl -LsSf https://astral.sh/uv/install.sh | env UV_UNMANAGED_INSTALL="$(UV_DIR)" sh
	mkdir -p $(UV_PROJECT_ENVIRONMENT)
	mkdir -p $(UV_CACHE_DIR)
	mkdir -p $(HF_HOME)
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
	find . -type d -name ".pytest_cache" -exec rm -rf {} +
	rm -rf data/output

fclean: clean
	rm -rf $(UV_PROJECT_ENVIRONMENT)
	rm -rf $(CACHE_DIR)
	rm -rf $(UV_DIR)

test: install
	$(UV_ENV) $(UV) run pytest
