.PHONY: install run debug lint lint-strict test clean fclean

MYPY_FLAGS := --warn-return-any --warn-unused-ignores --ignore-missing-imports \
	--disallow-untyped-defs --check-untyped-defs

install:
	uv sync

run: install
	uv run python -m src

debug: install
	uv run python -m pdb -m src

lint: install
	uv run flake8 src
	uv run mypy src $(MYPY_FLAGS)

lint-strict: install
	uv run flake8 src
	uv run mypy src --strict

test: install
	uv run pytest

clean:
	find . \( -name "__pycache__" -o -name ".mypy_cache" -o -name ".pytest_cache" \) \
		-type d -exec rm -rf {} +

fclean: clean
	rm -rf .venv
