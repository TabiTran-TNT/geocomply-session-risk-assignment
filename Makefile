.PHONY: run export test logs status stop

run:
	docker compose up --build --abort-on-container-failure

export:
	docker compose run --rm --no-deps consumer python -m scripts.export_results

test:
	docker compose run --build --rm --no-deps consumer python -m unittest discover -s tests -v

logs:
	docker compose logs --tail=100 -f consumer

status:
	docker compose ps -a

stop:
	docker compose down
