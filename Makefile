install:
	pip install -r requirements.txt

test:
	pytest

docker-build:
	docker build -t my-python-app .

docker-run:
	docker run -p 5000:5000 my-python-app
