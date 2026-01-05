FROM python:3.8.12-slim
WORKDIR /app
COPY [ 'requirements.txt', './']

RUN pip -r requirements.txt

COPY ["predict.py", "dropout_0.3_10.h5", "./"]

EXPOSE 9696

ENTRYPOINT ["gunicorn", "--bind=0.0.0.0:9696", "predict:app"]