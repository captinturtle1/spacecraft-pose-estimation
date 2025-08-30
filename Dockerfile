FROM python:3.9-slim

WORKDIR /app
ENV PYTHONPATH=/app

COPY requirements.txt .

RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

COPY entrypoint.sh .
RUN chmod +x entrypoint.sh

COPY ./src ./src
COPY ./outputs ./outputs
COPY ./tests ./tests

EXPOSE 8000

ENTRYPOINT ["./entrypoint.sh"]

CMD ["predict"]