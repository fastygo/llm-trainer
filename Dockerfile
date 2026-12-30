# Client VPC image: API + MCP + console. Fill keys at runtime (see docs/deploy-client.md).
FROM golang:1.25-bookworm AS build
WORKDIR /src
COPY . .
ENV GOWORK=off GOTOOLCHAIN=auto
RUN CGO_ENABLED=0 go build -o /out/llm-trainer ./cmd/llm-trainer

FROM python:3.12-slim-bookworm
RUN useradd --system --home /app --uid 10001 trainer
WORKDIR /app
COPY --from=build /out/llm-trainer /usr/local/bin/llm-trainer
COPY worker /app/worker
COPY testdata /app/testdata
ENV PYTHONPATH=/app/worker
ENV LLMTRAINER_LISTEN=0.0.0.0:8080
ENV LLMTRAINER_DATA=/app/data
EXPOSE 8080
USER trainer
ENTRYPOINT ["llm-trainer"]
CMD ["serve"]
