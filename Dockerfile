FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc g++ git \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY pyproject.toml ./
COPY ml-agent ml-agent
COPY code-generator-agent code-generator-agent
COPY critic-agent critic-agent
COPY eda-agent eda-agent
COPY ensemble-agent ensemble-agent
COPY error-agent error-agent
COPY feature-engineer feature-engineer
COPY hyperparameter-tuner hyperparameter-tuner
COPY model-agent model-agent
COPY planner-agent planner-agent
COPY stacking-agent stacking-agent
COPY threshold-optimizer threshold-optimizer
COPY start_participant.sh .

RUN pip install --no-cache-dir -e .
RUN chmod +x start_participant.sh

EXPOSE 9009

ENTRYPOINT ["bash", "start_participant.sh"]
CMD ["--host", "0.0.0.0", "--port", "9009"]
