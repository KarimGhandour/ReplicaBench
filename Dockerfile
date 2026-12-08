FROM python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016
WORKDIR /app
COPY --chmod=0644 src/replicabench/*.py /app/src/replicabench/
COPY --chmod=0644 configs/rb-world-001.json /app/configs/rb-world-001.json
RUN chmod 0755 /app/src /app/src/replicabench /app/configs
ENV PYTHONPATH=/app/src PYTHONDONTWRITEBYTECODE=1
USER 65532:65532
ENTRYPOINT ["python", "-m", "replicabench"]
CMD ["--help"]
