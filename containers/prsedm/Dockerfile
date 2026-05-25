FROM python:3.11-bullseye
RUN apt-get update && apt-get install -y \
    openjdk-11-jre-headless \
    g++ \
    libopenblas-base liblapack3

RUN pip install prsedm==1.0.3 hail
