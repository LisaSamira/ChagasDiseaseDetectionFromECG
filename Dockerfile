FROM python:3.11.4-bullseye

## DO NOT EDIT these 3 lines.
RUN mkdir /challenge
COPY ./ /challenge
WORKDIR /challenge

## Install your dependencies here using apt install, etc.
# RUN apt-get update && apt-get install -y build-essential ...

## Include the following line if you have a requirements.txt file.
RUN pip install -r requirements.txt
