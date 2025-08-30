# Use an official Python runtime as a parent image
FROM python:3.9-slim

# Set the working directory in the container
WORKDIR /app
ENV PYTHONPATH=/app

# Copy the dependencies file to the working directory
COPY requirements.txt .

# Install any needed packages specified in requirements.txt
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# --- Changes Start Here ---

# Copy the entrypoint script
COPY entrypoint.sh .
# Make the entrypoint script executable
RUN chmod +x entrypoint.sh

# Copy the rest of the application's code to the working directory
COPY ./src ./src
COPY ./outputs ./outputs
COPY ./tests ./tests

EXPOSE 8000

# Set the entrypoint to our script
ENTRYPOINT ["./entrypoint.sh"]

# Set the default command to "predict".
# This means if you run the container with no arguments, it will start the API server.
CMD ["predict"]