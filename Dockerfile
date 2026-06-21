# Use an official Python runtime as a parent image
FROM python:3.13-slim

# Set environment variables to prevent OpenBLAS/OpenMP multithreading deadlocks inside container resources
ENV OPENBLAS_NUM_THREADS=1
ENV OMP_NUM_THREADS=1
ENV MKL_NUM_THREADS=1
ENV NUMEXPR_NUM_THREADS=1

# Set the working directory in the container
WORKDIR /app

# Install system dependencies needed for compiling ML packages
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Copy the requirements file into the container
COPY requirements.txt .

# Install dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy the current directory contents into the container
COPY . .

# Expose port 7860 (Hugging Face expects port 7860 by default for Docker Spaces)
EXPOSE 7860

# Run streamlit
CMD ["streamlit", "run", "app.py", "--server.port", "7860", "--server.address", "0.0.0.0"]
