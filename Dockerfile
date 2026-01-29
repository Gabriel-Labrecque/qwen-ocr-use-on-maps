FROM ubuntu:22.04

# Avoid prompts during installation
ENV DEBIAN_FRONTEND=noninteractive

# 1. Install system dependencies
RUN apt-get update && apt-get install -y \
    curl \
    python3 \
    python3-pip \
    zstd \
    # Added: Essential system libraries that OpenCV still needs even in headless mode
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# 2. Install Ollama
RUN curl -fsSL https://ollama.com/install.sh | sh
RUN nohup bash -c "ollama serve &" && sleep 10 && ollama pull qwen2.5vl:7b

# 3. Set up the Python environment
WORKDIR /app

RUN pip3 install --no-cache-dir \
    requests \
    numpy \
    opencv-python-headless

# 5. Running the python file
CMD ["bash", "-c", "ollama serve & python3 process_map.py"]