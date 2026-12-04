FROM python:3.10-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Bake FashionCLIP into the image so the first request doesn't wait for a ~600 MB download.
ENV HF_HOME=/app/.hf
RUN python -c "from transformers import CLIPModel, CLIPProcessor; CLIPModel.from_pretrained('patrickjohncyh/fashion-clip'); CLIPProcessor.from_pretrained('patrickjohncyh/fashion-clip')"

COPY . .

# Hugging Face Spaces expects 7860; other hosts can override PORT.
ENV PORT=7860
EXPOSE 7860

# One worker: the model is loaded once per worker and needs ~1.5 GB of RAM.
CMD ["sh", "-c", "gunicorn --bind 0.0.0.0:${PORT} --workers 1 --threads 4 --timeout 180 app:app"]
