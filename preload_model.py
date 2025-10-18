from sentence_transformers import SentenceTransformer

model_name = 'all-MiniLM-L6-v2'

if __name__ == "__main__":
    try:
        print(f"Attempting to download and cache model: {model_name}")
        SentenceTransformer(model_name)
        print(f"Successfully downloaded and cached {model_name}")
    except Exception as e:
        print(f"Error downloading model {model_name}: {e}")
        raise  # Re-raise the exception to fail the build if download fails
