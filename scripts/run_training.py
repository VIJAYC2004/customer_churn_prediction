from src.data_preprocessing import run_full_cleaning_pipeline
from src.train import train_models


def main():
    print("Running data cleaning...")
    run_full_cleaning_pipeline()
    print("Data cleaning finished.")

    print("Training models...")
    train_models()
    print("Training finished. Models saved in 'models/'.")


if __name__ == "__main__":
    main()
