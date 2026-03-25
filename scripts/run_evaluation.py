from src.evaluate import evaluate_all_models


def main():
    print("Evaluating models...")
    evaluate_all_models()
    print("Evaluation finished. Figures saved in 'reports/figures/'.")
    

if __name__ == "__main__":
    main()
