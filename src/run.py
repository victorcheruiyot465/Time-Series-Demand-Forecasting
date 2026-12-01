from src.data import save_data
from src.features import make_supervised
from src.modeling import evaluate_forecasts

def main():
    raw = save_data()
    supervised = make_supervised(raw)
    result = evaluate_forecasts(supervised)
    print("Forecast metrics:", result)

if __name__ == "__main__":
    main()
