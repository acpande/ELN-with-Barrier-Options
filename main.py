from pathlib import Path
from pricing import PricingEngine
from greeks import GreeksCalculator

def main():
    param_file = Path("param.yaml")
    if not param_file.exists():
        raise FileNotFoundError(f"'{param_file}' not found")

    # 1) pricing in $
    print("\n=== Pricing ===")
    engine = PricingEngine(str(param_file))
    fair_price = engine.price()
    print(f"\n>>> Fair price: ${fair_price:,.2f}\n")

    # 2) Greeks:
    #print("=== Greeks ===")
    #gc = GreeksCalculator(str(param_file))
    #surfs = gc.compute_greeks()
    #gc.plot_and_save_greek_surfaces(surfs)
    #print("\nAll Greeks plots & CSVs saved under 'output/greeks/'\n")

if __name__ == "__main__":
    main()
