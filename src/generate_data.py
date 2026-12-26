"""Deterministic dataset generator for Used Car Price Prediction using Gradient Boosting."""

from pathlib import Path
import numpy as np
import pandas as pd


BRAND_MSRP = {
    "Maruti": 7.8,
    "Tata": 9.2,
    "Hyundai": 10.1,
    "Kia": 12.5,
    "Honda": 11.8,
    "Mahindra": 14.0,
    "Toyota": 17.2,
    "Skoda": 15.8,
    "Audi": 46.0,
}


def generate_used_car_listings(n_samples: int = 3000, seed: int = 105) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    brands = list(BRAND_MSRP.keys())
    brand = rng.choice(brands, size=n_samples, p=[0.20, 0.14, 0.17, 0.10, 0.10, 0.10, 0.09, 0.05, 0.05])
    body_type = np.where(
        brand == "Mahindra",
        "SUV",
        rng.choice(["Hatchback", "Sedan", "Compact SUV", "SUV"], size=n_samples, p=[0.28, 0.24, 0.26, 0.22]),
    )
    car_age = rng.integers(1, 16, size=n_samples)
    km_driven = (car_age * rng.normal(11200, 3400, size=n_samples).clip(3500, 24000)).round().astype(int)
    fuel_type = rng.choice(["Petrol", "Diesel", "CNG", "Hybrid", "Electric"], size=n_samples, p=[0.46, 0.35, 0.08, 0.06, 0.05])
    transmission = np.where(brand == "Audi", "Automatic", rng.choice(["Manual", "Automatic"], size=n_samples, p=[0.62, 0.38]))
    owner_count = np.where(car_age <= 3, 1, rng.choice([1, 2, 3], size=n_samples, p=[0.45, 0.40, 0.15]))
    city_tier = rng.choice(["Metro", "Tier-1", "Tier-2"], size=n_samples, p=[0.48, 0.32, 0.20])
    service_history = rng.choice(["Authorized Full", "Mixed", "Unverified"], size=n_samples, p=[0.52, 0.33, 0.15])
    warranty_active = np.where((car_age <= 4) & (service_history == "Authorized Full"), 1, 0)

    engine_cc = np.where(
        fuel_type == "Electric",
        0,
        (1050 + (body_type == "Sedan") * 380 + (body_type == "Compact SUV") * 350 + (body_type == "SUV") * 850 + rng.normal(0, 120, n_samples))
        .clip(800, 3200)
        .round(-1)
        .astype(int),
    )
    power_bhp = np.round(
        np.where(fuel_type == "Electric", 148 + (brand == "Audi") * 120, engine_cc * 0.074)
        + (brand == "Audi") * 45
        + rng.normal(0, 9.0, n_samples),
        1,
    ).clip(55.0, 360.0)
    mileage_kmpl = np.round(
        np.where(
            fuel_type == "Electric",
            0.0,
            22.8 - 0.0036 * np.maximum(engine_cc - 1000, 0) + (fuel_type == "Diesel") * 2.7 + (fuel_type == "Hybrid") * 5.0 + rng.normal(0, 1.3, n_samples),
        ),
        2,
    ).clip(0.0, 32.0)

    base = np.array([BRAND_MSRP[b] for b in brand])
    body_mult = np.where(body_type == "Hatchback", 0.85, np.where(body_type == "Sedan", 1.12, np.where(body_type == "Compact SUV", 1.18, 1.38)))
    trans_mult = np.where(transmission == "Automatic", 1.12, 1.0)
    fuel_mult = np.where(fuel_type == "Electric", 1.22, np.where(fuel_type == "Hybrid", 1.16, np.where(fuel_type == "Diesel", 1.07, 1.0)))
    serv_mult = np.where(service_history == "Authorized Full", 1.05, np.where(service_history == "Mixed", 0.99, 0.91))
    city_mult = np.where(city_tier == "Metro", 1.04, np.where(city_tier == "Tier-1", 1.0, 0.96))
    owner_mult = np.where(owner_count == 1, 1.0, np.where(owner_count == 2, 0.87, 0.75))

    depreciation = np.exp(-0.108 * car_age) * np.exp(-0.0000026 * km_driven)
    price_lakhs = base * body_mult * trans_mult * fuel_mult * serv_mult * city_mult * owner_mult * depreciation + 0.04 * warranty_active * base
    price_lakhs = np.round((price_lakhs * rng.normal(1.0, 0.05, n_samples)).clip(1.2, 75.0), 2)

    return pd.DataFrame(
        {
            "brand": brand,
            "body_type": body_type,
            "car_age": car_age,
            "km_driven": km_driven,
            "fuel_type": fuel_type,
            "transmission": transmission,
            "owner_count": owner_count,
            "city_tier": city_tier,
            "service_history": service_history,
            "warranty_active": warranty_active,
            "engine_cc": engine_cc,
            "power_bhp": power_bhp,
            "mileage_kmpl": mileage_kmpl,
            "price_lakhs": price_lakhs,
        }
    )


def main() -> None:
    out_path = Path(__file__).resolve().parent.parent / "data" / "used_car_listings.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df = generate_used_car_listings()
    df.to_csv(out_path, index=False)
    print(f"Saved dataset with shape {df.shape} to {out_path}")


if __name__ == "__main__":
    main()
