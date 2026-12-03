import argparse
import json
from importlib.resources import files
from pathlib import Path

import pandas as pd


PROJECT_DIR = Path(__file__).resolve().parent
LOG_DIR = PROJECT_DIR / "yearbook_work" / "logs"
RAW_LOG = LOG_DIR / "emissions.csv"


def normalize_emissions(country_code):
    country_code = country_code.strip().upper()
    if len(country_code) != 3 or not country_code.isalpha():
        raise ValueError("country code must be a three-letter ISO country code")
    if not RAW_LOG.is_file():
        raise FileNotFoundError("CodeCarbon log not found: " + str(RAW_LOG))

    mix_path = files("codecarbon").joinpath(
        "data/private_infra/global_energy_mix.json"
    )
    energy_mix = json.loads(mix_path.read_text(encoding="utf-8"))
    if country_code not in energy_mix:
        raise ValueError("CodeCarbon has no grid-intensity entry for " + country_code)
    grid = energy_mix[country_code]
    intensity = float(grid["carbon_intensity"])

    ledger = pd.read_csv(RAW_LOG)
    energy_column = (
        "energy_consumed"
        if "energy_consumed" in ledger
        else "energy_consumed_kwh"
    )
    if "codecarbon_emissions_raw" not in ledger:
        ledger["codecarbon_emissions_raw"] = ledger["emissions"]
    if "codecarbon_country_name_raw" not in ledger:
        ledger["codecarbon_country_name_raw"] = ledger.get("country_name")
    if "codecarbon_country_iso_code_raw" not in ledger:
        ledger["codecarbon_country_iso_code_raw"] = ledger.get("country_iso_code")

    ledger["carbon_intensity_g_per_kwh"] = intensity
    ledger["emissions"] = ledger[energy_column] * intensity / 1000.0
    ledger["country_name"] = grid["country_name"]
    ledger["country_iso_code"] = country_code
    ledger["normalization_basis"] = (
        "CodeCarbon %s grid intensity for each run's recorded kWh; raw "
        "CodeCarbon emissions and geolocation retained in *_raw columns."
        % grid.get("year", "current")
    )

    output = LOG_DIR / ("emissions_normalized_%s.csv" % country_code)
    ledger.to_csv(output, index=False)
    return output, ledger, grid, energy_column


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Create a separate CodeCarbon emissions ledger using one explicit "
            "country grid factor; the original emissions.csv is never modified."
        )
    )
    parser.add_argument(
        "--country-code",
        required=True,
        help="Three-letter ISO country code for the machine's physical location, e.g. TUR",
    )
    args = parser.parse_args()
    try:
        output, ledger, grid, energy_column = normalize_emissions(args.country_code)
    except ValueError as error:
        parser.error(str(error))

    print("Raw log preserved:", RAW_LOG)
    print("Normalized ledger:", output)
    print("Runs:", len(ledger))
    print("Assumed physical country:", grid["country_name"], args.country_code.upper())
    print("Grid intensity: %.2f gCO2e/kWh (CodeCarbon data year %s)" % (
        grid["carbon_intensity"], grid.get("year", "unknown")
    ))
    print("Total energy: %.6f kWh" % ledger[energy_column].sum())
    print("Normalized total: %.6f kgCO2eq" % ledger["emissions"].sum())
    print(
        "Original recorded locations:",
        ledger["codecarbon_country_name_raw"].value_counts(dropna=False).to_dict(),
    )


if __name__ == "__main__":
    main()
