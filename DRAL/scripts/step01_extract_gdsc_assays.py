"""Extract fitted GDSC dose-response measurements for the five drugs."""
from config import ASSAYS, DRUGS, GDSC, require
import pandas as pd

SPATIAL_DRUGS = {"cisplatin": "Cisplatin", "plx4720": "PLX4720"}
FIELDS = ["SANGER_MODEL_ID", "CELL_LINE_NAME", "CANCER_TYPE", "DRUG_ID",
          "DRUG_NAME", "MIN_CONC", "MAX_CONC", "AUC"]


def main():
    ASSAYS.mkdir(parents=True, exist_ok=True)
    for platform in ("GDSC2", "GDSC1"):
        path = GDSC / f"{platform}_fitted_dose_response_27Oct23.xlsx"
        data = pd.read_excel(path, usecols=FIELDS)
        data["DRUG_NAME"] = data.DRUG_NAME.str.lower().replace({"plx-4720": "plx4720"})
        for suffix, drugs in [("", DRUGS.values()), ("_spatial", SPATIAL_DRUGS)]:
            rows = data.loc[data.DRUG_NAME.isin(drugs)]
            require(set(rows.DRUG_NAME) == set(drugs), f"Missing drug measurements in {platform}")
            rows.to_csv(ASSAYS / f"{platform}{suffix}.csv", index=False)
            print(platform, rows.groupby(["DRUG_NAME", "DRUG_ID", "MAX_CONC"]).size(), flush=True)


if __name__ == "__main__":
    main()
