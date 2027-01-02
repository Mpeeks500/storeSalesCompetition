import pandas as pd


def find_transferred_holidays(csv_path="originalData/holidays_events.csv"):
    """Read the holiday events CSV and return transferred holidays with their originals.

    The Ecuador store-sales dataset marks the calendar date of a moved holiday with
    ``transferred=True`` and usually records the actual celebration as a row whose
    type is ``Transfer``.  The returned table also includes a match by holiday name
    if no explicit transfer row is present.
    """
    holidays = pd.read_csv(csv_path, parse_dates=["date"])

    def is_true(value):
        if isinstance(value, str):
            return value.strip().lower() in {"true", "1", "yes"}
        return value == True

    def canonical_description(description):
        text = str(description).lower().strip()
        text = text.replace("á", "a").replace("é", "e").replace("í", "i")
        text = text.replace("ó", "o").replace("ú", "u").replace("ñ", "n")
        for prefix in ("traslado de ", "traslado ", "transferencia de "):
            if text.startswith(prefix):
                text = text[len(prefix):]
                break
        return " ".join(text.split())

    holidays["_transferred"] = holidays["transferred"].apply(is_true)
    original_rows = holidays.loc[holidays["_transferred"]].copy()
    transfers = holidays.loc[
        holidays["type"].astype(str).str.lower().eq("transfer")
    ].copy()

    matches = []
    for _, original in original_rows.iterrows():
        locale_name = original.get("locale_name")
        candidates = transfers

        if pd.notna(locale_name):
            same_locale = candidates["locale_name"].astype(str).eq(str(locale_name))
            candidates = candidates.loc[same_locale]

        canonical_original = canonical_description(original["description"])
        candidates = candidates.copy()
        candidates["_canonical"] = candidates["description"].apply(canonical_description)
        candidates = candidates.loc[candidates["_canonical"] == canonical_original]

        if candidates.empty:
            matches.append({
                "original_date": original["date"],
                "original_description": original["description"],
                "transferred_date": pd.NaT,
                "transferred_description": pd.NA,
                "locale": original.get("locale"),
                "locale_name": locale_name,
            })
        else:
            for _, transfer in candidates.sort_values("date").iterrows():
                matches.append({
                    "original_date": original["date"],
                    "original_description": original["description"],
                    "transferred_date": transfer["date"],
                    "transferred_description": transfer["description"],
                    "locale": transfer.get("locale", original.get("locale")),
                    "locale_name": transfer.get("locale_name", locale_name),
                })

    return pd.DataFrame(matches)


if __name__ == "__main__":
    find_transferred_holidays().to_csv("holidayStatistics/transferredHolidays.csv", index=False)

