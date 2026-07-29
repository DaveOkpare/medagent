def calculate_bmi(weight_kg: float, height_cm: float) -> dict:
    bmi = round(weight_kg / (height_cm / 100) ** 2, 1)
    if bmi < 18.5:
        category = "underweight"
    elif bmi < 25:
        category = "normal"
    elif bmi < 30:
        category = "overweight"
    else:
        category = "obese"
    return {"bmi": bmi, "category": category}


def convert_weight(value: float, to_unit: str) -> dict:
    if to_unit == "kg":
        return {"value": round(value / 2.20462, 2), "unit": "kg"}
    if to_unit == "lb":
        return {"value": round(value * 2.20462, 2), "unit": "lb"}
    raise ValueError(f"unknown unit: {to_unit}")


def daily_fluid_requirement(weight_kg: float) -> dict:
    # Holliday-Segar: 100 ml/kg first 10 kg, 50 ml/kg next 10 kg, 20 ml/kg above 20 kg
    ml = 100 * min(weight_kg, 10) + 50 * min(max(weight_kg - 10, 0), 10) + 20 * max(weight_kg - 20, 0)
    return {"ml_per_day": round(ml)}
