
from predict import validate_house_input


valid_house = {
    "area": 5000,
    "bedrooms": 3,
    "bathrooms": 2,
    "stories": 2,
    "parking": 1,
    "mainroad": "yes",
    "guestroom": "no",
    "basement": "no",
    "hotwaterheating": "no",
    "airconditioning": "yes",
    "prefarea": "yes",
    "furnishingstatus": "semi-furnished"
}


# Test 1: Valid input
try:
    validate_house_input(valid_house)
    print("Test 1 passed: Valid input accepted.")

except ValueError as error:
    print("Test 1 failed:", error)


# Test 2: Negative area
invalid_house = valid_house.copy()
invalid_house["area"] = -500

try:
    validate_house_input(invalid_house)
    print("Test 2 failed: Negative area accepted.")

except ValueError:
    print("Test 2 passed: Negative area rejected.")


# Test 3: Invalid furnishing status
invalid_house = valid_house.copy()
invalid_house["furnishingstatus"] = "unknown"

try:
    validate_house_input(invalid_house)
    print("Test 3 failed: Invalid furnishing accepted.")

except ValueError:
    print("Test 3 passed: Invalid furnishing rejected.")
