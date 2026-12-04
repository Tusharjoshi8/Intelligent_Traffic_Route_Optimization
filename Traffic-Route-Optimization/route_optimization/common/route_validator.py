"""Validate route solutions against problem constraints."""
def validate_route(route, number_of_customers):
    """
    Validate a vehicle route.

    Depot = 0
    Customers = 1, 2, 3, ..., n
    """

    # Check minimum route length
    if len(route) < 3:
        return False, "Route is too short."

    # Check starting depot
    if route[0] != 0:
        return False, "Route must start from depot (0)."

    # Check ending depot
    if route[-1] != 0:
        return False, "Route must end at depot (0)."

    # Extract customer locations
    customers = route[1:-1]

    # Check invalid location indexes
    for customer in customers:
        if customer < 1 or customer > number_of_customers:
            return False, "Invalid customer location found."

    # Check duplicate customers
    if len(customers) != len(set(customers)):
        return False, "Duplicate customer found."

    # Check missing customers
    expected_customers = set(range(1, number_of_customers + 1))

    if set(customers) != expected_customers:
        return False, "Some customers are missing."

    return True, "Route is valid!"


if __name__ == "__main__":

    number_of_customers = 4

    route = [0, 1, 2, 3, 4, 0]

    is_valid, message = validate_route(
        route,
        number_of_customers
    )

    print("\nROUTE VALIDATION")
    print("=" * 45)

    print("Route:", " -> ".join(map(str, route)))
    print("Validation Status:", is_valid)
    print("Message:", message)

    print("\nROUTE VALIDATION COMPLETED!")