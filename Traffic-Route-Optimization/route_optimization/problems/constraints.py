"""Shared route optimization constraints."""
# Vehicle Routing Problem Constraints

VEHICLE_CAPACITY = 100

# Synthetic customer demands
CUSTOMER_DEMANDS = {
    1: 20,
    2: 30,
    3: 15,
    4: 25
}


def calculate_total_demand(route):
    """Calculate total customer demand for a route."""

    total_demand = 0

    for customer in route:
        if customer != 0:
            total_demand += CUSTOMER_DEMANDS.get(customer, 0)

    return total_demand


def check_capacity_constraint(route):
    """Check whether vehicle capacity is sufficient."""

    total_demand = calculate_total_demand(route)

    if total_demand <= VEHICLE_CAPACITY:
        return True

    return False


if __name__ == "__main__":

    route = [0, 1, 2, 3, 4, 0]

    total_demand = calculate_total_demand(route)
    is_valid = check_capacity_constraint(route)

    print("\nVEHICLE CAPACITY CONSTRAINT")
    print("=" * 45)

    print("Vehicle Capacity:", VEHICLE_CAPACITY)
    print("Total Customer Demand:", total_demand)
    print("Remaining Capacity:", VEHICLE_CAPACITY - total_demand)
    print("Capacity Constraint Satisfied:", is_valid)

    print("\nCONSTRAINT CHECK COMPLETED!")