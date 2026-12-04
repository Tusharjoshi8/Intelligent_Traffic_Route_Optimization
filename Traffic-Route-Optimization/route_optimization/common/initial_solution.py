"""Generate initial route solutions."""
import random


def generate_initial_solution(number_of_customers):
    """
    Generate a random initial route.

    Depot is represented by 0.
    Customers are represented by 1, 2, 3, etc.
    """

    customers = list(range(1, number_of_customers + 1))

    random.shuffle(customers)

    route = [0] + customers + [0]

    return route


if __name__ == "__main__":

    random.seed(42)

    number_of_customers = 5

    route = generate_initial_solution(number_of_customers)

    print("\nINITIAL ROUTE GENERATION")
    print("=" * 45)

    print("Number of customers:", number_of_customers)

    print("\nGenerated Route:")
    print(" -> ".join(map(str, route)))

    print("\nTotal locations visited:", len(route) - 1)

    print("\nINITIAL ROUTE GENERATED SUCCESSFULLY!")