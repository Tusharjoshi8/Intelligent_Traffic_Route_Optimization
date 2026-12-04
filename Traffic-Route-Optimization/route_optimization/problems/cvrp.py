"""Capacitated vehicle routing problem definition."""
import numpy as np


class CapacitatedVehicleRoutingProblem:

    def __init__(
        self,
        distance_matrix,
        customer_demands,
        vehicle_capacity,
        number_of_vehicles
    ):

        self.distance_matrix = np.array(distance_matrix)

        self.customer_demands = customer_demands

        self.vehicle_capacity = vehicle_capacity

        self.number_of_vehicles = number_of_vehicles

        self.depot = 0

        self.customers = list(customer_demands.keys())

    def calculate_route_demand(self, route):

        total_demand = 0

        for customer in route:

            if customer != self.depot:
                total_demand += self.customer_demands[customer]

        return total_demand

    def validate_solution(self, routes):

        if len(routes) > self.number_of_vehicles:
            return False, "Number of vehicles exceeded."

        visited_customers = []

        for route in routes:

            if len(route) < 3:
                return False, "Invalid route."

            if route[0] != self.depot or route[-1] != self.depot:
                return False, "Every route must start and end at depot."

            for customer in route[1:-1]:

                if customer not in self.customers:
                    return False, "Invalid customer found."

                visited_customers.append(customer)

            route_demand = self.calculate_route_demand(route)

            if route_demand > self.vehicle_capacity:
                return False, "Vehicle capacity exceeded."

        if len(visited_customers) != len(set(visited_customers)):
            return False, "Duplicate customer found."

        if set(visited_customers) != set(self.customers):
            return False, "Some customers are missing."

        return True, "CVRP solution is valid!"

    def display_solution(self, routes):

        print("\nCAPACITATED VEHICLE ROUTING PROBLEM")
        print("=" * 45)

        for index, route in enumerate(routes):

            demand = self.calculate_route_demand(route)

            print(f"\nVehicle {index + 1}:")
            print("Route:", " -> ".join(map(str, route)))
            print("Total Demand:", demand)
            print("Remaining Capacity:", self.vehicle_capacity - demand)

        is_valid, message = self.validate_solution(routes)

        print("\nValidation Status:", is_valid)
        print("Message:", message)


if __name__ == "__main__":

    distance_matrix = [
        [0, 5, 10, 8.25, 7.28],
        [5, 0, 5, 5.39, 3.16],
        [10, 5, 0, 6.32, 4.12],
        [8.25, 5.39, 6.32, 0, 7.81],
        [7.28, 3.16, 4.12, 7.81, 0]
    ]

    customer_demands = {
        1: 20,
        2: 30,
        3: 15,
        4: 25
    }

    cvrp = CapacitatedVehicleRoutingProblem(
        distance_matrix=distance_matrix,
        customer_demands=customer_demands,
        vehicle_capacity=100,
        number_of_vehicles=2
    )

    # Synthetic example routes
    routes = [
        [0, 1, 2, 0],
        [0, 3, 4, 0]
    ]

    cvrp.display_solution(routes)