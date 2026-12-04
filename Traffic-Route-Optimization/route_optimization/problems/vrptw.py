"""Vehicle routing problem with time windows definition."""
import numpy as np


class VehicleRoutingProblemWithTimeWindows:

    def __init__(
        self,
        distance_matrix,
        customer_demands,
        time_windows,
        vehicle_capacity,
        number_of_vehicles,
        average_speed=30
    ):

        self.distance_matrix = np.array(distance_matrix)

        self.customer_demands = customer_demands
        self.time_windows = time_windows

        self.vehicle_capacity = vehicle_capacity
        self.number_of_vehicles = number_of_vehicles

        self.average_speed = average_speed
        self.depot = 0

    def calculate_travel_time(self, from_location, to_location):

        distance = self.distance_matrix[from_location][to_location]

        return (distance / self.average_speed) * 60

    def validate_time_window(self, route, start_time=0):

        current_time = start_time

        for i in range(len(route) - 1):

            current_location = route[i]
            next_location = route[i + 1]

            current_time += self.calculate_travel_time(
                current_location,
                next_location
            )

            if next_location != self.depot:

                earliest, latest = self.time_windows[next_location]

                # Wait if vehicle arrives too early
                if current_time < earliest:
                    current_time = earliest

                # Reject if vehicle arrives too late
                if current_time > latest:
                    return False, (
                        f"Customer {next_location} time window violated."
                    )

        return True, "All customer time windows satisfied!"

    def validate_solution(self, routes):

        if len(routes) > self.number_of_vehicles:
            return False, "Number of vehicles exceeded."

        visited_customers = []

        for route in routes:

            if len(route) < 3:
                return False, "Invalid route."

            if route[0] != self.depot or route[-1] != self.depot:
                return False, "Route must start and end at depot."

            total_demand = sum(
                self.customer_demands[customer]
                for customer in route[1:-1]
            )

            if total_demand > self.vehicle_capacity:
                return False, "Vehicle capacity exceeded."

            visited_customers.extend(route[1:-1])

            is_valid, message = self.validate_time_window(route)

            if not is_valid:
                return False, message

        if len(visited_customers) != len(set(visited_customers)):
            return False, "Duplicate customer found."

        if set(visited_customers) != set(self.customer_demands):
            return False, "Some customers are missing."

        return True, "VRPTW solution is valid!"

    def display_solution(self, routes):

        print("\nVEHICLE ROUTING WITH TIME WINDOWS")
        print("=" * 45)

        for index, route in enumerate(routes):

            print(f"\nVehicle {index + 1}")
            print("Route:", " -> ".join(map(str, route)))

            is_valid, message = self.validate_time_window(route)

            print("Time Window Status:", is_valid)
            print("Message:", message)

        is_valid, message = self.validate_solution(routes)

        print("\nFinal Validation:", is_valid)
        print("Message:", message)


if __name__ == "__main__":

    # Synthetic example distance matrix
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

    # Time windows are in minutes from the simulation start.
    time_windows = {
        1: (0, 30),
        2: (30, 60),
        3: (0, 30),
        4: (30, 60)
    }

    vrptw = VehicleRoutingProblemWithTimeWindows(
        distance_matrix=distance_matrix,
        customer_demands=customer_demands,
        time_windows=time_windows,
        vehicle_capacity=100,
        number_of_vehicles=2,
        average_speed=30
    )

    routes = [
        [0, 1, 2, 0],
        [0, 3, 4, 0]
    ]

    vrptw.display_solution(routes)