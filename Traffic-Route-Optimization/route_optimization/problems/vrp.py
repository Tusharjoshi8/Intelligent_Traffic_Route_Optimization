"""Vehicle routing problem definition."""
import numpy as np


class VehicleRoutingProblem:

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

    def display_problem(self):

        print("\nVEHICLE ROUTING PROBLEM")
        print("=" * 45)

        print("Depot:", self.depot)

        print("Customers:", self.customers)

        print("Number of Customers:", len(self.customers))

        print("Number of Vehicles:", self.number_of_vehicles)

        print("Vehicle Capacity:", self.vehicle_capacity)

        print("\nCustomer Demands:")

        for customer, demand in self.customer_demands.items():

            print(f"Customer {customer}: {demand}")

        print("\nDistance Matrix Shape:", self.distance_matrix.shape)

        print("\nVRP MODEL CREATED SUCCESSFULLY!")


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

    vrp = VehicleRoutingProblem(
        distance_matrix=distance_matrix,
        customer_demands=customer_demands,
        vehicle_capacity=100,
        number_of_vehicles=2
    )

    vrp.display_problem()