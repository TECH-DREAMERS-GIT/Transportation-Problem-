import numpy as np
from scipy.optimize import linprog
import sys

class TransportationProblem:
    def __init__(self, supply, demand, costs):
        """Initialize transportation problem"""
        self.supply = np.array(supply)
        self.demand = np.array(demand)
        self.costs = np.array(costs)
        self.m = len(supply)
        self.n = len(demand)
        self.is_balanced = np.sum(supply) == np.sum(demand)
    
    def northwest_corner(self):
        """Northwest Corner Method"""
        print("\nSolving using Northwest Corner Method...")
        allocation = np.zeros((self.m, self.n))
        i, j = 0, 0
        remaining_supply = self.supply.copy()
        remaining_demand = self.demand.copy()
        
        while i < self.m and j < self.n:
            amount = min(remaining_supply[i], remaining_demand[j])
            allocation[i, j] = amount
            remaining_supply[i] -= amount
            remaining_demand[j] -= amount
            
            if remaining_supply[i] == 0:
                i += 1
            else:
                j += 1
        
        total_cost = np.sum(allocation * self.costs)
        return allocation, total_cost
    
    def least_cost(self):
        """Least Cost Method"""
        print("\nSolving using Least Cost Method...")
        allocation = np.zeros((self.m, self.n))
        remaining_supply = self.supply.copy()
        remaining_demand = self.demand.copy()
        
        while np.sum(remaining_supply) > 0 and np.sum(remaining_demand) > 0:
            min_cost = float('inf')
            min_i, min_j = -1, -1
            
            for i in range(self.m):
                for j in range(self.n):
                    if remaining_supply[i] > 0 and remaining_demand[j] > 0:
                        if self.costs[i, j] < min_cost:
                            min_cost = self.costs[i, j]
                            min_i, min_j = i, j
            
            amount = min(remaining_supply[min_i], remaining_demand[min_j])
            allocation[min_i, min_j] = amount
            remaining_supply[min_i] -= amount
            remaining_demand[min_j] -= amount
        
        total_cost = np.sum(allocation * self.costs)
        return allocation, total_cost
    
    def vogel_approximation(self):
        """Vogel's Approximation Method"""
        print("\nSolving using Vogel's Approximation Method...")
        allocation = np.zeros((self.m, self.n))
        remaining_supply = self.supply.copy()
        remaining_demand = self.demand.copy()
        
        while np.sum(remaining_supply) > 0 and np.sum(remaining_demand) > 0:
            row_penalties = []
            col_penalties = []
            
            # Calculate row penalties
            for i in range(self.m):
                if remaining_supply[i] > 0:
                    costs = [self.costs[i, j] for j in range(self.n) if remaining_demand[j] > 0]
                    if len(costs) >= 2:
                        costs.sort()
                        row_penalties.append(costs[1] - costs[0])
                    else:
                        row_penalties.append(0)
                else:
                    row_penalties.append(-1)
            
            # Calculate column penalties
            for j in range(self.n):
                if remaining_demand[j] > 0:
                    costs = [self.costs[i, j] for i in range(self.m) if remaining_supply[i] > 0]
                    if len(costs) >= 2:
                        costs.sort()
                        col_penalties.append(costs[1] - costs[0])
                    else:
                        col_penalties.append(0)
                else:
                    col_penalties.append(-1)
            
            max_row = max(row_penalties)
            max_col = max(col_penalties)
            
            if max_row >= max_col:
                i = row_penalties.index(max_row)
                min_cost = float('inf')
                min_j = -1
                for j in range(self.n):
                    if remaining_demand[j] > 0 and self.costs[i, j] < min_cost:
                        min_cost = self.costs[i, j]
                        min_j = j
            else:
                j = col_penalties.index(max_col)
                min_cost = float('inf')
                min_i = -1
                for i in range(self.m):
                    if remaining_supply[i] > 0 and self.costs[i, j] < min_cost:
                        min_cost = self.costs[i, j]
                        min_i = i
                i = min_i
            
            amount = min(remaining_supply[i], remaining_demand[min_j])
            allocation[i, min_j] = amount
            remaining_supply[i] -= amount
            remaining_demand[min_j] -= amount
        
        total_cost = np.sum(allocation * self.costs)
        return allocation, total_cost
    
    def linear_programming(self):
        """Linear Programming Solution"""
        print("\nSolving using Linear Programming...")
        c = self.costs.flatten()
        
        # Supply constraints
        A_supply = []
        for i in range(self.m):
            row = [0] * (self.m * self.n)
            for j in range(self.n):
                row[i * self.n + j] = 1
            A_supply.append(row)
        
        # Demand constraints
        A_demand = []
        for j in range(self.n):
            row = [0] * (self.m * self.n)
            for i in range(self.m):
                row[i * self.n + j] = 1
            A_demand.append(row)
        
        A_ub = A_supply + A_demand
        b_ub = list(self.supply) + list(self.demand)
        
        result = linprog(c, A_ub=A_ub, b_ub=b_ub, method='highs')
        
        if result.success:
            allocation = result.x.reshape((self.m, self.n))
            total_cost = np.sum(allocation * self.costs)
            return allocation, total_cost
        else:
            raise Exception("Linear programming failed to find solution")
    
    def solve_all_methods(self):
        """Solve using all available methods"""
        methods = {
            'Northwest Corner': self.northwest_corner,
            'Least Cost': self.least_cost,
            "Vogel's Approximation": self.vogel_approximation,
            'Linear Programming': self.linear_programming
        }
        
        results = {}
        for name, method in methods.items():
            try:
                allocation, cost = method()
                results[name] = {
                    'allocation': allocation,
                    'total_cost': cost,
                    'feasible': self._check_feasibility(allocation)
                }
            except Exception as e:
                results[name] = {'error': str(e)}
        
        return results
    
    def _check_feasibility(self, allocation):
        """Check if allocation is feasible"""
        supply_satisfied = np.allclose(np.sum(allocation, axis=1), self.supply)
        demand_satisfied = np.allclose(np.sum(allocation, axis=0), self.demand)
        return supply_satisfied and demand_satisfied
    
    def print_solution(self, allocation, total_cost, method_name):
        """Print the solution in a readable format"""
        print(f"\n{method_name} Solution:")
        print("=" * 50)
        
        # Print cost matrix with allocations
        print("Cost Matrix with Allocations:")
        print("     ", end="")
        for j in range(self.n):
            print(f"Dest{j+1:8}", end="")
        print()
        
        for i in range(self.m):
            print(f"Source{i+1}:", end="")
            for j in range(self.n):
                if allocation[i, j] > 0:
                    print(f" {allocation[i, j]:3.0f}({self.costs[i,j]:2.0f})", end=" ")
                else:
                    print(f"   -({self.costs[i,j]:2.0f})", end=" ")
            print(f"| Supply: {self.supply[i]}")
        
        print("     ", end="")
        for j in range(self.n):
            print(f" Demand: {self.demand[j]:2}", end="")
        print()
        
        print(f"\nTotal Transportation Cost: {total_cost:.2f}")

def get_integer_input(prompt, min_value=0):
    """Get integer input from user with validation"""
    while True:
        try:
            value = int(input(prompt))
            if value >= min_value:
                return value
            else:
                print(f"Please enter a value greater than or equal to {min_value}")
        except ValueError:
            print("Please enter a valid integer")

def get_float_input(prompt, min_value=0):
    """Get float input from user with validation"""
    while True:
        try:
            value = float(input(prompt))
            if value >= min_value:
                return value
            else:
                print(f"Please enter a value greater than or equal to {min_value}")
        except ValueError:
            print("Please enter a valid number")

def input_problem_manually():
    """Get transportation problem data from user input"""
    print("\n" + "="*60)
    print("TRANSPORTATION PROBLEM INPUT")
    print("="*60)
    
    # Get number of sources and destinations
    num_sources = get_integer_input("Enter number of sources: ", 1)
    num_destinations = get_integer_input("Enter number of destinations: ", 1)
    
    print(f"\nYou have {num_sources} sources and {num_destinations} destinations")
    
    # Get supply values
    print("\nENTER SUPPLY VALUES:")
    print("-" * 30)
    supply = []
    for i in range(num_sources):
        value = get_integer_input(f"Enter supply for Source {i+1}: ", 0)
        supply.append(value)
    
    # Get demand values
    print("\nENTER DEMAND VALUES:")
    print("-" * 30)
    demand = []
    for j in range(num_destinations):
        value = get_integer_input(f"Enter demand for Destination {j+1}: ", 0)
        demand.append(value)
    
    # Get cost matrix
    print("\nENTER TRANSPORTATION COSTS:")
    print("-" * 30)
    costs = []
    for i in range(num_sources):
        row = []
        print(f"\nCosts from Source {i+1}:")
        for j in range(num_destinations):
            cost = get_float_input(f"  Cost to Destination {j+1}: ", 0)
            row.append(cost)
        costs.append(row)
    
    return supply, demand, costs

def display_problem_summary(supply, demand, costs):
    """Display the entered problem"""
    print("\n" + "="*60)
    print("PROBLEM SUMMARY")
    print("="*60)
    
    print("\nSupply:")
    for i, s in enumerate(supply):
        print(f"  Source {i+1}: {s}")
    
    print("\nDemand:")
    for j, d in enumerate(demand):
        print(f"  Destination {j+1}: {d}")
    
    print(f"\nTotal Supply: {sum(supply)}")
    print(f"Total Demand: {sum(demand)}")
    
    print("\nCost Matrix:")
    print("     ", end="")
    for j in range(len(demand)):
        print(f"Dest{j+1:8}", end="")
    print()
    
    for i in range(len(supply)):
        print(f"Source{i+1}:", end="")
        for j in range(len(demand)):
            print(f" {costs[i][j]:8.2f}", end="")
        print()

def main():
    """Main interactive function"""
    print("🚚 TRANSPORTATION PROBLEM SOLVER")
    print("==========================================")
    print("This program solves transportation problems using various methods")
    
    while True:
        print("\n" + "="*60)
        print("MAIN MENU")
        print("="*60)
        print("1. Enter new transportation problem")
        print("2. Use example problem")
        print("3. Exit")
        
        choice = input("\nEnter your choice (1-3): ").strip()
        
        if choice == '1':
            # Manual input
            supply, demand, costs = input_problem_manually()
            display_problem_summary(supply, demand, costs)
            
        elif choice == '2':
            # Example problem
            print("\nUsing example problem...")
            supply = [300, 400, 500]
            demand = [250, 350, 400, 200]
            costs = [
                [3, 1, 4, 5],
                [2, 3, 2, 4],
                [5, 2, 3, 1]
            ]
            display_problem_summary(supply, demand, costs)
            
        elif choice == '3':
            print("Thank you for using Transportation Problem Solver!")
            break
        else:
            print("Invalid choice! Please enter 1, 2, or 3.")
            continue
        
        # Solve the problem
        problem = TransportationProblem(supply, demand, costs)
        
        if not problem.is_balanced:
            print("\n⚠️  WARNING: Problem is unbalanced!")
            print(f"   Total Supply: {sum(supply)}")
            print(f"   Total Demand: {sum(demand)}")
            print("   Some methods might not work properly")
        
        # Ask for solution method
        print("\n" + "="*60)
        print("SOLUTION METHODS")
        print("="*60)
        print("1. Solve using all methods")
        print("2. Northwest Corner Method only")
        print("3. Least Cost Method only")
        print("4. Vogel's Approximation Method only")
        print("5. Linear Programming only")
        print("6. Back to main menu")
        
        method_choice = input("\nChoose solution method (1-6): ").strip()
        
        if method_choice == '6':
            continue
        
        print("\n" + "="*60)
        print("SOLVING...")
        print("="*60)
        
        if method_choice == '1':
            # All methods
            results = problem.solve_all_methods()
            
            # Find best solution
            best_method = None
            best_cost = float('inf')
            
            for method, result in results.items():
                if 'total_cost' in result and result['total_cost'] < best_cost:
                    best_cost = result['total_cost']
                    best_method = method
            
            # Display all results
            for method, result in results.items():
                if 'error' in result:
                    print(f"\n❌ {method}: {result['error']}")
                else:
                    problem.print_solution(
                        result['allocation'], 
                        result['total_cost'], 
                        method
                    )
            
            if best_method:
                print(f"\n🏆 BEST SOLUTION: {best_method} with cost {best_cost:.2f}")
        
        elif method_choice == '2':
            allocation, cost = problem.northwest_corner()
            problem.print_solution(allocation, cost, "Northwest Corner Method")
        
        elif method_choice == '3':
            allocation, cost = problem.least_cost()
            problem.print_solution(allocation, cost, "Least Cost Method")
        
        elif method_choice == '4':
            allocation, cost = problem.vogel_approximation()
            problem.print_solution(allocation, cost, "Vogel's Approximation Method")
        
        elif method_choice == '5':
            try:
                allocation, cost = problem.linear_programming()
                problem.print_solution(allocation, cost, "Linear Programming")
            except Exception as e:
                print(f"❌ Linear Programming failed: {e}")
        
        else:
            print("Invalid choice! Returning to main menu.")
            continue
        
        # Ask if user wants to continue
        cont = input("\nDo you want to solve another problem? (y/n): ").strip().lower()
        if cont != 'y':
            print("Thank you for using Transportation Problem Solver!")
            break

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\nProgram interrupted by user. Goodbye!")
    except Exception as e:
        print(f"\nAn error occurred: {e}")