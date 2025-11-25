import context
import time
import csv
import os

import numpy as np  # pyright: ignore[reportMissingImports]
import matplotlib.pyplot as plt  # pyright: ignore[reportMissingImports]

import common   # pyright: ignore[reportMissingImports]
import mocbs  # pyright: ignore[reportMissingImports]
import moastar # NAMOA*  # pyright: ignore[reportMissingImports]
import momstar  # pyright: ignore[reportMissingImports]

def generate_test_scenario(map_size, num_agents, seed=None):
    """
    Generate a test scenario with given map size and number of agents.
    
    Args:
        map_size: int, size of the square grid (e.g., 5 for 5x5)
        num_agents: int, number of agents
        seed: optional random seed for reproducibility
    
    Returns:
        grids: numpy array, obstacle map (1 = obstacle, 0 = free)
        sx, sy: numpy arrays, start positions
        gx, gy: numpy arrays, goal positions
        cvecs: list of numpy arrays, cost vectors for each agent
        cgrids: list of numpy arrays, cost grids for each objective
        cdim: int, cost dimension
    """
    if seed is not None:
        np.random.seed(seed)
    
    # Create grid with some obstacles (20% obstacle density)
    grids = np.zeros((map_size, map_size))
    num_obstacles = int(map_size * map_size * 0.2)
    obstacle_positions = np.random.choice(map_size * map_size, num_obstacles, replace=False)
    for pos in obstacle_positions:
        y, x = divmod(pos, map_size)
        grids[y, x] = 1
    
    # Ensure start and goal corners are free
    grids[0, 0] = 0
    grids[0, map_size-1] = 0
    grids[map_size-1, 0] = 0
    grids[map_size-1, map_size-1] = 0
    
    # Generate start and goal positions
    # Place agents along opposite corners/edges
    sx = np.zeros(num_agents, dtype=int)
    sy = np.zeros(num_agents, dtype=int)
    gx = np.zeros(num_agents, dtype=int)
    gy = np.zeros(num_agents, dtype=int)
    
    for i in range(num_agents):
        # Start positions: spread along left and bottom edges
        if i % 2 == 0:
            sx[i] = 0
            sy[i] = min(i // 2, map_size - 1)
        else:
            sx[i] = min((i - 1) // 2, map_size - 1)
            sy[i] = 0
        
        # Goal positions: spread along right and top edges (opposite side)
        if i % 2 == 0:
            gx[i] = map_size - 1
            gy[i] = min((num_agents - i) // 2, map_size - 1)
        else:
            gx[i] = min((num_agents - i - 1) // 2, map_size - 1)
            gy[i] = map_size - 1
        
        # Ensure positions are valid and not obstacles
        # Find nearest free cell if current position is blocked
        if grids[sy[i], sx[i]] == 1:
            found = False
            for dy in range(-1, 2):
                for dx in range(-1, 2):
                    ny, nx = sy[i] + dy, sx[i] + dx
                    if 0 <= ny < map_size and 0 <= nx < map_size and grids[ny, nx] == 0:
                        sy[i], sx[i] = ny, nx
                        found = True
                        break
                if found:
                    break
            if not found:
                # Fallback: use corner
                sy[i], sx[i] = 0, 0
        
        if grids[gy[i], gx[i]] == 1:
            found = False
            for dy in range(-1, 2):
                for dx in range(-1, 2):
                    ny, nx = gy[i] + dy, gx[i] + dx
                    if 0 <= ny < map_size and 0 <= nx < map_size and grids[ny, nx] == 0:
                        gy[i], gx[i] = ny, nx
                        found = True
                        break
                if found:
                    break
            if not found:
                # Fallback: use opposite corner
                gy[i], gx[i] = map_size - 1, map_size - 1
    
    # Generate cost vectors (2 objectives per agent)
    # Each agent has different cost preferences
    cvecs = []
    for i in range(num_agents):
        # Vary cost vectors to create interesting Pareto fronts
        cvecs.append(np.array([1.0 + i * 0.5, 2.0 - i * 0.3]))
    
    # Cost grids (same for all objectives, uniform cost)
    cdim = 2
    cgrids = [np.ones((map_size, map_size)) for _ in range(cdim)]
    
    return grids, sx, sy, gx, gy, cvecs, cgrids, cdim


def extract_metrics(res):
    """
    Extract metrics from MO-CBS result.
    
    Args:
        res: tuple (all_path_set, output_res) from RunMocbsMAPF
    
    Returns:
        dict with keys: runtime, ll_expansions, hl_nodes, pareto_size, success
    """
    all_path_set, output_res = res
    
    # MO-CBS output_res structure:
    # (num_high_level_expansions, all_cost_vec, search_success, runtime, 
    #  num_low_level_expansions, num_roots, open_list_size, find_first_feasible_sol, 
    #  first_sol_gvec, total_low_level_time, num_low_level_calls)
    
    metrics = {
        'runtime': output_res[3],
        'll_expansions': output_res[4] if len(output_res) > 4 else None,
        'hl_nodes': output_res[0],
        'pareto_size': len(output_res[1]),  # all_cost_vec is a dict
        'success': bool(output_res[2]),
        'all_cost_vec': output_res[1],  # Store for plotting
        'all_path_set': all_path_set  # Store for potential future use
    }
    
    return metrics


def run_single_experiment(map_size, num_agents, time_limit=60, seed=None):
    """
    Run a single MO-CBS experiment.
    
    Args:
        map_size: int, size of the square grid
        num_agents: int, number of agents
        time_limit: float, time limit in seconds
        seed: optional random seed
    
    Returns:
        dict with experiment results
    """
    print(f"\n{'='*70}")
    print(f"Running experiment: Map {map_size}x{map_size}, {num_agents} agents")
    print(f"{'='*70}")
    
    # Generate scenario
    grids, sx, sy, gx, gy, cvecs, cgrids, cdim = generate_test_scenario(
        map_size, num_agents, seed
    )
    
    # Run MO-CBS
    start_time = time.time()
    res = mocbs.RunMocbsMAPF(
        grids, sx, sy, gx, gy, cvecs, cgrids, cdim, 
        1.0, 0.0, np.inf, time_limit, 2
    )
    actual_runtime = time.time() - start_time
    
    # Extract metrics
    metrics = extract_metrics(res)
    metrics['map_size'] = map_size
    metrics['agents'] = num_agents
    metrics['actual_runtime'] = actual_runtime
    
    # Print summary
    print(f"  Runtime: {metrics['runtime']:.4f} seconds")
    print(f"  Low-level expansions: {metrics['ll_expansions']}")
    print(f"  High-level nodes: {metrics['hl_nodes']}")
    print(f"  Pareto frontier size: {metrics['pareto_size']}")
    print(f"  Success: {'Yes' if metrics['success'] else 'No'}")
    print(f"{'='*70}\n")
    
    return metrics


def save_results_to_csv(results, filename='results_mocbs.csv'):
    """
    Save experiment results to CSV file.
    
    Args:
        results: list of dicts, each containing experiment results
        expected_agent_counts: optional list of agent counts tested (used for tick marks)
        filename: str, output CSV filename
    """
    if not results:
        print("No results to save.")
        return
    
    fieldnames = ['map_size', 'agents', 'runtime', 'll_expansions', 
                  'hl_nodes', 'pareto_size', 'success']
    
    file_exists = os.path.exists(filename)
    
    with open(filename, 'w', newline='') as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        
        for result in results:
            row = {
                'map_size': result['map_size'],
                'agents': result['agents'],
                'runtime': f"{result['runtime']:.6f}",
                'll_expansions': result['ll_expansions'] if result['ll_expansions'] is not None else 'N/A',
                'hl_nodes': result['hl_nodes'],
                'pareto_size': result['pareto_size'],
                'success': 'Yes' if result['success'] else 'No'
            }
            writer.writerow(row)
    
    print(f"Results saved to {filename}")


def plot_runtime_vs_agents(results, expected_agent_counts=None):
    """
    Generate line chart showing runtime vs number of agents for each map size.
    Creates separate plots for each map size.
    
    Args:
        results: list of dicts, each containing experiment results
        expected_agent_counts: optional list of agent counts tested (used for tick marks)
    """
    # Group by map size
    by_map_size = {}
    for result in results:
        map_size = result['map_size']
        if map_size not in by_map_size:
            by_map_size[map_size] = []
        by_map_size[map_size].append(result)
    
    # Create separate plot for each map size
    for map_size in sorted(by_map_size.keys()):
        map_results = by_map_size[map_size]
        # Sort by number of agents
        map_results.sort(key=lambda x: x['agents'])
        
        # Extract all data points
        agents = [r['agents'] for r in map_results]
        runtimes = [r['runtime'] for r in map_results]
        successes = [r['success'] for r in map_results]
        
        plt.figure(figsize=(10, 6))
        
        # Plot continuous line connecting all points
        plt.plot(agents, runtimes, linewidth=1.5, color='lightgray', linestyle='--', zorder=0)

        # Separate successful vs failed runs for clearer visualization
        success_agents = [agents[i] for i in range(len(agents)) if successes[i]]
        success_runtimes = [runtimes[i] for i in range(len(runtimes)) if successes[i]]
        failed_agents = [agents[i] for i in range(len(agents)) if not successes[i]]
        failed_runtimes = [runtimes[i] for i in range(len(runtimes)) if not successes[i]]

        if success_agents:
            plt.scatter(success_agents, success_runtimes, marker='o', s=120,
                        color='royalblue', edgecolors='white', linewidths=1.5,
                        label='Successful run', zorder=2)
        
        if failed_agents:
            plt.scatter(failed_agents, failed_runtimes, marker='X', s=220,
                        color='crimson', edgecolors='black', linewidths=1.5,
                        label='Failed run', zorder=3)
            for x, y in zip(failed_agents, failed_runtimes):
                plt.annotate('FAILED', (x, y), textcoords='offset points',
                             xytext=(0, 12), ha='center', color='crimson',
                             fontsize=9, fontweight='bold')

        plt.xlabel('Number of Agents', fontsize=12)
        if expected_agent_counts:
            plt.xticks(expected_agent_counts)
        plt.ylabel('Runtime (seconds)', fontsize=12)
        plt.title(f'Runtime vs Number of Agents - Map {map_size}x{map_size}', 
                 fontsize=14, fontweight='bold')
        plt.legend(loc='upper left')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        filename = f'runtime_vs_agents_map{map_size}x{map_size}.png'
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        print(f"Runtime vs agents plot saved to {filename}")
        plt.close()


def plot_pareto_size_vs_agents(results, expected_agent_counts=None):
    """
    Generate line chart showing Pareto frontier size vs number of agents.
    Creates separate plots for each map size.
    
    Args:
        results: list of dicts, each containing experiment results
    """
    # Group by map size
    by_map_size = {}
    for result in results:
        map_size = result['map_size']
        if map_size not in by_map_size:
            by_map_size[map_size] = []
        by_map_size[map_size].append(result)
    
    # Create separate plot for each map size
    for map_size in sorted(by_map_size.keys()):
        map_results = by_map_size[map_size]
        # Sort by number of agents
        map_results.sort(key=lambda x: x['agents'])
        
        # Extract all data points
        agents = [r['agents'] for r in map_results]
        pareto_sizes = [r['pareto_size'] for r in map_results]
        successes = [r['success'] for r in map_results]
        
        plt.figure(figsize=(10, 6))

        # Plot continuous line connecting all points for context
        plt.plot(agents, pareto_sizes, linewidth=1.5, color='lightgray',
                 linestyle='--', zorder=0)

        success_agents = [agents[i] for i in range(len(agents)) if successes[i]]
        success_pareto_sizes = [pareto_sizes[i] for i in range(len(pareto_sizes)) if successes[i]]
        failed_agents = [agents[i] for i in range(len(agents)) if not successes[i]]
        failed_pareto_sizes = [pareto_sizes[i] for i in range(len(pareto_sizes)) if not successes[i]]

        if success_agents:
            plt.scatter(success_agents, success_pareto_sizes, marker='s', s=120,
                        color='seagreen', edgecolors='white', linewidths=1.5,
                        label='Successful run', zorder=2)

        if failed_agents:
            plt.scatter(failed_agents, failed_pareto_sizes, marker='X', s=220,
                        color='crimson', edgecolors='black', linewidths=1.5,
                        label='Failed run', zorder=3)
            for x, y in zip(failed_agents, failed_pareto_sizes):
                plt.annotate('FAILED', (x, y), textcoords='offset points',
                             xytext=(0, 12), ha='center', color='crimson',
                             fontsize=9, fontweight='bold')

        plt.xlabel('Number of Agents', fontsize=12)
        if expected_agent_counts:
            plt.xticks(expected_agent_counts)
        plt.ylabel('Pareto Frontier Size', fontsize=12)
        plt.title(f'Pareto Frontier Size vs Number of Agents - Map {map_size}x{map_size}', 
                 fontsize=14, fontweight='bold')
        plt.legend(loc='upper left')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        filename = f'pareto_size_vs_agents_map{map_size}x{map_size}.png'
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        print(f"Pareto size vs agents plot saved to {filename}")
        plt.close()


def run_benchmark_experiments():
    """
    Run benchmark experiments for MO-CBS across multiple map sizes and agent counts.
    """
    # Experiment parameters
    map_sizes = [5, 10, 15]
    agent_counts = [2, 4, 6, 8, 10]
    time_limit = 30  # seconds per experiment
    
    print("\n" + "="*70)
    print("MO-CBS BENCHMARK EXPERIMENTS")
    print("="*70)
    print(f"Map sizes: {map_sizes}")
    print(f"Agent counts: {agent_counts}")
    print(f"Time limit per experiment: {time_limit} seconds")
    print("="*70)
    
    results = []
    total_experiments = len(map_sizes) * len(agent_counts)
    current_experiment = 0
    
    # Run experiments
    for map_size in map_sizes:
        for num_agents in agent_counts:
            current_experiment += 1
            print(f"\n[Experiment {current_experiment}/{total_experiments}]")
            
            try:
                metrics = run_single_experiment(
                    map_size, num_agents, time_limit=time_limit, seed=42
                )
                results.append(metrics)
            except Exception as e:
                print(f"  ERROR: Experiment failed with exception: {e}")
                # Still record a failed result
                results.append({
                    'map_size': map_size,
                    'agents': num_agents,
                    'runtime': 0.0,
                    'll_expansions': None,
                    'hl_nodes': 0,
                    'pareto_size': 0,
                    'success': False,
                    'all_cost_vec': {},
                    'all_path_set': {}
                })
    
    # Save results to CSV
    save_results_to_csv(results)
    
    # Generate plots
    print("\nGenerating plots...")
    plot_runtime_vs_agents(results, expected_agent_counts=agent_counts)
    plot_pareto_size_vs_agents(results, expected_agent_counts=agent_counts)
    
    print("\n" + "="*70)
    print("BENCHMARK EXPERIMENTS COMPLETE")
    print("="*70)
    print(f"Total experiments: {total_experiments}")
    print(f"Successful: {sum(1 for r in results if r['success'])}")
    print(f"Failed: {sum(1 for r in results if not r['success'])}")
    print("="*70 + "\n")
    
    return results


def RunToyExample():
    """
    Original toy example (kept for backward compatibility).
    """
    # a tiny world with very simple cost vectors.
    grids = np.zeros((3,3))
    grids[0,:]=1
    grids[1,0]=1
    grids[1,2]=1

    sy = np.array([2,2]) # start y = rows in grid image, the kth component corresponds to the kth robot.
    sx = np.array([0,2]) # start x = column in grid image
    gy = np.array([2,2]) # goal y
    gx = np.array([2,0]) # goal x

    cvecs = [np.array([2,2]), np.array([0,5])] # the kth component corresponds to the kth robot.
    cgrids = [np.ones((3,3)), np.ones((3,3))] # the mth component corresponds to the mth objective.
    # cost for agent-i to go through an edge c[m] = cvecs[i][m] * cgrids[m][vy,vx], where vx,vy are the target node of the edge.

    cdim = len(cvecs[0])

    #### Invoke MO-CBS planner ###
    res = mocbs.RunMocbsMAPF(grids, sx, sy, gx, gy, cvecs, cgrids, cdim, 1.0, 0.0, np.inf, 10, 2)

    print(res)
    
    return


def main():
    """
    Main entry point. Run benchmark experiments.
    """
    run_benchmark_experiments()
    return


if __name__ == '__main__':
    print("begin of main")
    main()
    print("end of main")
