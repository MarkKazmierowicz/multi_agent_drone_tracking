import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

from map import Cell, Point, Grid2D
from target import Target
from drone import Drone, DroneSim
            

def run_scenario(target_waypoints, target_speed, env,
                 drone1_pos, drone2_pos, drone_speed, dt=0.1):
    '''
    Function for running a given scenario so it can be plotted
    
    Parameters
    target_waypoints: List of points for the target to visit
    target_speed: Speed of target in m/s
    env: 2D Grid that has buildings coded into it represented by 1's in the grid
    drone1_pos: np.ndarray of shape (2,) that has drone1 pos as [x, y]
    drone2_pos: np.ndarray of shape (2,) that has drone2 pos as [x, y] OR None if
    only using one drone for simulation
    drone_speed: Speed of the drones in m/s
    dt: Time between each step in simulation
    
    Returns
    trajectory: target trajectory based on waypoints
    est_trajectory: estimated target trajectory from drone perspective
    drone_1_trajectory: drone1 trajectory during simulation
    drone_1_planned_trajs: array containing the drone1's planned trajectory at each
    step in the simulation
    drone_2_trajectory: drone2 trajectory during simulation or empty if one drone
    drone_2_planned_trajs: array containing the drone2's planned trajectory at each
    step in the simulation or empty if one drone
    '''
    
    target = Target(target_waypoints, target_speed, dt)
    trajectory = target.simulate_target()
    
    drone1 = Drone(drone1_pos, drone_speed)
    if not drone2_pos is None:
        drone2 = Drone(drone2_pos, drone_speed)
    else:
        drone2 = None
    sim = DroneSim(drone1, drone2)
    replan_interval = 5
    standoff_dist = 5.0
    est_trajectory = sim.run_sim(trajectory, env, replan_interval, standoff_dist)
    drone_1_trajectory = drone1.trajectory
    drone_1_planned_trajs = drone1.planned_trajectories
    if not drone2 is None:
        drone_2_trajectory = drone2.trajectory
        drone_2_planned_trajs = drone2.planned_trajectories
    else:
        drone_2_trajectory = []
        drone_2_planned_trajs = []
    
    return (trajectory, est_trajectory, drone_1_trajectory, drone_1_planned_trajs,
            drone_2_trajectory, drone_2_planned_trajs)


SCENARIO = 1
#-------Scenario 1 Setup---------#

if SCENARIO == 1:
    dt = 0.1
    street_waypoints1 = [(5, 5), (35, 5), (35, 65), (95, 65), (95, 95)]

    env1 = Grid2D(100, 100, 1.0)
    #Making 3x3 grid of square buildings
    for bx in [10, 40, 70]:
        for by in [10, 40, 70]:
            env1.add_structure(Cell(bx, by), 20, 20)
            
    drone1_pos = np.array([5.0, 65.0])
    drone2_pos = np.array([95.0, 85.0])

    (trajectory, est_trajectory, drone_1_trajectory, drone_1_planned_trajs,
     drone_2_trajectory, drone_2_planned_trajs) = run_scenario(
            street_waypoints1, 8, env1, drone1_pos,
            drone2_pos, 10.0, dt
        )
    env = env1

#-------Scenario 2 Setup---------#
elif SCENARIO == 2:
    dt = 0.1
    street_waypoints2 = [
        (6, 6), (36, 6), (36, 33), (32, 33),
        (32, 63), (64, 63), (64, 94), (94, 94)
    ]

    env2 = Grid2D(100, 100, 1.0)
    # Staggered city blocks: (x, y, width, height)
    blocks2 = [
        # Bottom row
        (12, 12, 20, 16), (40, 12, 20, 16), (68, 12, 20, 16),
        # Middle row (offset corridors)
        (12, 38, 16, 20), (36, 38, 28, 20), (72, 38, 16, 20),
        # Top row
        (12, 68, 24, 20), (44, 68, 16, 20), (68, 68, 20, 20),
    ]
    for bx, by, w, h in blocks2:
        env2.add_structure(Cell(bx, by), w, h)
        
    drone1_pos = np.array([6.0, 94.0])
    drone2_pos = np.array([94.0, 6.0])

    (trajectory, est_trajectory, drone_1_trajectory, drone_1_planned_trajs,
     drone_2_trajectory, drone_2_planned_trajs) = run_scenario(
            street_waypoints2, 8, env2, drone1_pos,
            drone2_pos, 10.0, dt
        )
    env = env2
    

#-------Scenario 3 Setup---------#
elif SCENARIO == 3:
    dt = 0.1
    street_waypoints3 = [
        (6, 6), (6, 50), (37, 50), (37, 63),
        (63, 63), (63, 37), (94, 37), (94, 94), (50, 94)
    ]

    env3 = Grid2D(100, 100, 1.0)
    # Four corner districts + one central monument
    blocks3 = [
        (12, 12, 20, 20), (68, 12, 20, 20),
        (12, 68, 20, 20), (68, 68, 20, 20),
        (42, 42, 16, 16),  # Central obstacle
    ]
    for bx, by, w, h in blocks3:
        env3.add_structure(Cell(bx, by), w, h)
        
    drone1_pos = np.array([50.0, 6.0])
    drone2_pos = np.array([6.0, 94.0])

    (trajectory, est_trajectory, drone_1_trajectory, drone_1_planned_trajs,
     drone_2_trajectory, drone_2_planned_trajs) = run_scenario(
            street_waypoints3, 8, env3, drone1_pos,
            drone2_pos, 10.0, dt
        )
    env = env3
    

#-------Plotting!!!--------#

fig, ax = plt.subplots()

data = np.array(env.data).reshape(env.height, env.width)
ax.imshow(data, cmap='gray_r', origin='lower', extent=[0, 100, 0, 100])
ax.set_xlabel("X (meters)")
ax.set_ylabel("Y (meters)")

target_dot, = ax.plot([], [], 'ro', markersize=8, label='Target')
target_trail, = ax.plot([], [], 'r--', alpha=0.5)
los1, = ax.plot([], [], color='blue')
los2, = ax.plot([], [], color='blue')

drone_1_dot, = ax.plot([], [], 'o', color='orange', markersize=8, label='Drone 1')
drone_1_trail, = ax.plot([], [], color='orange', linestyle='--', alpha=0.5)
planned_path_line_1, = ax.plot([], [], color='cyan', linestyle=':', linewidth=1.5, label='A* Path 1')

if len(drone_2_trajectory) > 0:
    drone_2_dot, = ax.plot([], [], 'o', color='purple', markersize=8, label='Drone 2')
    drone_2_trail, = ax.plot([], [], color='purple', linestyle='--', alpha=0.5)
    planned_path_line_2, = ax.plot([], [], color='forestgreen', linestyle=':', linewidth=1.5, label='A* Path 2')

est_dot, = ax.plot([], [], 'mo', markersize=7, label='EKF Estimate')
est_trail, = ax.plot([], [], 'm-', alpha=0.7, linewidth=1.2)
ax.legend()

def animate(frame):
    x_tar, y_tar = trajectory[frame]
    x_est, y_est = est_trajectory[frame]
    x_drone_1, y_drone_1 = drone_1_trajectory[frame]

    x_los_1 = np.array([x_drone_1, x_tar])
    y_los_1 = np.array([y_drone_1, y_tar])
    
    target_dot.set_data([x_tar], [y_tar])
    target_trail.set_data(trajectory[:frame+1, 0], trajectory[:frame+1, 1])
    
    est_dot.set_data([x_est], [y_est])
    est_trail.set_data(est_trajectory[:frame + 1, 0], est_trajectory[:frame + 1, 1])

    drone_1_dot.set_data([x_drone_1], [y_drone_1])
    drone_1_trail.set_data(drone_1_trajectory[:frame+1, 0], drone_1_trajectory[:frame+1, 1])
    

    path_pts_1 = drone_1_planned_trajs[frame]
    if len(path_pts_1) > 0:
        planned_path_line_1.set_data(path_pts_1[:, 0], path_pts_1[:, 1])
    else:
        planned_path_line_1.set_data([], [])

    visible1 = env.has_los(Point(x_drone_1, y_drone_1), Point(x_tar, y_tar))
    los1.set_data(x_los_1, y_los_1)
    if visible1:
        los1.set_color('green')
    elif visible1 == False:
        los1.set_color('red')
    else:
        los1.set_data([], [])
        
    if len(drone_2_trajectory) > 0:
        x_drone_2, y_drone_2 = drone_2_trajectory[frame]
        x_los_2 = np.array([x_drone_2, x_tar])
        y_los_2 = np.array([y_drone_2, y_tar])
        
        drone_2_dot.set_data([x_drone_2], [y_drone_2])
        drone_2_trail.set_data(drone_2_trajectory[:frame+1, 0], drone_2_trajectory[:frame+1, 1])
        
        path_pts_2 = drone_2_planned_trajs[frame]
        if len(path_pts_2) > 0:
            planned_path_line_2.set_data(path_pts_2[:, 0], path_pts_2[:, 1])
        else:
            planned_path_line_2.set_data([], [])
            
        visible2 = env.has_los(Point(x_drone_2, y_drone_2), Point(x_tar, y_tar))
        los2.set_data(x_los_2, y_los_2)
        if visible2:
            los2.set_color('green')
        elif visible2 == False:
            los2.set_color('red')
        else:
            los2.set_data([], [])
        return (los1, los2, target_dot, target_trail,
                est_dot, est_trail, drone_1_dot,
                drone_1_trail, planned_path_line_1,
                drone_2_dot, drone_2_trail, planned_path_line_2)

    return (los1, target_dot, target_trail,
            est_dot, est_trail, drone_1_dot,
            drone_1_trail, planned_path_line_1)

ani = FuncAnimation(fig, animate, frames=len(trajectory), interval=50, blit=True)
plt.show()

#-------Analysis-------#
pos_error = []
for i in range(len(trajectory)):
    pos_diff = trajectory[i] - est_trajectory[i]
    pos_error.append(np.linalg.norm(pos_diff))
pos_error = np.array(pos_error)


steps = np.arange(len(trajectory))
plt.plot(steps, pos_error, color="red", label="Error")
plt.xlabel("Steps")
plt.ylabel("Position difference")
plt.title("Absolute Position Error")
plt.legend()
plt.ylim(0, 50)

plt.show()