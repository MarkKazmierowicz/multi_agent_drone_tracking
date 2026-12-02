import numpy as np

from ekf import EKF
from map import Point

class Drone:
  def __init__(self, pos, speed):
      self.pos = pos
      self.speed= speed
      self.sigma_r = 0.5                  # meters
      self.sigma_theta = np.deg2rad(2.0)
      self.rng = np.random.default_rng(42)
      self.trajectory = None
      self.planned_trajectories = None

  def simulate_sensor(self, target_pos):
      """Generates noisy [range, bearing] measurement from drone to true target."""
      sigma_r = self.sigma_r
      sigma_theta = self.sigma_theta
      rng = self.rng
      
      dx = target_pos[0] - self.pos[0]
      dy = target_pos[1] - self.pos[1]
      true_r = np.hypot(dx, dy)
      true_theta = np.arctan2(dy, dx)

      meas_r = max(0.01, true_r + rng.normal(0.0, sigma_r))
      meas_theta = (true_theta + rng.normal(0.0, sigma_theta) + np.pi) % (2 * np.pi) - np.pi
      return np.array([meas_r, meas_theta])
  
class DroneSim:
  def __init__(self, drone1, drone2):
      self.drone1 = drone1
      self.drone2 = drone2 #Can be set to None if using one drone
      self.ekf = None
      
  def run_sim(self, target_trajectory, env, replan_interval=5, standoff_dist=5.0):
    '''
    Function to run drone_sim and populate the drone trajectories during a scenario
    simulation.
    
    Parameters
    target_trajectory: true trajectory of tracked target
    env: 2D Grid that represents the environment the drones are navigating
    replan_interval: How often A* should be run to replan trajectory
    standoff_dist: How far from the target the drones should position themselves
    
    Returns
    est_trajectory: the estimated trajectory of the target based on the drone readings
    and a shared EKF between the drones
    '''
    drone1 = self.drone1
    drone2 = self.drone2
    if drone2 is None:
        R = np.diag([drone1.sigma_r**2, drone1.sigma_theta**2])
        dt = 0.1
        sigma_a = 3.0  # m/s^2 (maneuver uncertainty for 90-degree street turns)
        G = np.array([
            [0.5 * dt**2, 0.0],
            [0.0,         0.5 * dt**2],
            [dt,          0.0],
            [0.0,         dt]
        ])
        Q = (sigma_a**2) * (G @ G.T)

        P0 = np.diag([2.0**2, 2.0**2, 5.0**2, 5.0**2])  # 2m position std, 5m/s velocity std
        x0 = np.array([target_trajectory[0, 0], target_trajectory[0, 1], 0.0, 0.0])
        self.ekf = EKF(Q=Q, R=R, P=P0, x=x0, dt=dt)
        drone1.trajectory = []
        drone1.planned_trajectories = []
        est_trajectory = []
        current_path = []
        for frame in range(len(target_trajectory)):
            true_target_pos = target_trajectory[frame]
            drone1.trajectory.append(drone1.pos.copy())
            
            visible = env.has_los(Point(drone1.pos[0], drone1.pos[1]), Point(true_target_pos[0], true_target_pos[1]))
            if frame > 0:
                self.ekf.predict()
            if visible:
                z = drone1.simulate_sensor(true_target_pos)
                self.ekf.update(z, drone1.pos)
                
            est_pos = self.ekf.x[:2].copy()
            est_trajectory.append(est_pos)
            
            goal_x = np.clip(est_pos[0], 0.0, env.width - 1e-3)
            goal_y = np.clip(est_pos[1], 0.0, env.height - 1e-3)

            if frame % replan_interval == 0 or not current_path:
                success, cells = env.A_star(
                    Point(drone1.pos[0], drone1.pos[1]),
                    Point(goal_x, goal_y)
                )
                if success and cells:
                    current_path = []
                    for c in cells:
                        point = env.cell_to_point(c)
                        current_path.append(np.array([point.x, point.y]))

            if current_path:
                drone1.planned_trajectories.append(np.array(current_path))
            else:
                drone1.planned_trajectories.append(np.empty((0, 2)))

            dist_to_target = np.linalg.norm(est_pos - drone1.pos)
            if current_path and dist_to_target > standoff_dist:
                step_budget = drone1.speed * self.ekf.dt
                while current_path and step_budget > 0:
                    next_wp = current_path[0]
                    diff = next_wp - drone1.pos
                    dist = np.linalg.norm(diff)

                    if dist <= step_budget:
                        drone1.pos = next_wp.copy()
                        current_path.pop(0)
                        step_budget -= dist
                    else:
                        drone1.pos = drone1.pos + (diff / dist) * step_budget
                        step_budget = 0

        drone1.trajectory = np.array(drone1.trajectory)
        est_trajectory = np.array(est_trajectory)
        return est_trajectory
    else: #both drones being used in sim
        R = np.diag([drone1.sigma_r**2, drone1.sigma_theta**2])
        dt = 0.1
        sigma_a = 3.0  # m/s^2 (maneuver uncertainty for 90-degree street turns)
        G = np.array([
            [0.5 * dt**2, 0.0],
            [0.0,         0.5 * dt**2],
            [dt,          0.0],
            [0.0,         dt]
        ])
        Q = (sigma_a**2) * (G @ G.T)

        P0 = np.diag([2.0**2, 2.0**2, 5.0**2, 5.0**2])  # 2m position std, 5m/s velocity std
        x0 = np.array([target_trajectory[0, 0], target_trajectory[0, 1], 0.0, 0.0])
        self.ekf = EKF(Q=Q, R=R, P=P0, x=x0, dt=dt)
        drone1.trajectory = []
        drone1.planned_trajectories = []
        drone2.trajectory = []
        drone2.planned_trajectories = []
        est_trajectory = []
        current_path1 = []
        current_path2 = []
        for frame in range(len(target_trajectory)):
            true_target_pos = target_trajectory[frame]
            drone1.trajectory.append(drone1.pos.copy())
            drone2.trajectory.append(drone2.pos.copy())
            
            visible1 = env.has_los(Point(drone1.pos[0], drone1.pos[1]), Point(true_target_pos[0], true_target_pos[1]))
            visible2 = env.has_los(Point(drone2.pos[0], drone2.pos[1]), Point(true_target_pos[0], true_target_pos[1]))
            if frame > 0:
                self.ekf.predict()
            if visible1:
                z = drone1.simulate_sensor(true_target_pos)
                self.ekf.update(z, drone1.pos)
            if visible2:
                z = drone2.simulate_sensor(true_target_pos)
                self.ekf.update(z, drone2.pos)
                
            est_pos = self.ekf.x[:2].copy()
            est_trajectory.append(est_pos)
            
            goal_x1 = np.clip(est_pos[0], 0.0, env.width - 1e-3)
            goal_y1 = np.clip(est_pos[1], 0.0, env.height - 1e-3)

            if frame % replan_interval == 0 or not current_path1:
                success1, cells1 = env.A_star(
                    Point(drone1.pos[0], drone1.pos[1]),
                    Point(goal_x1, goal_y1)
                )
                if success1 and cells1:
                    current_path1 = []
                    for c in cells1:
                        point = env.cell_to_point(c)
                        current_path1.append(np.array([point.x, point.y]))

            if current_path1:
                drone1.planned_trajectories.append(np.array(current_path1))
            else:
                drone1.planned_trajectories.append(np.empty((0, 2)))
                
            angle_drone1 = np.arctan2(drone1.pos[1] - est_pos[1], drone1.pos[0] - est_pos[0])

            flank_offset = np.pi / 2  # 90 degrees separation around the target
            angle_drone2 = angle_drone1 + flank_offset

            goal_x2 = np.clip(est_pos[0] + standoff_dist * np.cos(angle_drone2), 0.0, env.width - 1e-3)
            goal_y2 = np.clip(est_pos[1] + standoff_dist * np.sin(angle_drone2), 0.0, env.height - 1e-3)
                
            if frame % replan_interval == 0 or not current_path2:
                success2, cells2 = env.A_star(
                    Point(drone2.pos[0], drone2.pos[1]),
                    Point(goal_x2, goal_y2)
                )
                if success2 and cells2:
                    current_path2 = []
                    for c in cells2:
                        point = env.cell_to_point(c)
                        current_path2.append(np.array([point.x, point.y]))

            if current_path2:
                drone2.planned_trajectories.append(np.array(current_path2))
            else:
                drone2.planned_trajectories.append(np.empty((0, 2)))

            dist_to_target = np.linalg.norm(est_pos - drone1.pos)
            if current_path1 and dist_to_target > standoff_dist:
                step_budget = drone1.speed * self.ekf.dt
                while current_path1 and step_budget > 0:
                    next_wp = current_path1[0]
                    diff = next_wp - drone1.pos
                    dist = np.linalg.norm(diff)

                    if dist <= step_budget:
                        drone1.pos = next_wp.copy()
                        current_path1.pop(0)
                        step_budget -= dist
                    else:
                        drone1.pos = drone1.pos + (diff / dist) * step_budget
                        step_budget = 0
                        
            dist_to_target = np.linalg.norm(est_pos - drone2.pos)
            if current_path2 and dist_to_target > standoff_dist:
                step_budget = drone2.speed * self.ekf.dt
                while current_path2 and step_budget > 0:
                    next_wp = current_path2[0]
                    diff = next_wp - drone2.pos
                    dist = np.linalg.norm(diff)

                    if dist <= step_budget:
                        drone2.pos = next_wp.copy()
                        current_path2.pop(0)
                        step_budget -= dist
                    else:
                        drone2.pos = drone2.pos + (diff / dist) * step_budget
                        step_budget = 0

        drone1.trajectory = np.array(drone1.trajectory)
        drone2.trajectory = np.array(drone2.trajectory)
        est_trajectory = np.array(est_trajectory)
        return est_trajectory