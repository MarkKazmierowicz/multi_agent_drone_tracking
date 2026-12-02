import numpy as np

class Target:
  '''
  Attributes:
  waypoints - Array of points for target to visit
  dt - time for target position to update
  '''
  
  def __init__(self, waypoints, speed=5.0, dt=0.1):
      self.waypoints = waypoints
      self.dt = dt
      self.speed = speed
      
  def simulate_target(self):
      """Moves a target along a list of (x, y) waypoints and returns its trajectory."""
      def to_vec(wp):
          return wp.to_numpy() if hasattr(wp, 'to_numpy') else np.array(wp, dtype=float)

      pos = to_vec(self.waypoints[0])
      history = [pos.copy()]
      wp_idx = 1

      while wp_idx < len(self.waypoints):
          target_wp = to_vec(self.waypoints[wp_idx])
          diff = target_wp - pos
          dist = np.linalg.norm(diff)

          if dist < self.speed * self.dt:
              pos = target_wp
              wp_idx += 1
          else:
              pos += (diff / dist) * self.speed * self.dt
          
          history.append(pos.copy())

      return np.array(history)