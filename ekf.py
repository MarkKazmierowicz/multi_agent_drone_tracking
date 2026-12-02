import numpy as np

class EKF:
  '''
  Simple class to implement an extended kalman filter for tracking estimation
  Q is the process noise covariance matrix
  R is the measurement noise covariance matrix
  P is the state error covariance matrix
  x is the target's position
  dt is the time between each step in the sim
  '''
  
  def __init__(self, Q, R, P, x, dt=.1):
      self.Q = Q
      self.R = R
      self.P = P
      self.x = x
      self.dt = dt
      
      self.F = np.eye(4)
      self.F[0, 2] = self.dt
      self.F[1, 3] = self.dt
      
  def predict(self):
      '''Predicts position based on current state'''
      self.x = self.F @ self.x
      self.P = self.F @ self.P @ self.F.T + self.Q
  
  def update(self, z, drone_pos):
      '''Updates matrices when LOS is established and sensor values can be read'''
      dx = self.x[0] - drone_pos[0]
      dy = self.x[1] - drone_pos[1]
      q = dx**2 + dy**2
      r = np.sqrt(q)
      
      theta = np.arctan2(dy, dx)
      
      predicted = np.array([r, theta])
      
      y = z - predicted
      y[1] = (y[1] + np.pi) % (2 * np.pi) - np.pi
      
      H = np.zeros((2, 4))
      H[0, 0] = dx / r
      H[0, 1] = dy / r
      H[1, 0] = -dy / q
      H[1, 1] = dx / q
      
      S = H @ self.P @ H.T + self.R
      K = self.P @ H.T @ np.linalg.inv(S)
      
      self.x = self.x + K @ y
      self.P = (np.eye(4) - K @ H) @ self.P