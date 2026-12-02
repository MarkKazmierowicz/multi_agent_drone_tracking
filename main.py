import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import heapq

#TODO
#Add second drone to sim and coordinate with first
#Add more maps and paths to test with (probably 3 maps)
#Plot LOS percentage and position error for one drone and two drones
#format everything nicer, probably multiple files and more comments

class Cell:
    """A single cell in the occupancy grid map.

    Attributes:
        row: Row number of the cell. Corresponds to Y-axis in 2D plane.
        col: Col number of the cell. Corresponds to X-axis in 2D plane.
    """

    def __init__(self, row=0, col=0):
        """Initializes the row and col for this cell to be 0."""
        self.row = row
        self.col = col

    def __str__(self):
        return f'Cell(row: {self.row}, col: {self.col})'
    
    def __eq__(self, other):
        if not isinstance(other, Cell):
            return False
        return self.row == other.row and self.col == other.col

    def to_numpy(self):
        """Return a numpy array with the cell row and col."""
        return np.array([self.row, self.col], dtype=int)
    
    def __hash__(self):
        return hash((self.row, self.col))


class Point:
    """A point in the 2D space.

    Attributes:
        x: A floating point value for the x coordinate of the 2D point.
        y: A floating point value for the y coordinate of the 2D point.
    """

    def __init__(self, x=0.0, y=0.0):
        """Initializes the x and y for this point to be 0.0"""
        self.x = x
        self.y = y

    def __abs__(self):
        return (self.x ** 2 + self.y ** 2) ** 0.5

    def __str__(self):
        return f'Point(x: {self.x}, y: {self.y})'

    def __eq__(self, second):
        if isinstance(second, Point):
            return ((self.x == second.x) and (self.y == second.y))
        else:
            raise TypeError('Argument type must be Point.')

    def __ne__(self, second):
        if isinstance(second, Point):
            return ((self.x != second.x) or (self.y != second.y))
        else:
            raise TypeError('Argument type must be Point.')

    def __add__(self, second):
        if isinstance(second, Point):
            return Point(self.x + second.x, self.y + second.y)
        elif isinstance(second, float):
            return Point(self.x + second, self.y + second)
        else:
            raise TypeError('Argument type must be either float or Point.')

    def __sub__(self, second):
        if isinstance(second, Point):
            return Point(self.x - second.x, self.y - second.y)
        elif isinstance(second, float):
            # when subtracting with a float, always post-subtract
            # YES: Point(1.2, 3.2) - 5.0
            # NO: 5.0 - Point(1.2, 3.2)
            return Point(self.x - second, self.y - second)
        else:
            raise TypeError('Argument type must be either float or Point.')

    def __mul__(self, second):
        if isinstance(second, Point):
            return (self.x * second.x + self.y * second.y)
        elif isinstance(second, float):
            # when multiplying with a float, always post-multiply
            # YES: Point(1.2, 3.2) * 5.0
            # NO: 5.0 * Point(1.2, 3.2)
            return Point(self.x * second, self.y * second)
        else:
            raise TypeError('Argument type must be either float or Point.')

    def __truediv__(self, second):
        if isinstance(second, float):
            # when dividing by a float, always post-divide
            # YES: Point(1.2, 3.2) / 5.0
            # NO: 5.0 / Point(1.2, 3.2)
            if np.abs(second - 0.0) < 1e-12:
                raise ValueError(
                    'Divide by zero error. Second argument is too close to zero.')
            else:
                return Point(self.x / second, self.y / second)
        else:
            raise TypeError('Argument type must be float.')

    def to_numpy(self):
        """Return a numpy array with the x and y coordinates."""
        return np.array([self.x, self.y], dtype=float)


class Grid2D:
    """Occupancy grid data structure.

    Attributes:
        resolution: (float) The size of each cell in meters.
        width: (int) Maximum number of columns in the grid.
        height: (int) Maximum number of rows in the grid.
        N: (int) Total number of cells in the grid
        data: Linear array of containing the logodds of this occupancy grid
    """

    def __init__(self, W, H, res=1.0):
        """
        Initialize the grid data structure.
        """
        self.resolution = res

        self.width = int(W)
        self.height = int(H)

        self.N = self.width * self.height

        # Initially all the logodds values are zero.
        # A logodds value of zero corresponds to an occupancy probability of 0.5.
        self.data = [0.0] * self.N

    def to_numpy(self):
        """
        Export the grid in the form of a 2D numpy matrix.
        """
        g = np.zeros((self.height, self.width))
        for row in range(self.height):
            for col in range(self.width):
                v = self.get_row_col(row, col)
                g[row][col] = v

        return g

    def to_index(self, cell):
        """Return the index into the data array (self.data) for the input cell.

        Args:
            cell: (Cell) The input cell for which the index in data array is requested.

        Returns:
            idx: (int) Index in the data array for the cell
        """
        # TODO: Assignment 2, Problem 1.1 (test_data_structure)
        return cell.row * self.width + cell.col

    def from_index(self, idx):
        """Return the cell in grid for the input index.

        Args:
            idx: (int) Index in the data array for which the cell is requested.

        Returns:
            cell: (Cell) Cell corresponding to the index.
        """
        # TODO: Assignment 2, Problem 1.1 (test_data_structure)
        row = idx // self.width
        col = idx % self.width
        return self.get_row_col(row, col)
        

    def get(self, idx):
        """Return the cell value corresponding to the input index.

        Args:
            idx: (int) Index in the data array for which the data is requested.

        Returns:
            val: (float) Value in the data array for idx
        """
        # TODO: Assignment 2, Problem 1.1 (test_data_structure)
        return self.data[idx]

    def get_cell(self, cell):
        """Return the cell value corresponding to the input index."""
        # TODO: Assignment 2, Problem 1.1 (test_data_structure)
        # Hint: Use the `to_index` and `get` methods.
        idx = self.to_index(cell)
        return self.get(idx)

    def get_row_col(self, row, col):
        """Return the cell value corresponding to the row and col."""
        # TODO: Assignment 2, Problem 1.1 (test_data_structure)
        # Hint: Use the `get_cell` method and the `Cell` constructor.
        cell = Cell(row, col)
        return self.get_cell(cell)

    def set(self, idx, value):
        """Set the cell to value corresponding to the input idx."""
        # TODO: Assignment 2, Problem 1.1 (test_data_structure)
        self.data[idx] = value

    def set_cell(self, cell, value):
        """Set the cell to value corresponding to the input cell."""
        # TODO: Assignment 2, Problem 1.1 (test_data_structure)
        # Hint: Use `to_index` and `set` methods.
        idx = self.to_index(cell)
        self.set(idx, value)

    def set_row_col(self, row, col, value):
        """Set the cell to value corresponding to the input row and col."""
        # TODO: Assignment 2, Problem 1.1 (test_data_structure)
        # Hint: Use the `set_cell` method and the `Cell` constructor.
        cell = Cell(row, col)
        self.set_cell(cell, value)

    def cell_to_point(self, cell):
        """Get the cell's lower-left corner in 2D point space.

        Args:
            cell: (Cell) Input cell.

        Returns:
            point: (Point) Lower-left corner in 2D space.
        """
        # TODO: Assignment 2, Problem 1.1 (test_data_structure)
        return Point(self.resolution * cell.col, self.resolution * cell.row)

    def cell_to_point_row_col(self, row, col):
        """Get the point for the lower-left corner of the cell represented by input row and col."""
        # TODO: Assignment 2, Problem 1.1 (test_data_structure)
        # Hint: Use the `cell_to_point` function and the `Cell` constructor.
        return(self.cell_to_point(Cell(row, col)))

    def point_to_cell(self, point):
        """Get the cell position (i.e., bottom left hand corner) given the point.

        Args:
            point: (Point) Query point

        Returns:
            cell: (Cell) Cell in the grid corresponding to the query point.
        """
        # TODO: Assignment 2, Problem 1.1 (test_traversal)
        return Cell(int(point.y / self.resolution), int(point.x / self.resolution))

    def inQ(self, cell):
        """Is the cell inside this grid? Return True if yes, False otherwise."""
        # TODO: Assignment 2, Problem 1.1 (test_traversal)
        return (0 <= cell.row and cell.row < self.height
                and 0 <= cell.col and cell.col < self.width)
        
    def initBoundaries(self, start, xDir, yDir):
        res = self.resolution
        nextX = self.cell_to_point(self.point_to_cell(start)).x
        nextY = self.cell_to_point(self.point_to_cell(start)).y
        if (xDir == 1):
            nextX += res
        if (yDir == 1):
            nextY += res
            
        return (nextX, nextY)

    def traverse(self, start, end):
        """Figure out the cells that the ray from start to end traverses.

        Corner cases that must be accounted for:
        - If start and end points coincide, return (True, [start cell]).
        - Check that the start point is inside the grid. Return (False, None) otherwise.
        - End point can be outside the grid. The ray tracing must stop at the edges of the grid.
        - Perfectly horizontal and vertical rays.
        - Ray starts and ends in the same cell.

        Args:
            start: (Point) Start point of the ray
            end: (Point) End point of the ray

        Returns:
            success, raycells: (bool, list of Cell) If the traversal was successful, success is True
                                and raycells is the list of traversed cells (including the starting
                                cell). Otherwise, success is False and raycells is None.
        """
        if (not self.inQ(self.point_to_cell(start))):
            return (False, None)
        if (self.point_to_cell(start) == self.point_to_cell(end)):
            return (True, [self.point_to_cell(start)])
        deltaX = end.x - start.x
        deltaY = end.y - start.y
        xDir = int(np.sign(deltaX))
        yDir = int(np.sign(deltaY))
        if (deltaX != 0):
            slope = deltaY / deltaX
        else:
            slope = "undef"
        cells = []
        if slope == "undef":
            startRow = self.point_to_cell(start).row
            endRow = self.point_to_cell(end).row
            direction = int(np.sign(endRow - startRow))
            col = self.point_to_cell(start).col
            currRow = startRow
            while (currRow != endRow + direction) and currRow >= 0 and currRow < self.height:
                cells.append(Cell(currRow, col))
                currRow += direction
        else:
            currPoint = Point(start.x, start.y)
            currCell = self.point_to_cell(currPoint)
            endCell = self.point_to_cell(end)
            nextX, nextY = self.initBoundaries(currPoint, xDir, yDir)
            while (currCell.row >= 0 and currCell.row < self.height
                   and currCell.col >= 0 and currCell.col < self.width):
                cells.append(currCell)
                xDiff = nextX - currPoint.x
                yDiff = nextY - currPoint.y
                t = xDiff * slope
                if (abs(t) < abs(yDiff) or np.isclose(abs(t), abs(yDiff))):
                    currPoint = Point(currPoint.x + xDiff, currPoint.y + t)
                    nextX = nextX + self.resolution * xDir
                    currCell = Cell(currCell.row, currCell.col + xDir)
                else:
                    if slope != 0:
                        tX = yDiff / slope
                    else:
                        tX = 0
                    currPoint = Point(currPoint.x + tX, currPoint.y + yDiff)
                    nextY = nextY + self.resolution * yDir
                    currCell = Cell(currCell.row + yDir, currCell.col)
                
                if (currCell == endCell and self.inQ(endCell)):
                    cells.append(endCell)
                    break
                if (xDir > 0 and currCell.col > endCell.col) or (xDir < 0 and currCell.col < endCell.col):
                    break
                if (yDir > 0 and currCell.row > endCell.row) or (yDir < 0 and currCell.row < endCell.row):
                    break
            
                
        if (len(cells) == 0):
            cells.append(self.point_to_cell(start))
        return (True, cells)
      
    def add_structure(self, bottom_left_corner, width, height):
      '''
      bottom_left_corner should be a Cell with bottom left corner
      width is width of building in columns
      height is height of building in rows
      '''
      startRow = bottom_left_corner.row
      startCol = bottom_left_corner.col
      for i in range(height):
        newRow = startRow + i
        for j in range(width):
          newCol = startCol + j
          if self.inQ(Cell(newRow, newCol)):
            self.set_cell(Cell(newRow, newCol), 1)
            
    def has_los(self, start, end):
        '''
        Given a start point and end point, returns True if there is 
        unobstructed line of sight and False otherwise, or None if the traverse
        is unsuccessful
        '''
        success, cells = self.traverse(start, end)
        if success:
            for cell in cells:
                if self.get_cell(cell) > 0.5:
                    return False
            return True
        return None
        
            
    def check_collision(self, cell):
        '''
        Checks if there is an obstruction in or around the given cell
        '''
        for drow in [-1, 0, 1]:
            for dcol in [-1, 0, 1]:
                newRow = cell.row + drow
                newCol = cell.col + dcol
                newCell = Cell(newRow, newCol)
                if not self.inQ(newCell) or self.get_cell(newCell) > 0.5:
                    return True
        return False
    
    def dict_to_path(self, came_from, start_cell, end_cell):
        '''
        Converts the came_from dictionary to an actual array of cells to
        traverse. Helper function for A* function
        '''
        
        path = []
        curr = end_cell
        while (curr != start_cell):
            path.append(curr)
            curr = came_from[curr]
        path.reverse()
        return path
                
        
            
    def A_star(self, start, end):
        '''
        start: start point to fly from
        end: target point to fly to
        
        returns an array of cells for the drone to fly through to reach
        the target and a boolean that indicates if it successfully found a path
        '''
        start_cell = self.point_to_cell(start)
        end_cell = self.point_to_cell(end)
        
        frontier = []
        visited = set()
        came_from = dict()
        best_gn = {start_cell: 0.0}
        curr = start_cell
        
        fn_start = np.linalg.norm(end - start)
        heapq.heappush(frontier, (fn_start, 0, start.x, start.y))
        i = 0
        while (curr != end_cell and len(frontier) > 0):
            _, curr_gn, x, y = heapq.heappop(frontier)
            curr = self.point_to_cell(Point(x, y))
            visited.add(curr)
            for drow in [-1, 0, 1]:
                for dcol in [-1, 0, 1]:
                    if drow == 0 and dcol == 0:
                        continue
                    newRow = curr.row + drow
                    newCol = curr.col + dcol
                    neighbor = Cell(newRow, newCol)
                    neighbor_point = self.cell_to_point(neighbor)
                    
                    if not self.inQ(neighbor) or (neighbor in visited):
                        continue
                    
                    if neighbor == end_cell:
                        if self.get_cell(neighbor) > 0.5:
                            continue
                    elif self.check_collision(neighbor):
                        continue
                    
                    if drow == 0 or dcol == 0:
                        new_gn = curr_gn + self.resolution #gn
                    else:
                        new_gn = curr_gn + (2 * self.resolution**2)**0.5 #gn
                        
                    new_f = new_gn + np.linalg.norm(end - neighbor_point) # + hn
                        
                    neighbor_point = self.cell_to_point(neighbor)
                    if new_gn < best_gn.get(neighbor, float('inf')):
                        best_gn[neighbor] = new_gn
                        came_from[neighbor] = curr
                        neighbor_point = self.cell_to_point(neighbor)
                        new_f = new_gn + np.linalg.norm(end - neighbor_point)
                        heapq.heappush(frontier, (new_f, new_gn, neighbor_point.x, neighbor_point.y))
        
        if curr == end_cell:
            return True, self.dict_to_path(came_from, start_cell, end_cell)
        else:
            return False, [] #target point is walled off
        
        
        
            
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
    
class EKF:
    '''
    Simple class to implement an extended kalman filter for tracking estimation
    Q is the process noise covariance matrix
    R is the measurement noise covariance matrix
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
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
    
    def update(self, z, drone_pos):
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
    
    def fill_trajectory(self, replan_interval, standoff_dist, target_trajectory, env):
        R = np.diag([self.sigma_r**2, self.sigma_theta**2])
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
        self.trajectory = []
        self.planned_trajectories = []
        est_trajectory = []
        current_path = []
        for frame in range(len(target_trajectory)):
            true_target_pos = target_trajectory[frame]
            self.trajectory.append(self.pos.copy())
            
            visible = env.has_los(Point(self.pos[0], self.pos[1]), Point(true_target_pos[0], true_target_pos[1]))
            if frame > 0:
                self.ekf.predict()
            if visible:
                z = self.simulate_sensor(true_target_pos)
                self.ekf.update(z, self.pos)
                
            est_pos = self.ekf.x[:2].copy()
            est_trajectory.append(est_pos)
            
            goal_x = np.clip(est_pos[0], 0.0, env.width - 1e-3)
            goal_y = np.clip(est_pos[1], 0.0, env.height - 1e-3)

            if frame % replan_interval == 0 or not current_path:
                success, cells = env.A_star(
                    Point(self.pos[0], self.pos[1]),
                    Point(goal_x, goal_y)
                )
                if success and cells:
                    current_path = []
                    for c in cells:
                        point = env.cell_to_point(c)
                        current_path.append(np.array([point.x, point.y]))

            if current_path:
                self.planned_trajectories.append(np.array(current_path))
            else:
                self.planned_trajectories.append(np.empty((0, 2)))

            dist_to_target = np.linalg.norm(est_pos - self.pos)
            if current_path and dist_to_target > standoff_dist:
                step_budget = self.speed * self.ekf.dt
                while current_path and step_budget > 0:
                    next_wp = current_path[0]
                    diff = next_wp - self.pos
                    dist = np.linalg.norm(diff)

                    if dist <= step_budget:
                        self.pos = next_wp.copy()
                        current_path.pop(0)
                        step_budget -= dist
                    else:
                        self.pos = self.pos + (diff / dist) * step_budget
                        step_budget = 0

        self.trajectory = np.array(self.trajectory)
        est_trajectory = np.array(est_trajectory)
        return est_trajectory
    
class DroneSim:
    def __init__(self, drone1, drone2):
        self.drone1 = drone1
        self.drone2 = drone2
        self.ekf = None
        
    def run_sim(self, target_trajectory, env, replan_interval=5, standoff_dist=10.0):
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
                
                goal_x = np.clip(est_pos[0], 0.0, env.width - 1e-3)
                goal_y = np.clip(est_pos[1], 0.0, env.height - 1e-3)

                if frame % replan_interval == 0 or not current_path1:
                    success1, cells1 = env.A_star(
                        Point(drone1.pos[0], drone1.pos[1]),
                        Point(goal_x, goal_y)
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
                    
                if frame % replan_interval == 0 or not current_path2:
                    success2, cells2 = env.A_star(
                        Point(drone2.pos[0], drone2.pos[1]),
                        Point(goal_x, goal_y)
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
            
        
        
#----------Setup!!!--------#

dt = 0.1
street_waypoints = [(5, 5), (35, 5), (35, 65), (95, 65), (95, 95)]
target = Target(street_waypoints, speed=8.0, dt=dt)
trajectory = target.simulate_target()

env = Grid2D(100, 100, 1.0)
for bx in [10, 40, 70]:
    for by in [10, 40, 70]:
        env.add_structure(Cell(bx, by), 20, 20)
        

drone1 = Drone(np.array([5.0, 65.0]), 10.0)
drone2 = Drone(np.array([95.0, 5.0]), 10.0)
sim = DroneSim(drone1, drone2)
replan_interval = 5
standoff_dist = 10.0

est_trajectory = sim.run_sim(trajectory, env, replan_interval, standoff_dist)
drone_1_trajectory = drone1.trajectory
drone_1_planned_trajs = drone1.planned_trajectories
drone_2_trajectory = drone2.trajectory
drone_2_planned_trajs = drone2.planned_trajectories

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
    x_drone_2, y_drone_2 = drone_2_trajectory[frame]

    x_los_1 = np.array([x_drone_1, x_tar])
    y_los_1 = np.array([y_drone_1, y_tar])
    
    x_los_2 = np.array([x_drone_2, x_tar])
    y_los_2 = np.array([y_drone_2, y_tar])

    target_dot.set_data([x_tar], [y_tar])
    target_trail.set_data(trajectory[:frame+1, 0], trajectory[:frame+1, 1])
    
    est_dot.set_data([x_est], [y_est])
    est_trail.set_data(est_trajectory[:frame + 1, 0], est_trajectory[:frame + 1, 1])

    drone_1_dot.set_data([x_drone_1], [y_drone_1])
    drone_1_trail.set_data(drone_1_trajectory[:frame+1, 0], drone_1_trajectory[:frame+1, 1])
    
    drone_2_dot.set_data([x_drone_2], [y_drone_2])
    drone_2_trail.set_data(drone_2_trajectory[:frame+1, 0], drone_2_trajectory[:frame+1, 1])

    path_pts_1 = drone_1_planned_trajs[frame]
    if len(path_pts_1) > 0:
        planned_path_line_1.set_data(path_pts_1[:, 0], path_pts_1[:, 1])
    else:
        planned_path_line_1.set_data([], [])
        
    path_pts_2 = drone_2_planned_trajs[frame]
    if len(path_pts_2) > 0:
        planned_path_line_2.set_data(path_pts_2[:, 0], path_pts_2[:, 1])
    else:
        planned_path_line_2.set_data([], [])

    visible1 = env.has_los(Point(x_drone_1, y_drone_1), Point(x_tar, y_tar))
    los1.set_data(x_los_1, y_los_1)
    if visible1:
        los1.set_color('green')
    elif visible1 == False:
        los1.set_color('red')
    else:
        los1.set_data([], [])
        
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

ani = FuncAnimation(fig, animate, frames=len(trajectory), interval=50, blit=True)
plt.show()