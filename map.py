import numpy as np
import heapq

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
      return cell.row * self.width + cell.col

  def from_index(self, idx):
      """Return the cell in grid for the input index.

      Args:
          idx: (int) Index in the data array for which the cell is requested.

      Returns:
          cell: (Cell) Cell corresponding to the index.
      """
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
      return self.data[idx]

  def get_cell(self, cell):
      """Return the cell value corresponding to the input index."""
      idx = self.to_index(cell)
      return self.get(idx)

  def get_row_col(self, row, col):
      """Return the cell value corresponding to the row and col."""
      cell = Cell(row, col)
      return self.get_cell(cell)

  def set(self, idx, value):
      """Set the cell to value corresponding to the input idx."""
      self.data[idx] = value

  def set_cell(self, cell, value):
      """Set the cell to value corresponding to the input cell."""
      idx = self.to_index(cell)
      self.set(idx, value)

  def set_row_col(self, row, col, value):
      """Set the cell to value corresponding to the input row and col."""
      cell = Cell(row, col)
      self.set_cell(cell, value)

  def cell_to_point(self, cell):
      """Get the cell's lower-left corner in 2D point space.

      Args:
          cell: (Cell) Input cell.

      Returns:
          point: (Point) Lower-left corner in 2D space.
      """
      return Point(self.resolution * cell.col, self.resolution * cell.row)

  def cell_to_point_row_col(self, row, col):
      """Get the point for the lower-left corner of the cell represented by input row and col."""
      return(self.cell_to_point(Cell(row, col)))

  def point_to_cell(self, point):
      """Get the cell position (i.e., bottom left hand corner) given the point.

      Args:
          point: (Point) Query point

      Returns:
          cell: (Cell) Cell in the grid corresponding to the query point.
      """
      return Cell(int(point.y / self.resolution), int(point.x / self.resolution))

  def inQ(self, cell):
      """Is the cell inside this grid? Return True if yes, False otherwise."""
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