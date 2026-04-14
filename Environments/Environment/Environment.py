from enum import Enum
import numpy as np
import gymnasium as gym
from gymnasium import spaces
import matplotlib.pyplot as plt

class Direction(Enum):
    UP = 0
    LEFT = 1
    DOWN = 2
    RIGHT = 3

class PointType(Enum):
    UP = 0
    LEFT = 1
    DOWN = 2
    RIGHT = 3
    INSIDE = 4

class SquareGraphEnv(gym.Env):
    def __init__(self,square_size: float = 10.0,move_distance: float = 0.1,variance_threshold: float = 0.01,max_steps: int = 1000):
        super().__init__()
        self.square_size = square_size
        self.corners = np.array([
            [0.0, 0.0], [square_size, 0.0], 
            [square_size, square_size], [0.0, square_size]
        ])
        #Number of points per edge (Not including corners)
        self.n_points = None #Will be set in reset()

        self.n_directions = 4
        #Action Space: PointType | PointIndex | Direction
        self.action_space = None # Will be defined after n_points is set
        self.observation_space = None # Will be defined after n_points is set

        #This holds the actual coordinates of the points, but the agent only sees distances in the observation
        #A list for points for each edge and inside the square
        self.points_left = None
        self.points_up = None
        self.points_right = None
        self.points_down = None
        self.points_inside = None


        self.current_variance = None
        self.current_total_distance = None
        self.variance_threshold = variance_threshold

        #How far the action moves a point
        self.move_distance = 0.1
        
        # Episode tracking
        self.step_counter = 0
        self.max_steps = max_steps  # Maximum steps per episode
        
        # For rendering
        self.fig = None
        self.ax = None
        self.render_closed = False  # Track if user closed the window
        self.log_info = False

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.n_points = options.get("n_points", 2)  # Default to 16 points if not specified
        self.log_info = options.get("log_info", False)  # Default to not logging info
        
        self.action_space = spaces.Discrete(self._total_points() * self.n_directions)

        self._initialize_points()

        #Observation space: For each point we have its distance to its neighbors We have a maximum of 4 neighbors
        #Who the neighbors are will be calculated by a function

        self.observation_space = spaces.Box(
            low=0.0,
            high=np.sqrt(2) * self.square_size,  # Max distance in the square
            #Shape (For each point: distance to up, left, down, right neighbors)
            shape=(self._total_points(), self.n_directions),
            dtype=np.float32
        )

        self.current_variance = self._total_variance()
        self.current_total_distance = self._total_distance_to_neighbors()

        self.step_counter = 0  # Reset step counter

        observation = self._get_observation()
        return observation, {}
    
    def step(self, action):
        self.step_counter += 1  # Increment step counter
        
        variance_before = self.current_variance
        total_distance_before = self.current_total_distance

        point_type, point_index, direction = self._decode_action(action)
        self._move_point(point_type, point_index, direction)

        new_variance = self._total_variance()
        self.current_variance = new_variance

        new_total_distance = self._total_distance_to_neighbors()
        self.current_total_distance = new_total_distance

        observation = self._get_observation()
        # if self.log_info:
            # print(f"Total Distance Before: {total_distance_before:.4f} - After: {new_total_distance:.4f}")
        reward = self._calculate_reward(variance_before, new_variance)
        done = self._check_done()

        return observation, reward, done, False, {}


    def _get_point_coordinates(self, point_type, point_index):
        if point_type == PointType.UP:
            return self.points_up[point_index]
        elif point_type == PointType.LEFT:
            return self.points_left[point_index]
        elif point_type == PointType.DOWN:
            return self.points_down[point_index]
        elif point_type == PointType.RIGHT:
            return self.points_right[point_index]
        elif point_type == PointType.INSIDE:
            return self.points_inside[point_index]
        

    def _get_neighbors(self, point_type, point_index):
        """Returns a list of neighbors as (PointType, point_index) tuples or corner indices(int)."""
        neighbors = []
        
        # For all points on edges and not extremities, the neighbors are the previous and next point on the same edge
        if point_type != PointType.INSIDE and point_index > 0 and point_index < self.n_points - 1:
            neighbors.append((point_type, point_index - 1))
            neighbors.append((point_type, point_index + 1))
        # For points on edges and extremities, the neighbors are the square corners and the next/previous point on the same edge
        elif point_type != PointType.INSIDE:
            if point_index == 0:
                if point_type == PointType.LEFT or point_type == PointType.DOWN:
                    neighbors.append(0)  # Bottom left corner
                elif point_type == PointType.UP:
                    neighbors.append(3)  # Top left corner
                elif point_type == PointType.RIGHT:
                    neighbors.append(1)  # Bottom right corner

                # If we have more than one point per edge
                if self.n_points > 1:
                    # Add the next point on the same edge
                    neighbors.append((point_type, point_index + 1))
            # For the last point on the edge, or if we only have one point per edge we add the other corner
            if (self.n_points == 1) or (point_index == self.n_points - 1):
                if point_type == PointType.LEFT:
                    neighbors.append(3)  # Top left corner
                elif point_type == PointType.UP or point_type == PointType.RIGHT:
                    neighbors.append(2)  # Top right corner
                elif point_type == PointType.DOWN:
                    neighbors.append(1)  # Bottom right corner

                # If we have more than one point per edge
                # And the previous point on the same edge
                if self.n_points > 1:
                    neighbors.append((point_type, point_index - 1))

                    #Gotta do for points inside LATER
        elif point_type == PointType.INSIDE:
            #Row and column of this point relative to the inside points
            row = point_index // self.n_points
            col = point_index % self.n_points
            #If in row 0, the upper neighbor is the point on the UP edge with same index
            if row == 0:
                neighbors.append((PointType.UP, point_index))
                #If it's not the only row, the lower neighbor is the poiint inside with same column in the next row
                if self.n_points > 1:
                    neighbors.append((PointType.INSIDE, (row + 1) * self.n_points + col))
            #If in row n-1, or we only have one row (n_points == 1), the lower neighbor is point on DOWN edge with same column
            if row == self.n_points - 1:
                neighbors.append((PointType.DOWN, col))
                #If it's not the only row, the upper neighbor is the point inside with same column in the previous row
                if self.n_points > 1:
                    neighbors.append((PointType.INSIDE, (row - 1) * self.n_points + col))
                    
            #If in a middle row, the upper and lower neighbors are the points inside with same column in the previous and next row
            if row > 0 and row < self.n_points - 1:
                neighbors.append((PointType.INSIDE, (row - 1) * self.n_points + col))
                neighbors.append((PointType.INSIDE, (row + 1) * self.n_points + col))


            #If in column 0, the left neighbor is the point on the LEFT edge with index n_points - 1 - row
            if col == 0:
                neighbors.append((PointType.LEFT, self.n_points - 1 - row))
                #If it's not the only column, the right neighbor is the point inside with same row in the next column
                if self.n_points > 1:
                    neighbors.append((PointType.INSIDE, row * self.n_points + (col + 1)))
            #If in column n-1, or we only have one column (n_points == 1), the right neighbor is the point on RIGHT edge with index n_points - 1 - row
            if col == self.n_points - 1 or self.n_points == 1:
                neighbors.append((PointType.RIGHT, self.n_points - 1 - row))
                #If it's not the only column, the left neighbor is the point inside with same row in the previous column
                if self.n_points > 1:
                    neighbors.append((PointType.INSIDE, row * self.n_points + (col - 1)))
            #If in a middle column, the left and right neighbors are the points inside with same row in the previous and next column
            if col > 0 and col < self.n_points - 1:
                neighbors.append((PointType.INSIDE, row * self.n_points + (col - 1)))
                neighbors.append((PointType.INSIDE, row * self.n_points + (col + 1)))

        return neighbors

    def _get_neighbor_coordinates(self, neighbors):
        """Converts a list of neighbors to their coordinates.
        
        Args:
            neighbors: List where each element is either:
                - An integer (corner index)
                - A tuple (PointType, point_index)
        
        Returns:
            List of coordinate tuples (x, y)
        """
        neighbor_coordinates = []
        for neighbor in neighbors:
            if isinstance(neighbor, int):
                # It's a corner index
                neighbor_coordinates.append(self.corners[neighbor])
            else:
                # It's a (PointType, point_index) tuple
                point_type, point_index = neighbor
                neighbor_coordinates.append(self._get_point_coordinates(point_type, point_index))
        
        return neighbor_coordinates

    def _get_neighbour_coordinates(self, point_type, point_index):
        """Legacy wrapper - returns coordinates of neighbors."""
        neighbors = self._get_neighbors(point_type, point_index)
        return self._get_neighbor_coordinates(neighbors)

    def _calculate_variance_to_neighbors(self, point_type, point_index):
        point_coords = self._get_point_coordinates(point_type, point_index)
        neighbor_coords = self._get_neighbour_coordinates(point_type, point_index)
        distances = [np.linalg.norm(np.array(point_coords) - np.array(neighbor)) for neighbor in neighbor_coords]
        
        variance = np.var(distances) if len(distances) > 1 else 0.0
        # print(variance)
        return variance

    def _calculate_distance_to_neighbors(self, point_type, point_index):
        point_coords = self._get_point_coordinates(point_type, point_index)
        neighbor_coords = self._get_neighbour_coordinates(point_type, point_index)
        distances = [np.linalg.norm(np.array(point_coords) - np.array(neighbor)) for neighbor in neighbor_coords]
        
        total_distance = np.sum(distances)
        return total_distance
    
    def _total_distance_to_neighbors(self):
        total_distance = 0.0
        for point in self.points_up:
            total_distance += self._calculate_distance_to_neighbors(PointType.UP, self.points_up.index(point))
        for point in self.points_left:
            total_distance += self._calculate_distance_to_neighbors(PointType.LEFT, self.points_left.index(point))
        for point in self.points_down:
            total_distance += self._calculate_distance_to_neighbors(PointType.DOWN, self.points_down.index(point))
        for point in self.points_right:
            total_distance += self._calculate_distance_to_neighbors(PointType.RIGHT, self.points_right.index(point))
        for point in self.points_inside:
            total_distance += self._calculate_distance_to_neighbors(PointType.INSIDE, self.points_inside.index(point))
        
        # print(f"Total distance: {total_distance}")
        return total_distance

    def _total_variance(self):
        total_variance = 0.0
        for point in self.points_up:
            total_variance += self._calculate_variance_to_neighbors(PointType.UP, self.points_up.index(point))
        for point in self.points_left:
            total_variance += self._calculate_variance_to_neighbors(PointType.LEFT, self.points_left.index(point))
        for point in self.points_down:
            total_variance += self._calculate_variance_to_neighbors(PointType.DOWN, self.points_down.index(point))
        for point in self.points_right:
            total_variance += self._calculate_variance_to_neighbors(PointType.RIGHT, self.points_right.index(point))
        for point in self.points_inside:
            total_variance += self._calculate_variance_to_neighbors(PointType.INSIDE, self.points_inside.index(point))
        
        # print(f"Total variance: {total_variance}")
        return total_variance

    def _calculate_reward(self,previous_variance=0,new_variance=0):
        variance_change = new_variance - previous_variance
        reward = -variance_change * 100  # We want to minimize variance, so reward is negative change
        
        #Give negative reward if what agent does is useless
        if reward == 0:
            # reward = -10/self.n_points
            reward = -1/self.n_points  

        #Give extra reward the closer the variance gets to 0 so that in later steps when movement gives little variance_change but we are close to the goal, we still get rewarded
        if variance_change < 0:
            proximity_bonus = 1.0/(0.5 + new_variance)  # Bonus increases as variance approaches 0

            reward += proximity_bonus

        # if self.log_info:
            # print(f"Reward: {reward}")

        return reward

    def _get_observation(self):
        """
        Return observation: distances from each point to its neighbors.
        
        Returns:
            np.array of shape (total_points, 4) where:
            - Each row represents one point
            - Each column represents distance to a neighbor (up to 4 neighbors)
            - If a point has fewer than 4 neighbors, remaining slots are filled with max distance
        """
        obs = np.zeros((self._total_points(), self.n_directions), dtype=np.float32)
        
        # Process all point types in order
        point_types = [
            (PointType.UP, self.points_up),
            (PointType.LEFT, self.points_left),
            (PointType.DOWN, self.points_down),
            (PointType.RIGHT, self.points_right),
            (PointType.INSIDE, self.points_inside)
        ]
        
        global_idx = 0  # Tracks which row we're filling in the observation array
        
        for point_type, points_list in point_types:
            for point_index in range(len(points_list)):
                # Get this point's coordinates
                point_coords = self._get_point_coordinates(point_type, point_index)
                
                # Get coordinates of all its neighbors
                neighbor_coords = self._get_neighbour_coordinates(point_type, point_index)
                
                # Calculate distances to each neighbor
                for i, neighbor in enumerate(neighbor_coords):
                    if i < self.n_directions:  # We have max 4 neighbors
                        distance = np.linalg.norm(np.array(point_coords) - np.array(neighbor))
                        obs[global_idx, i] = distance
                
                # Fill remaining slots with max possible distance if fewer than 4 neighbors
                max_distance = np.sqrt(2) * self.square_size
                for i in range(len(neighbor_coords), self.n_directions):
                    obs[global_idx, i] = max_distance
                
                global_idx += 1  # Move to next row for next point
        
        return obs
    

    def _check_done(self):
        """Episode ends when variance is below threshold or max steps reached."""
        # Option 1: Variance threshold
        if self.current_variance < self.variance_threshold:
            return True
        
        # Option 2: Max steps
        if self.step_counter >= self.max_steps:
            return True
        
        return False

    def _decode_action(self, action):
        """Convert flat action to (PointType, point_index, direction)"""
        direction_idx = action % self.n_directions
        global_point_index = action // self.n_directions
        
        # Infer point type from global index
        if global_point_index < self.n_points:
            return PointType.UP, global_point_index, Direction(direction_idx)
        elif global_point_index < 2 * self.n_points:
            return PointType.LEFT, global_point_index - self.n_points, Direction(direction_idx)
        elif global_point_index < 3 * self.n_points:
            return PointType.DOWN, global_point_index - 2 * self.n_points, Direction(direction_idx)
        elif global_point_index < 4 * self.n_points:
            return PointType.RIGHT, global_point_index - 3 * self.n_points, Direction(direction_idx)
        else:
            return PointType.INSIDE, global_point_index - 4 * self.n_points, Direction(direction_idx)

    def _move_point(self, point_type, point_index, direction, magnitude=1.0):
        move = self.move_distance * magnitude
        if point_type == PointType.UP:
            point = self.points_up[point_index]
            if direction == Direction.UP or direction == Direction.DOWN:
                return
            elif direction == Direction.LEFT:
                new_x = max(0, point[0] - move)
                self.points_up[point_index] = (new_x, point[1])
            elif direction == Direction.RIGHT:
                new_x = min(self.square_size, point[0] + move)
                self.points_up[point_index] = (new_x, point[1])
        
        elif point_type == PointType.LEFT:
            point = self.points_left[point_index]
            if direction == Direction.LEFT or direction == Direction.RIGHT:
                return
            elif direction == Direction.UP:
                new_y = max(0, point[1] - move)
                self.points_left[point_index] = (point[0], new_y)
            elif direction == Direction.DOWN:
                new_y = min(self.square_size, point[1] + move)
                self.points_left[point_index] = (point[0], new_y)
        
        elif point_type == PointType.DOWN:
            point = self.points_down[point_index]
            if direction == Direction.UP or direction == Direction.DOWN:
                return
            elif direction == Direction.LEFT:
                new_x = max(0, point[0] - move)
                self.points_down[point_index] = (new_x, point[1])
            elif direction == Direction.RIGHT:
                new_x = min(self.square_size, point[0] + move)
                self.points_down[point_index] = (new_x, point[1])
        
        elif point_type == PointType.RIGHT:
            point = self.points_right[point_index]
            if direction == Direction.LEFT or direction == Direction.RIGHT:
                return
            elif direction == Direction.UP:
                new_y = max(0, point[1] - move)
                self.points_right[point_index] = (point[0], new_y)
            elif direction == Direction.DOWN:
                new_y = min(self.square_size, point[1] + move)
                self.points_right[point_index] = (point[0], new_y)
        
        elif point_type == PointType.INSIDE:
            point = self.points_inside[point_index]
            new_x = point[0]
            new_y = point[1]
            
            if direction == Direction.LEFT:
                new_x = max(0, point[0] - move)
            elif direction == Direction.RIGHT:
                new_x = min(self.square_size, point[0] + move)
            elif direction == Direction.UP:
                new_y = min(self.square_size, point[1] + move)
            elif direction == Direction.DOWN:
                new_y = max(0, point[1] - move)
            
            # Determine row and column of this inside point
            row = point_index // self.n_points
            col = point_index % self.n_points

            # --- Vertical (y) clamping: maintain row ordering ---
            # Row 0 has the highest y (top), row n-1 has the lowest y (bottom).
            # A point cannot go above (higher y than) the point in the row above (row-1),
            # and cannot go below (lower y than) the point in the row below (row+1).

            if row > 0:
                # There is a row above (row-1) with higher y; this point's y must stay <= that point's y
                above_idx = (row - 1) * self.n_points + col
                upper_bound_y = self.points_inside[above_idx][1]
                new_y = min(new_y, upper_bound_y)
            
            if row < self.n_points - 1:
                # There is a row below (row+1) with lower y; this point's y must stay >= that point's y
                below_idx = (row + 1) * self.n_points + col
                lower_bound_y = self.points_inside[below_idx][1]
                new_y = max(new_y, lower_bound_y)

            # --- Horizontal (x) clamping: maintain column ordering ---
            # Column 0 is leftmost (lowest x), column n-1 is rightmost (highest x).
            # A point cannot go left of (lower x than) the point in the column to its left (col-1),
            # and cannot go right of (higher x than) the point in the column to its right (col+1).

            if col > 0:
                left_idx = row * self.n_points + (col - 1)
                left_bound_x = self.points_inside[left_idx][0]
                new_x = max(new_x, left_bound_x)
            
            if col < self.n_points - 1:
                right_idx = row * self.n_points + (col + 1)
                right_bound_x = self.points_inside[right_idx][0]
                new_x = min(new_x, right_bound_x)
            
            self.points_inside[point_index] = (new_x, new_y)
                
    def _total_points(self):
        return 4 * self.n_points + self.n_points ** 2

    #Puts n points on each edge, and n^2 points inside the square.
    #The points are randomly placed on the edge and inside the square.
    #It saves the points in the appropriate list, ordered by their position for points on the edge
    #And ordered from top left to bottom right for points inside the square
    def _initialize_points(self):
        self.points_left = []
        self.points_up = []
        self.points_right = []
        self.points_down = []
        self.points_inside = []
        
        #Buffer to avoid placing points too close to corners
        buffer = 0.1

        #--------------------------------
        #Place points randomly on UP edge
        points_added = []
        for _ in range(self.n_points):
            x = self.np_random.uniform(buffer, self.square_size - buffer)
            y = self.square_size
            points_added.append((x, y))

        #Sort points by x coordinate and save in points_up
        points_added.sort(key=lambda p: p[0])
        self.points_up = points_added
        #--------------------------------

        #--------------------------------
        #Place points randomly on LEFT edge
        points_added = []
        for _ in range(self.n_points):
            x = 0
            y = self.np_random.uniform(buffer, self.square_size - buffer)
            points_added.append((x, y))

        #Sort points by y coordinate and save in points_left
        points_added.sort(key=lambda p: p[1])
        self.points_left = points_added
        #--------------------------------

        #--------------------------------
        #Place points randomly on DOWN edge
        points_added = []
        for _ in range(self.n_points):
            x = self.np_random.uniform(buffer, self.square_size - buffer)
            y = 0
            points_added.append((x, y))

        #Sort points by x coordinate and save in points_down
        points_added.sort(key=lambda p: p[0])
        self.points_down = points_added
        #--------------------------------

        #--------------------------------
        #Place points randomly on RIGHT edge
        points_added = []
        for _ in range(self.n_points):
            x = self.square_size
            y = self.np_random.uniform(buffer, self.square_size - buffer)
            points_added.append((x, y))

        #Sort points by y coordinate and save in points_right
        points_added.sort(key=lambda p: p[1])
        self.points_right = points_added
        #--------------------------------

        #--------------------------------
        #Place points randomly inside the square
        points_added = []
        n_inside = self.n_points ** 2
        for _ in range(n_inside):
            x = self.np_random.uniform(buffer, self.square_size - buffer)
            y = self.np_random.uniform(buffer, self.square_size - buffer)
            points_added.append((x, y))

        #Sort points using the function defined below and save in points_inside
        self.points_inside = self._sort_inside_points(points_added)
        #--------------------------------

    def _sort_inside_points(self,points):
        """Sort inside points from top-left to bottom-right.
        By grouping the top n points as first row then sorting those based on x etc..."""
        if self.n_points == 1:
            return points  # Only one point, no sorting needed
        
        total_rows = self.n_points
        #Sort the points by y coordinate descending.
        points.sort(key=lambda p: -p[1])
        sorted_points = []
        for row in range(total_rows):
            row_points = points[row * self.n_points:(row + 1) * self.n_points]
            #Sort the points in this row by x coordinate ascending
            row_points.sort(key=lambda p: p[0])
            sorted_points.extend(row_points)
        return sorted_points
    def render(self):
        """Render the environment showing the square and all points with their indices."""
        # If user closed the window, don't render anymore
        if self.render_closed:
            return
        
        # Check if figure window was closed
        if self.fig is not None and not plt.fignum_exists(self.fig.number):
            self.render_closed = True
            self.fig = None
            self.ax = None
            return
        
        if self.fig is None:
            plt.ion()  # Enable interactive mode
            self.fig, self.ax = plt.subplots(figsize=(8, 8))
        
        self.ax.clear()
        
        # Draw square boundary
        square = plt.Rectangle((0, 0), self.square_size, self.square_size, 
                               fill=False, edgecolor='black', linewidth=2)
        self.ax.add_patch(square)
        
        # Draw lines from inside points to their neighbors only
        if self.points_inside:
            for point_index in range(len(self.points_inside)):
                point_coords = self._get_point_coordinates(PointType.INSIDE, point_index)
                neighbors = self._get_neighbors(PointType.INSIDE, point_index)
                neighbor_coords = self._get_neighbor_coordinates(neighbors)
                # if self.log_info:
                    # print(f"Number of neighbors: {len(neighbor_coords)}")
                
                # Draw dotted blue line to each neighbor
                for neighbor_coord in neighbor_coords:
                    self.ax.plot([point_coords[0], neighbor_coord[0]], 
                                [point_coords[1], neighbor_coord[1]], 
                                'b--', linewidth=1, alpha=0.2, zorder=1)
        
        # Draw corner indices
        for i, (x, y) in enumerate(self.corners):
            self.ax.text(x, y, f'C{i}', ha='center', va='center', 
                        fontsize=9, color='grey', weight='bold')
        
        # Plot points on each edge with different colors
        if self.points_up:
            up_x, up_y = zip(*self.points_up)
            self.ax.scatter(up_x, up_y, c='red', s=100, zorder=5)
            for i, (x, y) in enumerate(self.points_up):
                self.ax.text(x, y - 0.3, f'{i}', ha='center', fontsize=9)
        
        if self.points_left:
            left_x, left_y = zip(*self.points_left)
            self.ax.scatter(left_x, left_y, c='blue', s=100, zorder=5)
            for i, (x, y) in enumerate(self.points_left):
                self.ax.text(x - 0.3, y, f'{i}', ha='right', fontsize=9)
        
        if self.points_down:
            down_x, down_y = zip(*self.points_down)
            self.ax.scatter(down_x, down_y, c='green', s=100, zorder=5)
            for i, (x, y) in enumerate(self.points_down):
                self.ax.text(x, y + 0.3, f'{i}', ha='center', fontsize=9)
        
        if self.points_right:
            right_x, right_y = zip(*self.points_right)
            self.ax.scatter(right_x, right_y, c='orange', s=100, zorder=5)
            for i, (x, y) in enumerate(self.points_right):
                self.ax.text(x + 0.3, y, f'{i}', ha='left', fontsize=9)
        
        if self.points_inside:
            inside_x, inside_y = zip(*self.points_inside)
            self.ax.scatter(inside_x, inside_y, c='purple', s=100, zorder=5)
            for i, (x, y) in enumerate(self.points_inside):
                self.ax.text(x, y + 0.2, f'{i}', ha='center', fontsize=9)
        
        self.ax.set_xlim(-0.5, self.square_size + 0.5)
        self.ax.set_ylim(-0.5, self.square_size + 0.5)
        self.ax.set_aspect('equal')
        self.ax.grid(True, alpha=0.1)
        
        # Draw ideal grid lines
        if self.n_points is not None:
            for i in range(1, self.n_points + 1):
                pos = (i / (self.n_points + 1)) * self.square_size
                # Vertical lines
                self.ax.axvline(x=pos, color='black', linestyle='--', linewidth=0.8, alpha=0.8)
                # Horizontal lines
                self.ax.axhline(y=pos, color='black', linestyle='--', linewidth=0.8, alpha=0.8)

        # Display step count and variance as title (outside the graph)
        title_text = f'Step: {self.step_counter}/{self.max_steps}'
        if self.current_variance is not None:
            title_text += f'  |  Variance: {self.current_variance:.6f}'
        self.ax.set_title(title_text, fontsize=12, weight='bold', pad=10)
        
        plt.draw()
        # plt.pause(0.01)
        plt.pause(0.001)  # Pause to update the plot

    def close(self):
        """Close the rendering window."""
        if self.fig is not None:
            plt.close(self.fig)
            self.fig = None
            self.ax = None
        plt.ioff()  # Turn off interactive mode
        self.render_closed = True
    
    def __del__(self):
        """Cleanup when the environment is destroyed."""
        self.close()