import numpy as np
import gymnasium as gym
from gymnasium import spaces
import matplotlib.pyplot as plt

class SquareGraphEnvGeneralizable(gym.Env):
    """
    Environnement GÉNÉRALISABLE pour optimiser un maillage n×n.
    
    CLÉS DE LA GÉNÉRALISATION:
    - Observations LOCALES (taille fixe par point)
    - Actions sur UN point à la fois
    - Le réseau apprend "comment déplacer UN point" indépendamment de la taille
    """
    def __init__(self, n: int = 3, square_size: float = 10.0, curriculum_mode: bool = True):
        super(SquareGraphEnvGeneralizable, self).__init__()
        
        self.n = n
        self.square_size = square_size
        self.corners = np.array([
            [0.0, 0.0], [square_size, 0.0], 
            [square_size, square_size], [0.0, square_size]
        ])
        
        self.n_border_points = 4 * (n - 1)
        self.n_interior_points = (n - 1) ** 2
        self.n_total_points = self.n_border_points + self.n_interior_points
        
        self.grid_spacing = square_size / n
        self.perfect_positions = self._compute_perfect_grid()
        
        # Curriculum Learning
        self.curriculum_mode = curriculum_mode
        self.noise_level = 0.1
        self.max_noise_level = 0.8
        self.episode_count = 0
        self.success_count = 0
        self.noise_increase_threshold = 10
        
        self.step_size = 0.25
        self.max_steps = 500
        self.current_step = 0
        
        self.min_safe_distance = 0.2 * self.grid_spacing
        self.critical_distance = 0.1 * self.grid_spacing

        # OBSERVATION LOCALE FIXE (indépendante de n)
        # Pour le point actif uniquement:
        # [x_norm, y_norm, type, edge_id,
        #  dist_to_perfect_x, dist_to_perfect_y,
        #  4 vecteurs vers voisins (8 valeurs),
        #  4 distances vers voisins,
        #  8 vecteurs vers plus proches points (16 valeurs),
        #  8 distances vers plus proches points,
        #  qualité_locale, uniformité_locale]
        # Total: 44 valeurs FIXES quelle que soit la taille
        obs_dim = 44
        self.observation_space = spaces.Box(
            low=-2.0, high=2.0,  # Élargi pour distances normalisées
            shape=(obs_dim,), 
            dtype=np.float32
        )
        
        # ACTIONS : Choisir UN point (via paramètre) + direction
        # On utilise un trick: l'action choisit seulement la DIRECTION
        # Le point actif est sélectionné de manière cyclique
        # Actions: 6 directions (haut, bas, gauche, droite, +diag pour intérieurs)
        self.action_space = spaces.Discrete(6)
        
        self.state = None
        self.current_point_idx = 0  # Point actuellement actif
        self.fig = None
        self.ax = None
        
        self.recent_qualities = []
        
    def _compute_perfect_grid(self):
        """Calcule les positions idéales"""
        perfect = []
        spacing = self.grid_spacing
        
        for i in range(1, self.n):
            perfect.append([i * spacing, 0.0])
        for i in range(1, self.n):
            perfect.append([self.square_size, i * spacing])
        for i in range(self.n - 1, 0, -1):
            perfect.append([i * spacing, self.square_size])
        for i in range(self.n - 1, 0, -1):
            perfect.append([0.0, i * spacing])
        
        for j in range(1, self.n):
            for i in range(1, self.n):
                perfect.append([i * spacing, j * spacing])
        
        return np.array(perfect, dtype=np.float32)
    
    def _update_curriculum(self, final_quality):
        """Met à jour le curriculum"""
        if not self.curriculum_mode:
            return
        
        self.episode_count += 1
        self.recent_qualities.append(final_quality)
        
        if len(self.recent_qualities) > 20:
            self.recent_qualities.pop(0)
        
        if final_quality < 0.5:
            self.success_count += 1
        
        if self.success_count >= self.noise_increase_threshold:
            old_noise = self.noise_level
            self.noise_level = min(self.noise_level + 0.1, self.max_noise_level)
            
            if self.noise_level > old_noise:
                print(f"\n CURRICULUM: Noise {old_noise:.2f} → {self.noise_level:.2f}")
            
            self.success_count = 0
    
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.current_step = 0
        self.current_point_idx = 0
        
        noise_range = self.noise_level * self.grid_spacing
        noise = self.np_random.uniform(-noise_range, noise_range, 
                                       size=self.perfect_positions.shape)
        
        self.state = np.clip(
            self.perfect_positions + noise,
            0.0,
            self.square_size
        ).astype(np.float32)
        
        self._project_border_points()
        
        return self._get_local_obs(), {}

    def _project_border_points(self):
        """Force les points de bord sur leurs arêtes"""
        points_per_edge = self.n - 1
        
        for i in range(points_per_edge):
            self.state[i, 1] = 0.0
            self.state[i, 0] = np.clip(self.state[i, 0], 0.0, self.square_size)
        
        for i in range(points_per_edge):
            idx = points_per_edge + i
            self.state[idx, 0] = self.square_size
            self.state[idx, 1] = np.clip(self.state[idx, 1], 0.0, self.square_size)
        
        for i in range(points_per_edge):
            idx = 2 * points_per_edge + i
            self.state[idx, 1] = self.square_size
            self.state[idx, 0] = np.clip(self.state[idx, 0], 0.0, self.square_size)
        
        for i in range(points_per_edge):
            idx = 3 * points_per_edge + i
            self.state[idx, 0] = 0.0
            self.state[idx, 1] = np.clip(self.state[idx, 1], 0.0, self.square_size)

    def _get_neighbors(self, point_idx):
        """Trouve les 4 voisins théoriques"""
        neighbors = []
        grid_map = {}
        points_per_edge = self.n - 1
        
        grid_map[(0, 0)] = None
        grid_map[(0, self.n)] = None
        grid_map[(self.n, self.n)] = None
        grid_map[(self.n, 0)] = None
        
        for i in range(points_per_edge):
            grid_map[(0, i + 1)] = i
        for i in range(points_per_edge):
            grid_map[(i + 1, self.n)] = points_per_edge + i
        for i in range(points_per_edge):
            grid_map[(self.n, self.n - 1 - i)] = 2 * points_per_edge + i
        for i in range(points_per_edge):
            grid_map[(self.n - 1 - i, 0)] = 3 * points_per_edge + i
        
        idx = self.n_border_points
        for j in range(1, self.n):
            for i in range(1, self.n):
                grid_map[(j, i)] = idx
                idx += 1
        
        for (row, col), idx in grid_map.items():
            if idx == point_idx:
                neighbor_positions = [
                    (row + 1, col),
                    (row - 1, col),
                    (row, col - 1),
                    (row, col + 1)
                ]
                
                for npos in neighbor_positions:
                    if npos in grid_map:
                        n_idx = grid_map[npos]
                        if n_idx is not None:
                            neighbors.append(n_idx)
                        else:
                            neighbors.append(-1)
                    else:
                        neighbors.append(-1)
                
                return neighbors
        
        return [-1, -1, -1, -1]
    
    def _get_k_nearest(self, point_idx, k=8):
        """Trouve les k points les plus proches (hors voisins directs)"""
        neighbors = self._get_neighbors(point_idx)
        neighbor_set = set([n for n in neighbors if n >= 0])
        
        distances = []
        for i in range(self.n_total_points):
            if i != point_idx and i not in neighbor_set:
                dist = np.linalg.norm(self.state[i] - self.state[point_idx])
                distances.append((dist, i))
        
        distances.sort()
        nearest = [idx for _, idx in distances[:k]]
        
        # Pad si moins de k points
        while len(nearest) < k:
            nearest.append(-1)
        
        return nearest[:k]

    def _get_local_obs(self):
        """OBSERVATION LOCALE pour le point actif uniquement"""
        i = self.current_point_idx
        obs = []
        
        # 1. Position normalisée (2)
        x_norm = self.state[i, 0] / self.square_size
        y_norm = self.state[i, 1] / self.square_size
        obs.extend([x_norm, y_norm])
        
        # 2. Type et edge (2)
        if i < self.n_border_points:
            obs.append(0.0)
            edge_id = (i // (self.n - 1)) / 4.0
            obs.append(edge_id)
        else:
            obs.append(1.0)
            obs.append(0.0)
        
        # 3. Distance à la position idéale (2)
        dist_to_perfect = self.perfect_positions[i] - self.state[i]
        dist_to_perfect_norm = dist_to_perfect / self.square_size
        obs.extend(dist_to_perfect_norm)
        
        # 4. Vecteurs et distances vers 4 voisins (12)
        neighbors = self._get_neighbors(i)
        for n_idx in neighbors:
            if n_idx >= 0:
                vec = self.state[n_idx] - self.state[i]
                vec_norm = vec / self.square_size
                obs.extend(vec_norm)
            else:
                obs.extend([0.0, 0.0])
        
        for n_idx in neighbors:
            if n_idx >= 0:
                dist = np.linalg.norm(self.state[n_idx] - self.state[i])
                dist_norm = dist / self.square_size
                obs.append(dist_norm)
            else:
                obs.append(0.0)
        
        # 5. Vecteurs et distances vers 8 plus proches (24)
        nearest = self._get_k_nearest(i, k=8)
        for n_idx in nearest:
            if n_idx >= 0:
                vec = self.state[n_idx] - self.state[i]
                vec_norm = vec / self.square_size
                obs.extend(vec_norm)
            else:
                obs.extend([0.0, 0.0])
        
        for n_idx in nearest:
            if n_idx >= 0:
                dist = np.linalg.norm(self.state[n_idx] - self.state[i])
                dist_norm = dist / self.square_size
                obs.append(dist_norm)
            else:
                obs.append(0.0)
        
        # 6. Qualité et uniformité locale (2)
        local_quality = np.linalg.norm(self.state[i] - self.perfect_positions[i]) / self.square_size
        
        neighbor_dists = []
        for n_idx in neighbors:
            if n_idx >= 0:
                dist = np.linalg.norm(self.state[n_idx] - self.state[i])
                neighbor_dists.append(dist)
        
        local_uniformity = np.var(neighbor_dists) if len(neighbor_dists) > 1 else 0.0
        local_uniformity_norm = local_uniformity / (self.grid_spacing ** 2)
        
        obs.extend([local_quality, local_uniformity_norm])
        
        return np.array(obs, dtype=np.float32)

    def _calculate_mesh_quality(self):
        """Qualité globale"""
        distances = np.linalg.norm(self.state - self.perfect_positions, axis=1)
        return np.sum(distances)
    
    def _calculate_edge_uniformity(self):
        """Uniformité globale"""
        total_variance = 0.0
        edge_count = 0
        
        for i in range(self.n_total_points):
            neighbors = self._get_neighbors(i)
            distances = []
            for n_idx in neighbors:
                if n_idx >= 0:
                    dist = np.linalg.norm(self.state[n_idx] - self.state[i])
                    distances.append(dist)
            
            if len(distances) > 1:
                variance = np.var(distances)
                total_variance += variance
                edge_count += 1
        
        return total_variance / max(edge_count, 1)
    
    def _detect_intersections(self):
        """Compte les intersections"""
        def ccw(A, B, C):
            return (C[1] - A[1]) * (B[0] - A[0]) > (B[1] - A[1]) * (C[0] - A[0])
        
        def segments_intersect(A, B, C, D):
            return ccw(A, C, D) != ccw(B, C, D) and ccw(A, B, C) != ccw(A, B, D)
        
        segments = []
        grid = self._build_grid_structure()
        
        for i in range(self.n + 1):
            for j in range(self.n):
                if grid[i, j] is not None and grid[i, j + 1] is not None:
                    p1 = self._get_grid_point(grid[i, j])
                    p2 = self._get_grid_point(grid[i, j + 1])
                    segments.append((p1, p2))
                
                if grid[j, i] is not None and grid[j + 1, i] is not None:
                    p1 = self._get_grid_point(grid[j, i])
                    p2 = self._get_grid_point(grid[j + 1, i])
                    segments.append((p1, p2))
        
        intersection_count = 0
        for i in range(len(segments)):
            for j in range(i + 1, len(segments)):
                seg1 = segments[i]
                seg2 = segments[j]
                
                if (np.allclose(seg1[0], seg2[0]) or np.allclose(seg1[0], seg2[1]) or
                    np.allclose(seg1[1], seg2[0]) or np.allclose(seg1[1], seg2[1])):
                    continue
                
                if segments_intersect(seg1[0], seg1[1], seg2[0], seg2[1]):
                    intersection_count += 1
        
        return intersection_count
    
    def _build_grid_structure(self):
        """Structure de grille"""
        grid = np.empty((self.n + 1, self.n + 1), dtype=object)
        points_per_edge = self.n - 1
        
        grid[0, 0] = 'corner_0'
        grid[0, self.n] = 'corner_1'
        grid[self.n, self.n] = 'corner_2'
        grid[self.n, 0] = 'corner_3'
        
        for i in range(points_per_edge):
            grid[0, i + 1] = i
        for i in range(points_per_edge):
            grid[i + 1, self.n] = points_per_edge + i
        for i in range(points_per_edge):
            grid[self.n, self.n - 1 - i] = 2 * points_per_edge + i
        for i in range(points_per_edge):
            grid[self.n - 1 - i, 0] = 3 * points_per_edge + i
        
        idx = self.n_border_points
        for j in range(1, self.n):
            for i in range(1, self.n):
                grid[j, i] = idx
                idx += 1
        
        return grid
    
    def _get_grid_point(self, grid_value):
        """Coordonnées d'un point"""
        if isinstance(grid_value, str) and grid_value.startswith('corner'):
            corner_idx = int(grid_value.split('_')[1])
            return self.corners[corner_idx]
        else:
            return self.state[grid_value]

    def step(self, action: int):
        """
        Step sur le point actif uniquement.
        Action: 0=haut, 1=bas, 2=gauche, 3=droite, 4=diag+, 5=diag-
        """
        self.current_step += 1
        
        # Métriques avant
        quality_before = self._calculate_mesh_quality()
        uniformity_before = self._calculate_edge_uniformity()
        intersections_before = self._detect_intersections()
        
        point_idx = self.current_point_idx
        is_border = point_idx < self.n_border_points
        
        # Calculer nouvelle position
        new_pos = self.state[point_idx].copy()
        
        if is_border:
            # Points de bord: seulement 2 directions le long de l'arête
            points_per_edge = self.n - 1
            edge_id = point_idx // points_per_edge
            
            # Mapper actions aux directions valides
            if action in [0, 1]:  # Utiliser 0 et 1 pour le mouvement
                if edge_id == 0:  # Bas
                    new_pos[0] += self.step_size if action == 1 else -self.step_size
                    new_pos[1] = 0.0
                elif edge_id == 1:  # Droite
                    new_pos[0] = self.square_size
                    new_pos[1] += self.step_size if action == 1 else -self.step_size
                elif edge_id == 2:  # Haut
                    new_pos[0] += self.step_size if action == 0 else -self.step_size
                    new_pos[1] = self.square_size
                elif edge_id == 3:  # Gauche
                    new_pos[0] = 0.0
                    new_pos[1] += self.step_size if action == 0 else -self.step_size
        else:
            # Points intérieurs: 6 directions
            if action == 0:  # Haut
                new_pos[1] += self.step_size
            elif action == 1:  # Bas
                new_pos[1] -= self.step_size
            elif action == 2:  # Gauche
                new_pos[0] -= self.step_size
            elif action == 3:  # Droite
                new_pos[0] += self.step_size
            elif action == 4:  # Diagonale +/+
                new_pos[0] += self.step_size * 0.7
                new_pos[1] += self.step_size * 0.7
            elif action == 5:  # Diagonale -/-
                new_pos[0] -= self.step_size * 0.7
                new_pos[1] -= self.step_size * 0.7
        
        new_pos = np.clip(new_pos, 0.0, self.square_size)
        
        # Collision check
        min_distance = float('inf')
        for i in range(self.n_total_points):
            if i != point_idx:
                dist = np.linalg.norm(new_pos - self.state[i])
                min_distance = min(min_distance, dist)
        
        collision_penalty = 0.0
        allow_move = True
        
        if min_distance < self.critical_distance:
            collision_penalty = -5.0
            allow_move = False
        elif min_distance < self.min_safe_distance:
            ratio = (self.min_safe_distance - min_distance) / self.min_safe_distance
            collision_penalty = -2.0 * ratio
        
        if allow_move:
            self.state[point_idx] = new_pos
            if is_border:
                self._project_border_points()
        
        # Métriques après
        quality_after = self._calculate_mesh_quality()
        uniformity_after = self._calculate_edge_uniformity()
        intersections_after = self._detect_intersections()
        
        # Reward
        reward = 0.0
        
        improvement = quality_before - quality_after
        reward += improvement * 30.0
        
        uniformity_improvement = uniformity_before - uniformity_after
        reward += uniformity_improvement * 20.0
        
        intersection_penalty = (intersections_after - intersections_before) * -15.0
        reward += intersection_penalty
        
        if intersections_after > 0:
            reward -= intersections_after * 5.0
        
        reward += collision_penalty
        
        dist_to_perfect = np.linalg.norm(self.state[point_idx] - self.perfect_positions[point_idx])
        if dist_to_perfect < 0.1 * self.grid_spacing:
            reward += 3.0
        
        if quality_after < 0.5 and intersections_after == 0:
            reward += 20.0
        
        if quality_after < 0.2 and intersections_after == 0:
            reward += 50.0
        
        # Passer au point suivant (round-robin)
        self.current_point_idx = (self.current_point_idx + 1) % self.n_total_points
        
        truncated = self.current_step >= self.max_steps
        terminated = (quality_after < 0.15 and intersections_after == 0)
        
        if terminated or truncated:
            self._update_curriculum(quality_after)
        
        return self._get_local_obs(), reward, terminated, truncated, {
            'quality': quality_after,
            'intersections': intersections_after,
            'uniformity': uniformity_after,
            'noise_level': self.noise_level
        }
    
    def render(self):
        if self.fig is None:
            plt.ion()
            self.fig, self.ax = plt.subplots(figsize=(8, 8))
        
        self.ax.clear()
        
        frame = np.vstack([self.corners, self.corners[0]])
        self.ax.plot(frame[:, 0], frame[:, 1], 'k-', linewidth=2)
        
        for i in range(1, self.n):
            pos = i * self.grid_spacing
            self.ax.axvline(pos, color='red', alpha=0.3, linestyle='--', linewidth=1)
            self.ax.axhline(pos, color='red', alpha=0.3, linestyle='--', linewidth=1)
        
        self.ax.scatter(self.perfect_positions[:, 0], self.perfect_positions[:, 1], 
                       c='green', s=50, alpha=0.5, marker='o')
        
        border_points = self.state[:self.n_border_points]
        self.ax.scatter(border_points[:, 0], border_points[:, 1], 
                       c='blue', s=150, zorder=5, marker='s')
        
        interior_points = self.state[self.n_border_points:]
        if len(interior_points) > 0:
            self.ax.scatter(interior_points[:, 0], interior_points[:, 1], 
                           c='orange', s=150, zorder=5, marker='o')
        
        # Highlight du point actif
        active_point = self.state[self.current_point_idx]
        self.ax.scatter([active_point[0]], [active_point[1]], 
                       c='red', s=300, zorder=10, marker='*', edgecolors='black', linewidths=2)
        
        self._draw_grid_connections()
        
        quality = self._calculate_mesh_quality()
        intersections = self._detect_intersections()
        
        title = f"n={self.n} | Step: {self.current_step} | Quality: {quality:.3f} | Int: {intersections}\n"
        title += f"Active Point: {self.current_point_idx}"
        if self.curriculum_mode:
            title += f" | Noise: {self.noise_level:.2f}"
        
        self.ax.set_title(title, fontsize=11, fontweight='bold')
        self.ax.set_xlim(-0.5, self.square_size + 0.5)
        self.ax.set_ylim(-0.5, self.square_size + 0.5)
        self.ax.set_aspect('equal')
        self.ax.grid(True, alpha=0.2)
        
        plt.draw()
        plt.pause(0.001)
    
    def _draw_grid_connections(self):
        """Dessine les connexions"""
        grid = np.zeros((self.n + 1, self.n + 1, 2))
        
        grid[0, 0] = self.corners[0]
        grid[0, self.n] = self.corners[1]
        grid[self.n, self.n] = self.corners[2]
        grid[self.n, 0] = self.corners[3]
        
        points_per_edge = self.n - 1
        
        for i in range(points_per_edge):
            grid[0, i + 1] = self.state[i]
        for i in range(points_per_edge):
            grid[i + 1, self.n] = self.state[points_per_edge + i]
        for i in range(points_per_edge):
            grid[self.n, self.n - 1 - i] = self.state[2 * points_per_edge + i]
        for i in range(points_per_edge):
            grid[self.n - 1 - i, 0] = self.state[3 * points_per_edge + i]
        
        idx = self.n_border_points
        for j in range(1, self.n):
            for i in range(1, self.n):
                grid[j, i] = self.state[idx]
                idx += 1
        
        for i in range(self.n + 1):
            for j in range(self.n):
                self.ax.plot([grid[i, j, 0], grid[i, j + 1, 0]], 
                           [grid[i, j, 1], grid[i, j + 1, 1]], 
                           'gray', alpha=0.4, linewidth=1)
                self.ax.plot([grid[j, i, 0], grid[j + 1, i, 0]], 
                           [grid[j, i, 1], grid[j + 1, i, 1]], 
                           'gray', alpha=0.4, linewidth=1)

    def close(self):
        if self.fig is not None:
            plt.close(self.fig)
            self.fig = None
            plt.ioff()
